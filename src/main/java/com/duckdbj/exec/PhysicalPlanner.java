package com.duckdbj.exec;

import com.duckdbj.plan.LogicalPlan;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.VectorConstants;
import java.util.ArrayList;
import java.util.List;

/**
 * Compiles an optimized LogicalPlan into push-based pipelines and executes them.
 */
public final class PhysicalPlanner {
    private PhysicalPlanner() {}

    public static ColumnarBuffer execute(LogicalPlan plan, ExecutionContext ctx) {
        // Check if top-level has Sort/TopN/Limit
        if (plan instanceof LogicalPlan.TopN topN) {
            int limit = topN.limit();
            int offset = Math.max(0, topN.offset());
            if (!topN.keys().isEmpty() && canUseStreamingTopN(topN.outputTypes(), limit, offset, ctx)) {
                PipelineChain chain = buildPipeline(topN.input(), ctx);
                TopNSink.StreamingTopNSink sink = new TopNSink.StreamingTopNSink(
                        topN.outputTypes(), topN.keys(), limit, offset);
                PipelineExecutor.execute(chain.source, chain.operators, sink, ctx);
                return sink.outputBuffer();
            }
            if (!topN.keys().isEmpty()) {
                PipelineChain chain = buildPipeline(topN.input(), ctx);
                ExternalSortSink sink = new ExternalSortSink(topN.outputTypes(), topN.keys(), limit, offset);
                PipelineExecutor.execute(chain.source, chain.operators, sink, ctx);
                return sink.outputBuffer(ctx);
            }
            ColumnarBuffer input = execute(topN.input(), ctx);
            return TopNSink.topN(input, topN.keys(), limit, offset, ctx);
        }
        if (plan instanceof LogicalPlan.Sort sort) {
            if (!sort.keys().isEmpty()) {
                PipelineChain chain = buildPipeline(sort.input(), ctx);
                ExternalSortSink sink = new ExternalSortSink(sort.outputTypes(), sort.keys(), -1, 0);
                PipelineExecutor.execute(chain.source, chain.operators, sink, ctx);
                return sink.outputBuffer(ctx);
            }
            ColumnarBuffer input = execute(sort.input(), ctx);
            return SortSink.sort(input, sort.keys(), -1, 0, ctx);
        }
        if (plan instanceof LogicalPlan.Limit lim) {
            ColumnarBuffer input = execute(lim.input(), ctx);
            return SortSink.limit(input, lim.limit(), lim.offset());
        }

        // Build and execute push pipeline for streaming subtree
        PipelineChain chain = buildPipeline(plan, ctx);
        ColumnarBuffer[] holder = new ColumnarBuffer[1];
        PhysicalSink sink = BufferSink.create(plan.outputTypes(), holder);
        PipelineExecutor.execute(chain.source, chain.operators, sink, ctx);
        return holder[0];
    }

    private static boolean canUseStreamingTopN(DataType[] types, int limit, int offset, ExecutionContext ctx) {
        if (limit <= 0) {
            return false;
        }
        long keep = (long) limit + Math.max(0, offset);
        if (keep <= 4096L) {
            return true;
        }
        if (keep > 100_000L) {
            return false;
        }
        long estRowBytes = 16L;
        for (DataType t : types) {
            estRowBytes += switch (t) {
                case INTEGER, DATE -> 4L;
                case BIGINT, DOUBLE -> 8L;
                case BOOLEAN -> 1L;
                case VARCHAR -> 32L;
            };
        }
        return keep * estRowBytes * Math.max(1, ctx.threads()) <= ctx.operatorSpillThresholdBytes() / 2L;
    }

    private record PipelineChain(PhysicalSource source, List<PhysicalOperator> operators) {}

    private static PipelineChain buildPipeline(LogicalPlan plan, ExecutionContext ctx) {
        return switch (plan) {
            case LogicalPlan.SingleRow sr -> new PipelineChain(new SingleRowSource(), new ArrayList<>());
            case LogicalPlan.Scan s -> new PipelineChain(
                    new TableScanSource(s.table(), s.projectedCols(), s.outputTypes(), s.filters()),
                    new ArrayList<>());
            case LogicalPlan.Filter f -> {
                PipelineChain child = buildPipeline(f.input(), ctx);
                child.operators.add(new FilterOperator(f.predicate()));
                yield child;
            }
            case LogicalPlan.Project p -> {
                PipelineChain child = buildPipeline(p.input(), ctx);
                child.operators.add(new ProjectOperator(p.exprs(), p.outputTypes()));
                yield child;
            }
            case LogicalPlan.HashJoin j -> {
                // 1. Execute BUILD side pipeline to completion first
                PipelineChain buildChain = buildPipeline(j.build(), ctx);
                long estBuildBytes = (buildChain.operators.isEmpty() && buildChain.source instanceof TableScanSource tss)
                        ? tss.estimateUnfilteredBuildBytes()
                        : -1L;
                long estBuildRows = (buildChain.operators.isEmpty() && buildChain.source instanceof TableScanSource tss)
                        ? tss.unfilteredRowCount()
                        : -1L;
                HashJoinBuildSink buildSink = new HashJoinBuildSink(
                        j.build().outputTypes(), j.buildKeyCols(), estBuildBytes, estBuildRows);
                PipelineExecutor.execute(buildChain.source, buildChain.operators, buildSink, ctx);

                if (buildSink.isSpilled()) {
                    SpillManager.PartitionedSpillFile buildSpill = buildSink.buildSpillFile();
                    HashJoinTable resTable = buildSink.residentTable();
                    int resCount = buildSink.residentCount();
                    PipelineChain probeChain = buildPipeline(j.probe(), ctx);
                    if (!(probeChain.source instanceof GraceHashJoin.HybridProbePhaseSource)) {
                        GraceHashJoin.HybridProbePhaseSource hybrid;
                        try {
                            hybrid = new GraceHashJoin.HybridProbePhaseSource(
                                    probeChain.source, probeChain.operators, buildSpill,
                                    resTable, resCount,
                                    j.build().outputTypes(), j.buildKeyCols(),
                                    j.probe().outputTypes(), j.probeKeyCols(),
                                    j.outputTypes(), j.residualFilter(), ctx);
                        } catch (Throwable t) {
                            buildSpill.close();
                            throw t;
                        }
                        yield new PipelineChain(hybrid, new ArrayList<>());
                    }
                    GraceHashJoin.ProbeSpillSink probeSink = new GraceHashJoin.ProbeSpillSink(
                            buildSpill, resTable, resCount, j.probe().outputTypes(), j.probeKeyCols());
                    try {
                        PipelineExecutor.execute(probeChain.source, probeChain.operators, probeSink, ctx);
                    } catch (Throwable t) {
                        buildSpill.close();
                        throw t;
                    }
                    yield new PipelineChain(new GraceHashJoin.GraceJoinSource(
                            buildSpill, probeSink.probeSpillFile(), 0, resTable, resCount,
                            j.build().outputTypes(), j.buildKeyCols(),
                            j.probe().outputTypes(), j.probeKeyCols(),
                            j.outputTypes(), j.residualFilter()), new ArrayList<>());
                }

                HashJoinTable ht = buildSink.hashTable();
                if (ht.payload.rowCount == 0
                        || ((ht.mode == HashJoinTable.Mode.DIRECT_INT || ht.mode == HashJoinTable.Mode.INT_KEY) && ht.minInt > ht.maxInt)
                        || (ht.mode == HashJoinTable.Mode.LONG_KEY && ht.minLong > ht.maxLong)) {
                    yield new PipelineChain(new BufferSource(new ColumnarBuffer(j.outputTypes(), 0)), new ArrayList<>());
                }

                // 2. Build PROBE pipeline and push dynamic build-side min/max bounds down to TableScanSource ZoneMaps
                PipelineChain probeChain = buildPipeline(j.probe(), ctx);
                pushDynamicJoinFilter(probeChain, j.probeKeyCols(), ht);
                probeChain.operators.add(new HashJoinProbeOperator(
                        buildSink, j.probeKeyCols(), j.outputTypes(), j.residualFilter(), j.build().outputTypes().length));
                yield probeChain;
            }
            case LogicalPlan.Aggregate a -> {
                ColumnarBuffer metaBuf = tryExecuteMetadataAggregate(a);
                if (metaBuf != null) {
                    yield new PipelineChain(new BufferSource(metaBuf), new ArrayList<>());
                }

                // Execute input pipeline into DistinctHashAggregateSink or HashAggregateSink
                PipelineChain child = buildPipeline(a.input(), ctx);
                if (DistinctHashAggregateSink.hasDistinct(a.aggs())) {
                    PhysicalSource outSrc = DistinctHashAggregateSink.execute(
                            child.source, child.operators,
                            a.input().outputTypes(), a.groupKeyCols(), a.aggs(), a.outputTypes(), ctx);
                    yield new PipelineChain(outSrc, new ArrayList<>());
                }
                HashAggregateSink aggSink = new HashAggregateSink(
                        a.input().outputTypes(), a.groupKeyCols(), a.aggs(), a.outputTypes());
                PipelineExecutor.execute(child.source, child.operators, aggSink, ctx);

                // Stream directly from finalized aggregate partitions in parallel (zero eager materialization!)
                yield new PipelineChain(aggSink.outputSource(), new ArrayList<>());
            }
            case LogicalPlan.Sort s -> {
                ColumnarBuffer sorted = execute(s, ctx);
                yield new PipelineChain(new BufferSource(sorted), new ArrayList<>());
            }
            case LogicalPlan.TopN t -> {
                ColumnarBuffer top = execute(t, ctx);
                yield new PipelineChain(new BufferSource(top), new ArrayList<>());
            }
            case LogicalPlan.Limit l -> {
                ColumnarBuffer lim = execute(l, ctx);
                yield new PipelineChain(new BufferSource(lim), new ArrayList<>());
            }
        };
    }

    private static int mapProbeColToScan(PipelineChain probeChain, int probeCol) {
        int col = probeCol;
        for (int i = probeChain.operators.size() - 1; i >= 0; i--) {
            PhysicalOperator op = probeChain.operators.get(i);
            if (op instanceof FilterOperator) {
                continue;
            }
            if (op instanceof HashJoinProbeOperator prevJoin) {
                int bc = prevJoin.buildColCount();
                if (col < bc) {
                    return -1; // Key came from an earlier build side, not the base TableScanSource
                }
                col -= bc;
            } else {
                return -1;
            }
        }
        return col;
    }

    /**
     * Pushes dynamic build-side min/max range predicates and compact semi-join bitset/Bloom filters
     * down into the probe pipeline's base TableScanSource so ZoneMaps prune RowGroups before I/O
     * and non-matching probe rows are rejected before loading payload columns.
     */
    private static void pushDynamicJoinFilter(PipelineChain probeChain, int[] probeKeyCols, HashJoinTable ht) {
        if (!(probeChain.source instanceof TableScanSource scan)) {
            return;
        }
        DataType[] scanTypes = scan.outputTypes();

        boolean diskWide = scan.isDiskBacked() && scanTypes.length >= 4;
        if (probeKeyCols.length == 2) {
            int maxKeys = diskWide ? 524_288 : 262_144;
            long maxBloomBytes = diskWide ? 1_048_576L : 524_288L;
            double maxSel = diskWide ? 0.15 : 0.25;
            if (ht.mode == HashJoinTable.Mode.LONG_KEY
                    && ht.useBloom && ht.bloom != null
                    && ht.validKeyCount > 0 && ht.validKeyCount <= maxKeys
                    && (long) ht.bloom.length * 8L <= maxBloomBytes
                    && scanTypes.length >= 4) {
                int col0 = mapProbeColToScan(probeChain, probeKeyCols[0]);
                int col1 = mapProbeColToScan(probeChain, probeKeyCols[1]);
                if (col0 >= 0 && col1 >= 0 && col0 < scanTypes.length && col1 < scanTypes.length
                        && (scanTypes[col0] == DataType.INTEGER || scanTypes[col0] == DataType.DATE)
                        && (scanTypes[col1] == DataType.INTEGER || scanTypes[col1] == DataType.DATE)) {
                    double estSel = scan.estimateDynamicTwoIntSelectivity(col0, col1, ht.validKeyCount);
                    if (estSel <= maxSel) {
                        scan.addDynamicJoinFilter(TableScanSource.DynamicJoinFilter.forPackedTwoIntBloom(
                                col0, col1, ht.bloom, ht.bloomMask, estSel));
                    }
                }
            }
            return;
        }

        if (probeKeyCols.length != 1) {
            return;
        }
        int col = mapProbeColToScan(probeChain, probeKeyCols[0]);
        if (col < 0 || col >= scanTypes.length) {
            return;
        }
        DataType colType = scanTypes[col];
        if ((ht.mode == HashJoinTable.Mode.DIRECT_INT || ht.mode == HashJoinTable.Mode.INT_KEY)
                && (colType == DataType.INTEGER || colType == DataType.DATE)
                && ht.minInt <= ht.maxInt) {
            if (scan.shouldPushDynamicIntRange(col, ht.minInt, ht.maxInt)) {
                com.duckdbj.plan.BoundExpr.ColRef ref = new com.duckdbj.plan.BoundExpr.ColRef(col, "_dyn_key", colType);
                com.duckdbj.plan.BoundExpr.Const lo = colType == DataType.DATE
                        ? com.duckdbj.plan.BoundExpr.Const.ofDate(ht.minInt)
                        : com.duckdbj.plan.BoundExpr.Const.ofInt(ht.minInt);
                com.duckdbj.plan.BoundExpr.Const hi = colType == DataType.DATE
                        ? com.duckdbj.plan.BoundExpr.Const.ofDate(ht.maxInt)
                        : com.duckdbj.plan.BoundExpr.Const.ofInt(ht.maxInt);
                scan.addDynamicFilter(new com.duckdbj.plan.BoundExpr.Between(ref, lo, hi, false));
            }
            int maxIntKeys = diskWide ? 524_288 : 262_144;
            if (ht.validKeyCount > 0 && ht.validKeyCount <= maxIntKeys) {
                double estSel = scan.estimateDynamicIntSelectivity(col, ht.minInt, ht.maxInt, ht.validKeyCount);
                if (ht.mode == HashJoinTable.Mode.DIRECT_INT && ht.validKeyCount <= 262_144 && estSel <= 0.50) {
                    long[] bits = ht.getOrBuildDirectBitset();
                    if (bits != null && (long) bits.length * 8L <= 262_144L) {
                        scan.addDynamicJoinFilter(TableScanSource.DynamicJoinFilter.forDirectBitset(
                                col, ht.minInt, ht.maxInt, bits, estSel));
                    }
                } else if (ht.mode == HashJoinTable.Mode.INT_KEY
                        && ht.useBloom && ht.bloom != null) {
                    long maxBloomBytes = diskWide ? 1_048_576L : 262_144L;
                    double maxSel = diskWide ? 0.15 : 0.45;
                    if ((long) ht.bloom.length * 8L <= maxBloomBytes && estSel <= maxSel) {
                        scan.addDynamicJoinFilter(TableScanSource.DynamicJoinFilter.forIntBloom(
                                col, ht.minInt, ht.maxInt, ht.bloom, ht.bloomMask, estSel));
                    }
                }
            }
        } else if (ht.mode == HashJoinTable.Mode.LONG_KEY
                && colType == DataType.BIGINT
                && ht.minLong <= ht.maxLong) {
            if (scan.shouldPushDynamicLongRange(col, ht.minLong, ht.maxLong)) {
                com.duckdbj.plan.BoundExpr.ColRef ref = new com.duckdbj.plan.BoundExpr.ColRef(col, "_dyn_key", DataType.BIGINT);
                scan.addDynamicFilter(new com.duckdbj.plan.BoundExpr.Between(
                        ref,
                        com.duckdbj.plan.BoundExpr.Const.ofLong(ht.minLong),
                        com.duckdbj.plan.BoundExpr.Const.ofLong(ht.maxLong),
                        false));
            }
            if (ht.useBloom && ht.bloom != null
                    && ht.validKeyCount > 0 && ht.validKeyCount <= 262_144
                    && (long) ht.bloom.length * 8L <= 262_144L) {
                double estSel = scan.estimateDynamicLongSelectivity(col, ht.minLong, ht.maxLong, ht.validKeyCount);
                if (estSel <= 0.45) {
                    scan.addDynamicJoinFilter(TableScanSource.DynamicJoinFilter.forLongBloom(
                            col, ht.minLong, ht.maxLong, ht.bloom, ht.bloomMask, estSel));
                }
            }
        }
    }

    /**
     * Answers unfiltered scalar COUNT(*), COUNT(col), and numeric/DATE MIN/MAX directly from
     * RowGroup metadata & footer-resident ZoneMaps with zero disk I/O and zero column scanning.
     */
    private static ColumnarBuffer tryExecuteMetadataAggregate(LogicalPlan.Aggregate a) {
        if (a.groupKeyCols().length != 0 || a.aggs().isEmpty()) {
            return null;
        }
        if (!(a.input() instanceof LogicalPlan.Scan scan) || !scan.filters().isEmpty()) {
            return null;
        }
        int aCount = a.aggs().size();
        for (int i = 0; i < aCount; i++) {
            com.duckdbj.plan.BoundExpr.AggSpec spec = a.aggs().get(i);
            if (spec.distinct()) return null;
            switch (spec.func()) {
                case COUNT_STAR -> {}
                case COUNT -> {
                    if (!(spec.arg() instanceof com.duckdbj.plan.BoundExpr.ColRef)
                            && !(spec.arg() instanceof com.duckdbj.plan.BoundExpr.Const)) {
                        return null;
                    }
                }
                case MIN, MAX -> {
                    if (!(spec.arg() instanceof com.duckdbj.plan.BoundExpr.ColRef cr)) {
                        return null;
                    }
                    DataType t = cr.type();
                    if (t != DataType.INTEGER && t != DataType.DATE && t != DataType.BIGINT && t != DataType.DOUBLE) {
                        return null;
                    }
                }
                default -> {
                    return null;
                }
            }
        }

        List<com.duckdbj.storage.RowGroup> rgs = scan.table().rowGroups();
        long totalRows = 0L;
        for (com.duckdbj.storage.RowGroup rg : rgs) {
            totalRows += rg.rowCount;
        }

        ColumnarBuffer out = new ColumnarBuffer(a.outputTypes(), 1);
        out.rowCount = 1;
        int[] projCols = scan.projectedCols();

        for (int i = 0; i < aCount; i++) {
            com.duckdbj.plan.BoundExpr.AggSpec spec = a.aggs().get(i);
            switch (spec.func()) {
                case COUNT_STAR -> out.longCols[i][0] = totalRows;
                case COUNT -> {
                    if (spec.arg() instanceof com.duckdbj.plan.BoundExpr.Const c) {
                        out.longCols[i][0] = c.isNull() ? 0L : totalRows;
                    } else {
                        int tableCol = projCols[((com.duckdbj.plan.BoundExpr.ColRef) spec.arg()).index()];
                        long valid = 0L;
                        for (com.duckdbj.storage.RowGroup rg : rgs) {
                            valid += rg.zoneMaps[tableCol].validCount;
                        }
                        out.longCols[i][0] = valid;
                    }
                }
                case MIN, MAX -> {
                    boolean isMin = spec.func() == com.duckdbj.plan.BoundExpr.AggSpec.AggFunc.MIN;
                    com.duckdbj.plan.BoundExpr.ColRef cr = (com.duckdbj.plan.BoundExpr.ColRef) spec.arg();
                    int tableCol = projCols[cr.index()];
                    long valid = 0L;
                    switch (cr.type()) {
                        case INTEGER, DATE -> {
                            int best = isMin ? Integer.MAX_VALUE : Integer.MIN_VALUE;
                            for (com.duckdbj.storage.RowGroup rg : rgs) {
                                com.duckdbj.storage.ZoneMap zm = rg.zoneMaps[tableCol];
                                if (zm.validCount == 0) continue;
                                valid += zm.validCount;
                                if (isMin) { if (zm.minInt < best) best = zm.minInt; }
                                else { if (zm.maxInt > best) best = zm.maxInt; }
                            }
                            if (valid == 0L) out.setNull(i, 0);
                            else out.intCols[i][0] = best;
                        }
                        case BIGINT -> {
                            long best = isMin ? Long.MAX_VALUE : Long.MIN_VALUE;
                            for (com.duckdbj.storage.RowGroup rg : rgs) {
                                com.duckdbj.storage.ZoneMap zm = rg.zoneMaps[tableCol];
                                if (zm.validCount == 0) continue;
                                valid += zm.validCount;
                                if (isMin) { if (zm.minLong < best) best = zm.minLong; }
                                else { if (zm.maxLong > best) best = zm.maxLong; }
                            }
                            if (valid == 0L) out.setNull(i, 0);
                            else out.longCols[i][0] = best;
                        }
                        case DOUBLE -> {
                            double best = isMin ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
                            for (com.duckdbj.storage.RowGroup rg : rgs) {
                                com.duckdbj.storage.ZoneMap zm = rg.zoneMaps[tableCol];
                                if (zm.validCount == 0) continue;
                                valid += zm.validCount;
                                if (isMin) { if (zm.minDouble < best) best = zm.minDouble; }
                                else { if (zm.maxDouble > best) best = zm.maxDouble; }
                            }
                            if (valid == 0L) out.setNull(i, 0);
                            else out.doubleCols[i][0] = best;
                        }
                        default -> throw new IllegalStateException();
                    }
                }
                default -> throw new IllegalStateException();
            }
        }
        return out;
    }

    static final class BufferSource implements PhysicalSource {
        private final ColumnarBuffer buf;
        private final int morsels;
        private static final int MORSEL_ROWS = VectorConstants.ROW_GROUP_SIZE;

        BufferSource(ColumnarBuffer buf) {
            this.buf = buf;
            this.morsels = buf.rowCount == 0 ? 0 : (buf.rowCount + MORSEL_ROWS - 1) / MORSEL_ROWS;
        }

        @Override
        public int morselCount() {
            return morsels;
        }

        @Override
        public Object createLocalState(ExecutionContext ctx) {
            return DataChunk.allocate(buf.types, VectorConstants.STANDARD_VECTOR_SIZE);
        }

        @Override
        public void scanMorsel(int morselId, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
            DataChunk chunk = (DataChunk) localState;
            int start = morselId * MORSEL_ROWS;
            int end = Math.min(buf.rowCount, start + MORSEL_ROWS);
            for (int off = start; off < end; off += VectorConstants.STANDARD_VECTOR_SIZE) {
                int len = Math.min(VectorConstants.STANDARD_VECTOR_SIZE, end - off);
                chunk.reset();
                chunk.count = len;
                for (int c = 0; c < buf.types.length; c++) {
                    switch (buf.types[c]) {
                        case INTEGER, DATE -> System.arraycopy(buf.intCols[c], off,
                                ((com.duckdbj.vector.IntColumnVector) chunk.vectors[c]).data, 0, len);
                        case BIGINT -> System.arraycopy(buf.longCols[c], off,
                                ((com.duckdbj.vector.LongColumnVector) chunk.vectors[c]).data, 0, len);
                        case DOUBLE -> System.arraycopy(buf.doubleCols[c], off,
                                ((com.duckdbj.vector.DoubleColumnVector) chunk.vectors[c]).data, 0, len);
                        case BOOLEAN -> System.arraycopy(buf.boolCols[c], off,
                                ((com.duckdbj.vector.BooleanColumnVector) chunk.vectors[c]).data, 0, len);
                        case VARCHAR -> {
                            com.duckdbj.vector.StringColumnVector sv = (com.duckdbj.vector.StringColumnVector) chunk.vectors[c];
                            for (int i = 0; i < len; i++) {
                                if (!buf.isValid(c, off + i)) sv.validity.setNull(i, sv.capacity);
                                else sv.setString(i, buf.strBytes[c], buf.strOffsets[c][off + i], buf.strLengths[c][off + i]);
                            }
                        }
                    }
                    if (buf.nullBits[c] != null) {
                        for (int i = 0; i < len; i++) {
                            if (!buf.isValid(c, off + i)) {
                                chunk.vectors[c].validity.setNull(i, chunk.vectors[c].capacity);
                            }
                        }
                    }
                }
                next.accept(chunk);
            }
        }
    }

    private static final class SingleRowSource implements PhysicalSource {
        @Override public int morselCount() { return 1; }
        @Override public Object createLocalState(ExecutionContext ctx) { return null; }
        @Override public void scanMorsel(int morselId, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
            DataChunk chunk = new DataChunk(new com.duckdbj.vector.ColumnVector[0]);
            chunk.count = 1;
            next.accept(chunk);
        }
    }
}
