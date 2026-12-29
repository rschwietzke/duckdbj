package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.StringColumnVector;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Executes aggregations containing one or more {@code DISTINCT} aggregates by splitting
 * regular (non-distinct) aggregation from per-column distinct key deduplication in a single
 * scan pass — mirroring DuckDB's {@code DistinctAggregateData} design.
 *
 * <p>For mixed queries like ClickBench Q09 ({@code SELECT RegionID, SUM(a), COUNT(*), AVG(b),
 * COUNT(DISTINCT UserID) GROUP BY RegionID}), regular aggregates accumulate directly into the
 * compact {@code RegionID} table (L1-hot) while {@code (RegionID, UserID)} runs through a
 * key-only ({@code aCount == 0}) deduplicator with zero aggregate state arrays.
 */
public final class DistinctHashAggregateSink {
    private DistinctHashAggregateSink() {}

    public static boolean hasDistinct(List<BoundExpr.AggSpec> aggs) {
        for (int i = 0; i < aggs.size(); i++) {
            if (aggs.get(i).distinct()) return true;
        }
        return false;
    }

    private static final class DistinctGroup {
        final int distinctCol;
        final DataType distinctType;
        final List<BoundExpr.AggSpec> rollupAggs = new ArrayList<>();
        final List<Integer> outCols = new ArrayList<>();

        DistinctGroup(int distinctCol, DataType distinctType) {
            this.distinctCol = distinctCol;
            this.distinctType = distinctType;
        }
    }

    public static PhysicalSource execute(
            PhysicalSource source,
            List<PhysicalOperator> operators,
            DataType[] inputTypes,
            int[] groupKeyCols,
            List<BoundExpr.AggSpec> aggs,
            DataType[] outputTypes,
            ExecutionContext ctx) {
        int gCount = groupKeyCols.length;
        int aCount = aggs.size();

        List<BoundExpr.AggSpec> regAggs = new ArrayList<>();
        List<Integer> regOutCols = new ArrayList<>();
        Map<Integer, DistinctGroup> distMap = new LinkedHashMap<>();

        for (int i = 0; i < aCount; i++) {
            BoundExpr.AggSpec spec = aggs.get(i);
            int outCol = gCount + i;
            if (!spec.distinct()) {
                regAggs.add(spec);
                regOutCols.add(outCol);
            } else {
                if (!(spec.arg() instanceof BoundExpr.ColRef cr)) {
                    throw new IllegalArgumentException("DISTINCT aggregate requires a projected column reference");
                }
                DistinctGroup dg = distMap.computeIfAbsent(
                        cr.index(), col -> new DistinctGroup(col, inputTypes[col]));
                BoundExpr.ColRef distRef = new BoundExpr.ColRef(gCount, "_dist_key", dg.distinctType);
                dg.rollupAggs.add(new BoundExpr.AggSpec(spec.func(), distRef, spec.outputType(), spec.label(), false));
                dg.outCols.add(outCol);
            }
        }

        List<DistinctGroup> distGroups = new ArrayList<>(distMap.values());
        int[] s2Groups = new int[gCount];
        for (int g = 0; g < gCount; g++) s2Groups[g] = g;

        // Fast case: purely distinct aggregates over a single distinct column (e.g. CB_Q04, CB_Q08)
        if (regAggs.isEmpty() && distGroups.size() == 1) {
            DistinctGroup dg = distGroups.get(0);
            int[] distKeys = makeDistKeys(groupKeyCols, dg.distinctCol);
            DataType[] distTypes = makeDistTypes(inputTypes, groupKeyCols, dg.distinctCol);

            HashAggregateSink distSink = new HashAggregateSink(inputTypes, distKeys, List.of(), distTypes);
            PipelineExecutor.execute(source, operators, distSink, ctx);

            HashAggregateSink rollupSink = new HashAggregateSink(distTypes, s2Groups, dg.rollupAggs, outputTypes);
            PipelineExecutor.execute(distSink.outputSource(), List.of(), rollupSink, ctx);
            return rollupSink.outputSource();
        }

        // Mixed case (e.g. CB_Q09) or multiple distinct columns: single scan pass into mainSink + distSinks
        DataType[] mainOutTypes = new DataType[gCount + regAggs.size()];
        for (int g = 0; g < gCount; g++) mainOutTypes[g] = outputTypes[g];
        for (int i = 0; i < regAggs.size(); i++) mainOutTypes[gCount + i] = regAggs.get(i).outputType();
        HashAggregateSink mainSink = new HashAggregateSink(inputTypes, groupKeyCols, regAggs, mainOutTypes);

        int dCount = distGroups.size();
        HashAggregateSink[] distSinks = new HashAggregateSink[dCount];
        DataType[][] distKeyTypes = new DataType[dCount][];
        for (int d = 0; d < dCount; d++) {
            DistinctGroup dg = distGroups.get(d);
            int[] distKeys = makeDistKeys(groupKeyCols, dg.distinctCol);
            distKeyTypes[d] = makeDistTypes(inputTypes, groupKeyCols, dg.distinctCol);
            distSinks[d] = new HashAggregateSink(inputTypes, distKeys, List.of(), distKeyTypes[d]);
        }

        SplitSink splitSink = new SplitSink(mainSink, distSinks);
        PipelineExecutor.execute(source, operators, splitSink, ctx);

        ColumnarBuffer mainBuf = mainSink.outputBuffer();
        int rows = mainBuf.rowCount;
        ColumnarBuffer out = new ColumnarBuffer(outputTypes, Math.max(1, rows));
        if (rows == 0) {
            return new PhysicalPlanner.BufferSource(out);
        }
        out.rowCount = rows;

        // Copy group keys (0..gCount-1) from mainBuf
        for (int g = 0; g < gCount; g++) {
            copyColumnAll(mainBuf, g, out, g, rows);
        }
        // Copy non-distinct aggregate columns from mainBuf
        for (int i = 0; i < regAggs.size(); i++) {
            copyColumnAll(mainBuf, gCount + i, out, regOutCols.get(i), rows);
        }

        // Roll up each deduplicated distinct sink in parallel and stitch into out
        for (int d = 0; d < dCount; d++) {
            DistinctGroup dg = distGroups.get(d);
            int daCount = dg.rollupAggs.size();
            DataType[] rollupOutTypes = new DataType[gCount + daCount];
            for (int g = 0; g < gCount; g++) rollupOutTypes[g] = outputTypes[g];
            for (int i = 0; i < daCount; i++) rollupOutTypes[gCount + i] = dg.rollupAggs.get(i).outputType();

            HashAggregateSink rollupSink = new HashAggregateSink(
                    distKeyTypes[d], s2Groups, dg.rollupAggs, rollupOutTypes);
            PipelineExecutor.execute(distSinks[d].outputSource(), List.of(), rollupSink, ctx);
            ColumnarBuffer distBuf = rollupSink.outputBuffer();

            if (gCount == 0) {
                for (int i = 0; i < daCount; i++) {
                    copyCell(distBuf, i, 0, out, dg.outCols.get(i), 0);
                }
            } else {
                stitchByGroupKeys(mainBuf, distBuf, out, gCount, dg);
            }
        }

        return new PhysicalPlanner.BufferSource(out);
    }

    private static int[] makeDistKeys(int[] groupKeyCols, int distinctCol) {
        int gCount = groupKeyCols.length;
        int[] keys = new int[gCount + 1];
        System.arraycopy(groupKeyCols, 0, keys, 0, gCount);
        keys[gCount] = distinctCol;
        return keys;
    }

    private static DataType[] makeDistTypes(DataType[] inputTypes, int[] groupKeyCols, int distinctCol) {
        int gCount = groupKeyCols.length;
        DataType[] types = new DataType[gCount + 1];
        for (int g = 0; g < gCount; g++) types[g] = inputTypes[groupKeyCols[g]];
        types[gCount] = inputTypes[distinctCol];
        return types;
    }

    private static final class SplitSink implements PhysicalSink {
        final HashAggregateSink mainSink;
        final HashAggregateSink[] distSinks;

        SplitSink(HashAggregateSink mainSink, HashAggregateSink[] distSinks) {
            this.mainSink = mainSink;
            this.distSinks = distSinks;
        }

        private static final class SplitLocalState implements LocalSinkState {
            final LocalSinkState mainLocal;
            final LocalSinkState[] distLocals;

            SplitLocalState(LocalSinkState mainLocal, LocalSinkState[] distLocals) {
                this.mainLocal = mainLocal;
                this.distLocals = distLocals;
            }

            @Override
            public void sink(DataChunk chunk) {
                mainLocal.sink(chunk);
                for (LocalSinkState dl : distLocals) {
                    dl.sink(chunk);
                }
            }
        }

        @Override
        public LocalSinkState createLocalState(ExecutionContext ctx) {
            LocalSinkState ml = mainSink.createLocalState(ctx);
            LocalSinkState[] dls = new LocalSinkState[distSinks.length];
            for (int d = 0; d < distSinks.length; d++) {
                dls[d] = distSinks[d].createLocalState(ctx);
            }
            return new SplitLocalState(ml, dls);
        }

        @Override
        public void combine(LocalSinkState localState) {
            SplitLocalState sl = (SplitLocalState) localState;
            mainSink.combine(sl.mainLocal);
            for (int d = 0; d < distSinks.length; d++) {
                distSinks[d].combine(sl.distLocals[d]);
            }
        }

        @Override
        public void finalizeSink(ExecutionContext ctx) {
            mainSink.finalizeSink(ctx);
            for (HashAggregateSink ds : distSinks) {
                ds.finalizeSink(ctx);
            }
        }
    }

    private static void stitchByGroupKeys(
            ColumnarBuffer mainBuf, ColumnarBuffer distBuf, ColumnarBuffer out,
            int gCount, DistinctGroup dg) {
        int dRows = distBuf.rowCount;
        int slotCap = Math.max(16, Integer.highestOneBit(Math.max(1, dRows * 2 - 1)) << 1);
        int mask = slotCap - 1;
        int[] slots = new int[slotCap];
        Arrays.fill(slots, -1);
        long[] dHashes = new long[dRows];

        for (int dr = 0; dr < dRows; dr++) {
            long h = hashBufferKeys(distBuf, dr, gCount);
            dHashes[dr] = h;
            int s = ((int) h) & mask;
            while (slots[s] != -1) s = (s + 1) & mask;
            slots[s] = dr;
        }

        int mRows = mainBuf.rowCount;
        int daCount = dg.rollupAggs.size();
        for (int mr = 0; mr < mRows; mr++) {
            long h = hashBufferKeys(mainBuf, mr, gCount);
            int s = ((int) h) & mask;
            int match = -1;
            while (true) {
                int dr = slots[s];
                if (dr == -1) break;
                if (dHashes[dr] == h && keysEqual(mainBuf, mr, distBuf, dr, gCount)) {
                    match = dr;
                    break;
                }
                s = (s + 1) & mask;
            }
            for (int i = 0; i < daCount; i++) {
                int outCol = dg.outCols.get(i);
                if (match >= 0) {
                    copyCell(distBuf, gCount + i, match, out, outCol, mr);
                } else {
                    BoundExpr.AggSpec.AggFunc fn = dg.rollupAggs.get(i).func();
                    if (fn == BoundExpr.AggSpec.AggFunc.COUNT || fn == BoundExpr.AggSpec.AggFunc.COUNT_STAR) {
                        out.longCols[outCol][mr] = 0L;
                    } else {
                        out.setNull(outCol, mr);
                    }
                }
            }
        }
    }

    private static long hashBufferKeys(ColumnarBuffer buf, int row, int gCount) {
        long h = 0x9e3779b97f4a7c15L;
        for (int g = 0; g < gCount; g++) {
            long kh;
            if (!buf.isValid(g, row)) {
                kh = 0x517cc1b727220a95L;
            } else {
                kh = switch (buf.types[g]) {
                    case INTEGER, DATE -> HashJoinTable.mix64(buf.intCols[g][row]);
                    case BIGINT -> HashJoinTable.mix64(buf.longCols[g][row]);
                    case DOUBLE -> HashJoinTable.mix64(Double.doubleToRawLongBits(buf.doubleCols[g][row]));
                    case BOOLEAN -> HashJoinTable.mix64(buf.boolCols[g][row]);
                    case VARCHAR -> StringColumnVector.hashBytes(buf.strBytes[g], buf.strOffsets[g][row], buf.strLengths[g][row]);
                };
            }
            h = HashJoinTable.mix64(h ^ kh);
        }
        return h;
    }

    private static boolean keysEqual(ColumnarBuffer a, int ra, ColumnarBuffer b, int rb, int gCount) {
        for (int g = 0; g < gCount; g++) {
            boolean va = a.isValid(g, ra);
            boolean vb = b.isValid(g, rb);
            if (va != vb) return false;
            if (!va) continue;
            switch (a.types[g]) {
                case INTEGER, DATE -> { if (a.intCols[g][ra] != b.intCols[g][rb]) return false; }
                case BIGINT -> { if (a.longCols[g][ra] != b.longCols[g][rb]) return false; }
                case DOUBLE -> {
                    if (Double.doubleToRawLongBits(a.doubleCols[g][ra])
                            != Double.doubleToRawLongBits(b.doubleCols[g][rb])) return false;
                }
                case BOOLEAN -> { if (a.boolCols[g][ra] != b.boolCols[g][rb]) return false; }
                case VARCHAR -> {
                    int la = a.strLengths[g][ra];
                    int lb = b.strLengths[g][rb];
                    if (la != lb) return false;
                    int oa = a.strOffsets[g][ra];
                    int ob = b.strOffsets[g][rb];
                    if (!Arrays.equals(a.strBytes[g], oa, oa + la, b.strBytes[g], ob, ob + lb)) return false;
                }
            }
        }
        return true;
    }

    private static void copyColumnAll(ColumnarBuffer src, int sc, ColumnarBuffer dst, int dc, int rows) {
        switch (src.types[sc]) {
            case INTEGER, DATE -> System.arraycopy(src.intCols[sc], 0, dst.intCols[dc], 0, rows);
            case BIGINT -> System.arraycopy(src.longCols[sc], 0, dst.longCols[dc], 0, rows);
            case DOUBLE -> System.arraycopy(src.doubleCols[sc], 0, dst.doubleCols[dc], 0, rows);
            case BOOLEAN -> System.arraycopy(src.boolCols[sc], 0, dst.boolCols[dc], 0, rows);
            case VARCHAR -> {
                int used = src.strBytesUsed[sc];
                if (dst.strBytes[dc].length < used) {
                    dst.strBytes[dc] = new byte[Math.max(used, 64)];
                }
                if (used > 0) System.arraycopy(src.strBytes[sc], 0, dst.strBytes[dc], 0, used);
                System.arraycopy(src.strOffsets[sc], 0, dst.strOffsets[dc], 0, rows);
                System.arraycopy(src.strLengths[sc], 0, dst.strLengths[dc], 0, rows);
                dst.strBytesUsed[dc] = used;
            }
        }
        if (src.nullBits[sc] != null) {
            int words = (rows + 63) >>> 6;
            dst.nullBits[dc] = Arrays.copyOf(src.nullBits[sc], words);
        }
    }

    private static void copyCell(ColumnarBuffer src, int sc, int sr, ColumnarBuffer dst, int dc, int dr) {
        if (!src.isValid(sc, sr)) {
            dst.setNull(dc, dr);
            if (dst.types[dc] == DataType.VARCHAR) {
                dst.strOffsets[dc][dr] = dst.strBytesUsed[dc];
                dst.strLengths[dc][dr] = 0;
            }
            return;
        }
        switch (src.types[sc]) {
            case INTEGER, DATE -> dst.intCols[dc][dr] = src.intCols[sc][sr];
            case BIGINT -> dst.longCols[dc][dr] = src.longCols[sc][sr];
            case DOUBLE -> dst.doubleCols[dc][dr] = src.doubleCols[sc][sr];
            case BOOLEAN -> dst.boolCols[dc][dr] = src.boolCols[sc][sr];
            case VARCHAR -> dst.appendStringRaw(dc, dr, src.strBytes[sc], src.strOffsets[sc][sr], src.strLengths[sc][sr]);
        }
    }
}
