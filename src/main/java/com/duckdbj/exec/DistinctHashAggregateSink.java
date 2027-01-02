package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.StringColumnVector;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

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

    public static boolean isFastCountDistinctVarcharEligible(
            int gCount, DataType[] groupTypes, boolean regAggsEmpty, int distGroupCount,
            DataType distinctType, List<BoundExpr.AggSpec> rollupAggs) {
        if (!regAggsEmpty || distGroupCount != 1 || distinctType != DataType.VARCHAR) return false;
        if (gCount != 0 && !(gCount == 1 && groupTypes[0] == DataType.VARCHAR)) return false;
        if (rollupAggs.isEmpty()) return false;
        for (int i = 0; i < rollupAggs.size(); i++) {
            if (rollupAggs.get(i).func() != BoundExpr.AggSpec.AggFunc.COUNT) return false;
        }
        return true;
    }

    public static boolean isDirectCountDistinctIntKeyEligible(
            int gCount, DataType[] groupTypes, List<BoundExpr.AggSpec> rollupAggs) {
        if (gCount != 1 || groupTypes.length < 1) return false;
        if (groupTypes[0] != DataType.INTEGER && groupTypes[0] != DataType.DATE) return false;
        if (rollupAggs.isEmpty()) return false;
        for (int i = 0; i < rollupAggs.size(); i++) {
            if (rollupAggs.get(i).func() != BoundExpr.AggSpec.AggFunc.COUNT) return false;
        }
        return true;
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
        DataType[] groupTypes = new DataType[gCount];
        for (int g = 0; g < gCount; g++) groupTypes[g] = inputTypes[groupKeyCols[g]];

        // Fast case: purely distinct aggregates over a single distinct column (e.g. CB_Q04, CB_Q08, H2O_CD_*)
        if (regAggs.isEmpty() && distGroups.size() == 1) {
            DistinctGroup dg = distGroups.get(0);
            if (isFastCountDistinctVarcharEligible(gCount, groupTypes, true, 1, dg.distinctType, dg.rollupAggs)) {
                CountDistinctVarcharSink fastSink = new CountDistinctVarcharSink(
                        gCount == 1 ? groupKeyCols[0] : -1, dg.distinctCol, dg.outCols, outputTypes);
                PipelineExecutor.execute(source, operators, fastSink, ctx);
                return new PhysicalPlanner.BufferSource(fastSink.outputBuffer());
            }
            int[] distKeys = makeDistKeys(groupKeyCols, dg.distinctCol);
            DataType[] distTypes = makeDistTypes(inputTypes, groupKeyCols, dg.distinctCol);

            HashAggregateSink distSink = new HashAggregateSink(inputTypes, distKeys, List.of(), distTypes);
            PipelineExecutor.execute(source, operators, distSink, ctx);

            if (isDirectCountDistinctIntKeyEligible(gCount, groupTypes, dg.rollupAggs)) {
                ColumnarBuffer direct = distSink.rollupCountDistinctFirstIntKey(
                        outputTypes, dg.rollupAggs.size(), ctx);
                if (direct != null) {
                    return new PhysicalPlanner.BufferSource(direct);
                }
            }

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

            ColumnarBuffer distBuf = null;
            if (isDirectCountDistinctIntKeyEligible(gCount, groupTypes, dg.rollupAggs)) {
                distBuf = distSinks[d].rollupCountDistinctFirstIntKey(rollupOutTypes, daCount, ctx);
            }
            if (distBuf == null) {
                HashAggregateSink rollupSink = new HashAggregateSink(
                        distKeyTypes[d], s2Groups, dg.rollupAggs, rollupOutTypes);
                PipelineExecutor.execute(distSinks[d].outputSource(), List.of(), rollupSink, ctx);
                distBuf = rollupSink.outputBuffer();
            }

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

    /**
     * Specialized single-pass sink for scalar {@code COUNT(DISTINCT varchar)} and 1-key
     * {@code SELECT g, COUNT(DISTINCT varchar) GROUP BY g} (where {@code g} is {@code VARCHAR}).
     *
     * <p>Avoids intermediate {@link ColumnarBuffer} materialization and per-row type dispatch by:
     * <ul>
     *   <li>Interning group strings lazily into dense {@code int} codes (respecting filters so
     *       filtered-out dictionary entries never appear in output).</li>
     *   <li>Caching per-dictionary hashes and inline 16-byte {@code (first8, last8)} fingerprints.</li>
     *   <li>Scattering into 128 per-worker primitive ring buffers ({@code FLUSH_ROWS = 256}) with
     *       lazy overflow slabs allocated only when {@code len > 16}.</li>
     *   <li>Maintaining 128 lock-striped open-addressing {@link PartTable}s that count directly
     *       into {@code distinctCount} (scalar) or {@code groupCounts[gc]} (grouped).</li>
     * </ul>
     */
    private static final class CountDistinctVarcharSink implements PhysicalSink {
        private static final int PARTS = 128;
        private static final int PART_SHIFT = 57; // top 7 bits of 64-bit hash -> 0..127
        private static final int FLUSH_ROWS = 256;
        private static final VarHandle LONG_LE =
                MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);

        private static long loadFirst8(byte[] b, int off, int len) {
            if (len >= 8) return (long) LONG_LE.get(b, off);
            long v = 0L;
            for (int i = 0; i < len; i++) {
                v |= (b[off + i] & 0xFFL) << (i << 3);
            }
            return v;
        }

        private static long loadLast8(byte[] b, int off, int len) {
            if (len <= 8) return 0L;
            return (long) LONG_LE.get(b, off + len - 8);
        }

        private final int groupCol; // -1 for scalar COUNT(DISTINCT v)
        private final int valCol;
        private final int[] outCols;
        private final DataType[] outputTypes;
        private final GroupDict groupDict;
        private final Object[] partLocks = new Object[PARTS];
        private final PartTable[] parts = new PartTable[PARTS];
        private final List<LocalState> workers = new ArrayList<>();
        private ColumnarBuffer outputBuffer;

        CountDistinctVarcharSink(int groupCol, int valCol, List<Integer> outCols, DataType[] outputTypes) {
            this.groupCol = groupCol;
            this.valCol = valCol;
            this.outCols = new int[outCols.size()];
            for (int i = 0; i < outCols.size(); i++) this.outCols[i] = outCols.get(i);
            this.outputTypes = outputTypes;
            this.groupDict = groupCol >= 0 ? new GroupDict() : null;
            for (int p = 0; p < PARTS; p++) partLocks[p] = new Object();
        }

        ColumnarBuffer outputBuffer() {
            return outputBuffer;
        }

        @Override
        public LocalSinkState createLocalState(ExecutionContext ctx) {
            return new LocalState();
        }

        @Override
        public synchronized void combine(LocalSinkState localState) {
            workers.add((LocalState) localState);
        }

        @Override
        public void finalizeSink(ExecutionContext ctx) {
            int numWorkers = workers.size();
            if (numWorkers > 0) {
                int threads = Math.min(ctx.threads(), PARTS);
                if (threads > 1) {
                    AtomicInteger nextP = new AtomicInteger(0);
                    List<Future<?>> futures = new ArrayList<>(threads);
                    for (int t = 0; t < threads; t++) {
                        futures.add(ctx.executor().submit(() -> {
                            int p;
                            while ((p = nextP.getAndIncrement()) < PARTS) {
                                drainPartition(p, numWorkers);
                            }
                        }));
                    }
                    HashJoinBuildSink.waitAll(futures);
                } else {
                    for (int p = 0; p < PARTS; p++) {
                        drainPartition(p, numWorkers);
                    }
                }
                workers.clear();
            }

            if (groupCol < 0) {
                long total = 0L;
                for (int p = 0; p < PARTS; p++) {
                    if (parts[p] != null) total += parts[p].distinctCount;
                }
                ColumnarBuffer out = new ColumnarBuffer(outputTypes, 1);
                out.rowCount = 1;
                for (int oc : outCols) {
                    out.longCols[oc][0] = total;
                }
                this.outputBuffer = out;
                return;
            }

            int numGroups = groupDict.size();
            if (numGroups == 0) {
                this.outputBuffer = new ColumnarBuffer(outputTypes, 0);
                return;
            }
            long[] totals = new long[numGroups];
            for (int p = 0; p < PARTS; p++) {
                PartTable pt = parts[p];
                if (pt == null || pt.groupCounts == null) continue;
                int limit = Math.min(numGroups, pt.groupCounts.length);
                for (int gc = 0; gc < limit; gc++) {
                    totals[gc] += pt.groupCounts[gc];
                }
            }
            ColumnarBuffer out = new ColumnarBuffer(outputTypes, numGroups);
            out.rowCount = numGroups;
            int nullCode = groupDict.nullCode;
            byte[][] gBytes = groupDict.bytesByCode;
            for (int gc = 0; gc < numGroups; gc++) {
                if (gc == nullCode) {
                    out.setNull(0, gc);
                    out.strOffsets[0][gc] = out.strBytesUsed[0];
                    out.strLengths[0][gc] = 0;
                } else {
                    byte[] gb = gBytes[gc];
                    out.appendStringRaw(0, gc, gb, 0, gb.length);
                }
                long cnt = totals[gc];
                for (int oc : outCols) {
                    out.longCols[oc][gc] = cnt;
                }
            }
            this.outputBuffer = out;
        }

        private void drainPartition(int p, int numWorkers) {
            PartTable pt = parts[p];
            for (int w = 0; w < numWorkers; w++) {
                LocalState ls = workers.get(w);
                int cnt = ls.bufCount[p];
                if (cnt == 0) continue;
                if (pt == null) {
                    pt = new PartTable(groupCol >= 0, Math.max(256, cnt));
                    parts[p] = pt;
                }
                pt.insertBatch(
                        ls.bufG != null ? ls.bufG[p] : null,
                        ls.bufH[p], ls.bufLen[p], ls.bufF8[p], ls.bufL8[p],
                        ls.bufOv != null ? ls.bufOv[p] : null,
                        ls.bufOvOff != null ? ls.bufOvOff[p] : null,
                        cnt);
                ls.bufCount[p] = 0;
                if (ls.bufG != null) ls.bufG[p] = null;
                ls.bufH[p] = null;
                ls.bufLen[p] = null;
                ls.bufF8[p] = null;
                ls.bufL8[p] = null;
                if (ls.bufOv != null) {
                    ls.bufOv[p] = null;
                    ls.bufOvOff[p] = null;
                }
            }
        }

        private final class LocalState implements LocalSinkState {
            // 128 radix ring buffers (allocated lazily per partition)
            final int[][] bufG = groupCol >= 0 ? new int[PARTS][] : null;
            final long[][] bufH = new long[PARTS][];
            final int[][] bufLen = new int[PARTS][];
            final long[][] bufF8 = new long[PARTS][];
            final long[][] bufL8 = new long[PARTS][];
            final int[] bufCount = new int[PARTS];
            byte[][] bufOv;
            int[][] bufOvOff;
            int[] bufOvUsed;

            // Per-worker lazy group dict cache (for dict-encoded group column)
            byte[][] lastGrpDict;
            int[] localToGlobalGrp;

            // Per-worker small open-addressing cache (for flat-encoded group column)
            int[] fgSlots;
            long[] fgHashes;
            byte[][] fgBytes;
            int[] fgCodes;
            int fgCount;

            // Per-worker distinct-column dictionary fingerprint cache
            byte[][] lastValDict;
            long[] valDictHash;
            long[] valDictF8;
            long[] valDictL8;

            private int resolveFlatGroup(byte[] src, int off, int len) {
                long h = StringColumnVector.hashBytes(src, off, len);
                if (fgSlots == null) {
                    fgSlots = new int[256];
                    Arrays.fill(fgSlots, -1);
                    fgHashes = new long[128];
                    fgBytes = new byte[128][];
                    fgCodes = new int[128];
                }
                int mask = fgSlots.length - 1;
                int s = ((int) h) & mask;
                while (true) {
                    int id = fgSlots[s];
                    if (id == -1) break;
                    if (fgHashes[id] == h && fgBytes[id].length == len
                            && Arrays.equals(fgBytes[id], 0, len, src, off, off + len)) {
                        return fgCodes[id];
                    }
                    s = (s + 1) & mask;
                }
                int gc = groupDict.intern(src, off, len, h);
                if (fgCount < 4096) {
                    if ((fgCount + 1) * 2 >= fgSlots.length) {
                        int newCap = fgSlots.length * 2;
                        int[] ns = new int[newCap];
                        Arrays.fill(ns, -1);
                        int nm = newCap - 1;
                        for (int i = 0; i < fgCount; i++) {
                            int pos = ((int) fgHashes[i]) & nm;
                            while (ns[pos] != -1) pos = (pos + 1) & nm;
                            ns[pos] = i;
                        }
                        fgSlots = ns;
                        mask = nm;
                        s = ((int) h) & mask;
                        while (fgSlots[s] != -1) s = (s + 1) & mask;
                    }
                    if (fgCount == fgHashes.length) {
                        int nc = fgHashes.length * 2;
                        fgHashes = Arrays.copyOf(fgHashes, nc);
                        fgBytes = Arrays.copyOf(fgBytes, nc);
                        fgCodes = Arrays.copyOf(fgCodes, nc);
                    }
                    int id = fgCount++;
                    fgSlots[s] = id;
                    fgHashes[id] = h;
                    fgBytes[id] = Arrays.copyOfRange(src, off, off + len);
                    fgCodes[id] = gc;
                }
                return gc;
            }

            private void ensureValDictCache(StringColumnVector valVec) {
                byte[][] dv = valVec.dictValues;
                int ds = valVec.dictSize;
                if (lastValDict == dv && valDictHash != null && valDictHash.length >= ds) {
                    return;
                }
                long[] hs = new long[ds];
                long[] f8 = new long[ds];
                long[] l8 = new long[ds];
                for (int i = 0; i < ds; i++) {
                    byte[] b = dv[i];
                    int len = b.length;
                    hs[i] = StringColumnVector.hashBytes(b, 0, len);
                    f8[i] = loadFirst8(b, 0, len);
                    l8[i] = loadLast8(b, 0, len);
                }
                lastValDict = dv;
                valDictHash = hs;
                valDictF8 = f8;
                valDictL8 = l8;
            }

            private void push(int gc, long h, int len, long f8, long l8, byte[] src, int off) {
                int p = (int) (h >>> PART_SHIFT);
                int pos = bufCount[p];
                long[] bh = bufH[p];
                if (bh == null) {
                    if (bufG != null) bufG[p] = new int[FLUSH_ROWS];
                    bh = new long[FLUSH_ROWS];
                    bufH[p] = bh;
                    bufLen[p] = new int[FLUSH_ROWS];
                    bufF8[p] = new long[FLUSH_ROWS];
                    bufL8[p] = new long[FLUSH_ROWS];
                }
                if (bufG != null) bufG[p][pos] = gc;
                bh[pos] = h;
                bufLen[p][pos] = len;
                bufF8[p][pos] = f8;
                bufL8[p][pos] = l8;
                if (len > 16) {
                    if (bufOv == null) {
                        bufOv = new byte[PARTS][];
                        bufOvOff = new int[PARTS][];
                        bufOvUsed = new int[PARTS];
                    }
                    int midLen = len - 16;
                    byte[] slab = bufOv[p];
                    int used = bufOvUsed[p];
                    if (slab == null) {
                        slab = new byte[Math.max(256, midLen * 4)];
                        bufOv[p] = slab;
                        bufOvOff[p] = new int[FLUSH_ROWS];
                    } else if (used + midLen > slab.length) {
                        slab = Arrays.copyOf(slab, Math.max(used + midLen, slab.length * 2));
                        bufOv[p] = slab;
                    }
                    System.arraycopy(src, off + 8, slab, used, midLen);
                    bufOvOff[p][pos] = used;
                    bufOvUsed[p] = used + midLen;
                }
                if (++pos == FLUSH_ROWS) {
                    synchronized (partLocks[p]) {
                        PartTable pt = parts[p];
                        if (pt == null) {
                            pt = new PartTable(groupCol >= 0, 256);
                            parts[p] = pt;
                        }
                        pt.insertBatch(
                                bufG != null ? bufG[p] : null,
                                bh, bufLen[p], bufF8[p], bufL8[p],
                                bufOv != null ? bufOv[p] : null,
                                bufOvOff != null ? bufOvOff[p] : null,
                                FLUSH_ROWS);
                    }
                    bufCount[p] = 0;
                    if (bufOvUsed != null) bufOvUsed[p] = 0;
                } else {
                    bufCount[p] = pos;
                }
            }

            @Override
            public void sink(DataChunk chunk) {
                int n = chunk.size();
                if (n == 0) return;
                SelectionVector sel = chunk.sel;
                int[] idx = sel != null ? sel.indices : null;
                StringColumnVector valVec = (StringColumnVector) chunk.vectors[valCol];
                boolean valAllValid = valVec.validity.allValid;
                boolean valIsDict = valVec.isDictionaryEncoded;
                if (valIsDict) {
                    ensureValDictCache(valVec);
                }
                int[] vCodes = valVec.dictCodes;
                byte[][] vDict = valVec.dictValues;
                byte[] vBytes = valVec.bytes;
                int[] vOffs = valVec.offsets;
                int[] vLens = valVec.lengths;
                long[] vdH = valDictHash;
                long[] vdF8 = valDictF8;
                long[] vdL8 = valDictL8;

                if (groupCol < 0) {
                    if (valIsDict) {
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!valAllValid && !valVec.validity.isValid(r)) continue;
                            int vc = vCodes[r];
                            byte[] vb = vDict[vc];
                            push(0, vdH[vc], vb.length, vdF8[vc], vdL8[vc], vb, 0);
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!valAllValid && !valVec.validity.isValid(r)) continue;
                            int off = vOffs[r];
                            int len = vLens[r];
                            long h = StringColumnVector.hashBytes(vBytes, off, len);
                            push(0, h, len, loadFirst8(vBytes, off, len), loadLast8(vBytes, off, len), vBytes, off);
                        }
                    }
                    return;
                }

                StringColumnVector grpVec = (StringColumnVector) chunk.vectors[groupCol];
                boolean grpAllValid = grpVec.validity.allValid;
                boolean grpIsDict = grpVec.isDictionaryEncoded;
                if (grpIsDict) {
                    byte[][] gd = grpVec.dictValues;
                    int gds = grpVec.dictSize;
                    if (lastGrpDict != gd || localToGlobalGrp == null || localToGlobalGrp.length < gds) {
                        localToGlobalGrp = new int[gds];
                        Arrays.fill(localToGlobalGrp, -1);
                        lastGrpDict = gd;
                    }
                }
                int[] gCodesArr = grpVec.dictCodes;
                byte[][] gDict = grpVec.dictValues;
                int[] l2g = localToGlobalGrp;
                byte[] gBytes = grpVec.bytes;
                int[] gOffs = grpVec.offsets;
                int[] gLens = grpVec.lengths;

                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int gc;
                    if (!grpAllValid && !grpVec.validity.isValid(r)) {
                        gc = groupDict.internNull();
                    } else if (grpIsDict) {
                        int lg = gCodesArr[r];
                        gc = l2g[lg];
                        if (gc == -1) {
                            byte[] gb = gDict[lg];
                            gc = groupDict.intern(gb, 0, gb.length, StringColumnVector.hashBytes(gb, 0, gb.length));
                            l2g[lg] = gc;
                        }
                    } else {
                        gc = resolveFlatGroup(gBytes, gOffs[r], gLens[r]);
                    }

                    if (!valAllValid && !valVec.validity.isValid(r)) {
                        continue; // group already registered so it emits with count 0 if all vals are NULL
                    }
                    long gMix = HashJoinTable.mix64(gc);
                    if (valIsDict) {
                        int vc = vCodes[r];
                        byte[] vb = vDict[vc];
                        long h = HashJoinTable.mix64(gMix ^ vdH[vc]);
                        push(gc, h, vb.length, vdF8[vc], vdL8[vc], vb, 0);
                    } else {
                        int off = vOffs[r];
                        int len = vLens[r];
                        long h = HashJoinTable.mix64(gMix ^ StringColumnVector.hashBytes(vBytes, off, len));
                        push(gc, h, len, loadFirst8(vBytes, off, len), loadLast8(vBytes, off, len), vBytes, off);
                    }
                }
            }
        }

        private static final class GroupDict {
            private int[] slots = new int[64];
            private long[] hashes = new long[32];
            byte[][] bytesByCode = new byte[32][];
            private int count = 0;
            int nullCode = -1;

            GroupDict() {
                Arrays.fill(slots, -1);
            }

            synchronized int size() {
                return count;
            }

            synchronized int internNull() {
                if (nullCode == -1) {
                    if (count == bytesByCode.length) {
                        bytesByCode = Arrays.copyOf(bytesByCode, bytesByCode.length * 2);
                        hashes = Arrays.copyOf(hashes, hashes.length * 2);
                    }
                    nullCode = count++;
                }
                return nullCode;
            }

            synchronized int intern(byte[] src, int off, int len, long h) {
                int mask = slots.length - 1;
                int s = ((int) h) & mask;
                while (true) {
                    int code = slots[s];
                    if (code == -1) break;
                    byte[] existing = bytesByCode[code];
                    if (existing != null && hashes[code] == h && existing.length == len
                            && Arrays.equals(existing, 0, len, src, off, off + len)) {
                        return code;
                    }
                    s = (s + 1) & mask;
                }
                if ((count + 1) * 2 >= slots.length) {
                    int newCap = slots.length * 2;
                    int[] ns = new int[newCap];
                    Arrays.fill(ns, -1);
                    int nm = newCap - 1;
                    for (int c = 0; c < count; c++) {
                        if (c == nullCode) continue;
                        int pos = ((int) hashes[c]) & nm;
                        while (ns[pos] != -1) pos = (pos + 1) & nm;
                        ns[pos] = c;
                    }
                    slots = ns;
                    mask = nm;
                    s = ((int) h) & mask;
                    while (slots[s] != -1) s = (s + 1) & mask;
                }
                if (count == bytesByCode.length) {
                    int nc = bytesByCode.length * 2;
                    bytesByCode = Arrays.copyOf(bytesByCode, nc);
                    hashes = Arrays.copyOf(hashes, nc);
                }
                int code = count++;
                slots[s] = code;
                hashes[code] = h;
                bytesByCode[code] = Arrays.copyOfRange(src, off, off + len);
                return code;
            }
        }

        private static final class PartTable {
            private int[] slots;
            private int slotMask;
            private long[] hashes;
            private int[] gCodes; // null when scalar
            private int[] lengths;
            private long[] first8;
            private long[] last8;
            private byte[] ovBytes;
            private int[] ovOff;
            private int ovUsed = 0;
            private int count = 0;
            private int capacity;
            long distinctCount = 0L;
            long[] groupCounts;

            PartTable(boolean grouped, int initCap) {
                this.capacity = Math.max(64, initCap);
                int slotCap = Math.max(128, Integer.highestOneBit(capacity * 2 - 1) << 1);
                this.slots = new int[slotCap];
                Arrays.fill(slots, -1);
                this.slotMask = slotCap - 1;
                this.hashes = new long[capacity];
                this.gCodes = grouped ? new int[capacity] : null;
                this.lengths = new int[capacity];
                this.first8 = new long[capacity];
                this.last8 = new long[capacity];
                this.groupCounts = grouped ? new long[32] : null;
            }

            void insertBatch(int[] bg, long[] bh, int[] bLen, long[] bF8, long[] bL8,
                             byte[] bOv, int[] bOvOff, int n) {
                int[] sl = slots;
                int sm = slotMask;
                long[] hs = hashes;
                int[] gs = gCodes;
                int[] ls = lengths;
                long[] f8s = first8;
                long[] l8s = last8;
                long[] gcnt = groupCounts;

                for (int i = 0; i < n; i++) {
                    long h = bh[i];
                    int gc = gs != null ? bg[i] : 0;
                    int len = bLen[i];
                    long f8 = bF8[i];
                    long l8 = bL8[i];
                    int ovSrcOff = (len > 16) ? bOvOff[i] : 0;
                    int midLen = len - 16;

                    int s = ((int) h) & sm;
                    boolean found = false;
                    while (true) {
                        int id = sl[s];
                        if (id == -1) break;
                        if (hs[id] == h
                                && (gs == null || gs[id] == gc)
                                && ls[id] == len
                                && f8s[id] == f8
                                && l8s[id] == l8
                                && (midLen <= 0 || Arrays.equals(ovBytes, ovOff[id], ovOff[id] + midLen, bOv, ovSrcOff, ovSrcOff + midLen))) {
                            found = true;
                            break;
                        }
                        s = (s + 1) & sm;
                    }
                    if (!found) {
                        if ((count + 1) * 2 >= sl.length) {
                            int newSlotCap = sl.length * 2;
                            sl = new int[newSlotCap];
                            Arrays.fill(sl, -1);
                            sm = newSlotCap - 1;
                            for (int id = 0; id < count; id++) {
                                int pos = ((int) hs[id]) & sm;
                                while (sl[pos] != -1) pos = (pos + 1) & sm;
                                sl[pos] = id;
                            }
                            slots = sl;
                            slotMask = sm;
                            s = ((int) h) & sm;
                            while (sl[s] != -1) s = (s + 1) & sm;
                        }
                        int id = count++;
                        if (count > capacity) {
                            int nc = Math.max(count, capacity * 2);
                            hs = Arrays.copyOf(hs, nc);
                            hashes = hs;
                            if (gs != null) {
                                gs = Arrays.copyOf(gs, nc);
                                gCodes = gs;
                            }
                            ls = Arrays.copyOf(ls, nc);
                            lengths = ls;
                            f8s = Arrays.copyOf(f8s, nc);
                            first8 = f8s;
                            l8s = Arrays.copyOf(l8s, nc);
                            last8 = l8s;
                            if (ovOff != null) {
                                ovOff = Arrays.copyOf(ovOff, nc);
                            }
                            capacity = nc;
                        }
                        sl[s] = id;
                        hs[id] = h;
                        if (gs != null) gs[id] = gc;
                        ls[id] = len;
                        f8s[id] = f8;
                        l8s[id] = l8;
                        if (midLen > 0) {
                            if (ovOff == null) {
                                ovOff = new int[capacity];
                                ovBytes = new byte[Math.max(1024, midLen * 8)];
                            } else if (ovUsed + midLen > ovBytes.length) {
                                ovBytes = Arrays.copyOf(ovBytes, Math.max(ovUsed + midLen, ovBytes.length * 2));
                            }
                            System.arraycopy(bOv, ovSrcOff, ovBytes, ovUsed, midLen);
                            ovOff[id] = ovUsed;
                            ovUsed += midLen;
                        }
                        if (gcnt != null) {
                            if (gc >= gcnt.length) {
                                gcnt = Arrays.copyOf(gcnt, Math.max(gc + 1, gcnt.length * 2));
                                groupCounts = gcnt;
                            }
                            gcnt[gc]++;
                        } else {
                            distinctCount++;
                        }
                    }
                }
            }
        }
    }
}
