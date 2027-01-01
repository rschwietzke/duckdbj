package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.BooleanColumnVector;
import com.duckdbj.vector.ColumnVector;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.DoubleColumnVector;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.SimdKernels;
import com.duckdbj.vector.StringColumnVector;
import com.duckdbj.vector.VectorConstants;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Future;

/**
 * High-performance HashAggregateSink supporting:
 *  - Scalar (0-key) fast path with SIMD sumDouble reductions
 *  - Parallel 128-way radix-partitioned aggregation with direct streaming output
 *  - Specialized ONE_INT, ONE_LONG, TWO_INT, THREE_INT, INT_LONG, STR_INT, and flat/dict string fast paths
 *  - Inline 16-byte string prefix/suffix (strFirst8/strLast8) equality without strBytes cache misses
 *  - Zero-allocation SoA open-addressing hash table with reusable gids buffer
 */
public final class HashAggregateSink implements PhysicalSink {
    private static final int RADIX_PARTS = 128;
    private static final int RADIX_SHIFT = 25; // top 7 bits of 32-bit hash -> 0..127
    private static final int PRE_AGG_LIMIT = 16_384;
    private static final int FLUSH_ROWS = 256; // compact L1/L2 ring buffer per partition
    private static final VarHandle LONG_LE =
            MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);

    public static long loadFirst8(byte[] b, int off, int len) {
        if (len >= 8) return (long) LONG_LE.get(b, off);
        long v = 0L;
        for (int i = 0; i < len; i++) {
            v |= (b[off + i] & 0xFFL) << (i << 3);
        }
        return v;
    }

    public static long loadLast8(byte[] b, int off, int len) {
        if (len <= 8) return 0L;
        return (long) LONG_LE.get(b, off + len - 8);
    }

    public static void writeInline16(byte[] dst, int pos, int len, long f8, long l8) {
        if (len == 0) return;
        if (len >= 8) {
            LONG_LE.set(dst, pos, f8);
            if (len > 8) LONG_LE.set(dst, pos + len - 8, l8);
        } else {
            for (int i = 0; i < len; i++) {
                dst[pos + i] = (byte) (f8 >>> (i << 3));
            }
        }
    }

    private final DataType[] inputTypes;
    private final int[] groupKeyCols;
    private final DataType[] groupTypes;
    private final List<BoundExpr.AggSpec> aggs;
    private final DataType[] outputTypes;
    private final int gCount;
    private final int aCount;
    private final boolean isScalar;
    private final boolean isOneInt;
    private final boolean isTwoInt;
    private final boolean isThreeInt;
    private final boolean isOneLong;
    private final boolean isIntLong;
    private final boolean isStrInt;
    private final boolean isOneStr;
    private final boolean isTwoStr;
    private final boolean isDictMixedEligible;
    private final boolean isSingleSumDouble;
    private final boolean isSingleCountStar;
    private final boolean isNoAggs;
    private final boolean hasMinMax;
    private final boolean useStrInline;
    private final int[] aggArgCols; // -1 for COUNT(*) or constant arg
    private final boolean[] isLazySumAgg;
    private final boolean hasLazySum;
    private final boolean canonStrEligible;
    private volatile boolean canonInitialized = false;
    private volatile boolean hasCanonKeyDicts = false;
    private SharedStrDict[] canonKeyDicts;
    private DataType[] radixBufTypes;
    private int[] inputColToCanonGroup;

    private boolean useAdaptiveRadix;
    private final List<AdaptiveRadixState> adaptiveWorkers = new ArrayList<>();
    private Object[] partLocks;
    private volatile AggTable[] sharedParts;
    private AggTable globalTable;
    private List<AggTable> finalParts = List.of();
    private ExecutionContext lastCtx;
    private ColumnarBuffer outputBuffer;

    public HashAggregateSink(DataType[] inputTypes, int[] groupKeyCols,
                             List<BoundExpr.AggSpec> aggs, DataType[] outputTypes) {
        this.inputTypes = inputTypes;
        this.radixBufTypes = inputTypes;
        this.groupKeyCols = groupKeyCols;
        this.gCount = groupKeyCols.length;
        this.groupTypes = new DataType[gCount];
        for (int i = 0; i < gCount; i++) groupTypes[i] = inputTypes[groupKeyCols[i]];
        this.aggs = aggs;
        this.aCount = aggs.size();
        this.outputTypes = outputTypes;
        this.isScalar = (gCount == 0);
        this.isOneInt = (gCount == 1 && isIntOrDate(groupTypes[0]));
        this.isTwoInt = (gCount == 2 && isIntOrDate(groupTypes[0]) && isIntOrDate(groupTypes[1]));
        this.isThreeInt = (gCount == 3 && isIntOrDate(groupTypes[0]) && isIntOrDate(groupTypes[1]) && isIntOrDate(groupTypes[2]));
        this.isOneLong = (gCount == 1 && groupTypes[0] == DataType.BIGINT);
        this.isIntLong = (gCount == 2 && isIntOrDate(groupTypes[0]) && groupTypes[1] == DataType.BIGINT);
        this.isStrInt = (gCount == 2 && groupTypes[0] == DataType.VARCHAR && isIntOrDate(groupTypes[1]));
        this.isOneStr = (gCount == 1 && groupTypes[0] == DataType.VARCHAR);
        this.isTwoStr = (gCount == 2 && groupTypes[0] == DataType.VARCHAR && groupTypes[1] == DataType.VARCHAR);

        boolean mixedOk = (gCount == 2 || gCount == 3);
        boolean anyVarchar = false;
        if (mixedOk) {
            for (int i = 0; i < gCount; i++) {
                DataType t = groupTypes[i];
                if (t == DataType.VARCHAR) anyVarchar = true;
                else if (!isIntOrDate(t)) { mixedOk = false; break; }
            }
        }
        this.isDictMixedEligible = mixedOk && anyVarchar;

        this.aggArgCols = new int[aCount];
        this.isLazySumAgg = new boolean[aCount];
        boolean mm = false;
        boolean anyLazy = false;
        for (int i = 0; i < aCount; i++) {
            BoundExpr.AggSpec spec = aggs.get(i);
            BoundExpr arg = spec.arg();
            aggArgCols[i] = (arg instanceof BoundExpr.ColRef cr) ? cr.index() : -1;
            if (spec.func() == BoundExpr.AggSpec.AggFunc.MIN || spec.func() == BoundExpr.AggSpec.AggFunc.MAX) {
                mm = true;
            }
            if (spec.func() == BoundExpr.AggSpec.AggFunc.SUM && aggArgCols[i] >= 0) {
                isLazySumAgg[i] = true;
                anyLazy = true;
            }
        }
        this.hasMinMax = mm;
        this.hasLazySum = !isScalar && anyLazy;
        this.useStrInline = true;
        this.isSingleSumDouble = (aCount == 1
                && (aggs.get(0).func() == BoundExpr.AggSpec.AggFunc.SUM
                        || aggs.get(0).func() == BoundExpr.AggSpec.AggFunc.AVG)
                && aggArgCols[0] >= 0
                && inputTypes[aggArgCols[0]] == DataType.DOUBLE);
        this.isSingleCountStar = (aCount == 1 && aggs.get(0).func() == BoundExpr.AggSpec.AggFunc.COUNT_STAR);
        this.isNoAggs = (aCount == 0);

        boolean canonOk = false;
        if (gCount >= 3) {
            for (int g = 0; g < gCount; g++) {
                if (groupTypes[g] != DataType.VARCHAR) continue;
                int col = groupKeyCols[g];
                if (!isColUsedInAggOrDupKey(g, col)) {
                    canonOk = true;
                    break;
                }
            }
        }
        this.canonStrEligible = canonOk;
    }

    private boolean isColUsedInAggOrDupKey(int gSelf, int col) {
        for (int a = 0; a < aCount; a++) {
            if (aggArgCols[a] == col) return true;
        }
        for (int g = 0; g < gCount; g++) {
            if (g != gSelf && groupKeyCols[g] == col) return true;
        }
        return false;
    }

    private void initCanonKeyDictsIfNeeded(DataChunk chunk) {
        if (canonInitialized) return;
        synchronized (this) {
            if (canonInitialized) return;
            SharedStrDict[] dicts = new SharedStrDict[gCount];
            DataType[] bufTypes = inputTypes.clone();
            int[] colToG = new int[inputTypes.length];
            Arrays.fill(colToG, -1);
            boolean any = false;
            for (int g = 0; g < gCount; g++) {
                if (groupTypes[g] != DataType.VARCHAR) continue;
                int col = groupKeyCols[g];
                if (isColUsedInAggOrDupKey(g, col)) continue;
                if (chunk.vectors[col] instanceof StringColumnVector sv
                        && sv.isDictionaryEncoded && sv.dictSize <= 4096) {
                    dicts[g] = new SharedStrDict();
                    bufTypes[col] = DataType.INTEGER;
                    colToG[col] = g;
                    any = true;
                }
            }
            if (any) {
                this.canonKeyDicts = dicts;
                this.radixBufTypes = bufTypes;
                this.inputColToCanonGroup = colToG;
                this.hasCanonKeyDicts = true;
            }
            this.canonInitialized = true;
        }
    }

    private byte[][][] snapshotCanonDicts() {
        if (!hasCanonKeyDicts) return null;
        byte[][][] snaps = new byte[gCount][][];
        for (int g = 0; g < gCount; g++) {
            if (canonKeyDicts[g] != null) snaps[g] = canonKeyDicts[g].snapshotBytes();
        }
        return snaps;
    }

    private void ensureRadixParts() {
        if (sharedParts != null) return;
        synchronized (this) {
            if (sharedParts == null) {
                Object[] locks = new Object[RADIX_PARTS];
                for (int i = 0; i < RADIX_PARTS; i++) locks[i] = new Object();
                this.partLocks = locks;
                this.sharedParts = new AggTable[RADIX_PARTS];
            }
        }
    }

    private static boolean isIntOrDate(DataType t) {
        return t == DataType.INTEGER || t == DataType.DATE;
    }

    @Override
    public LocalSinkState createLocalState(ExecutionContext ctx) {
        if (!isScalar) {
            this.useAdaptiveRadix = true;
            return new AdaptiveRadixState(ctx.isSimdEnabled());
        }
        AggTable table = new AggTable(1, ctx.isSimdEnabled());
        table.ensureGroupCount(1);
        table.groupCount = 1;
        table.initAggRow(0);
        return table;
    }

    @Override
    public synchronized void combine(LocalSinkState local) {
        if (local instanceof AdaptiveRadixState ars) {
            adaptiveWorkers.add(ars);
            return;
        }
        AggTable lt = (AggTable) local;
        if (globalTable == null) {
            globalTable = lt;
        } else {
            globalTable.mergeFrom(lt);
        }
    }

    @Override
    public void finalizeSink(ExecutionContext ctx) {
        this.lastCtx = ctx;
        this.outputBuffer = null;
        if (useAdaptiveRadix) {
            finalizeAdaptiveRadix(ctx);
            return;
        }
        if (globalTable == null) {
            globalTable = new AggTable(1, ctx.isSimdEnabled());
            if (isScalar) {
                globalTable.ensureGroupCount(1);
                globalTable.groupCount = 1;
                globalTable.initAggRow(0);
            }
        }
        this.finalParts = globalTable.groupCount > 0 ? List.of(globalTable) : List.of();
    }

    private void finalizeAdaptiveRadix(ExecutionContext ctx) {
        int numWorkers = adaptiveWorkers.size();
        if (numWorkers == 0) {
            this.finalParts = List.of();
            return;
        }

        boolean anyPartitioned = false;
        int totalPreGroups = 0;
        for (int w = 0; w < numWorkers; w++) {
            AdaptiveRadixState aw = adaptiveWorkers.get(w);
            if (aw.partitioned) {
                anyPartitioned = true;
            }
            if (aw.preAgg != null) {
                totalPreGroups += aw.preAgg.groupCount;
            }
        }

        // Fast path: low cardinality (or single worker non-partitioned) — merge/return preAgg directly!
        if (!anyPartitioned && (numWorkers == 1 || totalPreGroups <= 8192)) {
            AggTable acc = null;
            for (int w = 0; w < numWorkers; w++) {
                AggTable pre = adaptiveWorkers.get(w).preAgg;
                if (pre == null || pre.groupCount == 0) continue;
                if (acc == null) acc = pre;
                else acc.mergeFrom(pre);
            }
            adaptiveWorkers.clear();
            this.finalParts = (acc == null || acc.groupCount == 0) ? List.of() : List.of(acc);
            return;
        }

        // High-cardinality path: bucket each worker's small preAgg groups into RADIX_PARTS linked lists once
        int[][] preHeads = new int[numWorkers][RADIX_PARTS];
        int[][] preNexts = new int[numWorkers][];
        int[][] preCounts = new int[numWorkers][RADIX_PARTS];
        for (int w = 0; w < numWorkers; w++) {
            Arrays.fill(preHeads[w], -1);
            AggTable pre = adaptiveWorkers.get(w).preAgg;
            if (pre == null || pre.groupCount == 0) continue;
            int gc = pre.groupCount;
            int[] nxt = new int[gc];
            if (pre.usePackedThreeInt) {
                long[] r3 = pre.row3;
                for (int g = 0; g < gc; g++) {
                    int p = ((int) r3[(g << 1) + 1]) >>> RADIX_SHIFT;
                    nxt[g] = preHeads[w][p];
                    preHeads[w][p] = g;
                    preCounts[w][p]++;
                }
            } else {
                long[] hs = pre.hashes;
                for (int g = 0; g < gc; g++) {
                    int p = ((int) hs[g]) >>> RADIX_SHIFT;
                    nxt[g] = preHeads[w][p];
                    preHeads[w][p] = g;
                    preCounts[w][p]++;
                }
            }
            preNexts[w] = nxt;
        }

        ensureRadixParts();
        AggTable[] mergedParts = sharedParts;
        int workers = Math.min(ctx.threads(), RADIX_PARTS);
        DataType[] drainTypes = hasCanonKeyDicts ? radixBufTypes : inputTypes;
        boolean simd = ctx.isSimdEnabled();

        if (workers <= 1) {
            DataChunk drainChunk = DataChunk.allocate(drainTypes, VectorConstants.STANDARD_VECTOR_SIZE);
            for (int p = 0; p < RADIX_PARTS; p++) {
                drainRadixPartition(p, numWorkers, preHeads, preNexts, preCounts, mergedParts, drainChunk, simd);
            }
        } else {
            java.util.concurrent.atomic.AtomicInteger nextPart = new java.util.concurrent.atomic.AtomicInteger(0);
            List<Future<?>> futures = new ArrayList<>(workers);
            for (int t = 0; t < workers; t++) {
                futures.add(ctx.executor().submit(() -> {
                    DataChunk drainChunk = DataChunk.allocate(drainTypes, VectorConstants.STANDARD_VECTOR_SIZE);
                    int p;
                    while ((p = nextPart.getAndIncrement()) < RADIX_PARTS) {
                        drainRadixPartition(p, numWorkers, preHeads, preNexts, preCounts, mergedParts, drainChunk, simd);
                    }
                }));
            }
            HashJoinBuildSink.waitAll(futures);
        }
        adaptiveWorkers.clear();

        List<AggTable> active = new ArrayList<>(RADIX_PARTS);
        for (int p = 0; p < RADIX_PARTS; p++) {
            if (mergedParts[p] != null && mergedParts[p].groupCount > 0) {
                active.add(mergedParts[p]);
            }
        }
        this.finalParts = active;
    }

    private void drainRadixPartition(int p, int numWorkers, int[][] preHeads, int[][] preNexts, int[][] preCounts,
                                     AggTable[] mergedParts, DataChunk drainChunk, boolean simd) {
        AggTable pt = mergedParts[p];
        int preGrpSum = 0;
        int tupleRows = 0;
        for (int w = 0; w < numWorkers; w++) {
            preGrpSum += preCounts[w][p];
            AdaptiveRadixState aw = adaptiveWorkers.get(w);
            ColumnarBuffer[] pbs = aw.partBuffers;
            if (pbs != null && pbs[p] != null) tupleRows += pbs[p].rowCount;
            if (aw.ilLen != null) tupleRows += aw.ilLen[p];
            if (aw.olLen != null) tupleRows += aw.olLen[p];
            if (aw.tiLen != null) tupleRows += aw.tiLen[p];
            if (aw.diLen != null) tupleRows += aw.diLen[p];
            if (aw.oiLen != null) tupleRows += aw.oiLen[p];
        }
        if (pt == null && preGrpSum == 0 && tupleRows == 0) {
            return;
        }
        if (pt == null) {
            int initCap = Math.max(128, preGrpSum + (tupleRows >>> 2));
            pt = new AggTable(initCap, simd);
            mergedParts[p] = pt;
        }
        for (int w = 0; w < numWorkers; w++) {
            AggTable pre = adaptiveWorkers.get(w).preAgg;
            int g = preHeads[w][p];
            int[] nxt = preNexts[w];
            while (g != -1) {
                pt.mergeSingleGroupFrom(pre, g);
                g = nxt[g];
            }
        }
        for (int w = 0; w < numWorkers; w++) {
            AdaptiveRadixState aw = adaptiveWorkers.get(w);
            if (aw.ilLen != null && aw.ilLen[p] > 0) {
                pt.sinkIntLongNoAggsDirect(aw.ilK0[p], aw.ilK1[p], aw.ilH[p], aw.ilLen[p]);
                aw.ilK0[p] = null; aw.ilK1[p] = null; aw.ilH[p] = null; aw.ilLen[p] = 0;
            }
            if (aw.olLen != null && aw.olLen[p] > 0) {
                pt.sinkOneLongNoAggsDirect(aw.olK0[p], aw.olH[p], aw.olLen[p]);
                aw.olK0[p] = null; aw.olH[p] = null; aw.olLen[p] = 0;
            }
            if (aw.tiLen != null && aw.tiLen[p] > 0) {
                pt.sinkThreeIntDirect(aw.tiK0[p], aw.tiK1[p], aw.tiK2[p], aw.tiH[p],
                        aw.tiV != null ? aw.tiV[p] : null, aw.tiLen[p]);
                aw.tiK0[p] = null; aw.tiK1[p] = null; aw.tiK2[p] = null; aw.tiH[p] = null;
                if (aw.tiV != null) aw.tiV[p] = null;
                aw.tiLen[p] = 0;
            }
            if (aw.diLen != null && aw.diLen[p] > 0) {
                pt.sinkTwoIntDirect(aw.diK0[p], aw.diK1[p], aw.diH[p],
                        aw.diV != null ? aw.diV[p] : null, aw.diLen[p]);
                aw.diK0[p] = null; aw.diK1[p] = null; aw.diH[p] = null;
                if (aw.diV != null) aw.diV[p] = null;
                aw.diLen[p] = 0;
            }
            if (aw.oiLen != null && aw.oiLen[p] > 0) {
                pt.sinkOneIntDirect(aw.oiK0[p], aw.oiH[p],
                        aw.oiV != null ? aw.oiV[p] : null, aw.oiLen[p]);
                aw.oiK0[p] = null; aw.oiH[p] = null;
                if (aw.oiV != null) aw.oiV[p] = null;
                aw.oiLen[p] = 0;
            }
            ColumnarBuffer[] pbs = aw.partBuffers;
            if (pbs != null && pbs[p] != null) {
                ColumnarBuffer pb = pbs[p];
                long[] ph = aw.partHashes != null ? aw.partHashes[p] : null;
                int phLen = aw.partHashLen != null ? aw.partHashLen[p] : 0;
                pbs[p] = null; // free tuple buffer immediately after draining
                if (aw.partHashes != null) aw.partHashes[p] = null;
                if (pb.rowCount > 0) {
                    if (ph != null && phLen == pb.rowCount) {
                        pt.sinkGeneralBufferWithHashes(pb, ph, drainChunk);
                    } else {
                        pb.emitToConsumer(pt::sink, drainChunk);
                    }
                }
            }
        }
    }

    /**
     * Returns a morsel-driven PhysicalSource streaming directly from the finalized
     * aggregate partitions in parallel — avoiding huge intermediate ColumnarBuffer materializations.
     */
    public PhysicalSource outputSource() {
        return new AggOutputSource(finalParts, outputTypes, snapshotCanonDicts());
    }

    public ColumnarBuffer outputBuffer() {
        if (outputBuffer != null) {
            return outputBuffer;
        }
        int numParts = finalParts.size();
        if (numParts == 0) {
            outputBuffer = new ColumnarBuffer(outputTypes, 0);
            return outputBuffer;
        }
        if (numParts == 1) {
            outputBuffer = finalParts.get(0).materialize();
            this.finalParts = List.of();
            this.sharedParts = null;
            this.globalTable = null;
            return outputBuffer;
        }
        byte[][][] dictSnaps = snapshotCanonDicts();
        int[] offsets = new int[numParts + 1];
        for (int p = 0; p < numParts; p++) {
            offsets[p + 1] = offsets[p] + finalParts.get(p).groupCount;
        }
        int totalGroups = offsets[numParts];
        ColumnarBuffer buf = new ColumnarBuffer(outputTypes, Math.max(1, totalGroups), false);
        buf.rowCount = totalGroups;

        // Pre-compute byte offsets for non-null VARCHAR group key columns so strings copy in parallel!
        boolean[] parallelStrKey = new boolean[gCount];
        int[][] strByteOffsets = new int[gCount][];
        for (int g = 0; g < gCount; g++) {
            if (groupTypes[g] != DataType.VARCHAR) continue;
            boolean isCanon = hasCanonKeyDicts && canonKeyDicts[g] != null;
            boolean anyNull = false;
            long totalBytes = 0;
            int[] bo = new int[numParts + 1];
            for (int p = 0; p < numParts; p++) {
                AggTable pt = finalParts.get(p);
                if (pt.keyIsNull[g] != null) { anyNull = true; break; }
                bo[p] = (int) totalBytes;
                if (isCanon) {
                    byte[][] snap = dictSnaps[g];
                    int[] codes = pt.intKeys[g];
                    for (int r = 0; r < pt.groupCount; r++) {
                        totalBytes += snap[codes[r]].length;
                    }
                } else {
                    totalBytes += pt.totalStrBytes[g];
                }
                if (totalBytes > Integer.MAX_VALUE - 64) { anyNull = true; break; }
            }
            if (!anyNull) {
                int tb = (int) totalBytes;
                bo[numParts] = tb;
                buf.strBytes[g] = new byte[Math.max(64, tb)];
                buf.strBytesUsed[g] = tb;
                strByteOffsets[g] = bo;
                parallelStrKey[g] = true;
            }
        }

        int threads = lastCtx != null ? Math.min(lastCtx.threads(), numParts) : 1;
        boolean[] partHasPost = new boolean[numParts];
        if (threads > 1) {
            java.util.concurrent.atomic.AtomicInteger nextMat = new java.util.concurrent.atomic.AtomicInteger(0);
            List<Future<?>> futures = new ArrayList<>(threads);
            for (int t = 0; t < threads; t++) {
                futures.add(lastCtx.executor().submit(() -> {
                    int p;
                    while ((p = nextMat.getAndIncrement()) < numParts) {
                        AggTable pt = finalParts.get(p);
                        partHasPost[p] = pt.materializeIntoParallel(buf, offsets[p], p, parallelStrKey, strByteOffsets, dictSnaps);
                    }
                }));
            }
            HashJoinBuildSink.waitAll(futures);
        } else {
            for (int p = 0; p < numParts; p++) {
                partHasPost[p] = finalParts.get(p).materializeIntoParallel(buf, offsets[p], p, parallelStrKey, strByteOffsets, dictSnaps);
            }
        }
        for (int p = 0; p < numParts; p++) {
            if (partHasPost[p]) {
                finalParts.get(p).materializeNullsAndStringsFiltered(buf, offsets[p], parallelStrKey, dictSnaps);
            }
        }
        this.finalParts = List.of();
        this.sharedParts = null;
        this.globalTable = null;
        outputBuffer = buf;
        return outputBuffer;
    }

    private static final class AggOutputSource implements PhysicalSource {
        private final List<AggTable> parts;
        private final DataType[] types;
        private final byte[][][] dictSnaps;

        AggOutputSource(List<AggTable> parts, DataType[] types, byte[][][] dictSnaps) {
            this.parts = parts;
            this.types = types;
            this.dictSnaps = dictSnaps;
        }

        @Override
        public int morselCount() {
            return parts.size();
        }

        @Override
        public Object createLocalState(ExecutionContext ctx) {
            return DataChunk.allocate(types, VectorConstants.STANDARD_VECTOR_SIZE);
        }

        @Override
        public void scanMorsel(int morselId, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
            parts.get(morselId).emitChunks((DataChunk) localState, next, dictSnaps);
        }
    }

    private static final int NULL_ONE_INT_HASH = 0x5bd1e995;
    private static final long NULL_KEY_HASH_64 = 0x9e3779b97f4a7c15L;

    private static long hashIntLong(int k0, long k1) {
        return HashJoinTable.mix64(k1 ^ ((long) k0 * 0x9E3779B97F4A7C15L));
    }

    /**
     * Adaptive Two-Phase thread-local aggregator with bounded streaming L1/L2 radix buffers:
     *  - Phase 1a: L1/L2-hot pre-aggregation up to PRE_AGG_LIMIT (16,384) groups.
     *  - Phase 1b: Once > PRE_AGG_LIMIT groups are seen, scatters rows into 128 bounded 1,024-row
     *    ring buffers that flush L1/L2-hot batches into 128 lock-striped partition AggTables
     *    with zero unbounded tuple materialization and pre-hashed general multi-key passthrough!
     */
    private final class AdaptiveRadixState implements LocalSinkState {
        final AggTable preAgg;
        boolean partitioned = false;
        ColumnarBuffer[] partBuffers;
        long[][] partHashes;
        int[] partHashLen;
        DataChunk flushChunk;
        int[] rowParts;
        int[] sortedRowIdx;
        long[] sortedRowHashes;
        int[] partCounts;
        int[] partOffsets;
        int[] writePos;

        // Thread-local caches for resolving SharedStrDict canonical codes
        byte[][][] lastCanonDict;
        int[][] localToGlobalCanon;
        int[][] canonCodesScratch;

        // Zero-copy primitive radix ring buffers for key-only (isNoAggs) INT+BIGINT and BIGINT deduplication
        int[][] ilK0;
        long[][] ilK1;
        long[][] ilH;
        int[] ilLen;
        long[][] olK0;
        long[][] olH;
        int[] olLen;

        // Zero-copy primitive radix ring buffers for 3-INT, 2-INT, and 1-INT (noAggs / COUNT(*) / SUM(double))
        int[][] tiK0, tiK1, tiK2, tiH;
        double[][] tiV;
        int[] tiLen;
        int[][] diK0, diK1, diH;
        double[][] diV;
        int[] diLen;
        int[][] oiK0, oiH;
        double[][] oiV;
        int[] oiLen;

        AdaptiveRadixState(boolean simd) {
            this.preAgg = new AggTable(512, simd);
        }

        private void enablePartitioning() {
            ensureRadixParts();
            this.partitioned = true;
            this.partBuffers = new ColumnarBuffer[RADIX_PARTS];
            this.partHashes = new long[RADIX_PARTS][];
            this.partHashLen = new int[RADIX_PARTS];
            this.flushChunk = DataChunk.allocate(hasCanonKeyDicts ? radixBufTypes : inputTypes, VectorConstants.STANDARD_VECTOR_SIZE);
            this.rowParts = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            this.sortedRowIdx = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            this.sortedRowHashes = new long[VectorConstants.STANDARD_VECTOR_SIZE];
            this.partCounts = new int[RADIX_PARTS];
            this.partOffsets = new int[RADIX_PARTS];
            this.writePos = new int[RADIX_PARTS];
            if (isIntLong && isNoAggs) {
                this.ilK0 = new int[RADIX_PARTS][];
                this.ilK1 = new long[RADIX_PARTS][];
                this.ilH = new long[RADIX_PARTS][];
                this.ilLen = new int[RADIX_PARTS];
            } else if (isOneLong && isNoAggs) {
                this.olK0 = new long[RADIX_PARTS][];
                this.olH = new long[RADIX_PARTS][];
                this.olLen = new int[RADIX_PARTS];
            } else if (isThreeInt && (isNoAggs || isSingleCountStar || isSingleSumDouble)) {
                this.tiK0 = new int[RADIX_PARTS][];
                this.tiK1 = new int[RADIX_PARTS][];
                this.tiK2 = new int[RADIX_PARTS][];
                this.tiH = new int[RADIX_PARTS][];
                this.tiV = isSingleSumDouble ? new double[RADIX_PARTS][] : null;
                this.tiLen = new int[RADIX_PARTS];
            } else if (isTwoInt && (isNoAggs || isSingleCountStar || isSingleSumDouble)) {
                this.diK0 = new int[RADIX_PARTS][];
                this.diK1 = new int[RADIX_PARTS][];
                this.diH = new int[RADIX_PARTS][];
                this.diV = isSingleSumDouble ? new double[RADIX_PARTS][] : null;
                this.diLen = new int[RADIX_PARTS];
            } else if (isOneInt && (isNoAggs || isSingleCountStar || isSingleSumDouble)) {
                this.oiK0 = new int[RADIX_PARTS][];
                this.oiH = new int[RADIX_PARTS][];
                this.oiV = isSingleSumDouble ? new double[RADIX_PARTS][] : null;
                this.oiLen = new int[RADIX_PARTS];
            }
        }

        private void flushIntLongNoAggs(int p, int len) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(2048, preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkIntLongNoAggsDirect(ilK0[p], ilK1[p], ilH[p], len);
            }
        }

        private void flushOneLongNoAggs(int p, int len) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(2048, preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkOneLongNoAggsDirect(olK0[p], olH[p], len);
            }
        }

        private void flushThreeIntDirect(int p, int len) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(2048, preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkThreeIntDirect(tiK0[p], tiK1[p], tiK2[p], tiH[p], tiV != null ? tiV[p] : null, len);
            }
        }

        private void flushTwoIntDirect(int p, int len) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(2048, preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkTwoIntDirect(diK0[p], diK1[p], diH[p], diV != null ? diV[p] : null, len);
            }
        }

        private void flushOneIntDirect(int p, int len) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(2048, preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkOneIntDirect(oiK0[p], oiH[p], oiV != null ? oiV[p] : null, len);
            }
        }

        private void flushPartitionBuffer(int p, ColumnarBuffer pb) {
            long[] ph = partHashes[p];
            int phLen = partHashLen[p];
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(2048, preAgg.simd);
                    sharedParts[p] = pt;
                }
                if (ph != null && phLen == pb.rowCount) {
                    pt.sinkGeneralBufferWithHashes(pb, ph, flushChunk);
                } else {
                    pb.emitToConsumer(pt::sink, flushChunk);
                }
            }
            pb.clear();
            partHashLen[p] = 0;
        }

        @Override
        public void sink(DataChunk chunk) {
            int n = chunk.size();
            if (n == 0) return;

            if (canonStrEligible && !canonInitialized) initCanonKeyDictsIfNeeded(chunk);

            if (!partitioned) {
                preAgg.sink(chunk);
                int limit = (preAgg.mixedSlots != null && preAgg.mixedSyncedGroupCount == preAgg.groupCount)
                        ? 131_072 : PRE_AGG_LIMIT;
                if (preAgg.groupCount > limit) {
                    enablePartitioning();
                }
                return;
            }

            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;

            // Ultra-fast 1-pass zero-copy primitive radix scatter for key-only (INT, BIGINT) deduplication (CB_Q08/Q09)
            if (ilLen != null
                    && chunk.vectors[groupKeyCols[0]].validity.allValid
                    && chunk.vectors[groupKeyCols[1]].validity.allValid) {
                int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                long[] d1 = ((LongColumnVector) chunk.vectors[groupKeyCols[1]]).data;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r];
                    long k1 = d1[r];
                    long h = hashIntLong(k0, k1);
                    int p = ((int) h) >>> RADIX_SHIFT;
                    int pos = ilLen[p];
                    int[] bk0 = ilK0[p];
                    if (bk0 == null) {
                        bk0 = new int[FLUSH_ROWS];
                        ilK0[p] = bk0;
                        ilK1[p] = new long[FLUSH_ROWS];
                        ilH[p] = new long[FLUSH_ROWS];
                    }
                    bk0[pos] = k0;
                    ilK1[p][pos] = k1;
                    ilH[p][pos] = h;
                    if (++pos == FLUSH_ROWS) {
                        flushIntLongNoAggs(p, pos);
                        ilLen[p] = 0;
                    } else {
                        ilLen[p] = pos;
                    }
                }
                return;
            }

            // Ultra-fast 1-pass zero-copy primitive radix scatter for key-only BIGINT deduplication (CB_Q04)
            if (olLen != null && chunk.vectors[groupKeyCols[0]].validity.allValid) {
                long[] d0 = ((LongColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    long k0 = d0[r];
                    long h = HashJoinTable.mix64(k0);
                    int p = ((int) h) >>> RADIX_SHIFT;
                    int pos = olLen[p];
                    long[] bk0 = olK0[p];
                    if (bk0 == null) {
                        bk0 = new long[FLUSH_ROWS];
                        olK0[p] = bk0;
                        olH[p] = new long[FLUSH_ROWS];
                    }
                    bk0[pos] = k0;
                    olH[p][pos] = h;
                    if (++pos == FLUSH_ROWS) {
                        flushOneLongNoAggs(p, pos);
                        olLen[p] = 0;
                    } else {
                        olLen[p] = pos;
                    }
                }
                return;
            }

            // Direct primitive radix scatter for 3-INT (noAggs / COUNT(*) / SUM(double))
            if (tiLen != null
                    && chunk.vectors[groupKeyCols[0]].validity.allValid
                    && chunk.vectors[groupKeyCols[1]].validity.allValid
                    && chunk.vectors[groupKeyCols[2]].validity.allValid
                    && (!isSingleSumDouble || chunk.vectors[aggArgCols[0]].validity.allValid)) {
                int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                int[] d1 = ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;
                int[] d2 = ((IntColumnVector) chunk.vectors[groupKeyCols[2]]).data;
                double[] vd = isSingleSumDouble ? ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data : null;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                    int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
                    int p = h >>> RADIX_SHIFT;
                    int pos = tiLen[p];
                    int[] bk0 = tiK0[p];
                    if (bk0 == null) {
                        bk0 = new int[FLUSH_ROWS];
                        tiK0[p] = bk0;
                        tiK1[p] = new int[FLUSH_ROWS];
                        tiK2[p] = new int[FLUSH_ROWS];
                        tiH[p] = new int[FLUSH_ROWS];
                        if (tiV != null) tiV[p] = new double[FLUSH_ROWS];
                    }
                    bk0[pos] = k0;
                    tiK1[p][pos] = k1;
                    tiK2[p][pos] = k2;
                    tiH[p][pos] = h;
                    if (vd != null) tiV[p][pos] = vd[r];
                    if (++pos == FLUSH_ROWS) {
                        flushThreeIntDirect(p, pos);
                        tiLen[p] = 0;
                    } else {
                        tiLen[p] = pos;
                    }
                }
                return;
            }

            // Direct primitive radix scatter for 2-INT (noAggs / COUNT(*) / SUM(double))
            if (diLen != null
                    && chunk.vectors[groupKeyCols[0]].validity.allValid
                    && chunk.vectors[groupKeyCols[1]].validity.allValid
                    && (!isSingleSumDouble || chunk.vectors[aggArgCols[0]].validity.allValid)) {
                int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                int[] d1 = ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;
                double[] vd = isSingleSumDouble ? ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data : null;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r], k1 = d1[r];
                    int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1));
                    int p = h >>> RADIX_SHIFT;
                    int pos = diLen[p];
                    int[] bk0 = diK0[p];
                    if (bk0 == null) {
                        bk0 = new int[FLUSH_ROWS];
                        diK0[p] = bk0;
                        diK1[p] = new int[FLUSH_ROWS];
                        diH[p] = new int[FLUSH_ROWS];
                        if (diV != null) diV[p] = new double[FLUSH_ROWS];
                    }
                    bk0[pos] = k0;
                    diK1[p][pos] = k1;
                    diH[p][pos] = h;
                    if (vd != null) diV[p][pos] = vd[r];
                    if (++pos == FLUSH_ROWS) {
                        flushTwoIntDirect(p, pos);
                        diLen[p] = 0;
                    } else {
                        diLen[p] = pos;
                    }
                }
                return;
            }

            // Direct primitive radix scatter for 1-INT (noAggs / COUNT(*) / SUM(double))
            if (oiLen != null
                    && chunk.vectors[groupKeyCols[0]].validity.allValid
                    && (!isSingleSumDouble || chunk.vectors[aggArgCols[0]].validity.allValid)) {
                int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                double[] vd = isSingleSumDouble ? ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data : null;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r];
                    int h = HashJoinTable.mix32(k0);
                    int p = h >>> RADIX_SHIFT;
                    int pos = oiLen[p];
                    int[] bk0 = oiK0[p];
                    if (bk0 == null) {
                        bk0 = new int[FLUSH_ROWS];
                        oiK0[p] = bk0;
                        oiH[p] = new int[FLUSH_ROWS];
                        if (oiV != null) oiV[p] = new double[FLUSH_ROWS];
                    }
                    bk0[pos] = k0;
                    oiH[p][pos] = h;
                    if (vd != null) oiV[p][pos] = vd[r];
                    if (++pos == FLUSH_ROWS) {
                        flushOneIntDirect(p, pos);
                        oiLen[p] = 0;
                    } else {
                        oiLen[p] = pos;
                    }
                }
                return;
            }

            if (rowParts.length < n) {
                rowParts = new int[Math.max(n, rowParts.length * 2)];
                sortedRowIdx = new int[rowParts.length];
                sortedRowHashes = new long[rowParts.length];
            }
            Arrays.fill(partCounts, 0);
            long[] generalPreHashes = null;
            int[][] canonByInputCol = null;

            if (isOneInt && chunk.vectors[groupKeyCols[0]].validity.allValid) {
                int[] kd = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                if (idx == null) {
                    for (int i = 0; i < n; i++) {
                        int p = HashJoinTable.mix32(kd[i]) >>> RADIX_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int p = HashJoinTable.mix32(kd[idx[i]]) >>> RADIX_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                }
            } else if (isOneLong && chunk.vectors[groupKeyCols[0]].validity.allValid) {
                long[] kd = ((LongColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                if (idx == null) {
                    for (int i = 0; i < n; i++) {
                        int p = ((int) HashJoinTable.mix64(kd[i])) >>> RADIX_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int p = ((int) HashJoinTable.mix64(kd[idx[i]])) >>> RADIX_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                }
            } else if (isIntLong
                    && chunk.vectors[groupKeyCols[0]].validity.allValid
                    && chunk.vectors[groupKeyCols[1]].validity.allValid) {
                int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                long[] d1 = ((LongColumnVector) chunk.vectors[groupKeyCols[1]]).data;
                if (idx == null) {
                    for (int i = 0; i < n; i++) {
                        int p = ((int) hashIntLong(d0[i], d1[i])) >>> RADIX_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int r = idx[i];
                        int p = ((int) hashIntLong(d0[r], d1[r])) >>> RADIX_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                }
            } else if (isOneStr && chunk.vectors[groupKeyCols[0]].validity.allValid) {
                StringColumnVector sv0 = (StringColumnVector) chunk.vectors[groupKeyCols[0]];
                if (!sv0.isDictionaryEncoded) {
                    if (preAgg.rowHashesScratch == null || preAgg.rowHashesScratch.length < n) {
                        preAgg.rowHashesScratch = new long[Math.max(n, VectorConstants.STANDARD_VECTOR_SIZE)];
                    }
                    long[] outH = preAgg.rowHashesScratch;
                    byte[] bytes = sv0.bytes;
                    int[] offs = sv0.offsets;
                    int[] lens = sv0.lengths;
                    if (idx == null) {
                        for (int i = 0; i < n; i++) {
                            long h = StringColumnVector.hashBytes(bytes, offs[i], lens[i]);
                            outH[i] = h;
                            int p = ((int) h) >>> RADIX_SHIFT;
                            rowParts[i] = p;
                            partCounts[p]++;
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = idx[i];
                            long h = StringColumnVector.hashBytes(bytes, offs[r], lens[r]);
                            outH[i] = h;
                            int p = ((int) h) >>> RADIX_SHIFT;
                            rowParts[i] = p;
                            partCounts[p]++;
                        }
                    }
                    generalPreHashes = outH;
                } else {
                    byte[][] dv = sv0.dictValues;
                    int[] codes = sv0.dictCodes;
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        byte[] b = dv[codes[r]];
                        int p = ((int) StringColumnVector.hashBytes(b, 0, b.length)) >>> RADIX_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                }
            } else if (isThreeInt
                    && chunk.vectors[groupKeyCols[0]].validity.allValid
                    && chunk.vectors[groupKeyCols[1]].validity.allValid
                    && chunk.vectors[groupKeyCols[2]].validity.allValid) {
                int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                int[] d1 = ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;
                int[] d2 = ((IntColumnVector) chunk.vectors[groupKeyCols[2]]).data;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int h = HashJoinTable.mix32(d0[r] ^ HashJoinTable.mix32(d1[r] ^ HashJoinTable.mix32(d2[r])));
                    int p = h >>> RADIX_SHIFT;
                    rowParts[i] = p;
                    partCounts[p]++;
                }
            } else if (isTwoInt
                    && chunk.vectors[groupKeyCols[0]].validity.allValid
                    && chunk.vectors[groupKeyCols[1]].validity.allValid) {
                int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                int[] d1 = ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int h = HashJoinTable.mix32(d0[r] ^ HashJoinTable.mix32(d1[r]));
                    int p = h >>> RADIX_SHIFT;
                    rowParts[i] = p;
                    partCounts[p]++;
                }
            } else if (!(isOneInt || isOneLong || isTwoInt || isThreeInt || isIntLong || isStrInt || isOneStr)) {
                if (hasCanonKeyDicts) {
                    if (lastCanonDict == null) {
                        lastCanonDict = new byte[gCount][][];
                        localToGlobalCanon = new int[gCount][];
                        canonCodesScratch = new int[inputTypes.length][];
                    }
                    canonByInputCol = preAgg.resolveCanonCodesForChunk(
                            chunk, n, idx, lastCanonDict, localToGlobalCanon, canonCodesScratch);
                }
                generalPreHashes = preAgg.computeGeneralChunkHashesWithCanon(chunk, n, idx, canonByInputCol);
                for (int i = 0; i < n; i++) {
                    int p = ((int) generalPreHashes[i]) >>> RADIX_SHIFT;
                    rowParts[i] = p;
                    partCounts[p]++;
                }
            } else {
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int p = ((int) preAgg.hashChunkKeys(chunk, r)) >>> RADIX_SHIFT;
                    rowParts[i] = p;
                    partCounts[p]++;
                }
            }

            int pos = 0;
            for (int p = 0; p < RADIX_PARTS; p++) {
                partOffsets[p] = pos;
                writePos[p] = pos;
                pos += partCounts[p];
            }

            if (generalPreHashes != null) {
                if (idx == null) {
                    for (int i = 0; i < n; i++) {
                        int wp = writePos[rowParts[i]]++;
                        sortedRowIdx[wp] = i;
                        sortedRowHashes[wp] = generalPreHashes[i];
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int wp = writePos[rowParts[i]]++;
                        sortedRowIdx[wp] = idx[i];
                        sortedRowHashes[wp] = generalPreHashes[i];
                    }
                }
            } else if (idx == null) {
                for (int i = 0; i < n; i++) {
                    sortedRowIdx[writePos[rowParts[i]]++] = i;
                }
            } else {
                for (int i = 0; i < n; i++) {
                    sortedRowIdx[writePos[rowParts[i]]++] = idx[i];
                }
            }

            for (int p = 0; p < RADIX_PARTS; p++) {
                int cnt = partCounts[p];
                if (cnt == 0) continue;
                ColumnarBuffer pb = partBuffers[p];
                if (pb == null) {
                    pb = new ColumnarBuffer(radixBufTypes, FLUSH_ROWS + 64, false);
                    partBuffers[p] = pb;
                }
                if (generalPreHashes != null && partHashLen[p] == pb.rowCount) {
                    long[] ph = partHashes[p];
                    int need = partHashLen[p] + cnt;
                    if (ph == null || ph.length < need) {
                        int cap = Math.max(need, FLUSH_ROWS + 64);
                        ph = ph == null ? new long[cap] : Arrays.copyOf(ph, Math.max(cap, ph.length * 2));
                        partHashes[p] = ph;
                    }
                    System.arraycopy(sortedRowHashes, partOffsets[p], ph, partHashLen[p], cnt);
                    partHashLen[p] = need;
                } else {
                    partHashLen[p] = -1; // mixed null/non-null chunk -> recompute hashes on flush
                }
                if (canonByInputCol != null) {
                    pb.appendRowsWithIntOverrides(chunk, canonByInputCol, sortedRowIdx, partOffsets[p], cnt);
                } else {
                    pb.appendRows(chunk, sortedRowIdx, partOffsets[p], cnt);
                }
                if (pb.rowCount >= FLUSH_ROWS) {
                    flushPartitionBuffer(p, pb);
                }
            }
        }
    }

    private static final int[] EMPTY_INTS = new int[0];

    private final class AggTable implements LocalSinkState {
        final boolean simd;
        final boolean usePackedThreeInt;
        boolean canonBound = false;
        int groupCount = 0;
        int capacity;

        // Reusable scratch buffer (allocated lazily on first sink call that needs it)
        int[] gidsScratch = EMPTY_INTS;

        // Open-addressing table for keyed aggs
        int[] slots;
        long[] hashes;
        long[] row3; // packed 3-INT entries: [gid<<1] = (k0<<32)|(k1&0xFFFFFFFFL), [gid<<1+1] = (k2<<32)|(h&0xFFFFFFFFL)
        int slotMask;

        // Group key storage (SoA)
        int[][] intKeys;
        long[][] longKeys;
        double[][] doubleKeys;
        byte[][] boolKeys;
        byte[][] strBytes;
        int[][] strOffsets;
        int[][] strLengths;
        long[][] strFirst8;
        long[][] strLast8;
        int[] strBytesUsed;
        long[] totalStrBytes; // total logical UTF-8 bytes per VARCHAR key col (including inline-16B)
        boolean[][] keyIsNull; // lazily allocated per group key col on first NULL

        // Agg states (SoA)
        double[][] doubleStates;
        long[][] longStates;
        long[][] countStates;
        int[][] intStates;
        byte[][] boolStates;
        byte[][][] aggStrValues; // for VARCHAR MIN/MAX

        // Per-chunk dictionary direct-lookup cache
        byte[][] lastDict0;
        byte[][] lastDict1;
        int[] dictCodeToGid;
        int nullOneStrGid = -1;

        // Per-column dictionary hash cache & scratch for columnar multi-key hashing
        long[] rowHashesScratch;
        byte[][][] lastColDicts;
        long[][] colDictHashes;

        // Secondary canonical-dictionary integer-keyed index for 2/3-key mixed INT/DATE + dict-VARCHAR groups
        CanonDict[] canonDicts;
        int[] mixedSlots;
        int mixedSlotMask;
        int[] mixedHashes;
        int[] mixedK0;
        int[] mixedK1;
        int[] mixedK2;
        int mixedSyncedGroupCount = 0;

        // Thread-local caches for resolving SharedStrDict canonical codes in non-partitioned mode
        byte[][][] lastSharedDict;
        int[][] sharedCodeMap;
        int[][] canonScratch;

        // Self-adapting dense direct-array cache for small-domain 1-Int, 2-Int, and 3-Int group keys (<= 65,536 slots)
        boolean intDirectTried = false;
        int[] intDirectMap;
        int directBase0, directInv0;
        int directBase1, directInv1, directShift1;
        int directBase2, directInv2, directShift0;

        AggTable(int initialCap, boolean simd) {
            this.simd = simd;
            this.usePackedThreeInt = isThreeInt && !isScalar;
            this.capacity = Math.max(1, initialCap);
            if (!isScalar) {
                int slotCap = Math.max(32, Integer.highestOneBit(capacity * 2 - 1) << 1);
                this.slots = new int[slotCap];
                Arrays.fill(slots, -1);
                this.slotMask = slotCap - 1;
                if (usePackedThreeInt) {
                    this.row3 = new long[capacity << 1];
                } else {
                    this.hashes = new long[capacity];
                }

                this.intKeys = new int[gCount][];
                this.longKeys = new long[gCount][];
                this.doubleKeys = new double[gCount][];
                this.boolKeys = new byte[gCount][];
                this.strBytes = new byte[gCount][];
                this.strOffsets = new int[gCount][];
                this.strLengths = new int[gCount][];
                this.strFirst8 = useStrInline ? new long[gCount][] : null;
                this.strLast8 = useStrInline ? new long[gCount][] : null;
                this.strBytesUsed = new int[gCount];
                this.totalStrBytes = new long[gCount];
                this.keyIsNull = new boolean[gCount][];

                boolean ready = canonInitialized;
                this.canonBound = ready;
                for (int g = 0; g < gCount; g++) {
                    if (ready && canonKeyDicts != null && canonKeyDicts[g] != null) {
                        intKeys[g] = new int[capacity];
                        continue;
                    }
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> {
                            if (!usePackedThreeInt) intKeys[g] = new int[capacity];
                        }
                        case BIGINT -> longKeys[g] = new long[capacity];
                        case DOUBLE -> doubleKeys[g] = new double[capacity];
                        case BOOLEAN -> boolKeys[g] = new byte[capacity];
                        case VARCHAR -> {
                            strLengths[g] = new int[capacity];
                            if (useStrInline) {
                                strFirst8[g] = new long[capacity];
                                strLast8[g] = new long[capacity];
                                // strOffsets[g] and strBytes[g] allocated lazily only when a string > 16 bytes is seen
                            } else {
                                strOffsets[g] = new int[capacity];
                                strBytes[g] = new byte[Math.max(64, capacity * 12)];
                            }
                        }
                    }
                }
            }

            this.doubleStates = new double[aCount][];
            this.longStates = new long[aCount][];
            this.countStates = new long[aCount][];
            this.intStates = new int[aCount][];
            this.boolStates = new byte[aCount][];
            this.aggStrValues = new byte[aCount][][];
            for (int a = 0; a < aCount; a++) {
                BoundExpr.AggSpec spec = aggs.get(a);
                DataType argType = spec.arg() != null ? spec.arg().type() : DataType.BIGINT;
                boolean lazySum = !isScalar && isLazySumAgg[a];
                countStates[a] = lazySum ? null : new long[capacity];
                switch (spec.func()) {
                    case SUM, AVG -> {
                        if (argType == DataType.DOUBLE || spec.func() == BoundExpr.AggSpec.AggFunc.AVG) {
                            doubleStates[a] = new double[capacity];
                        } else {
                            longStates[a] = new long[capacity];
                        }
                    }
                    case MIN, MAX -> {
                        if (argType == DataType.DOUBLE) doubleStates[a] = new double[capacity];
                        else if (argType == DataType.BIGINT) longStates[a] = new long[capacity];
                        else if (argType == DataType.BOOLEAN) boolStates[a] = new byte[capacity];
                        else if (argType == DataType.VARCHAR) aggStrValues[a] = new byte[capacity][];
                        else intStates[a] = new int[capacity];
                    }
                    case COUNT, COUNT_STAR -> {}
                }
            }
        }

        void bindCanonIfNeeded() {
            if (canonBound || isScalar || !canonInitialized) return;
            canonBound = true;
            if (canonKeyDicts == null || groupCount > 0) return;
            for (int g = 0; g < gCount; g++) {
                if (canonKeyDicts[g] != null) {
                    intKeys[g] = new int[capacity];
                    strLengths[g] = null;
                    strOffsets[g] = null;
                    strBytes[g] = null;
                    if (strFirst8 != null) strFirst8[g] = null;
                    if (strLast8 != null) strLast8[g] = null;
                }
            }
        }

        boolean isCanonStr(int g) {
            return canonKeyDicts != null && canonKeyDicts[g] != null;
        }

        int getPackedInt(int g, int gid) {
            return switch (g) {
                case 0 -> (int) (row3[gid << 1] >>> 32);
                case 1 -> (int) row3[gid << 1];
                default -> (int) (row3[(gid << 1) + 1] >>> 32);
            };
        }

        void setPackedInt(int g, int gid, int val) {
            int off = gid << 1;
            switch (g) {
                case 0 -> row3[off] = ((long) val << 32) | (row3[off] & 0xFFFFFFFFL);
                case 1 -> row3[off] = (row3[off] & 0xFFFFFFFF00000000L) | (val & 0xFFFFFFFFL);
                default -> row3[off + 1] = ((long) val << 32) | (row3[off + 1] & 0xFFFFFFFFL);
            }
        }

        long getGroupHash(int gid) {
            // Sign-extend 32-bit packed hash to match (long) HashJoinTable.mix32(...) bit-for-bit
            return usePackedThreeInt ? (long) (int) row3[(gid << 1) + 1] : hashes[gid];
        }

        void setGroupHash(int gid, long h) {
            if (usePackedThreeInt) {
                int off = (gid << 1) + 1;
                row3[off] = (row3[off] & 0xFFFFFFFF00000000L) | (h & 0xFFFFFFFFL);
            } else {
                hashes[gid] = h;
            }
        }

        byte[][][] snapshotCanonDicts() {
            return HashAggregateSink.this.snapshotCanonDicts();
        }

        long[] ensureSumCountState(int a) {
            long[] cs = countStates[a];
            if (cs == null) {
                cs = new long[capacity];
                if (groupCount > 0) Arrays.fill(cs, 0, groupCount, 1L);
                countStates[a] = cs;
            }
            return cs;
        }

        void prepareSumNulls(DataChunk chunk) {
            if (!hasLazySum) return;
            for (int a = 0; a < aCount; a++) {
                if (countStates[a] == null && isLazySumAgg[a]) {
                    int col = aggArgCols[a];
                    if (col >= 0 && !chunk.vectors[col].validity.allValid) {
                        ensureSumCountState(a);
                    }
                }
            }
        }

        void prepareSumNullsBuffer(ColumnarBuffer pb) {
            if (!hasLazySum) return;
            for (int a = 0; a < aCount; a++) {
                if (countStates[a] == null && isLazySumAgg[a]) {
                    int col = aggArgCols[a];
                    if (col >= 0 && pb.nullBits[col] != null) {
                        ensureSumCountState(a);
                    }
                }
            }
        }

        void ensureGids(int n) {
            if (gidsScratch.length < n) {
                int nextCap = gidsScratch.length == 0 ? VectorConstants.STANDARD_VECTOR_SIZE : gidsScratch.length * 2;
                gidsScratch = new int[Math.max(n, nextCap)];
            }
        }

        void ensureGroupCount(int needed) {
            if (needed <= capacity) return;
            int newCap = Math.max(needed, capacity * 2);
            if (!isScalar) {
                if (usePackedThreeInt) {
                    row3 = Arrays.copyOf(row3, newCap << 1);
                } else {
                    hashes = Arrays.copyOf(hashes, newCap);
                }
                for (int g = 0; g < gCount; g++) {
                    if (isCanonStr(g)) {
                        intKeys[g] = Arrays.copyOf(intKeys[g], newCap);
                    } else {
                        switch (groupTypes[g]) {
                            case INTEGER, DATE -> {
                                if (!usePackedThreeInt) intKeys[g] = Arrays.copyOf(intKeys[g], newCap);
                            }
                            case BIGINT -> longKeys[g] = Arrays.copyOf(longKeys[g], newCap);
                            case DOUBLE -> doubleKeys[g] = Arrays.copyOf(doubleKeys[g], newCap);
                            case BOOLEAN -> boolKeys[g] = Arrays.copyOf(boolKeys[g], newCap);
                            case VARCHAR -> {
                                if (strOffsets[g] != null) strOffsets[g] = Arrays.copyOf(strOffsets[g], newCap);
                                strLengths[g] = Arrays.copyOf(strLengths[g], newCap);
                                if (useStrInline) {
                                    strFirst8[g] = Arrays.copyOf(strFirst8[g], newCap);
                                    strLast8[g] = Arrays.copyOf(strLast8[g], newCap);
                                }
                            }
                        }
                    }
                    if (keyIsNull[g] != null) keyIsNull[g] = Arrays.copyOf(keyIsNull[g], newCap);
                }
                if (mixedHashes != null) {
                    mixedHashes = Arrays.copyOf(mixedHashes, newCap);
                    mixedK0 = Arrays.copyOf(mixedK0, newCap);
                    mixedK1 = Arrays.copyOf(mixedK1, newCap);
                    if (mixedK2 != null) mixedK2 = Arrays.copyOf(mixedK2, newCap);
                }
            }
            for (int a = 0; a < aCount; a++) {
                if (countStates[a] != null) countStates[a] = Arrays.copyOf(countStates[a], newCap);
                if (doubleStates[a] != null) doubleStates[a] = Arrays.copyOf(doubleStates[a], newCap);
                if (longStates[a] != null) longStates[a] = Arrays.copyOf(longStates[a], newCap);
                if (intStates[a] != null) intStates[a] = Arrays.copyOf(intStates[a], newCap);
                if (boolStates[a] != null) boolStates[a] = Arrays.copyOf(boolStates[a], newCap);
                if (aggStrValues[a] != null) aggStrValues[a] = Arrays.copyOf(aggStrValues[a], newCap);
            }
            capacity = newCap;
        }

        void markKeyNull(int g, int gid) {
            if (keyIsNull[g] == null) keyIsNull[g] = new boolean[capacity];
            keyIsNull[g][gid] = true;
        }

        boolean hasAnyNullKeyState() {
            if (keyIsNull == null) return false;
            for (int g = 0; g < gCount; g++) {
                if (keyIsNull[g] != null) return true;
            }
            return false;
        }

        boolean chunkHasNullKeys(DataChunk chunk) {
            for (int g = 0; g < gCount; g++) {
                if (!chunk.vectors[groupKeyCols[g]].validity.allValid) return true;
            }
            return false;
        }

        void rehash(int newSlotCap) {
            int[] newSlots = new int[newSlotCap];
            Arrays.fill(newSlots, -1);
            int mask = newSlotCap - 1;
            if (usePackedThreeInt) {
                long[] r3 = row3;
                for (int g = 0; g < groupCount; g++) {
                    int s = ((int) r3[(g << 1) + 1]) & mask;
                    while (newSlots[s] != -1) s = (s + 1) & mask;
                    newSlots[s] = g;
                }
            } else {
                for (int g = 0; g < groupCount; g++) {
                    int s = ((int) hashes[g]) & mask;
                    while (newSlots[s] != -1) s = (s + 1) & mask;
                    newSlots[s] = g;
                }
            }
            slots = newSlots;
            slotMask = mask;
        }

        void initAggRow(int gid) {
            if (!hasMinMax) return;
            for (int a = 0; a < aCount; a++) {
                if (countStates[a] != null) countStates[a][gid] = 0;
                BoundExpr.AggSpec.AggFunc fn = aggs.get(a).func();
                if (fn == BoundExpr.AggSpec.AggFunc.MIN) {
                    if (doubleStates[a] != null) doubleStates[a][gid] = Double.POSITIVE_INFINITY;
                    else if (longStates[a] != null) longStates[a][gid] = Long.MAX_VALUE;
                    else if (intStates[a] != null) intStates[a][gid] = Integer.MAX_VALUE;
                    else if (boolStates[a] != null) boolStates[a][gid] = 1;
                    else if (aggStrValues[a] != null) aggStrValues[a][gid] = null;
                } else if (fn == BoundExpr.AggSpec.AggFunc.MAX) {
                    if (doubleStates[a] != null) doubleStates[a][gid] = Double.NEGATIVE_INFINITY;
                    else if (longStates[a] != null) longStates[a][gid] = Long.MIN_VALUE;
                    else if (intStates[a] != null) intStates[a][gid] = Integer.MIN_VALUE;
                    else if (boolStates[a] != null) boolStates[a][gid] = 0;
                    else if (aggStrValues[a] != null) aggStrValues[a][gid] = null;
                } else {
                    if (doubleStates[a] != null) doubleStates[a][gid] = 0.0;
                    if (longStates[a] != null) longStates[a][gid] = 0L;
                }
            }
        }

        int lookupOrInsertOneInt(int k, int h) {
            if (keyIsNull[0] != null) return lookupOrInsertOneIntNullSafe(k, h);
            int s = h & slotMask;
            int[] k0 = intKeys[0];
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (k0[gid] == k) return gid;
                s = (s + 1) & slotMask;
            }
            if ((groupCount + 1) * 2 >= slots.length) {
                rehash(slots.length * 2);
                s = h & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int found = groupCount++;
            ensureGroupCount(groupCount);
            slots[s] = found;
            hashes[found] = h;
            intKeys[0][found] = k;
            initAggRow(found);
            return found;
        }

        int lookupOrInsertOneIntNullSafe(int k, int h) {
            int s = h & slotMask;
            int[] k0 = intKeys[0];
            boolean[] n0 = keyIsNull[0];
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (!n0[gid] && k0[gid] == k) return gid;
                s = (s + 1) & slotMask;
            }
            if ((groupCount + 1) * 2 >= slots.length) {
                rehash(slots.length * 2);
                s = h & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int found = groupCount++;
            ensureGroupCount(groupCount);
            slots[s] = found;
            hashes[found] = h;
            intKeys[0][found] = k;
            initAggRow(found);
            return found;
        }

        int lookupOrInsertNullOneInt() {
            int h = NULL_ONE_INT_HASH;
            int s = h & slotMask;
            boolean[] n0 = keyIsNull[0];
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (n0 != null && n0[gid]) return gid;
                s = (s + 1) & slotMask;
            }
            if ((groupCount + 1) * 2 >= slots.length) {
                rehash(slots.length * 2);
                s = h & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int found = groupCount++;
            ensureGroupCount(groupCount);
            slots[s] = found;
            hashes[found] = h;
            markKeyNull(0, found);
            initAggRow(found);
            return found;
        }

        @Override
        public void sink(DataChunk chunk) {
            int n = chunk.size();
            if (n == 0) return;

            if (canonStrEligible && !canonInitialized) initCanonKeyDictsIfNeeded(chunk);
            if (!canonBound) bindCanonIfNeeded();
            prepareSumNulls(chunk);

            if (isScalar) {
                sinkScalar(chunk, n);
            } else if (isOneInt) {
                sinkOneInt(chunk, n);
            } else if (isOneLong) {
                sinkOneLong(chunk, n);
            } else if (isTwoInt) {
                sinkTwoInt(chunk, n);
            } else if (isThreeInt) {
                sinkThreeInt(chunk, n);
            } else if (isIntLong) {
                sinkIntLong(chunk, n);
            } else if (hasCanonKeyDicts) {
                sinkWithCanon(chunk, n);
            } else if (isTwoStr && sinkTwoDictStrings(chunk, n)) {
                // handled via zero-hash dictionary direct lookup
            } else if (isDictMixedEligible && sinkDictMixed(chunk, n)) {
                // handled via canonical-dictionary integer open-addressing
            } else if (isStrInt) {
                sinkStrInt(chunk, n);
            } else if (isOneStr && sinkOneDictString(chunk, n)) {
                // handled via zero-hash dictionary direct lookup
            } else if (isOneStr && sinkOneFlatString(chunk, n)) {
                // handled via flat-string open-addressing
            } else {
                sinkGeneral(chunk, n);
            }
        }

        int[][] resolveCanonCodesForChunk(DataChunk chunk, int n, int[] idx,
                                          byte[][][] lastDictCache, int[][] localToGlobalCache, int[][] scratchOut) {
            for (int g = 0; g < gCount; g++) {
                SharedStrDict dict = canonKeyDicts[g];
                if (dict == null) continue;
                int col = groupKeyCols[g];
                StringColumnVector sv = (StringColumnVector) chunk.vectors[col];
                int[] out = scratchOut[col];
                int need = Math.max(VectorConstants.STANDARD_VECTOR_SIZE, sv.capacity);
                if (out == null || out.length < need) {
                    out = new int[need];
                    scratchOut[col] = out;
                }
                boolean allValid = sv.validity.allValid;
                if (sv.isDictionaryEncoded) {
                    byte[][] dv = sv.dictValues;
                    int ds = sv.dictSize;
                    int[] map = localToGlobalCache[g];
                    if (lastDictCache[g] != dv || map == null || map.length < ds) {
                        map = new int[Math.max(1, ds)];
                        Arrays.fill(map, -1);
                        lastDictCache[g] = dv;
                        localToGlobalCache[g] = map;
                    }
                    int[] codes = sv.dictCodes;
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        if (!allValid && !sv.validity.isValid(r)) continue;
                        int c = codes[r];
                        int gid = map[c];
                        if (gid == -1) {
                            byte[] b = dv[c];
                            long h = StringColumnVector.hashBytes(b, 0, b.length);
                            gid = dict.intern(b, 0, b.length, h);
                            map[c] = gid;
                        }
                        out[r] = gid;
                    }
                } else {
                    byte[] bytes = sv.bytes;
                    int[] offs = sv.offsets;
                    int[] lens = sv.lengths;
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        if (!allValid && !sv.validity.isValid(r)) continue;
                        int off = offs[r];
                        int len = lens[r];
                        long h = StringColumnVector.hashBytes(bytes, off, len);
                        out[r] = dict.intern(bytes, off, len, h);
                    }
                }
            }
            return scratchOut;
        }

        private void sinkWithCanon(DataChunk chunk, int n) {
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            if (lastSharedDict == null) {
                lastSharedDict = new byte[gCount][][];
                sharedCodeMap = new int[gCount][];
                canonScratch = new int[inputTypes.length][];
            }
            int[][] canonByInputCol = resolveCanonCodesForChunk(chunk, n, idx, lastSharedDict, sharedCodeMap, canonScratch);
            long[] preHashes = computeGeneralChunkHashesWithCanon(chunk, n, idx, canonByInputCol);
            ensureGids(n);
            int[] gids = gidsScratch;

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                long h = preHashes[i];
                int s = ((int) h) & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (hashes[gid] == h && keysEqualChunkWithCanon(gid, chunk, r, canonByInputCol)) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & slotMask;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= slots.length) {
                        rehash(slots.length * 2);
                        s = ((int) h) & slotMask;
                        while (slots[s] != -1) s = (s + 1) & slotMask;
                    }
                    found = groupCount++;
                    ensureGroupCount(groupCount);
                    slots[s] = found;
                    hashes[found] = h;
                    storeChunkKeysWithCanon(found, chunk, r, canonByInputCol);
                    initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBatch(chunk, n, idx, gids);
        }

        private boolean keysEqualChunkWithCanon(int gid, DataChunk chunk, int row, int[][] canonByInputCol) {
            for (int g = 0; g < gCount; g++) {
                int col = groupKeyCols[g];
                ColumnVector v = chunk.vectors[col];
                boolean kNull = keyIsNull[g] != null && keyIsNull[g][gid];
                boolean cNull = !v.validity.allValid && !v.validity.isValid(row);
                if (kNull || cNull) {
                    if (kNull != cNull) return false;
                    continue;
                }
                if (isCanonStr(g)) {
                    if (intKeys[g][gid] != canonByInputCol[col][row]) return false;
                    continue;
                }
                boolean eq = switch (groupTypes[g]) {
                    case INTEGER, DATE -> intKeys[g][gid] == ((IntColumnVector) v).data[row];
                    case BIGINT -> longKeys[g][gid] == ((LongColumnVector) v).data[row];
                    case DOUBLE -> {
                        double a = doubleKeys[g][gid];
                        double b = ((DoubleColumnVector) v).data[row];
                        yield a == b || (Double.isNaN(a) && Double.isNaN(b));
                    }
                    case BOOLEAN -> boolKeys[g][gid] == ((BooleanColumnVector) v).data[row];
                    case VARCHAR -> {
                        StringColumnVector sv = (StringColumnVector) v;
                        yield stringEqualsBytes(g, gid, sv.getBytesRef(row), sv.getOffset(row), sv.getLength(row));
                    }
                };
                if (!eq) return false;
            }
            return true;
        }

        private void storeChunkKeysWithCanon(int gid, DataChunk chunk, int row, int[][] canonByInputCol) {
            for (int g = 0; g < gCount; g++) {
                int col = groupKeyCols[g];
                ColumnVector v = chunk.vectors[col];
                if (!v.validity.allValid && !v.validity.isValid(row)) {
                    markKeyNull(g, gid);
                    continue;
                }
                if (isCanonStr(g)) {
                    intKeys[g][gid] = canonByInputCol[col][row];
                    continue;
                }
                switch (groupTypes[g]) {
                    case INTEGER, DATE -> intKeys[g][gid] = ((IntColumnVector) v).data[row];
                    case BIGINT -> longKeys[g][gid] = ((LongColumnVector) v).data[row];
                    case DOUBLE -> doubleKeys[g][gid] = ((DoubleColumnVector) v).data[row];
                    case BOOLEAN -> boolKeys[g][gid] = ((BooleanColumnVector) v).data[row];
                    case VARCHAR -> {
                        StringColumnVector sv = (StringColumnVector) v;
                        storeStringKey(g, gid, sv.getBytesRef(row), sv.getOffset(row), sv.getLength(row));
                    }
                }
            }
        }

        void sinkThreeIntDirect(int[] k0s, int[] k1s, int[] k2s, int[] hs, double[] vs, int len) {
            long[] r3 = row3;
            if (isNoAggs) {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], k1 = k1s[i], k2 = k2s[i], h = hs[i];
                    long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
                    long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
                    int s = h & slotMask;
                    boolean found = false;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        int off = gid << 1;
                        if (r3[off] == pk01 && r3[off + 1] == pk2h) { found = true; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            r3 = row3;
                        }
                        slots[s] = ng;
                        int off = ng << 1;
                        r3[off] = pk01;
                        r3[off + 1] = pk2h;
                    }
                }
                return;
            }
            if (isSingleCountStar) {
                long[] cs = countStates[0];
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], k1 = k1s[i], k2 = k2s[i], h = hs[i];
                    long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
                    long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        int off = gid << 1;
                        if (r3[off] == pk01 && r3[off + 1] == pk2h) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            r3 = row3;
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        int off = found << 1;
                        r3[off] = pk01;
                        r3[off + 1] = pk2h;
                        cs[found] = 1L;
                        continue;
                    }
                    cs[found]++;
                }
                return;
            }
            double[] ds = doubleStates[0];
            long[] cs = countStates[0];
            if (cs != null) {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], k1 = k1s[i], k2 = k2s[i], h = hs[i];
                    long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
                    long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        int off = gid << 1;
                        if (r3[off] == pk01 && r3[off + 1] == pk2h) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            r3 = row3;
                            ds = doubleStates[0];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        int off = found << 1;
                        r3[off] = pk01;
                        r3[off + 1] = pk2h;
                        ds[found] = vs[i];
                        cs[found] = 1L;
                        continue;
                    }
                    ds[found] += vs[i];
                    cs[found]++;
                }
            } else {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], k1 = k1s[i], k2 = k2s[i], h = hs[i];
                    long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
                    long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        int off = gid << 1;
                        if (r3[off] == pk01 && r3[off + 1] == pk2h) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            r3 = row3;
                            ds = doubleStates[0];
                        }
                        slots[s] = found;
                        int off = found << 1;
                        r3[off] = pk01;
                        r3[off + 1] = pk2h;
                        ds[found] = vs[i];
                        continue;
                    }
                    ds[found] += vs[i];
                }
            }
        }

        void sinkTwoIntDirect(int[] k0s, int[] k1s, int[] hs, double[] vs, int len) {
            int[] ik0 = intKeys[0], ik1 = intKeys[1];
            if (isNoAggs) {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], k1 = k1s[i], h = hs[i];
                    int s = h & slotMask;
                    boolean found = false;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && ik1[gid] == k1) { found = true; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            ik1 = intKeys[1];
                        }
                        slots[s] = ng;
                        hashes[ng] = h;
                        ik0[ng] = k0;
                        ik1[ng] = k1;
                    }
                }
                return;
            }
            if (isSingleCountStar) {
                long[] cs = countStates[0];
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], k1 = k1s[i], h = hs[i];
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && ik1[gid] == k1) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            ik1 = intKeys[1];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        ik1[found] = k1;
                        cs[found] = 1L;
                        continue;
                    }
                    cs[found]++;
                }
                return;
            }
            double[] ds = doubleStates[0];
            long[] cs = countStates[0];
            if (cs != null) {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], k1 = k1s[i], h = hs[i];
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && ik1[gid] == k1) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            ik1 = intKeys[1];
                            ds = doubleStates[0];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        ik1[found] = k1;
                        ds[found] = vs[i];
                        cs[found] = 1L;
                        continue;
                    }
                    ds[found] += vs[i];
                    cs[found]++;
                }
            } else {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], k1 = k1s[i], h = hs[i];
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && ik1[gid] == k1) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            ik1 = intKeys[1];
                            ds = doubleStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        ik1[found] = k1;
                        ds[found] = vs[i];
                        continue;
                    }
                    ds[found] += vs[i];
                }
            }
        }

        void sinkOneIntDirect(int[] k0s, int[] hs, double[] vs, int len) {
            int[] ik0 = intKeys[0];
            if (isNoAggs) {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], h = hs[i];
                    int s = h & slotMask;
                    boolean found = false;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0) { found = true; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                        }
                        slots[s] = ng;
                        hashes[ng] = h;
                        ik0[ng] = k0;
                    }
                }
                return;
            }
            if (isSingleCountStar) {
                long[] cs = countStates[0];
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], h = hs[i];
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        cs[found] = 1L;
                        continue;
                    }
                    cs[found]++;
                }
                return;
            }
            double[] ds = doubleStates[0];
            long[] cs = countStates[0];
            if (cs != null) {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], h = hs[i];
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            ds = doubleStates[0];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        ds[found] = vs[i];
                        cs[found] = 1L;
                        continue;
                    }
                    ds[found] += vs[i];
                    cs[found]++;
                }
            } else {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], h = hs[i];
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            ds = doubleStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        ds[found] = vs[i];
                        continue;
                    }
                    ds[found] += vs[i];
                }
            }
        }

        private void sinkOneLong(DataChunk chunk, int n) {
            if (keyIsNull[0] != null || !chunk.vectors[groupKeyCols[0]].validity.allValid) {
                sinkGeneral(chunk, n);
                return;
            }
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            long[] keyData = ((LongColumnVector) chunk.vectors[groupKeyCols[0]]).data;

            if (isNoAggs) {
                long[] k0 = longKeys[0];
                for (int i = 0; i < n; i++) {
                    long k = keyData[idx != null ? idx[i] : i];
                    long h = HashJoinTable.mix64(k);
                    int s = ((int) h) & slotMask;
                    boolean found = false;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (k0[gid] == k) {
                            found = true;
                            break;
                        }
                        s = (s + 1) & slotMask;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = ((int) h) & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            k0 = longKeys[0];
                        }
                        slots[s] = ng;
                        hashes[ng] = h;
                        k0[ng] = k;
                    }
                }
                return;
            }

            if (isSingleCountStar) {
                long[] k0 = longKeys[0];
                long[] cs = countStates[0];
                for (int i = 0; i < n; i++) {
                    long k = keyData[idx != null ? idx[i] : i];
                    long h = HashJoinTable.mix64(k);
                    int s = ((int) h) & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (k0[gid] == k) {
                            found = gid;
                            break;
                        }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = ((int) h) & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            k0 = longKeys[0];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        k0[found] = k;
                        cs[found] = 1L;
                        continue;
                    }
                    cs[found]++;
                }
                return;
            }

            if (isSingleSumDouble && chunk.vectors[aggArgCols[0]].validity.allValid) {
                double[] vd = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                long[] k0 = longKeys[0];
                double[] ds = doubleStates[0];
                long[] cs = countStates[0];
                if (cs != null) {
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        long k = keyData[r];
                        long h = HashJoinTable.mix64(k);
                        int s = ((int) h) & slotMask;
                        int found = -1;
                        while (true) {
                            int gid = slots[s];
                            if (gid == -1) break;
                            if (k0[gid] == k) {
                                found = gid;
                                break;
                            }
                            s = (s + 1) & slotMask;
                        }
                        if (found == -1) {
                            if ((groupCount + 1) * 2 >= slots.length) {
                                rehash(slots.length * 2);
                                s = ((int) h) & slotMask;
                                while (slots[s] != -1) s = (s + 1) & slotMask;
                            }
                            found = groupCount++;
                            if (groupCount > capacity) {
                                ensureGroupCount(groupCount);
                                k0 = longKeys[0];
                                ds = doubleStates[0];
                                cs = countStates[0];
                            }
                            slots[s] = found;
                            hashes[found] = h;
                            k0[found] = k;
                            ds[found] = vd[r];
                            cs[found] = 1L;
                            continue;
                        }
                        ds[found] += vd[r];
                        cs[found]++;
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        long k = keyData[r];
                        long h = HashJoinTable.mix64(k);
                        int s = ((int) h) & slotMask;
                        int found = -1;
                        while (true) {
                            int gid = slots[s];
                            if (gid == -1) break;
                            if (k0[gid] == k) {
                                found = gid;
                                break;
                            }
                            s = (s + 1) & slotMask;
                        }
                        if (found == -1) {
                            if ((groupCount + 1) * 2 >= slots.length) {
                                rehash(slots.length * 2);
                                s = ((int) h) & slotMask;
                                while (slots[s] != -1) s = (s + 1) & slotMask;
                            }
                            found = groupCount++;
                            if (groupCount > capacity) {
                                ensureGroupCount(groupCount);
                                k0 = longKeys[0];
                                ds = doubleStates[0];
                            }
                            slots[s] = found;
                            hashes[found] = h;
                            k0[found] = k;
                            ds[found] = vd[r];
                            continue;
                        }
                        ds[found] += vd[r];
                    }
                }
                return;
            }

            ensureGids(n);
            int[] gids = gidsScratch;
            long[] k0 = longKeys[0];
            for (int i = 0; i < n; i++) {
                long k = keyData[idx != null ? idx[i] : i];
                long h = HashJoinTable.mix64(k);
                int s = ((int) h) & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (k0[gid] == k) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & slotMask;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= slots.length) {
                        rehash(slots.length * 2);
                        s = ((int) h) & slotMask;
                        while (slots[s] != -1) s = (s + 1) & slotMask;
                    }
                    found = groupCount++;
                    if (groupCount > capacity) {
                        ensureGroupCount(groupCount);
                        k0 = longKeys[0];
                    }
                    slots[s] = found;
                    hashes[found] = h;
                    k0[found] = k;
                    initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBatch(chunk, n, idx, gids);
        }

        void sinkOneLongNoAggsDirect(long[] k0s, long[] hs, int len) {
            long[] lk0 = longKeys[0];
            boolean[] n0 = keyIsNull[0];
            int[] sl = slots;
            int sm = slotMask;
            if (n0 == null) {
                for (int i = 0; i < len; i++) {
                    long k = k0s[i];
                    long h = hs[i];
                    int s = ((int) h) & sm;
                    boolean found = false;
                    while (true) {
                        int gid = sl[s];
                        if (gid == -1) break;
                        if (lk0[gid] == k) {
                            found = true;
                            break;
                        }
                        s = (s + 1) & sm;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= sl.length) {
                            rehash(sl.length * 2);
                            sl = slots;
                            sm = slotMask;
                            s = ((int) h) & sm;
                            while (sl[s] != -1) s = (s + 1) & sm;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            lk0 = longKeys[0];
                        }
                        sl[s] = ng;
                        hashes[ng] = h;
                        lk0[ng] = k;
                    }
                }
            } else {
                for (int i = 0; i < len; i++) {
                    long k = k0s[i];
                    long h = hs[i];
                    int s = ((int) h) & sm;
                    boolean found = false;
                    while (true) {
                        int gid = sl[s];
                        if (gid == -1) break;
                        if (!n0[gid] && lk0[gid] == k) {
                            found = true;
                            break;
                        }
                        s = (s + 1) & sm;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= sl.length) {
                            rehash(sl.length * 2);
                            sl = slots;
                            sm = slotMask;
                            s = ((int) h) & sm;
                            while (sl[s] != -1) s = (s + 1) & sm;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            lk0 = longKeys[0];
                            n0 = keyIsNull[0];
                        }
                        sl[s] = ng;
                        hashes[ng] = h;
                        lk0[ng] = k;
                    }
                }
            }
        }

        void sinkIntLongNoAggsDirect(int[] k0s, long[] k1s, long[] hs, int len) {
            int[] ik0 = intKeys[0];
            long[] lk1 = longKeys[1];
            boolean[] n0 = keyIsNull[0];
            boolean[] n1 = keyIsNull[1];
            int[] sl = slots;
            int sm = slotMask;
            if (n0 == null && n1 == null) {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i];
                    long k1 = k1s[i];
                    long h = hs[i];
                    int s = ((int) h) & sm;
                    boolean found = false;
                    while (true) {
                        int gid = sl[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && lk1[gid] == k1) {
                            found = true;
                            break;
                        }
                        s = (s + 1) & sm;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= sl.length) {
                            rehash(sl.length * 2);
                            sl = slots;
                            sm = slotMask;
                            s = ((int) h) & sm;
                            while (sl[s] != -1) s = (s + 1) & sm;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            lk1 = longKeys[1];
                        }
                        sl[s] = ng;
                        hashes[ng] = h;
                        ik0[ng] = k0;
                        lk1[ng] = k1;
                    }
                }
            } else {
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i];
                    long k1 = k1s[i];
                    long h = hs[i];
                    int s = ((int) h) & sm;
                    boolean found = false;
                    while (true) {
                        int gid = sl[s];
                        if (gid == -1) break;
                        if ((n0 == null || !n0[gid]) && (n1 == null || !n1[gid])
                                && ik0[gid] == k0 && lk1[gid] == k1) {
                            found = true;
                            break;
                        }
                        s = (s + 1) & sm;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= sl.length) {
                            rehash(sl.length * 2);
                            sl = slots;
                            sm = slotMask;
                            s = ((int) h) & sm;
                            while (sl[s] != -1) s = (s + 1) & sm;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            lk1 = longKeys[1];
                            n0 = keyIsNull[0];
                            n1 = keyIsNull[1];
                        }
                        sl[s] = ng;
                        hashes[ng] = h;
                        ik0[ng] = k0;
                        lk1[ng] = k1;
                    }
                }
            }
        }

        private void sinkIntLong(DataChunk chunk, int n) {
            if (keyIsNull[0] != null || keyIsNull[1] != null
                    || !chunk.vectors[groupKeyCols[0]].validity.allValid
                    || !chunk.vectors[groupKeyCols[1]].validity.allValid) {
                sinkGeneral(chunk, n);
                return;
            }
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
            long[] d1 = ((LongColumnVector) chunk.vectors[groupKeyCols[1]]).data;

            if (isNoAggs) {
                int[] ik0 = intKeys[0];
                long[] lk1 = longKeys[1];
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r];
                    long k1 = d1[r];
                    long h = hashIntLong(k0, k1);
                    int s = ((int) h) & slotMask;
                    boolean found = false;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && lk1[gid] == k1) {
                            found = true;
                            break;
                        }
                        s = (s + 1) & slotMask;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = ((int) h) & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            lk1 = longKeys[1];
                        }
                        slots[s] = ng;
                        hashes[ng] = h;
                        ik0[ng] = k0;
                        lk1[ng] = k1;
                    }
                }
                return;
            }

            if (isSingleCountStar) {
                int[] ik0 = intKeys[0];
                long[] lk1 = longKeys[1];
                long[] cs = countStates[0];
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r];
                    long k1 = d1[r];
                    long h = hashIntLong(k0, k1);
                    int s = ((int) h) & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && lk1[gid] == k1) {
                            found = gid;
                            break;
                        }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = ((int) h) & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            lk1 = longKeys[1];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        lk1[found] = k1;
                        cs[found] = 1L;
                        continue;
                    }
                    cs[found]++;
                }
                return;
            }

            ensureGids(n);
            int[] gids = gidsScratch;
            int[] ik0 = intKeys[0];
            long[] lk1 = longKeys[1];
            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int k0 = d0[r];
                long k1 = d1[r];
                long h = hashIntLong(k0, k1);
                int s = ((int) h) & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (ik0[gid] == k0 && lk1[gid] == k1) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & slotMask;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= slots.length) {
                        rehash(slots.length * 2);
                        s = ((int) h) & slotMask;
                        while (slots[s] != -1) s = (s + 1) & slotMask;
                    }
                    found = groupCount++;
                    if (groupCount > capacity) {
                        ensureGroupCount(groupCount);
                        ik0 = intKeys[0];
                        lk1 = longKeys[1];
                    }
                    slots[s] = found;
                    hashes[found] = h;
                    ik0[found] = k0;
                    lk1[found] = k1;
                    initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBatch(chunk, n, idx, gids);
        }

        private void initMixedIndex() {
            int cap = Math.max(64, Integer.highestOneBit(capacity * 2 - 1) << 1);
            mixedSlots = new int[cap];
            Arrays.fill(mixedSlots, -1);
            mixedSlotMask = cap - 1;
            mixedHashes = new int[capacity];
            mixedK0 = new int[capacity];
            mixedK1 = new int[capacity];
            if (gCount == 3) mixedK2 = new int[capacity];
            canonDicts = new CanonDict[gCount];
            for (int g = 0; g < gCount; g++) {
                if (groupTypes[g] == DataType.VARCHAR) {
                    canonDicts[g] = new CanonDict();
                }
            }
        }

        private void rehashMixed(int newCap) {
            int[] ns = new int[newCap];
            Arrays.fill(ns, -1);
            int mask = newCap - 1;
            for (int g = 0; g < mixedSyncedGroupCount; g++) {
                int s = mixedHashes[g] & mask;
                while (ns[s] != -1) s = (s + 1) & mask;
                ns[s] = g;
            }
            mixedSlots = ns;
            mixedSlotMask = mask;
        }

        private boolean sinkDictMixed(DataChunk chunk, int n) {
            if (mixedSyncedGroupCount != groupCount || hasAnyNullKeyState() || chunkHasNullKeys(chunk)) {
                return false;
            }
            for (int g = 0; g < gCount; g++) {
                if (groupTypes[g] == DataType.VARCHAR) {
                    StringColumnVector sv = (StringColumnVector) chunk.vectors[groupKeyCols[g]];
                    if (!sv.isDictionaryEncoded || sv.dictSize > 8192) return false;
                }
            }
            if (mixedSlots == null) {
                initMixedIndex();
            }

            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            ensureGids(n);
            int[] gids = gidsScratch;

            boolean isStr0 = (groupTypes[0] == DataType.VARCHAR);
            boolean isStr1 = (groupTypes[1] == DataType.VARCHAR);
            int[] int0 = isStr0 ? null : ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
            int[] int1 = isStr1 ? null : ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;
            StringColumnVector sv0 = isStr0 ? (StringColumnVector) chunk.vectors[groupKeyCols[0]] : null;
            StringColumnVector sv1 = isStr1 ? (StringColumnVector) chunk.vectors[groupKeyCols[1]] : null;
            int[] codes0 = isStr0 ? sv0.dictCodes : null;
            int[] codes1 = isStr1 ? sv1.dictCodes : null;
            int[] map0 = isStr0 ? canonDicts[0].prepare(sv0) : null;
            int[] map1 = isStr1 ? canonDicts[1].prepare(sv1) : null;
            byte[][] dv0 = isStr0 ? sv0.dictValues : null;
            byte[][] dv1 = isStr1 ? sv1.dictValues : null;

            int[] mslots = mixedSlots;
            int mmask = mixedSlotMask;
            int[] mk0 = mixedK0;
            int[] mk1 = mixedK1;

            if (gCount == 2) {
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0;
                    if (isStr0) {
                        int c = codes0[r];
                        k0 = map0[c];
                        if (k0 == -1) {
                            k0 = canonDicts[0].intern(dv0[c]);
                            map0[c] = k0;
                        }
                    } else {
                        k0 = int0[r];
                    }
                    int k1;
                    if (isStr1) {
                        int c = codes1[r];
                        k1 = map1[c];
                        if (k1 == -1) {
                            k1 = canonDicts[1].intern(dv1[c]);
                            map1[c] = k1;
                        }
                    } else {
                        k1 = int1[r];
                    }
                    int mh = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1));
                    int ms = mh & mmask;
                    int found = -1;
                    while (true) {
                        int gid = mslots[ms];
                        if (gid == -1) break;
                        if (mk0[gid] == k0 && mk1[gid] == k1) {
                            found = gid;
                            break;
                        }
                        ms = (ms + 1) & mmask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= mslots.length) {
                            rehashMixed(mslots.length * 2);
                            mslots = mixedSlots;
                            mmask = mixedSlotMask;
                            ms = mh & mmask;
                            while (mslots[ms] != -1) ms = (ms + 1) & mmask;
                        }
                        long ph = hashChunkKeys(chunk, r);
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                        }
                        int ps = ((int) ph) & slotMask;
                        while (slots[ps] != -1) ps = (ps + 1) & slotMask;
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            mk0 = mixedK0;
                            mk1 = mixedK1;
                        }
                        slots[ps] = found;
                        hashes[found] = ph;
                        storeChunkKeys(found, chunk, r);
                        initAggRow(found);

                        mslots[ms] = found;
                        mixedHashes[found] = mh;
                        mk0[found] = k0;
                        mk1[found] = k1;
                        mixedSyncedGroupCount = groupCount;
                    }
                    gids[i] = found;
                }
            } else {
                boolean isStr2 = (groupTypes[2] == DataType.VARCHAR);
                int[] int2 = isStr2 ? null : ((IntColumnVector) chunk.vectors[groupKeyCols[2]]).data;
                StringColumnVector sv2 = isStr2 ? (StringColumnVector) chunk.vectors[groupKeyCols[2]] : null;
                int[] codes2 = isStr2 ? sv2.dictCodes : null;
                int[] map2 = isStr2 ? canonDicts[2].prepare(sv2) : null;
                byte[][] dv2 = isStr2 ? sv2.dictValues : null;
                int[] mk2 = mixedK2;

                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0;
                    if (isStr0) {
                        int c = codes0[r];
                        k0 = map0[c];
                        if (k0 == -1) {
                            k0 = canonDicts[0].intern(dv0[c]);
                            map0[c] = k0;
                        }
                    } else {
                        k0 = int0[r];
                    }
                    int k1;
                    if (isStr1) {
                        int c = codes1[r];
                        k1 = map1[c];
                        if (k1 == -1) {
                            k1 = canonDicts[1].intern(dv1[c]);
                            map1[c] = k1;
                        }
                    } else {
                        k1 = int1[r];
                    }
                    int k2;
                    if (isStr2) {
                        int c = codes2[r];
                        k2 = map2[c];
                        if (k2 == -1) {
                            k2 = canonDicts[2].intern(dv2[c]);
                            map2[c] = k2;
                        }
                    } else {
                        k2 = int2[r];
                    }
                    int mh = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
                    int ms = mh & mmask;
                    int found = -1;
                    while (true) {
                        int gid = mslots[ms];
                        if (gid == -1) break;
                        if (mk0[gid] == k0 && mk1[gid] == k1 && mk2[gid] == k2) {
                            found = gid;
                            break;
                        }
                        ms = (ms + 1) & mmask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= mslots.length) {
                            rehashMixed(mslots.length * 2);
                            mslots = mixedSlots;
                            mmask = mixedSlotMask;
                            ms = mh & mmask;
                            while (mslots[ms] != -1) ms = (ms + 1) & mmask;
                        }
                        long ph = hashChunkKeys(chunk, r);
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                        }
                        int ps = ((int) ph) & slotMask;
                        while (slots[ps] != -1) ps = (ps + 1) & slotMask;
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            mk0 = mixedK0;
                            mk1 = mixedK1;
                            mk2 = mixedK2;
                        }
                        slots[ps] = found;
                        hashes[found] = ph;
                        storeChunkKeys(found, chunk, r);
                        initAggRow(found);

                        mslots[ms] = found;
                        mixedHashes[found] = mh;
                        mk0[found] = k0;
                        mk1[found] = k1;
                        mk2[found] = k2;
                        mixedSyncedGroupCount = groupCount;
                    }
                    gids[i] = found;
                }
            }
            accumulateBatch(chunk, n, idx, gids);
            return true;
        }

        private static int nextPow2(int v) {
            if (v <= 4) return 4;
            return Integer.highestOneBit(v - 1) << 1;
        }

        private void tryInitDirectTwoInt(int[] d0, int[] d1, int[] idx, int n) {
            intDirectTried = true;
            if (n <= 0) return;
            int min0 = Integer.MAX_VALUE, max0 = Integer.MIN_VALUE;
            int min1 = Integer.MAX_VALUE, max1 = Integer.MIN_VALUE;
            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int v0 = d0[r], v1 = d1[r];
                if (v0 < min0) min0 = v0;
                if (v0 > max0) max0 = v0;
                if (v1 < min1) min1 = v1;
                if (v1 > max1) max1 = v1;
            }
            long span0 = (long) max0 - (long) min0;
            long span1 = (long) max1 - (long) min1;
            if (span0 > 4096L || span1 > 4096L) return;
            int b0 = (min0 >= 0 && max0 < 1024) ? 0 : min0;
            int b1 = (min1 >= 0 && max1 < 1024) ? 0 : min1;
            int len0 = nextPow2((int) Math.min(4096L, ((long) max0 - b0 + 1L) * 2L));
            int len1 = nextPow2((int) Math.min(4096L, ((long) max1 - b1 + 1L) * 2L));
            if ((long) len0 * len1 > 65_536L) {
                len0 = nextPow2((int) ((long) max0 - b0 + 1L));
                len1 = nextPow2((int) ((long) max1 - b1 + 1L));
                if ((long) len0 * len1 > 65_536L) return;
            }
            intDirectMap = new int[len0 * len1];
            Arrays.fill(intDirectMap, -1);
            directBase0 = b0;
            directBase1 = b1;
            directInv0 = ~(len0 - 1);
            directInv1 = ~(len1 - 1);
            directShift1 = Integer.numberOfTrailingZeros(len1);
        }

        private int lookupOrInsertTwoInt(int k0, int k1) {
            int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1));
            int s = h & slotMask;
            int[] ik0 = intKeys[0], ik1 = intKeys[1];
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (ik0[gid] == k0 && ik1[gid] == k1) return gid;
                s = (s + 1) & slotMask;
            }
            if ((groupCount + 1) * 2 >= slots.length) {
                rehash(slots.length * 2);
                s = h & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int found = groupCount++;
            ensureGroupCount(groupCount);
            slots[s] = found;
            hashes[found] = h;
            intKeys[0][found] = k0;
            intKeys[1][found] = k1;
            if (hasMinMax) initAggRow(found);
            return found;
        }

        private void tryInitDirectThreeInt(int[] d0, int[] d1, int[] d2, int[] idx, int n) {
            intDirectTried = true;
            if (n <= 0) return;
            int min0 = Integer.MAX_VALUE, max0 = Integer.MIN_VALUE;
            int min1 = Integer.MAX_VALUE, max1 = Integer.MIN_VALUE;
            int min2 = Integer.MAX_VALUE, max2 = Integer.MIN_VALUE;
            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int v0 = d0[r], v1 = d1[r], v2 = d2[r];
                if (v0 < min0) min0 = v0;
                if (v0 > max0) max0 = v0;
                if (v1 < min1) min1 = v1;
                if (v1 > max1) max1 = v1;
                if (v2 < min2) min2 = v2;
                if (v2 > max2) max2 = v2;
            }
            long span0 = (long) max0 - (long) min0;
            long span1 = (long) max1 - (long) min1;
            long span2 = (long) max2 - (long) min2;
            if (span0 > 1024L || span1 > 1024L || span2 > 1024L) return;
            int b0 = (min0 >= 0 && max0 < 256) ? 0 : min0;
            int b1 = (min1 >= 0 && max1 < 256) ? 0 : min1;
            int b2 = (min2 >= 0 && max2 < 256) ? 0 : min2;
            int len0 = nextPow2((int) Math.min(1024L, ((long) max0 - b0 + 1L) * 2L));
            int len1 = nextPow2((int) Math.min(1024L, ((long) max1 - b1 + 1L) * 2L));
            int len2 = nextPow2((int) Math.min(1024L, ((long) max2 - b2 + 1L) * 2L));
            if ((long) len0 * len1 * len2 > 65_536L) {
                len0 = nextPow2((int) ((long) max0 - b0 + 1L));
                len1 = nextPow2((int) ((long) max1 - b1 + 1L));
                len2 = nextPow2((int) ((long) max2 - b2 + 1L));
                if ((long) len0 * len1 * len2 > 65_536L) return;
            }
            intDirectMap = new int[len0 * len1 * len2];
            Arrays.fill(intDirectMap, -1);
            directBase0 = b0;
            directBase1 = b1;
            directBase2 = b2;
            directInv0 = ~(len0 - 1);
            directInv1 = ~(len1 - 1);
            directInv2 = ~(len2 - 1);
            directShift1 = Integer.numberOfTrailingZeros(len2);
            directShift0 = Integer.numberOfTrailingZeros(len1) + directShift1;
        }

        private int lookupOrInsertThreeInt(int k0, int k1, int k2) {
            int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
            long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
            long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
            int s = h & slotMask;
            long[] r3 = row3;
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                int off = gid << 1;
                if (r3[off] == pk01 && r3[off + 1] == pk2h) return gid;
                s = (s + 1) & slotMask;
            }
            if ((groupCount + 1) * 2 >= slots.length) {
                rehash(slots.length * 2);
                s = h & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int found = groupCount++;
            ensureGroupCount(groupCount);
            slots[s] = found;
            int off = found << 1;
            row3[off] = pk01;
            row3[off + 1] = pk2h;
            if (hasMinMax) initAggRow(found);
            return found;
        }

        private void sinkTwoInt(DataChunk chunk, int n) {
            if (keyIsNull[0] != null || keyIsNull[1] != null
                    || !chunk.vectors[groupKeyCols[0]].validity.allValid
                    || !chunk.vectors[groupKeyCols[1]].validity.allValid) {
                sinkGeneral(chunk, n);
                return;
            }
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
            int[] d1 = ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;

            if (!intDirectTried) {
                tryInitDirectTwoInt(d0, d1, idx, n);
            }
            if (intDirectMap != null) {
                int[] dm = intDirectMap;
                int b0 = directBase0, b1 = directBase1;
                int inv0 = directInv0, inv1 = directInv1, sh1 = directShift1;
                if (isSingleCountStar) {
                    long[] cs = countStates[0];
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int k0 = d0[r], k1 = d1[r];
                        int s0 = k0 - b0, s1 = k1 - b1;
                        int gid;
                        if (((s0 & inv0) | (s1 & inv1)) == 0) {
                            int flat = (s0 << sh1) | s1;
                            gid = dm[flat];
                            if (gid == -1) {
                                gid = lookupOrInsertTwoInt(k0, k1);
                                dm[flat] = gid;
                                cs = countStates[0];
                            }
                        } else {
                            gid = lookupOrInsertTwoInt(k0, k1);
                            cs = countStates[0];
                        }
                        cs[gid]++;
                    }
                    return;
                }
                if (isSingleSumDouble && chunk.vectors[aggArgCols[0]].validity.allValid) {
                    double[] vd = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                    double[] ds = doubleStates[0];
                    long[] cs = countStates[0];
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int k0 = d0[r], k1 = d1[r];
                        int s0 = k0 - b0, s1 = k1 - b1;
                        int gid;
                        if (((s0 & inv0) | (s1 & inv1)) == 0) {
                            int flat = (s0 << sh1) | s1;
                            gid = dm[flat];
                            if (gid == -1) {
                                gid = lookupOrInsertTwoInt(k0, k1);
                                dm[flat] = gid;
                                ds = doubleStates[0];
                                cs = countStates[0];
                            }
                        } else {
                            gid = lookupOrInsertTwoInt(k0, k1);
                            ds = doubleStates[0];
                            cs = countStates[0];
                        }
                        ds[gid] += vd[r];
                        if (cs != null) cs[gid]++;
                    }
                    return;
                }
                ensureGids(n);
                int[] gids = gidsScratch;
                if (idx == null) {
                    for (int i = 0; i < n; i++) {
                        int k0 = d0[i], k1 = d1[i];
                        int s0 = k0 - b0, s1 = k1 - b1;
                        if (((s0 & inv0) | (s1 & inv1)) == 0) {
                            int flat = (s0 << sh1) | s1;
                            int gid = dm[flat];
                            if (gid == -1) {
                                gid = lookupOrInsertTwoInt(k0, k1);
                                dm[flat] = gid;
                            }
                            gids[i] = gid;
                        } else {
                            gids[i] = lookupOrInsertTwoInt(k0, k1);
                        }
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int r = idx[i];
                        int k0 = d0[r], k1 = d1[r];
                        int s0 = k0 - b0, s1 = k1 - b1;
                        if (((s0 & inv0) | (s1 & inv1)) == 0) {
                            int flat = (s0 << sh1) | s1;
                            int gid = dm[flat];
                            if (gid == -1) {
                                gid = lookupOrInsertTwoInt(k0, k1);
                                dm[flat] = gid;
                            }
                            gids[i] = gid;
                        } else {
                            gids[i] = lookupOrInsertTwoInt(k0, k1);
                        }
                    }
                }
                if (!isNoAggs) accumulateBatch(chunk, n, idx, gids);
                return;
            }

            if (isNoAggs) {
                int[] ik0 = intKeys[0], ik1 = intKeys[1];
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r], k1 = d1[r];
                    int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1));
                    int s = h & slotMask;
                    boolean found = false;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && ik1[gid] == k1) { found = true; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            ik1 = intKeys[1];
                        }
                        slots[s] = ng;
                        hashes[ng] = h;
                        ik0[ng] = k0;
                        ik1[ng] = k1;
                    }
                }
                return;
            }

            if (isSingleCountStar) {
                int[] ik0 = intKeys[0], ik1 = intKeys[1];
                long[] cs = countStates[0];
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r], k1 = d1[r];
                    int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1));
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && ik1[gid] == k1) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            ik0 = intKeys[0];
                            ik1 = intKeys[1];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        ik1[found] = k1;
                        cs[found] = 1L;
                        continue;
                    }
                    cs[found]++;
                }
                return;
            }

            if (isSingleSumDouble && chunk.vectors[aggArgCols[0]].validity.allValid) {
                double[] vd = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                int[] ik0 = intKeys[0], ik1 = intKeys[1];
                double[] ds = doubleStates[0];
                long[] cs = countStates[0];
                if (cs != null) {
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int k0 = d0[r], k1 = d1[r];
                        int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1));
                        int s = h & slotMask;
                        int found = -1;
                        while (true) {
                            int gid = slots[s];
                            if (gid == -1) break;
                            if (ik0[gid] == k0 && ik1[gid] == k1) {
                                found = gid;
                                break;
                            }
                            s = (s + 1) & slotMask;
                        }
                        if (found == -1) {
                            if ((groupCount + 1) * 2 >= slots.length) {
                                rehash(slots.length * 2);
                                s = h & slotMask;
                                while (slots[s] != -1) s = (s + 1) & slotMask;
                            }
                            found = groupCount++;
                            if (groupCount > capacity) {
                                ensureGroupCount(groupCount);
                                ik0 = intKeys[0];
                                ik1 = intKeys[1];
                                ds = doubleStates[0];
                                cs = countStates[0];
                            }
                            slots[s] = found;
                            hashes[found] = h;
                            ik0[found] = k0;
                            ik1[found] = k1;
                            ds[found] = vd[r];
                            cs[found] = 1L;
                            continue;
                        }
                        ds[found] += vd[r];
                        cs[found]++;
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int k0 = d0[r], k1 = d1[r];
                        int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1));
                        int s = h & slotMask;
                        int found = -1;
                        while (true) {
                            int gid = slots[s];
                            if (gid == -1) break;
                            if (ik0[gid] == k0 && ik1[gid] == k1) {
                                found = gid;
                                break;
                            }
                            s = (s + 1) & slotMask;
                        }
                        if (found == -1) {
                            if ((groupCount + 1) * 2 >= slots.length) {
                                rehash(slots.length * 2);
                                s = h & slotMask;
                                while (slots[s] != -1) s = (s + 1) & slotMask;
                            }
                            found = groupCount++;
                            if (groupCount > capacity) {
                                ensureGroupCount(groupCount);
                                ik0 = intKeys[0];
                                ik1 = intKeys[1];
                                ds = doubleStates[0];
                            }
                            slots[s] = found;
                            hashes[found] = h;
                            ik0[found] = k0;
                            ik1[found] = k1;
                            ds[found] = vd[r];
                            continue;
                        }
                        ds[found] += vd[r];
                    }
                }
                return;
            }

            ensureGids(n);
            int[] gids = gidsScratch;

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int k0 = d0[r], k1 = d1[r];
                int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1));
                int s = h & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (intKeys[0][gid] == k0 && intKeys[1][gid] == k1) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & slotMask;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= slots.length) {
                        rehash(slots.length * 2);
                        s = h & slotMask;
                        while (slots[s] != -1) s = (s + 1) & slotMask;
                    }
                    found = groupCount++;
                    ensureGroupCount(groupCount);
                    slots[s] = found;
                    hashes[found] = h;
                    intKeys[0][found] = k0;
                    intKeys[1][found] = k1;
                    if (hasMinMax) initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBatch(chunk, n, idx, gids);
        }

        private void sinkThreeInt(DataChunk chunk, int n) {
            if (keyIsNull[0] != null || keyIsNull[1] != null || keyIsNull[2] != null
                    || !chunk.vectors[groupKeyCols[0]].validity.allValid
                    || !chunk.vectors[groupKeyCols[1]].validity.allValid
                    || !chunk.vectors[groupKeyCols[2]].validity.allValid) {
                sinkGeneral(chunk, n);
                return;
            }
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
            int[] d1 = ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;
            int[] d2 = ((IntColumnVector) chunk.vectors[groupKeyCols[2]]).data;

            if (!intDirectTried) {
                tryInitDirectThreeInt(d0, d1, d2, idx, n);
            }
            if (intDirectMap != null) {
                int[] dm = intDirectMap;
                int b0 = directBase0, b1 = directBase1, b2 = directBase2;
                int inv0 = directInv0, inv1 = directInv1, inv2 = directInv2;
                int sh0 = directShift0, sh1 = directShift1;
                if (isSingleCountStar) {
                    long[] cs = countStates[0];
                    if (idx == null) {
                        for (int i = 0; i < n; i++) {
                            int k0 = d0[i], k1 = d1[i], k2 = d2[i];
                            int s0 = k0 - b0, s1 = k1 - b1, s2 = k2 - b2;
                            int gid;
                            if (((s0 & inv0) | (s1 & inv1) | (s2 & inv2)) == 0) {
                                int flat = (s0 << sh0) | (s1 << sh1) | s2;
                                gid = dm[flat];
                                if (gid == -1) {
                                    gid = lookupOrInsertThreeInt(k0, k1, k2);
                                    dm[flat] = gid;
                                    cs = countStates[0];
                                }
                            } else {
                                gid = lookupOrInsertThreeInt(k0, k1, k2);
                                cs = countStates[0];
                            }
                            cs[gid]++;
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = idx[i];
                            int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                            int s0 = k0 - b0, s1 = k1 - b1, s2 = k2 - b2;
                            int gid;
                            if (((s0 & inv0) | (s1 & inv1) | (s2 & inv2)) == 0) {
                                int flat = (s0 << sh0) | (s1 << sh1) | s2;
                                gid = dm[flat];
                                if (gid == -1) {
                                    gid = lookupOrInsertThreeInt(k0, k1, k2);
                                    dm[flat] = gid;
                                    cs = countStates[0];
                                }
                            } else {
                                gid = lookupOrInsertThreeInt(k0, k1, k2);
                                cs = countStates[0];
                            }
                            cs[gid]++;
                        }
                    }
                    return;
                }
                ensureGids(n);
                int[] gids = gidsScratch;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                    int s0 = k0 - b0, s1 = k1 - b1, s2 = k2 - b2;
                    if (((s0 & inv0) | (s1 & inv1) | (s2 & inv2)) == 0) {
                        int flat = (s0 << sh0) | (s1 << sh1) | s2;
                        int gid = dm[flat];
                        if (gid == -1) {
                            gid = lookupOrInsertThreeInt(k0, k1, k2);
                            dm[flat] = gid;
                        }
                        gids[i] = gid;
                    } else {
                        gids[i] = lookupOrInsertThreeInt(k0, k1, k2);
                    }
                }
                if (!isNoAggs) accumulateBatch(chunk, n, idx, gids);
                return;
            }

            if (isNoAggs) {
                long[] r3 = row3;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                    int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
                    long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
                    long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
                    int s = h & slotMask;
                    boolean found = false;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        int off = gid << 1;
                        if (r3[off] == pk01 && r3[off + 1] == pk2h) { found = true; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            r3 = row3;
                        }
                        slots[s] = ng;
                        int off = ng << 1;
                        r3[off] = pk01;
                        r3[off + 1] = pk2h;
                    }
                }
                return;
            }

            if (isSingleCountStar) {
                long[] r3 = row3;
                long[] cs = countStates[0];
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                    int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
                    long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
                    long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        int off = gid << 1;
                        if (r3[off] == pk01 && r3[off + 1] == pk2h) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            r3 = row3;
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        int off = found << 1;
                        r3[off] = pk01;
                        r3[off + 1] = pk2h;
                        cs[found] = 1L;
                        continue;
                    }
                    cs[found]++;
                }
                return;
            }

            if (isSingleSumDouble && chunk.vectors[aggArgCols[0]].validity.allValid) {
                double[] vd = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                long[] r3 = row3;
                double[] ds = doubleStates[0];
                long[] cs = countStates[0];
                if (cs != null) {
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                        int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
                        long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
                        long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
                        int s = h & slotMask;
                        int found = -1;
                        while (true) {
                            int gid = slots[s];
                            if (gid == -1) break;
                            int off = gid << 1;
                            if (r3[off] == pk01 && r3[off + 1] == pk2h) { found = gid; break; }
                            s = (s + 1) & slotMask;
                        }
                        if (found == -1) {
                            if ((groupCount + 1) * 2 >= slots.length) {
                                rehash(slots.length * 2);
                                s = h & slotMask;
                                while (slots[s] != -1) s = (s + 1) & slotMask;
                            }
                            found = groupCount++;
                            if (groupCount > capacity) {
                                ensureGroupCount(groupCount);
                                r3 = row3;
                                ds = doubleStates[0];
                                cs = countStates[0];
                            }
                            slots[s] = found;
                            int off = found << 1;
                            r3[off] = pk01;
                            r3[off + 1] = pk2h;
                            ds[found] = vd[r];
                            cs[found] = 1L;
                            continue;
                        }
                        ds[found] += vd[r];
                        cs[found]++;
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                        int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
                        long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
                        long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
                        int s = h & slotMask;
                        int found = -1;
                        while (true) {
                            int gid = slots[s];
                            if (gid == -1) break;
                            int off = gid << 1;
                            if (r3[off] == pk01 && r3[off + 1] == pk2h) { found = gid; break; }
                            s = (s + 1) & slotMask;
                        }
                        if (found == -1) {
                            if ((groupCount + 1) * 2 >= slots.length) {
                                rehash(slots.length * 2);
                                s = h & slotMask;
                                while (slots[s] != -1) s = (s + 1) & slotMask;
                            }
                            found = groupCount++;
                            if (groupCount > capacity) {
                                ensureGroupCount(groupCount);
                                r3 = row3;
                                ds = doubleStates[0];
                            }
                            slots[s] = found;
                            int off = found << 1;
                            r3[off] = pk01;
                            r3[off + 1] = pk2h;
                            ds[found] = vd[r];
                            continue;
                        }
                        ds[found] += vd[r];
                    }
                }
                return;
            }

            ensureGids(n);
            int[] gids = gidsScratch;
            long[] r3 = row3;
            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
                long pk01 = ((long) k0 << 32) | (k1 & 0xFFFFFFFFL);
                long pk2h = ((long) k2 << 32) | (h & 0xFFFFFFFFL);
                int s = h & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    int off = gid << 1;
                    if (r3[off] == pk01 && r3[off + 1] == pk2h) { found = gid; break; }
                    s = (s + 1) & slotMask;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= slots.length) {
                        rehash(slots.length * 2);
                        s = h & slotMask;
                        while (slots[s] != -1) s = (s + 1) & slotMask;
                    }
                    found = groupCount++;
                    if (groupCount > capacity) {
                        ensureGroupCount(groupCount);
                        r3 = row3;
                    }
                    slots[s] = found;
                    int off = found << 1;
                    r3[off] = pk01;
                    r3[off + 1] = pk2h;
                    initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBatch(chunk, n, idx, gids);
        }

        private void sinkStrInt(DataChunk chunk, int n) {
            if (keyIsNull[0] != null || keyIsNull[1] != null
                    || !chunk.vectors[groupKeyCols[0]].validity.allValid
                    || !chunk.vectors[groupKeyCols[1]].validity.allValid) {
                sinkGeneral(chunk, n);
                return;
            }
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            StringColumnVector sv0 = (StringColumnVector) chunk.vectors[groupKeyCols[0]];
            int[] d1 = ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;
            ensureGids(n);
            int[] gids = gidsScratch;

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                byte[] b = sv0.getBytesRef(r);
                int off = sv0.getOffset(r);
                int len = sv0.getLength(r);
                int k1 = d1[r];
                long h = StringColumnVector.hashBytes(b, off, len) ^ HashJoinTable.mix64(k1);
                int s = ((int) h) & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (intKeys[1][gid] == k1 && hashes[gid] == h
                            && stringEqualsBytes(0, gid, b, off, len)) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & slotMask;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= slots.length) {
                        rehash(slots.length * 2);
                        s = ((int) h) & slotMask;
                        while (slots[s] != -1) s = (s + 1) & slotMask;
                    }
                    found = groupCount++;
                    ensureGroupCount(groupCount);
                    slots[s] = found;
                    hashes[found] = h;
                    storeStringKey(0, found, b, off, len);
                    intKeys[1][found] = k1;
                    initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBatch(chunk, n, idx, gids);
        }

        private int lookupOrInsertBytes1(byte[] b0) {
            long h = StringColumnVector.hashBytes(b0, 0, b0.length);
            int s = ((int) h) & slotMask;
            boolean[] n0 = keyIsNull[0];
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if ((n0 == null || !n0[gid]) && hashes[gid] == h
                        && stringEqualsBytes(0, gid, b0, 0, b0.length)) {
                    return gid;
                }
                s = (s + 1) & slotMask;
            }
            if ((groupCount + 1) * 2 >= slots.length) {
                rehash(slots.length * 2);
                s = ((int) h) & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int gid = groupCount++;
            ensureGroupCount(groupCount);
            slots[s] = gid;
            hashes[gid] = h;
            storeStringKey(0, gid, b0, 0, b0.length);
            initAggRow(gid);
            return gid;
        }

        private int lookupOrInsertNullOneStr() {
            if (nullOneStrGid >= 0) return nullOneStrGid;
            long h = NULL_KEY_HASH_64;
            int s = ((int) h) & slotMask;
            boolean[] n0 = keyIsNull[0];
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (n0 != null && n0[gid]) {
                    nullOneStrGid = gid;
                    return gid;
                }
                s = (s + 1) & slotMask;
            }
            if ((groupCount + 1) * 2 >= slots.length) {
                rehash(slots.length * 2);
                s = ((int) h) & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int gid = groupCount++;
            ensureGroupCount(groupCount);
            slots[s] = gid;
            hashes[gid] = h;
            markKeyNull(0, gid);
            initAggRow(gid);
            nullOneStrGid = gid;
            return gid;
        }

        private int lookupOrInsertBytes2(byte[] b0, byte[] b1) {
            long h = HashJoinTable.mix64(
                    HashJoinTable.mix64(0xcbf29ce484222325L ^ StringColumnVector.hashBytes(b0, 0, b0.length))
                            ^ StringColumnVector.hashBytes(b1, 0, b1.length));
            int s = ((int) h) & slotMask;
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (hashes[gid] == h
                        && stringEqualsBytes(0, gid, b0, 0, b0.length)
                        && stringEqualsBytes(1, gid, b1, 0, b1.length)) {
                    return gid;
                }
                s = (s + 1) & slotMask;
            }
            if ((groupCount + 1) * 2 >= slots.length) {
                rehash(slots.length * 2);
                s = ((int) h) & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int gid = groupCount++;
            ensureGroupCount(groupCount);
            slots[s] = gid;
            hashes[gid] = h;
            storeStringKey(0, gid, b0, 0, b0.length);
            storeStringKey(1, gid, b1, 0, b1.length);
            initAggRow(gid);
            return gid;
        }

        private boolean sinkOneDictString(DataChunk chunk, int n) {
            StringColumnVector sv0 = (StringColumnVector) chunk.vectors[groupKeyCols[0]];
            if (!sv0.isDictionaryEncoded || sv0.dictSize > 16384) {
                return false;
            }
            byte[][] d0 = sv0.dictValues;
            int ds0 = sv0.dictSize;
            if (lastDict0 != d0 || dictCodeToGid == null || dictCodeToGid.length < ds0) {
                dictCodeToGid = new int[ds0];
                Arrays.fill(dictCodeToGid, -1);
                lastDict0 = d0;
            }
            int[] c0 = sv0.dictCodes;
            int[] map = dictCodeToGid;
            int[] idx = chunk.sel != null ? chunk.sel.indices : null;
            boolean allValid = sv0.validity.allValid;
            if (isSingleCountStar) {
                long[] cs = countStates[0];
                if (allValid) {
                    if (idx == null) {
                        for (int i = 0; i < n; i++) {
                            int code = c0[i];
                            int gid = map[code];
                            if (gid == -1) {
                                gid = lookupOrInsertBytes1(d0[code]);
                                map[code] = gid;
                                cs = countStates[0];
                            }
                            cs[gid]++;
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int code = c0[idx[i]];
                            int gid = map[code];
                            if (gid == -1) {
                                gid = lookupOrInsertBytes1(d0[code]);
                                map[code] = gid;
                                cs = countStates[0];
                            }
                            cs[gid]++;
                        }
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int gid;
                        if (sv0.validity.isValid(r)) {
                            int code = c0[r];
                            gid = map[code];
                            if (gid == -1) {
                                gid = lookupOrInsertBytes1(d0[code]);
                                map[code] = gid;
                                cs = countStates[0];
                            }
                        } else {
                            gid = lookupOrInsertNullOneStr();
                            cs = countStates[0];
                        }
                        cs[gid]++;
                    }
                }
                return true;
            }
            ensureGids(n);
            int[] gids = gidsScratch;
            if (allValid) {
                if (idx == null) {
                    for (int i = 0; i < n; i++) {
                        int code = c0[i];
                        int gid = map[code];
                        if (gid == -1) {
                            gid = lookupOrInsertBytes1(d0[code]);
                            map[code] = gid;
                        }
                        gids[i] = gid;
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int code = c0[idx[i]];
                        int gid = map[code];
                        if (gid == -1) {
                            gid = lookupOrInsertBytes1(d0[code]);
                            map[code] = gid;
                        }
                        gids[i] = gid;
                    }
                }
            } else {
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int gid;
                    if (sv0.validity.isValid(r)) {
                        int code = c0[r];
                        gid = map[code];
                        if (gid == -1) {
                            gid = lookupOrInsertBytes1(d0[code]);
                            map[code] = gid;
                        }
                    } else {
                        gid = lookupOrInsertNullOneStr();
                    }
                    gids[i] = gid;
                }
            }
            accumulateBatch(chunk, n, idx, gids);
            return true;
        }

        private boolean sinkOneFlatString(DataChunk chunk, int n) {
            StringColumnVector sv0 = (StringColumnVector) chunk.vectors[groupKeyCols[0]];
            if (keyIsNull[0] != null || sv0.isDictionaryEncoded || !sv0.validity.allValid) {
                return false;
            }
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            byte[] bytes = sv0.bytes;
            int[] offs = sv0.offsets;
            int[] lens = sv0.lengths;

            if (isNoAggs) {
                int[] sl0 = strLengths[0];
                long[] sf0 = strFirst8[0];
                long[] slast0 = strLast8[0];
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int off = offs[r];
                    int len = lens[r];
                    long h = StringColumnVector.hashBytes(bytes, off, len);
                    long f8 = loadFirst8(bytes, off, len);
                    long l8 = loadLast8(bytes, off, len);
                    int s = ((int) h) & slotMask;
                    boolean found = false;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (hashes[gid] == h && sl0[gid] == len && sf0[gid] == f8
                                && (len <= 8 || (slast0[gid] == l8
                                && (len <= 16 || Arrays.equals(strBytes[0], strOffsets[0][gid] + 8, strOffsets[0][gid] + len - 8, bytes, off + 8, off + len - 8))))) {
                            found = true;
                            break;
                        }
                        s = (s + 1) & slotMask;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = ((int) h) & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            sl0 = strLengths[0];
                            sf0 = strFirst8[0];
                            slast0 = strLast8[0];
                        }
                        slots[s] = ng;
                        hashes[ng] = h;
                        storeStringKeyPreloaded(0, ng, bytes, off, len, f8, l8);
                    }
                }
                return true;
            }

            if (isSingleCountStar) {
                long[] cs = countStates[0];
                int[] sl0 = strLengths[0];
                long[] sf0 = strFirst8[0];
                long[] slast0 = strLast8[0];
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int off = offs[r];
                    int len = lens[r];
                    long h = StringColumnVector.hashBytes(bytes, off, len);
                    long f8 = loadFirst8(bytes, off, len);
                    long l8 = loadLast8(bytes, off, len);
                    int s = ((int) h) & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (hashes[gid] == h && sl0[gid] == len && sf0[gid] == f8
                                && (len <= 8 || (slast0[gid] == l8
                                && (len <= 16 || Arrays.equals(strBytes[0], strOffsets[0][gid] + 8, strOffsets[0][gid] + len - 8, bytes, off + 8, off + len - 8))))) {
                            found = gid;
                            break;
                        }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = ((int) h) & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            cs = countStates[0];
                            sl0 = strLengths[0];
                            sf0 = strFirst8[0];
                            slast0 = strLast8[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        storeStringKeyPreloaded(0, found, bytes, off, len, f8, l8);
                        cs[found] = 1L;
                        continue;
                    }
                    cs[found]++;
                }
                return true;
            }

            ensureGids(n);
            int[] gids = gidsScratch;
            int[] sl0 = strLengths[0];
            long[] sf0 = strFirst8[0];
            long[] slast0 = strLast8[0];
            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int off = offs[r];
                int len = lens[r];
                long h = StringColumnVector.hashBytes(bytes, off, len);
                long f8 = loadFirst8(bytes, off, len);
                long l8 = loadLast8(bytes, off, len);
                int s = ((int) h) & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (hashes[gid] == h && sl0[gid] == len && sf0[gid] == f8
                            && (len <= 8 || (slast0[gid] == l8
                            && (len <= 16 || Arrays.equals(strBytes[0], strOffsets[0][gid] + 8, strOffsets[0][gid] + len - 8, bytes, off + 8, off + len - 8))))) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & slotMask;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= slots.length) {
                        rehash(slots.length * 2);
                        s = ((int) h) & slotMask;
                        while (slots[s] != -1) s = (s + 1) & slotMask;
                    }
                    found = groupCount++;
                    if (groupCount > capacity) {
                        ensureGroupCount(groupCount);
                        sl0 = strLengths[0];
                        sf0 = strFirst8[0];
                        slast0 = strLast8[0];
                    }
                    slots[s] = found;
                    hashes[found] = h;
                    storeStringKeyPreloaded(0, found, bytes, off, len, f8, l8);
                    if (hasMinMax) initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBatch(chunk, n, idx, gids);
            return true;
        }

        private boolean sinkTwoDictStrings(DataChunk chunk, int n) {
            StringColumnVector sv0 = (StringColumnVector) chunk.vectors[groupKeyCols[0]];
            StringColumnVector sv1 = (StringColumnVector) chunk.vectors[groupKeyCols[1]];
            if (keyIsNull[0] != null || keyIsNull[1] != null
                    || !sv0.isDictionaryEncoded || !sv1.isDictionaryEncoded
                    || !sv0.validity.allValid || !sv1.validity.allValid) {
                return false;
            }
            int ds0 = sv0.dictSize;
            int ds1 = sv1.dictSize;
            if ((long) ds0 * (long) ds1 > 65536L) return false;
            byte[][] d0 = sv0.dictValues;
            byte[][] d1 = sv1.dictValues;
            if (lastDict0 != d0 || lastDict1 != d1 || dictCodeToGid == null || dictCodeToGid.length < ds0 * ds1) {
                dictCodeToGid = new int[ds0 * ds1];
                Arrays.fill(dictCodeToGid, -1);
                lastDict0 = d0;
                lastDict1 = d1;
            }
            ensureGids(n);
            int[] gids = gidsScratch;
            int[] c0 = sv0.dictCodes;
            int[] c1 = sv1.dictCodes;
            int[] map = dictCodeToGid;
            int[] idx = chunk.sel != null ? chunk.sel.indices : null;
            if (idx == null) {
                for (int i = 0; i < n; i++) {
                    int k0 = c0[i], k1 = c1[i];
                    int flat = k0 * ds1 + k1;
                    int gid = map[flat];
                    if (gid == -1) {
                        gid = lookupOrInsertBytes2(d0[k0], d1[k1]);
                        map[flat] = gid;
                    }
                    gids[i] = gid;
                }
            } else {
                for (int i = 0; i < n; i++) {
                    int r = idx[i];
                    int k0 = c0[r], k1 = c1[r];
                    int flat = k0 * ds1 + k1;
                    int gid = map[flat];
                    if (gid == -1) {
                        gid = lookupOrInsertBytes2(d0[k0], d1[k1]);
                        map[flat] = gid;
                    }
                    gids[i] = gid;
                }
            }
            accumulateBatch(chunk, n, idx, gids);
            return true;
        }

        private void sinkScalar(DataChunk chunk, int n) {
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            for (int a = 0; a < aCount; a++) {
                BoundExpr.AggSpec spec = aggs.get(a);
                int col = aggArgCols[a];
                switch (spec.func()) {
                    case COUNT_STAR -> countStates[a][0] += n;
                    case COUNT -> {
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                countStates[a][0] += n;
                            }
                            break;
                        }
                        ColumnVector v = chunk.vectors[col];
                        if (v.validity.allValid) countStates[a][0] += n;
                        else {
                            long c = 0;
                            for (int i = 0; i < n; i++) if (v.validity.isValid(idx != null ? idx[i] : i)) c++;
                            countStates[a][0] += c;
                        }
                    }
                    case SUM, AVG -> {
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                if (doubleStates[a] != null) doubleStates[a][0] += c.asDouble() * n;
                                else longStates[a][0] += c.asLong() * n;
                                countStates[a][0] += n;
                            }
                            break;
                        }
                        ColumnVector v = chunk.vectors[col];
                        if (doubleStates[a] != null) {
                            if (sel == null && v.validity.allValid && v instanceof DoubleColumnVector dv) {
                                doubleStates[a][0] += SimdKernels.sumDouble(dv.data, n, simd);
                                countStates[a][0] += n;
                            } else if (v.validity.allValid && v instanceof DoubleColumnVector dv) {
                                double[] src = dv.data;
                                double sum = 0;
                                for (int i = 0; i < n; i++) sum += src[idx[i]];
                                doubleStates[a][0] += sum;
                                countStates[a][0] += n;
                            } else if (v.validity.allValid && v instanceof IntColumnVector iv) {
                                int[] src = iv.data;
                                long sum = 0;
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) sum += src[i];
                                } else {
                                    for (int i = 0; i < n; i++) sum += src[idx[i]];
                                }
                                doubleStates[a][0] += (double) sum;
                                countStates[a][0] += n;
                            } else if (v.validity.allValid && v instanceof LongColumnVector lv) {
                                long[] src = lv.data;
                                double sum = 0;
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) sum += (double) src[i];
                                } else {
                                    for (int i = 0; i < n; i++) sum += (double) src[idx[i]];
                                }
                                doubleStates[a][0] += sum;
                                countStates[a][0] += n;
                            } else {
                                double sum = 0;
                                long cnt = 0;
                                for (int i = 0; i < n; i++) {
                                    int r = idx != null ? idx[i] : i;
                                    if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                    sum += readAsDouble(v, r);
                                    cnt++;
                                }
                                doubleStates[a][0] += sum;
                                countStates[a][0] += cnt;
                            }
                        } else {
                            if (v.validity.allValid && v instanceof IntColumnVector iv) {
                                int[] src = iv.data;
                                long sum = 0;
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) sum += src[i];
                                } else {
                                    for (int i = 0; i < n; i++) sum += src[idx[i]];
                                }
                                longStates[a][0] += sum;
                                countStates[a][0] += n;
                            } else if (v.validity.allValid && v instanceof LongColumnVector lv) {
                                long[] src = lv.data;
                                long sum = 0;
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) sum += src[i];
                                } else {
                                    for (int i = 0; i < n; i++) sum += src[idx[i]];
                                }
                                longStates[a][0] += sum;
                                countStates[a][0] += n;
                            } else {
                                long sum = 0, cnt = 0;
                                for (int i = 0; i < n; i++) {
                                    int r = idx != null ? idx[i] : i;
                                    if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                    sum += readAsLong(v, r);
                                    cnt++;
                                }
                                longStates[a][0] += sum;
                                countStates[a][0] += cnt;
                            }
                        }
                    }
                    case MIN, MAX -> {
                        boolean isMin = spec.func() == BoundExpr.AggSpec.AggFunc.MIN;
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                updateMinMaxConst(a, 0, isMin, c, n);
                            }
                            break;
                        }
                        ColumnVector v = chunk.vectors[col];
                        if (v.validity.allValid && doubleStates[a] != null) {
                            double[] src = ((DoubleColumnVector) v).data;
                            double cur = countStates[a][0] == 0 ? src[idx != null ? idx[0] : 0] : doubleStates[a][0];
                            if (isMin) {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) if (src[i] < cur) cur = src[i];
                                } else {
                                    for (int i = 0; i < n; i++) { double x = src[idx[i]]; if (x < cur) cur = x; }
                                }
                            } else {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) if (src[i] > cur) cur = src[i];
                                } else {
                                    for (int i = 0; i < n; i++) { double x = src[idx[i]]; if (x > cur) cur = x; }
                                }
                            }
                            doubleStates[a][0] = cur;
                            countStates[a][0] += n;
                        } else if (v.validity.allValid && intStates[a] != null) {
                            int[] src = ((IntColumnVector) v).data;
                            int cur = countStates[a][0] == 0 ? src[idx != null ? idx[0] : 0] : intStates[a][0];
                            if (isMin) {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) if (src[i] < cur) cur = src[i];
                                } else {
                                    for (int i = 0; i < n; i++) { int x = src[idx[i]]; if (x < cur) cur = x; }
                                }
                            } else {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) if (src[i] > cur) cur = src[i];
                                } else {
                                    for (int i = 0; i < n; i++) { int x = src[idx[i]]; if (x > cur) cur = x; }
                                }
                            }
                            intStates[a][0] = cur;
                            countStates[a][0] += n;
                        } else if (v.validity.allValid && longStates[a] != null) {
                            long[] src = ((LongColumnVector) v).data;
                            long cur = countStates[a][0] == 0 ? src[idx != null ? idx[0] : 0] : longStates[a][0];
                            if (isMin) {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) if (src[i] < cur) cur = src[i];
                                } else {
                                    for (int i = 0; i < n; i++) { long x = src[idx[i]]; if (x < cur) cur = x; }
                                }
                            } else {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) if (src[i] > cur) cur = src[i];
                                } else {
                                    for (int i = 0; i < n; i++) { long x = src[idx[i]]; if (x > cur) cur = x; }
                                }
                            }
                            longStates[a][0] = cur;
                            countStates[a][0] += n;
                        } else {
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                updateMinMaxRow(a, 0, isMin, v, r);
                            }
                        }
                    }
                }
            }
        }

        private void updateMinMaxConst(int a, int gid, boolean isMin, BoundExpr.Const c, int countInc) {
            boolean first = countStates[a][gid] == 0;
            countStates[a][gid] += countInc;
            if (doubleStates[a] != null) {
                double x = c.asDouble();
                if (first || (isMin ? x < doubleStates[a][gid] : x > doubleStates[a][gid])) doubleStates[a][gid] = x;
            } else if (longStates[a] != null) {
                long x = c.asLong();
                if (first || (isMin ? x < longStates[a][gid] : x > longStates[a][gid])) longStates[a][gid] = x;
            } else if (boolStates[a] != null) {
                byte x = (byte) (c.asBool() ? 1 : 0);
                if (first || (isMin ? x < boolStates[a][gid] : x > boolStates[a][gid])) boolStates[a][gid] = x;
            } else if (aggStrValues[a] != null) {
                byte[] x = c.stringBytes();
                byte[] cur = aggStrValues[a][gid];
                if (first || cur == null || (isMin ? Arrays.compareUnsigned(x, cur) < 0 : Arrays.compareUnsigned(x, cur) > 0)) {
                    aggStrValues[a][gid] = x;
                }
            } else {
                int x = c.asInt();
                if (first || (isMin ? x < intStates[a][gid] : x > intStates[a][gid])) intStates[a][gid] = x;
            }
        }

        private void updateMinMaxRow(int a, int gid, boolean isMin, ColumnVector v, int r) {
            boolean first = countStates[a][gid] == 0;
            countStates[a][gid]++;
            if (doubleStates[a] != null) {
                double x = ((DoubleColumnVector) v).data[r];
                if (first || (isMin ? x < doubleStates[a][gid] : x > doubleStates[a][gid])) doubleStates[a][gid] = x;
            } else if (longStates[a] != null) {
                long x = ((LongColumnVector) v).data[r];
                if (first || (isMin ? x < longStates[a][gid] : x > longStates[a][gid])) longStates[a][gid] = x;
            } else if (boolStates[a] != null) {
                byte x = ((BooleanColumnVector) v).data[r];
                if (first || (isMin ? x < boolStates[a][gid] : x > boolStates[a][gid])) boolStates[a][gid] = x;
            } else if (aggStrValues[a] != null) {
                StringColumnVector sv = (StringColumnVector) v;
                byte[] b = sv.getBytesRef(r);
                int off = sv.getOffset(r);
                int len = sv.getLength(r);
                byte[] cur = aggStrValues[a][gid];
                if (first || cur == null) {
                    aggStrValues[a][gid] = Arrays.copyOfRange(b, off, off + len);
                } else {
                    int cmp = Arrays.compareUnsigned(b, off, off + len, cur, 0, cur.length);
                    if (isMin ? cmp < 0 : cmp > 0) {
                        aggStrValues[a][gid] = Arrays.copyOfRange(b, off, off + len);
                    }
                }
            } else {
                int x = ((IntColumnVector) v).data[r];
                if (first || (isMin ? x < intStates[a][gid] : x > intStates[a][gid])) intStates[a][gid] = x;
            }
        }

        private void tryInitDirectOneInt(int[] keyData, int[] idx, int n) {
            intDirectTried = true;
            if (n <= 0) return;
            int min = Integer.MAX_VALUE, max = Integer.MIN_VALUE;
            for (int i = 0; i < n; i++) {
                int v = keyData[idx != null ? idx[i] : i];
                if (v < min) min = v;
                if (v > max) max = v;
            }
            long span = (long) max - (long) min;
            if (span > 16_384L) return;
            int b0 = (min >= 0 && max < 32_768) ? 0 : min;
            int len = Math.min(32_768, nextPow2((int) Math.min(32_768L, ((long) max - b0 + 1L) * 2L)));
            intDirectMap = new int[len];
            Arrays.fill(intDirectMap, -1);
            directBase0 = b0;
            directInv0 = ~(len - 1);
        }

        private void sinkOneInt(DataChunk chunk, int n) {
            if (keyIsNull[0] != null || !chunk.vectors[groupKeyCols[0]].validity.allValid) {
                sinkGeneral(chunk, n);
                return;
            }
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] keyData = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;

            if (!intDirectTried) {
                tryInitDirectOneInt(keyData, idx, n);
            }
            if (intDirectMap != null) {
                int[] dm = intDirectMap;
                int b0 = directBase0;
                int inv0 = directInv0;
                if (isSingleSumDouble && chunk.vectors[aggArgCols[0]].validity.allValid) {
                    double[] vd = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                    double[] ds = doubleStates[0];
                    long[] cs = countStates[0];
                    if (idx == null && b0 == 0) {
                        if (cs != null) {
                            for (int i = 0; i < n; i++) {
                                int k = keyData[i];
                                int gid;
                                if ((k & inv0) == 0) {
                                    gid = dm[k];
                                    if (gid == -1) {
                                        gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                        dm[k] = gid;
                                        ds = doubleStates[0];
                                        cs = countStates[0];
                                    }
                                } else {
                                    gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                    ds = doubleStates[0];
                                    cs = countStates[0];
                                }
                                ds[gid] += vd[i];
                                cs[gid]++;
                            }
                        } else {
                            for (int i = 0; i < n; i++) {
                                int k = keyData[i];
                                int gid;
                                if ((k & inv0) == 0) {
                                    gid = dm[k];
                                    if (gid == -1) {
                                        gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                        dm[k] = gid;
                                        ds = doubleStates[0];
                                    }
                                } else {
                                    gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                    ds = doubleStates[0];
                                }
                                ds[gid] += vd[i];
                            }
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            int k = keyData[r];
                            int s0 = k - b0;
                            int gid;
                            if ((s0 & inv0) == 0) {
                                gid = dm[s0];
                                if (gid == -1) {
                                    gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                    dm[s0] = gid;
                                    ds = doubleStates[0];
                                    cs = countStates[0];
                                }
                            } else {
                                gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                ds = doubleStates[0];
                                cs = countStates[0];
                            }
                            ds[gid] += vd[r];
                            if (cs != null) cs[gid]++;
                        }
                    }
                    return;
                }
                if (isSingleCountStar) {
                    long[] cs = countStates[0];
                    if (idx == null && b0 == 0) {
                        for (int i = 0; i < n; i++) {
                            int k = keyData[i];
                            int gid;
                            if ((k & inv0) == 0) {
                                gid = dm[k];
                                if (gid == -1) {
                                    gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                    dm[k] = gid;
                                    cs = countStates[0];
                                }
                            } else {
                                gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                cs = countStates[0];
                            }
                            cs[gid]++;
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int k = keyData[idx != null ? idx[i] : i];
                            int s0 = k - b0;
                            int gid;
                            if ((s0 & inv0) == 0) {
                                gid = dm[s0];
                                if (gid == -1) {
                                    gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                    dm[s0] = gid;
                                    cs = countStates[0];
                                }
                            } else {
                                gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                cs = countStates[0];
                            }
                            cs[gid]++;
                        }
                    }
                    return;
                }
                ensureGids(n);
                int[] gids = gidsScratch;
                if (idx == null && b0 == 0) {
                    for (int i = 0; i < n; i++) {
                        int k = keyData[i];
                        if ((k & inv0) == 0) {
                            int gid = dm[k];
                            if (gid == -1) {
                                gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                dm[k] = gid;
                            }
                            gids[i] = gid;
                        } else {
                            gids[i] = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                        }
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int k = keyData[idx != null ? idx[i] : i];
                        int s0 = k - b0;
                        if ((s0 & inv0) == 0) {
                            int gid = dm[s0];
                            if (gid == -1) {
                                gid = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                                dm[s0] = gid;
                            }
                            gids[i] = gid;
                        } else {
                            gids[i] = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
                        }
                    }
                }
                if (!isNoAggs) accumulateBatch(chunk, n, idx, gids);
                return;
            }

            if (isNoAggs) {
                int[] k0 = intKeys[0];
                for (int i = 0; i < n; i++) {
                    int k = keyData[idx != null ? idx[i] : i];
                    int h = HashJoinTable.mix32(k);
                    int s = h & slotMask;
                    boolean found = false;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (k0[gid] == k) { found = true; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (!found) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        int ng = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            k0 = intKeys[0];
                        }
                        slots[s] = ng;
                        hashes[ng] = h;
                        k0[ng] = k;
                    }
                }
                return;
            }

            if (isSingleCountStar) {
                int[] k0 = intKeys[0];
                long[] cs = countStates[0];
                for (int i = 0; i < n; i++) {
                    int k = keyData[idx != null ? idx[i] : i];
                    int h = HashJoinTable.mix32(k);
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (k0[gid] == k) { found = gid; break; }
                        s = (s + 1) & slotMask;
                    }
                    if (found == -1) {
                        if ((groupCount + 1) * 2 >= slots.length) {
                            rehash(slots.length * 2);
                            s = h & slotMask;
                            while (slots[s] != -1) s = (s + 1) & slotMask;
                        }
                        found = groupCount++;
                        if (groupCount > capacity) {
                            ensureGroupCount(groupCount);
                            k0 = intKeys[0];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        k0[found] = k;
                        cs[found] = 1L;
                        continue;
                    }
                    cs[found]++;
                }
                return;
            }

            if (isSingleSumDouble && chunk.vectors[aggArgCols[0]].validity.allValid) {
                double[] valData = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                int[] k0 = intKeys[0];
                double[] ds = doubleStates[0];
                long[] cs = countStates[0];
                if (cs != null) {
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int k = keyData[r];
                        int h = HashJoinTable.mix32(k);
                        int s = h & slotMask;
                        int found = -1;
                        while (true) {
                            int gid = slots[s];
                            if (gid == -1) break;
                            if (k0[gid] == k) {
                                found = gid;
                                break;
                            }
                            s = (s + 1) & slotMask;
                        }
                        if (found == -1) {
                            if ((groupCount + 1) * 2 >= slots.length) {
                                rehash(slots.length * 2);
                                s = h & slotMask;
                                while (slots[s] != -1) s = (s + 1) & slotMask;
                            }
                            found = groupCount++;
                            if (groupCount > capacity) {
                                ensureGroupCount(groupCount);
                                k0 = intKeys[0];
                                ds = doubleStates[0];
                                cs = countStates[0];
                            }
                            slots[s] = found;
                            hashes[found] = h;
                            k0[found] = k;
                            ds[found] = valData[r];
                            cs[found] = 1L;
                            continue;
                        }
                        ds[found] += valData[r];
                        cs[found]++;
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int k = keyData[r];
                        int h = HashJoinTable.mix32(k);
                        int s = h & slotMask;
                        int found = -1;
                        while (true) {
                            int gid = slots[s];
                            if (gid == -1) break;
                            if (k0[gid] == k) {
                                found = gid;
                                break;
                            }
                            s = (s + 1) & slotMask;
                        }
                        if (found == -1) {
                            if ((groupCount + 1) * 2 >= slots.length) {
                                rehash(slots.length * 2);
                                s = h & slotMask;
                                while (slots[s] != -1) s = (s + 1) & slotMask;
                            }
                            found = groupCount++;
                            if (groupCount > capacity) {
                                ensureGroupCount(groupCount);
                                k0 = intKeys[0];
                                ds = doubleStates[0];
                            }
                            slots[s] = found;
                            hashes[found] = h;
                            k0[found] = k;
                            ds[found] = valData[r];
                            continue;
                        }
                        ds[found] += valData[r];
                    }
                }
                return;
            }
            ensureGids(n);
            int[] gids = gidsScratch;
            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int k = keyData[r];
                gids[i] = lookupOrInsertOneInt(k, HashJoinTable.mix32(k));
            }
            accumulateBatch(chunk, n, idx, gids);
        }

        long[] computeGeneralChunkHashes(DataChunk chunk, int n, int[] idx) {
            return computeGeneralChunkHashesWithCanon(chunk, n, idx, null);
        }

        long[] computeGeneralChunkHashesWithCanon(DataChunk chunk, int n, int[] idx, int[][] canonByInputCol) {
            if (rowHashesScratch == null || rowHashesScratch.length < n) {
                rowHashesScratch = new long[Math.max(n, VectorConstants.STANDARD_VECTOR_SIZE)];
            }
            long[] out = rowHashesScratch;
            Arrays.fill(out, 0, n, 0xcbf29ce484222325L);
            for (int g = 0; g < gCount; g++) {
                int col = groupKeyCols[g];
                ColumnVector v = chunk.vectors[col];
                boolean allValid = v.validity.allValid;
                int[] canonCodes = canonByInputCol != null ? canonByInputCol[col] : null;
                if (canonCodes != null) {
                    if (allValid) {
                        if (idx == null) {
                            for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ HashJoinTable.mix64(canonCodes[i]));
                        } else {
                            for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ HashJoinTable.mix64(canonCodes[idx[i]]));
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            long kh = v.validity.isValid(r) ? HashJoinTable.mix64(canonCodes[r]) : NULL_KEY_HASH_64;
                            out[i] = HashJoinTable.mix64(out[i] ^ kh);
                        }
                    }
                    continue;
                }
                switch (groupTypes[g]) {
                    case INTEGER, DATE -> {
                        int[] d = ((IntColumnVector) v).data;
                        if (allValid) {
                            if (idx == null) {
                                for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ HashJoinTable.mix64(d[i]));
                            } else {
                                for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ HashJoinTable.mix64(d[idx[i]]));
                            }
                        } else {
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                long kh = v.validity.isValid(r) ? HashJoinTable.mix64(d[r]) : NULL_KEY_HASH_64;
                                out[i] = HashJoinTable.mix64(out[i] ^ kh);
                            }
                        }
                    }
                    case BIGINT -> {
                        long[] d = ((LongColumnVector) v).data;
                        if (allValid) {
                            if (idx == null) {
                                for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ HashJoinTable.mix64(d[i]));
                            } else {
                                for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ HashJoinTable.mix64(d[idx[i]]));
                            }
                        } else {
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                long kh = v.validity.isValid(r) ? HashJoinTable.mix64(d[r]) : NULL_KEY_HASH_64;
                                out[i] = HashJoinTable.mix64(out[i] ^ kh);
                            }
                        }
                    }
                    case DOUBLE -> {
                        double[] d = ((DoubleColumnVector) v).data;
                        if (allValid) {
                            if (idx == null) {
                                for (int i = 0; i < n; i++) {
                                    double x = d[i];
                                    out[i] = HashJoinTable.mix64(out[i] ^ HashJoinTable.mix64(x == 0.0 ? 0L : Double.doubleToRawLongBits(x)));
                                }
                            } else {
                                for (int i = 0; i < n; i++) {
                                    double x = d[idx[i]];
                                    out[i] = HashJoinTable.mix64(out[i] ^ HashJoinTable.mix64(x == 0.0 ? 0L : Double.doubleToRawLongBits(x)));
                                }
                            }
                        } else {
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                long kh;
                                if (!v.validity.isValid(r)) kh = NULL_KEY_HASH_64;
                                else {
                                    double x = d[r];
                                    kh = HashJoinTable.mix64(x == 0.0 ? 0L : Double.doubleToRawLongBits(x));
                                }
                                out[i] = HashJoinTable.mix64(out[i] ^ kh);
                            }
                        }
                    }
                    case BOOLEAN -> {
                        byte[] d = ((BooleanColumnVector) v).data;
                        if (allValid) {
                            if (idx == null) {
                                for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ d[i]);
                            } else {
                                for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ d[idx[i]]);
                            }
                        } else {
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                long kh = v.validity.isValid(r) ? d[r] : NULL_KEY_HASH_64;
                                out[i] = HashJoinTable.mix64(out[i] ^ kh);
                            }
                        }
                    }
                    case VARCHAR -> {
                        StringColumnVector sv = (StringColumnVector) v;
                        if (sv.isDictionaryEncoded) {
                            if (lastColDicts == null) {
                                lastColDicts = new byte[gCount][][];
                                colDictHashes = new long[gCount][];
                            }
                            byte[][] dv = sv.dictValues;
                            long[] dh = colDictHashes[g];
                            if (lastColDicts[g] != dv || dh == null || dh.length < sv.dictSize) {
                                int ds = sv.dictSize;
                                dh = new long[ds];
                                for (int k = 0; k < ds; k++) {
                                    byte[] b = dv[k];
                                    dh[k] = StringColumnVector.hashBytes(b, 0, b.length);
                                }
                                lastColDicts[g] = dv;
                                colDictHashes[g] = dh;
                            }
                            int[] codes = sv.dictCodes;
                            if (allValid) {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ dh[codes[i]]);
                                } else {
                                    for (int i = 0; i < n; i++) out[i] = HashJoinTable.mix64(out[i] ^ dh[codes[idx[i]]]);
                                }
                            } else {
                                for (int i = 0; i < n; i++) {
                                    int r = idx != null ? idx[i] : i;
                                    long kh = sv.validity.isValid(r) ? dh[codes[r]] : NULL_KEY_HASH_64;
                                    out[i] = HashJoinTable.mix64(out[i] ^ kh);
                                }
                            }
                        } else {
                            byte[] bytes = sv.bytes;
                            int[] offs = sv.offsets;
                            int[] lens = sv.lengths;
                            if (allValid) {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) {
                                        out[i] = HashJoinTable.mix64(out[i] ^ StringColumnVector.hashBytes(bytes, offs[i], lens[i]));
                                    }
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int r = idx[i];
                                        out[i] = HashJoinTable.mix64(out[i] ^ StringColumnVector.hashBytes(bytes, offs[r], lens[r]));
                                    }
                                }
                            } else {
                                for (int i = 0; i < n; i++) {
                                    int r = idx != null ? idx[i] : i;
                                    long kh = sv.validity.isValid(r)
                                            ? StringColumnVector.hashBytes(bytes, offs[r], lens[r])
                                            : NULL_KEY_HASH_64;
                                    out[i] = HashJoinTable.mix64(out[i] ^ kh);
                                }
                            }
                        }
                    }
                }
            }
            return out;
        }

        void sinkGeneralBufferWithHashes(ColumnarBuffer pb, long[] preHashes, DataChunk chunk) {
            int total = pb.rowCount;
            if (total == 0) return;
            prepareSumNullsBuffer(pb);

            if (isOneStr && keyIsNull[0] == null && pb.nullBits[groupKeyCols[0]] == null) {
                sinkOneFlatStringBufferDirect(pb, preHashes, total);
                return;
            }
            if (isTwoStr && useStrInline && keyIsNull[0] == null && keyIsNull[1] == null
                    && pb.nullBits[groupKeyCols[0]] == null && pb.nullBits[groupKeyCols[1]] == null) {
                sinkTwoFlatStringBufferDirect(pb, preHashes, total);
                return;
            }
            sinkGeneralBufferDirect(pb, preHashes, total);
        }

        private void sinkTwoFlatStringBufferDirect(ColumnarBuffer pb, long[] preHashes, int n) {
            int kc0 = groupKeyCols[0];
            int kc1 = groupKeyCols[1];
            byte[] b0 = pb.strBytes[kc0];
            int[] o0 = pb.strOffsets[kc0];
            int[] l0 = pb.strLengths[kc0];
            byte[] b1 = pb.strBytes[kc1];
            int[] o1 = pb.strOffsets[kc1];
            int[] l1 = pb.strLengths[kc1];

            int[] gids = isNoAggs ? null : gidsScratch;
            if (!isNoAggs) {
                ensureGids(n);
                gids = gidsScratch;
            }
            int[] sl0 = strLengths[0], sl1 = strLengths[1];
            long[] sf0 = strFirst8[0], sf1 = strFirst8[1];
            long[] slast0 = strLast8[0], slast1 = strLast8[1];
            int[] sl = slots;
            int sm = slotMask;

            for (int i = 0; i < n; i++) {
                int off0 = o0[i], len0 = l0[i];
                int off1 = o1[i], len1 = l1[i];
                long h = preHashes[i];
                long f8_0 = loadFirst8(b0, off0, len0);
                long l8_0 = loadLast8(b0, off0, len0);
                long f8_1 = loadFirst8(b1, off1, len1);
                long l8_1 = loadLast8(b1, off1, len1);
                int s = ((int) h) & sm;
                int found = -1;
                while (true) {
                    int gid = sl[s];
                    if (gid == -1) break;
                    if (hashes[gid] == h
                            && sl0[gid] == len0 && sf0[gid] == f8_0
                            && sl1[gid] == len1 && sf1[gid] == f8_1
                            && (len0 <= 8 || (slast0[gid] == l8_0
                            && (len0 <= 16 || Arrays.equals(strBytes[0], strOffsets[0][gid] + 8, strOffsets[0][gid] + len0 - 8, b0, off0 + 8, off0 + len0 - 8))))
                            && (len1 <= 8 || (slast1[gid] == l8_1
                            && (len1 <= 16 || Arrays.equals(strBytes[1], strOffsets[1][gid] + 8, strOffsets[1][gid] + len1 - 8, b1, off1 + 8, off1 + len1 - 8))))) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & sm;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= sl.length) {
                        rehash(sl.length * 2);
                        sl = slots;
                        sm = slotMask;
                        s = ((int) h) & sm;
                        while (sl[s] != -1) s = (s + 1) & sm;
                    }
                    found = groupCount++;
                    if (groupCount > capacity) {
                        ensureGroupCount(groupCount);
                        sl0 = strLengths[0]; sl1 = strLengths[1];
                        sf0 = strFirst8[0]; sf1 = strFirst8[1];
                        slast0 = strLast8[0]; slast1 = strLast8[1];
                    }
                    sl[s] = found;
                    hashes[found] = h;
                    storeStringKeyPreloaded(0, found, b0, off0, len0, f8_0, l8_0);
                    storeStringKeyPreloaded(1, found, b1, off1, len1, f8_1, l8_1);
                    if (hasMinMax) initAggRow(found);
                }
                if (gids != null) gids[i] = found;
            }
            if (gids != null) {
                accumulateBufferBatch(pb, n, gids);
            }
        }

        private void sinkOneFlatStringBufferDirect(ColumnarBuffer pb, long[] preHashes, int n) {
            int kc = groupKeyCols[0];
            byte[] bytes = pb.strBytes[kc];
            int[] offs = pb.strOffsets[kc];
            int[] lens = pb.strLengths[kc];

            ensureGids(n);
            int[] gids = gidsScratch;
            int[] sl0 = strLengths[0];
            long[] sf0 = strFirst8[0];
            long[] slast0 = strLast8[0];
            int[] sl = slots;
            int sm = slotMask;

            for (int i = 0; i < n; i++) {
                int off = offs[i];
                int len = lens[i];
                long h = preHashes[i];
                long f8 = loadFirst8(bytes, off, len);
                long l8 = loadLast8(bytes, off, len);
                int s = ((int) h) & sm;
                int found = -1;
                while (true) {
                    int gid = sl[s];
                    if (gid == -1) break;
                    if (hashes[gid] == h && sl0[gid] == len && sf0[gid] == f8
                            && (len <= 8 || (slast0[gid] == l8
                            && (len <= 16 || Arrays.equals(strBytes[0], strOffsets[0][gid] + 8, strOffsets[0][gid] + len - 8, bytes, off + 8, off + len - 8))))) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & sm;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= sl.length) {
                        rehash(sl.length * 2);
                        sl = slots;
                        sm = slotMask;
                        s = ((int) h) & sm;
                        while (sl[s] != -1) s = (s + 1) & sm;
                    }
                    found = groupCount++;
                    if (groupCount > capacity) {
                        ensureGroupCount(groupCount);
                        sl0 = strLengths[0];
                        sf0 = strFirst8[0];
                        slast0 = strLast8[0];
                    }
                    sl[s] = found;
                    hashes[found] = h;
                    storeStringKeyPreloaded(0, found, bytes, off, len, f8, l8);
                    if (hasMinMax) initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBufferBatch(pb, n, gids);
        }

        private void sinkGeneralBufferDirect(ColumnarBuffer pb, long[] preHashes, int n) {
            prepareSumNullsBuffer(pb);
            ensureGids(n);
            int[] gids = gidsScratch;
            boolean noNullKeys = !hasAnyNullKeyState();
            if (noNullKeys) {
                for (int g = 0; g < gCount; g++) {
                    if (pb.nullBits[groupKeyCols[g]] != null) { noNullKeys = false; break; }
                }
            }
            int[] sl = slots;
            int sm = slotMask;
            for (int i = 0; i < n; i++) {
                long h = preHashes[i];
                int s = ((int) h) & sm;
                int found = -1;
                while (true) {
                    int gid = sl[s];
                    if (gid == -1) break;
                    if (getGroupHash(gid) == h && (noNullKeys ? keysEqualBufferNoNull(gid, pb, i) : keysEqualBuffer(gid, pb, i))) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & sm;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= sl.length) {
                        rehash(sl.length * 2);
                        sl = slots;
                        sm = slotMask;
                        s = ((int) h) & sm;
                        while (sl[s] != -1) s = (s + 1) & sm;
                    }
                    found = groupCount++;
                    ensureGroupCount(groupCount);
                    sl[s] = found;
                    setGroupHash(found, h);
                    if (noNullKeys) storeBufferKeysNoNull(found, pb, i);
                    else storeBufferKeys(found, pb, i);
                    if (hasMinMax) initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBufferBatch(pb, n, gids);
        }

        private boolean keysEqualBufferNoNull(int gid, ColumnarBuffer pb, int row) {
            for (int g = 0; g < gCount; g++) {
                int col = groupKeyCols[g];
                if (isCanonStr(g)) {
                    if (intKeys[g][gid] != pb.intCols[col][row]) return false;
                    continue;
                }
                boolean eq = switch (groupTypes[g]) {
                    case INTEGER, DATE -> (usePackedThreeInt ? getPackedInt(g, gid) : intKeys[g][gid]) == pb.intCols[col][row];
                    case BIGINT -> longKeys[g][gid] == pb.longCols[col][row];
                    case DOUBLE -> {
                        double a = doubleKeys[g][gid];
                        double b = pb.doubleCols[col][row];
                        yield a == b || (Double.isNaN(a) && Double.isNaN(b));
                    }
                    case BOOLEAN -> boolKeys[g][gid] == pb.boolCols[col][row];
                    case VARCHAR -> stringEqualsBytes(g, gid, pb.strBytes[col], pb.strOffsets[col][row], pb.strLengths[col][row]);
                };
                if (!eq) return false;
            }
            return true;
        }

        private boolean keysEqualBuffer(int gid, ColumnarBuffer pb, int row) {
            for (int g = 0; g < gCount; g++) {
                int col = groupKeyCols[g];
                boolean kNull = keyIsNull[g] != null && keyIsNull[g][gid];
                boolean cNull = !pb.isValid(col, row);
                if (kNull || cNull) {
                    if (kNull != cNull) return false;
                    continue;
                }
                if (isCanonStr(g)) {
                    if (intKeys[g][gid] != pb.intCols[col][row]) return false;
                    continue;
                }
                boolean eq = switch (groupTypes[g]) {
                    case INTEGER, DATE -> (usePackedThreeInt ? getPackedInt(g, gid) : intKeys[g][gid]) == pb.intCols[col][row];
                    case BIGINT -> longKeys[g][gid] == pb.longCols[col][row];
                    case DOUBLE -> {
                        double a = doubleKeys[g][gid];
                        double b = pb.doubleCols[col][row];
                        yield a == b || (Double.isNaN(a) && Double.isNaN(b));
                    }
                    case BOOLEAN -> boolKeys[g][gid] == pb.boolCols[col][row];
                    case VARCHAR -> stringEqualsBytes(g, gid, pb.strBytes[col], pb.strOffsets[col][row], pb.strLengths[col][row]);
                };
                if (!eq) return false;
            }
            return true;
        }

        private void storeBufferKeysNoNull(int gid, ColumnarBuffer pb, int row) {
            for (int g = 0; g < gCount; g++) {
                int col = groupKeyCols[g];
                if (isCanonStr(g)) {
                    intKeys[g][gid] = pb.intCols[col][row];
                    continue;
                }
                switch (groupTypes[g]) {
                    case INTEGER, DATE -> {
                        int val = pb.intCols[col][row];
                        if (usePackedThreeInt) setPackedInt(g, gid, val);
                        else intKeys[g][gid] = val;
                    }
                    case BIGINT -> longKeys[g][gid] = pb.longCols[col][row];
                    case DOUBLE -> doubleKeys[g][gid] = pb.doubleCols[col][row];
                    case BOOLEAN -> boolKeys[g][gid] = pb.boolCols[col][row];
                    case VARCHAR -> storeStringKey(g, gid, pb.strBytes[col], pb.strOffsets[col][row], pb.strLengths[col][row]);
                }
            }
        }

        private void storeBufferKeys(int gid, ColumnarBuffer pb, int row) {
            for (int g = 0; g < gCount; g++) {
                int col = groupKeyCols[g];
                if (!pb.isValid(col, row)) {
                    markKeyNull(g, gid);
                    continue;
                }
                if (isCanonStr(g)) {
                    intKeys[g][gid] = pb.intCols[col][row];
                    continue;
                }
                switch (groupTypes[g]) {
                    case INTEGER, DATE -> {
                        int val = pb.intCols[col][row];
                        if (usePackedThreeInt) setPackedInt(g, gid, val);
                        else intKeys[g][gid] = val;
                    }
                    case BIGINT -> longKeys[g][gid] = pb.longCols[col][row];
                    case DOUBLE -> doubleKeys[g][gid] = pb.doubleCols[col][row];
                    case BOOLEAN -> boolKeys[g][gid] = pb.boolCols[col][row];
                    case VARCHAR -> storeStringKey(g, gid, pb.strBytes[col], pb.strOffsets[col][row], pb.strLengths[col][row]);
                }
            }
        }

        private void accumulateBufferBatch(ColumnarBuffer pb, int n, int[] gids) {
            for (int a = 0; a < aCount; a++) {
                BoundExpr.AggSpec spec = aggs.get(a);
                int col = aggArgCols[a];
                long[] cnt = countStates[a];
                switch (spec.func()) {
                    case COUNT_STAR -> {
                        for (int i = 0; i < n; i++) cnt[gids[i]]++;
                    }
                    case COUNT -> {
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                for (int i = 0; i < n; i++) cnt[gids[i]]++;
                            }
                            break;
                        }
                        if (pb.nullBits[col] == null) {
                            for (int i = 0; i < n; i++) cnt[gids[i]]++;
                        } else {
                            for (int i = 0; i < n; i++) {
                                if (pb.isValid(col, i)) cnt[gids[i]]++;
                            }
                        }
                    }
                    case SUM, AVG -> {
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                if (doubleStates[a] != null) {
                                    double cv = c.asDouble();
                                    double[] ds = doubleStates[a];
                                    if (cnt != null) { for (int i = 0; i < n; i++) { int g = gids[i]; ds[g] += cv; cnt[g]++; } }
                                    else { for (int i = 0; i < n; i++) ds[gids[i]] += cv; }
                                } else {
                                    long cv = c.asLong();
                                    long[] ls = longStates[a];
                                    if (cnt != null) { for (int i = 0; i < n; i++) { int g = gids[i]; ls[g] += cv; cnt[g]++; } }
                                    else { for (int i = 0; i < n; i++) ls[gids[i]] += cv; }
                                }
                            }
                            break;
                        }
                        boolean allValid = pb.nullBits[col] == null;
                        DataType dt = pb.types[col];
                        if (doubleStates[a] != null) {
                            double[] ds = doubleStates[a];
                            if (allValid && dt == DataType.DOUBLE) {
                                double[] src = pb.doubleCols[col];
                                if (cnt != null) { for (int i = 0; i < n; i++) { int g = gids[i]; ds[g] += src[i]; cnt[g]++; } }
                                else { for (int i = 0; i < n; i++) ds[gids[i]] += src[i]; }
                            } else if (allValid && (dt == DataType.INTEGER || dt == DataType.DATE)) {
                                int[] src = pb.intCols[col];
                                if (cnt != null) { for (int i = 0; i < n; i++) { int g = gids[i]; ds[g] += src[i]; cnt[g]++; } }
                                else { for (int i = 0; i < n; i++) ds[gids[i]] += src[i]; }
                            } else if (allValid && dt == DataType.BIGINT) {
                                long[] src = pb.longCols[col];
                                if (cnt != null) { for (int i = 0; i < n; i++) { int g = gids[i]; ds[g] += src[i]; cnt[g]++; } }
                                else { for (int i = 0; i < n; i++) ds[gids[i]] += src[i]; }
                            } else {
                                for (int i = 0; i < n; i++) {
                                    if (!allValid && !pb.isValid(col, i)) continue;
                                    int g = gids[i];
                                    double v = dt == DataType.DOUBLE ? pb.doubleCols[col][i]
                                            : (dt == DataType.BIGINT ? pb.longCols[col][i] : pb.intCols[col][i]);
                                    ds[g] += v;
                                    cnt[g]++;
                                }
                            }
                        } else {
                            long[] ls = longStates[a];
                            if (allValid && (dt == DataType.INTEGER || dt == DataType.DATE)) {
                                int[] src = pb.intCols[col];
                                if (cnt != null) { for (int i = 0; i < n; i++) { int g = gids[i]; ls[g] += src[i]; cnt[g]++; } }
                                else { for (int i = 0; i < n; i++) ls[gids[i]] += src[i]; }
                            } else if (allValid && dt == DataType.BIGINT) {
                                long[] src = pb.longCols[col];
                                if (cnt != null) { for (int i = 0; i < n; i++) { int g = gids[i]; ls[g] += src[i]; cnt[g]++; } }
                                else { for (int i = 0; i < n; i++) ls[gids[i]] += src[i]; }
                            } else {
                                for (int i = 0; i < n; i++) {
                                    if (!allValid && !pb.isValid(col, i)) continue;
                                    int g = gids[i];
                                    ls[g] += (dt == DataType.BIGINT ? pb.longCols[col][i] : pb.intCols[col][i]);
                                    cnt[g]++;
                                }
                            }
                        }
                    }
                    case MIN, MAX -> {
                        boolean isMin = spec.func() == BoundExpr.AggSpec.AggFunc.MIN;
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                if (doubleStates[a] != null) {
                                    double cv = c.asDouble();
                                    double[] ds = doubleStates[a];
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        if (cnt[g] == 0 || (isMin ? cv < ds[g] : cv > ds[g])) ds[g] = cv;
                                        cnt[g]++;
                                    }
                                } else if (longStates[a] != null) {
                                    long cv = c.asLong();
                                    long[] ls = longStates[a];
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        if (cnt[g] == 0 || (isMin ? cv < ls[g] : cv > ls[g])) ls[g] = cv;
                                        cnt[g]++;
                                    }
                                } else if (intStates[a] != null) {
                                    int cv = c.asInt();
                                    int[] is = intStates[a];
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        if (cnt[g] == 0 || (isMin ? cv < is[g] : cv > is[g])) is[g] = cv;
                                        cnt[g]++;
                                    }
                                }
                            }
                            break;
                        }
                        boolean allValid = pb.nullBits[col] == null;
                        if (doubleStates[a] != null) {
                            double[] ds = doubleStates[a];
                            double[] src = pb.doubleCols[col];
                            if (allValid) {
                                if (isMin) {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        double val = src[i];
                                        if (val < ds[g]) ds[g] = val;
                                        cnt[g]++;
                                    }
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        double val = src[i];
                                        if (val > ds[g]) ds[g] = val;
                                        cnt[g]++;
                                    }
                                }
                            } else {
                                for (int i = 0; i < n; i++) {
                                    if (!pb.isValid(col, i)) continue;
                                    int g = gids[i];
                                    double val = src[i];
                                    if (isMin ? val < ds[g] : val > ds[g]) ds[g] = val;
                                    cnt[g]++;
                                }
                            }
                        } else if (longStates[a] != null) {
                            long[] ls = longStates[a];
                            long[] src = pb.longCols[col];
                            for (int i = 0; i < n; i++) {
                                if (!allValid && !pb.isValid(col, i)) continue;
                                int g = gids[i];
                                long val = src[i];
                                if (isMin ? val < ls[g] : val > ls[g]) ls[g] = val;
                                cnt[g]++;
                            }
                        } else if (intStates[a] != null) {
                            int[] is = intStates[a];
                            int[] src = pb.intCols[col];
                            if (allValid) {
                                if (isMin) {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        int val = src[i];
                                        if (val < is[g]) is[g] = val;
                                        cnt[g]++;
                                    }
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        int val = src[i];
                                        if (val > is[g]) is[g] = val;
                                        cnt[g]++;
                                    }
                                }
                            } else {
                                for (int i = 0; i < n; i++) {
                                    if (!pb.isValid(col, i)) continue;
                                    int g = gids[i];
                                    int val = src[i];
                                    if (isMin ? val < is[g] : val > is[g]) is[g] = val;
                                    cnt[g]++;
                                }
                            }
                        } else if (boolStates[a] != null) {
                            byte[] bs = boolStates[a];
                            byte[] src = pb.boolCols[col];
                            for (int i = 0; i < n; i++) {
                                if (!allValid && !pb.isValid(col, i)) continue;
                                int g = gids[i];
                                byte val = src[i];
                                if (cnt[g] == 0 || (isMin ? val < bs[g] : val > bs[g])) bs[g] = val;
                                cnt[g]++;
                            }
                        } else if (aggStrValues[a] != null) {
                            byte[][] as = aggStrValues[a];
                            byte[] sb = pb.strBytes[col];
                            int[] so = pb.strOffsets[col];
                            int[] slen = pb.strLengths[col];
                            for (int i = 0; i < n; i++) {
                                if (!allValid && !pb.isValid(col, i)) continue;
                                int g = gids[i];
                                int off = so[i], len = slen[i];
                                byte[] cur = as[g];
                                if (cur == null) {
                                    as[g] = Arrays.copyOfRange(sb, off, off + len);
                                } else {
                                    int cmp = Arrays.compareUnsigned(sb, off, off + len, cur, 0, cur.length);
                                    if (isMin ? cmp < 0 : cmp > 0) {
                                        as[g] = Arrays.copyOfRange(sb, off, off + len);
                                    }
                                }
                                cnt[g]++;
                            }
                        }
                    }
                }
            }
        }

        private void sinkGeneral(DataChunk chunk, int n) {
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            ensureGids(n);
            int[] gids = gidsScratch;

            boolean useColumnarHash = !(isOneInt || isOneLong || isTwoInt || isThreeInt || isIntLong || isStrInt || isOneStr)
                    && !chunkHasNullKeys(chunk);
            long[] preHashes = useColumnarHash ? computeGeneralChunkHashes(chunk, n, idx) : null;

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                long h = preHashes != null ? preHashes[i] : hashChunkKeys(chunk, r);
                int s = ((int) h) & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (getGroupHash(gid) == h && keysEqualChunk(gid, chunk, r)) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & slotMask;
                }
                if (found == -1) {
                    if ((groupCount + 1) * 2 >= slots.length) {
                        rehash(slots.length * 2);
                        s = ((int) h) & slotMask;
                        while (slots[s] != -1) s = (s + 1) & slotMask;
                    }
                    found = groupCount++;
                    ensureGroupCount(groupCount);
                    slots[s] = found;
                    setGroupHash(found, h);
                    storeChunkKeys(found, chunk, r);
                    initAggRow(found);
                }
                gids[i] = found;
            }
            accumulateBatch(chunk, n, idx, gids);
        }

        private void accumulateBatch(DataChunk chunk, int n, int[] idx, int[] gids) {
            for (int a = 0; a < aCount; a++) {
                BoundExpr.AggSpec spec = aggs.get(a);
                int col = aggArgCols[a];
                long[] cnt = countStates[a];
                switch (spec.func()) {
                    case COUNT_STAR -> {
                        for (int i = 0; i < n; i++) cnt[gids[i]]++;
                    }
                    case COUNT -> {
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                for (int i = 0; i < n; i++) cnt[gids[i]]++;
                            }
                            break;
                        }
                        ColumnVector v = chunk.vectors[col];
                        if (v.validity.allValid) {
                            for (int i = 0; i < n; i++) cnt[gids[i]]++;
                        } else {
                            for (int i = 0; i < n; i++) {
                                if (v.validity.isValid(idx != null ? idx[i] : i)) cnt[gids[i]]++;
                            }
                        }
                    }
                    case SUM, AVG -> {
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                if (doubleStates[a] != null) {
                                    double cv = c.asDouble();
                                    double[] ds = doubleStates[a];
                                    if (cnt != null) {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ds[g] += cv;
                                            cnt[g]++;
                                        }
                                    } else {
                                        for (int i = 0; i < n; i++) ds[gids[i]] += cv;
                                    }
                                } else {
                                    long cv = c.asLong();
                                    long[] ls = longStates[a];
                                    if (cnt != null) {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ls[g] += cv;
                                            cnt[g]++;
                                        }
                                    } else {
                                        for (int i = 0; i < n; i++) ls[gids[i]] += cv;
                                    }
                                }
                            }
                            break;
                        }
                        ColumnVector v = chunk.vectors[col];
                        if (doubleStates[a] != null) {
                            double[] ds = doubleStates[a];
                            if (v.validity.allValid && v instanceof DoubleColumnVector dv) {
                                double[] src = dv.data;
                                if (cnt != null) {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ds[g] += src[i];
                                            cnt[g]++;
                                        }
                                    } else {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ds[g] += src[idx[i]];
                                            cnt[g]++;
                                        }
                                    }
                                } else {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) ds[gids[i]] += src[i];
                                    } else {
                                        for (int i = 0; i < n; i++) ds[gids[i]] += src[idx[i]];
                                    }
                                }
                            } else if (v.validity.allValid && v instanceof IntColumnVector iv) {
                                int[] src = iv.data;
                                if (cnt != null) {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ds[g] += src[i];
                                            cnt[g]++;
                                        }
                                    } else {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ds[g] += src[idx[i]];
                                            cnt[g]++;
                                        }
                                    }
                                } else {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) ds[gids[i]] += src[i];
                                    } else {
                                        for (int i = 0; i < n; i++) ds[gids[i]] += src[idx[i]];
                                    }
                                }
                            } else if (v.validity.allValid && v instanceof LongColumnVector lv) {
                                long[] src = lv.data;
                                if (cnt != null) {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ds[g] += src[i];
                                            cnt[g]++;
                                        }
                                    } else {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ds[g] += src[idx[i]];
                                            cnt[g]++;
                                        }
                                    }
                                } else {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) ds[gids[i]] += src[i];
                                    } else {
                                        for (int i = 0; i < n; i++) ds[gids[i]] += src[idx[i]];
                                    }
                                }
                            } else {
                                for (int i = 0; i < n; i++) {
                                    int r = idx != null ? idx[i] : i;
                                    if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                    int g = gids[i];
                                    ds[g] += readAsDouble(v, r);
                                    if (cnt != null) cnt[g]++;
                                }
                            }
                        } else {
                            long[] ls = longStates[a];
                            if (v.validity.allValid && v instanceof IntColumnVector iv) {
                                int[] src = iv.data;
                                if (cnt != null) {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ls[g] += src[i];
                                            cnt[g]++;
                                        }
                                    } else {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ls[g] += src[idx[i]];
                                            cnt[g]++;
                                        }
                                    }
                                } else {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) ls[gids[i]] += src[i];
                                    } else {
                                        for (int i = 0; i < n; i++) ls[gids[i]] += src[idx[i]];
                                    }
                                }
                            } else if (v.validity.allValid && v instanceof LongColumnVector lv) {
                                long[] src = lv.data;
                                if (cnt != null) {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ls[g] += src[i];
                                            cnt[g]++;
                                        }
                                    } else {
                                        for (int i = 0; i < n; i++) {
                                            int g = gids[i];
                                            ls[g] += src[idx[i]];
                                            cnt[g]++;
                                        }
                                    }
                                } else {
                                    if (idx == null) {
                                        for (int i = 0; i < n; i++) ls[gids[i]] += src[i];
                                    } else {
                                        for (int i = 0; i < n; i++) ls[gids[i]] += src[idx[i]];
                                    }
                                }
                            } else {
                                for (int i = 0; i < n; i++) {
                                    int r = idx != null ? idx[i] : i;
                                    if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                    int g = gids[i];
                                    ls[g] += readAsLong(v, r);
                                    if (cnt != null) cnt[g]++;
                                }
                            }
                        }
                    }
                    case MIN, MAX -> {
                        boolean isMin = spec.func() == BoundExpr.AggSpec.AggFunc.MIN;
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                for (int i = 0; i < n; i++) updateMinMaxConst(a, gids[i], isMin, c, 1);
                            }
                            break;
                        }
                        ColumnVector v = chunk.vectors[col];
                        if (v.validity.allValid && doubleStates[a] != null) {
                            double[] ds = doubleStates[a];
                            double[] src = ((DoubleColumnVector) v).data;
                            if (isMin) {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        double x = src[i];
                                        if (x < ds[g] || cnt[g] == 0) { ds[g] = x; cnt[g] = 1L; }
                                    }
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        double x = src[idx[i]];
                                        if (x < ds[g] || cnt[g] == 0) { ds[g] = x; cnt[g] = 1L; }
                                    }
                                }
                            } else {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        double x = src[i];
                                        if (x > ds[g] || cnt[g] == 0) { ds[g] = x; cnt[g] = 1L; }
                                    }
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        double x = src[idx[i]];
                                        if (x > ds[g] || cnt[g] == 0) { ds[g] = x; cnt[g] = 1L; }
                                    }
                                }
                            }
                        } else if (v.validity.allValid && intStates[a] != null) {
                            int[] is = intStates[a];
                            int[] src = ((IntColumnVector) v).data;
                            if (isMin) {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        int x = src[i];
                                        if (x < is[g] || cnt[g] == 0) { is[g] = x; cnt[g] = 1L; }
                                    }
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        int x = src[idx[i]];
                                        if (x < is[g] || cnt[g] == 0) { is[g] = x; cnt[g] = 1L; }
                                    }
                                }
                            } else {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        int x = src[i];
                                        if (x > is[g] || cnt[g] == 0) { is[g] = x; cnt[g] = 1L; }
                                    }
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        int x = src[idx[i]];
                                        if (x > is[g] || cnt[g] == 0) { is[g] = x; cnt[g] = 1L; }
                                    }
                                }
                            }
                        } else if (v.validity.allValid && longStates[a] != null) {
                            long[] ls = longStates[a];
                            long[] src = ((LongColumnVector) v).data;
                            if (isMin) {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        long x = src[i];
                                        if (x < ls[g] || cnt[g] == 0) { ls[g] = x; cnt[g] = 1L; }
                                    }
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        long x = src[idx[i]];
                                        if (x < ls[g] || cnt[g] == 0) { ls[g] = x; cnt[g] = 1L; }
                                    }
                                }
                            } else {
                                if (idx == null) {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        long x = src[i];
                                        if (x > ls[g] || cnt[g] == 0) { ls[g] = x; cnt[g] = 1L; }
                                    }
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        long x = src[idx[i]];
                                        if (x > ls[g] || cnt[g] == 0) { ls[g] = x; cnt[g] = 1L; }
                                    }
                                }
                            }
                        } else if (v.validity.allValid && aggStrValues[a] != null && ((StringColumnVector) v).isDictionaryEncoded) {
                            StringColumnVector sv = (StringColumnVector) v;
                            byte[][] dv = sv.dictValues;
                            int[] codes = sv.dictCodes;
                            byte[][] ss = aggStrValues[a];
                            for (int i = 0; i < n; i++) {
                                int g = gids[i];
                                byte[] b = dv[codes[idx != null ? idx[i] : i]];
                                byte[] cur = ss[g];
                                if (cur == null || cnt[g] == 0) {
                                    ss[g] = b;
                                    cnt[g] = 1L;
                                } else if (b != cur) {
                                    int cmp = Arrays.compareUnsigned(b, cur);
                                    if (isMin ? cmp < 0 : cmp > 0) {
                                        ss[g] = b;
                                    }
                                }
                            }
                        } else {
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                updateMinMaxRow(a, gids[i], isMin, v, r);
                            }
                        }
                    }
                }
            }
        }

        long hashChunkKeys(DataChunk chunk, int row) {
            if (isOneInt) {
                ColumnVector v0 = chunk.vectors[groupKeyCols[0]];
                if (!v0.validity.allValid && !v0.validity.isValid(row)) return (long) NULL_ONE_INT_HASH;
                return (long) HashJoinTable.mix32(((IntColumnVector) v0).data[row]);
            }
            if (isOneLong) {
                ColumnVector v0 = chunk.vectors[groupKeyCols[0]];
                if (!v0.validity.allValid && !v0.validity.isValid(row)) return NULL_KEY_HASH_64;
                return HashJoinTable.mix64(((LongColumnVector) v0).data[row]);
            }
            if (isTwoInt) {
                ColumnVector v0 = chunk.vectors[groupKeyCols[0]];
                ColumnVector v1 = chunk.vectors[groupKeyCols[1]];
                int h0 = (!v0.validity.allValid && !v0.validity.isValid(row)) ? NULL_ONE_INT_HASH : ((IntColumnVector) v0).data[row];
                int h1 = (!v1.validity.allValid && !v1.validity.isValid(row)) ? (NULL_ONE_INT_HASH ^ 0x9e3779b9) : HashJoinTable.mix32(((IntColumnVector) v1).data[row]);
                return (long) HashJoinTable.mix32(h0 ^ h1);
            }
            if (isThreeInt) {
                ColumnVector v0 = chunk.vectors[groupKeyCols[0]];
                ColumnVector v1 = chunk.vectors[groupKeyCols[1]];
                ColumnVector v2 = chunk.vectors[groupKeyCols[2]];
                int h2 = (!v2.validity.allValid && !v2.validity.isValid(row)) ? (NULL_ONE_INT_HASH ^ 0x517cc1b7) : HashJoinTable.mix32(((IntColumnVector) v2).data[row]);
                int k1 = (!v1.validity.allValid && !v1.validity.isValid(row)) ? (NULL_ONE_INT_HASH ^ 0x9e3779b9) : ((IntColumnVector) v1).data[row];
                int h1 = HashJoinTable.mix32(k1 ^ h2);
                int h0 = (!v0.validity.allValid && !v0.validity.isValid(row)) ? NULL_ONE_INT_HASH : ((IntColumnVector) v0).data[row];
                return (long) HashJoinTable.mix32(h0 ^ h1);
            }
            if (isIntLong) {
                ColumnVector v0 = chunk.vectors[groupKeyCols[0]];
                ColumnVector v1 = chunk.vectors[groupKeyCols[1]];
                boolean val0 = v0.validity.allValid || v0.validity.isValid(row);
                boolean val1 = v1.validity.allValid || v1.validity.isValid(row);
                if (val0 && val1) {
                    return hashIntLong(((IntColumnVector) v0).data[row], ((LongColumnVector) v1).data[row]);
                }
                long h0 = val0 ? HashJoinTable.mix64(((IntColumnVector) v0).data[row]) : NULL_KEY_HASH_64;
                long h1 = val1 ? HashJoinTable.mix64(((LongColumnVector) v1).data[row]) : (NULL_KEY_HASH_64 ^ 0x517cc1b727220a95L);
                return h0 ^ h1;
            }
            if (isStrInt) {
                StringColumnVector sv0 = (StringColumnVector) chunk.vectors[groupKeyCols[0]];
                ColumnVector v1 = chunk.vectors[groupKeyCols[1]];
                long h0 = (!sv0.validity.allValid && !sv0.validity.isValid(row))
                        ? NULL_KEY_HASH_64
                        : StringColumnVector.hashBytes(sv0.getBytesRef(row), sv0.getOffset(row), sv0.getLength(row));
                long h1 = (!v1.validity.allValid && !v1.validity.isValid(row))
                        ? (NULL_KEY_HASH_64 ^ 0x517cc1b727220a95L)
                        : HashJoinTable.mix64(((IntColumnVector) v1).data[row]);
                return h0 ^ h1;
            }
            if (isOneStr) {
                StringColumnVector sv0 = (StringColumnVector) chunk.vectors[groupKeyCols[0]];
                if (!sv0.validity.allValid && !sv0.validity.isValid(row)) return NULL_KEY_HASH_64;
                return StringColumnVector.hashBytes(sv0.getBytesRef(row), sv0.getOffset(row), sv0.getLength(row));
            }
            long h = 0xcbf29ce484222325L;
            for (int g = 0; g < gCount; g++) {
                ColumnVector v = chunk.vectors[groupKeyCols[g]];
                long kh;
                if (!v.validity.allValid && !v.validity.isValid(row)) {
                    kh = NULL_KEY_HASH_64;
                } else {
                    kh = switch (groupTypes[g]) {
                        case INTEGER, DATE -> HashJoinTable.mix64(((IntColumnVector) v).data[row]);
                        case BIGINT -> HashJoinTable.mix64(((LongColumnVector) v).data[row]);
                        case DOUBLE -> {
                            double d = ((DoubleColumnVector) v).data[row];
                            yield HashJoinTable.mix64(d == 0.0 ? 0L : Double.doubleToRawLongBits(d));
                        }
                        case BOOLEAN -> ((BooleanColumnVector) v).data[row];
                        case VARCHAR -> {
                            StringColumnVector sv = (StringColumnVector) v;
                            yield StringColumnVector.hashBytes(sv.getBytesRef(row), sv.getOffset(row), sv.getLength(row));
                        }
                    };
                }
                h = HashJoinTable.mix64(h ^ kh);
            }
            return h;
        }

        private boolean stringEqualsBytes(int g, int gid, byte[] src, int off, int len) {
            if (strLengths[g][gid] != len) return false;
            if (len == 0) return true;
            if (useStrInline) {
                if (strFirst8[g][gid] != loadFirst8(src, off, len)) return false;
                if (len <= 8) return true;
                if (strLast8[g][gid] != loadLast8(src, off, len)) return false;
                if (len <= 16) return true;
                int gOff = strOffsets[g][gid];
                return Arrays.equals(strBytes[g], gOff + 8, gOff + len - 8, src, off + 8, off + len - 8);
            }
            int gOff = strOffsets[g][gid];
            return Arrays.equals(strBytes[g], gOff, gOff + len, src, off, off + len);
        }

        private boolean keysEqualChunk(int gid, DataChunk chunk, int row) {
            for (int g = 0; g < gCount; g++) {
                ColumnVector v = chunk.vectors[groupKeyCols[g]];
                boolean kNull = keyIsNull[g] != null && keyIsNull[g][gid];
                boolean cNull = !v.validity.allValid && !v.validity.isValid(row);
                if (kNull || cNull) {
                    if (kNull != cNull) return false;
                    continue;
                }
                boolean eq = switch (groupTypes[g]) {
                    case INTEGER, DATE -> (usePackedThreeInt ? getPackedInt(g, gid) : intKeys[g][gid]) == ((IntColumnVector) v).data[row];
                    case BIGINT -> longKeys[g][gid] == ((LongColumnVector) v).data[row];
                    case DOUBLE -> {
                        double a = doubleKeys[g][gid];
                        double b = ((DoubleColumnVector) v).data[row];
                        yield a == b || (Double.isNaN(a) && Double.isNaN(b));
                    }
                    case BOOLEAN -> boolKeys[g][gid] == ((BooleanColumnVector) v).data[row];
                    case VARCHAR -> {
                        StringColumnVector sv = (StringColumnVector) v;
                        yield stringEqualsBytes(g, gid, sv.getBytesRef(row), sv.getOffset(row), sv.getLength(row));
                    }
                };
                if (!eq) return false;
            }
            return true;
        }

        private void storeChunkKeys(int gid, DataChunk chunk, int row) {
            for (int g = 0; g < gCount; g++) {
                ColumnVector v = chunk.vectors[groupKeyCols[g]];
                if (!v.validity.allValid && !v.validity.isValid(row)) {
                    markKeyNull(g, gid);
                    continue;
                }
                switch (groupTypes[g]) {
                    case INTEGER, DATE -> {
                        int val = ((IntColumnVector) v).data[row];
                        if (usePackedThreeInt) setPackedInt(g, gid, val);
                        else intKeys[g][gid] = val;
                    }
                    case BIGINT -> longKeys[g][gid] = ((LongColumnVector) v).data[row];
                    case DOUBLE -> doubleKeys[g][gid] = ((DoubleColumnVector) v).data[row];
                    case BOOLEAN -> boolKeys[g][gid] = ((BooleanColumnVector) v).data[row];
                    case VARCHAR -> {
                        StringColumnVector sv = (StringColumnVector) v;
                        storeStringKey(g, gid, sv.getBytesRef(row), sv.getOffset(row), sv.getLength(row));
                    }
                }
            }
        }

        private void storeStringKey(int g, int gid, byte[] src, int off, int len) {
            if (useStrInline) {
                storeStringKeyPreloaded(g, gid, src, off, len, loadFirst8(src, off, len), loadLast8(src, off, len));
                return;
            }
            int pos = strBytesUsed[g];
            byte[] dst = strBytes[g];
            if (dst == null || pos + len > dst.length) {
                int nextCap = dst == null ? Math.max(64, capacity * 12) : dst.length * 2;
                dst = dst == null ? new byte[Math.max(pos + len, nextCap)] : Arrays.copyOf(dst, Math.max(pos + len, nextCap));
                strBytes[g] = dst;
            }
            if (strOffsets[g] == null) strOffsets[g] = new int[capacity];
            if (len > 0) System.arraycopy(src, off, dst, pos, len);
            strOffsets[g][gid] = pos;
            strLengths[g][gid] = len;
            strBytesUsed[g] = pos + len;
            totalStrBytes[g] += len;
        }

        private void storeStringKeyPreloaded(int g, int gid, byte[] src, int off, int len, long f8, long l8) {
            strLengths[g][gid] = len;
            strFirst8[g][gid] = f8;
            strLast8[g][gid] = l8;
            totalStrBytes[g] += len;
            if (len > 16) {
                int[] offs = strOffsets[g];
                if (offs == null) {
                    offs = new int[capacity];
                    strOffsets[g] = offs;
                }
                int pos = strBytesUsed[g];
                byte[] dst = strBytes[g];
                if (dst == null) {
                    dst = new byte[Math.max(256, len * 8)];
                    strBytes[g] = dst;
                } else if (pos + len > dst.length) {
                    dst = Arrays.copyOf(dst, Math.max(pos + len, dst.length * 2));
                    strBytes[g] = dst;
                }
                System.arraycopy(src, off, dst, pos, len);
                offs[gid] = pos;
                strBytesUsed[g] = pos + len;
            }
        }

        private void storeStringKeyInlineOnly(int g, int gid, int len, long f8, long l8) {
            strLengths[g][gid] = len;
            strFirst8[g][gid] = f8;
            strLast8[g][gid] = l8;
            totalStrBytes[g] += len;
        }

        private boolean keysEqualTable(int gid, AggTable other, int ogid) {
            for (int g = 0; g < gCount; g++) {
                boolean kNull = keyIsNull[g] != null && keyIsNull[g][gid];
                boolean oNull = other.keyIsNull[g] != null && other.keyIsNull[g][ogid];
                if (kNull || oNull) {
                    if (kNull != oNull) return false;
                    continue;
                }
                if (isCanonStr(g)) {
                    if (intKeys[g][gid] != other.intKeys[g][ogid]) return false;
                    continue;
                }
                boolean eq = switch (groupTypes[g]) {
                    case INTEGER, DATE -> (usePackedThreeInt ? getPackedInt(g, gid) : intKeys[g][gid])
                            == (other.usePackedThreeInt ? other.getPackedInt(g, ogid) : other.intKeys[g][ogid]);
                    case BIGINT -> longKeys[g][gid] == other.longKeys[g][ogid];
                    case DOUBLE -> {
                        double a = doubleKeys[g][gid];
                        double b = other.doubleKeys[g][ogid];
                        yield a == b || (Double.isNaN(a) && Double.isNaN(b));
                    }
                    case BOOLEAN -> boolKeys[g][gid] == other.boolKeys[g][ogid];
                    case VARCHAR -> {
                        int l1 = strLengths[g][gid];
                        int l2 = other.strLengths[g][ogid];
                        if (l1 != l2) yield false;
                        if (useStrInline) {
                            yield strFirst8[g][gid] == other.strFirst8[g][ogid]
                                    && (l1 <= 8 || (strLast8[g][gid] == other.strLast8[g][ogid]
                                    && (l1 <= 16 || Arrays.equals(
                                    strBytes[g], strOffsets[g][gid] + 8, strOffsets[g][gid] + l1 - 8,
                                    other.strBytes[g], other.strOffsets[g][ogid] + 8, other.strOffsets[g][ogid] + l2 - 8))));
                        }
                        yield Arrays.equals(
                                strBytes[g], strOffsets[g][gid], strOffsets[g][gid] + l1,
                                other.strBytes[g], other.strOffsets[g][ogid], other.strOffsets[g][ogid] + l2);
                    }
                };
                if (!eq) return false;
            }
            return true;
        }

        void mergeFrom(AggTable other) {
            if (isScalar) {
                mergeAggRow(0, other, 0);
                return;
            }
            for (int og = 0; og < other.groupCount; og++) {
                mergeSingleGroupFrom(other, og);
            }
        }

        void mergeSingleGroupFrom(AggTable other, int og) {
            if (isScalar) {
                mergeAggRow(0, other, 0);
                return;
            }
            // Promote lazy SUM countState BEFORE inserting a new group so existing groups get count=1
            if (hasLazySum) {
                for (int a = 0; a < aCount; a++) {
                    if (other.countStates[a] != null && countStates[a] == null) {
                        ensureSumCountState(a);
                    }
                }
            }
            boolean fastOneInt = isOneInt && keyIsNull[0] == null && (other.keyIsNull[0] == null || !other.keyIsNull[0][og]);
            long h = other.getGroupHash(og);
            int s = ((int) h) & slotMask;
            int found = -1;
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (fastOneInt ? (intKeys[0][gid] == other.intKeys[0][og])
                        : (getGroupHash(gid) == h && keysEqualTable(gid, other, og))) {
                    found = gid;
                    break;
                }
                s = (s + 1) & slotMask;
            }
            if (found == -1) {
                if ((groupCount + 1) * 2 >= slots.length) {
                    rehash(slots.length * 2);
                    s = ((int) h) & slotMask;
                    while (slots[s] != -1) s = (s + 1) & slotMask;
                }
                found = groupCount++;
                ensureGroupCount(groupCount);
                slots[s] = found;
                setGroupHash(found, h);
                for (int g = 0; g < gCount; g++) {
                    if (other.keyIsNull[g] != null && other.keyIsNull[g][og]) {
                        markKeyNull(g, found);
                        continue;
                    }
                    if (isCanonStr(g)) {
                        intKeys[g][found] = other.intKeys[g][og];
                        continue;
                    }
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> {
                            int val = other.usePackedThreeInt ? other.getPackedInt(g, og) : other.intKeys[g][og];
                            if (usePackedThreeInt) setPackedInt(g, found, val);
                            else intKeys[g][found] = val;
                        }
                        case BIGINT -> longKeys[g][found] = other.longKeys[g][og];
                        case DOUBLE -> doubleKeys[g][found] = other.doubleKeys[g][og];
                        case BOOLEAN -> boolKeys[g][found] = other.boolKeys[g][og];
                        case VARCHAR -> {
                            int len = other.strLengths[g][og];
                            if (useStrInline && len <= 16) {
                                storeStringKeyInlineOnly(g, found, len, other.strFirst8[g][og], other.strLast8[g][og]);
                            } else {
                                storeStringKeyPreloaded(g, found, other.strBytes[g], other.strOffsets[g][og], len,
                                        other.strFirst8[g][og], other.strLast8[g][og]);
                            }
                        }
                    }
                }
                initAggRow(found);
            }
            mergeAggRow(found, other, og);
        }

        private void mergeAggRow(int gid, AggTable other, int ogid) {
            for (int a = 0; a < aCount; a++) {
                BoundExpr.AggSpec.AggFunc fn = aggs.get(a).func();
                switch (fn) {
                    case COUNT_STAR, COUNT -> countStates[a][gid] += other.countStates[a][ogid];
                    case SUM, AVG -> {
                        if (doubleStates[a] != null) doubleStates[a][gid] += other.doubleStates[a][ogid];
                        if (longStates[a] != null) longStates[a][gid] += other.longStates[a][ogid];
                        if (other.countStates[a] != null) {
                            ensureSumCountState(a)[gid] += other.countStates[a][ogid];
                        } else if (countStates[a] != null) {
                            countStates[a][gid] += 1L;
                        }
                    }
                    case MIN, MAX -> {
                        if (other.countStates[a][ogid] == 0) break;
                        boolean isMin = fn == BoundExpr.AggSpec.AggFunc.MIN;
                        boolean first = countStates[a][gid] == 0;
                        countStates[a][gid] += other.countStates[a][ogid];
                        if (doubleStates[a] != null) {
                            double o = other.doubleStates[a][ogid];
                            if (first || (isMin ? o < doubleStates[a][gid] : o > doubleStates[a][gid])) doubleStates[a][gid] = o;
                        } else if (longStates[a] != null) {
                            long o = other.longStates[a][ogid];
                            if (first || (isMin ? o < longStates[a][gid] : o > longStates[a][gid])) longStates[a][gid] = o;
                        } else if (boolStates[a] != null) {
                            byte o = other.boolStates[a][ogid];
                            if (first || (isMin ? o < boolStates[a][gid] : o > boolStates[a][gid])) boolStates[a][gid] = o;
                        } else if (aggStrValues[a] != null) {
                            byte[] o = other.aggStrValues[a][ogid];
                            byte[] cur = aggStrValues[a][gid];
                            if (o != null && (first || cur == null || (isMin ? Arrays.compareUnsigned(o, cur) < 0 : Arrays.compareUnsigned(o, cur) > 0))) {
                                aggStrValues[a][gid] = o;
                            }
                        } else if (intStates[a] != null) {
                            int o = other.intStates[a][ogid];
                            if (first || (isMin ? o < intStates[a][gid] : o > intStates[a][gid])) intStates[a][gid] = o;
                        }
                    }
                }
            }
        }

        ColumnarBuffer materialize() {
            ColumnarBuffer buf = new ColumnarBuffer(outputTypes, Math.max(1, groupCount));
            buf.rowCount = groupCount;
            byte[][][] dictSnaps = snapshotCanonDicts();
            materializeInto(buf, 0, true, dictSnaps);
            return buf;
        }

        void materializeInto(ColumnarBuffer buf, int baseRow) {
            materializeInto(buf, baseRow, true, snapshotCanonDicts());
        }

        private void appendTableStringToBuf(int g, int r, ColumnarBuffer buf, int dstRow) {
            int len = strLengths[g][r];
            if (useStrInline && len <= 16) {
                int pos = buf.strBytesUsed[g];
                byte[] dst = buf.strBytes[g];
                if (pos + len > dst.length) {
                    int nextCap = dst.length == 0 ? 1024 : dst.length * 2;
                    dst = Arrays.copyOf(dst, Math.max(pos + len, nextCap));
                    buf.strBytes[g] = dst;
                }
                writeInline16(dst, pos, len, strFirst8[g][r], strLast8[g][r]);
                buf.strOffsets[g][dstRow] = pos;
                buf.strLengths[g][dstRow] = len;
                buf.strBytesUsed[g] = pos + len;
            } else {
                buf.appendStringRaw(g, dstRow, strBytes[g], strOffsets[g][r], len);
            }
        }

        boolean materializeInto(ColumnarBuffer buf, int baseRow, boolean writeNullsAndStrings, byte[][][] dictSnaps) {
            boolean needsPostPass = false;
            for (int g = 0; g < gCount; g++) {
                boolean[] nulls = keyIsNull[g];
                if (isCanonStr(g)) {
                    if (writeNullsAndStrings) {
                        byte[][] snap = dictSnaps[g];
                        int[] codes = intKeys[g];
                        for (int r = 0; r < groupCount; r++) {
                            if (nulls != null && nulls[r]) {
                                buf.setNull(g, baseRow + r);
                                buf.strOffsets[g][baseRow + r] = buf.strBytesUsed[g];
                                buf.strLengths[g][baseRow + r] = 0;
                            } else {
                                byte[] b = snap[codes[r]];
                                buf.appendStringRaw(g, baseRow + r, b, 0, b.length);
                            }
                        }
                    } else {
                        needsPostPass = true;
                    }
                    continue;
                }
                switch (groupTypes[g]) {
                    case INTEGER, DATE -> {
                        if (usePackedThreeInt) {
                            int[] dst = buf.intCols[g];
                            long[] r3 = row3;
                            if (g == 0) {
                                for (int r = 0; r < groupCount; r++) dst[baseRow + r] = (int) (r3[r << 1] >>> 32);
                            } else if (g == 1) {
                                for (int r = 0; r < groupCount; r++) dst[baseRow + r] = (int) r3[r << 1];
                            } else {
                                for (int r = 0; r < groupCount; r++) dst[baseRow + r] = (int) (r3[(r << 1) + 1] >>> 32);
                            }
                        } else {
                            System.arraycopy(intKeys[g], 0, buf.intCols[g], baseRow, groupCount);
                        }
                    }
                    case BIGINT -> System.arraycopy(longKeys[g], 0, buf.longCols[g], baseRow, groupCount);
                    case DOUBLE -> System.arraycopy(doubleKeys[g], 0, buf.doubleCols[g], baseRow, groupCount);
                    case BOOLEAN -> System.arraycopy(boolKeys[g], 0, buf.boolCols[g], baseRow, groupCount);
                    case VARCHAR -> {
                        if (writeNullsAndStrings) {
                            for (int r = 0; r < groupCount; r++) {
                                if (nulls != null && nulls[r]) {
                                    buf.setNull(g, baseRow + r);
                                    buf.strOffsets[g][baseRow + r] = buf.strBytesUsed[g];
                                    buf.strLengths[g][baseRow + r] = 0;
                                } else {
                                    appendTableStringToBuf(g, r, buf, baseRow + r);
                                }
                            }
                        } else {
                            needsPostPass = true;
                        }
                    }
                }
                if (nulls != null && groupTypes[g] != DataType.VARCHAR) {
                    if (writeNullsAndStrings) {
                        for (int r = 0; r < groupCount; r++) {
                            if (nulls[r]) buf.setNull(g, baseRow + r);
                        }
                    } else {
                        needsPostPass = true;
                    }
                }
            }
            for (int a = 0; a < aCount; a++) {
                int outCol = gCount + a;
                BoundExpr.AggSpec spec = aggs.get(a);
                long[] cs = countStates[a];
                switch (spec.func()) {
                    case COUNT_STAR, COUNT -> System.arraycopy(cs, 0, buf.longCols[outCol], baseRow, groupCount);
                    case SUM -> {
                        if (cs == null) {
                            if (doubleStates[a] != null) System.arraycopy(doubleStates[a], 0, buf.doubleCols[outCol], baseRow, groupCount);
                            else System.arraycopy(longStates[a], 0, buf.longCols[outCol], baseRow, groupCount);
                        } else if (doubleStates[a] != null) {
                            for (int r = 0; r < groupCount; r++) {
                                if (cs[r] == 0) {
                                    if (writeNullsAndStrings) buf.setNull(outCol, baseRow + r);
                                    else needsPostPass = true;
                                } else buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r];
                            }
                        } else {
                            for (int r = 0; r < groupCount; r++) {
                                if (cs[r] == 0) {
                                    if (writeNullsAndStrings) buf.setNull(outCol, baseRow + r);
                                    else needsPostPass = true;
                                } else buf.longCols[outCol][baseRow + r] = longStates[a][r];
                            }
                        }
                    }
                    case AVG -> {
                        for (int r = 0; r < groupCount; r++) {
                            if (cs[r] == 0) {
                                if (writeNullsAndStrings) buf.setNull(outCol, baseRow + r);
                                else needsPostPass = true;
                            } else buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r] / cs[r];
                        }
                    }
                    case MIN, MAX -> {
                        if (aggStrValues[a] != null && !writeNullsAndStrings) {
                            needsPostPass = true;
                            break;
                        }
                        for (int r = 0; r < groupCount; r++) {
                            if (cs[r] == 0) {
                                if (writeNullsAndStrings) {
                                    buf.setNull(outCol, baseRow + r);
                                    if (aggStrValues[a] != null) {
                                        buf.strOffsets[outCol][baseRow + r] = buf.strBytesUsed[outCol];
                                        buf.strLengths[outCol][baseRow + r] = 0;
                                    }
                                } else {
                                    needsPostPass = true;
                                }
                            } else if (doubleStates[a] != null) buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r];
                            else if (longStates[a] != null) buf.longCols[outCol][baseRow + r] = longStates[a][r];
                            else if (boolStates[a] != null) buf.boolCols[outCol][baseRow + r] = boolStates[a][r];
                            else if (aggStrValues[a] != null) {
                                byte[] s = aggStrValues[a][r];
                                buf.appendStringRaw(outCol, baseRow + r, s, 0, s.length);
                            } else buf.intCols[outCol][baseRow + r] = intStates[a][r];
                        }
                    }
                }
            }
            return needsPostPass;
        }

        void emitChunks(DataChunk chunk, PhysicalOperator.Consumer next, byte[][][] dictSnaps) {
            if (groupCount == 0) return;
            for (int off = 0; off < groupCount; off += VectorConstants.STANDARD_VECTOR_SIZE) {
                int len = Math.min(VectorConstants.STANDARD_VECTOR_SIZE, groupCount - off);
                chunk.reset();
                chunk.count = len;
                for (int g = 0; g < gCount; g++) {
                    ColumnVector dst = chunk.vectors[g];
                    boolean[] nulls = keyIsNull[g];
                    if (isCanonStr(g)) {
                        StringColumnVector sv = (StringColumnVector) dst;
                        byte[][] snap = dictSnaps[g];
                        sv.isDictionaryEncoded = true;
                        sv.dictValues = snap;
                        sv.dictSize = snap.length;
                        sv.ensureDictCodes(len);
                        System.arraycopy(intKeys[g], off, sv.dictCodes, 0, len);
                        if (nulls != null) {
                            for (int i = 0; i < len; i++) {
                                if (nulls[off + i]) {
                                    sv.dictCodes[i] = 0;
                                    sv.validity.setNull(i, sv.capacity);
                                }
                            }
                        }
                        continue;
                    }
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> {
                            int[] d = ((IntColumnVector) dst).data;
                            if (usePackedThreeInt) {
                                long[] r3 = row3;
                                if (g == 0) {
                                    for (int i = 0; i < len; i++) d[i] = (int) (r3[(off + i) << 1] >>> 32);
                                } else if (g == 1) {
                                    for (int i = 0; i < len; i++) d[i] = (int) r3[(off + i) << 1];
                                } else {
                                    for (int i = 0; i < len; i++) d[i] = (int) (r3[((off + i) << 1) + 1] >>> 32);
                                }
                            } else {
                                System.arraycopy(intKeys[g], off, d, 0, len);
                            }
                        }
                        case BIGINT -> System.arraycopy(longKeys[g], off, ((LongColumnVector) dst).data, 0, len);
                        case DOUBLE -> System.arraycopy(doubleKeys[g], off, ((DoubleColumnVector) dst).data, 0, len);
                        case BOOLEAN -> System.arraycopy(boolKeys[g], off, ((BooleanColumnVector) dst).data, 0, len);
                        case VARCHAR -> {
                            StringColumnVector sv = (StringColumnVector) dst;
                            int[] sl = strLengths[g];
                            int[] so = strOffsets[g];
                            byte[] sb = strBytes[g];
                            if (useStrInline) {
                                long[] sf = strFirst8[g], slast = strLast8[g];
                                int sliceBytes = 0;
                                for (int i = 0; i < len; i++) {
                                    if (nulls == null || !nulls[off + i]) sliceBytes += sl[off + i];
                                }
                                sv.ensureByteCapacity(sliceBytes);
                                byte[] db = sv.bytes;
                                int[] vo = sv.offsets, vl = sv.lengths;
                                int pos = 0;
                                for (int i = 0; i < len; i++) {
                                    int r = off + i;
                                    if (nulls != null && nulls[r]) {
                                        sv.validity.setNull(i, sv.capacity);
                                        vo[i] = pos;
                                        vl[i] = 0;
                                    } else {
                                        int l = sl[r];
                                        if (l <= 16) {
                                            writeInline16(db, pos, l, sf[r], slast[r]);
                                        } else {
                                            System.arraycopy(sb, so[r], db, pos, l);
                                        }
                                        vo[i] = pos;
                                        vl[i] = l;
                                        pos += l;
                                    }
                                }
                                sv.bytesUsed = pos;
                            } else if (nulls == null) {
                                int baseOff = so[off];
                                int endIdx = off + len - 1;
                                int sliceLen = (so[endIdx] + sl[endIdx]) - baseOff;
                                sv.ensureByteCapacity(sliceLen);
                                System.arraycopy(sb, baseOff, sv.bytes, 0, sliceLen);
                                int[] vo = sv.offsets, vl = sv.lengths;
                                for (int i = 0; i < len; i++) {
                                    vo[i] = so[off + i] - baseOff;
                                    vl[i] = sl[off + i];
                                }
                                sv.bytesUsed = sliceLen;
                            } else {
                                for (int i = 0; i < len; i++) {
                                    if (nulls[off + i]) sv.validity.setNull(i, sv.capacity);
                                    else sv.setString(i, sb, so[off + i], sl[off + i]);
                                }
                            }
                        }
                    }
                    if (nulls != null && groupTypes[g] != DataType.VARCHAR) {
                        for (int i = 0; i < len; i++) {
                            if (nulls[off + i]) dst.validity.setNull(i, dst.capacity);
                        }
                    }
                }
                for (int a = 0; a < aCount; a++) {
                    int outCol = gCount + a;
                    ColumnVector dst = chunk.vectors[outCol];
                    BoundExpr.AggSpec spec = aggs.get(a);
                    long[] cs = countStates[a];
                    switch (spec.func()) {
                        case COUNT_STAR, COUNT -> System.arraycopy(cs, off, ((LongColumnVector) dst).data, 0, len);
                        case SUM -> {
                            if (cs == null) {
                                if (doubleStates[a] != null) System.arraycopy(doubleStates[a], off, ((DoubleColumnVector) dst).data, 0, len);
                                else System.arraycopy(longStates[a], off, ((LongColumnVector) dst).data, 0, len);
                            } else if (doubleStates[a] != null) {
                                double[] src = doubleStates[a];
                                double[] d = ((DoubleColumnVector) dst).data;
                                for (int i = 0; i < len; i++) {
                                    if (cs[off + i] == 0) dst.validity.setNull(i, dst.capacity);
                                    else d[i] = src[off + i];
                                }
                            } else {
                                long[] src = longStates[a];
                                long[] d = ((LongColumnVector) dst).data;
                                for (int i = 0; i < len; i++) {
                                    if (cs[off + i] == 0) dst.validity.setNull(i, dst.capacity);
                                    else d[i] = src[off + i];
                                }
                            }
                        }
                        case AVG -> {
                            double[] src = doubleStates[a];
                            double[] d = ((DoubleColumnVector) dst).data;
                            for (int i = 0; i < len; i++) {
                                long c = cs[off + i];
                                if (c == 0) dst.validity.setNull(i, dst.capacity);
                                else d[i] = src[off + i] / c;
                            }
                        }
                        case MIN, MAX -> {
                            if (doubleStates[a] != null) {
                                double[] src = doubleStates[a];
                                double[] d = ((DoubleColumnVector) dst).data;
                                for (int i = 0; i < len; i++) {
                                    if (cs[off + i] == 0) dst.validity.setNull(i, dst.capacity);
                                    else d[i] = src[off + i];
                                }
                            } else if (longStates[a] != null) {
                                long[] src = longStates[a];
                                long[] d = ((LongColumnVector) dst).data;
                                for (int i = 0; i < len; i++) {
                                    if (cs[off + i] == 0) dst.validity.setNull(i, dst.capacity);
                                    else d[i] = src[off + i];
                                }
                            } else if (boolStates[a] != null) {
                                byte[] src = boolStates[a];
                                byte[] d = ((BooleanColumnVector) dst).data;
                                for (int i = 0; i < len; i++) {
                                    if (cs[off + i] == 0) dst.validity.setNull(i, dst.capacity);
                                    else d[i] = src[off + i];
                                }
                            } else if (aggStrValues[a] != null) {
                                byte[][] src = aggStrValues[a];
                                StringColumnVector sv = (StringColumnVector) dst;
                                for (int i = 0; i < len; i++) {
                                    if (cs[off + i] == 0) sv.validity.setNull(i, sv.capacity);
                                    else {
                                        byte[] b = src[off + i];
                                        sv.setString(i, b, 0, b.length);
                                    }
                                }
                            } else {
                                int[] src = intStates[a];
                                int[] d = ((IntColumnVector) dst).data;
                                for (int i = 0; i < len; i++) {
                                    if (cs[off + i] == 0) dst.validity.setNull(i, dst.capacity);
                                    else d[i] = src[off + i];
                                }
                            }
                        }
                    }
                }
                next.accept(chunk);
            }
        }

        boolean materializeIntoParallel(ColumnarBuffer buf, int baseRow, int partIdx,
                                        boolean[] parallelStrKey, int[][] strByteOffsets, byte[][][] dictSnaps) {
            boolean needsPostPass = false;
            for (int g = 0; g < gCount; g++) {
                boolean[] nulls = keyIsNull[g];
                if (isCanonStr(g)) {
                    if (parallelStrKey[g]) {
                        int pos = strByteOffsets[g][partIdx];
                        byte[][] snap = dictSnaps[g];
                        int[] codes = intKeys[g];
                        byte[] dst = buf.strBytes[g];
                        int[] bo = buf.strOffsets[g], bl = buf.strLengths[g];
                        for (int r = 0; r < groupCount; r++) {
                            byte[] b = snap[codes[r]];
                            int l = b.length;
                            if (l > 0) System.arraycopy(b, 0, dst, pos, l);
                            bo[baseRow + r] = pos;
                            bl[baseRow + r] = l;
                            pos += l;
                        }
                    } else {
                        needsPostPass = true;
                    }
                    continue;
                }
                switch (groupTypes[g]) {
                    case INTEGER, DATE -> {
                        if (usePackedThreeInt) {
                            int[] dst = buf.intCols[g];
                            long[] r3 = row3;
                            if (g == 0) {
                                for (int r = 0; r < groupCount; r++) dst[baseRow + r] = (int) (r3[r << 1] >>> 32);
                            } else if (g == 1) {
                                for (int r = 0; r < groupCount; r++) dst[baseRow + r] = (int) r3[r << 1];
                            } else {
                                for (int r = 0; r < groupCount; r++) dst[baseRow + r] = (int) (r3[(r << 1) + 1] >>> 32);
                            }
                        } else {
                            System.arraycopy(intKeys[g], 0, buf.intCols[g], baseRow, groupCount);
                        }
                    }
                    case BIGINT -> System.arraycopy(longKeys[g], 0, buf.longCols[g], baseRow, groupCount);
                    case DOUBLE -> System.arraycopy(doubleKeys[g], 0, buf.doubleCols[g], baseRow, groupCount);
                    case BOOLEAN -> System.arraycopy(boolKeys[g], 0, buf.boolCols[g], baseRow, groupCount);
                    case VARCHAR -> {
                        if (parallelStrKey[g]) {
                            int pos = strByteOffsets[g][partIdx];
                            byte[] dst = buf.strBytes[g];
                            int[] so = strOffsets[g], sl = strLengths[g];
                            byte[] sb = strBytes[g];
                            int[] bo = buf.strOffsets[g], bl = buf.strLengths[g];
                            if (useStrInline) {
                                long[] sf = strFirst8[g], slast = strLast8[g];
                                for (int r = 0; r < groupCount; r++) {
                                    int l = sl[r];
                                    if (l <= 16) {
                                        writeInline16(dst, pos, l, sf[r], slast[r]);
                                    } else {
                                        System.arraycopy(sb, so[r], dst, pos, l);
                                    }
                                    bo[baseRow + r] = pos;
                                    bl[baseRow + r] = l;
                                    pos += l;
                                }
                            } else {
                                int used = strBytesUsed[g];
                                if (used > 0) System.arraycopy(sb, 0, dst, pos, used);
                                for (int r = 0; r < groupCount; r++) {
                                    bo[baseRow + r] = pos + so[r];
                                    bl[baseRow + r] = sl[r];
                                }
                            }
                        } else {
                            needsPostPass = true;
                        }
                    }
                }
                if (nulls != null && groupTypes[g] != DataType.VARCHAR) {
                    needsPostPass = true;
                }
            }
            for (int a = 0; a < aCount; a++) {
                int outCol = gCount + a;
                BoundExpr.AggSpec spec = aggs.get(a);
                long[] cs = countStates[a];
                switch (spec.func()) {
                    case COUNT_STAR, COUNT -> System.arraycopy(cs, 0, buf.longCols[outCol], baseRow, groupCount);
                    case SUM -> {
                        if (cs == null) {
                            if (doubleStates[a] != null) System.arraycopy(doubleStates[a], 0, buf.doubleCols[outCol], baseRow, groupCount);
                            else System.arraycopy(longStates[a], 0, buf.longCols[outCol], baseRow, groupCount);
                        } else if (doubleStates[a] != null) {
                            for (int r = 0; r < groupCount; r++) {
                                if (cs[r] == 0) needsPostPass = true;
                                else buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r];
                            }
                        } else {
                            for (int r = 0; r < groupCount; r++) {
                                if (cs[r] == 0) needsPostPass = true;
                                else buf.longCols[outCol][baseRow + r] = longStates[a][r];
                            }
                        }
                    }
                    case AVG -> {
                        for (int r = 0; r < groupCount; r++) {
                            if (cs[r] == 0) needsPostPass = true;
                            else buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r] / cs[r];
                        }
                    }
                    case MIN, MAX -> {
                        if (aggStrValues[a] != null) {
                            needsPostPass = true;
                            break;
                        }
                        for (int r = 0; r < groupCount; r++) {
                            if (cs[r] == 0) needsPostPass = true;
                            else if (doubleStates[a] != null) buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r];
                            else if (longStates[a] != null) buf.longCols[outCol][baseRow + r] = longStates[a][r];
                            else if (boolStates[a] != null) buf.boolCols[outCol][baseRow + r] = boolStates[a][r];
                            else buf.intCols[outCol][baseRow + r] = intStates[a][r];
                        }
                    }
                }
            }
            return needsPostPass;
        }

        void materializeNullsAndStringsFiltered(ColumnarBuffer buf, int baseRow, boolean[] parallelStrKey, byte[][][] dictSnaps) {
            for (int g = 0; g < gCount; g++) {
                boolean[] nulls = keyIsNull[g];
                if (isCanonStr(g)) {
                    if (parallelStrKey[g]) continue;
                    byte[][] snap = dictSnaps[g];
                    int[] codes = intKeys[g];
                    for (int r = 0; r < groupCount; r++) {
                        if (nulls != null && nulls[r]) {
                            buf.setNull(g, baseRow + r);
                            buf.strOffsets[g][baseRow + r] = buf.strBytesUsed[g];
                            buf.strLengths[g][baseRow + r] = 0;
                        } else {
                            byte[] b = snap[codes[r]];
                            buf.appendStringRaw(g, baseRow + r, b, 0, b.length);
                        }
                    }
                } else if (groupTypes[g] == DataType.VARCHAR) {
                    if (parallelStrKey[g]) continue;
                    for (int r = 0; r < groupCount; r++) {
                        if (nulls != null && nulls[r]) {
                            buf.setNull(g, baseRow + r);
                            buf.strOffsets[g][baseRow + r] = buf.strBytesUsed[g];
                            buf.strLengths[g][baseRow + r] = 0;
                        } else {
                            appendTableStringToBuf(g, r, buf, baseRow + r);
                        }
                    }
                } else if (nulls != null) {
                    for (int r = 0; r < groupCount; r++) {
                        if (nulls[r]) buf.setNull(g, baseRow + r);
                    }
                }
            }
            for (int a = 0; a < aCount; a++) {
                int outCol = gCount + a;
                BoundExpr.AggSpec.AggFunc fn = aggs.get(a).func();
                if (fn == BoundExpr.AggSpec.AggFunc.COUNT_STAR || fn == BoundExpr.AggSpec.AggFunc.COUNT) continue;
                long[] cs = countStates[a];
                if (cs == null) continue;
                for (int r = 0; r < groupCount; r++) {
                    if (cs[r] == 0) {
                        buf.setNull(outCol, baseRow + r);
                        if (aggStrValues[a] != null) {
                            buf.strOffsets[outCol][baseRow + r] = buf.strBytesUsed[outCol];
                            buf.strLengths[outCol][baseRow + r] = 0;
                        }
                    } else if (aggStrValues[a] != null) {
                        byte[] s = aggStrValues[a][r];
                        buf.appendStringRaw(outCol, baseRow + r, s, 0, s.length);
                    }
                }
            }
        }
    }

    private static double readAsDouble(ColumnVector v, int row) {
        if (v instanceof DoubleColumnVector dv) return dv.data[row];
        if (v instanceof LongColumnVector lv) return lv.data[row];
        return ((IntColumnVector) v).data[row];
    }

    private static long readAsLong(ColumnVector v, int row) {
        if (v instanceof LongColumnVector lv) return lv.data[row];
        return ((IntColumnVector) v).data[row];
    }

    /**
     * Thread-safe shared canonical dictionary mapping VARCHAR keys to dense integer IDs (0, 1, 2, ...).
     * Used across worker threads for low-cardinality VARCHAR group keys inside multi-key aggregations.
     */
    private static final class SharedStrDict {
        private int count = 0;
        private byte[][] values = new byte[64][];
        private long[] hashes = new long[64];
        private int[] slots = new int[128];
        private int slotMask = 127;

        SharedStrDict() {
            Arrays.fill(slots, -1);
        }

        synchronized byte[][] snapshotBytes() {
            return Arrays.copyOf(values, count);
        }

        synchronized int intern(byte[] src, int off, int len, long h) {
            int s = ((int) h) & slotMask;
            while (true) {
                int id = slots[s];
                if (id == -1) break;
                byte[] existing = values[id];
                if (hashes[id] == h && existing.length == len
                        && Arrays.equals(existing, 0, len, src, off, off + len)) {
                    return id;
                }
                s = (s + 1) & slotMask;
            }
            if ((count + 1) * 2 >= slots.length) {
                int newSlotCap = slots.length * 2;
                int[] ns = new int[newSlotCap];
                Arrays.fill(ns, -1);
                int nm = newSlotCap - 1;
                for (int i = 0; i < count; i++) {
                    int p = ((int) hashes[i]) & nm;
                    while (ns[p] != -1) p = (p + 1) & nm;
                    ns[p] = i;
                }
                slots = ns;
                slotMask = nm;
                s = ((int) h) & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int id = count++;
            if (count > values.length) {
                int nc = values.length * 2;
                values = Arrays.copyOf(values, nc);
                hashes = Arrays.copyOf(hashes, nc);
            }
            slots[s] = id;
            hashes[id] = h;
            values[id] = Arrays.copyOfRange(src, off, off + len);
            return id;
        }
    }

    /**
     * Per-column canonical dictionary unifying dictionary-encoded string codes across
     * multiple RowGroups / probe batches into dense integer IDs (0, 1, 2, ...).
     * Caches the last seen dictValues array by object identity for O(1) per-chunk reuse.
     */
    private static final class CanonDict {
        private int count = 0;
        private int cap = 64;
        private byte[][] values = new byte[64][];
        private long[] hashes = new long[64];
        private int[] slots = new int[128];
        private int slotMask = 127;

        private byte[][] lastDict;
        private int[] codeToId;

        CanonDict() {
            Arrays.fill(slots, -1);
        }

        int[] prepare(StringColumnVector sv) {
            byte[][] dv = sv.dictValues;
            int ds = sv.dictSize;
            if (lastDict == dv && codeToId != null && codeToId.length >= ds) {
                return codeToId;
            }
            if (codeToId == null || codeToId.length < ds) {
                codeToId = new int[ds];
            }
            Arrays.fill(codeToId, 0, ds, -1);
            lastDict = dv;
            return codeToId;
        }

        int intern(byte[] b) {
            long h = StringColumnVector.hashBytes(b, 0, b.length);
            int s = ((int) h) & slotMask;
            while (true) {
                int id = slots[s];
                if (id == -1) break;
                if (hashes[id] == h && Arrays.equals(values[id], b)) {
                    return id;
                }
                s = (s + 1) & slotMask;
            }
            if ((count + 1) * 2 >= slots.length) {
                int newSlotCap = slots.length * 2;
                int[] ns = new int[newSlotCap];
                Arrays.fill(ns, -1);
                int mask = newSlotCap - 1;
                for (int i = 0; i < count; i++) {
                    int p = ((int) hashes[i]) & mask;
                    while (ns[p] != -1) p = (p + 1) & mask;
                    ns[p] = i;
                }
                slots = ns;
                slotMask = mask;
                s = ((int) h) & slotMask;
                while (slots[s] != -1) s = (s + 1) & slotMask;
            }
            int id = count++;
            if (count > cap) {
                cap *= 2;
                values = Arrays.copyOf(values, cap);
                hashes = Arrays.copyOf(hashes, cap);
            }
            slots[s] = id;
            hashes[id] = h;
            values[id] = b;
            return id;
        }
    }
}
