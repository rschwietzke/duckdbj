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
import java.lang.ref.SoftReference;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;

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

    /**
     * Bounded, soft-referenced pool of 4096-row packed long[] blocks (and spill slabs).
     * Eliminates G1GC evacuation pauses and JVM zero-fill overhead on high-cardinality queries.
     * Returned blocks are unzeroed; callers must overwrite or zero all live words on insert.
     */
    public static final class AggBlockPool {
        private static final long MAX_POOLED_BYTES = Math.min(
                700L * 1024 * 1024,
                Math.max(32L * 1024 * 1024, Runtime.getRuntime().maxMemory() / 4L));
        private static final class PoolState {
            @SuppressWarnings("unchecked")
            final ConcurrentLinkedQueue<long[]>[] buckets = new ConcurrentLinkedQueue[17];
            final AtomicLong bytes = new AtomicLong();
            PoolState() {
                for (int i = 1; i <= 16; i++) buckets[i] = new ConcurrentLinkedQueue<>();
            }
        }
        private static volatile SoftReference<PoolState> stateRef = new SoftReference<>(new PoolState());

        private static PoolState getState() {
            PoolState s = stateRef.get();
            if (s != null) return s;
            synchronized (AggBlockPool.class) {
                s = stateRef.get();
                if (s == null) {
                    s = new PoolState();
                    stateRef = new SoftReference<>(s);
                }
                return s;
            }
        }

        static long[] acquireLongBlock(int len) {
            if (len > 0 && (len & PackedSchema.BLK_MASK) == 0) {
                int rw = len >>> PackedSchema.BLK_SHIFT;
                if (rw >= 1 && rw <= 16) {
                    PoolState s = getState();
                    long[] blk = s.buckets[rw].poll();
                    if (blk != null && blk.length == len) {
                        s.bytes.addAndGet(-(len * 8L));
                        return blk;
                    }
                }
            }
            return new long[len];
        }

        static void releaseLongBlock(long[] blk) {
            if (blk == null || (blk.length & PackedSchema.BLK_MASK) != 0) return;
            int rw = blk.length >>> PackedSchema.BLK_SHIFT;
            if (rw < 1 || rw > 16) return;
            PoolState s = getState();
            long b = blk.length * 8L;
            long cur;
            do {
                cur = s.bytes.get();
                if (cur + b > MAX_POOLED_BYTES) return;
            } while (!s.bytes.compareAndSet(cur, cur + b));
            s.buckets[rw].offer(blk);
        }

        public static int pooledBlockCount() {
            PoolState s = stateRef.get();
            if (s == null) return 0;
            int total = 0;
            for (int i = 1; i <= 16; i++) {
                total += s.buckets[i].size();
            }
            return total;
        }
    }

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
    private final boolean isSingleSumDoublePure;
    private final boolean isSumDoubleAndCountStar;
    private final int oiSumIdx;
    private final int oiCntIdx;
    private final boolean isSingleCountStar;
    private final boolean isNoAggs;
    private final boolean hasMinMax;
    private final boolean useStrInline;
    private static final int OS_MODE_NONE = 0;
    private static final int OS_MODE_G3 = 1; // SUM(INT/DATE), AVG(DOUBLE)
    private static final int OS_MODE_G7 = 2; // MAX(INT/DATE), MIN(INT/DATE)
    private static final int OS_MODE_GEN = 3;

    private static final byte OS_AGG_NONE = 0;
    private static final byte OS_AGG_COUNT_STAR = 1;
    private static final byte OS_AGG_COUNT = 2;
    private static final byte OS_AGG_SUM_AVG_LONG = 3;
    private static final byte OS_AGG_SUM_AVG_DBL = 4;
    private static final byte OS_AGG_MIN = 5;
    private static final byte OS_AGG_MAX = 6;

    private final boolean isOneStrInlineRingEligible;
    private final int osMode;
    private final byte osAggKind0, osAggKind1;
    private final boolean osConstNull0, osConstNull1;
    private final long osConstLong0, osConstLong1;
    private final double osConstDbl0, osConstDbl1;
    private volatile PackedSchema packedSchema;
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
    private volatile ExecutionContext execCtx;
    private volatile long spillBudgetBytes = Long.MAX_VALUE;
    private final AtomicLong approxAggBytes = new AtomicLong();
    private volatile boolean externalSpillActive = false;
    private SpillManager.PartitionedSpillFile spillFile;
    private PhysicalSource externalOutputSource;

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
        this.isSingleSumDoublePure = (this.isSingleSumDouble && aggs.get(0).func() == BoundExpr.AggSpec.AggFunc.SUM);
        int sumIdx = -1, cntIdx = -1;
        if (aCount == 2) {
            BoundExpr.AggSpec s0 = aggs.get(0);
            BoundExpr.AggSpec s1 = aggs.get(1);
            if (s0.func() == BoundExpr.AggSpec.AggFunc.SUM && aggArgCols[0] >= 0
                    && inputTypes[aggArgCols[0]] == DataType.DOUBLE
                    && s1.func() == BoundExpr.AggSpec.AggFunc.COUNT_STAR) {
                sumIdx = 0;
                cntIdx = 1;
            } else if (s1.func() == BoundExpr.AggSpec.AggFunc.SUM && aggArgCols[1] >= 0
                    && inputTypes[aggArgCols[1]] == DataType.DOUBLE
                    && s0.func() == BoundExpr.AggSpec.AggFunc.COUNT_STAR) {
                sumIdx = 1;
                cntIdx = 0;
            }
        }
        this.isSumDoubleAndCountStar = (sumIdx >= 0);
        this.oiSumIdx = sumIdx;
        this.oiCntIdx = cntIdx;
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
        boolean oneStrRingOk = isOneStr && aCount <= 2;
        if (oneStrRingOk) {
            for (int a = 0; a < aCount; a++) {
                int col = aggArgCols[a];
                if (col >= 0) {
                    DataType t = inputTypes[col];
                    if (t != DataType.INTEGER && t != DataType.DATE && t != DataType.BIGINT && t != DataType.DOUBLE) {
                        oneStrRingOk = false;
                        break;
                    }
                } else {
                    BoundExpr.AggSpec spec = aggs.get(a);
                    if (spec.func() != BoundExpr.AggSpec.AggFunc.COUNT_STAR
                            && !(spec.arg() instanceof BoundExpr.Const)) {
                        oneStrRingOk = false;
                        break;
                    }
                }
            }
        }
        this.isOneStrInlineRingEligible = oneStrRingOk;
        int om = OS_MODE_NONE;
        byte ak0 = OS_AGG_NONE, ak1 = OS_AGG_NONE;
        boolean cn0 = false, cn1 = false;
        long cl0 = 0L, cl1 = 0L;
        double cd0 = 0.0, cd1 = 0.0;
        if (oneStrRingOk) {
            if (aCount == 2 && aggArgCols[0] >= 0 && aggArgCols[1] >= 0) {
                BoundExpr.AggSpec s0 = aggs.get(0);
                BoundExpr.AggSpec s1 = aggs.get(1);
                DataType t0 = inputTypes[aggArgCols[0]];
                DataType t1 = inputTypes[aggArgCols[1]];
                if (s0.func() == BoundExpr.AggSpec.AggFunc.SUM && isIntOrDate(t0)
                        && s1.func() == BoundExpr.AggSpec.AggFunc.AVG && t1 == DataType.DOUBLE) {
                    om = OS_MODE_G3;
                } else if (s0.func() == BoundExpr.AggSpec.AggFunc.MAX && isIntOrDate(t0)
                        && s1.func() == BoundExpr.AggSpec.AggFunc.MIN && isIntOrDate(t1)) {
                    om = OS_MODE_G7;
                } else {
                    om = OS_MODE_GEN;
                }
            } else {
                om = OS_MODE_GEN;
            }
            if (aCount >= 1) {
                BoundExpr.AggSpec s0 = aggs.get(0);
                ak0 = classifyOsAgg(s0);
                if (aggArgCols[0] < 0 && s0.arg() instanceof BoundExpr.Const c) {
                    cn0 = c.isNull();
                    if (!cn0) { cl0 = c.asLong(); cd0 = c.asDouble(); }
                }
            }
            if (aCount == 2) {
                BoundExpr.AggSpec s1 = aggs.get(1);
                ak1 = classifyOsAgg(s1);
                if (aggArgCols[1] < 0 && s1.arg() instanceof BoundExpr.Const c) {
                    cn1 = c.isNull();
                    if (!cn1) { cl1 = c.asLong(); cd1 = c.asDouble(); }
                }
            }
        }
        this.osMode = om;
        this.osAggKind0 = ak0;
        this.osAggKind1 = ak1;
        this.osConstNull0 = cn0;
        this.osConstNull1 = cn1;
        this.osConstLong0 = cl0;
        this.osConstLong1 = cl1;
        this.osConstDbl0 = cd0;
        this.osConstDbl1 = cd1;
        if (!canonOk) {
            boolean[] noCanon = new boolean[gCount];
            this.packedSchema = PackedSchema.tryBuild(groupTypes, noCanon, aggs, aggArgCols, inputTypes, isThreeInt, hasMinMax);
            this.canonInitialized = true;
        }
    }

    private static byte classifyOsAgg(BoundExpr.AggSpec spec) {
        return switch (spec.func()) {
            case COUNT_STAR -> OS_AGG_COUNT_STAR;
            case COUNT -> OS_AGG_COUNT;
            case SUM, AVG -> {
                DataType argType = spec.arg() != null ? spec.arg().type() : DataType.BIGINT;
                yield (argType == DataType.DOUBLE || spec.func() == BoundExpr.AggSpec.AggFunc.AVG)
                        ? OS_AGG_SUM_AVG_DBL : OS_AGG_SUM_AVG_LONG;
            }
            case MIN -> OS_AGG_MIN;
            case MAX -> OS_AGG_MAX;
        };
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
            boolean[] isCanon = new boolean[gCount];
            if (any) {
                for (int g = 0; g < gCount; g++) isCanon[g] = (dicts[g] != null);
            }
            this.packedSchema = PackedSchema.tryBuild(groupTypes, isCanon, aggs, aggArgCols, inputTypes, isThreeInt, hasMinMax);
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

    private void maybeActivateExternalSpill() {
        if (!externalSpillActive && approxAggBytes.get() >= spillBudgetBytes) {
            synchronized (this) {
                if (!externalSpillActive) {
                    DataType[] spillTypes = hasCanonKeyDicts ? radixBufTypes : inputTypes;
                    this.spillFile = SpillManager.createPartitioned(RADIX_PARTS, spillTypes, execCtx);
                    this.externalSpillActive = true;
                }
            }
        }
    }

    @Override
    public void closeOnAbort() {
        releaseExternalResources();
    }

    private synchronized void releaseExternalResources() {
        for (int w = 0; w < adaptiveWorkers.size(); w++) {
            AdaptiveRadixState aw = adaptiveWorkers.get(w);
            aw.releaseSpillSlabs();
            if (aw.preAgg != null) aw.preAgg.releasePackedBlocks();
        }
        adaptiveWorkers.clear();
        SpillManager.PartitionedSpillFile sf = spillFile;
        if (sf != null) {
            spillFile = null;
            sf.close();
        }
        sharedParts = null;
    }

    @Override
    public LocalSinkState createLocalState(ExecutionContext ctx) {
        this.execCtx = ctx;
        this.spillBudgetBytes = ctx.operatorSpillThresholdBytes();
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
                else {
                    acc.mergeFrom(pre);
                    pre.releasePackedBlocks();
                }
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
            if (pre.packedBlocks != null) {
                int rw = pre.pkSchema.rowWords;
                long[][] blks = pre.packedBlocks;
                for (int g = 0; g < gc; g++) {
                    int p = ((int) blks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw]) >>> RADIX_SHIFT;
                    nxt[g] = preHeads[w][p];
                    preHeads[w][p] = g;
                    preCounts[w][p]++;
                }
            } else if (pre.usePackedThreeInt) {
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

        if (externalSpillActive) {
            for (int w = 0; w < numWorkers; w++) {
                AdaptiveRadixState aw = adaptiveWorkers.get(w);
                ColumnarBuffer[] pbs = aw.partBuffers;
                if (pbs == null) continue;
                for (int p = 0; p < RADIX_PARTS; p++) {
                    ColumnarBuffer pb = pbs[p];
                    if (pb != null && pb.rowCount > 0) {
                        spillFile.appendPartition(p, pb);
                        pb.clear();
                    }
                    pbs[p] = null;
                    if (aw.partHashes != null) aw.partHashes[p] = null;
                }
            }
            this.externalOutputSource = new ExternalAggOutputSource(
                    numWorkers, preHeads, preNexts, preCounts, drainTypes, snapshotCanonDicts(), simd);
            this.finalParts = List.of();
            return;
        }

        if (workers <= 1) {
            DataChunk drainChunk = DataChunk.allocate(drainTypes, VectorConstants.STANDARD_VECTOR_SIZE);
            int[][] threadSlotsHolder = new int[1][];
            for (int p = 0; p < RADIX_PARTS; p++) {
                drainRadixPartition(p, numWorkers, preHeads, preNexts, preCounts, mergedParts, drainChunk, simd, threadSlotsHolder);
            }
        } else {
            java.util.concurrent.atomic.AtomicInteger nextPart = new java.util.concurrent.atomic.AtomicInteger(0);
            List<Future<?>> futures = new ArrayList<>(workers);
            for (int t = 0; t < workers; t++) {
                futures.add(ctx.executor().submit(() -> {
                    DataChunk drainChunk = DataChunk.allocate(drainTypes, VectorConstants.STANDARD_VECTOR_SIZE);
                    int[][] threadSlotsHolder = new int[1][];
                    int p;
                    while ((p = nextPart.getAndIncrement()) < RADIX_PARTS) {
                        drainRadixPartition(p, numWorkers, preHeads, preNexts, preCounts, mergedParts, drainChunk, simd, threadSlotsHolder);
                    }
                }));
            }
            HashJoinBuildSink.waitAll(futures);
        }
        for (int w = 0; w < numWorkers; w++) {
            AdaptiveRadixState aw = adaptiveWorkers.get(w);
            aw.releaseSpillSlabs();
            if (aw.preAgg != null) aw.preAgg.releasePackedBlocks();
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

    private final class ExternalAggOutputSource implements PhysicalSource {
        private final int numWorkers;
        private final int[][] preHeads;
        private final int[][] preNexts;
        private final int[][] preCounts;
        private final DataType[] drainTypes;
        private final byte[][][] dictSnaps;
        private final boolean simd;
        private final java.util.concurrent.atomic.AtomicInteger remainingPartitions =
                new java.util.concurrent.atomic.AtomicInteger(RADIX_PARTS);
        private final java.util.concurrent.atomic.AtomicBoolean closed =
                new java.util.concurrent.atomic.AtomicBoolean(false);

        ExternalAggOutputSource(int numWorkers, int[][] preHeads, int[][] preNexts, int[][] preCounts,
                                DataType[] drainTypes, byte[][][] dictSnaps, boolean simd) {
            this.numWorkers = numWorkers;
            this.preHeads = preHeads;
            this.preNexts = preNexts;
            this.preCounts = preCounts;
            this.drainTypes = drainTypes;
            this.dictSnaps = dictSnaps;
            this.simd = simd;
        }

        private final class LocalOutState {
            final DataChunk drainChunk = DataChunk.allocate(drainTypes, VectorConstants.STANDARD_VECTOR_SIZE);
            final DataChunk outChunk = DataChunk.allocate(outputTypes, VectorConstants.STANDARD_VECTOR_SIZE);
            final int[][] threadSlotsHolder = new int[1][];
        }

        @Override
        public int morselCount() {
            return RADIX_PARTS;
        }

        @Override
        public Object createLocalState(ExecutionContext ctx) {
            return new LocalOutState();
        }

        @Override
        public void scanMorsel(int p, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
            LocalOutState st = (LocalOutState) localState;
            try {
                AggTable[] parts = sharedParts;
                if (parts == null) return;
                drainRadixPartition(p, numWorkers, preHeads, preNexts, preCounts, parts, st.drainChunk, simd, st.threadSlotsHolder);
                AggTable pt = parts[p];
                parts[p] = null; // detach immediately so at most T partitions stay live

                SpillManager.PartitionedSpillFile sf = spillFile;
                if (sf != null && sf.hasPartitionData(p)) {
                    if (pt == null) {
                        pt = new AggTable(256, simd);
                    }
                    final AggTable target = pt;
                    sf.readPartition(p, blk -> blk.emitToConsumer(target::sink, st.drainChunk));
                }

                if (pt != null && pt.groupCount > 0) {
                    pt.emitChunks(st.outChunk, next, dictSnaps);
                    pt.releasePackedBlocks();
                }
            } finally {
                if (remainingPartitions.decrementAndGet() == 0) {
                    close();
                }
            }
        }

        @Override
        public void close() {
            if (closed.compareAndSet(false, true)) {
                releaseExternalResources();
            }
        }
    }

    private void drainRadixPartition(int p, int numWorkers, int[][] preHeads, int[][] preNexts, int[][] preCounts,
                                     AggTable[] mergedParts, DataChunk drainChunk, boolean simd, int[][] threadSlotsHolder) {
        AggTable pt = mergedParts[p];
        int preGrpSum = 0;
        int tupleRows = 0;
        for (int w = 0; w < numWorkers; w++) {
            preGrpSum += preCounts[w][p];
            AdaptiveRadixState aw = adaptiveWorkers.get(w);
            ColumnarBuffer[] pbs = aw.partBuffers;
            if (pbs != null && pbs[p] != null) tupleRows += pbs[p].rowCount;
            if (aw.ilPos != null) tupleRows += aw.ilPos[p];
            if (aw.ilSpillCnt != null) {
                int sc = aw.ilSpillCnt[p];
                if (sc > 0) {
                    int[] pr = aw.ilSpillRows[p];
                    for (int k = 0; k < sc; k++) tupleRows += pr[k];
                }
            }
            if (aw.olLen != null) tupleRows += aw.olLen[p];
            if (aw.tiLen != null) tupleRows += aw.tiLen[p];
            if (aw.diLen != null) tupleRows += aw.diLen[p];
            if (aw.oiLen != null) tupleRows += aw.oiLen[p];
            if (aw.osPos != null) tupleRows += aw.osPos[p];
            if (aw.osSpillCnt != null) {
                int sc = aw.osSpillCnt[p];
                if (sc > 0) {
                    int[] pr = aw.osSpillRows[p];
                    for (int k = 0; k < sc; k++) tupleRows += pr[k];
                }
            }
            if (aw.pkLen != null) tupleRows += aw.pkLen[p];
            if (aw.pkSpillCnt != null) {
                int sc = aw.pkSpillCnt[p];
                if (sc > 0) {
                    int[] pr = aw.pkSpillRows[p];
                    for (int k = 0; k < sc; k++) tupleRows += pr[k];
                }
            }
        }
        if (pt == null && preGrpSum == 0 && tupleRows == 0) {
            return;
        }
        boolean detachSlots = false;
        if (pt == null) {
            if (packedSchema != null && threadSlotsHolder != null) {
                int maxGroups = preGrpSum + tupleRows;
                int needSlots = Math.max(32, Integer.highestOneBit((int) Math.min(1L << 28, (maxGroups * 8L) / 5L + 16L)) << 1);
                while ((maxGroups + 1L) * 8L >= needSlots * 5L) needSlots <<= 1;
                int[] ts = threadSlotsHolder[0];
                if (ts == null || ts.length < needSlots) {
                    ts = new int[needSlots];
                    threadSlotsHolder[0] = ts;
                }
                Arrays.fill(ts, 0, needSlots, -1);
                pt = new AggTable(maxGroups, simd, ts, needSlots - 1);
                detachSlots = true;
            } else {
                int initCap = isOneStr ? Math.max(512, preGrpSum)
                        : (isIntLong && isNoAggs ? Math.max(256, preGrpSum + (tupleRows >>> 1))
                        : Math.max(128, preGrpSum + (tupleRows >>> 2)));
                pt = new AggTable(initCap, simd);
            }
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
            if (aw.ilSpillCnt != null && aw.ilSpillCnt[p] > 0) {
                int sc = aw.ilSpillCnt[p];
                long[][] slabs = aw.ilSpillSlabs[p];
                int[] offs = aw.ilSpillOffs[p];
                int[] rows = aw.ilSpillRows[p];
                for (int k = 0; k < sc; k++) {
                    pt.sinkIntLongRingSliceDirect(slabs[k], offs[k], rows[k]);
                }
                aw.ilSpillSlabs[p] = null;
                aw.ilSpillOffs[p] = null;
                aw.ilSpillRows[p] = null;
                aw.ilSpillCnt[p] = 0;
            }
            if (aw.ilPos != null && aw.ilPos[p] > 0) {
                pt.sinkIntLongRingSliceDirect(aw.ilRings[p], 0, aw.ilPos[p]);
                aw.ilRings[p] = null;
                aw.ilPos[p] = 0;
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
                        aw.oiV != null ? aw.oiV[p] : null,
                        aw.oiC != null ? aw.oiC[p] : null,
                        aw.oiLen[p]);
                aw.oiK0[p] = null; aw.oiH[p] = null;
                if (aw.oiV != null) aw.oiV[p] = null;
                if (aw.oiC != null) aw.oiC[p] = null;
                aw.oiLen[p] = 0;
            }
            if (aw.osSpillCnt != null && aw.osSpillCnt[p] > 0) {
                int sc = aw.osSpillCnt[p];
                long[][] slabs = aw.osSpillSlabs[p];
                int[] offs = aw.osSpillOffs[p];
                int[] rows = aw.osSpillRows[p];
                for (int k = 0; k < sc; k++) {
                    pt.sinkOneStrInlineSliceDirect(slabs[k], offs[k], rows[k]);
                }
                aw.osSpillSlabs[p] = null;
                aw.osSpillOffs[p] = null;
                aw.osSpillRows[p] = null;
                aw.osSpillCnt[p] = 0;
            }
            if (aw.osPos != null && aw.osPos[p] > 0) {
                pt.sinkOneStrInlineDirect(aw.osRings[p], aw.osPos[p]);
                aw.osRings[p] = null;
                aw.osPos[p] = 0;
            }
            if (aw.pkSpillCnt != null && aw.pkSpillCnt[p] > 0) {
                int sc = aw.pkSpillCnt[p];
                long[][] slabs = aw.pkSpillSlabs[p];
                int[] offs = aw.pkSpillOffs[p];
                int[] rows = aw.pkSpillRows[p];
                for (int k = 0; k < sc; k++) {
                    pt.sinkPackedRingSliceDirect(slabs[k], offs[k], rows[k]);
                }
                aw.pkSpillSlabs[p] = null;
                aw.pkSpillOffs[p] = null;
                aw.pkSpillRows[p] = null;
                aw.pkSpillCnt[p] = 0;
            }
            if (aw.pkLen != null && aw.pkLen[p] > 0) {
                pt.sinkPackedRingDirect(aw.pkRings[p], aw.pkLen[p]);
                aw.pkRings[p] = null;
                aw.pkLen[p] = 0;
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
        if (detachSlots) {
            pt.slots = null;
        }
    }

    /**
     * Returns a morsel-driven PhysicalSource streaming directly from the finalized
     * aggregate partitions in parallel — avoiding huge intermediate ColumnarBuffer materializations.
     */
    public PhysicalSource outputSource() {
        if (externalOutputSource != null) {
            return externalOutputSource;
        }
        return new AggOutputSource(finalParts, outputTypes, snapshotCanonDicts());
    }

    private static final class IntCountMap {
        int[] keys;
        long[] counts;
        boolean[] used;
        int mask;
        int size;
        boolean hasNull;
        long nullCount;

        IntCountMap(int initCap) {
            int cap = Math.max(16, Integer.highestOneBit(Math.max(1, initCap - 1)) << 1);
            this.keys = new int[cap];
            this.counts = new long[cap];
            this.used = new boolean[cap];
            this.mask = cap - 1;
        }

        void add(int k, boolean validVal) {
            int s = HashJoinTable.mix32(k) & mask;
            while (used[s]) {
                if (keys[s] == k) {
                    if (validVal) counts[s]++;
                    return;
                }
                s = (s + 1) & mask;
            }
            if ((size + 1) * 2 >= used.length) {
                rehash(used.length * 2);
                s = HashJoinTable.mix32(k) & mask;
                while (used[s]) s = (s + 1) & mask;
            }
            used[s] = true;
            keys[s] = k;
            counts[s] = validVal ? 1L : 0L;
            size++;
        }

        void addCount(int k, long delta) {
            int s = HashJoinTable.mix32(k) & mask;
            while (used[s]) {
                if (keys[s] == k) {
                    counts[s] += delta;
                    return;
                }
                s = (s + 1) & mask;
            }
            if ((size + 1) * 2 >= used.length) {
                rehash(used.length * 2);
                s = HashJoinTable.mix32(k) & mask;
                while (used[s]) s = (s + 1) & mask;
            }
            used[s] = true;
            keys[s] = k;
            counts[s] = delta;
            size++;
        }

        void addNullKey(boolean validVal) {
            hasNull = true;
            if (validVal) nullCount++;
        }

        void mergeFrom(IntCountMap other) {
            if (other.hasNull) {
                hasNull = true;
                nullCount += other.nullCount;
            }
            for (int i = 0; i < other.used.length; i++) {
                if (other.used[i]) {
                    addCount(other.keys[i], other.counts[i]);
                }
            }
        }

        private void rehash(int newCap) {
            int[] oldK = keys;
            long[] oldC = counts;
            boolean[] oldU = used;
            keys = new int[newCap];
            counts = new long[newCap];
            used = new boolean[newCap];
            mask = newCap - 1;
            int nm = mask;
            for (int i = 0; i < oldU.length; i++) {
                if (!oldU[i]) continue;
                int k = oldK[i];
                int s = HashJoinTable.mix32(k) & nm;
                while (used[s]) s = (s + 1) & nm;
                used[s] = true;
                keys[s] = k;
                counts[s] = oldC[i];
            }
        }
    }

    private static void accumulatePartIntoIntCountMap(AggTable pt, IntCountMap map) {
        int gc = pt.groupCount;
        int[] k0 = pt.intKeys[0];
        boolean[] n0 = pt.keyIsNull[0];
        boolean[] n1 = pt.keyIsNull[1];
        if (n0 == null && n1 == null) {
            for (int r = 0; r < gc; r++) {
                map.add(k0[r], true);
            }
        } else {
            for (int r = 0; r < gc; r++) {
                boolean validVal = (n1 == null || !n1[r]);
                if (n0 != null && n0[r]) {
                    map.addNullKey(validVal);
                } else {
                    map.add(k0[r], validVal);
                }
            }
        }
    }

    /**
     * Rolls up a finalized 2-key key-only {@code (INT/DATE, distinctKey)} deduplication table directly
     * into {@code (groupKey, COUNT(DISTINCT distinctKey), ...)} without materializing the deduplicated pairs.
     * Returns {@code null} if this sink is not in the supported layout (caller falls back to rollupSink).
     */
    public ColumnarBuffer rollupCountDistinctFirstIntKey(DataType[] outTypes, int countColCount, ExecutionContext ctx) {
        if (externalOutputSource != null) {
            return null;
        }
        if (gCount != 2 || !isIntOrDate(groupTypes[0]) || !isNoAggs) {
            return null;
        }
        List<AggTable> parts = this.finalParts;
        if (parts == null || parts.isEmpty()) {
            this.finalParts = List.of();
            this.sharedParts = null;
            this.globalTable = null;
            return new ColumnarBuffer(outTypes, 0);
        }
        long totalRows = 0L;
        for (int p = 0; p < parts.size(); p++) {
            AggTable pt = parts.get(p);
            if (pt.packedBlocks != null || pt.intKeys == null || pt.intKeys[0] == null) {
                return null;
            }
            totalRows += pt.groupCount;
        }
        if (totalRows == 0L) {
            this.finalParts = List.of();
            this.sharedParts = null;
            this.globalTable = null;
            return new ColumnarBuffer(outTypes, 0);
        }

        IntCountMap merged;
        int numParts = parts.size();
        if (numParts > 1 && totalRows >= 65_536L && ctx != null && ctx.threads() > 1) {
            int workers = Math.min(ctx.threads(), numParts);
            IntCountMap[] localMaps = new IntCountMap[workers];
            List<Future<?>> futures = new ArrayList<>(workers);
            for (int w = 0; w < workers; w++) {
                final int tid = w;
                futures.add(ctx.executor().submit(() -> {
                    IntCountMap lm = new IntCountMap(256);
                    for (int p = tid; p < numParts; p += workers) {
                        accumulatePartIntoIntCountMap(parts.get(p), lm);
                    }
                    localMaps[tid] = lm;
                }));
            }
            HashJoinBuildSink.waitAll(futures);
            merged = localMaps[0];
            for (int w = 1; w < workers; w++) {
                merged.mergeFrom(localMaps[w]);
            }
        } else {
            merged = new IntCountMap(256);
            for (int p = 0; p < numParts; p++) {
                accumulatePartIntoIntCountMap(parts.get(p), merged);
            }
        }

        int totalOut = merged.size + (merged.hasNull ? 1 : 0);
        ColumnarBuffer out = new ColumnarBuffer(outTypes, Math.max(1, totalOut));
        out.rowCount = totalOut;
        int row = 0;
        int[] outK = out.intCols[0];
        for (int i = 0; i < merged.used.length; i++) {
            if (!merged.used[i]) continue;
            outK[row] = merged.keys[i];
            long cnt = merged.counts[i];
            for (int c = 0; c < countColCount; c++) {
                out.longCols[1 + c][row] = cnt;
            }
            row++;
        }
        if (merged.hasNull) {
            out.setNull(0, row);
            long cnt = merged.nullCount;
            for (int c = 0; c < countColCount; c++) {
                out.longCols[1 + c][row] = cnt;
            }
        }

        this.finalParts = List.of();
        this.sharedParts = null;
        this.globalTable = null;
        return out;
    }

    public ColumnarBuffer outputBuffer() {
        if (outputBuffer != null) {
            return outputBuffer;
        }
        if (externalOutputSource != null) {
            ColumnarBuffer[] holder = new ColumnarBuffer[1];
            PhysicalSink sink = BufferSink.create(outputTypes, holder);
            PipelineExecutor.execute(externalOutputSource, List.of(), sink, execCtx != null ? execCtx : lastCtx);
            this.outputBuffer = holder[0];
            this.externalOutputSource = null;
            return this.outputBuffer;
        }
        int numParts = finalParts.size();
        if (numParts == 0) {
            outputBuffer = new ColumnarBuffer(outputTypes, 0);
            return outputBuffer;
        }
        if (numParts == 1) {
            AggTable pt0 = finalParts.get(0);
            outputBuffer = pt0.materialize();
            pt0.releasePackedBlocks();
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
                if (pt.packedBlocks != null) {
                    if (pt.hasPackedNullKey(g)) { anyNull = true; break; }
                } else if (pt.keyIsNull[g] != null) {
                    anyNull = true;
                    break;
                }
                bo[p] = (int) totalBytes;
                if (isCanon) {
                    byte[][] snap = dictSnaps[g];
                    if (pt.packedBlocks != null) {
                        for (int r = 0; r < pt.groupCount; r++) {
                            totalBytes += snap[pt.packedGetInt(g, r)].length;
                        }
                    } else {
                        int[] codes = pt.intKeys[g];
                        for (int r = 0; r < pt.groupCount; r++) {
                            totalBytes += snap[codes[r]].length;
                        }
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
            finalParts.get(p).releasePackedBlocks();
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
            AggTable pt = parts.get(morselId);
            pt.emitChunks((DataChunk) localState, next, dictSnaps);
            pt.releasePackedBlocks();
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
        int preAggRowsSeen = 0;
        boolean highUniqueness = false;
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
        final int[] singleRowIdx = new int[1];

        // Thread-local caches for resolving SharedStrDict canonical codes
        byte[][][] lastCanonDict;
        int[][] localToGlobalCanon;
        int[][] canonCodesScratch;

        // Zero-copy primitive radix ring buffers & lock-free 2-phase spill slabs for key-only (isNoAggs) INT+BIGINT dedup (CB_Q08/Q09)
        long[][] ilRings;
        int[] ilPos;
        boolean ilTwoPhase;
        List<long[]> ilWorkerSlabs;
        long[] ilCurSlab;
        int ilCurSlabPos;
        long[][][] ilSpillSlabs;
        int[][] ilSpillOffs;
        int[][] ilSpillRows;
        int[] ilSpillCnt;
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
        int[][] oiK0, oiH, oiC;
        double[][] oiV;
        int[] oiLen;

        // Single-array interleaved inline-16B flat-string radix ring buffers for isOneStr (H2O_G3/H2O_G7)
        static final int MAX_OS_SPILL_SLABS_PER_WORKER = 384; // 384 * 256 KB = 96 MB/worker max
        long[][] osRings;
        int[] osPos;
        int osStride;
        boolean osTwoPhase;
        List<long[]> osWorkerSlabs;
        long[] osCurSlab;
        int osCurSlabPos;
        long[][][] osSpillSlabs;
        int[][] osSpillOffs;
        int[][] osSpillRows;
        int[] osSpillCnt;

        // Direct packed-row radix ring buffers & lock-free pooled Phase-1 spill slabs for multi-key PackedSchema (H2O_G10)
        static final int MAX_SPILL_SLABS_PER_WORKER = 384; // 384 * 256 KB = 96 MB/worker max lock-free spill
        long[][] pkRings;
        int[] pkLen;
        long[] pkTmp;
        boolean pkTwoPhase;
        List<long[]> pkWorkerSlabs;
        long[] pkCurSlab;
        int pkCurSlabPos;
        long[][][] pkSpillSlabs;
        int[][] pkSpillOffs;
        int[][] pkSpillRows;
        int[] pkSpillCnt;

        AdaptiveRadixState(boolean simd) {
            this.preAgg = new AggTable(512, simd);
        }

        private int partInitCap() {
            return isOneStr ? 512 : (highUniqueness ? 8192 : 2048);
        }

        void releaseSpillSlabs() {
            if (ilWorkerSlabs != null) {
                for (int i = 0; i < ilWorkerSlabs.size(); i++) {
                    AggBlockPool.releaseLongBlock(ilWorkerSlabs.get(i));
                }
                ilWorkerSlabs.clear();
                ilWorkerSlabs = null;
            }
            ilCurSlab = null;
            ilCurSlabPos = 0;
            ilSpillSlabs = null;
            ilSpillOffs = null;
            ilSpillRows = null;
            ilSpillCnt = null;
            if (osWorkerSlabs != null) {
                for (int i = 0; i < osWorkerSlabs.size(); i++) {
                    AggBlockPool.releaseLongBlock(osWorkerSlabs.get(i));
                }
                osWorkerSlabs.clear();
                osWorkerSlabs = null;
            }
            osCurSlab = null;
            osCurSlabPos = 0;
            osSpillSlabs = null;
            osSpillOffs = null;
            osSpillRows = null;
            osSpillCnt = null;
            if (pkWorkerSlabs != null) {
                for (int i = 0; i < pkWorkerSlabs.size(); i++) {
                    AggBlockPool.releaseLongBlock(pkWorkerSlabs.get(i));
                }
                pkWorkerSlabs.clear();
                pkWorkerSlabs = null;
            }
            pkCurSlab = null;
            pkCurSlabPos = 0;
            pkSpillSlabs = null;
            pkSpillOffs = null;
            pkSpillRows = null;
            pkSpillCnt = null;
        }

        private void enablePartitioning() {
            ensureRadixParts();
            this.highUniqueness = (preAggRowsSeen > 0 && preAgg.groupCount * 4L >= preAggRowsSeen * 3L);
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
                this.ilRings = new long[RADIX_PARTS][];
                this.ilPos = new int[RADIX_PARTS];
                this.ilTwoPhase = true;
                this.ilWorkerSlabs = new ArrayList<>(64);
                this.ilSpillSlabs = new long[RADIX_PARTS][][];
                this.ilSpillOffs = new int[RADIX_PARTS][];
                this.ilSpillRows = new int[RADIX_PARTS][];
                this.ilSpillCnt = new int[RADIX_PARTS];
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
            } else if (isOneInt && (isNoAggs || isSingleCountStar || isSingleSumDouble || isSumDoubleAndCountStar)) {
                this.oiK0 = new int[RADIX_PARTS][];
                this.oiH = new int[RADIX_PARTS][];
                this.oiV = (isSingleSumDouble || isSumDoubleAndCountStar) ? new double[RADIX_PARTS][] : null;
                this.oiC = isSumDoubleAndCountStar ? new int[RADIX_PARTS][] : null;
                this.oiLen = new int[RADIX_PARTS];
            } else if (isOneStrInlineRingEligible) {
                this.osRings = new long[RADIX_PARTS][];
                this.osPos = new int[RADIX_PARTS];
                this.osStride = (osMode == OS_MODE_G3 || osMode == OS_MODE_G7) ? 4 : 6;
                this.osTwoPhase = true;
                this.osWorkerSlabs = new ArrayList<>(64);
                this.osSpillSlabs = new long[RADIX_PARTS][][];
                this.osSpillOffs = new int[RADIX_PARTS][];
                this.osSpillRows = new int[RADIX_PARTS][];
                this.osSpillCnt = new int[RADIX_PARTS];
            } else if (packedSchema != null) {
                this.pkRings = new long[RADIX_PARTS][];
                this.pkLen = new int[RADIX_PARTS];
                this.pkTmp = new long[packedSchema.rowWords];
                if (highUniqueness) {
                    this.pkTwoPhase = true;
                    this.pkWorkerSlabs = new ArrayList<>(64);
                    this.pkSpillSlabs = new long[RADIX_PARTS][][];
                    this.pkSpillOffs = new int[RADIX_PARTS][];
                    this.pkSpillRows = new int[RADIX_PARTS][];
                    this.pkSpillCnt = new int[RADIX_PARTS];
                }
            }
            maybeActivateExternalSpill();
        }

        private void flushIntLongNoAggs(int p, int len) {
            if (ilTwoPhase) {
                int words = len << 1;
                long[] slab = ilCurSlab;
                if (slab == null || ilCurSlabPos + words > slab.length) {
                    if (ilWorkerSlabs.size() < MAX_SPILL_SLABS_PER_WORKER) {
                        slab = AggBlockPool.acquireLongBlock(PackedSchema.BLK_SIZE * 8); // 32768 longs = 256 KB
                        ilWorkerSlabs.add(slab);
                        approxAggBytes.addAndGet((long) slab.length * 8L);
                        ilCurSlab = slab;
                        ilCurSlabPos = 0;
                        maybeActivateExternalSpill();
                    } else {
                        slab = null;
                    }
                }
                if (slab != null) {
                    int off = ilCurSlabPos;
                    System.arraycopy(ilRings[p], 0, slab, off, words);
                    ilCurSlabPos = off + words;
                    int cnt = ilSpillCnt[p];
                    long[][] ps = ilSpillSlabs[p];
                    int[] po = ilSpillOffs[p];
                    int[] pr = ilSpillRows[p];
                    if (ps == null) {
                        ps = new long[8][];
                        po = new int[8];
                        pr = new int[8];
                        ilSpillSlabs[p] = ps;
                        ilSpillOffs[p] = po;
                        ilSpillRows[p] = pr;
                    } else if (cnt == ps.length) {
                        int nc = cnt * 2;
                        ps = Arrays.copyOf(ps, nc);
                        po = Arrays.copyOf(po, nc);
                        pr = Arrays.copyOf(pr, nc);
                        ilSpillSlabs[p] = ps;
                        ilSpillOffs[p] = po;
                        ilSpillRows[p] = pr;
                    }
                    ps[cnt] = slab;
                    po[cnt] = off;
                    pr[cnt] = len;
                    ilSpillCnt[p] = cnt + 1;
                    return;
                }
            }
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(partInitCap(), preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkIntLongRingSliceDirect(ilRings[p], 0, len);
            }
            maybeActivateExternalSpill();
        }

        private void flushOneLongNoAggs(int p, int len) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(partInitCap(), preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkOneLongNoAggsDirect(olK0[p], olH[p], len);
            }
            maybeActivateExternalSpill();
        }

        private void flushThreeIntDirect(int p, int len) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(partInitCap(), preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkThreeIntDirect(tiK0[p], tiK1[p], tiK2[p], tiH[p], tiV != null ? tiV[p] : null, len);
            }
            maybeActivateExternalSpill();
        }

        private void flushTwoIntDirect(int p, int len) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(partInitCap(), preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkTwoIntDirect(diK0[p], diK1[p], diH[p], diV != null ? diV[p] : null, len);
            }
            maybeActivateExternalSpill();
        }

        private void flushOneIntDirect(int p, int len) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(partInitCap(), preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkOneIntDirect(oiK0[p], oiH[p], oiV != null ? oiV[p] : null, oiC != null ? oiC[p] : null, len);
            }
            maybeActivateExternalSpill();
        }

        private void flushOneStrInline(int p, int len) {
            if (osTwoPhase) {
                int words = len * osStride;
                long[] slab = osCurSlab;
                if (slab == null || osCurSlabPos + words > slab.length) {
                    if (osWorkerSlabs.size() < MAX_OS_SPILL_SLABS_PER_WORKER) {
                        slab = AggBlockPool.acquireLongBlock(PackedSchema.BLK_SIZE * 8); // 32768 longs = 256 KB (shared pool bucket)
                        osWorkerSlabs.add(slab);
                        approxAggBytes.addAndGet((long) slab.length * 8L);
                        osCurSlab = slab;
                        osCurSlabPos = 0;
                        maybeActivateExternalSpill();
                    } else {
                        slab = null;
                    }
                }
                if (slab != null) {
                    int off = osCurSlabPos;
                    System.arraycopy(osRings[p], 0, slab, off, words);
                    osCurSlabPos = off + words;
                    int cnt = osSpillCnt[p];
                    long[][] ps = osSpillSlabs[p];
                    int[] po = osSpillOffs[p];
                    int[] pr = osSpillRows[p];
                    if (ps == null) {
                        ps = new long[8][];
                        po = new int[8];
                        pr = new int[8];
                        osSpillSlabs[p] = ps;
                        osSpillOffs[p] = po;
                        osSpillRows[p] = pr;
                    } else if (cnt == ps.length) {
                        int nc = cnt * 2;
                        ps = Arrays.copyOf(ps, nc);
                        po = Arrays.copyOf(po, nc);
                        pr = Arrays.copyOf(pr, nc);
                        osSpillSlabs[p] = ps;
                        osSpillOffs[p] = po;
                        osSpillRows[p] = pr;
                    }
                    ps[cnt] = slab;
                    po[cnt] = off;
                    pr[cnt] = len;
                    osSpillCnt[p] = cnt + 1;
                    return;
                }
            }
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(512, preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkOneStrInlineDirect(osRings[p], len);
            }
            maybeActivateExternalSpill();
        }

        private void flushPackedRing(int p, int len) {
            if (pkTwoPhase) {
                int rw = packedSchema.rowWords;
                int words = len * rw;
                long[] slab = pkCurSlab;
                if (slab == null || pkCurSlabPos + words > slab.length) {
                    if (pkWorkerSlabs.size() < MAX_SPILL_SLABS_PER_WORKER) {
                        slab = AggBlockPool.acquireLongBlock(PackedSchema.BLK_SIZE * rw);
                        pkWorkerSlabs.add(slab);
                        approxAggBytes.addAndGet((long) slab.length * 8L);
                        pkCurSlab = slab;
                        pkCurSlabPos = 0;
                        maybeActivateExternalSpill();
                    } else {
                        slab = null;
                    }
                }
                if (slab != null) {
                    int off = pkCurSlabPos;
                    System.arraycopy(pkRings[p], 0, slab, off, words);
                    pkCurSlabPos = off + words;
                    int cnt = pkSpillCnt[p];
                    long[][] ps = pkSpillSlabs[p];
                    int[] po = pkSpillOffs[p];
                    int[] pr = pkSpillRows[p];
                    if (ps == null) {
                        ps = new long[8][];
                        po = new int[8];
                        pr = new int[8];
                        pkSpillSlabs[p] = ps;
                        pkSpillOffs[p] = po;
                        pkSpillRows[p] = pr;
                    } else if (cnt == ps.length) {
                        int nc = cnt * 2;
                        ps = Arrays.copyOf(ps, nc);
                        po = Arrays.copyOf(po, nc);
                        pr = Arrays.copyOf(pr, nc);
                        pkSpillSlabs[p] = ps;
                        pkSpillOffs[p] = po;
                        pkSpillRows[p] = pr;
                    }
                    ps[cnt] = slab;
                    po[cnt] = off;
                    pr[cnt] = len;
                    pkSpillCnt[p] = cnt + 1;
                    return;
                }
            }
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(partInitCap(), preAgg.simd);
                    sharedParts[p] = pt;
                }
                pt.sinkPackedRingDirect(pkRings[p], len);
            }
            maybeActivateExternalSpill();
        }

        private void flushPartitionBuffer(int p, ColumnarBuffer pb) {
            if (externalSpillActive) {
                spillFile.appendPartition(p, pb);
                pb.clear();
                partHashLen[p] = 0;
                return;
            }
            long[] ph = partHashes[p];
            int phLen = partHashLen[p];
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(partInitCap(), preAgg.simd);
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
            maybeActivateExternalSpill();
        }

        private boolean trySinkOneStrInlineRing(DataChunk chunk, int n, int[] idx) {
            StringColumnVector sv0 = (StringColumnVector) chunk.vectors[groupKeyCols[0]];
            if (sv0.isDictionaryEncoded || !sv0.validity.allValid) return false;
            for (int a = 0; a < aCount; a++) {
                int col = aggArgCols[a];
                if (col >= 0 && !chunk.vectors[col].validity.allValid) return false;
            }
            byte[] bytes = sv0.bytes;
            int[] offs = sv0.offsets;
            int[] lens = sv0.lengths;
            long[][] rings = osRings;
            int[] posArr = osPos;
            int stride = osStride;
            int ringCap = FLUSH_ROWS * stride;

            if (idx == null && osMode == OS_MODE_G3) {
                int[] srcI0 = ((IntColumnVector) chunk.vectors[aggArgCols[0]]).data;
                double[] srcD1 = ((DoubleColumnVector) chunk.vectors[aggArgCols[1]]).data;
                for (int i = 0; i < n; i++) {
                    int off = offs[i];
                    int len = lens[i];
                    if (len <= 16) {
                        long f8, l8;
                        if (len >= 8) {
                            f8 = (long) LONG_LE.get(bytes, off);
                            l8 = len > 8 ? (long) LONG_LE.get(bytes, off + len - 8) : 0L;
                        } else {
                            f8 = loadFirst8(bytes, off, len);
                            l8 = 0L;
                        }
                        long h = StringColumnVector.hashInline16(f8, l8, len);
                        int p = ((int) h) >>> RADIX_SHIFT;
                        int pos = posArr[p];
                        long[] ring = rings[p];
                        if (ring == null) {
                            ring = new long[ringCap];
                            rings[p] = ring;
                        }
                        int ro = pos << 2;
                        ring[ro] = f8;
                        ring[ro + 1] = l8;
                        ring[ro + 2] = ((long) srcI0[i] << 32) | ((long) len << 25) | ((int) h & 0x01FFFFFFL);
                        ring[ro + 3] = Double.doubleToRawLongBits(srcD1[i]);
                        if (++pos == FLUSH_ROWS) {
                            flushOneStrInline(p, pos);
                            posArr[p] = 0;
                        } else {
                            posArr[p] = pos;
                        }
                    } else {
                        spillLongStrRow(chunk, bytes, off, len, i);
                    }
                }
                return true;
            }

            if (idx == null && osMode == OS_MODE_G7) {
                int[] srcI0 = ((IntColumnVector) chunk.vectors[aggArgCols[0]]).data;
                int[] srcI1 = ((IntColumnVector) chunk.vectors[aggArgCols[1]]).data;
                for (int i = 0; i < n; i++) {
                    int off = offs[i];
                    int len = lens[i];
                    if (len <= 16) {
                        long f8, l8;
                        if (len >= 8) {
                            f8 = (long) LONG_LE.get(bytes, off);
                            l8 = len > 8 ? (long) LONG_LE.get(bytes, off + len - 8) : 0L;
                        } else {
                            f8 = loadFirst8(bytes, off, len);
                            l8 = 0L;
                        }
                        long h = StringColumnVector.hashInline16(f8, l8, len);
                        int p = ((int) h) >>> RADIX_SHIFT;
                        int pos = posArr[p];
                        long[] ring = rings[p];
                        if (ring == null) {
                            ring = new long[ringCap];
                            rings[p] = ring;
                        }
                        int ro = pos << 2;
                        ring[ro] = f8;
                        ring[ro + 1] = l8;
                        ring[ro + 2] = ((long) (int) h << 32) | (len & 0xFFFFFFFFL);
                        ring[ro + 3] = ((long) srcI0[i] << 32) | (srcI1[i] & 0xFFFFFFFFL);
                        if (++pos == FLUSH_ROWS) {
                            flushOneStrInline(p, pos);
                            posArr[p] = 0;
                        } else {
                            posArr[p] = pos;
                        }
                    } else {
                        spillLongStrRow(chunk, bytes, off, len, i);
                    }
                }
                return true;
            }

            int col0 = aCount >= 1 ? aggArgCols[0] : -1;
            int col1 = aCount == 2 ? aggArgCols[1] : -1;
            ColumnVector v0 = col0 >= 0 ? chunk.vectors[col0] : null;
            ColumnVector v1 = col1 >= 0 ? chunk.vectors[col1] : null;
            int[] srcI0 = v0 instanceof IntColumnVector iv ? iv.data : null;
            long[] srcJ0 = v0 instanceof LongColumnVector lv ? lv.data : null;
            double[] srcD0 = v0 instanceof DoubleColumnVector dv ? dv.data : null;
            int[] srcI1 = v1 instanceof IntColumnVector iv ? iv.data : null;
            long[] srcJ1 = v1 instanceof LongColumnVector lv ? lv.data : null;
            double[] srcD1 = v1 instanceof DoubleColumnVector dv ? dv.data : null;

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int off = offs[r];
                int len = lens[r];
                if (len <= 16) {
                    long f8 = loadFirst8(bytes, off, len);
                    long l8 = loadLast8(bytes, off, len);
                    long h = StringColumnVector.hashInline16(f8, l8, len);
                    int p = ((int) h) >>> RADIX_SHIFT;
                    int pos = posArr[p];
                    long[] ring = rings[p];
                    if (ring == null) {
                        ring = new long[ringCap];
                        rings[p] = ring;
                    }
                    int ro = pos * stride;
                    ring[ro] = f8;
                    ring[ro + 1] = l8;
                    if (osMode == OS_MODE_G3) {
                        ring[ro + 2] = ((long) srcI0[r] << 32) | ((long) len << 25) | ((int) h & 0x01FFFFFFL);
                        ring[ro + 3] = Double.doubleToRawLongBits(srcD1[r]);
                    } else if (osMode == OS_MODE_G7) {
                        ring[ro + 2] = ((long) (int) h << 32) | (len & 0xFFFFFFFFL);
                        ring[ro + 3] = ((long) srcI0[r] << 32) | (srcI1[r] & 0xFFFFFFFFL);
                    } else {
                        ring[ro + 2] = h;
                        ring[ro + 3] = len;
                        long b0 = srcI0 != null ? srcI0[r]
                                : (srcJ0 != null ? srcJ0[r]
                                : (srcD0 != null ? Double.doubleToRawLongBits(srcD0[r]) : 0L));
                        long b1 = srcI1 != null ? srcI1[r]
                                : (srcJ1 != null ? srcJ1[r]
                                : (srcD1 != null ? Double.doubleToRawLongBits(srcD1[r]) : 0L));
                        ring[ro + 4] = b0;
                        ring[ro + 5] = b1;
                    }
                    if (++pos == FLUSH_ROWS) {
                        flushOneStrInline(p, pos);
                        posArr[p] = 0;
                    } else {
                        posArr[p] = pos;
                    }
                } else {
                    spillLongStrRow(chunk, bytes, off, len, r);
                }
            }
            return true;
        }

        private void spillLongStrRow(DataChunk chunk, byte[] bytes, int off, int len, int r) {
            long h = StringColumnVector.hashBytes(bytes, off, len);
            int p = ((int) h) >>> RADIX_SHIFT;
            ColumnarBuffer pb = partBuffers[p];
            if (pb == null) {
                pb = new ColumnarBuffer(radixBufTypes, FLUSH_ROWS + 64, false);
                partBuffers[p] = pb;
            }
            if (partHashLen[p] == pb.rowCount) {
                long[] ph = partHashes[p];
                int need = pb.rowCount + 1;
                if (ph == null || ph.length < need) {
                    int cap = Math.max(need, FLUSH_ROWS + 64);
                    ph = ph == null ? new long[cap] : Arrays.copyOf(ph, Math.max(cap, ph.length * 2));
                    partHashes[p] = ph;
                }
                ph[pb.rowCount] = h;
                partHashLen[p] = need;
            } else {
                partHashLen[p] = -1;
            }
            singleRowIdx[0] = r;
            pb.appendRows(chunk, singleRowIdx, 0, 1);
            if (pb.rowCount >= (externalSpillActive ? 2048 : FLUSH_ROWS)) {
                flushPartitionBuffer(p, pb);
            }
        }

        private boolean trySinkPackedRing(DataChunk chunk, int n, int[] idx) {
            PackedSchema ps = packedSchema;
            for (int g = 0; g < gCount; g++) {
                ColumnVector v = chunk.vectors[groupKeyCols[g]];
                if (!v.validity.allValid) return false;
                if (!ps.isCanonStr[g] && groupTypes[g] == DataType.VARCHAR) {
                    StringColumnVector sv = (StringColumnVector) v;
                    if (sv.isDictionaryEncoded) return false;
                    int[] lens = sv.lengths;
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        if (lens[r] > 16) return false;
                    }
                }
            }
            for (int a = 0; a < aCount; a++) {
                int col = aggArgCols[a];
                if (col >= 0) {
                    if (!chunk.vectors[col].validity.allValid) return false;
                } else if (!ps.aggIsCount[a] && aggs.get(a).arg() instanceof BoundExpr.Const c && c.isNull()) {
                    return false;
                }
            }
            int[][] canonByInputCol = null;
            if (hasCanonKeyDicts) {
                if (lastCanonDict == null) {
                    lastCanonDict = new byte[gCount][][];
                    localToGlobalCanon = new int[gCount][];
                    canonCodesScratch = new int[inputTypes.length][];
                }
                canonByInputCol = preAgg.resolveCanonCodesForChunk(
                        chunk, n, idx, lastCanonDict, localToGlobalCanon, canonCodesScratch);
            }
            int rw = ps.rowWords;
            int ringCap = FLUSH_ROWS * rw;

            // Specialized zero-copy scatter for H2O_G10-like (5 int/canon keys + flat <=16B VARCHAR at g=2; SUM(double), COUNT(*))
            if (idx == null && ps.isH2oG10Like && gCount == 6 && aCount == 2
                    && ps.aggIsSum[0] && ps.aggIsDouble[0] && ps.aggIsCount[1] && ps.numNonCanonStr == 1
                    && !ps.isCanonStr[2] && groupTypes[2] == DataType.VARCHAR
                    && (ps.isCanonStr[0] || isIntOrDate(groupTypes[0]))
                    && (ps.isCanonStr[1] || isIntOrDate(groupTypes[1]))
                    && (ps.isCanonStr[3] || isIntOrDate(groupTypes[3]))
                    && (ps.isCanonStr[4] || isIntOrDate(groupTypes[4]))
                    && (ps.isCanonStr[5] || isIntOrDate(groupTypes[5]))
                    && aggArgCols[0] >= 0 && inputTypes[aggArgCols[0]] == DataType.DOUBLE) {
                int c0 = groupKeyCols[0], c1 = groupKeyCols[1], c2 = groupKeyCols[2];
                int c3 = groupKeyCols[3], c4 = groupKeyCols[4], c5 = groupKeyCols[5];
                int[] k0a = ps.isCanonStr[0] ? canonByInputCol[c0] : ((IntColumnVector) chunk.vectors[c0]).data;
                int[] k1a = ps.isCanonStr[1] ? canonByInputCol[c1] : ((IntColumnVector) chunk.vectors[c1]).data;
                StringColumnVector sv2 = (StringColumnVector) chunk.vectors[c2];
                byte[] sb = sv2.bytes;
                int[] so = sv2.offsets;
                int[] slen = sv2.lengths;
                int[] k3a = ps.isCanonStr[3] ? canonByInputCol[c3] : ((IntColumnVector) chunk.vectors[c3]).data;
                int[] k4a = ps.isCanonStr[4] ? canonByInputCol[c4] : ((IntColumnVector) chunk.vectors[c4]).data;
                int[] k5a = ps.isCanonStr[5] ? canonByInputCol[c5] : ((IntColumnVector) chunk.vectors[c5]).data;
                double[] v6a = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                long[][] rings = pkRings;
                int[] lens = pkLen;
                for (int i = 0; i < n; i++) {
                    int k0 = k0a[i];
                    int k1 = k1a[i];
                    int off = so[i];
                    int len = slen[i];
                    long f8, l8;
                    if (len >= 8) {
                        f8 = (long) LONG_LE.get(sb, off);
                        l8 = len > 8 ? (long) LONG_LE.get(sb, off + len - 8) : 0L;
                    } else {
                        f8 = loadFirst8(sb, off, len);
                        l8 = 0L;
                    }
                    int k3 = k3a[i];
                    int k4 = k4a[i];
                    int k5 = k5a[i];
                    long h = 0xcbf29ce484222325L;
                    h = HashJoinTable.mix64(h ^ HashJoinTable.mix64(k0));
                    h = HashJoinTable.mix64(h ^ HashJoinTable.mix64(k1));
                    h = HashJoinTable.mix64(h ^ StringColumnVector.hashInline16(f8, l8, len));
                    h = HashJoinTable.mix64(h ^ HashJoinTable.mix64(k3));
                    h = HashJoinTable.mix64(h ^ HashJoinTable.mix64(k4));
                    h = HashJoinTable.mix64(h ^ HashJoinTable.mix64(k5));
                    int p = ((int) h) >>> RADIX_SHIFT;
                    int pos = lens[p];
                    long[] ring = rings[p];
                    if (ring == null) {
                        ring = new long[ringCap];
                        rings[p] = ring;
                    }
                    int ro = pos << 3;
                    ring[ro] = h;
                    ring[ro + 1] = (k0 & 0xFFFFFFFFL) | ((long) k1 << 32);
                    ring[ro + 2] = (len & 0xFFFFFFFFL) | ((long) k3 << 32);
                    ring[ro + 3] = (k4 & 0xFFFFFFFFL) | ((long) k5 << 32);
                    ring[ro + 4] = f8;
                    ring[ro + 5] = l8;
                    ring[ro + 6] = Double.doubleToRawLongBits(v6a[i]);
                    if (++pos == FLUSH_ROWS) {
                        flushPackedRing(p, pos);
                        lens[p] = 0;
                    } else {
                        lens[p] = pos;
                    }
                }
                return true;
            }

            long[] tmp = pkTmp;

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                Arrays.fill(tmp, 0L);
                long h = 0xcbf29ce484222325L;
                for (int g = 0; g < gCount; g++) {
                    int col = groupKeyCols[g];
                    long kh;
                    if (ps.isCanonStr[g]) {
                        int code = canonByInputCol[col][r];
                        kh = HashJoinTable.mix64(code);
                        int wi = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                        tmp[wi] |= ((code & 0xFFFFFFFFL) << sh);
                    } else {
                        kh = switch (groupTypes[g]) {
                            case INTEGER, DATE -> {
                                int val = ((IntColumnVector) chunk.vectors[col]).data[r];
                                int wi = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                                tmp[wi] |= ((val & 0xFFFFFFFFL) << sh);
                                yield HashJoinTable.mix64(val);
                            }
                            case BOOLEAN -> {
                                byte val = ((BooleanColumnVector) chunk.vectors[col]).data[r];
                                int wi = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                                tmp[wi] |= ((val & 0xFFFFFFFFL) << sh);
                                yield val;
                            }
                            case BIGINT -> {
                                long val = ((LongColumnVector) chunk.vectors[col]).data[r];
                                tmp[ps.keyLongWord[g]] = val;
                                yield HashJoinTable.mix64(val);
                            }
                            case DOUBLE -> {
                                double d = ((DoubleColumnVector) chunk.vectors[col]).data[r];
                                long bits = (d == 0.0) ? 0L : Double.doubleToRawLongBits(d);
                                tmp[ps.keyLongWord[g]] = bits;
                                yield HashJoinTable.mix64(bits);
                            }
                            case VARCHAR -> {
                                StringColumnVector sv = (StringColumnVector) chunk.vectors[col];
                                byte[] b = sv.bytes;
                                int off = sv.offsets[r];
                                int len = sv.lengths[r];
                                long f8 = loadFirst8(b, off, len);
                                long l8 = loadLast8(b, off, len);
                                int wi = ps.keyIntWord[g], sh = ps.keyIntShift[g], lw = ps.keyLongWord[g];
                                tmp[wi] |= ((len & 0xFFFFFFFFL) << sh);
                                tmp[lw] = f8;
                                tmp[lw + 1] = l8;
                                yield StringColumnVector.hashInline16(f8, l8, len);
                            }
                        };
                    }
                    h = HashJoinTable.mix64(h ^ kh);
                }
                tmp[0] = h;
                for (int a = 0; a < aCount; a++) {
                    if (ps.aggIsCount[a]) continue;
                    int ao = ps.aggWordOff[a];
                    int col = aggArgCols[a];
                    if (col < 0) {
                        BoundExpr.Const c = (BoundExpr.Const) aggs.get(a).arg();
                        if (c.isNull()) return false;
                        if (ps.aggIsDouble[a]) tmp[ao] = Double.doubleToRawLongBits(c.asDouble());
                        else tmp[ao] = c.asLong();
                    } else if (ps.aggIsDouble[a]) {
                        tmp[ao] = Double.doubleToRawLongBits(readAsDouble(chunk.vectors[col], r));
                    } else {
                        tmp[ao] = readAsLong(chunk.vectors[col], r);
                    }
                }
                int p = ((int) h) >>> RADIX_SHIFT;
                int pos = pkLen[p];
                long[] ring = pkRings[p];
                if (ring == null) {
                    ring = new long[ringCap];
                    pkRings[p] = ring;
                }
                System.arraycopy(tmp, 0, ring, pos * rw, rw);
                if (++pos == FLUSH_ROWS) {
                    flushPackedRing(p, pos);
                    pkLen[p] = 0;
                } else {
                    pkLen[p] = pos;
                }
            }
            return true;
        }

        @Override
        public void sink(DataChunk chunk) {
            int n = chunk.size();
            if (n == 0) return;

            if (canonStrEligible && !canonInitialized) initCanonKeyDictsIfNeeded(chunk);

            if (!partitioned) {
                preAggRowsSeen += n;
                preAgg.sink(chunk);
                if (approxAggBytes.get() >= spillBudgetBytes) {
                    enablePartitioning();
                    maybeActivateExternalSpill();
                    return;
                }
                int limit = (preAgg.mixedSlots != null && preAgg.mixedSyncedGroupCount == preAgg.groupCount)
                        ? 131_072 : PRE_AGG_LIMIT;
                if (preAgg.groupCount > limit) {
                    enablePartitioning();
                }
                return;
            }

            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;

            if (!externalSpillActive) {
                if (osPos != null && trySinkOneStrInlineRing(chunk, n, idx)) {
                    return;
                }
                if (pkLen != null && trySinkPackedRing(chunk, n, idx)) {
                    return;
                }

                // Ultra-fast 1-pass zero-copy primitive radix scatter for key-only (INT, BIGINT) deduplication (CB_Q08/Q09)
                if (ilPos != null
                        && chunk.vectors[groupKeyCols[0]].validity.allValid
                        && chunk.vectors[groupKeyCols[1]].validity.allValid) {
                    int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                    long[] d1 = ((LongColumnVector) chunk.vectors[groupKeyCols[1]]).data;
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        int k0 = d0[r];
                        long k1 = d1[r];
                        int p = ((int) hashIntLong(k0, k1)) >>> RADIX_SHIFT;
                        int pos = ilPos[p];
                        long[] ring = ilRings[p];
                        if (ring == null) {
                            ring = new long[FLUSH_ROWS * 2];
                            ilRings[p] = ring;
                        }
                        int off = pos << 1;
                        ring[off] = k0;
                        ring[off + 1] = k1;
                        if (++pos == FLUSH_ROWS) {
                            flushIntLongNoAggs(p, pos);
                            ilPos[p] = 0;
                        } else {
                            ilPos[p] = pos;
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

                // Direct primitive radix scatter for 1-INT (noAggs / COUNT(*) / SUM|AVG(double) / SUM(double)+COUNT(*))
                if (oiLen != null
                        && chunk.vectors[groupKeyCols[0]].validity.allValid
                        && (isSumDoubleAndCountStar
                                ? chunk.vectors[aggArgCols[oiSumIdx]].validity.allValid
                                : (!isSingleSumDouble || chunk.vectors[aggArgCols[0]].validity.allValid))) {
                    int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
                    double[] vd = isSumDoubleAndCountStar
                            ? ((DoubleColumnVector) chunk.vectors[aggArgCols[oiSumIdx]]).data
                            : (isSingleSumDouble ? ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data : null);
                    if (isSumDoubleAndCountStar || isSingleSumDoublePure) {
                        boolean hasCnt = oiC != null;
                        int i = 0;
                        while (i < n) {
                            int r0 = idx != null ? idx[i] : i;
                            int k0 = d0[r0];
                            double runSum = vd[r0];
                            int runCnt = 1;
                            i++;
                            while (i < n) {
                                int r = idx != null ? idx[i] : i;
                                if (d0[r] != k0) break;
                                runSum += vd[r];
                                runCnt++;
                                i++;
                            }
                            int h = HashJoinTable.mix32(k0);
                            int p = h >>> RADIX_SHIFT;
                            int pos = oiLen[p];
                            int[] bk0 = oiK0[p];
                            if (bk0 == null) {
                                bk0 = new int[FLUSH_ROWS];
                                oiK0[p] = bk0;
                                oiH[p] = new int[FLUSH_ROWS];
                                oiV[p] = new double[FLUSH_ROWS];
                                if (hasCnt) oiC[p] = new int[FLUSH_ROWS];
                            }
                            bk0[pos] = k0;
                            oiH[p][pos] = h;
                            oiV[p][pos] = runSum;
                            if (hasCnt) oiC[p][pos] = runCnt;
                            if (++pos == FLUSH_ROWS) {
                                flushOneIntDirect(p, pos);
                                oiLen[p] = 0;
                            } else {
                                oiLen[p] = pos;
                            }
                        }
                        return;
                    }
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
                if (pb.rowCount >= (externalSpillActive ? 2048 : FLUSH_ROWS)) {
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

        // Block-allocated packed multi-key storage (eliminates monolithic Arrays.copyOf)
        PackedSchema pkSchema;
        long[][] packedBlocks;
        long[][] packedNullKeyBits;
        long packedNullKeyColSeen;
        byte[][] packedOverflowStrBytes;
        int[] packedOverflowStrUsed;
        int[][][] packedOverflowStrOff;
        long[][][] packedLazySumCounts;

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

        boolean aggHadNull = false;

        AggTable(int initialCap, boolean simd) {
            this(initialCap, simd, null, 0);
        }

        AggTable(int initialCap, boolean simd, int[] externalSlots, int externalSlotMask) {
            this.simd = simd;
            this.usePackedThreeInt = isThreeInt && !isScalar;
            this.capacity = Math.max(1, initialCap);
            if (!isScalar) {
                if (externalSlots != null) {
                    this.slots = externalSlots;
                    this.slotMask = externalSlotMask;
                } else {
                    int slotCap = Math.max(32, Integer.highestOneBit(capacity * 2 - 1) << 1);
                    this.slots = new int[slotCap];
                    Arrays.fill(slots, -1);
                    this.slotMask = slotCap - 1;
                }
                boolean ready = canonInitialized;
                this.canonBound = ready;
                this.totalStrBytes = new long[gCount];
                if (ready && packedSchema != null) {
                    this.pkSchema = packedSchema;
                    this.packedBlocks = new long[16][];
                    return;
                }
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
                this.keyIsNull = new boolean[gCount][];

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
            if (groupCount > 0) return;
            if (packedSchema != null) {
                this.pkSchema = packedSchema;
                this.packedBlocks = new long[16][];
                this.hashes = null;
                this.intKeys = null;
                this.longKeys = null;
                this.doubleKeys = null;
                this.boolKeys = null;
                this.strBytes = null;
                this.strOffsets = null;
                this.strLengths = null;
                this.strFirst8 = null;
                this.strLast8 = null;
                this.strBytesUsed = null;
                this.keyIsNull = null;
                this.doubleStates = null;
                this.longStates = null;
                this.countStates = null;
                this.intStates = null;
                this.boolStates = null;
                this.aggStrValues = null;
                return;
            }
            if (canonKeyDicts == null) return;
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
            int delta = newCap - capacity;
            capacity = newCap;
            if (delta > 0 && !isScalar) {
                long estPerRow = 0L;
                if (usePackedThreeInt) {
                    estPerRow += 16L;
                } else if (hashes != null) {
                    estPerRow += 8L;
                }
                for (int g = 0; g < gCount; g++) {
                    if (intKeys[g] != null) estPerRow += 4L;
                    if (longKeys[g] != null) estPerRow += 8L;
                    if (doubleKeys[g] != null) estPerRow += 8L;
                    if (boolKeys[g] != null) estPerRow += 1L;
                    if (strLengths[g] != null) estPerRow += 24L;
                }
                for (int a = 0; a < aCount; a++) {
                    if (countStates[a] != null) estPerRow += 8L;
                    if (doubleStates[a] != null) estPerRow += 8L;
                    if (longStates[a] != null) estPerRow += 8L;
                    if (intStates[a] != null) estPerRow += 4L;
                    if (boolStates[a] != null) estPerRow += 1L;
                    if (aggStrValues[a] != null) estPerRow += 8L;
                }
                if (estPerRow > 0L) {
                    approxAggBytes.addAndGet((long) delta * estPerRow);
                }
            }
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

        boolean needsRehash() {
            return (groupCount + 1) * 8 >= (slotMask + 1) * 5;
        }

        void rehash(int newSlotCap) {
            int[] newSlots = new int[newSlotCap];
            Arrays.fill(newSlots, -1);
            int mask = newSlotCap - 1;
            if (packedBlocks != null) {
                int rw = pkSchema.rowWords;
                for (int g = 0; g < groupCount; g++) {
                    int s = ((int) packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw]) & mask;
                    while (newSlots[s] != -1) s = (s + 1) & mask;
                    newSlots[s] = g;
                }
            } else if (usePackedThreeInt) {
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
            int oldSlotsLen = slots != null ? slots.length : 0;
            slots = newSlots;
            slotMask = mask;
            if (newSlotCap > oldSlotsLen) {
                approxAggBytes.addAndGet((long) (newSlotCap - oldSlotsLen) * 4L);
            }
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
            if (packedBlocks != null) {
                sinkPackedChunk(chunk, n);
                return;
            }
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

        private void applyOneStrInlineAggGen(int a, byte kind, boolean isConstNull, long cLong, double cDbl,
                                             int gid, long rawBits) {
            switch (kind) {
                case OS_AGG_COUNT_STAR -> countStates[a][gid]++;
                case OS_AGG_COUNT -> {
                    if (aggArgCols[a] >= 0 || !isConstNull) countStates[a][gid]++;
                }
                case OS_AGG_SUM_AVG_DBL -> {
                    if (aggArgCols[a] < 0) {
                        if (isConstNull) break;
                        doubleStates[a][gid] += cDbl;
                        if (countStates[a] != null) countStates[a][gid]++;
                        break;
                    }
                    DataType ct = inputTypes[aggArgCols[a]];
                    double add = (ct == DataType.DOUBLE) ? Double.longBitsToDouble(rawBits)
                            : (ct == DataType.BIGINT ? rawBits : (int) rawBits);
                    doubleStates[a][gid] += add;
                    if (countStates[a] != null) countStates[a][gid]++;
                }
                case OS_AGG_SUM_AVG_LONG -> {
                    if (aggArgCols[a] < 0) {
                        if (isConstNull) break;
                        longStates[a][gid] += cLong;
                        if (countStates[a] != null) countStates[a][gid]++;
                        break;
                    }
                    DataType ct = inputTypes[aggArgCols[a]];
                    longStates[a][gid] += (ct == DataType.BIGINT) ? rawBits : (int) rawBits;
                    if (countStates[a] != null) countStates[a][gid]++;
                }
                case OS_AGG_MIN, OS_AGG_MAX -> {
                    boolean isMin = (kind == OS_AGG_MIN);
                    if (aggArgCols[a] < 0) {
                        if (isConstNull) break;
                        long[] cs = countStates[a];
                        boolean first = (cs[gid] == 0L);
                        cs[gid] = 1L;
                        if (doubleStates[a] != null) {
                            if (first || (isMin ? cDbl < doubleStates[a][gid] : cDbl > doubleStates[a][gid])) doubleStates[a][gid] = cDbl;
                        } else if (longStates[a] != null) {
                            if (first || (isMin ? cLong < longStates[a][gid] : cLong > longStates[a][gid])) longStates[a][gid] = cLong;
                        } else {
                            int cv = (int) cLong;
                            if (first || (isMin ? cv < intStates[a][gid] : cv > intStates[a][gid])) intStates[a][gid] = cv;
                        }
                        break;
                    }
                    long[] cs = countStates[a];
                    boolean first = (cs[gid] == 0L);
                    cs[gid] = 1L;
                    if (doubleStates[a] != null) {
                        double x = Double.longBitsToDouble(rawBits);
                        if (first || (isMin ? x < doubleStates[a][gid] : x > doubleStates[a][gid])) doubleStates[a][gid] = x;
                    } else if (longStates[a] != null) {
                        long x = rawBits;
                        if (first || (isMin ? x < longStates[a][gid] : x > longStates[a][gid])) longStates[a][gid] = x;
                    } else {
                        int x = (int) rawBits;
                        if (first || (isMin ? x < intStates[a][gid] : x > intStates[a][gid])) intStates[a][gid] = x;
                    }
                }
            }
        }

        void sinkOneStrInlineDirect(long[] ring, int n) {
            sinkOneStrInlineSliceDirect(ring, 0, n);
        }

        void sinkOneStrInlineSliceDirect(long[] ring, int baseWordOff, int n) {
            int[] sl = slots;
            int sm = slotMask;
            int[] sl0 = strLengths[0];
            long[] sf0 = strFirst8[0];
            long[] slast0 = strLast8[0];
            long[] hs = hashes;
            boolean hasNull = (keyIsNull[0] != null);

            if (osMode == OS_MODE_G3) {
                long[] ls0 = longStates[0];
                long[] cs0 = countStates[0];
                double[] ds1 = doubleStates[1];
                long[] cs1 = countStates[1];
                boolean hasCs0 = (cs0 != null);
                int end = baseWordOff + (n << 2);
                if (!hasCs0) {
                    for (int ro = baseWordOff; ro < end; ro += 4) {
                        long f8 = ring[ro];
                        long l8 = ring[ro + 1];
                        long packed = ring[ro + 2];
                        int len = ((int) packed >>> 25) & 0x7F;
                        long v0 = (int) (packed >>> 32);
                        double v1 = Double.longBitsToDouble(ring[ro + 3]);
                        int s = (sm <= 0x01FFFFFF) ? (((int) packed) & sm) : (((int) StringColumnVector.hashInline16(f8, l8, len)) & sm);
                        int found = -1;
                        while (true) {
                            int gid = sl[s];
                            if (gid == -1) break;
                            if (sf0[gid] == f8 && slast0[gid] == l8 && sl0[gid] == len && (!hasNull || !keyIsNull[0][gid])) {
                                found = gid;
                                break;
                            }
                            s = (s + 1) & sm;
                        }
                        if (found == -1) {
                            long h = StringColumnVector.hashInline16(f8, l8, len);
                            if (needsRehash()) {
                                rehash((slotMask + 1) * 2);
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
                                hs = hashes;
                                ls0 = longStates[0];
                                ds1 = doubleStates[1];
                                cs1 = countStates[1];
                            }
                            sl[s] = found;
                            hs[found] = h;
                            storeStringKeyInlineOnly(0, found, len, f8, l8);
                            ls0[found] = v0;
                            ds1[found] = v1;
                            cs1[found] = 1L;
                        } else {
                            ls0[found] += v0;
                            ds1[found] += v1;
                            cs1[found]++;
                        }
                    }
                } else {
                    for (int ro = baseWordOff; ro < end; ro += 4) {
                        long f8 = ring[ro];
                        long l8 = ring[ro + 1];
                        long packed = ring[ro + 2];
                        int len = ((int) packed >>> 25) & 0x7F;
                        long v0 = (int) (packed >>> 32);
                        double v1 = Double.longBitsToDouble(ring[ro + 3]);
                        int s = (sm <= 0x01FFFFFF) ? (((int) packed) & sm) : (((int) StringColumnVector.hashInline16(f8, l8, len)) & sm);
                        int found = -1;
                        while (true) {
                            int gid = sl[s];
                            if (gid == -1) break;
                            if (sf0[gid] == f8 && slast0[gid] == l8 && sl0[gid] == len && (!hasNull || !keyIsNull[0][gid])) {
                                found = gid;
                                break;
                            }
                            s = (s + 1) & sm;
                        }
                        if (found == -1) {
                            long h = StringColumnVector.hashInline16(f8, l8, len);
                            if (needsRehash()) {
                                rehash((slotMask + 1) * 2);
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
                                hs = hashes;
                                ls0 = longStates[0];
                                cs0 = countStates[0];
                                ds1 = doubleStates[1];
                                cs1 = countStates[1];
                            }
                            sl[s] = found;
                            hs[found] = h;
                            storeStringKeyInlineOnly(0, found, len, f8, l8);
                            ls0[found] = v0;
                            cs0[found] = 1L;
                            ds1[found] = v1;
                            cs1[found] = 1L;
                        } else {
                            ls0[found] += v0;
                            cs0[found]++;
                            ds1[found] += v1;
                            cs1[found]++;
                        }
                    }
                }
                return;
            }

            if (osMode == OS_MODE_G7) {
                int[] is0 = intStates[0];
                int[] is1 = intStates[1];
                long[] cs0 = countStates[0];
                long[] cs1 = countStates[1];
                boolean anyAggNull = this.aggHadNull;
                int end = baseWordOff + (n << 2);
                for (int ro = baseWordOff; ro < end; ro += 4) {
                    long f8 = ring[ro];
                    long l8 = ring[ro + 1];
                    long hLen = ring[ro + 2];
                    int len = (int) hLen;
                    long packed = ring[ro + 3];
                    int v0 = (int) (packed >>> 32);
                    int v1 = (int) packed;
                    int s = ((int) (hLen >>> 32)) & sm;
                    int found = -1;
                    while (true) {
                        int gid = sl[s];
                        if (gid == -1) break;
                        if (sf0[gid] == f8 && slast0[gid] == l8 && sl0[gid] == len && (!hasNull || !keyIsNull[0][gid])) {
                            found = gid;
                            break;
                        }
                        s = (s + 1) & sm;
                    }
                    if (found == -1) {
                        long h = StringColumnVector.hashInline16(f8, l8, len);
                        if (needsRehash()) {
                            rehash((slotMask + 1) * 2);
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
                            hs = hashes;
                            is0 = intStates[0];
                            is1 = intStates[1];
                            cs0 = countStates[0];
                            cs1 = countStates[1];
                        }
                        sl[s] = found;
                        hs[found] = h;
                        storeStringKeyInlineOnly(0, found, len, f8, l8);
                        is0[found] = v0;
                        cs0[found] = 1L;
                        is1[found] = v1;
                        cs1[found] = 1L;
                    } else if (!anyAggNull) {
                        if (v0 > is0[found]) is0[found] = v0;
                        if (v1 < is1[found]) is1[found] = v1;
                    } else {
                        if (cs0[found] == 0L || v0 > is0[found]) is0[found] = v0;
                        cs0[found] = 1L;
                        if (cs1[found] == 0L || v1 < is1[found]) is1[found] = v1;
                        cs1[found] = 1L;
                    }
                }
                return;
            }

            int end = baseWordOff + n * 6;
            for (int ro = baseWordOff; ro < end; ro += 6) {
                long f8 = ring[ro];
                long l8 = ring[ro + 1];
                long h = ring[ro + 2];
                int len = (int) ring[ro + 3];
                int s = ((int) h) & sm;
                int found = -1;
                while (true) {
                    int gid = sl[s];
                    if (gid == -1) break;
                    if (hs[gid] == h && (!hasNull || !keyIsNull[0][gid])
                            && sl0[gid] == len && sf0[gid] == f8 && slast0[gid] == l8) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & sm;
                }
                if (found == -1) {
                    if (needsRehash()) {
                        rehash((slotMask + 1) * 2);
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
                        hs = hashes;
                    }
                    sl[s] = found;
                    hs[found] = h;
                    storeStringKeyInlineOnly(0, found, len, f8, l8);
                    if (hasMinMax) initAggRow(found);
                }
                if (aCount >= 1) {
                    applyOneStrInlineAggGen(0, osAggKind0, osConstNull0, osConstLong0, osConstDbl0, found, ring[ro + 4]);
                    if (aCount == 2) {
                        applyOneStrInlineAggGen(1, osAggKind1, osConstNull1, osConstLong1, osConstDbl1, found, ring[ro + 5]);
                    }
                }
            }
        }

        void sinkPackedRingDirect(long[] ring, int n) {
            sinkPackedRingSliceDirect(ring, 0, n);
        }

        void sinkPackedRingSliceDirect(long[] ring, int baseWordOff, int n) {
            PackedSchema ps = pkSchema;
            int rw = ps.rowWords;
            int kw = ps.keyWords;
            int[] sl = slots;
            int sm = slotMask;
            boolean hasNull = (packedNullKeyBits != null);
            boolean lazyAny = (packedLazySumCounts != null);

            // Specialized single-cache-line (8-long = 64B) fast path for H2O_G10-like (SUM(double), COUNT(*))
            if (ps.isH2oG10Like && !hasNull && !lazyAny && aCount == 2 && ps.numNonCanonStr <= 1
                    && ps.aggIsSum[0] && ps.aggIsDouble[0] && ps.aggIsCount[1]) {
                int lenKeyG = -1;
                for (int g = 0; g < gCount; g++) {
                    if (!ps.isCanonStr[g] && groupTypes[g] == DataType.VARCHAR) { lenKeyG = g; break; }
                }
                for (int i = 0, ro = baseWordOff; i < n; i++, ro += 8) {
                    long k0 = ring[ro];
                    long k1 = ring[ro + 1];
                    long k2 = ring[ro + 2];
                    long k3 = ring[ro + 3];
                    long k4 = ring[ro + 4];
                    long k5 = ring[ro + 5];
                    long v6 = ring[ro + 6];
                    int s = ((int) k0) & sm;
                    int found = -1;
                    while (true) {
                        int gid = sl[s];
                        if (gid == -1) break;
                        long[] blk = packedBlocks[gid >>> PackedSchema.BLK_SHIFT];
                        int off = (gid & PackedSchema.BLK_MASK) << 3;
                        if (blk[off] == k0 && blk[off + 1] == k1 && blk[off + 2] == k2
                                && blk[off + 3] == k3 && blk[off + 4] == k4 && blk[off + 5] == k5) {
                            found = gid;
                            break;
                        }
                        s = (s + 1) & sm;
                    }
                    if (found == -1) {
                        if (needsRehash()) {
                            rehash((slotMask + 1) * 2);
                            sl = slots;
                            sm = slotMask;
                            s = ((int) k0) & sm;
                            while (sl[s] != -1) s = (s + 1) & sm;
                        }
                        found = groupCount++;
                        int bi = found >>> PackedSchema.BLK_SHIFT;
                        int ri = found & PackedSchema.BLK_MASK;
                        long[] blk = (ri == 0) ? ensurePackedBlock(bi) : packedBlocks[bi];
                        int off = ri << 3;
                        sl[s] = found;
                        blk[off] = k0;
                        blk[off + 1] = k1;
                        blk[off + 2] = k2;
                        blk[off + 3] = k3;
                        blk[off + 4] = k4;
                        blk[off + 5] = k5;
                        blk[off + 6] = v6;
                        blk[off + 7] = 1L;
                        if (lenKeyG >= 0) {
                            totalStrBytes[lenKeyG] += (int) (ring[ro + ps.keyIntWord[lenKeyG]] >>> ps.keyIntShift[lenKeyG]);
                        }
                    } else {
                        long[] blk = packedBlocks[found >>> PackedSchema.BLK_SHIFT];
                        int off = (found & PackedSchema.BLK_MASK) << 3;
                        blk[off + 6] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[off + 6]) + Double.longBitsToDouble(v6));
                        blk[off + 7]++;
                    }
                }
                return;
            }

            for (int i = 0, ro = baseWordOff; i < n; i++, ro += rw) {
                long h = ring[ro];
                int s = ((int) h) & sm;
                int found = -1;
                while (true) {
                    int gid = sl[s];
                    if (gid == -1) break;
                    long[] blk = packedBlocks[gid >>> PackedSchema.BLK_SHIFT];
                    int off = (gid & PackedSchema.BLK_MASK) * rw;
                    boolean eq = (blk[off] == h);
                    if (eq && hasNull) {
                        int gbi = gid >>> PackedSchema.BLK_SHIFT;
                        if (gbi < packedNullKeyBits.length && packedNullKeyBits[gbi] != null
                                && packedNullKeyBits[gbi][gid & PackedSchema.BLK_MASK] != 0L) {
                            eq = false;
                        }
                    }
                    if (eq) {
                        for (int k = 1; k < kw; k++) {
                            if (blk[off + k] != ring[ro + k]) { eq = false; break; }
                        }
                    }
                    if (eq) { found = gid; break; }
                    s = (s + 1) & sm;
                }
                if (found == -1) {
                    if (needsRehash()) {
                        rehash((slotMask + 1) * 2);
                        sl = slots;
                        sm = slotMask;
                        s = ((int) h) & sm;
                        while (sl[s] != -1) s = (s + 1) & sm;
                    }
                    found = groupCount++;
                    int bi = found >>> PackedSchema.BLK_SHIFT;
                    int ri = found & PackedSchema.BLK_MASK;
                    long[] blk = (ri == 0) ? ensurePackedBlock(bi) : packedBlocks[bi];
                    int off = ri * rw;
                    sl[s] = found;
                    System.arraycopy(ring, ro, blk, off, kw);
                    if (ps.numNonCanonStr > 0) {
                        for (int g = 0; g < gCount; g++) {
                            if (!ps.isCanonStr[g] && groupTypes[g] == DataType.VARCHAR) {
                                totalStrBytes[g] += (int) (ring[ro + ps.keyIntWord[g]] >>> ps.keyIntShift[g]);
                            }
                        }
                    }
                    for (int a = 0; a < aCount; a++) {
                        int ao = ps.aggWordOff[a];
                        if (ps.aggIsCount[a]) {
                            blk[off + ao] = 1L;
                        } else if (ps.aggIsAvg[a]) {
                            blk[off + ao] = ring[ro + ao];
                            blk[off + ao + 1] = 1L;
                        } else {
                            blk[off + ao] = ring[ro + ao];
                            if (lazyAny && packedLazySumCounts[a] != null) incPackedSumCount(a, found, 1L);
                        }
                    }
                } else {
                    long[] blk = packedBlocks[found >>> PackedSchema.BLK_SHIFT];
                    int off = (found & PackedSchema.BLK_MASK) * rw;
                    for (int a = 0; a < aCount; a++) {
                        int ao = ps.aggWordOff[a];
                        if (ps.aggIsCount[a]) {
                            blk[off + ao]++;
                        } else if (ps.aggIsAvg[a]) {
                            blk[off + ao] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[off + ao]) + Double.longBitsToDouble(ring[ro + ao]));
                            blk[off + ao + 1]++;
                        } else if (ps.aggIsDouble[a]) {
                            blk[off + ao] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[off + ao]) + Double.longBitsToDouble(ring[ro + ao]));
                            if (lazyAny && packedLazySumCounts[a] != null) incPackedSumCount(a, found, 1L);
                        } else {
                            blk[off + ao] += ring[ro + ao];
                            if (lazyAny && packedLazySumCounts[a] != null) incPackedSumCount(a, found, 1L);
                        }
                    }
                }
            }
        }

        private void sinkPackedChunk(DataChunk chunk, int n) {
            PackedSchema ps = pkSchema;
            int rw = ps.rowWords;
            int kw = ps.keyWords;
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[][] canonByInputCol = null;
            if (hasCanonKeyDicts) {
                if (lastSharedDict == null) {
                    lastSharedDict = new byte[gCount][][];
                    sharedCodeMap = new int[gCount][];
                    canonScratch = new int[inputTypes.length][];
                }
                canonByInputCol = resolveCanonCodesForChunk(chunk, n, idx, lastSharedDict, sharedCodeMap, canonScratch);
            }
            for (int a = 0; a < aCount; a++) {
                if (ps.aggIsSum[a] && aggArgCols[a] >= 0 && !chunk.vectors[aggArgCols[a]].validity.allValid) {
                    ensurePackedSumCounts(a);
                }
            }
            long[] preHashes = computeGeneralChunkHashesWithCanon(chunk, n, idx, canonByInputCol);
            boolean chunkHasNullKeys = false;
            for (int g = 0; g < gCount; g++) {
                if (!chunk.vectors[groupKeyCols[g]].validity.allValid) { chunkHasNullKeys = true; break; }
            }
            boolean anyNullKeys = chunkHasNullKeys || (packedNullKeyBits != null);
            long[] rowKey = new long[kw];
            ensureGids(n);
            int[] gids = gidsScratch;
            int[] sl = slots;
            int sm = slotMask;

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                long h = preHashes[i];
                Arrays.fill(rowKey, 0L);
                rowKey[0] = h;
                long nullMask = 0L;
                for (int g = 0; g < gCount; g++) {
                    int col = groupKeyCols[g];
                    ColumnVector v = chunk.vectors[col];
                    if (chunkHasNullKeys && !v.validity.allValid && !v.validity.isValid(r)) {
                        nullMask |= (1L << g);
                        continue;
                    }
                    if (ps.isCanonStr[g]) {
                        packedSetInt(rowKey, 0, g, canonByInputCol[col][r]);
                        continue;
                    }
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> packedSetInt(rowKey, 0, g, ((IntColumnVector) v).data[r]);
                        case BOOLEAN -> packedSetInt(rowKey, 0, g, ((BooleanColumnVector) v).data[r]);
                        case BIGINT -> rowKey[ps.keyLongWord[g]] = ((LongColumnVector) v).data[r];
                        case DOUBLE -> {
                            double d = ((DoubleColumnVector) v).data[r];
                            rowKey[ps.keyLongWord[g]] = Double.doubleToRawLongBits(d == 0.0 ? 0.0 : d);
                        }
                        case VARCHAR -> {
                            StringColumnVector sv = (StringColumnVector) v;
                            byte[] b = sv.getBytesRef(r);
                            int o = sv.getOffset(r);
                            int l = sv.getLength(r);
                            packedSetInt(rowKey, 0, g, l);
                            int lw = ps.keyLongWord[g];
                            rowKey[lw] = loadFirst8(b, o, l);
                            rowKey[lw + 1] = loadLast8(b, o, l);
                        }
                    }
                }
                int s = ((int) h) & sm;
                int found = -1;
                while (true) {
                    int gid = sl[s];
                    if (gid == -1) break;
                    long[] blk = packedBlocks[gid >>> PackedSchema.BLK_SHIFT];
                    int off = (gid & PackedSchema.BLK_MASK) * rw;
                    boolean eq = (blk[off] == h);
                    if (eq) {
                        if (anyNullKeys) {
                            long gn = (packedNullKeyBits != null && (gid >>> PackedSchema.BLK_SHIFT) < packedNullKeyBits.length && packedNullKeyBits[gid >>> PackedSchema.BLK_SHIFT] != null)
                                    ? packedNullKeyBits[gid >>> PackedSchema.BLK_SHIFT][gid & PackedSchema.BLK_MASK] : 0L;
                            if (gn != nullMask) eq = false;
                        }
                        if (eq) {
                            for (int k = 1; k < kw; k++) {
                                if (blk[off + k] != rowKey[k]) { eq = false; break; }
                            }
                        }
                        if (eq && ps.numNonCanonStr > 0) {
                            for (int g = 0; g < gCount; g++) {
                                if (ps.isCanonStr[g] || groupTypes[g] != DataType.VARCHAR) continue;
                                if ((nullMask & (1L << g)) != 0L) continue;
                                StringColumnVector sv = (StringColumnVector) chunk.vectors[groupKeyCols[g]];
                                int l = sv.getLength(r);
                                if (l > 16) {
                                    int gOff = getPackedOverflowOff(g, gid);
                                    byte[] b = sv.getBytesRef(r);
                                    int o = sv.getOffset(r);
                                    if (!Arrays.equals(packedOverflowStrBytes[g], gOff + 8, gOff + l - 8,
                                            b, o + 8, o + l - 8)) {
                                        eq = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (eq) { found = gid; break; }
                    }
                    s = (s + 1) & sm;
                }
                if (found == -1) {
                    if (needsRehash()) {
                        rehash((slotMask + 1) * 2);
                        sl = slots;
                        sm = slotMask;
                        s = ((int) h) & sm;
                        while (sl[s] != -1) s = (s + 1) & sm;
                    }
                    found = groupCount++;
                    int bi = found >>> PackedSchema.BLK_SHIFT;
                    int ri = found & PackedSchema.BLK_MASK;
                    long[] blk = (ri == 0) ? ensurePackedBlock(bi) : packedBlocks[bi];
                    int off = ri * rw;
                    sl[s] = found;
                    System.arraycopy(rowKey, 0, blk, off, kw);
                    for (int w = kw; w < rw; w++) blk[off + w] = 0L;
                    if (nullMask != 0L) {
                        for (int g = 0; g < gCount; g++) {
                            if ((nullMask & (1L << g)) != 0L) markPackedKeyNull(g, found);
                        }
                        anyNullKeys = true;
                    }
                    if (ps.numNonCanonStr > 0) {
                        for (int g = 0; g < gCount; g++) {
                            if (ps.isCanonStr[g] || groupTypes[g] != DataType.VARCHAR) continue;
                            if ((nullMask & (1L << g)) != 0L) continue;
                            StringColumnVector sv = (StringColumnVector) chunk.vectors[groupKeyCols[g]];
                            int l = sv.getLength(r);
                            totalStrBytes[g] += l;
                            if (l > 16) {
                                storePackedOverflowStr(g, found, sv.getBytesRef(r), sv.getOffset(r), l);
                            }
                        }
                    }
                }
                gids[i] = found;
            }
            for (int a = 0; a < aCount; a++) {
                int ao = ps.aggWordOff[a];
                int col = aggArgCols[a];
                BoundExpr.AggSpec spec = aggs.get(a);
                if (ps.aggIsCount[a]) {
                    if (spec.func() == BoundExpr.AggSpec.AggFunc.COUNT_STAR) {
                        for (int i = 0; i < n; i++) {
                            int g = gids[i];
                            packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao]++;
                        }
                    } else if (col >= 0) {
                        ColumnVector v = chunk.vectors[col];
                        boolean allValid = v.validity.allValid;
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!allValid && !v.validity.isValid(r)) continue;
                            int g = gids[i];
                            packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao]++;
                        }
                    } else if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                        for (int i = 0; i < n; i++) {
                            int g = gids[i];
                            packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao]++;
                        }
                    }
                } else if (ps.aggIsAvg[a]) {
                    if (col < 0) {
                        if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                            double cv = c.asDouble();
                            for (int i = 0; i < n; i++) {
                                int g = gids[i];
                                long[] blk = packedBlocks[g >>> PackedSchema.BLK_SHIFT];
                                int ro = (g & PackedSchema.BLK_MASK) * rw + ao;
                                blk[ro] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[ro]) + cv);
                                blk[ro + 1]++;
                            }
                        }
                    } else {
                        ColumnVector v = chunk.vectors[col];
                        boolean allValid = v.validity.allValid;
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!allValid && !v.validity.isValid(r)) continue;
                            double val = readAsDouble(v, r);
                            int g = gids[i];
                            long[] blk = packedBlocks[g >>> PackedSchema.BLK_SHIFT];
                            int ro = (g & PackedSchema.BLK_MASK) * rw + ao;
                            blk[ro] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[ro]) + val);
                            blk[ro + 1]++;
                        }
                    }
                } else if (ps.aggIsDouble[a]) {
                    boolean lazy = packedLazySumCounts != null && packedLazySumCounts[a] != null;
                    if (col < 0) {
                        if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                            double cv = c.asDouble();
                            for (int i = 0; i < n; i++) {
                                int g = gids[i];
                                long[] blk = packedBlocks[g >>> PackedSchema.BLK_SHIFT];
                                int ro = (g & PackedSchema.BLK_MASK) * rw + ao;
                                blk[ro] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[ro]) + cv);
                                if (lazy) incPackedSumCount(a, g, 1L);
                            }
                        }
                    } else {
                        ColumnVector v = chunk.vectors[col];
                        boolean allValid = v.validity.allValid;
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!allValid && !v.validity.isValid(r)) continue;
                            double val = readAsDouble(v, r);
                            int g = gids[i];
                            long[] blk = packedBlocks[g >>> PackedSchema.BLK_SHIFT];
                            int ro = (g & PackedSchema.BLK_MASK) * rw + ao;
                            blk[ro] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[ro]) + val);
                            if (lazy) incPackedSumCount(a, g, 1L);
                        }
                    }
                } else {
                    boolean lazy = packedLazySumCounts != null && packedLazySumCounts[a] != null;
                    if (col < 0) {
                        if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                            long cv = c.asLong();
                            for (int i = 0; i < n; i++) {
                                int g = gids[i];
                                packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao] += cv;
                                if (lazy) incPackedSumCount(a, g, 1L);
                            }
                        }
                    } else {
                        ColumnVector v = chunk.vectors[col];
                        boolean allValid = v.validity.allValid;
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!allValid && !v.validity.isValid(r)) continue;
                            long val = readAsLong(v, r);
                            int g = gids[i];
                            packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao] += val;
                            if (lazy) incPackedSumCount(a, g, 1L);
                        }
                    }
                }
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

        void sinkOneIntDirect(int[] k0s, int[] hs, double[] vs, int[] rc, int len) {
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
            if (isSumDoubleAndCountStar) {
                double[] ds = doubleStates[oiSumIdx];
                long[] cs = countStates[oiCntIdx];
                long[] scs = countStates[oiSumIdx];
                for (int i = 0; i < len; i++) {
                    int k0 = k0s[i], h = hs[i];
                    long c = rc != null ? rc[i] : 1L;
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
                            ds = doubleStates[oiSumIdx];
                            cs = countStates[oiCntIdx];
                            scs = countStates[oiSumIdx];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        ds[found] = vs[i];
                        cs[found] = c;
                        if (scs != null) scs[found] = c;
                        continue;
                    }
                    ds[found] += vs[i];
                    cs[found] += c;
                    if (scs != null) scs[found] += c;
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

        void sinkIntLongRingSliceDirect(long[] buf, int off, int rows) {
            int[] ik0 = intKeys[0];
            long[] lk1 = longKeys[1];
            boolean[] n0 = keyIsNull[0];
            boolean[] n1 = keyIsNull[1];
            int[] sl = slots;
            int sm = slotMask;
            int end = off + (rows << 1);
            if (n0 == null && n1 == null) {
                for (int idx = off; idx < end; idx += 2) {
                    int k0 = (int) buf[idx];
                    long k1 = buf[idx + 1];
                    long h = hashIntLong(k0, k1);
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
                for (int idx = off; idx < end; idx += 2) {
                    int k0 = (int) buf[idx];
                    long k1 = buf[idx + 1];
                    long h = hashIntLong(k0, k1);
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
                    long f8 = loadFirst8(bytes, off, len);
                    long l8 = loadLast8(bytes, off, len);
                    long h = len <= 16 ? StringColumnVector.hashInline16(f8, l8, len) : StringColumnVector.hashBytes(bytes, off, len);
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
                        if (needsRehash()) {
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
                    long f8 = loadFirst8(bytes, off, len);
                    long l8 = loadLast8(bytes, off, len);
                    long h = len <= 16 ? StringColumnVector.hashInline16(f8, l8, len) : StringColumnVector.hashBytes(bytes, off, len);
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
                        if (needsRehash()) {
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
            int[] sl = slots;
            int sm = slotMask;
            long[] hs = hashes;
            int[] sl0 = strLengths[0];
            long[] sf0 = strFirst8[0];
            long[] slast0 = strLast8[0];
            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int off = offs[r];
                int len = lens[r];
                long f8, l8, h;
                if (len <= 16) {
                    if (len >= 8) {
                        f8 = (long) LONG_LE.get(bytes, off);
                        l8 = len > 8 ? (long) LONG_LE.get(bytes, off + len - 8) : 0L;
                    } else {
                        f8 = loadFirst8(bytes, off, len);
                        l8 = 0L;
                    }
                    h = StringColumnVector.hashInline16(f8, l8, len);
                } else {
                    f8 = loadFirst8(bytes, off, len);
                    l8 = loadLast8(bytes, off, len);
                    h = StringColumnVector.hashBytes(bytes, off, len);
                }
                int s = ((int) h) & sm;
                int found = -1;
                while (true) {
                    int gid = sl[s];
                    if (gid == -1) break;
                    if (hs[gid] == h && sl0[gid] == len && sf0[gid] == f8
                            && (len <= 8 || (slast0[gid] == l8
                            && (len <= 16 || Arrays.equals(strBytes[0], strOffsets[0][gid] + 8, strOffsets[0][gid] + len - 8, bytes, off + 8, off + len - 8))))) {
                        found = gid;
                        break;
                    }
                    s = (s + 1) & sm;
                }
                if (found == -1) {
                    if (needsRehash()) {
                        rehash(sl.length * 2);
                        sl = slots;
                        sm = slotMask;
                        s = ((int) h) & sm;
                        while (sl[s] != -1) s = (s + 1) & sm;
                    }
                    found = groupCount++;
                    if (groupCount > capacity) {
                        ensureGroupCount(groupCount);
                        hs = hashes;
                        sl0 = strLengths[0];
                        sf0 = strFirst8[0];
                        slast0 = strLast8[0];
                    }
                    sl[s] = found;
                    hs[found] = h;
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
            if (packedBlocks != null) {
                sinkPackedBufferDirect(pb, preHashes, total);
                return;
            }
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

        private void sinkPackedBufferDirect(ColumnarBuffer pb, long[] preHashes, int n) {
            PackedSchema ps = pkSchema;
            int rw = ps.rowWords;
            int kw = ps.keyWords;
            for (int a = 0; a < aCount; a++) {
                if (ps.aggIsSum[a] && aggArgCols[a] >= 0 && pb.nullBits[aggArgCols[a]] != null) {
                    ensurePackedSumCounts(a);
                }
            }
            boolean bufHasNullKeys = false;
            for (int g = 0; g < gCount; g++) {
                if (pb.nullBits[groupKeyCols[g]] != null) { bufHasNullKeys = true; break; }
            }
            boolean anyNullKeys = bufHasNullKeys || (packedNullKeyBits != null);
            long[] rowKey = new long[kw];
            ensureGids(n);
            int[] gids = gidsScratch;
            int[] sl = slots;
            int sm = slotMask;

            for (int i = 0; i < n; i++) {
                long h = preHashes[i];
                Arrays.fill(rowKey, 0L);
                rowKey[0] = h;
                long nullMask = 0L;
                for (int g = 0; g < gCount; g++) {
                    int col = groupKeyCols[g];
                    if (bufHasNullKeys && !pb.isValid(col, i)) {
                        nullMask |= (1L << g);
                        continue;
                    }
                    if (ps.isCanonStr[g]) {
                        packedSetInt(rowKey, 0, g, pb.intCols[col][i]);
                        continue;
                    }
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> packedSetInt(rowKey, 0, g, pb.intCols[col][i]);
                        case BOOLEAN -> packedSetInt(rowKey, 0, g, pb.boolCols[col][i]);
                        case BIGINT -> rowKey[ps.keyLongWord[g]] = pb.longCols[col][i];
                        case DOUBLE -> {
                            double d = pb.doubleCols[col][i];
                            rowKey[ps.keyLongWord[g]] = Double.doubleToRawLongBits(d == 0.0 ? 0.0 : d);
                        }
                        case VARCHAR -> {
                            byte[] b = pb.strBytes[col];
                            int o = pb.strOffsets[col][i];
                            int l = pb.strLengths[col][i];
                            packedSetInt(rowKey, 0, g, l);
                            int lw = ps.keyLongWord[g];
                            rowKey[lw] = loadFirst8(b, o, l);
                            rowKey[lw + 1] = loadLast8(b, o, l);
                        }
                    }
                }
                int s = ((int) h) & sm;
                int found = -1;
                while (true) {
                    int gid = sl[s];
                    if (gid == -1) break;
                    long[] blk = packedBlocks[gid >>> PackedSchema.BLK_SHIFT];
                    int off = (gid & PackedSchema.BLK_MASK) * rw;
                    boolean eq = (blk[off] == h);
                    if (eq) {
                        if (anyNullKeys) {
                            long gn = (packedNullKeyBits != null && (gid >>> PackedSchema.BLK_SHIFT) < packedNullKeyBits.length && packedNullKeyBits[gid >>> PackedSchema.BLK_SHIFT] != null)
                                    ? packedNullKeyBits[gid >>> PackedSchema.BLK_SHIFT][gid & PackedSchema.BLK_MASK] : 0L;
                            if (gn != nullMask) eq = false;
                        }
                        if (eq) {
                            for (int k = 1; k < kw; k++) {
                                if (blk[off + k] != rowKey[k]) { eq = false; break; }
                            }
                        }
                        if (eq && ps.numNonCanonStr > 0) {
                            for (int g = 0; g < gCount; g++) {
                                if (ps.isCanonStr[g] || groupTypes[g] != DataType.VARCHAR) continue;
                                if ((nullMask & (1L << g)) != 0L) continue;
                                int col = groupKeyCols[g];
                                int l = pb.strLengths[col][i];
                                if (l > 16) {
                                    int gOff = getPackedOverflowOff(g, gid);
                                    int o = pb.strOffsets[col][i];
                                    if (!Arrays.equals(packedOverflowStrBytes[g], gOff + 8, gOff + l - 8,
                                            pb.strBytes[col], o + 8, o + l - 8)) {
                                        eq = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (eq) {
                            found = gid;
                            break;
                        }
                    }
                    s = (s + 1) & sm;
                }
                if (found == -1) {
                    if (needsRehash()) {
                        rehash((slotMask + 1) * 2);
                        sl = slots;
                        sm = slotMask;
                        s = ((int) h) & sm;
                        while (sl[s] != -1) s = (s + 1) & sm;
                    }
                    found = groupCount++;
                    int bi = found >>> PackedSchema.BLK_SHIFT;
                    int ri = found & PackedSchema.BLK_MASK;
                    long[] blk = (ri == 0) ? ensurePackedBlock(bi) : packedBlocks[bi];
                    int off = ri * rw;
                    sl[s] = found;
                    System.arraycopy(rowKey, 0, blk, off, kw);
                    for (int w = kw; w < rw; w++) blk[off + w] = 0L;
                    if (nullMask != 0L) {
                        for (int g = 0; g < gCount; g++) {
                            if ((nullMask & (1L << g)) != 0L) markPackedKeyNull(g, found);
                        }
                        anyNullKeys = true;
                    }
                    if (ps.numNonCanonStr > 0) {
                        for (int g = 0; g < gCount; g++) {
                            if (ps.isCanonStr[g] || groupTypes[g] != DataType.VARCHAR) continue;
                            if ((nullMask & (1L << g)) != 0L) continue;
                            int col = groupKeyCols[g];
                            int l = pb.strLengths[col][i];
                            totalStrBytes[g] += l;
                            if (l > 16) {
                                storePackedOverflowStr(g, found, pb.strBytes[col], pb.strOffsets[col][i], l);
                            }
                        }
                    }
                }
                gids[i] = found;
            }
            accumulatePackedBufferBatch(pb, n, gids);
        }

        private void accumulatePackedBufferBatch(ColumnarBuffer pb, int n, int[] gids) {
            PackedSchema ps = pkSchema;
            int rw = ps.rowWords;
            for (int a = 0; a < aCount; a++) {
                int ao = ps.aggWordOff[a];
                int col = aggArgCols[a];
                BoundExpr.AggSpec spec = aggs.get(a);
                if (ps.aggIsCount[a]) {
                    if (spec.func() == BoundExpr.AggSpec.AggFunc.COUNT_STAR || (col >= 0 && pb.nullBits[col] == null)) {
                        for (int i = 0; i < n; i++) {
                            int g = gids[i];
                            packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao]++;
                        }
                    } else if (col >= 0) {
                        for (int i = 0; i < n; i++) {
                            if (pb.isValid(col, i)) {
                                int g = gids[i];
                                packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao]++;
                            }
                        }
                    } else if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                        for (int i = 0; i < n; i++) {
                            int g = gids[i];
                            packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao]++;
                        }
                    }
                } else if (ps.aggIsAvg[a]) {
                    if (col < 0) {
                        if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                            double cv = c.asDouble();
                            for (int i = 0; i < n; i++) {
                                int g = gids[i];
                                long[] blk = packedBlocks[g >>> PackedSchema.BLK_SHIFT];
                                int ro = (g & PackedSchema.BLK_MASK) * rw + ao;
                                blk[ro] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[ro]) + cv);
                                blk[ro + 1]++;
                            }
                        }
                    } else {
                        boolean hasNull = pb.nullBits[col] != null;
                        DataType ct = pb.types[col];
                        for (int i = 0; i < n; i++) {
                            if (hasNull && !pb.isValid(col, i)) continue;
                            double val = (ct == DataType.DOUBLE) ? pb.doubleCols[col][i]
                                    : (ct == DataType.BIGINT ? pb.longCols[col][i] : pb.intCols[col][i]);
                            int g = gids[i];
                            long[] blk = packedBlocks[g >>> PackedSchema.BLK_SHIFT];
                            int ro = (g & PackedSchema.BLK_MASK) * rw + ao;
                            blk[ro] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[ro]) + val);
                            blk[ro + 1]++;
                        }
                    }
                } else if (ps.aggIsDouble[a]) {
                    boolean lazy = packedLazySumCounts != null && packedLazySumCounts[a] != null;
                    if (col < 0) {
                        if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                            double cv = c.asDouble();
                            for (int i = 0; i < n; i++) {
                                int g = gids[i];
                                long[] blk = packedBlocks[g >>> PackedSchema.BLK_SHIFT];
                                int ro = (g & PackedSchema.BLK_MASK) * rw + ao;
                                blk[ro] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[ro]) + cv);
                                if (lazy) incPackedSumCount(a, g, 1L);
                            }
                        }
                    } else {
                        boolean hasNull = pb.nullBits[col] != null;
                        DataType ct = pb.types[col];
                        for (int i = 0; i < n; i++) {
                            if (hasNull && !pb.isValid(col, i)) continue;
                            double val = (ct == DataType.DOUBLE) ? pb.doubleCols[col][i]
                                    : (ct == DataType.BIGINT ? pb.longCols[col][i] : pb.intCols[col][i]);
                            int g = gids[i];
                            long[] blk = packedBlocks[g >>> PackedSchema.BLK_SHIFT];
                            int ro = (g & PackedSchema.BLK_MASK) * rw + ao;
                            blk[ro] = Double.doubleToRawLongBits(Double.longBitsToDouble(blk[ro]) + val);
                            if (lazy) incPackedSumCount(a, g, 1L);
                        }
                    }
                } else {
                    boolean lazy = packedLazySumCounts != null && packedLazySumCounts[a] != null;
                    if (col < 0) {
                        if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                            long cv = c.asLong();
                            for (int i = 0; i < n; i++) {
                                int g = gids[i];
                                packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao] += cv;
                                if (lazy) incPackedSumCount(a, g, 1L);
                            }
                        }
                    } else {
                        boolean hasNull = pb.nullBits[col] != null;
                        DataType ct = pb.types[col];
                        for (int i = 0; i < n; i++) {
                            if (hasNull && !pb.isValid(col, i)) continue;
                            long val = (ct == DataType.BIGINT) ? pb.longCols[col][i] : pb.intCols[col][i];
                            int g = gids[i];
                            packedBlocks[g >>> PackedSchema.BLK_SHIFT][(g & PackedSchema.BLK_MASK) * rw + ao] += val;
                            if (lazy) incPackedSumCount(a, g, 1L);
                        }
                    }
                }
            }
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
                    if (needsRehash()) {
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
                if (!aggHadNull && hasMinMax) {
                    if (col >= 0 ? pb.nullBits[col] != null
                            : (spec.arg() instanceof BoundExpr.Const c && c.isNull())) {
                        aggHadNull = true;
                    }
                }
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
                if (!aggHadNull && hasMinMax) {
                    if (col >= 0 ? !chunk.vectors[col].validity.allValid
                            : (spec.arg() instanceof BoundExpr.Const c && c.isNull())) {
                        aggHadNull = true;
                    }
                }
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
            if (other.aggHadNull) this.aggHadNull = true;
            if (isScalar) {
                mergeAggRow(0, other, 0);
                return;
            }
            if (packedBlocks != null) {
                mergeSinglePackedGroupFrom(other, og);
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
                if (needsRehash()) {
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
            if (packedBlocks != null) {
                return materializePackedInto(buf, baseRow, writeNullsAndStrings, dictSnaps);
            }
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
            if (packedBlocks != null) {
                emitPackedChunks(chunk, next, dictSnaps);
                return;
            }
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
            if (packedBlocks != null) {
                return materializePackedIntoParallel(buf, baseRow, partIdx, parallelStrKey, strByteOffsets, dictSnaps);
            }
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
            if (packedBlocks != null) {
                materializePackedNullsAndStringsFiltered(buf, baseRow, parallelStrKey, dictSnaps);
                return;
            }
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

        // ---- Packed-block multi-key helpers ----

        private long[] ensurePackedBlock(int bi) {
            if (bi >= packedBlocks.length) {
                packedBlocks = Arrays.copyOf(packedBlocks, Math.max(bi + 1, packedBlocks.length * 2));
            }
            long[] blk = packedBlocks[bi];
            if (blk == null) {
                long words = (long) PackedSchema.BLK_SIZE * pkSchema.rowWords;
                blk = AggBlockPool.acquireLongBlock((int) words);
                packedBlocks[bi] = blk;
                approxAggBytes.addAndGet(words * 8L);
            }
            return blk;
        }

        void releasePackedBlocks() {
            long[][] blks = this.packedBlocks;
            if (blks == null) return;
            this.packedBlocks = null;
            for (int i = 0; i < blks.length; i++) {
                if (blks[i] != null) {
                    AggBlockPool.releaseLongBlock(blks[i]);
                    blks[i] = null;
                }
            }
        }

        private void markPackedKeyNull(int g, int gid) {
            int bi = gid >>> PackedSchema.BLK_SHIFT;
            int ri = gid & PackedSchema.BLK_MASK;
            if (packedNullKeyBits == null) {
                packedNullKeyBits = new long[Math.max(16, packedBlocks.length)][];
            } else if (bi >= packedNullKeyBits.length) {
                packedNullKeyBits = Arrays.copyOf(packedNullKeyBits, Math.max(bi + 1, packedNullKeyBits.length * 2));
            }
            long[] nb = packedNullKeyBits[bi];
            if (nb == null) {
                nb = new long[PackedSchema.BLK_SIZE];
                packedNullKeyBits[bi] = nb;
            }
            nb[ri] |= (1L << g);
            packedNullKeyColSeen |= (1L << g);
        }

        boolean hasPackedNullKey(int g) {
            return (packedNullKeyColSeen & (1L << g)) != 0L;
        }

        private boolean isPackedKeyNull(int g, int gid) {
            if (packedNullKeyBits == null) return false;
            int bi = gid >>> PackedSchema.BLK_SHIFT;
            if (bi >= packedNullKeyBits.length) return false;
            long[] nb = packedNullKeyBits[bi];
            return nb != null && (nb[gid & PackedSchema.BLK_MASK] & (1L << g)) != 0L;
        }

        int packedGetInt(int g, int gid) {
            int rw = pkSchema.rowWords;
            long w = packedBlocks[gid >>> PackedSchema.BLK_SHIFT][(gid & PackedSchema.BLK_MASK) * rw + pkSchema.keyIntWord[g]];
            return (int) (w >>> pkSchema.keyIntShift[g]);
        }

        private void packedSetInt(long[] blk, int off, int g, int val) {
            int wi = off + pkSchema.keyIntWord[g];
            int sh = pkSchema.keyIntShift[g];
            if (sh == 0) {
                blk[wi] = (blk[wi] & 0xFFFFFFFF00000000L) | (val & 0xFFFFFFFFL);
            } else {
                blk[wi] = (blk[wi] & 0x00000000FFFFFFFFL) | ((long) val << 32);
            }
        }

        private int getPackedOverflowOff(int g, int gid) {
            return packedOverflowStrOff[g][gid >>> PackedSchema.BLK_SHIFT][gid & PackedSchema.BLK_MASK];
        }

        private void storePackedOverflowStr(int g, int gid, byte[] src, int off, int len) {
            if (packedOverflowStrBytes == null) {
                packedOverflowStrBytes = new byte[gCount][];
                packedOverflowStrUsed = new int[gCount];
                packedOverflowStrOff = new int[gCount][][];
            }
            byte[] dst = packedOverflowStrBytes[g];
            int pos = packedOverflowStrUsed[g];
            if (dst == null) {
                dst = new byte[Math.max(256, len * 8)];
                packedOverflowStrBytes[g] = dst;
            } else if (pos + len > dst.length) {
                dst = Arrays.copyOf(dst, Math.max(pos + len, dst.length * 2));
                packedOverflowStrBytes[g] = dst;
            }
            System.arraycopy(src, off, dst, pos, len);
            packedOverflowStrUsed[g] = pos + len;
            int bi = gid >>> PackedSchema.BLK_SHIFT;
            int ri = gid & PackedSchema.BLK_MASK;
            int[][] blocks = packedOverflowStrOff[g];
            if (blocks == null) {
                blocks = new int[Math.max(16, packedBlocks.length)][];
                packedOverflowStrOff[g] = blocks;
            } else if (bi >= blocks.length) {
                blocks = Arrays.copyOf(blocks, Math.max(bi + 1, blocks.length * 2));
                packedOverflowStrOff[g] = blocks;
            }
            int[] bo = blocks[bi];
            if (bo == null) {
                bo = new int[PackedSchema.BLK_SIZE];
                blocks[bi] = bo;
            }
            bo[ri] = pos;
        }

        private long[][] ensurePackedSumCounts(int a) {
            if (packedLazySumCounts == null) {
                packedLazySumCounts = new long[aCount][][];
            }
            long[][] blocks = packedLazySumCounts[a];
            if (blocks == null) {
                int numBlks = (groupCount + PackedSchema.BLK_MASK) >>> PackedSchema.BLK_SHIFT;
                blocks = new long[Math.max(16, numBlks)][];
                int rem = groupCount;
                for (int bi = 0; bi < numBlks; bi++) {
                    long[] b = new long[PackedSchema.BLK_SIZE];
                    int fill = Math.min(PackedSchema.BLK_SIZE, rem);
                    Arrays.fill(b, 0, fill, 1L);
                    blocks[bi] = b;
                    rem -= fill;
                }
                packedLazySumCounts[a] = blocks;
            }
            return blocks;
        }

        private void incPackedSumCount(int a, int gid, long delta) {
            long[][] blocks = packedLazySumCounts[a];
            int bi = gid >>> PackedSchema.BLK_SHIFT;
            if (bi >= blocks.length) {
                blocks = Arrays.copyOf(blocks, Math.max(bi + 1, blocks.length * 2));
                packedLazySumCounts[a] = blocks;
            }
            long[] b = blocks[bi];
            if (b == null) {
                b = new long[PackedSchema.BLK_SIZE];
                blocks[bi] = b;
            }
            b[gid & PackedSchema.BLK_MASK] += delta;
        }

        private long getPackedSumCount(int a, int gid) {
            if (packedLazySumCounts == null || packedLazySumCounts[a] == null) return 1L;
            long[][] blocks = packedLazySumCounts[a];
            int bi = gid >>> PackedSchema.BLK_SHIFT;
            if (bi >= blocks.length || blocks[bi] == null) return 0L;
            return blocks[bi][gid & PackedSchema.BLK_MASK];
        }

        private boolean packedStringEquals(int g, int gid, long[] blk, int off, byte[] src, int sOff, int len) {
            int lw = pkSchema.keyLongWord[g];
            if (blk[off + lw] != loadFirst8(src, sOff, len)) return false;
            if (len <= 8) return true;
            if (blk[off + lw + 1] != loadLast8(src, sOff, len)) return false;
            if (len <= 16) return true;
            int gOff = getPackedOverflowOff(g, gid);
            return Arrays.equals(packedOverflowStrBytes[g], gOff + 8, gOff + len - 8, src, sOff + 8, sOff + len - 8);
        }

        private void appendPackedStrToBuf(int g, int r, long[] blk, int off, ColumnarBuffer buf, int dstRow) {
            int len = (int) (blk[off + pkSchema.keyIntWord[g]] >>> pkSchema.keyIntShift[g]);
            if (len <= 16) {
                int pos = buf.strBytesUsed[g];
                byte[] dst = buf.strBytes[g];
                if (pos + len > dst.length) {
                    int nextCap = dst.length == 0 ? 1024 : dst.length * 2;
                    dst = Arrays.copyOf(dst, Math.max(pos + len, nextCap));
                    buf.strBytes[g] = dst;
                }
                int lw = off + pkSchema.keyLongWord[g];
                writeInline16(dst, pos, len, blk[lw], blk[lw + 1]);
                buf.strOffsets[g][dstRow] = pos;
                buf.strLengths[g][dstRow] = len;
                buf.strBytesUsed[g] = pos + len;
            } else {
                buf.appendStringRaw(g, dstRow, packedOverflowStrBytes[g], getPackedOverflowOff(g, r), len);
            }
        }

        private void mergeSinglePackedGroupFrom(AggTable other, int og) {
            PackedSchema ps = pkSchema;
            int rw = ps.rowWords;
            int kw = ps.keyWords;
            long[] oblk = other.packedBlocks[og >>> PackedSchema.BLK_SHIFT];
            int ooff = (og & PackedSchema.BLK_MASK) * rw;
            long h = oblk[ooff];
            boolean oHasNull = other.packedNullKeyBits != null;
            boolean hasNull = packedNullKeyBits != null || oHasNull;
            boolean hasOverflow = other.packedOverflowStrBytes != null || packedOverflowStrBytes != null;

            if (packedLazySumCounts != null || other.packedLazySumCounts != null) {
                for (int a = 0; a < aCount; a++) {
                    if (ps.aggIsSum[a] && other.packedLazySumCounts != null && other.packedLazySumCounts[a] != null
                            && (packedLazySumCounts == null || packedLazySumCounts[a] == null)) {
                        ensurePackedSumCounts(a);
                    }
                }
            }

            int[] sl = slots;
            int sm = slotMask;
            int s = ((int) h) & sm;
            int found = -1;
            while (true) {
                int gid = sl[s];
                if (gid == -1) break;
                long[] blk = packedBlocks[gid >>> PackedSchema.BLK_SHIFT];
                int off = (gid & PackedSchema.BLK_MASK) * rw;
                boolean eq = (blk[off] == h);
                if (eq) {
                    if (hasNull) {
                        long nb = (packedNullKeyBits != null && (gid >>> PackedSchema.BLK_SHIFT) < packedNullKeyBits.length && packedNullKeyBits[gid >>> PackedSchema.BLK_SHIFT] != null)
                                ? packedNullKeyBits[gid >>> PackedSchema.BLK_SHIFT][gid & PackedSchema.BLK_MASK] : 0L;
                        long onb = (oHasNull && (og >>> PackedSchema.BLK_SHIFT) < other.packedNullKeyBits.length && other.packedNullKeyBits[og >>> PackedSchema.BLK_SHIFT] != null)
                                ? other.packedNullKeyBits[og >>> PackedSchema.BLK_SHIFT][og & PackedSchema.BLK_MASK] : 0L;
                        if (nb != onb) eq = false;
                    }
                    if (eq) {
                        for (int k = 1; k < kw; k++) {
                            if (blk[off + k] != oblk[ooff + k]) { eq = false; break; }
                        }
                    }
                    if (eq && hasOverflow) {
                        for (int g = 0; g < gCount; g++) {
                            if (ps.isCanonStr[g] || groupTypes[g] != DataType.VARCHAR) continue;
                            if (hasNull && other.isPackedKeyNull(g, og)) continue;
                            int l = (int) (oblk[ooff + ps.keyIntWord[g]] >>> ps.keyIntShift[g]);
                            if (l > 16) {
                                int gOff = getPackedOverflowOff(g, gid);
                                int ogOff = other.getPackedOverflowOff(g, og);
                                if (!Arrays.equals(packedOverflowStrBytes[g], gOff + 8, gOff + l - 8,
                                        other.packedOverflowStrBytes[g], ogOff + 8, ogOff + l - 8)) {
                                    eq = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (eq) {
                        found = gid;
                        break;
                    }
                }
                s = (s + 1) & sm;
            }
            if (found == -1) {
                if (needsRehash()) {
                    rehash((slotMask + 1) * 2);
                    sl = slots;
                    sm = slotMask;
                    s = ((int) h) & sm;
                    while (sl[s] != -1) s = (s + 1) & sm;
                }
                found = groupCount++;
                int bi = found >>> PackedSchema.BLK_SHIFT;
                int ri = found & PackedSchema.BLK_MASK;
                long[] blk = (ri == 0) ? ensurePackedBlock(bi) : packedBlocks[bi];
                int off = ri * rw;
                sl[s] = found;
                System.arraycopy(oblk, ooff, blk, off, rw);
                if (oHasNull) {
                    long onb = ((og >>> PackedSchema.BLK_SHIFT) < other.packedNullKeyBits.length && other.packedNullKeyBits[og >>> PackedSchema.BLK_SHIFT] != null)
                            ? other.packedNullKeyBits[og >>> PackedSchema.BLK_SHIFT][og & PackedSchema.BLK_MASK] : 0L;
                    if (onb != 0L) {
                        for (int g = 0; g < gCount; g++) {
                            if ((onb & (1L << g)) != 0L) markPackedKeyNull(g, found);
                        }
                    }
                }
                if (ps.numNonCanonStr > 0) {
                    for (int g = 0; g < gCount; g++) {
                        if (ps.isCanonStr[g] || groupTypes[g] != DataType.VARCHAR) continue;
                        if (oHasNull && other.isPackedKeyNull(g, og)) continue;
                        int l = (int) (oblk[ooff + ps.keyIntWord[g]] >>> ps.keyIntShift[g]);
                        totalStrBytes[g] += l;
                        if (l > 16) {
                            storePackedOverflowStr(g, found, other.packedOverflowStrBytes[g], other.getPackedOverflowOff(g, og), l);
                        }
                    }
                }
                if (packedLazySumCounts != null) {
                    for (int a = 0; a < aCount; a++) {
                        if (ps.aggIsSum[a] && packedLazySumCounts[a] != null) {
                            incPackedSumCount(a, found, other.getPackedSumCount(a, og));
                        }
                    }
                }
                return;
            }
            long[] blk = packedBlocks[found >>> PackedSchema.BLK_SHIFT];
            int off = (found & PackedSchema.BLK_MASK) * rw;
            for (int a = 0; a < aCount; a++) {
                int ao = ps.aggWordOff[a];
                if (ps.aggIsCount[a]) {
                    blk[off + ao] += oblk[ooff + ao];
                } else if (ps.aggIsAvg[a]) {
                    double cur = Double.longBitsToDouble(blk[off + ao]);
                    double add = Double.longBitsToDouble(oblk[ooff + ao]);
                    blk[off + ao] = Double.doubleToRawLongBits(cur + add);
                    blk[off + ao + 1] += oblk[ooff + ao + 1];
                } else if (ps.aggIsDouble[a]) {
                    double cur = Double.longBitsToDouble(blk[off + ao]);
                    double add = Double.longBitsToDouble(oblk[ooff + ao]);
                    blk[off + ao] = Double.doubleToRawLongBits(cur + add);
                    if (packedLazySumCounts != null && packedLazySumCounts[a] != null) {
                        incPackedSumCount(a, found, other.getPackedSumCount(a, og));
                    }
                } else {
                    blk[off + ao] += oblk[ooff + ao];
                    if (packedLazySumCounts != null && packedLazySumCounts[a] != null) {
                        incPackedSumCount(a, found, other.getPackedSumCount(a, og));
                    }
                }
            }
        }

        private boolean materializePackedInto(ColumnarBuffer buf, int baseRow, boolean writeNullsAndStrings, byte[][][] dictSnaps) {
            PackedSchema ps = pkSchema;
            int rw = ps.rowWords;
            boolean needsPostPass = false;
            for (int r = 0; r < groupCount; r++) {
                int bi = r >>> PackedSchema.BLK_SHIFT;
                int ri = r & PackedSchema.BLK_MASK;
                long[] blk = packedBlocks[bi];
                int off = ri * rw;
                int dstRow = baseRow + r;
                long nullMask = (packedNullKeyBits != null && bi < packedNullKeyBits.length && packedNullKeyBits[bi] != null)
                        ? packedNullKeyBits[bi][ri] : 0L;
                for (int g = 0; g < gCount; g++) {
                    boolean isNull = (nullMask & (1L << g)) != 0L;
                    if (ps.isCanonStr[g]) {
                        if (writeNullsAndStrings) {
                            if (isNull) {
                                buf.setNull(g, dstRow);
                                buf.strOffsets[g][dstRow] = buf.strBytesUsed[g];
                                buf.strLengths[g][dstRow] = 0;
                            } else {
                                int code = (int) (blk[off + ps.keyIntWord[g]] >>> ps.keyIntShift[g]);
                                byte[] b = dictSnaps[g][code];
                                buf.appendStringRaw(g, dstRow, b, 0, b.length);
                            }
                        } else {
                            needsPostPass = true;
                        }
                        continue;
                    }
                    if (isNull) {
                        if (writeNullsAndStrings) {
                            buf.setNull(g, dstRow);
                            if (groupTypes[g] == DataType.VARCHAR) {
                                buf.strOffsets[g][dstRow] = buf.strBytesUsed[g];
                                buf.strLengths[g][dstRow] = 0;
                            }
                        } else {
                            needsPostPass = true;
                        }
                        continue;
                    }
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> buf.intCols[g][dstRow] = (int) (blk[off + ps.keyIntWord[g]] >>> ps.keyIntShift[g]);
                        case BOOLEAN -> buf.boolCols[g][dstRow] = (byte) (blk[off + ps.keyIntWord[g]] >>> ps.keyIntShift[g]);
                        case BIGINT -> buf.longCols[g][dstRow] = blk[off + ps.keyLongWord[g]];
                        case DOUBLE -> buf.doubleCols[g][dstRow] = Double.longBitsToDouble(blk[off + ps.keyLongWord[g]]);
                        case VARCHAR -> {
                            if (writeNullsAndStrings) appendPackedStrToBuf(g, r, blk, off, buf, dstRow);
                            else needsPostPass = true;
                        }
                    }
                }
                for (int a = 0; a < aCount; a++) {
                    int outCol = gCount + a;
                    int ao = off + ps.aggWordOff[a];
                    if (ps.aggIsCount[a]) {
                        buf.longCols[outCol][dstRow] = blk[ao];
                    } else if (ps.aggIsAvg[a]) {
                        long c = blk[ao + 1];
                        if (c == 0) {
                            if (writeNullsAndStrings) buf.setNull(outCol, dstRow);
                            else needsPostPass = true;
                        } else {
                            buf.doubleCols[outCol][dstRow] = Double.longBitsToDouble(blk[ao]) / c;
                        }
                    } else {
                        long c = getPackedSumCount(a, r);
                        if (c == 0) {
                            if (writeNullsAndStrings) buf.setNull(outCol, dstRow);
                            else needsPostPass = true;
                        } else if (ps.aggIsDouble[a]) {
                            buf.doubleCols[outCol][dstRow] = Double.longBitsToDouble(blk[ao]);
                        } else {
                            buf.longCols[outCol][dstRow] = blk[ao];
                        }
                    }
                }
            }
            return needsPostPass;
        }

        private void emitPackedChunks(DataChunk chunk, PhysicalOperator.Consumer next, byte[][][] dictSnaps) {
            if (groupCount == 0) return;
            PackedSchema ps = pkSchema;
            int rw = ps.rowWords;
            for (int start = 0; start < groupCount; start += VectorConstants.STANDARD_VECTOR_SIZE) {
                int len = Math.min(VectorConstants.STANDARD_VECTOR_SIZE, groupCount - start);
                int bi = start >>> PackedSchema.BLK_SHIFT;
                int baseRi = start & PackedSchema.BLK_MASK;
                int baseOff = baseRi * rw;
                long[] blk = packedBlocks[bi];
                long[] nb = (packedNullKeyBits != null && bi < packedNullKeyBits.length) ? packedNullKeyBits[bi] : null;
                chunk.reset();
                chunk.count = len;
                for (int g = 0; g < gCount; g++) {
                    ColumnVector dst = chunk.vectors[g];
                    boolean colHasNull = hasPackedNullKey(g);
                    if (ps.isCanonStr[g]) {
                        StringColumnVector sv = (StringColumnVector) dst;
                        byte[][] snap = dictSnaps[g];
                        sv.isDictionaryEncoded = true;
                        sv.dictValues = snap;
                        sv.dictSize = snap.length;
                        sv.ensureDictCodes(len);
                        int[] dc = sv.dictCodes;
                        int kw = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                        if (!colHasNull || nb == null) {
                            for (int i = 0, off = baseOff + kw; i < len; i++, off += rw) {
                                dc[i] = (int) (blk[off] >>> sh);
                            }
                        } else {
                            long bit = 1L << g;
                            for (int i = 0, off = baseOff + kw; i < len; i++, off += rw) {
                                if ((nb[baseRi + i] & bit) != 0L) {
                                    dc[i] = 0;
                                    sv.validity.setNull(i, sv.capacity);
                                } else {
                                    dc[i] = (int) (blk[off] >>> sh);
                                }
                            }
                        }
                        continue;
                    }
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> {
                            int[] d = ((IntColumnVector) dst).data;
                            int kw = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                            for (int i = 0, off = baseOff + kw; i < len; i++, off += rw) {
                                d[i] = (int) (blk[off] >>> sh);
                            }
                        }
                        case BOOLEAN -> {
                            byte[] d = ((BooleanColumnVector) dst).data;
                            int kw = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                            for (int i = 0, off = baseOff + kw; i < len; i++, off += rw) {
                                d[i] = (byte) (blk[off] >>> sh);
                            }
                        }
                        case BIGINT -> {
                            long[] d = ((LongColumnVector) dst).data;
                            int lw = ps.keyLongWord[g];
                            for (int i = 0, off = baseOff + lw; i < len; i++, off += rw) {
                                d[i] = blk[off];
                            }
                        }
                        case DOUBLE -> {
                            double[] d = ((DoubleColumnVector) dst).data;
                            int lw = ps.keyLongWord[g];
                            for (int i = 0, off = baseOff + lw; i < len; i++, off += rw) {
                                d[i] = Double.longBitsToDouble(blk[off]);
                            }
                        }
                        case VARCHAR -> {
                            StringColumnVector sv = (StringColumnVector) dst;
                            int kw = ps.keyIntWord[g], sh = ps.keyIntShift[g], lw = ps.keyLongWord[g];
                            byte[] ob = packedOverflowStrBytes != null ? packedOverflowStrBytes[g] : null;
                            int sliceBytes = 0;
                            if (!colHasNull || nb == null) {
                                for (int i = 0, off = baseOff + kw; i < len; i++, off += rw) {
                                    sliceBytes += (int) (blk[off] >>> sh);
                                }
                                sv.ensureByteCapacity(sliceBytes);
                                byte[] db = sv.bytes;
                                int[] vo = sv.offsets, vl = sv.lengths;
                                int pos = 0;
                                if (ob == null) {
                                    for (int i = 0, off = baseOff; i < len; i++, off += rw) {
                                        int l = (int) (blk[off + kw] >>> sh);
                                        writeInline16(db, pos, l, blk[off + lw], blk[off + lw + 1]);
                                        vo[i] = pos;
                                        vl[i] = l;
                                        pos += l;
                                    }
                                } else {
                                    for (int i = 0, off = baseOff; i < len; i++, off += rw) {
                                        int l = (int) (blk[off + kw] >>> sh);
                                        if (l <= 16) {
                                            writeInline16(db, pos, l, blk[off + lw], blk[off + lw + 1]);
                                        } else {
                                            System.arraycopy(ob, getPackedOverflowOff(g, start + i), db, pos, l);
                                        }
                                        vo[i] = pos;
                                        vl[i] = l;
                                        pos += l;
                                    }
                                }
                                sv.bytesUsed = pos;
                            } else {
                                long bit = 1L << g;
                                for (int i = 0, off = baseOff + kw; i < len; i++, off += rw) {
                                    if ((nb[baseRi + i] & bit) != 0L) continue;
                                    sliceBytes += (int) (blk[off] >>> sh);
                                }
                                sv.ensureByteCapacity(sliceBytes);
                                byte[] db = sv.bytes;
                                int[] vo = sv.offsets, vl = sv.lengths;
                                int pos = 0;
                                for (int i = 0, off = baseOff; i < len; i++, off += rw) {
                                    if ((nb[baseRi + i] & bit) != 0L) {
                                        sv.validity.setNull(i, sv.capacity);
                                        vo[i] = pos;
                                        vl[i] = 0;
                                    } else {
                                        int l = (int) (blk[off + kw] >>> sh);
                                        if (l <= 16) {
                                            writeInline16(db, pos, l, blk[off + lw], blk[off + lw + 1]);
                                        } else {
                                            System.arraycopy(ob, getPackedOverflowOff(g, start + i), db, pos, l);
                                        }
                                        vo[i] = pos;
                                        vl[i] = l;
                                        pos += l;
                                    }
                                }
                                sv.bytesUsed = pos;
                            }
                        }
                    }
                    if (colHasNull && nb != null && groupTypes[g] != DataType.VARCHAR) {
                        long bit = 1L << g;
                        for (int i = 0; i < len; i++) {
                            if ((nb[baseRi + i] & bit) != 0L) {
                                dst.validity.setNull(i, dst.capacity);
                            }
                        }
                    }
                }
                for (int a = 0; a < aCount; a++) {
                    int outCol = gCount + a;
                    ColumnVector dst = chunk.vectors[outCol];
                    int ao = ps.aggWordOff[a];
                    if (ps.aggIsCount[a]) {
                        long[] d = ((LongColumnVector) dst).data;
                        for (int i = 0, off = baseOff + ao; i < len; i++, off += rw) {
                            d[i] = blk[off];
                        }
                    } else if (ps.aggIsAvg[a]) {
                        double[] d = ((DoubleColumnVector) dst).data;
                        for (int i = 0, off = baseOff + ao; i < len; i++, off += rw) {
                            long c = blk[off + 1];
                            if (c == 0) dst.validity.setNull(i, dst.capacity);
                            else d[i] = Double.longBitsToDouble(blk[off]) / c;
                        }
                    } else if (ps.aggIsDouble[a]) {
                        double[] d = ((DoubleColumnVector) dst).data;
                        boolean lazy = packedLazySumCounts != null && packedLazySumCounts[a] != null;
                        if (!lazy) {
                            for (int i = 0, off = baseOff + ao; i < len; i++, off += rw) {
                                d[i] = Double.longBitsToDouble(blk[off]);
                            }
                        } else {
                            for (int i = 0, off = baseOff + ao; i < len; i++, off += rw) {
                                if (getPackedSumCount(a, start + i) == 0) dst.validity.setNull(i, dst.capacity);
                                else d[i] = Double.longBitsToDouble(blk[off]);
                            }
                        }
                    } else {
                        long[] d = ((LongColumnVector) dst).data;
                        boolean lazy = packedLazySumCounts != null && packedLazySumCounts[a] != null;
                        if (!lazy) {
                            for (int i = 0, off = baseOff + ao; i < len; i++, off += rw) {
                                d[i] = blk[off];
                            }
                        } else {
                            for (int i = 0, off = baseOff + ao; i < len; i++, off += rw) {
                                if (getPackedSumCount(a, start + i) == 0) dst.validity.setNull(i, dst.capacity);
                                else d[i] = blk[off];
                            }
                        }
                    }
                }
                next.accept(chunk);
            }
        }

        private boolean materializePackedIntoParallel(ColumnarBuffer buf, int baseRow, int partIdx,
                                                      boolean[] parallelStrKey, int[][] strByteOffsets, byte[][][] dictSnaps) {
            PackedSchema ps = pkSchema;
            int rw = ps.rowWords;
            boolean needsPostPass = false;
            for (int g = 0; g < gCount; g++) {
                boolean hasNull = hasPackedNullKey(g);
                if (ps.isCanonStr[g]) {
                    if (parallelStrKey[g]) {
                        int pos = strByteOffsets[g][partIdx];
                        byte[][] snap = dictSnaps[g];
                        byte[] dst = buf.strBytes[g];
                        int[] bo = buf.strOffsets[g], bl = buf.strLengths[g];
                        int kw = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                        for (int r = 0; r < groupCount; r++) {
                            int code = (int) (packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + kw] >>> sh);
                            byte[] b = snap[code];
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
                        int[] dst = buf.intCols[g];
                        int kw = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                        for (int r = 0; r < groupCount; r++) {
                            dst[baseRow + r] = (int) (packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + kw] >>> sh);
                        }
                    }
                    case BOOLEAN -> {
                        byte[] dst = buf.boolCols[g];
                        int kw = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                        for (int r = 0; r < groupCount; r++) {
                            dst[baseRow + r] = (byte) (packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + kw] >>> sh);
                        }
                    }
                    case BIGINT -> {
                        long[] dst = buf.longCols[g];
                        int lw = ps.keyLongWord[g];
                        for (int r = 0; r < groupCount; r++) {
                            dst[baseRow + r] = packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + lw];
                        }
                    }
                    case DOUBLE -> {
                        double[] dst = buf.doubleCols[g];
                        int lw = ps.keyLongWord[g];
                        for (int r = 0; r < groupCount; r++) {
                            dst[baseRow + r] = Double.longBitsToDouble(packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + lw]);
                        }
                    }
                    case VARCHAR -> {
                        if (parallelStrKey[g]) {
                            int pos = strByteOffsets[g][partIdx];
                            byte[] dst = buf.strBytes[g];
                            int[] bo = buf.strOffsets[g], bl = buf.strLengths[g];
                            int kw = ps.keyIntWord[g], sh = ps.keyIntShift[g], lw = ps.keyLongWord[g];
                            byte[] ob = packedOverflowStrBytes != null ? packedOverflowStrBytes[g] : null;
                            for (int r = 0; r < groupCount; r++) {
                                long[] blk = packedBlocks[r >>> PackedSchema.BLK_SHIFT];
                                int off = (r & PackedSchema.BLK_MASK) * rw;
                                int l = (int) (blk[off + kw] >>> sh);
                                if (l <= 16) writeInline16(dst, pos, l, blk[off + lw], blk[off + lw + 1]);
                                else System.arraycopy(ob, getPackedOverflowOff(g, r), dst, pos, l);
                                bo[baseRow + r] = pos;
                                bl[baseRow + r] = l;
                                pos += l;
                            }
                        } else {
                            needsPostPass = true;
                        }
                    }
                }
                if (hasNull && groupTypes[g] != DataType.VARCHAR) needsPostPass = true;
            }
            for (int a = 0; a < aCount; a++) {
                int outCol = gCount + a;
                int ao = ps.aggWordOff[a];
                if (ps.aggIsCount[a]) {
                    long[] dst = buf.longCols[outCol];
                    for (int r = 0; r < groupCount; r++) {
                        dst[baseRow + r] = packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + ao];
                    }
                } else if (ps.aggIsAvg[a]) {
                    double[] dst = buf.doubleCols[outCol];
                    for (int r = 0; r < groupCount; r++) {
                        long[] blk = packedBlocks[r >>> PackedSchema.BLK_SHIFT];
                        int ro = (r & PackedSchema.BLK_MASK) * rw + ao;
                        long c = blk[ro + 1];
                        if (c == 0) needsPostPass = true;
                        else dst[baseRow + r] = Double.longBitsToDouble(blk[ro]) / c;
                    }
                } else if (ps.aggIsDouble[a]) {
                    double[] dst = buf.doubleCols[outCol];
                    boolean lazy = packedLazySumCounts != null && packedLazySumCounts[a] != null;
                    for (int r = 0; r < groupCount; r++) {
                        if (lazy && getPackedSumCount(a, r) == 0) needsPostPass = true;
                        else dst[baseRow + r] = Double.longBitsToDouble(packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + ao]);
                    }
                } else {
                    long[] dst = buf.longCols[outCol];
                    boolean lazy = packedLazySumCounts != null && packedLazySumCounts[a] != null;
                    for (int r = 0; r < groupCount; r++) {
                        if (lazy && getPackedSumCount(a, r) == 0) needsPostPass = true;
                        else dst[baseRow + r] = packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + ao];
                    }
                }
            }
            return needsPostPass;
        }

        private void materializePackedNullsAndStringsFiltered(ColumnarBuffer buf, int baseRow, boolean[] parallelStrKey, byte[][][] dictSnaps) {
            PackedSchema ps = pkSchema;
            int rw = ps.rowWords;
            for (int g = 0; g < gCount; g++) {
                boolean hasNull = hasPackedNullKey(g);
                if (ps.isCanonStr[g]) {
                    if (parallelStrKey[g]) continue;
                    byte[][] snap = dictSnaps[g];
                    int kw = ps.keyIntWord[g], sh = ps.keyIntShift[g];
                    for (int r = 0; r < groupCount; r++) {
                        if (hasNull && isPackedKeyNull(g, r)) {
                            buf.setNull(g, baseRow + r);
                            buf.strOffsets[g][baseRow + r] = buf.strBytesUsed[g];
                            buf.strLengths[g][baseRow + r] = 0;
                        } else {
                            int code = (int) (packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + kw] >>> sh);
                            byte[] b = snap[code];
                            buf.appendStringRaw(g, baseRow + r, b, 0, b.length);
                        }
                    }
                } else if (groupTypes[g] == DataType.VARCHAR) {
                    if (parallelStrKey[g]) continue;
                    for (int r = 0; r < groupCount; r++) {
                        if (hasNull && isPackedKeyNull(g, r)) {
                            buf.setNull(g, baseRow + r);
                            buf.strOffsets[g][baseRow + r] = buf.strBytesUsed[g];
                            buf.strLengths[g][baseRow + r] = 0;
                        } else {
                            long[] blk = packedBlocks[r >>> PackedSchema.BLK_SHIFT];
                            appendPackedStrToBuf(g, r, blk, (r & PackedSchema.BLK_MASK) * rw, buf, baseRow + r);
                        }
                    }
                } else if (hasNull) {
                    for (int r = 0; r < groupCount; r++) {
                        if (isPackedKeyNull(g, r)) buf.setNull(g, baseRow + r);
                    }
                }
            }
            for (int a = 0; a < aCount; a++) {
                int outCol = gCount + a;
                if (ps.aggIsCount[a]) continue;
                if (ps.aggIsAvg[a]) {
                    int ao = ps.aggWordOff[a];
                    for (int r = 0; r < groupCount; r++) {
                        if (packedBlocks[r >>> PackedSchema.BLK_SHIFT][(r & PackedSchema.BLK_MASK) * rw + ao + 1] == 0) {
                            buf.setNull(outCol, baseRow + r);
                        }
                    }
                } else if (packedLazySumCounts != null && packedLazySumCounts[a] != null) {
                    for (int r = 0; r < groupCount; r++) {
                        if (getPackedSumCount(a, r) == 0) buf.setNull(outCol, baseRow + r);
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

    /**
     * Compact row-layout descriptor for block-allocated multi-key hash aggregation
     * ({@code long[BLK_SIZE * rowWords]} blocks, zero {@code Arrays.copyOf} on row data).
     * Word 0 is the 64-bit hash; next {@code intPairWords} pack pairs of 32-bit int slots
     * (INT/DATE/BOOLEAN, canonical VARCHAR code, non-canonical VARCHAR length);
     * next {@code longKeyWords} store 64-bit keys (BIGINT, DOUBLE raw bits, inline-16B f8/l8);
     * final {@code aggWords} store agg accumulators.
     */
    private static final class PackedSchema {
        static final int BLK_SHIFT = 12;
        static final int BLK_SIZE = 1 << BLK_SHIFT; // 4096 rows per block
        static final int BLK_MASK = BLK_SIZE - 1;

        final int gCount;
        final int aCount;
        final boolean[] isCanonStr;
        final int[] keyIntWord;   // word offset inside row for INT/DATE/BOOL/canon/strLen (-1 if none)
        final int[] keyIntShift;  // 0 or 32
        final int[] keyLongWord;  // word offset inside row for BIGINT/DOUBLE/strF8 (-1 if none; strL8 is +1)
        final int numNonCanonStr;
        final int[] aggWordOff;   // word offset inside row for agg a
        final boolean[] aggIsDouble;
        final boolean[] aggIsCount;
        final boolean[] aggIsAvg;
        final boolean[] aggIsSum;
        final int intPairWords;
        final int longKeyWords;
        final int keyWords;
        final int aggWords;
        final int rowWords;
        final boolean isH2oG10Like; // keyWords == 6 && rowWords == 8 fast specialization

        private PackedSchema(int gCount, int aCount, boolean[] isCanonStr,
                             int[] keyIntWord, int[] keyIntShift, int[] keyLongWord,
                             int numNonCanonStr,
                             int[] aggWordOff, boolean[] aggIsDouble, boolean[] aggIsCount,
                             boolean[] aggIsAvg, boolean[] aggIsSum,
                             int intPairWords, int longKeyWords, int keyWords, int aggWords) {
            this.gCount = gCount;
            this.aCount = aCount;
            this.isCanonStr = isCanonStr;
            this.keyIntWord = keyIntWord;
            this.keyIntShift = keyIntShift;
            this.keyLongWord = keyLongWord;
            this.numNonCanonStr = numNonCanonStr;
            this.aggWordOff = aggWordOff;
            this.aggIsDouble = aggIsDouble;
            this.aggIsCount = aggIsCount;
            this.aggIsAvg = aggIsAvg;
            this.aggIsSum = aggIsSum;
            this.intPairWords = intPairWords;
            this.longKeyWords = longKeyWords;
            this.keyWords = keyWords;
            this.aggWords = aggWords;
            this.rowWords = keyWords + aggWords;
            this.isH2oG10Like = (keyWords == 6 && rowWords == 8);
        }

        static PackedSchema tryBuild(DataType[] groupTypes, boolean[] isCanonStr,
                                     List<BoundExpr.AggSpec> aggs, int[] aggArgCols,
                                     DataType[] inputTypes, boolean isThreeInt, boolean hasMinMax) {
            int gCount = groupTypes.length;
            int aCount = aggs.size();
            if (gCount < 3 || isThreeInt || hasMinMax || gCount > 64) return null;

            int numIntSlots = 0;
            int numLongSlots = 0;
            int numNonCanonStr = 0;
            int[] rawIntSlot = new int[gCount];
            int[] rawLongSlot = new int[gCount];
            Arrays.fill(rawIntSlot, -1);
            Arrays.fill(rawLongSlot, -1);

            for (int g = 0; g < gCount; g++) {
                if (isCanonStr[g]) {
                    rawIntSlot[g] = numIntSlots++;
                } else {
                    switch (groupTypes[g]) {
                        case INTEGER, DATE, BOOLEAN -> rawIntSlot[g] = numIntSlots++;
                        case BIGINT, DOUBLE -> rawLongSlot[g] = numLongSlots++;
                        case VARCHAR -> {
                            rawIntSlot[g] = numIntSlots++;
                            rawLongSlot[g] = numLongSlots;
                            numLongSlots += 2;
                            numNonCanonStr++;
                        }
                    }
                }
            }
            int intPairWords = (numIntSlots + 1) >>> 1;
            int keyWords = 1 + intPairWords + numLongSlots;
            int[] keyIntWord = new int[gCount];
            int[] keyIntShift = new int[gCount];
            int[] keyLongWord = new int[gCount];
            for (int g = 0; g < gCount; g++) {
                if (rawIntSlot[g] >= 0) {
                    keyIntWord[g] = 1 + (rawIntSlot[g] >>> 1);
                    keyIntShift[g] = (rawIntSlot[g] & 1) << 5;
                } else {
                    keyIntWord[g] = -1;
                }
                if (rawLongSlot[g] >= 0) {
                    keyLongWord[g] = 1 + intPairWords + rawLongSlot[g];
                } else {
                    keyLongWord[g] = -1;
                }
            }

            int[] aggWordOff = new int[aCount];
            boolean[] aggIsDouble = new boolean[aCount];
            boolean[] aggIsCount = new boolean[aCount];
            boolean[] aggIsAvg = new boolean[aCount];
            boolean[] aggIsSum = new boolean[aCount];
            int aggWords = 0;
            for (int a = 0; a < aCount; a++) {
                BoundExpr.AggSpec spec = aggs.get(a);
                int col = aggArgCols[a];
                if (col >= 0) {
                    DataType t = inputTypes[col];
                    if (t != DataType.INTEGER && t != DataType.DATE && t != DataType.BIGINT && t != DataType.DOUBLE) {
                        if (spec.func() != BoundExpr.AggSpec.AggFunc.COUNT_STAR && spec.func() != BoundExpr.AggSpec.AggFunc.COUNT) {
                            return null;
                        }
                    }
                } else if (spec.func() != BoundExpr.AggSpec.AggFunc.COUNT_STAR
                        && !(spec.arg() instanceof BoundExpr.Const)) {
                    return null;
                }
                aggWordOff[a] = keyWords + aggWords;
                switch (spec.func()) {
                    case COUNT_STAR, COUNT -> {
                        aggIsCount[a] = true;
                        aggWords += 1;
                    }
                    case SUM -> {
                        DataType argType = spec.arg() != null ? spec.arg().type() : DataType.BIGINT;
                        aggIsSum[a] = true;
                        aggIsDouble[a] = (argType == DataType.DOUBLE);
                        aggWords += 1;
                    }
                    case AVG -> {
                        aggIsAvg[a] = true;
                        aggIsDouble[a] = true;
                        aggWords += 2;
                    }
                    case MIN, MAX -> {
                        return null;
                    }
                }
            }
            if (keyWords + aggWords > 16) return null;
            return new PackedSchema(gCount, aCount, isCanonStr, keyIntWord, keyIntShift, keyLongWord,
                    numNonCanonStr, aggWordOff, aggIsDouble, aggIsCount, aggIsAvg, aggIsSum,
                    intPairWords, numLongSlots, keyWords, aggWords);
        }
    }
}
