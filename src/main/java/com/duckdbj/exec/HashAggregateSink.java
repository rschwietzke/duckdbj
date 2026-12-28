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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Future;

/**
 * High-performance HashAggregateSink supporting:
 *  - Scalar (0-key) fast path with SIMD sumDouble reductions
 *  - Parallel 16-way radix-partitioned ONE_INT aggregation & parallel merge (M4)
 *  - Specialized TWO_INT, THREE_INT (Q3), and STR_INT (Q9) fast paths
 *  - Dictionary-encoded 1-string & 2-string direct-lookup fast paths (Q1, M3, Q5)
 *  - Zero-allocation SoA open-addressing hash table with reusable gids buffer
 */
public final class HashAggregateSink implements PhysicalSink {
    private static final int RADIX_PARTS = 64;
    private static final int RADIX_SHIFT = 26; // top 6 bits of 32-bit hash -> 0..63
    private static final int PRE_AGG_LIMIT = 16_384;
    private static final int FLUSH_ROWS = VectorConstants.STANDARD_VECTOR_SIZE; // 2048 rows -> ~24-32 KB L1/L2 ring buffer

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
    private final boolean isStrInt;
    private final boolean isOneStr;
    private final boolean isTwoStr;
    private final boolean isSingleSumDouble;
    private final int[] aggArgCols; // -1 for COUNT(*) or constant arg

    private boolean useAdaptiveRadix;
    private final List<AdaptiveRadixState> adaptiveWorkers = new ArrayList<>();
    private final Object[] partLocks;
    private final AggTable[] sharedParts;
    private AggTable globalTable;
    private ColumnarBuffer outputBuffer;

    public HashAggregateSink(DataType[] inputTypes, int[] groupKeyCols,
                             List<BoundExpr.AggSpec> aggs, DataType[] outputTypes) {
        this.inputTypes = inputTypes;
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
        this.isStrInt = (gCount == 2 && groupTypes[0] == DataType.VARCHAR && isIntOrDate(groupTypes[1]));
        this.isOneStr = (gCount == 1 && groupTypes[0] == DataType.VARCHAR);
        this.isTwoStr = (gCount == 2 && groupTypes[0] == DataType.VARCHAR && groupTypes[1] == DataType.VARCHAR);
        this.aggArgCols = new int[aCount];
        for (int i = 0; i < aCount; i++) {
            BoundExpr arg = aggs.get(i).arg();
            aggArgCols[i] = (arg instanceof BoundExpr.ColRef cr) ? cr.index() : -1;
        }
        this.isSingleSumDouble = (aCount == 1
                && aggs.get(0).func() == BoundExpr.AggSpec.AggFunc.SUM
                && aggArgCols[0] >= 0
                && inputTypes[aggArgCols[0]] == DataType.DOUBLE);
        if (!isScalar) {
            this.partLocks = new Object[RADIX_PARTS];
            for (int i = 0; i < RADIX_PARTS; i++) this.partLocks[i] = new Object();
            this.sharedParts = new AggTable[RADIX_PARTS];
        } else {
            this.partLocks = null;
            this.sharedParts = null;
        }
    }

    private static boolean isIntOrDate(DataType t) {
        return t == DataType.INTEGER || t == DataType.DATE;
    }

    @Override
    public LocalSinkState createLocalState(ExecutionContext ctx) {
        if (!isScalar && ctx.threads() > 1) {
            this.useAdaptiveRadix = true;
            return new AdaptiveRadixState(ctx.isSimdEnabled());
        }
        int initCap = isScalar ? 1 : (isOneInt ? 16384 : (isTwoInt || isThreeInt ? 2048 : 256));
        AggTable table = new AggTable(initCap, ctx.isSimdEnabled());
        if (isScalar) {
            table.ensureGroupCount(1);
            table.groupCount = 1;
            table.initAggRow(0);
        }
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
        this.outputBuffer = globalTable.materialize();
    }

    private void finalizeAdaptiveRadix(ExecutionContext ctx) {
        int numWorkers = adaptiveWorkers.size();
        if (numWorkers == 0) {
            this.outputBuffer = new ColumnarBuffer(outputTypes, 0);
            return;
        }

        boolean anyPartitioned = false;
        for (int w = 0; w < numWorkers; w++) {
            if (adaptiveWorkers.get(w).partitioned) {
                anyPartitioned = true;
                break;
            }
        }

        // Fast path: low/medium cardinality (<= PRE_AGG_LIMIT groups per worker) — merge tiny preAgg tables directly!
        if (!anyPartitioned) {
            AggTable acc = null;
            for (int w = 0; w < numWorkers; w++) {
                AggTable pre = adaptiveWorkers.get(w).preAgg;
                if (pre.groupCount == 0) continue;
                if (acc == null) acc = pre;
                else acc.mergeFrom(pre);
            }
            adaptiveWorkers.clear();
            this.outputBuffer = (acc == null) ? new ColumnarBuffer(outputTypes, 0) : acc.materialize();
            return;
        }

        // High-cardinality path: bucket each worker's small preAgg groups into 64 linked lists once
        int[][] preHeads = new int[numWorkers][RADIX_PARTS];
        int[][] preNexts = new int[numWorkers][];
        int[][] preCounts = new int[numWorkers][RADIX_PARTS];
        for (int w = 0; w < numWorkers; w++) {
            Arrays.fill(preHeads[w], -1);
            AggTable pre = adaptiveWorkers.get(w).preAgg;
            int gc = pre.groupCount;
            int[] nxt = new int[gc];
            long[] hs = pre.hashes;
            for (int g = 0; g < gc; g++) {
                int p = ((int) hs[g]) >>> RADIX_SHIFT;
                nxt[g] = preHeads[w][p];
                preHeads[w][p] = g;
                preCounts[w][p]++;
            }
            preNexts[w] = nxt;
        }

        AggTable[] mergedParts = sharedParts;
        int workers = Math.min(ctx.threads(), RADIX_PARTS);
        java.util.concurrent.atomic.AtomicInteger nextPart = new java.util.concurrent.atomic.AtomicInteger(0);
        List<Future<?>> futures = new ArrayList<>(workers);
        boolean simd = ctx.isSimdEnabled();

        for (int t = 0; t < workers; t++) {
            futures.add(ctx.executor().submit(() -> {
                DataChunk drainChunk = DataChunk.allocate(inputTypes, VectorConstants.STANDARD_VECTOR_SIZE);
                int p;
                while ((p = nextPart.getAndIncrement()) < RADIX_PARTS) {
                    AggTable pt = mergedParts[p];
                    int preGrpSum = 0;
                    int tupleRows = 0;
                    for (int w = 0; w < numWorkers; w++) {
                        preGrpSum += preCounts[w][p];
                        ColumnarBuffer[] pbs = adaptiveWorkers.get(w).partBuffers;
                        if (pbs != null && pbs[p] != null) {
                            tupleRows += pbs[p].rowCount;
                        }
                    }
                    if (pt == null && preGrpSum == 0 && tupleRows == 0) {
                        continue;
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
                        ColumnarBuffer[] pbs = adaptiveWorkers.get(w).partBuffers;
                        if (pbs != null && pbs[p] != null) {
                            ColumnarBuffer pb = pbs[p];
                            pbs[p] = null; // free tuple buffer immediately after draining
                            if (pb.rowCount > 0) {
                                pb.emitToConsumer(pt::sink, drainChunk);
                            }
                        }
                    }
                }
            }));
        }
        HashJoinBuildSink.waitAll(futures);
        adaptiveWorkers.clear();

        int[] offsets = new int[RADIX_PARTS + 1];
        for (int p = 0; p < RADIX_PARTS; p++) {
            offsets[p + 1] = offsets[p] + (mergedParts[p] != null ? mergedParts[p].groupCount : 0);
        }
        int totalGroups = offsets[RADIX_PARTS];
        ColumnarBuffer buf = new ColumnarBuffer(outputTypes, Math.max(1, totalGroups));
        buf.rowCount = totalGroups;
        if (totalGroups > 0) {
            boolean[] partHasNull = new boolean[RADIX_PARTS];
            java.util.concurrent.atomic.AtomicInteger nextMat = new java.util.concurrent.atomic.AtomicInteger(0);
            futures.clear();
            for (int t = 0; t < workers; t++) {
                futures.add(ctx.executor().submit(() -> {
                    int p;
                    while ((p = nextMat.getAndIncrement()) < RADIX_PARTS) {
                        AggTable pt = mergedParts[p];
                        if (pt != null && pt.groupCount > 0) {
                            partHasNull[p] = pt.materializeInto(buf, offsets[p], false);
                        }
                    }
                }));
            }
            HashJoinBuildSink.waitAll(futures);
            for (int p = 0; p < RADIX_PARTS; p++) {
                AggTable pt = mergedParts[p];
                if (pt != null && pt.groupCount > 0 && partHasNull[p]) {
                    pt.materializeNullsAndStrings(buf, offsets[p]);
                }
            }
        }
        this.outputBuffer = buf;
    }

    public ColumnarBuffer outputBuffer() {
        return outputBuffer;
    }

    private static final int NULL_ONE_INT_HASH = 0x5bd1e995;
    private static final long NULL_KEY_HASH_64 = 0x9e3779b97f4a7c15L;

    /**
     * Adaptive Two-Phase thread-local aggregator with bounded streaming L1/L2 radix buffers:
     *  - Phase 1a: L1/L2-hot pre-aggregation up to PRE_AGG_LIMIT (16,384) groups.
     *  - Phase 1b: Once > 16,384 groups are seen, scatters rows into 64 bounded 2,048-row
     *    ring buffers (~8 MB total across 4 workers) that flush L1/L2-hot batches into
     *    64 lock-striped partition AggTables with zero unbounded tuple materialization!
     */
    private final class AdaptiveRadixState implements LocalSinkState {
        final AggTable preAgg;
        boolean partitioned = false;
        ColumnarBuffer[] partBuffers;
        DataChunk flushChunk;
        int[] rowParts;
        int[] sortedRowIdx;
        int[] partCounts;
        int[] partOffsets;
        int[] writePos;

        AdaptiveRadixState(boolean simd) {
            this.preAgg = new AggTable(512, simd);
        }

        private void enablePartitioning() {
            this.partitioned = true;
            this.partBuffers = new ColumnarBuffer[RADIX_PARTS];
            this.flushChunk = DataChunk.allocate(inputTypes, VectorConstants.STANDARD_VECTOR_SIZE);
            this.rowParts = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            this.sortedRowIdx = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            this.partCounts = new int[RADIX_PARTS];
            this.partOffsets = new int[RADIX_PARTS];
            this.writePos = new int[RADIX_PARTS];
        }

        private void flushPartitionBuffer(int p, ColumnarBuffer pb) {
            synchronized (partLocks[p]) {
                AggTable pt = sharedParts[p];
                if (pt == null) {
                    pt = new AggTable(1024, preAgg.simd);
                    sharedParts[p] = pt;
                }
                pb.emitToConsumer(pt::sink, flushChunk);
            }
            pb.clear();
        }

        @Override
        public void sink(DataChunk chunk) {
            int n = chunk.size();
            if (n == 0) return;

            if (!partitioned) {
                preAgg.sink(chunk);
                if (preAgg.groupCount > PRE_AGG_LIMIT) {
                    enablePartitioning();
                }
                return;
            }

            if (rowParts.length < n) {
                rowParts = new int[Math.max(n, rowParts.length * 2)];
                sortedRowIdx = new int[rowParts.length];
            }
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            Arrays.fill(partCounts, 0);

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

            if (idx == null) {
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
                    pb = new ColumnarBuffer(inputTypes, FLUSH_ROWS + 512);
                    partBuffers[p] = pb;
                }
                pb.appendRows(chunk, sortedRowIdx, partOffsets[p], cnt);
                if (pb.rowCount >= FLUSH_ROWS) {
                    flushPartitionBuffer(p, pb);
                }
            }
        }
    }

    private final class AggTable implements LocalSinkState {
        final boolean simd;
        int groupCount = 0;
        int capacity;

        // Reusable scratch buffer
        int[] gidsScratch = new int[VectorConstants.STANDARD_VECTOR_SIZE];

        // Open-addressing table for keyed aggs
        int[] slots;
        long[] hashes;
        int slotMask;

        // Group key storage (SoA)
        int[][] intKeys;
        long[][] longKeys;
        double[][] doubleKeys;
        byte[][] boolKeys;
        byte[][] strBytes;
        int[][] strOffsets;
        int[][] strLengths;
        int[] strBytesUsed;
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

        AggTable(int initialCap, boolean simd) {
            this.simd = simd;
            this.capacity = Math.max(1, initialCap);
            if (!isScalar) {
                int slotCap = Math.max(32, Integer.highestOneBit(capacity * 2 - 1) << 1);
                this.slots = new int[slotCap];
                Arrays.fill(slots, -1);
                this.hashes = new long[capacity];
                this.slotMask = slotCap - 1;

                this.intKeys = new int[gCount][];
                this.longKeys = new long[gCount][];
                this.doubleKeys = new double[gCount][];
                this.boolKeys = new byte[gCount][];
                this.strBytes = new byte[gCount][];
                this.strOffsets = new int[gCount][];
                this.strLengths = new int[gCount][];
                this.strBytesUsed = new int[gCount];
                this.keyIsNull = new boolean[gCount][];

                for (int g = 0; g < gCount; g++) {
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> intKeys[g] = new int[capacity];
                        case BIGINT -> longKeys[g] = new long[capacity];
                        case DOUBLE -> doubleKeys[g] = new double[capacity];
                        case BOOLEAN -> boolKeys[g] = new byte[capacity];
                        case VARCHAR -> {
                            strOffsets[g] = new int[capacity];
                            strLengths[g] = new int[capacity];
                            strBytes[g] = new byte[Math.max(64, capacity * 12)];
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
                countStates[a] = new long[capacity];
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

        void ensureGids(int n) {
            if (gidsScratch.length < n) {
                gidsScratch = new int[Math.max(n, gidsScratch.length * 2)];
            }
        }

        void ensureGroupCount(int needed) {
            if (needed <= capacity) return;
            int newCap = Math.max(needed, capacity * 2);
            if (!isScalar) {
                hashes = Arrays.copyOf(hashes, newCap);
                for (int g = 0; g < gCount; g++) {
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> intKeys[g] = Arrays.copyOf(intKeys[g], newCap);
                        case BIGINT -> longKeys[g] = Arrays.copyOf(longKeys[g], newCap);
                        case DOUBLE -> doubleKeys[g] = Arrays.copyOf(doubleKeys[g], newCap);
                        case BOOLEAN -> boolKeys[g] = Arrays.copyOf(boolKeys[g], newCap);
                        case VARCHAR -> {
                            strOffsets[g] = Arrays.copyOf(strOffsets[g], newCap);
                            strLengths[g] = Arrays.copyOf(strLengths[g], newCap);
                        }
                    }
                    if (keyIsNull[g] != null) keyIsNull[g] = Arrays.copyOf(keyIsNull[g], newCap);
                }
            }
            for (int a = 0; a < aCount; a++) {
                countStates[a] = Arrays.copyOf(countStates[a], newCap);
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
            for (int g = 0; g < groupCount; g++) {
                int s = ((int) hashes[g]) & mask;
                while (newSlots[s] != -1) s = (s + 1) & mask;
                newSlots[s] = g;
            }
            slots = newSlots;
            slotMask = mask;
        }

        void initAggRow(int gid) {
            for (int a = 0; a < aCount; a++) {
                countStates[a][gid] = 0;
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

            if (isScalar) {
                sinkScalar(chunk, n);
            } else if (isOneInt) {
                sinkOneInt(chunk, n);
            } else if (isTwoInt) {
                sinkTwoInt(chunk, n);
            } else if (isThreeInt) {
                sinkThreeInt(chunk, n);
            } else if (isStrInt) {
                sinkStrInt(chunk, n);
            } else if (isTwoStr && sinkTwoDictStrings(chunk, n)) {
                // handled via zero-hash dictionary direct lookup
            } else if (isOneStr && sinkOneDictString(chunk, n)) {
                // handled via zero-hash dictionary direct lookup
            } else {
                sinkGeneral(chunk, n);
            }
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

            if (isSingleSumDouble && chunk.vectors[aggArgCols[0]].validity.allValid) {
                double[] vd = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                int[] ik0 = intKeys[0], ik1 = intKeys[1];
                double[] ds = doubleStates[0];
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
                    initAggRow(found);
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

            if (isSingleSumDouble && chunk.vectors[aggArgCols[0]].validity.allValid) {
                double[] vd = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                int[] ik0 = intKeys[0], ik1 = intKeys[1], ik2 = intKeys[2];
                double[] ds = doubleStates[0];
                long[] cs = countStates[0];
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                    int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
                    int s = h & slotMask;
                    int found = -1;
                    while (true) {
                        int gid = slots[s];
                        if (gid == -1) break;
                        if (ik0[gid] == k0 && ik1[gid] == k1 && ik2[gid] == k2) {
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
                            ik2 = intKeys[2];
                            ds = doubleStates[0];
                            cs = countStates[0];
                        }
                        slots[s] = found;
                        hashes[found] = h;
                        ik0[found] = k0;
                        ik1[found] = k1;
                        ik2[found] = k2;
                        ds[found] = vd[r];
                        cs[found] = 1L;
                        continue;
                    }
                    ds[found] += vd[r];
                    cs[found]++;
                }
                return;
            }

            ensureGids(n);
            int[] gids = gidsScratch;

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int k0 = d0[r], k1 = d1[r], k2 = d2[r];
                int h = HashJoinTable.mix32(k0 ^ HashJoinTable.mix32(k1 ^ HashJoinTable.mix32(k2)));
                int s = h & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (intKeys[0][gid] == k0 && intKeys[1][gid] == k1 && intKeys[2][gid] == k2) {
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
                    intKeys[2][found] = k2;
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
                            && strLengths[0][gid] == len
                            && Arrays.equals(strBytes[0], strOffsets[0][gid], strOffsets[0][gid] + len, b, off, off + len)) {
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
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (hashes[gid] == h && strLengths[0][gid] == b0.length
                        && Arrays.equals(strBytes[0], strOffsets[0][gid], strOffsets[0][gid] + b0.length, b0, 0, b0.length)) {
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

        private int lookupOrInsertBytes2(byte[] b0, byte[] b1) {
            long h = HashJoinTable.mix64(
                    HashJoinTable.mix64(0xcbf29ce484222325L ^ StringColumnVector.hashBytes(b0, 0, b0.length))
                            ^ StringColumnVector.hashBytes(b1, 0, b1.length));
            int s = ((int) h) & slotMask;
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (hashes[gid] == h
                        && strLengths[0][gid] == b0.length
                        && strLengths[1][gid] == b1.length
                        && Arrays.equals(strBytes[0], strOffsets[0][gid], strOffsets[0][gid] + b0.length, b0, 0, b0.length)
                        && Arrays.equals(strBytes[1], strOffsets[1][gid], strOffsets[1][gid] + b1.length, b1, 0, b1.length)) {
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
            if (keyIsNull[0] != null || !sv0.isDictionaryEncoded || !sv0.validity.allValid || sv0.dictSize > 4096) {
                return false;
            }
            byte[][] d0 = sv0.dictValues;
            int ds0 = sv0.dictSize;
            if (lastDict0 != d0 || dictCodeToGid == null || dictCodeToGid.length < ds0) {
                dictCodeToGid = new int[ds0];
                Arrays.fill(dictCodeToGid, -1);
                lastDict0 = d0;
            }
            ensureGids(n);
            int[] gids = gidsScratch;
            int[] c0 = sv0.dictCodes;
            int[] map = dictCodeToGid;
            int[] idx = chunk.sel != null ? chunk.sel.indices : null;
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
            if (ds0 * ds1 > 4096) return false;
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
                            } else {
                                double sum = 0;
                                long cnt = 0;
                                if (v instanceof DoubleColumnVector dv && v.validity.allValid) {
                                    double[] src = dv.data;
                                    for (int i = 0; i < n; i++) sum += src[idx[i]];
                                    cnt = n;
                                } else {
                                    for (int i = 0; i < n; i++) {
                                        int r = idx != null ? idx[i] : i;
                                        if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                        sum += readAsDouble(v, r);
                                        cnt++;
                                    }
                                }
                                doubleStates[a][0] += sum;
                                countStates[a][0] += cnt;
                            }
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
                    case MIN, MAX -> {
                        boolean isMin = spec.func() == BoundExpr.AggSpec.AggFunc.MIN;
                        if (col < 0) {
                            if (spec.arg() instanceof BoundExpr.Const c && !c.isNull()) {
                                updateMinMaxConst(a, 0, isMin, c, n);
                            }
                            break;
                        }
                        ColumnVector v = chunk.vectors[col];
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                            updateMinMaxRow(a, 0, isMin, v, r);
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

        private void sinkOneInt(DataChunk chunk, int n) {
            if (keyIsNull[0] != null || !chunk.vectors[groupKeyCols[0]].validity.allValid) {
                sinkGeneral(chunk, n);
                return;
            }
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] keyData = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
            if (isSingleSumDouble && chunk.vectors[aggArgCols[0]].validity.allValid) {
                double[] valData = ((DoubleColumnVector) chunk.vectors[aggArgCols[0]]).data;
                int[] k0 = intKeys[0];
                double[] ds = doubleStates[0];
                long[] cs = countStates[0];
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

        private void sinkGeneral(DataChunk chunk, int n) {
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            ensureGids(n);
            int[] gids = gidsScratch;

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                long h = hashChunkKeys(chunk, r);
                int s = ((int) h) & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (hashes[gid] == h && keysEqualChunk(gid, chunk, r)) {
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
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        ds[g] += cv;
                                        cnt[g]++;
                                    }
                                } else {
                                    long cv = c.asLong();
                                    long[] ls = longStates[a];
                                    for (int i = 0; i < n; i++) {
                                        int g = gids[i];
                                        ls[g] += cv;
                                        cnt[g]++;
                                    }
                                }
                            }
                            break;
                        }
                        ColumnVector v = chunk.vectors[col];
                        if (doubleStates[a] != null) {
                            double[] ds = doubleStates[a];
                            if (v instanceof DoubleColumnVector dv && v.validity.allValid) {
                                double[] src = dv.data;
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
                                for (int i = 0; i < n; i++) {
                                    int r = idx != null ? idx[i] : i;
                                    if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                    int g = gids[i];
                                    ds[g] += readAsDouble(v, r);
                                    cnt[g]++;
                                }
                            }
                        } else {
                            long[] ls = longStates[a];
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                int g = gids[i];
                                ls[g] += readAsLong(v, r);
                                cnt[g]++;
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
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                            updateMinMaxRow(a, gids[i], isMin, v, r);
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
                        int blen = strLengths[g][gid];
                        int plen = sv.getLength(row);
                        yield blen == plen && Arrays.equals(
                                strBytes[g], strOffsets[g][gid], strOffsets[g][gid] + blen,
                                sv.getBytesRef(row), sv.getOffset(row), sv.getOffset(row) + plen);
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

        private void storeStringKey(int g, int gid, byte[] src, int off, int len) {
            int pos = strBytesUsed[g];
            if (pos + len > strBytes[g].length) {
                strBytes[g] = Arrays.copyOf(strBytes[g], Math.max(pos + len, strBytes[g].length * 2));
            }
            System.arraycopy(src, off, strBytes[g], pos, len);
            strOffsets[g][gid] = pos;
            strLengths[g][gid] = len;
            strBytesUsed[g] = pos + len;
        }

        private boolean keysEqualTable(int gid, AggTable other, int ogid) {
            for (int g = 0; g < gCount; g++) {
                boolean kNull = keyIsNull[g] != null && keyIsNull[g][gid];
                boolean oNull = other.keyIsNull[g] != null && other.keyIsNull[g][ogid];
                if (kNull || oNull) {
                    if (kNull != oNull) return false;
                    continue;
                }
                boolean eq = switch (groupTypes[g]) {
                    case INTEGER, DATE -> intKeys[g][gid] == other.intKeys[g][ogid];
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
                        yield l1 == l2 && Arrays.equals(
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
            boolean fastOneInt = isOneInt && keyIsNull[0] == null && (other.keyIsNull[0] == null || !other.keyIsNull[0][og]);
            long h = other.hashes[og];
            int s = ((int) h) & slotMask;
            int found = -1;
            while (true) {
                int gid = slots[s];
                if (gid == -1) break;
                if (fastOneInt ? (intKeys[0][gid] == other.intKeys[0][og])
                        : (hashes[gid] == h && keysEqualTable(gid, other, og))) {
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
                for (int g = 0; g < gCount; g++) {
                    if (other.keyIsNull[g] != null && other.keyIsNull[g][og]) {
                        markKeyNull(g, found);
                        continue;
                    }
                    switch (groupTypes[g]) {
                        case INTEGER, DATE -> intKeys[g][found] = other.intKeys[g][og];
                        case BIGINT -> longKeys[g][found] = other.longKeys[g][og];
                        case DOUBLE -> doubleKeys[g][found] = other.doubleKeys[g][og];
                        case BOOLEAN -> boolKeys[g][found] = other.boolKeys[g][og];
                        case VARCHAR -> storeStringKey(g, found, other.strBytes[g], other.strOffsets[g][og], other.strLengths[g][og]);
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
                        countStates[a][gid] += other.countStates[a][ogid];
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
            materializeInto(buf, 0);
            return buf;
        }

        void materializeInto(ColumnarBuffer buf, int baseRow) {
            materializeInto(buf, baseRow, true);
        }

        boolean materializeInto(ColumnarBuffer buf, int baseRow, boolean writeNullsAndStrings) {
            boolean needsPostPass = false;
            for (int g = 0; g < gCount; g++) {
                boolean[] nulls = keyIsNull[g];
                switch (groupTypes[g]) {
                    case INTEGER, DATE -> System.arraycopy(intKeys[g], 0, buf.intCols[g], baseRow, groupCount);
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
                                    buf.appendStringRaw(g, baseRow + r, strBytes[g], strOffsets[g][r], strLengths[g][r]);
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
                switch (spec.func()) {
                    case COUNT_STAR, COUNT -> System.arraycopy(countStates[a], 0, buf.longCols[outCol], baseRow, groupCount);
                    case SUM -> {
                        if (doubleStates[a] != null) {
                            for (int r = 0; r < groupCount; r++) {
                                if (countStates[a][r] == 0) {
                                    if (writeNullsAndStrings) buf.setNull(outCol, baseRow + r);
                                    else needsPostPass = true;
                                } else buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r];
                            }
                        } else {
                            for (int r = 0; r < groupCount; r++) {
                                if (countStates[a][r] == 0) {
                                    if (writeNullsAndStrings) buf.setNull(outCol, baseRow + r);
                                    else needsPostPass = true;
                                } else buf.longCols[outCol][baseRow + r] = longStates[a][r];
                            }
                        }
                    }
                    case AVG -> {
                        for (int r = 0; r < groupCount; r++) {
                            if (countStates[a][r] == 0) {
                                if (writeNullsAndStrings) buf.setNull(outCol, baseRow + r);
                                else needsPostPass = true;
                            } else buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r] / countStates[a][r];
                        }
                    }
                    case MIN, MAX -> {
                        if (aggStrValues[a] != null && !writeNullsAndStrings) {
                            needsPostPass = true;
                            break;
                        }
                        for (int r = 0; r < groupCount; r++) {
                            if (countStates[a][r] == 0) {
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

        void materializeNullsAndStrings(ColumnarBuffer buf, int baseRow) {
            for (int g = 0; g < gCount; g++) {
                boolean[] nulls = keyIsNull[g];
                if (groupTypes[g] == DataType.VARCHAR) {
                    for (int r = 0; r < groupCount; r++) {
                        if (nulls != null && nulls[r]) {
                            buf.setNull(g, baseRow + r);
                            buf.strOffsets[g][baseRow + r] = buf.strBytesUsed[g];
                            buf.strLengths[g][baseRow + r] = 0;
                        } else {
                            buf.appendStringRaw(g, baseRow + r, strBytes[g], strOffsets[g][r], strLengths[g][r]);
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
                for (int r = 0; r < groupCount; r++) {
                    if (countStates[a][r] == 0) {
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
}
