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
    private static final int RADIX_PARTS = 16;
    private static final int RADIX_MASK = RADIX_PARTS - 1;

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
    private final int[] aggArgCols; // -1 for COUNT(*)

    private boolean useRadixOneInt;
    private final List<AggTable[]> radixWorkers = new ArrayList<>();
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
    }

    private static boolean isIntOrDate(DataType t) {
        return t == DataType.INTEGER || t == DataType.DATE;
    }

    @Override
    public LocalSinkState createLocalState(ExecutionContext ctx) {
        if (isOneInt && ctx.threads() > 1) {
            this.useRadixOneInt = true;
            return new RadixOneIntState(ctx.isSimdEnabled());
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
        if (local instanceof RadixOneIntState rs) {
            radixWorkers.add(rs.parts);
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
        if (useRadixOneInt) {
            finalizeRadixOneInt(ctx);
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

    private void finalizeRadixOneInt(ExecutionContext ctx) {
        if (radixWorkers.isEmpty()) {
            this.outputBuffer = new ColumnarBuffer(outputTypes, 0);
            return;
        }
        int numWorkers = radixWorkers.size();
        AggTable[] mergedParts = new AggTable[RADIX_PARTS];
        List<Future<?>> futures = new ArrayList<>(RADIX_PARTS);
        for (int p = 0; p < RADIX_PARTS; p++) {
            final int part = p;
            futures.add(ctx.executor().submit(() -> {
                AggTable acc = null;
                for (int w = 0; w < numWorkers; w++) {
                    AggTable wt = radixWorkers.get(w)[part];
                    if (wt.groupCount == 0) continue;
                    if (acc == null) acc = wt;
                    else acc.mergeFrom(wt);
                }
                mergedParts[part] = acc;
            }));
        }
        HashJoinBuildSink.waitAll(futures);
        radixWorkers.clear();

        int[] offsets = new int[RADIX_PARTS + 1];
        for (int p = 0; p < RADIX_PARTS; p++) {
            offsets[p + 1] = offsets[p] + (mergedParts[p] != null ? mergedParts[p].groupCount : 0);
        }
        int totalGroups = offsets[RADIX_PARTS];
        ColumnarBuffer buf = new ColumnarBuffer(outputTypes, Math.max(1, totalGroups));
        buf.rowCount = totalGroups;
        if (totalGroups > 0) {
            futures.clear();
            for (int p = 0; p < RADIX_PARTS; p++) {
                final AggTable pt = mergedParts[p];
                if (pt == null || pt.groupCount == 0) continue;
                final int base = offsets[p];
                futures.add(ctx.executor().submit(() -> pt.materializeInto(buf, base)));
            }
            HashJoinBuildSink.waitAll(futures);
        }
        this.outputBuffer = buf;
    }

    public ColumnarBuffer outputBuffer() {
        return outputBuffer;
    }

    /**
     * Thread-local 16-way radix-partitioned ONE_INT aggregator.
     * Each partition stays small and L2-cache-hot during insert and merges in parallel!
     */
    private final class RadixOneIntState implements LocalSinkState {
        final AggTable[] parts = new AggTable[RADIX_PARTS];
        final int[] partRowIdx = new int[VectorConstants.STANDARD_VECTOR_SIZE];
        final int[] partGid = new int[VectorConstants.STANDARD_VECTOR_SIZE];
        final int[] partCounts = new int[RADIX_PARTS];
        final int[] partOffsets = new int[RADIX_PARTS];

        RadixOneIntState(boolean simd) {
            for (int p = 0; p < RADIX_PARTS; p++) {
                parts[p] = new AggTable(256, simd);
            }
        }

        @Override
        public void sink(DataChunk chunk) {
            int n = chunk.size();
            if (n == 0) return;
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] keyData = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
            Arrays.fill(partCounts, 0);

            // Fast two-pass scatter into 16 L2-friendly partitions
            if (idx == null) {
                for (int i = 0; i < n; i++) {
                    int h = HashJoinTable.mix32(keyData[i]);
                    partCounts[(h >>> 24) & RADIX_MASK]++;
                }
            } else {
                for (int i = 0; i < n; i++) {
                    int h = HashJoinTable.mix32(keyData[idx[i]]);
                    partCounts[(h >>> 24) & RADIX_MASK]++;
                }
            }

            int pos = 0;
            for (int p = 0; p < RADIX_PARTS; p++) {
                partOffsets[p] = pos;
                pos += partCounts[p];
            }
            int[] writePos = Arrays.copyOf(partOffsets, RADIX_PARTS);

            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                int k = keyData[r];
                int h = HashJoinTable.mix32(k);
                int p = (h >>> 24) & RADIX_MASK;
                int slot = writePos[p]++;
                partRowIdx[slot] = r;
                partGid[slot] = parts[p].lookupOrInsertOneInt(k, h);
            }

            // Accumulate per partition in tight sequential loops
            for (int p = 0; p < RADIX_PARTS; p++) {
                int cnt = partCounts[p];
                if (cnt == 0) continue;
                int off = partOffsets[p];
                parts[p].accumulateBatchSlice(chunk, partRowIdx, partGid, off, cnt);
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

        // Agg states (SoA)
        double[][] doubleStates;
        long[][] longStates;
        long[][] countStates;
        int[][] intStates;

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
                }
            }
            for (int a = 0; a < aCount; a++) {
                countStates[a] = Arrays.copyOf(countStates[a], newCap);
                if (doubleStates[a] != null) doubleStates[a] = Arrays.copyOf(doubleStates[a], newCap);
                if (longStates[a] != null) longStates[a] = Arrays.copyOf(longStates[a], newCap);
                if (intStates[a] != null) intStates[a] = Arrays.copyOf(intStates[a], newCap);
            }
            capacity = newCap;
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
                } else if (fn == BoundExpr.AggSpec.AggFunc.MAX) {
                    if (doubleStates[a] != null) doubleStates[a][gid] = Double.NEGATIVE_INFINITY;
                    else if (longStates[a] != null) longStates[a][gid] = Long.MIN_VALUE;
                    else if (intStates[a] != null) intStates[a][gid] = Integer.MIN_VALUE;
                } else {
                    if (doubleStates[a] != null) doubleStates[a][gid] = 0.0;
                    if (longStates[a] != null) longStates[a][gid] = 0L;
                }
            }
        }

        int lookupOrInsertOneInt(int k, int h) {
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
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
            int[] d1 = ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;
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
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] d0 = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
            int[] d1 = ((IntColumnVector) chunk.vectors[groupKeyCols[1]]).data;
            int[] d2 = ((IntColumnVector) chunk.vectors[groupKeyCols[2]]).data;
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
            if (!sv0.isDictionaryEncoded || !sv0.validity.allValid || sv0.dictSize > 4096) {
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
            if (!sv0.isDictionaryEncoded || !sv1.isDictionaryEncoded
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
                        ColumnVector v = chunk.vectors[col];
                        if (v.validity.allValid) countStates[a][0] += n;
                        else {
                            long c = 0;
                            for (int i = 0; i < n; i++) if (v.validity.isValid(idx != null ? idx[i] : i)) c++;
                            countStates[a][0] += c;
                        }
                    }
                    case SUM, AVG -> {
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
                        ColumnVector v = chunk.vectors[col];
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                            countStates[a][0]++;
                            if (doubleStates[a] != null) {
                                double x = ((DoubleColumnVector) v).data[r];
                                if (isMin ? x < doubleStates[a][0] : x > doubleStates[a][0]) doubleStates[a][0] = x;
                            } else if (longStates[a] != null) {
                                long x = ((LongColumnVector) v).data[r];
                                if (isMin ? x < longStates[a][0] : x > longStates[a][0]) longStates[a][0] = x;
                            } else {
                                int x = ((IntColumnVector) v).data[r];
                                if (isMin ? x < intStates[a][0] : x > intStates[a][0]) intStates[a][0] = x;
                            }
                        }
                    }
                }
            }
        }

        private void sinkOneInt(DataChunk chunk, int n) {
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] keyData = ((IntColumnVector) chunk.vectors[groupKeyCols[0]]).data;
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

        void accumulateBatchSlice(DataChunk chunk, int[] rowIdx, int[] partGids, int off, int cnt) {
            int end = off + cnt;
            for (int a = 0; a < aCount; a++) {
                BoundExpr.AggSpec spec = aggs.get(a);
                int col = aggArgCols[a];
                long[] cntArr = countStates[a];
                switch (spec.func()) {
                    case COUNT_STAR -> {
                        for (int i = off; i < end; i++) cntArr[partGids[i]]++;
                    }
                    case COUNT -> {
                        ColumnVector v = chunk.vectors[col];
                        if (v.validity.allValid) {
                            for (int i = off; i < end; i++) cntArr[partGids[i]]++;
                        } else {
                            for (int i = off; i < end; i++) {
                                if (v.validity.isValid(rowIdx[i])) cntArr[partGids[i]]++;
                            }
                        }
                    }
                    case SUM, AVG -> {
                        ColumnVector v = chunk.vectors[col];
                        if (doubleStates[a] != null) {
                            double[] ds = doubleStates[a];
                            if (v instanceof DoubleColumnVector dv && v.validity.allValid) {
                                double[] src = dv.data;
                                for (int i = off; i < end; i++) {
                                    int g = partGids[i];
                                    ds[g] += src[rowIdx[i]];
                                    cntArr[g]++;
                                }
                            } else {
                                for (int i = off; i < end; i++) {
                                    int r = rowIdx[i];
                                    if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                    int g = partGids[i];
                                    ds[g] += readAsDouble(v, r);
                                    cntArr[g]++;
                                }
                            }
                        } else {
                            long[] ls = longStates[a];
                            for (int i = off; i < end; i++) {
                                int r = rowIdx[i];
                                if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                                int g = partGids[i];
                                ls[g] += readAsLong(v, r);
                                cntArr[g]++;
                            }
                        }
                    }
                    case MIN, MAX -> {
                        boolean isMin = spec.func() == BoundExpr.AggSpec.AggFunc.MIN;
                        ColumnVector v = chunk.vectors[col];
                        for (int i = off; i < end; i++) {
                            int r = rowIdx[i];
                            if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                            int g = partGids[i];
                            cntArr[g]++;
                            if (doubleStates[a] != null) {
                                double x = ((DoubleColumnVector) v).data[r];
                                if (isMin ? x < doubleStates[a][g] : x > doubleStates[a][g]) doubleStates[a][g] = x;
                            } else if (longStates[a] != null) {
                                long x = ((LongColumnVector) v).data[r];
                                if (isMin ? x < longStates[a][g] : x > longStates[a][g]) longStates[a][g] = x;
                            } else {
                                int x = ((IntColumnVector) v).data[r];
                                if (isMin ? x < intStates[a][g] : x > intStates[a][g]) intStates[a][g] = x;
                            }
                        }
                    }
                }
            }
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
                        ColumnVector v = chunk.vectors[col];
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            if (!v.validity.allValid && !v.validity.isValid(r)) continue;
                            int g = gids[i];
                            cnt[g]++;
                            if (doubleStates[a] != null) {
                                double x = ((DoubleColumnVector) v).data[r];
                                if (isMin ? x < doubleStates[a][g] : x > doubleStates[a][g]) doubleStates[a][g] = x;
                            } else if (longStates[a] != null) {
                                long x = ((LongColumnVector) v).data[r];
                                if (isMin ? x < longStates[a][g] : x > longStates[a][g]) longStates[a][g] = x;
                            } else {
                                int x = ((IntColumnVector) v).data[r];
                                if (isMin ? x < intStates[a][g] : x > intStates[a][g]) intStates[a][g] = x;
                            }
                        }
                    }
                }
            }
        }

        private long hashChunkKeys(DataChunk chunk, int row) {
            long h = 0xcbf29ce484222325L;
            for (int g = 0; g < gCount; g++) {
                ColumnVector v = chunk.vectors[groupKeyCols[g]];
                long kh = switch (groupTypes[g]) {
                    case INTEGER, DATE -> HashJoinTable.mix64(((IntColumnVector) v).data[row]);
                    case BIGINT -> HashJoinTable.mix64(((LongColumnVector) v).data[row]);
                    case DOUBLE -> HashJoinTable.mix64(Double.doubleToRawLongBits(((DoubleColumnVector) v).data[row]));
                    case BOOLEAN -> ((BooleanColumnVector) v).data[row];
                    case VARCHAR -> {
                        StringColumnVector sv = (StringColumnVector) v;
                        yield StringColumnVector.hashBytes(sv.getBytesRef(row), sv.getOffset(row), sv.getLength(row));
                    }
                };
                h = HashJoinTable.mix64(h ^ kh);
            }
            return h;
        }

        private boolean keysEqualChunk(int gid, DataChunk chunk, int row) {
            for (int g = 0; g < gCount; g++) {
                ColumnVector v = chunk.vectors[groupKeyCols[g]];
                boolean eq = switch (groupTypes[g]) {
                    case INTEGER, DATE -> intKeys[g][gid] == ((IntColumnVector) v).data[row];
                    case BIGINT -> longKeys[g][gid] == ((LongColumnVector) v).data[row];
                    case DOUBLE -> doubleKeys[g][gid] == ((DoubleColumnVector) v).data[row];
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
                boolean eq = switch (groupTypes[g]) {
                    case INTEGER, DATE -> intKeys[g][gid] == other.intKeys[g][ogid];
                    case BIGINT -> longKeys[g][gid] == other.longKeys[g][ogid];
                    case DOUBLE -> doubleKeys[g][gid] == other.doubleKeys[g][ogid];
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
                long h = other.hashes[og];
                int s = ((int) h) & slotMask;
                int found = -1;
                while (true) {
                    int gid = slots[s];
                    if (gid == -1) break;
                    if (isOneInt ? (intKeys[0][gid] == other.intKeys[0][og])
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
                    case MIN -> {
                        if (other.countStates[a][ogid] == 0) break;
                        countStates[a][gid] += other.countStates[a][ogid];
                        if (doubleStates[a] != null) doubleStates[a][gid] = Math.min(doubleStates[a][gid], other.doubleStates[a][ogid]);
                        else if (longStates[a] != null) longStates[a][gid] = Math.min(longStates[a][gid], other.longStates[a][ogid]);
                        else if (intStates[a] != null) intStates[a][gid] = Math.min(intStates[a][gid], other.intStates[a][ogid]);
                    }
                    case MAX -> {
                        if (other.countStates[a][ogid] == 0) break;
                        countStates[a][gid] += other.countStates[a][ogid];
                        if (doubleStates[a] != null) doubleStates[a][gid] = Math.max(doubleStates[a][gid], other.doubleStates[a][ogid]);
                        else if (longStates[a] != null) longStates[a][gid] = Math.max(longStates[a][gid], other.longStates[a][ogid]);
                        else if (intStates[a] != null) intStates[a][gid] = Math.max(intStates[a][gid], other.intStates[a][ogid]);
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
            for (int g = 0; g < gCount; g++) {
                switch (groupTypes[g]) {
                    case INTEGER, DATE -> System.arraycopy(intKeys[g], 0, buf.intCols[g], baseRow, groupCount);
                    case BIGINT -> System.arraycopy(longKeys[g], 0, buf.longCols[g], baseRow, groupCount);
                    case DOUBLE -> System.arraycopy(doubleKeys[g], 0, buf.doubleCols[g], baseRow, groupCount);
                    case BOOLEAN -> System.arraycopy(boolKeys[g], 0, buf.boolCols[g], baseRow, groupCount);
                    case VARCHAR -> {
                        for (int r = 0; r < groupCount; r++) {
                            buf.appendStringRaw(g, baseRow + r, strBytes[g], strOffsets[g][r], strLengths[g][r]);
                        }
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
                                if (countStates[a][r] == 0) buf.setNull(outCol, baseRow + r);
                                else buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r];
                            }
                        } else {
                            for (int r = 0; r < groupCount; r++) {
                                if (countStates[a][r] == 0) buf.setNull(outCol, baseRow + r);
                                else buf.longCols[outCol][baseRow + r] = longStates[a][r];
                            }
                        }
                    }
                    case AVG -> {
                        for (int r = 0; r < groupCount; r++) {
                            if (countStates[a][r] == 0) buf.setNull(outCol, baseRow + r);
                            else buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r] / countStates[a][r];
                        }
                    }
                    case MIN, MAX -> {
                        for (int r = 0; r < groupCount; r++) {
                            if (countStates[a][r] == 0) buf.setNull(outCol, baseRow + r);
                            else if (doubleStates[a] != null) buf.doubleCols[outCol][baseRow + r] = doubleStates[a][r];
                            else if (longStates[a] != null) buf.longCols[outCol][baseRow + r] = longStates[a][r];
                            else buf.intCols[outCol][baseRow + r] = intStates[a][r];
                        }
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
