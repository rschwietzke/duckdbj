package com.duckdbj.exec;

import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.DoubleColumnVector;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.StringColumnVector;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Future;

/**
 * High-performance HashJoin hash table with specialized layouts:
 *  - Mode DIRECT_INT: O(1) direct-indexed array for dense unique INTEGER/DATE keys (zero hashing!)
 *  - Mode INT_KEY: single INTEGER/DATE key + optional 64-bit word Bloom filter + min/max range filter
 *  - Mode LONG_KEY: single BIGINT key OR packed 2x INT composite key + Bloom filter + min/max range filter
 *  - Mode GENERAL: arbitrary multi-column keys (including VARCHAR)
 * Uses parallel disjoint-bucket linking when n >= 32,768 and threads > 1.
 */
public final class HashJoinTable {
    public enum Mode { DIRECT_INT, INT_KEY, LONG_KEY, STR_KEY, GENERAL }

    public Mode mode;
    public final DataType[] buildTypes;
    public final int[] buildKeyCols;
    public final ColumnarBuffer payload;

    // Direct-index array for unique dense integer keys
    public int[] directRow;

    // Hash bucket chains
    public int[] head;
    public int[] next;
    public int mask;

    // Specialized key arrays & min/max + Bloom filter
    public int[] intKeys;
    public long[] longKeys;
    public long[] strHashes;
    public long[] openIntTable; // packed (key << 32) | (row & 0xFFFFFFFFL); -1L empty sentinel
    public boolean uniqueIntKeys;
    public int minInt = Integer.MAX_VALUE;
    public int maxInt = Integer.MIN_VALUE;
    public long minLong = Long.MAX_VALUE;
    public long maxLong = Long.MIN_VALUE;
    public long[] bloom; // 64-bit word Bloom filter
    public int bloomMask;
    public boolean useBloom;
    public int validKeyCount;
    private volatile long[] directBitset;

    public long[] getOrBuildDirectBitset() {
        if (mode != Mode.DIRECT_INT || directRow == null || directRow.length > 8_388_608) {
            return null;
        }
        long[] existing = directBitset;
        if (existing != null) {
            return existing;
        }
        int[] dr = directRow;
        long[] bits = new long[(dr.length + 63) >>> 6];
        for (int i = 0; i < dr.length; i++) {
            if (dr[i] != -1) {
                bits[i >>> 6] |= (1L << (i & 63));
            }
        }
        this.directBitset = bits;
        return bits;
    }

    // Optional per-column dictionaries for low-cardinality (<= 8192 distinct) build VARCHAR payload columns
    public byte[][][] buildDictValues;
    public int[][] buildDictCodes;

    public HashJoinTable(DataType[] buildTypes, int[] buildKeyCols, ColumnarBuffer payload, boolean useBloom) {
        this(buildTypes, buildKeyCols, payload, useBloom, null);
    }

    public HashJoinTable(DataType[] buildTypes, int[] buildKeyCols, ColumnarBuffer payload,
                         boolean useBloom, ExecutionContext ctx) {
        this(buildTypes, buildKeyCols, payload, useBloom, ctx, true, true, null);
    }

    HashJoinTable(DataType[] buildTypes, int[] buildKeyCols, ColumnarBuffer payload,
                  boolean useBloom, ExecutionContext ctx, boolean isGracePartition) {
        this(buildTypes, buildKeyCols, payload, useBloom, ctx, !isGracePartition, !isGracePartition, null);
    }

    HashJoinTable(DataType[] buildTypes, int[] buildKeyCols, ColumnarBuffer payload,
                  boolean useBloom, ExecutionContext ctx,
                  boolean allowDirectInt, boolean buildPayloadDicts, long[] reusableOpenIntTable) {
        this.buildTypes = buildTypes;
        this.buildKeyCols = buildKeyCols;
        this.payload = payload;
        this.useBloom = useBloom;

        if (buildKeyCols.length == 1 && isIntOrDate(buildTypes[buildKeyCols[0]])) {
            this.mode = Mode.INT_KEY;
        } else if (buildKeyCols.length == 1 && buildTypes[buildKeyCols[0]] == DataType.BIGINT) {
            this.mode = Mode.LONG_KEY;
        } else if (buildKeyCols.length == 1 && buildTypes[buildKeyCols[0]] == DataType.VARCHAR) {
            this.mode = Mode.STR_KEY;
        } else if (buildKeyCols.length == 2
                && isIntOrDate(buildTypes[buildKeyCols[0]])
                && isIntOrDate(buildTypes[buildKeyCols[1]])) {
            this.mode = Mode.LONG_KEY;
        } else {
            this.mode = Mode.GENERAL;
        }
        buildIndex(ctx, allowDirectInt, reusableOpenIntTable);
        if (buildPayloadDicts) {
            buildPayloadDictionaries();
        }
    }

    private static boolean isIntOrDate(DataType t) {
        return t == DataType.INTEGER || t == DataType.DATE;
    }

    private boolean tryBuildDirectInt(int n, ExecutionContext ctx) {
        int kc = buildKeyCols[0];
        int[] kCol = payload.intCols[kc];
        boolean hasNulls = payload.nullBits[kc] != null;
        int min = Integer.MAX_VALUE;
        int max = Integer.MIN_VALUE;
        int valid = 0;
        int threads = (ctx != null && n >= 65_536) ? Math.min(ctx.threads(), 8) : 1;
        if (threads <= 1) {
            for (int r = 0; r < n; r++) {
                if (hasNulls && !payload.isValid(kc, r)) continue;
                int k = kCol[r];
                if (k < min) min = k;
                if (k > max) max = k;
                valid++;
            }
        } else {
            int[] lMin = new int[threads];
            int[] lMax = new int[threads];
            int[] lValid = new int[threads];
            Arrays.fill(lMin, Integer.MAX_VALUE);
            Arrays.fill(lMax, Integer.MIN_VALUE);
            int chunk = (n + threads - 1) / threads;
            List<Future<?>> fs = new ArrayList<>(threads);
            for (int t = 0; t < threads; t++) {
                final int tid = t;
                final int s = t * chunk;
                final int e = Math.min(n, s + chunk);
                if (s >= e) break;
                fs.add(ctx.executor().submit(() -> {
                    int mn = Integer.MAX_VALUE, mx = Integer.MIN_VALUE, vc = 0;
                    for (int r = s; r < e; r++) {
                        if (hasNulls && !payload.isValid(kc, r)) continue;
                        int k = kCol[r];
                        if (k < mn) mn = k;
                        if (k > mx) mx = k;
                        vc++;
                    }
                    lMin[tid] = mn;
                    lMax[tid] = mx;
                    lValid[tid] = vc;
                }));
            }
            HashJoinBuildSink.waitAll(fs);
            for (int t = 0; t < threads; t++) {
                if (lMin[t] < min) min = lMin[t];
                if (lMax[t] > max) max = lMax[t];
                valid += lValid[t];
            }
        }
        if (valid == 0) {
            return false;
        }
        this.minInt = min;
        this.maxInt = max;
        this.intKeys = kCol;
        this.validKeyCount = valid;

        long range = (long) max - (long) min + 1L;
        long maxAllowed = Math.min(16_000_000L, Math.max(262_144L, (long) valid * 32L));
        if (ctx != null) {
            maxAllowed = Math.min(maxAllowed, Math.max(262_144L, ctx.operatorSpillThresholdBytes() / 8L));
        }
        if (range <= 0 || range > maxAllowed) {
            return false;
        }
        int rLen = (int) range;
        int[] direct = new int[rLen];
        if (ctx != null && ctx.threads() > 1 && rLen >= 262_144) {
            int ft = Math.min(ctx.threads(), 8);
            int chunk = (rLen + ft - 1) / ft;
            List<Future<?>> fs = new ArrayList<>(ft);
            for (int t = 0; t < ft; t++) {
                final int s = t * chunk;
                final int e = Math.min(rLen, s + chunk);
                if (s >= e) break;
                fs.add(ctx.executor().submit(() -> Arrays.fill(direct, s, e, -1)));
            }
            HashJoinBuildSink.waitAll(fs);
        } else {
            Arrays.fill(direct, -1);
        }
        for (int r = 0; r < n; r++) {
            if (hasNulls && !payload.isValid(kc, r)) continue;
            int idx = kCol[r] - min;
            if (direct[idx] != -1) {
                // Duplicate key -> fall back to chained INT_KEY
                return false;
            }
            direct[idx] = r;
        }
        this.directRow = direct;
        this.mode = Mode.DIRECT_INT;
        this.useBloom = false;
        return true;
    }

    private void buildIndex(ExecutionContext ctx, boolean allowDirectInt, long[] reusableOpenIntTable) {
        int n = payload.rowCount;
        if (n == 0) {
            this.head = new int[16];
            Arrays.fill(head, -1);
            this.next = new int[0];
            this.mask = 15;
            this.useBloom = false;
            return;
        }

        // Try zero-hash DIRECT_INT lookup for dense unique integer/date keys
        if (allowDirectInt && mode == Mode.INT_KEY && tryBuildDirectInt(n, ctx)) {
            return;
        }

        int threads = (ctx != null && n >= 32_768) ? Math.min(ctx.threads(), 8) : 1;
        int buckets = Math.max(16, Integer.highestOneBit(Math.max(1, n * 2 - 1)) << 1);
        this.mask = buckets - 1;

        // Size Bloom filter (~16 bits per build row, min 1024 bits, power-of-2 longs)
        if (useBloom && mode != Mode.GENERAL) {
            int bloomLongs = Math.max(16, Integer.highestOneBit(Math.max(1, (n / 2) - 1)) << 1);
            bloomLongs = Math.min(bloomLongs, 1 << 20); // cap at 8 MB
            this.bloom = new long[bloomLongs];
            this.bloomMask = bloomLongs - 1;
        } else {
            this.useBloom = false;
        }

        if (mode == Mode.INT_KEY && threads <= 1) {
            buildOpenIntKey(n, buckets, reusableOpenIntTable);
            return;
        }

        this.head = new int[buckets];
        Arrays.fill(head, -1);
        this.next = new int[n];

        switch (mode) {
            case INT_KEY -> buildIntKey(n, buckets, threads, ctx);
            case LONG_KEY -> buildLongKey(n, buckets, threads, ctx);
            case STR_KEY -> buildStrKey(n, threads, ctx);
            case GENERAL -> {
                for (int r = 0; r < n; r++) {
                    if (anyNull(r)) {
                        next[r] = -1;
                        continue;
                    }
                    long h = hashBuildRow(r);
                    int b = ((int) h) & mask;
                    next[r] = head[b];
                    head[b] = r;
                }
            }
            case DIRECT_INT -> throw new IllegalStateException();
        }
    }

    private void buildOpenIntKey(int n, int buckets, long[] reusableOpenIntTable) {
        int kc = buildKeyCols[0];
        int[] kCol = payload.intCols[kc];
        this.intKeys = kCol;
        boolean hasNulls = payload.nullBits[kc] != null;

        long[] table;
        if (reusableOpenIntTable != null && reusableOpenIntTable.length >= buckets) {
            table = reusableOpenIntTable;
            Arrays.fill(table, 0, buckets, -1L);
        } else {
            table = new long[buckets];
            Arrays.fill(table, -1L);
        }
        int m = buckets - 1;
        int min = Integer.MAX_VALUE;
        int max = Integer.MIN_VALUE;
        int valid = 0;
        boolean unique = true;
        boolean bloomOn = this.useBloom;
        long[] bl = this.bloom;
        int bMask = this.bloomMask;

        for (int r = 0; r < n; r++) {
            if (hasNulls && !payload.isValid(kc, r)) {
                continue;
            }
            int k = kCol[r];
            if (k < min) min = k;
            if (k > max) max = k;
            valid++;
            int h = mix32(k);
            int slot = h & m;
            while (true) {
                long cur = table[slot];
                if (cur == -1L) {
                    table[slot] = (((long) k) << 32) | (r & 0xFFFFFFFFL);
                    break;
                }
                if ((int) (cur >>> 32) == k) {
                    unique = false;
                }
                slot = (slot + 1) & m;
            }
            if (bloomOn) {
                int word = h & bMask;
                bl[word] |= (1L << (h >>> 26)) | (1L << ((h >>> 20) & 63));
            }
        }
        this.openIntTable = table;
        this.uniqueIntKeys = unique;
        this.minInt = min;
        this.maxInt = max;
        this.validKeyCount = valid;
    }

    public static int radixPartitionShift(int buckets, int bloomLen, int parts, boolean useBloom) {
        int pLog = Integer.numberOfTrailingZeros(parts);
        if (useBloom && bloomLen >= parts * 8 && bloomLen <= buckets) {
            return Integer.numberOfTrailingZeros(bloomLen) - pLog;
        }
        return Math.max(0, Integer.numberOfTrailingZeros(buckets) - pLog);
    }

    private void buildStrKey(int n, int threads, ExecutionContext ctx) {
        int kc = buildKeyCols[0];
        byte[] sb = payload.strBytes[kc];
        int[] so = payload.strOffsets[kc];
        int[] sl = payload.strLengths[kc];
        boolean hasNulls = payload.nullBits[kc] != null;
        long[] sh = new long[n];
        this.strHashes = sh;

        if (threads <= 1) {
            for (int r = 0; r < n; r++) {
                if (hasNulls && !payload.isValid(kc, r)) {
                    next[r] = -1;
                    continue;
                }
                long h = StringColumnVector.hashBytes(sb, so[r], sl[r]);
                sh[r] = h;
                int b = ((int) h) & mask;
                next[r] = head[b];
                head[b] = r;
                if (useBloom) {
                    int word = ((int) h) & bloomMask;
                    bloom[word] |= (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                }
            }
            return;
        }

        int parts = Integer.highestOneBit(threads);
        if (parts < 2) {
            buildStrKey(n, 1, null);
            return;
        }
        int buckets = head.length;
        final boolean parallelBloom = useBloom && bloom != null && bloom.length >= parts * 8 && bloom.length <= buckets;
        final int pShift = radixPartitionShift(buckets, bloom != null ? bloom.length : 0, parts, parallelBloom);
        int pMask = parts - 1;
        int[][] counts = new int[threads][parts];
        int chunk = (n + threads - 1) / threads;
        List<Future<?>> fs = new ArrayList<>(threads);
        for (int t = 0; t < threads; t++) {
            final int tid = t;
            final int start = t * chunk;
            final int end = Math.min(n, start + chunk);
            if (start >= end) break;
            fs.add(ctx.executor().submit(() -> {
                int[] lc = counts[tid];
                for (int r = start; r < end; r++) {
                    if (hasNulls && !payload.isValid(kc, r)) {
                        next[r] = -1;
                        continue;
                    }
                    long h = StringColumnVector.hashBytes(sb, so[r], sl[r]);
                    sh[r] = h;
                    lc[(((int) h) >>> pShift) & pMask]++;
                }
            }));
        }
        HashJoinBuildSink.waitAll(fs);

        int[] partStart = new int[parts + 1];
        int[][] offsets = new int[threads][parts];
        int totalValid = 0;
        for (int p = 0; p < parts; p++) {
            partStart[p] = totalValid;
            for (int t = 0; t < threads; t++) {
                offsets[t][p] = totalValid;
                totalValid += counts[t][p];
            }
        }
        partStart[parts] = totalValid;
        int[] partRows = new int[totalValid];
        fs.clear();
        for (int t = 0; t < threads; t++) {
            final int tid = t;
            final int start = t * chunk;
            final int end = Math.min(n, start + chunk);
            if (start >= end) break;
            fs.add(ctx.executor().submit(() -> {
                int[] lo = offsets[tid];
                for (int r = start; r < end; r++) {
                    if (hasNulls && !payload.isValid(kc, r)) continue;
                    partRows[lo[(((int) sh[r]) >>> pShift) & pMask]++] = r;
                }
            }));
        }
        HashJoinBuildSink.waitAll(fs);

        fs.clear();
        for (int p = 0; p < parts; p++) {
            final int s = partStart[p];
            final int e = partStart[p + 1];
            fs.add(ctx.executor().submit(() -> {
                for (int idx = s; idx < e; idx++) {
                    int r = partRows[idx];
                    long h = sh[r];
                    int b = ((int) h) & mask;
                    next[r] = head[b];
                    head[b] = r;
                    if (parallelBloom) {
                        int word = ((int) h) & bloomMask;
                        bloom[word] |= (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                    }
                }
            }));
        }
        HashJoinBuildSink.waitAll(fs);
        if (useBloom && !parallelBloom) {
            for (int i = 0; i < totalValid; i++) {
                long h = sh[partRows[i]];
                int word = ((int) h) & bloomMask;
                bloom[word] |= (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
            }
        }
    }

    private boolean isBuildKeyCol(int col) {
        for (int kc : buildKeyCols) {
            if (kc == col) return true;
        }
        return false;
    }

    private void buildPayloadDictionaries() {
        int n = payload.rowCount;
        int cols = buildTypes.length;
        this.buildDictValues = new byte[cols][][];
        this.buildDictCodes = new int[cols][];
        if (n == 0) return;

        final int maxDict = 8192;
        final int tableSize = 16384;
        final int tableMask = tableSize - 1;
        int[] slots = null;
        int[] repRow = null;
        long[] repHash = null;

        for (int c = 0; c < cols; c++) {
            if (buildTypes[c] != DataType.VARCHAR) continue;
            byte[] sb = payload.strBytes[c];
            int[] so = payload.strOffsets[c];
            int[] sl = payload.strLengths[c];
            boolean hasNulls = payload.nullBits[c] != null;

            if (slots == null) {
                slots = new int[tableSize];
                repRow = new int[maxDict];
                repHash = new long[maxDict];
            }
            Arrays.fill(slots, -1);
            int[] codes = new int[n];
            int dictSize = 0;
            boolean aborted = false;

            for (int r = 0; r < n; r++) {
                if (hasNulls && !payload.isValid(c, r)) {
                    codes[r] = -1;
                    continue;
                }
                int off = so[r];
                int len = sl[r];
                long h = StringColumnVector.hashBytes(sb, off, len);
                int s = ((int) h) & tableMask;
                int found = -1;
                while (true) {
                    int code = slots[s];
                    if (code == -1) break;
                    int rr = repRow[code];
                    if (repHash[code] == h && sl[rr] == len
                            && Arrays.equals(sb, so[rr], so[rr] + len, sb, off, off + len)) {
                        found = code;
                        break;
                    }
                    s = (s + 1) & tableMask;
                }
                if (found == -1) {
                    if (dictSize >= maxDict) {
                        aborted = true;
                        break;
                    }
                    found = dictSize++;
                    slots[s] = found;
                    repRow[found] = r;
                    repHash[found] = h;
                }
                codes[r] = found;
            }
            if (!aborted && dictSize > 0) {
                byte[][] dict = new byte[dictSize][];
                for (int d = 0; d < dictSize; d++) {
                    int rr = repRow[d];
                    dict[d] = Arrays.copyOfRange(sb, so[rr], so[rr] + sl[rr]);
                }
                this.buildDictValues[c] = dict;
                this.buildDictCodes[c] = codes;
                // Release duplicate flat string storage for non-key columns now served via buildDictValues/Codes
                if (!isBuildKeyCol(c)) {
                    payload.strBytes[c] = null;
                    payload.strOffsets[c] = null;
                    payload.strLengths[c] = null;
                }
            }
        }
    }

    private void buildIntKey(int n, int buckets, int threads, ExecutionContext ctx) {
        int kc = buildKeyCols[0];
        int[] kCol = payload.intCols[kc];
        this.intKeys = kCol;
        boolean hasNulls = payload.nullBits[kc] != null;

        if (threads <= 1) {
            int min = Integer.MAX_VALUE;
            int max = Integer.MIN_VALUE;
            int valid = 0;
            for (int r = 0; r < n; r++) {
                if (hasNulls && !payload.isValid(kc, r)) {
                    next[r] = -1;
                    continue;
                }
                int k = kCol[r];
                if (k < min) min = k;
                if (k > max) max = k;
                valid++;
                int h = mix32(k);
                int b = h & mask;
                next[r] = head[b];
                head[b] = r;
                if (useBloom) {
                    int word = h & bloomMask;
                    bloom[word] |= (1L << (h >>> 26)) | (1L << ((h >>> 20) & 63));
                }
            }
            this.minInt = min;
            this.maxInt = max;
            this.validKeyCount = valid;
            return;
        }

        int parts = Integer.highestOneBit(threads);
        if (parts < 2) {
            buildIntKey(n, buckets, 1, null);
            return;
        }
        final boolean parallelBloom = useBloom && bloom != null && bloom.length >= parts * 8 && bloom.length <= buckets;
        final int pShift = radixPartitionShift(buckets, bloom != null ? bloom.length : 0, parts, parallelBloom);
        int pMask = parts - 1;
        int[] hashes = new int[n];
        int[] localMin = new int[threads];
        int[] localMax = new int[threads];
        Arrays.fill(localMin, Integer.MAX_VALUE);
        Arrays.fill(localMax, Integer.MIN_VALUE);
        int[][] counts = new int[threads][parts];
        int chunk = (n + threads - 1) / threads;
        List<Future<?>> futures = new ArrayList<>(threads);
        for (int t = 0; t < threads; t++) {
            final int tid = t;
            final int start = t * chunk;
            final int end = Math.min(n, start + chunk);
            if (start >= end) break;
            futures.add(ctx.executor().submit(() -> {
                int mn = Integer.MAX_VALUE, mx = Integer.MIN_VALUE;
                int[] lc = counts[tid];
                for (int r = start; r < end; r++) {
                    if (hasNulls && !payload.isValid(kc, r)) {
                        next[r] = -1;
                        continue;
                    }
                    int k = kCol[r];
                    if (k < mn) mn = k;
                    if (k > mx) mx = k;
                    int h = mix32(k);
                    hashes[r] = h;
                    lc[(h >>> pShift) & pMask]++;
                }
                localMin[tid] = mn;
                localMax[tid] = mx;
            }));
        }
        HashJoinBuildSink.waitAll(futures);
        int min = Integer.MAX_VALUE, max = Integer.MIN_VALUE;
        for (int t = 0; t < threads; t++) {
            if (localMin[t] < min) min = localMin[t];
            if (localMax[t] > max) max = localMax[t];
        }
        this.minInt = min;
        this.maxInt = max;

        int[] partStart = new int[parts + 1];
        int[][] offsets = new int[threads][parts];
        int totalValid = 0;
        for (int p = 0; p < parts; p++) {
            partStart[p] = totalValid;
            for (int t = 0; t < threads; t++) {
                offsets[t][p] = totalValid;
                totalValid += counts[t][p];
            }
        }
        partStart[parts] = totalValid;
        this.validKeyCount = totalValid;
        int[] partRows = new int[totalValid];
        futures.clear();
        for (int t = 0; t < threads; t++) {
            final int tid = t;
            final int start = t * chunk;
            final int end = Math.min(n, start + chunk);
            if (start >= end) break;
            futures.add(ctx.executor().submit(() -> {
                int[] lo = offsets[tid];
                for (int r = start; r < end; r++) {
                    if (hasNulls && !payload.isValid(kc, r)) continue;
                    partRows[lo[(hashes[r] >>> pShift) & pMask]++] = r;
                }
            }));
        }
        HashJoinBuildSink.waitAll(futures);

        futures.clear();
        for (int p = 0; p < parts; p++) {
            final int s = partStart[p];
            final int e = partStart[p + 1];
            futures.add(ctx.executor().submit(() -> {
                for (int idx = s; idx < e; idx++) {
                    int r = partRows[idx];
                    int h = hashes[r];
                    int b = h & mask;
                    next[r] = head[b];
                    head[b] = r;
                    if (parallelBloom) {
                        int word = h & bloomMask;
                        bloom[word] |= (1L << (h >>> 26)) | (1L << ((h >>> 20) & 63));
                    }
                }
            }));
        }
        HashJoinBuildSink.waitAll(futures);
        if (useBloom && !parallelBloom) {
            for (int i = 0; i < totalValid; i++) {
                int h = hashes[partRows[i]];
                int word = h & bloomMask;
                bloom[word] |= (1L << (h >>> 26)) | (1L << ((h >>> 20) & 63));
            }
        }
    }

    private void buildLongKey(int n, int buckets, int threads, ExecutionContext ctx) {
        long[] keys;
        if (buildKeyCols.length == 1) {
            keys = payload.longCols[buildKeyCols[0]];
        } else {
            int[] k0 = payload.intCols[buildKeyCols[0]];
            int[] k1 = payload.intCols[buildKeyCols[1]];
            keys = new long[n];
            if (threads > 1) {
                int chunk = (n + threads - 1) / threads;
                List<Future<?>> fs = new ArrayList<>(threads);
                for (int t = 0; t < threads; t++) {
                    final int s = t * chunk, e = Math.min(n, s + chunk);
                    fs.add(ctx.executor().submit(() -> {
                        for (int r = s; r < e; r++) keys[r] = packTwoInts(k0[r], k1[r]);
                    }));
                }
                HashJoinBuildSink.waitAll(fs);
            } else {
                for (int r = 0; r < n; r++) keys[r] = packTwoInts(k0[r], k1[r]);
            }
        }
        this.longKeys = keys;
        boolean hasNulls = false;
        for (int kc : buildKeyCols) {
            if (payload.nullBits[kc] != null) hasNulls = true;
        }
        final boolean nullCheck = hasNulls;

        if (threads <= 1) {
            long min = Long.MAX_VALUE;
            long max = Long.MIN_VALUE;
            int valid = 0;
            for (int r = 0; r < n; r++) {
                if (nullCheck && anyNull(r)) {
                    next[r] = -1;
                    continue;
                }
                long k = keys[r];
                if (k < min) min = k;
                if (k > max) max = k;
                valid++;
                long h = mix64(k);
                int b = ((int) h) & mask;
                next[r] = head[b];
                head[b] = r;
                if (useBloom) {
                    int word = ((int) h) & bloomMask;
                    bloom[word] |= (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                }
            }
            this.minLong = min;
            this.maxLong = max;
            this.validKeyCount = valid;
            return;
        }

        int parts = Integer.highestOneBit(threads);
        if (parts < 2) {
            buildLongKey(n, buckets, 1, null);
            return;
        }
        final boolean parallelBloom = useBloom && bloom != null && bloom.length >= parts * 8 && bloom.length <= buckets;
        final int pShift = radixPartitionShift(buckets, bloom != null ? bloom.length : 0, parts, parallelBloom);
        int pMask = parts - 1;
        long[] hashes = new long[n];
        long[] localMin = new long[threads];
        long[] localMax = new long[threads];
        Arrays.fill(localMin, Long.MAX_VALUE);
        Arrays.fill(localMax, Long.MIN_VALUE);
        int[][] counts = new int[threads][parts];
        int chunk = (n + threads - 1) / threads;
        List<Future<?>> futures = new ArrayList<>(threads);
        for (int t = 0; t < threads; t++) {
            final int tid = t;
            final int start = t * chunk;
            final int end = Math.min(n, start + chunk);
            if (start >= end) break;
            futures.add(ctx.executor().submit(() -> {
                long mn = Long.MAX_VALUE, mx = Long.MIN_VALUE;
                int[] lc = counts[tid];
                for (int r = start; r < end; r++) {
                    if (nullCheck && anyNull(r)) {
                        next[r] = -1;
                        continue;
                    }
                    long k = keys[r];
                    if (k < mn) mn = k;
                    if (k > mx) mx = k;
                    long h = mix64(k);
                    hashes[r] = h;
                    lc[(((int) h) >>> pShift) & pMask]++;
                }
                localMin[tid] = mn;
                localMax[tid] = mx;
            }));
        }
        HashJoinBuildSink.waitAll(futures);
        long min = Long.MAX_VALUE, max = Long.MIN_VALUE;
        for (int t = 0; t < threads; t++) {
            if (localMin[t] < min) min = localMin[t];
            if (localMax[t] > max) max = localMax[t];
        }
        this.minLong = min;
        this.maxLong = max;

        int[] partStart = new int[parts + 1];
        int[][] offsets = new int[threads][parts];
        int totalValid = 0;
        for (int p = 0; p < parts; p++) {
            partStart[p] = totalValid;
            for (int t = 0; t < threads; t++) {
                offsets[t][p] = totalValid;
                totalValid += counts[t][p];
            }
        }
        partStart[parts] = totalValid;
        this.validKeyCount = totalValid;
        int[] partRows = new int[totalValid];
        futures.clear();
        for (int t = 0; t < threads; t++) {
            final int tid = t;
            final int start = t * chunk;
            final int end = Math.min(n, start + chunk);
            if (start >= end) break;
            futures.add(ctx.executor().submit(() -> {
                int[] lo = offsets[tid];
                for (int r = start; r < end; r++) {
                    if (nullCheck && anyNull(r)) continue;
                    partRows[lo[(((int) hashes[r]) >>> pShift) & pMask]++] = r;
                }
            }));
        }
        HashJoinBuildSink.waitAll(futures);

        futures.clear();
        for (int p = 0; p < parts; p++) {
            final int s = partStart[p];
            final int e = partStart[p + 1];
            futures.add(ctx.executor().submit(() -> {
                for (int idx = s; idx < e; idx++) {
                    int r = partRows[idx];
                    long h = hashes[r];
                    int b = ((int) h) & mask;
                    next[r] = head[b];
                    head[b] = r;
                    if (parallelBloom) {
                        int word = ((int) h) & bloomMask;
                        bloom[word] |= (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                    }
                }
            }));
        }
        HashJoinBuildSink.waitAll(futures);
        if (useBloom && !parallelBloom) {
            for (int i = 0; i < totalValid; i++) {
                long h = hashes[partRows[i]];
                int word = ((int) h) & bloomMask;
                bloom[word] |= (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
            }
        }
    }

    private boolean anyNull(int row) {
        for (int kc : buildKeyCols) {
            if (!payload.isValid(kc, row)) return true;
        }
        return false;
    }

    public boolean probeBloomInt(int h) {
        long w = bloom[h & bloomMask];
        long m = (1L << (h >>> 26)) | (1L << ((h >>> 20) & 63));
        return (w & m) == m;
    }

    public boolean probeBloomLong(long h) {
        long w = bloom[((int) h) & bloomMask];
        long m = (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
        return (w & m) == m;
    }

    public static int mix32(int x) {
        x = ((x >>> 16) ^ x) * 0x45d9f3b;
        x = ((x >>> 16) ^ x) * 0x45d9f3b;
        return (x >>> 16) ^ x;
    }

    public static long mix64(long x) {
        x = (x ^ (x >>> 30)) * 0xbf58476d1ce4e5b9L;
        x = (x ^ (x >>> 27)) * 0x94d049bb133111ebL;
        return x ^ (x >>> 31);
    }

    public static long packTwoInts(int a, int b) {
        return (((long) a) << 32) | (b & 0xFFFFFFFFL);
    }

    public long hashBuildRow(int row) {
        long h = 0xcbf29ce484222325L;
        for (int kc : buildKeyCols) {
            long kh = switch (buildTypes[kc]) {
                case INTEGER, DATE -> mix64(payload.intCols[kc][row]);
                case BIGINT -> mix64(payload.longCols[kc][row]);
                case DOUBLE -> {
                    double d = payload.doubleCols[kc][row];
                    yield mix64(d == 0.0 ? 0L : Double.doubleToRawLongBits(d));
                }
                case BOOLEAN -> payload.boolCols[kc][row];
                case VARCHAR -> StringColumnVector.hashBytes(payload.strBytes[kc], payload.strOffsets[kc][row], payload.strLengths[kc][row]);
            };
            h = mix64(h ^ kh);
        }
        return h;
    }

    public long hashProbeRow(DataChunk probe, int[] probeKeyCols, int row) {
        long h = 0xcbf29ce484222325L;
        for (int i = 0; i < probeKeyCols.length; i++) {
            int pc = probeKeyCols[i];
            long kh = switch (buildTypes[buildKeyCols[i]]) {
                case INTEGER, DATE -> mix64(((IntColumnVector) probe.vectors[pc]).data[row]);
                case BIGINT -> mix64(((LongColumnVector) probe.vectors[pc]).data[row]);
                case DOUBLE -> {
                    double d = ((DoubleColumnVector) probe.vectors[pc]).data[row];
                    yield mix64(d == 0.0 ? 0L : Double.doubleToRawLongBits(d));
                }
                case BOOLEAN -> ((com.duckdbj.vector.BooleanColumnVector) probe.vectors[pc]).data[row];
                case VARCHAR -> {
                    StringColumnVector sv = (StringColumnVector) probe.vectors[pc];
                    yield StringColumnVector.hashBytes(sv.getBytesRef(row), sv.getOffset(row), sv.getLength(row));
                }
            };
            h = mix64(h ^ kh);
        }
        return h;
    }

    public boolean keysEqual(int buildRow, DataChunk probe, int[] probeKeyCols, int probeRow) {
        for (int i = 0; i < buildKeyCols.length; i++) {
            int bc = buildKeyCols[i];
            int pc = probeKeyCols[i];
            boolean eq = switch (buildTypes[bc]) {
                case INTEGER, DATE -> payload.intCols[bc][buildRow] == ((IntColumnVector) probe.vectors[pc]).data[probeRow];
                case BIGINT -> payload.longCols[bc][buildRow] == ((LongColumnVector) probe.vectors[pc]).data[probeRow];
                case DOUBLE -> payload.doubleCols[bc][buildRow] == ((DoubleColumnVector) probe.vectors[pc]).data[probeRow];
                case BOOLEAN -> payload.boolCols[bc][buildRow] == ((com.duckdbj.vector.BooleanColumnVector) probe.vectors[pc]).data[probeRow];
                case VARCHAR -> {
                    StringColumnVector sv = (StringColumnVector) probe.vectors[pc];
                    int blen = payload.strLengths[bc][buildRow];
                    int plen = sv.getLength(probeRow);
                    yield blen == plen && Arrays.equals(
                            payload.strBytes[bc], payload.strOffsets[bc][buildRow], payload.strOffsets[bc][buildRow] + blen,
                            sv.getBytesRef(probeRow), sv.getOffset(probeRow), sv.getOffset(probeRow) + plen);
                }
            };
            if (!eq) return false;
        }
        return true;
    }
}
