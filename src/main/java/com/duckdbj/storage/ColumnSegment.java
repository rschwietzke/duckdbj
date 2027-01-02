package com.duckdbj.storage;

import com.duckdbj.types.DataType;
import com.duckdbj.vector.BooleanColumnVector;
import com.duckdbj.vector.ColumnVector;
import com.duckdbj.vector.DoubleColumnVector;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.StringColumnVector;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * Immutable columnar segment storing up to ROW_GROUP_SIZE rows in flat primitive arrays.
 * VARCHAR segments automatically use dictionary encoding when distinct values <= MAX_DICT_SIZE.
 */
public final class ColumnSegment {
    public static final int MAX_DICT_SIZE = 8192;

    public final DataType type;
    public final int rowCount;
    public final ZoneMap zoneMap;
    public final long[] nullBits; // null when all valid

    // Primitive storage (only one populated per type)
    public final int[] intData;
    public final long[] longData;
    public final double[] doubleData;
    public final byte[] boolData;

    // String flat storage
    public final byte[] stringBytes;
    public final int[] stringOffsets;
    public final int[] stringLengths;

    // String dictionary storage
    public final boolean isDictionaryEncoded;
    public final int[] dictCodes;
    public final byte[][] dictBytes;
    private volatile Map<ByteKey, Integer> dictLookup;

    // Off-heap direct buffer backing (non-null only for pooled off-heap segments)
    public final ByteBuffer offHeapBuf;
    private final IntBuffer offHeapInts;
    private final LongBuffer offHeapLongs;
    private final DoubleBuffer offHeapDoubles;
    private final IntBuffer offHeapStrLens;
    private final LongBuffer offHeapNulls;
    private final int offHeapStrOff;
    private final int offHeapStrBytesLen;

    public static final class DecodeScratch {
        public int[] intBuf;
        public long[] longBuf;
        public double[] doubleBuf;
        public byte[] boolBuf;
        public byte[] strBytesBuf;
        public int[] strOffsetsBuf;
        public int[] strLengthsBuf;

        public int[] ensureInt(int n) {
            if (intBuf == null || intBuf.length < n) {
                intBuf = new int[Math.max(n, com.duckdbj.vector.VectorConstants.ROW_GROUP_SIZE)];
            }
            return intBuf;
        }

        public long[] ensureLong(int n) {
            if (longBuf == null || longBuf.length < n) {
                longBuf = new long[Math.max(n, com.duckdbj.vector.VectorConstants.ROW_GROUP_SIZE)];
            }
            return longBuf;
        }

        public double[] ensureDouble(int n) {
            if (doubleBuf == null || doubleBuf.length < n) {
                doubleBuf = new double[Math.max(n, com.duckdbj.vector.VectorConstants.ROW_GROUP_SIZE)];
            }
            return doubleBuf;
        }

        public byte[] ensureBool(int n) {
            if (boolBuf == null || boolBuf.length < n) {
                boolBuf = new byte[Math.max(n, com.duckdbj.vector.VectorConstants.ROW_GROUP_SIZE)];
            }
            return boolBuf;
        }

        public byte[] ensureStrBytes(int n) {
            int need = n + 8; // +8 trailing guard bytes for unaligned 8-byte FSST stores
            if (strBytesBuf == null || strBytesBuf.length < need) {
                int cur = strBytesBuf == null ? 65536 : strBytesBuf.length * 2;
                strBytesBuf = new byte[Math.max(need, cur)];
            }
            return strBytesBuf;
        }

        public int[] ensureStrOffsets(int n) {
            if (strOffsetsBuf == null || strOffsetsBuf.length < n) {
                strOffsetsBuf = new int[Math.max(n, com.duckdbj.vector.VectorConstants.ROW_GROUP_SIZE)];
            }
            return strOffsetsBuf;
        }

        public int[] ensureStrLengths(int n) {
            if (strLengthsBuf == null || strLengthsBuf.length < n) {
                strLengthsBuf = new int[Math.max(n, com.duckdbj.vector.VectorConstants.ROW_GROUP_SIZE)];
            }
            return strLengthsBuf;
        }
    }

    public record ByteKey(byte[] bytes, int hash) {
        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            if (!(o instanceof ByteKey other)) return false;
            return hash == other.hash && Arrays.equals(bytes, other.bytes);
        }

        @Override
        public int hashCode() {
            return hash;
        }
    }

    private ColumnSegment(DataType type, int rowCount, ZoneMap zoneMap, long[] nullBits,
                          int[] intData, long[] longData, double[] doubleData, byte[] boolData,
                          byte[] stringBytes, int[] stringOffsets, int[] stringLengths,
                          boolean isDictionaryEncoded, int[] dictCodes, byte[][] dictBytes,
                          Map<ByteKey, Integer> dictLookup) {
        this(type, rowCount, zoneMap, nullBits, intData, longData, doubleData, boolData,
                stringBytes, stringOffsets, stringLengths, isDictionaryEncoded, dictCodes, dictBytes,
                dictLookup, null, null, null, null, null, null, 0, 0);
    }

    private ColumnSegment(DataType type, int rowCount, ZoneMap zoneMap, long[] nullBits,
                          int[] intData, long[] longData, double[] doubleData, byte[] boolData,
                          byte[] stringBytes, int[] stringOffsets, int[] stringLengths,
                          boolean isDictionaryEncoded, int[] dictCodes, byte[][] dictBytes,
                          Map<ByteKey, Integer> dictLookup,
                          ByteBuffer offHeapBuf, IntBuffer offHeapInts, LongBuffer offHeapLongs,
                          DoubleBuffer offHeapDoubles, IntBuffer offHeapStrLens, LongBuffer offHeapNulls,
                          int offHeapStrOff, int offHeapStrBytesLen) {
        this.type = type;
        this.rowCount = rowCount;
        this.zoneMap = zoneMap;
        this.nullBits = nullBits;
        this.intData = intData;
        this.longData = longData;
        this.doubleData = doubleData;
        this.boolData = boolData;
        this.stringBytes = stringBytes;
        this.stringOffsets = stringOffsets;
        this.stringLengths = stringLengths;
        this.isDictionaryEncoded = isDictionaryEncoded;
        this.dictCodes = dictCodes;
        this.dictBytes = dictBytes;
        this.dictLookup = dictLookup;
        this.offHeapBuf = offHeapBuf;
        this.offHeapInts = offHeapInts;
        this.offHeapLongs = offHeapLongs;
        this.offHeapDoubles = offHeapDoubles;
        this.offHeapStrLens = offHeapStrLens;
        this.offHeapNulls = offHeapNulls;
        this.offHeapStrOff = offHeapStrOff;
        this.offHeapStrBytesLen = offHeapStrBytesLen;
    }

    public boolean isOffHeap() {
        return offHeapBuf != null;
    }

    public boolean hasNulls() {
        return nullBits != null || offHeapNulls != null;
    }

    private static long align8(long n) {
        return (n + 7L) & ~7L;
    }

    /**
     * Computes aligned native byte size required to store {@code src} off-heap.
     * Returns {@code 0} for empty segments and {@code -1} if size exceeds int buffer capacity.
     */
    public static int requiredOffHeapBytes(ColumnSegment src) {
        int n = src.rowCount;
        if (n <= 0) {
            return 0;
        }
        int nullWords = src.nullBits != null ? ((n + 63) >>> 6) : 0;
        long total = (long) nullWords * 8L;
        switch (src.type) {
            case INTEGER, DATE -> total += align8((long) n * 4L);
            case BIGINT, DOUBLE -> total += align8((long) n * 8L);
            case BOOLEAN -> total += align8(n);
            case VARCHAR -> {
                if (src.isDictionaryEncoded) {
                    total += align8((long) n * 4L);
                } else {
                    long usedStr = (src.stringOffsets != null && src.stringLengths != null)
                            ? ((long) src.stringOffsets[n - 1] + (long) src.stringLengths[n - 1])
                            : 0L;
                    total += align8((long) n * 4L) + align8((long) n * 4L) + usedStr;
                }
            }
        }
        if (total <= 0 || total > Integer.MAX_VALUE - 64L) {
            return -1;
        }
        return (int) total;
    }

    /**
     * Copies {@code src} (which may be backed by reusable thread-local {@link DecodeScratch} arrays)
     * into {@code directBuf} and returns an immutable off-heap {@link ColumnSegment}.
     */
    public static ColumnSegment copyToOffHeap(ColumnSegment src, ByteBuffer directBuf) {
        int n = src.rowCount;
        ByteOrder nativeOrder = ByteOrder.nativeOrder();
        directBuf.order(nativeOrder);
        int pos = 0;

        IntBuffer ints = null;
        LongBuffer longs = null;
        DoubleBuffer doubles = null;
        IntBuffer strLens = null;
        LongBuffer nulls = null;
        int strOff = 0;
        int usedStrBytes = 0;

        switch (src.type) {
            case INTEGER, DATE -> {
                int len = n * 4;
                ints = directBuf.slice(pos, len).order(nativeOrder).asIntBuffer();
                ints.put(0, src.intData, 0, n);
                pos = (int) align8(pos + (long) len);
            }
            case BIGINT -> {
                int len = n * 8;
                longs = directBuf.slice(pos, len).order(nativeOrder).asLongBuffer();
                longs.put(0, src.longData, 0, n);
                pos += len;
            }
            case DOUBLE -> {
                int len = n * 8;
                doubles = directBuf.slice(pos, len).order(nativeOrder).asDoubleBuffer();
                doubles.put(0, src.doubleData, 0, n);
                pos += len;
            }
            case BOOLEAN -> {
                directBuf.put(pos, src.boolData, 0, n);
                pos = (int) align8(pos + (long) n);
            }
            case VARCHAR -> {
                if (src.isDictionaryEncoded) {
                    int len = n * 4;
                    ints = directBuf.slice(pos, len).order(nativeOrder).asIntBuffer();
                    ints.put(0, src.dictCodes, 0, n);
                    pos = (int) align8(pos + (long) len);
                } else {
                    int len = n * 4;
                    ints = directBuf.slice(pos, len).order(nativeOrder).asIntBuffer();
                    ints.put(0, src.stringOffsets, 0, n);
                    pos = (int) align8(pos + (long) len);
                    strLens = directBuf.slice(pos, len).order(nativeOrder).asIntBuffer();
                    strLens.put(0, src.stringLengths, 0, n);
                    pos = (int) align8(pos + (long) len);
                }
            }
        }

        if (src.nullBits != null) {
            int nullWords = (n + 63) >>> 6;
            int nLen = nullWords * 8;
            nulls = directBuf.slice(pos, nLen).order(nativeOrder).asLongBuffer();
            nulls.put(0, src.nullBits, 0, nullWords);
            pos += nLen;
        }

        if (src.type == DataType.VARCHAR && !src.isDictionaryEncoded) {
            usedStrBytes = src.stringOffsets[n - 1] + src.stringLengths[n - 1];
            strOff = pos;
            if (usedStrBytes > 0) {
                directBuf.put(strOff, src.stringBytes, 0, usedStrBytes);
            }
        }

        return new ColumnSegment(
                src.type, n, src.zoneMap, null,
                null, null, null, null,
                null, null, null,
                src.isDictionaryEncoded, null, src.isDictionaryEncoded ? src.dictBytes : null, src.dictLookup,
                directBuf, ints, longs, doubles, strLens, nulls, strOff, usedStrBytes);
    }

    public static ColumnSegment ofInt(DataType type, int[] data, int count, ZoneMap zm, long[] nullBits) {
        return new ColumnSegment(type, count, zm, nullBits, data, null, null, null,
                null, null, null, false, null, null, null);
    }

    public static ColumnSegment ofLong(long[] data, int count, ZoneMap zm, long[] nullBits) {
        return new ColumnSegment(DataType.BIGINT, count, zm, nullBits, null, data, null, null,
                null, null, null, false, null, null, null);
    }

    public static ColumnSegment ofDouble(double[] data, int count, ZoneMap zm, long[] nullBits) {
        return new ColumnSegment(DataType.DOUBLE, count, zm, nullBits, null, null, data, null,
                null, null, null, false, null, null, null);
    }

    public static ColumnSegment ofBoolean(byte[] data, int count, ZoneMap zm, long[] nullBits) {
        return new ColumnSegment(DataType.BOOLEAN, count, zm, nullBits, null, null, null, data,
                null, null, null, false, null, null, null);
    }

    public static ColumnSegment ofFlatString(byte[] bytes, int[] offsets, int[] lengths, int count,
                                             ZoneMap zm, long[] nullBits) {
        return new ColumnSegment(DataType.VARCHAR, count, zm, nullBits, null, null, null, null,
                bytes, offsets, lengths, false, null, null, null);
    }

    public static ColumnSegment ofDictString(int[] codes, byte[][] dictBytes, Map<ByteKey, Integer> lookup,
                                             int count, ZoneMap zm, long[] nullBits) {
        return new ColumnSegment(DataType.VARCHAR, count, zm, nullBits, null, null, null, null,
                null, null, null, true, codes, dictBytes, lookup);
    }

    public long estimatedBytes() {
        long nullBytes = 0L;
        if (nullBits != null) {
            nullBytes = 16L + (long) nullBits.length * 8L;
        } else if (offHeapNulls != null) {
            nullBytes = 16L + (long) ((rowCount + 63) >>> 6) * 8L;
        }
        long b = 144L + nullBytes;
        return b + switch (type) {
            case INTEGER, DATE -> 16L + (long) rowCount * 4L;
            case BIGINT -> 16L + (long) rowCount * 8L;
            case DOUBLE -> 16L + (long) rowCount * 8L;
            case BOOLEAN -> 16L + rowCount;
            case VARCHAR -> {
                if (isDictionaryEncoded) {
                    long dBytes = 16L + (long) rowCount * 4L + 16L + (long) dictBytes.length * 4L;
                    for (byte[] entry : dictBytes) dBytes += 24L + entry.length;
                    if (dictLookup != null) dBytes += (long) dictBytes.length * 64L;
                    yield dBytes;
                } else {
                    int byteLen;
                    if (offHeapBuf != null) {
                        byteLen = offHeapStrBytesLen;
                    } else if (rowCount == 0 || stringBytes == null) {
                        byteLen = 0;
                    } else if (stringOffsets != null && stringLengths != null) {
                        byteLen = Math.min(stringBytes.length, stringOffsets[rowCount - 1] + stringLengths[rowCount - 1]);
                    } else {
                        byteLen = stringBytes.length;
                    }
                    yield 48L + byteLen + (long) rowCount * 8L;
                }
            }
        };
    }

    public int findDictCode(byte[] target) {
        if (!isDictionaryEncoded || dictBytes == null) {
            return -2; // not dict encoded
        }
        Map<ByteKey, Integer> map = dictLookup;
        if (map != null) {
            Integer code = map.get(new ByteKey(target, Arrays.hashCode(target)));
            return code != null ? code : -1;
        }
        int n = dictBytes.length;
        if (n <= 32) {
            for (int i = 0; i < n; i++) {
                if (Arrays.equals(dictBytes[i], target)) return i;
            }
            return -1;
        }
        Map<ByteKey, Integer> built = new HashMap<>(n * 2);
        for (int i = 0; i < n; i++) {
            byte[] entry = dictBytes[i];
            built.put(new ByteKey(entry, Arrays.hashCode(entry)), i);
        }
        dictLookup = built;
        Integer code = built.get(new ByteKey(target, Arrays.hashCode(target)));
        return code != null ? code : -1;
    }

    public int findDictCode(String target) {
        return findDictCode(target.getBytes(StandardCharsets.UTF_8));
    }

    /**
     * Reads [offset, offset + count) into the target ColumnVector.
     */
    public void readSlice(int offset, int count, ColumnVector dst) {
        if (offHeapBuf != null) {
            readSliceOffHeap(offset, count, dst);
            return;
        }
        switch (type) {
            case INTEGER, DATE -> {
                IntColumnVector v = (IntColumnVector) dst;
                v.ensureCapacity(count);
                System.arraycopy(intData, offset, v.data, 0, count);
            }
            case BIGINT -> {
                LongColumnVector v = (LongColumnVector) dst;
                v.ensureCapacity(count);
                System.arraycopy(longData, offset, v.data, 0, count);
            }
            case DOUBLE -> {
                DoubleColumnVector v = (DoubleColumnVector) dst;
                v.ensureCapacity(count);
                System.arraycopy(doubleData, offset, v.data, 0, count);
            }
            case BOOLEAN -> {
                BooleanColumnVector v = (BooleanColumnVector) dst;
                v.ensureCapacity(count);
                System.arraycopy(boolData, offset, v.data, 0, count);
            }
            case VARCHAR -> {
                StringColumnVector v = (StringColumnVector) dst;
                v.reset();
                v.ensureCapacity(count);
                if (isDictionaryEncoded) {
                    v.isDictionaryEncoded = true;
                    v.dictValues = dictBytes;
                    v.dictSize = dictBytes.length;
                    v.ensureDictCodes(count);
                    System.arraycopy(dictCodes, offset, v.dictCodes, 0, count);
                } else if (count > 0) {
                    int baseOff = stringOffsets[offset];
                    int endIdx = offset + count - 1;
                    int sliceLen = (stringOffsets[endIdx] + stringLengths[endIdx]) - baseOff;
                    v.ensureByteCapacity(sliceLen);
                    if (sliceLen > 0) {
                        System.arraycopy(stringBytes, baseOff, v.bytes, 0, sliceLen);
                    }
                    for (int i = 0; i < count; i++) {
                        v.offsets[i] = stringOffsets[offset + i] - baseOff;
                        v.lengths[i] = stringLengths[offset + i];
                    }
                    v.bytesUsed = sliceLen;
                }
            }
        }
        if (nullBits == null) {
            dst.validity.resetAllValid();
        } else {
            dst.validity.ensureAllocated(count);
            for (int i = 0; i < count; i++) {
                int abs = offset + i;
                boolean valid = (nullBits[abs >>> 6] & (1L << (abs & 63))) != 0;
                if (valid) {
                    dst.validity.setValid(i);
                } else {
                    dst.validity.setNull(i, count);
                }
            }
        }
    }

    private void readSliceOffHeap(int offset, int count, ColumnVector dst) {
        switch (type) {
            case INTEGER, DATE -> {
                IntColumnVector v = (IntColumnVector) dst;
                v.ensureCapacity(count);
                if (count > 0) offHeapInts.get(offset, v.data, 0, count);
            }
            case BIGINT -> {
                LongColumnVector v = (LongColumnVector) dst;
                v.ensureCapacity(count);
                if (count > 0) offHeapLongs.get(offset, v.data, 0, count);
            }
            case DOUBLE -> {
                DoubleColumnVector v = (DoubleColumnVector) dst;
                v.ensureCapacity(count);
                if (count > 0) offHeapDoubles.get(offset, v.data, 0, count);
            }
            case BOOLEAN -> {
                BooleanColumnVector v = (BooleanColumnVector) dst;
                v.ensureCapacity(count);
                if (count > 0) offHeapBuf.get(offset, v.data, 0, count);
            }
            case VARCHAR -> {
                StringColumnVector v = (StringColumnVector) dst;
                v.reset();
                v.ensureCapacity(count);
                if (isDictionaryEncoded) {
                    v.isDictionaryEncoded = true;
                    v.dictValues = dictBytes;
                    v.dictSize = dictBytes.length;
                    v.ensureDictCodes(count);
                    if (count > 0) offHeapInts.get(offset, v.dictCodes, 0, count);
                } else if (count > 0) {
                    offHeapInts.get(offset, v.offsets, 0, count);
                    offHeapStrLens.get(offset, v.lengths, 0, count);
                    int baseOff = v.offsets[0];
                    int sliceLen = (v.offsets[count - 1] + v.lengths[count - 1]) - baseOff;
                    v.ensureByteCapacity(sliceLen);
                    if (sliceLen > 0) {
                        offHeapBuf.get(offHeapStrOff + baseOff, v.bytes, 0, sliceLen);
                    }
                    if (baseOff != 0) {
                        for (int i = 0; i < count; i++) {
                            v.offsets[i] -= baseOff;
                        }
                    }
                    v.bytesUsed = sliceLen;
                }
            }
        }
        if (offHeapNulls == null) {
            dst.validity.resetAllValid();
        } else {
            dst.validity.ensureAllocated(count);
            int curWord = -1;
            long w = 0L;
            for (int i = 0; i < count; i++) {
                int abs = offset + i;
                int wi = abs >>> 6;
                if (wi != curWord) {
                    curWord = wi;
                    w = offHeapNulls.get(wi);
                }
                if ((w & (1L << (abs & 63))) != 0) {
                    dst.validity.setValid(i);
                } else {
                    dst.validity.setNull(i, count);
                }
            }
        }
    }

    /**
     * Sparse selective gather for non-null fixed-width primitive columns when {@code sel.size} is small.
     * Returns {@code false} if unsupported (caller falls back to {@link #readSlice}).
     */
    public boolean readSelected(int offset, SelectionVector sel, ColumnVector dst) {
        if (hasNulls()) {
            return false;
        }
        int sz = sel.size;
        int[] idx = sel.indices;
        switch (type) {
            case INTEGER, DATE -> {
                IntColumnVector v = (IntColumnVector) dst;
                int[] d = v.data;
                if (offHeapBuf != null) {
                    IntBuffer src = offHeapInts;
                    for (int i = 0; i < sz; i++) {
                        int r = idx[i];
                        d[r] = src.get(offset + r);
                    }
                } else {
                    int[] src = intData;
                    for (int i = 0; i < sz; i++) {
                        int r = idx[i];
                        d[r] = src[offset + r];
                    }
                }
                dst.validity.resetAllValid();
                return true;
            }
            case BIGINT -> {
                LongColumnVector v = (LongColumnVector) dst;
                long[] d = v.data;
                if (offHeapBuf != null) {
                    LongBuffer src = offHeapLongs;
                    for (int i = 0; i < sz; i++) {
                        int r = idx[i];
                        d[r] = src.get(offset + r);
                    }
                } else {
                    long[] src = longData;
                    for (int i = 0; i < sz; i++) {
                        int r = idx[i];
                        d[r] = src[offset + r];
                    }
                }
                dst.validity.resetAllValid();
                return true;
            }
            case DOUBLE -> {
                DoubleColumnVector v = (DoubleColumnVector) dst;
                double[] d = v.data;
                if (offHeapBuf != null) {
                    DoubleBuffer src = offHeapDoubles;
                    for (int i = 0; i < sz; i++) {
                        int r = idx[i];
                        d[r] = src.get(offset + r);
                    }
                } else {
                    double[] src = doubleData;
                    for (int i = 0; i < sz; i++) {
                        int r = idx[i];
                        d[r] = src[offset + r];
                    }
                }
                dst.validity.resetAllValid();
                return true;
            }
            case BOOLEAN -> {
                BooleanColumnVector v = (BooleanColumnVector) dst;
                byte[] d = v.data;
                if (offHeapBuf != null) {
                    ByteBuffer src = offHeapBuf;
                    for (int i = 0; i < sz; i++) {
                        int r = idx[i];
                        d[r] = src.get(offset + r);
                    }
                } else {
                    byte[] src = boolData;
                    for (int i = 0; i < sz; i++) {
                        int r = idx[i];
                        d[r] = src[offset + r];
                    }
                }
                dst.validity.resetAllValid();
                return true;
            }
            default -> {
                return false;
            }
        }
    }

    /**
     * Mutable builder for a single column inside a RowGroup.
     */
    public static final class Builder {
        public final DataType type;
        private int count;
        private final ZoneMap zm = new ZoneMap();
        private long[] nullBits;

        private int[] ints;
        private long[] longs;
        private double[] doubles;
        private byte[] bools;

        // Strings: attempt dictionary encoding until distinct count > MAX_DICT_SIZE
        private boolean useDict;
        private int[] dictCodes;
        private byte[][] dictList;
        private int dictSize;
        private byte[] strBytes;
        private int[] strOffsets;
        private int[] strLengths;
        private int strBytesUsed;
        private byte[] utf8Scratch;

        public Builder(DataType type, int initialCap) {
            this.type = type;
            switch (type) {
                case INTEGER, DATE -> ints = new int[initialCap];
                case BIGINT -> longs = new long[initialCap];
                case DOUBLE -> doubles = new double[initialCap];
                case BOOLEAN -> bools = new byte[initialCap];
                case VARCHAR -> {
                    useDict = true;
                    dictCodes = new int[initialCap];
                    dictList = new byte[64][];
                }
            }
        }

        private void ensureNullBits(int row) {
            if (nullBits == null) {
                int words = Math.max((row + 64) >>> 6, 16);
                nullBits = new long[words];
                Arrays.fill(nullBits, -1L);
            } else if ((row >>> 6) >= nullBits.length) {
                int oldLen = nullBits.length;
                int newLen = Math.max((row + 64) >>> 6, oldLen * 2);
                nullBits = Arrays.copyOf(nullBits, newLen);
                Arrays.fill(nullBits, oldLen, newLen, -1L);
            }
        }

        public void appendNull() {
            int row = count++;
            ensureNullBits(row);
            nullBits[row >>> 6] &= ~(1L << (row & 63));
            zm.hasNulls = true;
            if (type == DataType.INTEGER || type == DataType.DATE) {
                if (row >= ints.length) ints = Arrays.copyOf(ints, ints.length * 2);
            } else if (type == DataType.BIGINT) {
                if (row >= longs.length) longs = Arrays.copyOf(longs, longs.length * 2);
            } else if (type == DataType.DOUBLE) {
                if (row >= doubles.length) doubles = Arrays.copyOf(doubles, doubles.length * 2);
            } else if (type == DataType.BOOLEAN) {
                if (row >= bools.length) bools = Arrays.copyOf(bools, bools.length * 2);
            } else if (type == DataType.VARCHAR) {
                if (useDict) {
                    if (row >= dictCodes.length) dictCodes = Arrays.copyOf(dictCodes, dictCodes.length * 2);
                    dictCodes[row] = 0;
                } else {
                    if (row >= strOffsets.length) {
                        strOffsets = Arrays.copyOf(strOffsets, strOffsets.length * 2);
                        strLengths = Arrays.copyOf(strLengths, strLengths.length * 2);
                    }
                    strOffsets[row] = strBytesUsed;
                    strLengths[row] = 0;
                }
            }
        }

        public void appendInt(int v) {
            int row = count++;
            if (row >= ints.length) ints = Arrays.copyOf(ints, ints.length * 2);
            ints[row] = v;
            zm.updateInt(v);
        }

        public void appendLong(long v) {
            int row = count++;
            if (row >= longs.length) longs = Arrays.copyOf(longs, longs.length * 2);
            longs[row] = v;
            zm.updateLong(v);
        }

        public void appendDouble(double v) {
            int row = count++;
            if (row >= doubles.length) doubles = Arrays.copyOf(doubles, doubles.length * 2);
            doubles[row] = v;
            zm.updateDouble(v);
        }

        public void appendBoolean(boolean v) {
            int row = count++;
            if (row >= bools.length) bools = Arrays.copyOf(bools, bools.length * 2);
            bools[row] = (byte) (v ? 1 : 0);
            zm.updateInt(v ? 1 : 0);
        }

        // Open-addressing dictionary hash table to avoid per-row byte[] allocation on cache hits!
        private int[] dictSlotCodes;

        private int lookupOrInsertDict(byte[] buf, int off, int len) {
            if (dictSlotCodes == null) {
                dictSlotCodes = new int[256];
                Arrays.fill(dictSlotCodes, -1);
            }
            int hash = 1;
            int end = off + len;
            for (int i = off; i < end; i++) {
                hash = 31 * hash + buf[i];
            }
            int mask = dictSlotCodes.length - 1;
            int slot = (hash ^ (hash >>> 16)) & mask;
            while (true) {
                int existing = dictSlotCodes[slot];
                if (existing == -1) {
                    break;
                }
                byte[] entry = dictList[existing];
                if (entry.length == len && Arrays.equals(entry, 0, len, buf, off, end)) {
                    return existing;
                }
                slot = (slot + 1) & mask;
            }
            // Insert new
            if (dictSize >= MAX_DICT_SIZE) {
                return -1; // overflow -> switch to flat
            }
            if ((dictSize + 1) * 2 >= dictSlotCodes.length) {
                rehashDict(dictSlotCodes.length * 2);
                return lookupOrInsertDict(buf, off, len);
            }
            byte[] copy = Arrays.copyOfRange(buf, off, end);
            if (dictSize >= dictList.length) {
                dictList = Arrays.copyOf(dictList, dictList.length * 2);
            }
            int code = dictSize++;
            dictList[code] = copy;
            dictSlotCodes[slot] = code;
            return code;
        }

        private void rehashDict(int newCap) {
            int[] newSlots = new int[newCap];
            Arrays.fill(newSlots, -1);
            int mask = newCap - 1;
            for (int code = 0; code < dictSize; code++) {
                byte[] entry = dictList[code];
                int h = Arrays.hashCode(entry);
                int slot = (h ^ (h >>> 16)) & mask;
                while (newSlots[slot] != -1) {
                    slot = (slot + 1) & mask;
                }
                newSlots[slot] = code;
            }
            dictSlotCodes = newSlots;
        }

        private void convertDictToFlat() {
            if (nullBits != null && count > 0) {
                ensureNullBits(count - 1);
            }
            int estBytes = 0;
            for (int i = 0; i < count; i++) {
                if (nullBits == null || (nullBits[i >>> 6] & (1L << (i & 63))) != 0) {
                    estBytes += dictList[dictCodes[i]].length;
                }
            }
            strOffsets = new int[Math.max(dictCodes.length, count * 2)];
            strLengths = new int[strOffsets.length];
            int avgLen = count > 0 ? Math.max(8, estBytes / count) : 16;
            int targetBytes = Math.max(estBytes * 2, dictCodes.length * avgLen);
            strBytes = new byte[Math.max(targetBytes, 1024)];
            int pos = 0;
            for (int i = 0; i < count; i++) {
                if (nullBits != null && (nullBits[i >>> 6] & (1L << (i & 63))) == 0) {
                    strOffsets[i] = pos;
                    strLengths[i] = 0;
                } else {
                    byte[] entry = dictList[dictCodes[i]];
                    if (pos + entry.length > strBytes.length) {
                        strBytes = Arrays.copyOf(strBytes, Math.max(pos + entry.length, strBytes.length * 2));
                    }
                    System.arraycopy(entry, 0, strBytes, pos, entry.length);
                    strOffsets[i] = pos;
                    strLengths[i] = entry.length;
                    pos += entry.length;
                }
            }
            strBytesUsed = pos;
            useDict = false;
            dictCodes = null;
            dictList = null;
            dictSlotCodes = null;
        }

        public void appendString(byte[] buf, int off, int len) {
            int row = count;
            if (useDict) {
                int code = lookupOrInsertDict(buf, off, len);
                if (code >= 0) {
                    if (row >= dictCodes.length) dictCodes = Arrays.copyOf(dictCodes, dictCodes.length * 2);
                    dictCodes[row] = code;
                    count++;
                    zm.validCount++;
                    return;
                }
                convertDictToFlat();
            }
            if (row >= strOffsets.length) {
                int newCap = strOffsets.length * 2;
                strOffsets = Arrays.copyOf(strOffsets, newCap);
                strLengths = Arrays.copyOf(strLengths, newCap);
            }
            if (strBytesUsed + len > strBytes.length) {
                strBytes = Arrays.copyOf(strBytes, Math.max(strBytesUsed + len, strBytes.length * 2));
            }
            System.arraycopy(buf, off, strBytes, strBytesUsed, len);
            strOffsets[row] = strBytesUsed;
            strLengths[row] = len;
            strBytesUsed += len;
            count++;
            zm.validCount++;
        }

        public void appendString(String s) {
            int slen = s.length();
            byte[] buf = utf8Scratch;
            if (buf == null || buf.length < slen) {
                buf = new byte[Math.max(64, slen * 2)];
                utf8Scratch = buf;
            }
            for (int i = 0; i < slen; i++) {
                char ch = s.charAt(i);
                if (ch >= 0x80) {
                    byte[] utf = s.getBytes(StandardCharsets.UTF_8);
                    appendString(utf, 0, utf.length);
                    return;
                }
                buf[i] = (byte) ch;
            }
            appendString(buf, 0, slen);
        }

        public int count() {
            return count;
        }

        public ColumnSegment build() {
            zm.rowCount = count;
            if (nullBits != null && count > 0) {
                ensureNullBits(count - 1);
            }
            long[] nb = nullBits == null ? null : Arrays.copyOf(nullBits, (count + 63) >>> 6);
            return switch (type) {
                case INTEGER, DATE -> {
                    int[] out = ints.length == count ? ints : Arrays.copyOf(ints, count);
                    ints = null;
                    yield ColumnSegment.ofInt(type, out, count, zm, nb);
                }
                case BIGINT -> {
                    long[] out = longs.length == count ? longs : Arrays.copyOf(longs, count);
                    longs = null;
                    yield ColumnSegment.ofLong(out, count, zm, nb);
                }
                case DOUBLE -> {
                    double[] out = doubles.length == count ? doubles : Arrays.copyOf(doubles, count);
                    doubles = null;
                    yield ColumnSegment.ofDouble(out, count, zm, nb);
                }
                case BOOLEAN -> {
                    byte[] out = bools.length == count ? bools : Arrays.copyOf(bools, count);
                    bools = null;
                    yield ColumnSegment.ofBoolean(out, count, zm, nb);
                }
                case VARCHAR -> {
                    if (useDict) {
                        int[] codes = dictCodes.length == count ? dictCodes : Arrays.copyOf(dictCodes, count);
                        byte[][] dict = dictList.length == dictSize ? dictList : Arrays.copyOf(dictList, dictSize);
                        dictCodes = null;
                        dictList = null;
                        yield ColumnSegment.ofDictString(codes, dict, null, count, zm, nb);
                    } else {
                        byte[] bytes = strBytes.length == strBytesUsed ? strBytes : Arrays.copyOf(strBytes, strBytesUsed);
                        int[] offs = strOffsets.length == count ? strOffsets : Arrays.copyOf(strOffsets, count);
                        int[] lens = strLengths.length == count ? strLengths : Arrays.copyOf(strLengths, count);
                        strBytes = null;
                        strOffsets = null;
                        strLengths = null;
                        yield ColumnSegment.ofFlatString(bytes, offs, lens, count, zm, nb);
                    }
                }
            };
        }
    }
}
