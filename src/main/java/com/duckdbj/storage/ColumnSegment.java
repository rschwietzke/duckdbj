package com.duckdbj.storage;

import com.duckdbj.types.DataType;
import com.duckdbj.vector.BooleanColumnVector;
import com.duckdbj.vector.ColumnVector;
import com.duckdbj.vector.DoubleColumnVector;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.StringColumnVector;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * Immutable columnar segment storing up to ROW_GROUP_SIZE rows in flat primitive arrays.
 * VARCHAR segments automatically use dictionary encoding when distinct values <= MAX_DICT_SIZE.
 */
public final class ColumnSegment {
    public static final int MAX_DICT_SIZE = 4096;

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
    private final Map<ByteKey, Integer> dictLookup;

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

    public int findDictCode(byte[] target) {
        if (!isDictionaryEncoded || dictLookup == null) {
            return -2; // not dict encoded
        }
        Integer code = dictLookup.get(new ByteKey(target, Arrays.hashCode(target)));
        return code != null ? code : -1; // -1 = not present in this RowGroup
    }

    public int findDictCode(String target) {
        return findDictCode(target.getBytes(StandardCharsets.UTF_8));
    }

    /**
     * Reads [offset, offset + count) into the target ColumnVector.
     */
    public void readSlice(int offset, int count, ColumnVector dst) {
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
                } else {
                    int totalLen = 0;
                    for (int i = 0; i < count; i++) {
                        totalLen += stringLengths[offset + i];
                    }
                    v.ensureByteCapacity(totalLen);
                    if (count > 0) {
                        int baseOff = stringOffsets[offset];
                        int endIdx = offset + count - 1;
                        int sliceLen = (stringOffsets[endIdx] + stringLengths[endIdx]) - baseOff;
                        System.arraycopy(stringBytes, baseOff, v.bytes, 0, sliceLen);
                        for (int i = 0; i < count; i++) {
                            v.offsets[i] = stringOffsets[offset + i] - baseOff;
                            v.lengths[i] = stringLengths[offset + i];
                        }
                        v.bytesUsed = sliceLen;
                    }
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
        private Map<ByteKey, Integer> dictMap;
        private byte[] strBytes;
        private int[] strOffsets;
        private int[] strLengths;
        private int strBytesUsed;

        // Scratch key to avoid allocating byte[] when looking up existing dict entry
        private static final class SliceLookup {
            byte[] buf;
            int off;
            int len;
            int hash;
        }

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
                    dictMap = new HashMap<>(64);
                    // Also build fallback only when needed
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
            dictMap.put(new ByteKey(copy, hash), code);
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
            int estBytes = 0;
            for (int i = 0; i < count; i++) {
                if (nullBits == null || (nullBits[i >>> 6] & (1L << (i & 63))) != 0) {
                    estBytes += dictList[dictCodes[i]].length;
                }
            }
            strOffsets = new int[Math.max(dictCodes.length, count * 2)];
            strLengths = new int[strOffsets.length];
            strBytes = new byte[Math.max(estBytes * 2, 1024)];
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
            dictMap = null;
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
            byte[] b = s.getBytes(StandardCharsets.UTF_8);
            appendString(b, 0, b.length);
        }

        public int count() {
            return count;
        }

        public ColumnSegment build() {
            zm.rowCount = count;
            long[] nb = nullBits == null ? null : Arrays.copyOf(nullBits, (count + 63) >>> 6);
            return switch (type) {
                case INTEGER, DATE -> ColumnSegment.ofInt(type, Arrays.copyOf(ints, count), count, zm, nb);
                case BIGINT -> ColumnSegment.ofLong(Arrays.copyOf(longs, count), count, zm, nb);
                case DOUBLE -> ColumnSegment.ofDouble(Arrays.copyOf(doubles, count), count, zm, nb);
                case BOOLEAN -> ColumnSegment.ofBoolean(Arrays.copyOf(bools, count), count, zm, nb);
                case VARCHAR -> {
                    if (useDict) {
                        yield ColumnSegment.ofDictString(
                                Arrays.copyOf(dictCodes, count),
                                Arrays.copyOf(dictList, dictSize),
                                dictMap,
                                count, zm, nb);
                    } else {
                        yield ColumnSegment.ofFlatString(
                                Arrays.copyOf(strBytes, strBytesUsed),
                                Arrays.copyOf(strOffsets, count),
                                Arrays.copyOf(strLengths, count),
                                count, zm, nb);
                    }
                }
            };
        }
    }
}
