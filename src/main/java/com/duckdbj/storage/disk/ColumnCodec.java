package com.duckdbj.storage.disk;

import com.duckdbj.storage.ColumnSegment;
import com.duckdbj.storage.ZoneMap;
import com.duckdbj.types.DataType;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * Lightweight lossless columnar compression codecs for .duckj files.
 * Encodings:
 *  - CONSTANT (0): 0-byte payload when all rows are non-null and equal
 *  - FOR_BITPACK (1): Frame-of-Reference + bit-packing for INTEGER/DATE
 *  - DOUBLE_DECIMAL_BITPACK (2): Bit-exact scaled decimal (scale=1, 10, or 100) + FoR + bit-packing for DOUBLE
 *  - DICT_BITPACK (3): Dictionary UTF-8 table + bit-packed codes for low-cardinality VARCHAR
 *  - FLAT_STRING (4): Bit-packed lengths + raw concatenated UTF-8 bytes for high-cardinality VARCHAR
 *  - RAW (5): Little-endian raw primitive array + optional null bitset
 *  - FOR_LONG_BITPACK (6): Frame-of-Reference + bit-packing for BIGINT (bw <= 56)
 *  - FSST_STRING (7): Bit-packed lengths + FSST-compressed UTF-8 stream for high-cardinality VARCHAR
 */
public final class ColumnCodec {
    public static final byte TAG_CONSTANT = 0;
    public static final byte TAG_FOR_BITPACK = 1;
    public static final byte TAG_DOUBLE_DECIMAL_BITPACK = 2;
    public static final byte TAG_DICT_BITPACK = 3;
    public static final byte TAG_FLAT_STRING = 4;
    public static final byte TAG_RAW = 5;
    public static final byte TAG_FOR_LONG_BITPACK = 6;
    public static final byte TAG_FSST_STRING = 7;
    public static final byte TAG_FOR_BITPACK_NULLABLE = 8;
    public static final byte TAG_FOR_LONG_BITPACK_NULLABLE = 9;
    public static final byte TAG_DOUBLE_DECIMAL_BITPACK_NULLABLE = 10;

    public record EncodedBlock(byte tag, byte[] bytes) {}

    private ColumnCodec() {}

    public static EncodedBlock encode(ColumnSegment seg) {
        int n = seg.rowCount;
        boolean hasNulls = seg.nullBits != null;
        if (n == 0) {
            return new EncodedBlock(TAG_CONSTANT, new byte[0]);
        }

        return switch (seg.type) {
            case INTEGER, DATE -> encodeInt(seg, n, hasNulls);
            case BIGINT -> encodeLong(seg, n, hasNulls);
            case DOUBLE -> encodeDouble(seg, n, hasNulls);
            case BOOLEAN -> encodeBoolean(seg, n, hasNulls);
            case VARCHAR -> encodeString(seg, n, hasNulls);
        };
    }

    private static EncodedBlock encodeInt(ColumnSegment seg, int n, boolean hasNulls) {
        ZoneMap zm = seg.zoneMap;
        if (!hasNulls && zm.validCount == n && zm.minInt == zm.maxInt) {
            return new EncodedBlock(TAG_CONSTANT, new byte[0]);
        }
        if (!hasNulls && zm.validCount == n) {
            long range = (long) zm.maxInt - (long) zm.minInt;
            int bw = bitWidth(range);
            if (bw < 32) {
                int words = packedLongWords(n, bw);
                ByteBuffer bb = ByteBuffer.allocate(4 + 1 + words * 8).order(ByteOrder.LITTLE_ENDIAN);
                bb.putInt(zm.minInt);
                bb.put((byte) bw);
                packIntDeltas(seg.intData, n, zm.minInt, bw, bb);
                return new EncodedBlock(TAG_FOR_BITPACK, bb.array());
            }
        }
        int nullLen = hasNulls ? seg.nullBits.length * 8 : 0;
        int rawSize = 4 + nullLen + n * 4;
        if (hasNulls) {
            if (zm.validCount == 0) {
                int compSize = 4 + nullLen + 4 + 1;
                if (compSize < rawSize) {
                    ByteBuffer bb = ByteBuffer.allocate(compSize).order(ByteOrder.LITTLE_ENDIAN);
                    writeNullBits(bb, seg.nullBits);
                    bb.putInt(0);
                    bb.put((byte) 0);
                    return new EncodedBlock(TAG_FOR_BITPACK_NULLABLE, bb.array());
                }
            } else {
                long range = (long) zm.maxInt - (long) zm.minInt;
                int bw = bitWidth(range);
                if (bw < 32) {
                    int words = packedLongWords(n, bw);
                    int compSize = 4 + nullLen + 4 + 1 + words * 8;
                    if (compSize < rawSize) {
                        ByteBuffer bb = ByteBuffer.allocate(compSize).order(ByteOrder.LITTLE_ENDIAN);
                        writeNullBits(bb, seg.nullBits);
                        bb.putInt(zm.minInt);
                        bb.put((byte) bw);
                        packIntDeltasNullable(seg.intData, seg.nullBits, n, zm.minInt, bw, bb);
                        return new EncodedBlock(TAG_FOR_BITPACK_NULLABLE, bb.array());
                    }
                }
            }
        }
        ByteBuffer bb = ByteBuffer.allocate(rawSize).order(ByteOrder.LITTLE_ENDIAN);
        writeNullBits(bb, seg.nullBits);
        bb.asIntBuffer().put(seg.intData, 0, n);
        return new EncodedBlock(TAG_RAW, bb.array());
    }

    private static EncodedBlock encodeLong(ColumnSegment seg, int n, boolean hasNulls) {
        ZoneMap zm = seg.zoneMap;
        if (!hasNulls && zm.validCount == n && zm.minLong == zm.maxLong) {
            return new EncodedBlock(TAG_CONSTANT, new byte[0]);
        }
        if (!hasNulls && zm.validCount == n) {
            long range = zm.maxLong - zm.minLong;
            boolean overflow = (zm.maxLong >= 0 && zm.minLong < 0 && range < 0);
            if (!overflow) {
                int bw = bitWidth(range);
                if (bw <= 56) {
                    int words = packedLongWords(n, bw);
                    int compSize = 8 + 1 + words * 8;
                    if (compSize < n * 8) {
                        ByteBuffer bb = ByteBuffer.allocate(compSize).order(ByteOrder.LITTLE_ENDIAN);
                        bb.putLong(zm.minLong);
                        bb.put((byte) bw);
                        packLongDeltas(seg.longData, n, zm.minLong, bw, bb);
                        return new EncodedBlock(TAG_FOR_LONG_BITPACK, bb.array());
                    }
                }
            }
        }
        int nullLen = hasNulls ? seg.nullBits.length * 8 : 0;
        int rawSize = 4 + nullLen + n * 8;
        if (hasNulls) {
            if (zm.validCount == 0) {
                int compSize = 4 + nullLen + 8 + 1;
                if (compSize < rawSize) {
                    ByteBuffer bb = ByteBuffer.allocate(compSize).order(ByteOrder.LITTLE_ENDIAN);
                    writeNullBits(bb, seg.nullBits);
                    bb.putLong(0L);
                    bb.put((byte) 0);
                    return new EncodedBlock(TAG_FOR_LONG_BITPACK_NULLABLE, bb.array());
                }
            } else {
                long range = zm.maxLong - zm.minLong;
                boolean overflow = (zm.maxLong >= 0 && zm.minLong < 0 && range < 0);
                if (!overflow) {
                    int bw = bitWidth(range);
                    if (bw <= 56) {
                        int words = packedLongWords(n, bw);
                        int compSize = 4 + nullLen + 8 + 1 + words * 8;
                        if (compSize < rawSize) {
                            ByteBuffer bb = ByteBuffer.allocate(compSize).order(ByteOrder.LITTLE_ENDIAN);
                            writeNullBits(bb, seg.nullBits);
                            bb.putLong(zm.minLong);
                            bb.put((byte) bw);
                            packLongDeltasNullable(seg.longData, seg.nullBits, n, zm.minLong, bw, bb);
                            return new EncodedBlock(TAG_FOR_LONG_BITPACK_NULLABLE, bb.array());
                        }
                    }
                }
            }
        }
        ByteBuffer bb = ByteBuffer.allocate(rawSize).order(ByteOrder.LITTLE_ENDIAN);
        writeNullBits(bb, seg.nullBits);
        bb.asLongBuffer().put(seg.longData, 0, n);
        return new EncodedBlock(TAG_RAW, bb.array());
    }

    private static EncodedBlock encodeDouble(ColumnSegment seg, int n, boolean hasNulls) {
        ZoneMap zm = seg.zoneMap;
        if (!hasNulls && zm.validCount == n
                && Double.doubleToRawLongBits(zm.minDouble) == Double.doubleToRawLongBits(zm.maxDouble)) {
            return new EncodedBlock(TAG_CONSTANT, new byte[0]);
        }
        if (!hasNulls && zm.validCount == n) {
            // Try bit-exact decimal scaling: scale = 1 (integers), 10 (1-decimal e.g. 1BRC temps), 100 (prices/rates)
            EncodedBlock decimal = tryEncodeDoubleDecimal(seg.doubleData, n, 1);
            if (decimal == null) {
                decimal = tryEncodeDoubleDecimal(seg.doubleData, n, 10);
            }
            if (decimal == null) {
                decimal = tryEncodeDoubleDecimal(seg.doubleData, n, 100);
            }
            if (decimal != null) {
                return decimal;
            }
        }
        int nullLen = hasNulls ? seg.nullBits.length * 8 : 0;
        int rawSize = 4 + nullLen + n * 8;
        if (hasNulls) {
            if (zm.validCount == 0) {
                int compSize = 4 + nullLen + 8 + 4 + 1;
                if (compSize < rawSize) {
                    ByteBuffer bb = ByteBuffer.allocate(compSize).order(ByteOrder.LITTLE_ENDIAN);
                    writeNullBits(bb, seg.nullBits);
                    bb.putLong(0L);
                    bb.putInt(1);
                    bb.put((byte) 0);
                    return new EncodedBlock(TAG_DOUBLE_DECIMAL_BITPACK_NULLABLE, bb.array());
                }
            } else {
                EncodedBlock decimal = tryEncodeDoubleDecimalNullable(seg.doubleData, seg.nullBits, n, 1);
                if (decimal == null) {
                    decimal = tryEncodeDoubleDecimalNullable(seg.doubleData, seg.nullBits, n, 10);
                }
                if (decimal == null) {
                    decimal = tryEncodeDoubleDecimalNullable(seg.doubleData, seg.nullBits, n, 100);
                }
                if (decimal != null) {
                    return decimal;
                }
            }
        }
        ByteBuffer bb = ByteBuffer.allocate(rawSize).order(ByteOrder.LITTLE_ENDIAN);
        writeNullBits(bb, seg.nullBits);
        bb.asDoubleBuffer().put(seg.doubleData, 0, n);
        return new EncodedBlock(TAG_RAW, bb.array());
    }

    private static EncodedBlock tryEncodeDoubleDecimal(double[] data, int n, int scale) {
        double dScale = scale;
        long min = Long.MAX_VALUE;
        long max = Long.MIN_VALUE;
        // Quick exactness check + min/max scan
        for (int i = 0; i < n; i++) {
            double v = data[i];
            if (!Double.isFinite(v)) return null;
            double scaledD = v * dScale;
            if (Math.abs(scaledD) > 4.5e15) return null; // avoid precision loss in double
            long s = Math.round(scaledD);
            double reconstructed = s / dScale;
            if (Double.doubleToRawLongBits(reconstructed) != Double.doubleToRawLongBits(v)) {
                return null;
            }
            if (s < min) min = s;
            if (s > max) max = s;
        }
        // Reject overflow in max - min
        if (max > 0 && min < 0 && max > Long.MAX_VALUE + min) return null;
        long range = max - min;
        int bw = bitWidth(range);
        if (bw > 52) return null; // not worthwhile vs 64-bit raw double
        int rawSize = n * 8;
        int words = packedLongWords(n, bw);
        int compSize = 8 + 4 + 1 + words * 8;
        if (compSize >= rawSize) return null;

        ByteBuffer bb = ByteBuffer.allocate(compSize).order(ByteOrder.LITTLE_ENDIAN);
        bb.putLong(min);
        bb.putInt(scale);
        bb.put((byte) bw);
        if (bw > 0) {
            long cur = 0;
            int bitPos = 0;
            long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
            for (int i = 0; i < n; i++) {
                long delta = (Math.round(data[i] * dScale) - min) & mask;
                cur |= (delta << bitPos);
                bitPos += bw;
                if (bitPos >= 64) {
                    bb.putLong(cur);
                    bitPos -= 64;
                    cur = (bitPos == 0) ? 0L : (delta >>> (bw - bitPos));
                }
            }
            if (bitPos > 0) {
                bb.putLong(cur);
            }
        }
        return new EncodedBlock(TAG_DOUBLE_DECIMAL_BITPACK, bb.array());
    }

    private static EncodedBlock tryEncodeDoubleDecimalNullable(double[] data, long[] nullBits, int n, int scale) {
        double dScale = scale;
        long min = Long.MAX_VALUE;
        long max = Long.MIN_VALUE;
        boolean anyValid = false;
        for (int i = 0; i < n; i++) {
            if ((nullBits[i >>> 6] & (1L << (i & 63))) == 0) continue;
            double v = data[i];
            if (!Double.isFinite(v)) return null;
            double scaledD = v * dScale;
            if (Math.abs(scaledD) > 4.5e15) return null;
            long s = Math.round(scaledD);
            double reconstructed = s / dScale;
            if (Double.doubleToRawLongBits(reconstructed) != Double.doubleToRawLongBits(v)) {
                return null;
            }
            anyValid = true;
            if (s < min) min = s;
            if (s > max) max = s;
        }
        if (!anyValid) return null;
        if (max > 0 && min < 0 && max > Long.MAX_VALUE + min) return null;
        long range = max - min;
        int bw = bitWidth(range);
        if (bw > 52) return null;
        int nullLen = nullBits.length * 8;
        int rawSize = 4 + nullLen + n * 8;
        int words = packedLongWords(n, bw);
        int compSize = 4 + nullLen + 8 + 4 + 1 + words * 8;
        if (compSize >= rawSize) return null;

        ByteBuffer bb = ByteBuffer.allocate(compSize).order(ByteOrder.LITTLE_ENDIAN);
        writeNullBits(bb, nullBits);
        bb.putLong(min);
        bb.putInt(scale);
        bb.put((byte) bw);
        if (bw > 0) {
            long cur = 0;
            int bitPos = 0;
            long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
            for (int i = 0; i < n; i++) {
                long delta = ((nullBits[i >>> 6] & (1L << (i & 63))) == 0)
                        ? 0L
                        : ((Math.round(data[i] * dScale) - min) & mask);
                cur |= (delta << bitPos);
                bitPos += bw;
                if (bitPos >= 64) {
                    bb.putLong(cur);
                    bitPos -= 64;
                    cur = (bitPos == 0) ? 0L : (delta >>> (bw - bitPos));
                }
            }
            if (bitPos > 0) {
                bb.putLong(cur);
            }
        }
        return new EncodedBlock(TAG_DOUBLE_DECIMAL_BITPACK_NULLABLE, bb.array());
    }

    private static EncodedBlock encodeBoolean(ColumnSegment seg, int n, boolean hasNulls) {
        ZoneMap zm = seg.zoneMap;
        if (!hasNulls && zm.validCount == n && zm.minInt == zm.maxInt) {
            return new EncodedBlock(TAG_CONSTANT, new byte[0]);
        }
        int nullLen = hasNulls ? seg.nullBits.length * 8 : 0;
        ByteBuffer bb = ByteBuffer.allocate(4 + nullLen + n).order(ByteOrder.LITTLE_ENDIAN);
        writeNullBits(bb, seg.nullBits);
        bb.put(seg.boolData, 0, n);
        return new EncodedBlock(TAG_RAW, bb.array());
    }

    private static EncodedBlock encodeString(ColumnSegment seg, int n, boolean hasNulls) {
        if (seg.isDictionaryEncoded) {
            int dictSize = seg.dictBytes.length;
            int dictTotalBytes = 0;
            for (byte[] b : seg.dictBytes) dictTotalBytes += 4 + b.length;
            int bw = bitWidth(Math.max(0, dictSize - 1));
            int words = packedLongWords(n, bw);
            int nullLen = hasNulls ? seg.nullBits.length * 8 : 0;
            ByteBuffer bb = ByteBuffer.allocate(4 + nullLen + 4 + dictTotalBytes + 1 + words * 8)
                    .order(ByteOrder.LITTLE_ENDIAN);
            writeNullBits(bb, seg.nullBits);
            bb.putInt(dictSize);
            for (byte[] b : seg.dictBytes) {
                bb.putInt(b.length);
                bb.put(b);
            }
            bb.put((byte) bw);
            packIntDeltas(seg.dictCodes, n, 0, bw, bb);
            return new EncodedBlock(TAG_DICT_BITPACK, bb.array());
        } else {
            int maxLen = 0;
            int rawBytesLen = 0;
            for (int i = 0; i < n; i++) {
                int len = seg.stringLengths[i];
                if (len > maxLen) maxLen = len;
                int end = seg.stringOffsets[i] + len;
                if (end > rawBytesLen) rawBytesLen = end;
            }
            int bw = bitWidth(maxLen);
            int words = packedLongWords(n, bw);
            int nullLen = hasNulls ? seg.nullBits.length * 8 : 0;

            // Try FSST compression when high-cardinality UTF-8 stream compresses by >= 12%
            byte[] fsstBlock = FsstCodec.encodeIfBeneficial(seg.stringBytes, 0, rawBytesLen, 0.88);
            if (fsstBlock != null) {
                ByteBuffer bb = ByteBuffer.allocate(4 + nullLen + 1 + words * 8 + 4 + 4 + fsstBlock.length)
                        .order(ByteOrder.LITTLE_ENDIAN);
                writeNullBits(bb, seg.nullBits);
                bb.put((byte) bw);
                packIntDeltas(seg.stringLengths, n, 0, bw, bb);
                bb.putInt(rawBytesLen);
                bb.putInt(fsstBlock.length);
                bb.put(fsstBlock);
                return new EncodedBlock(TAG_FSST_STRING, bb.array());
            }

            ByteBuffer bb = ByteBuffer.allocate(4 + nullLen + 1 + words * 8 + 4 + rawBytesLen)
                    .order(ByteOrder.LITTLE_ENDIAN);
            writeNullBits(bb, seg.nullBits);
            bb.put((byte) bw);
            packIntDeltas(seg.stringLengths, n, 0, bw, bb);
            bb.putInt(rawBytesLen);
            bb.put(seg.stringBytes, 0, rawBytesLen);
            return new EncodedBlock(TAG_FLAT_STRING, bb.array());
        }
    }

    // =========================================================================
    // Decoding
    // =========================================================================

    public static ColumnSegment decode(DataType type, int rowCount, ZoneMap zm, byte tag, byte[] raw) {
        return decode(type, rowCount, zm, tag, raw, raw.length, null, true);
    }

    public static ColumnSegment decode(DataType type, int rowCount, ZoneMap zm, byte tag,
                                       byte[] raw, int rawLen, ColumnSegment.DecodeScratch scratch, boolean simd) {
        if (rowCount == 0) {
            return switch (type) {
                case INTEGER, DATE -> ColumnSegment.ofInt(type, new int[0], 0, zm, null);
                case BIGINT -> ColumnSegment.ofLong(new long[0], 0, zm, null);
                case DOUBLE -> ColumnSegment.ofDouble(new double[0], 0, zm, null);
                case BOOLEAN -> ColumnSegment.ofBoolean(new byte[0], 0, zm, null);
                case VARCHAR -> ColumnSegment.ofFlatString(new byte[0], new int[0], new int[0], 0, zm, null);
            };
        }

        if (tag == TAG_CONSTANT) {
            return switch (type) {
                case INTEGER, DATE -> {
                    int[] arr = scratch != null ? scratch.ensureInt(rowCount) : new int[rowCount];
                    Arrays.fill(arr, 0, rowCount, zm.minInt);
                    yield ColumnSegment.ofInt(type, arr, rowCount, zm, null);
                }
                case BIGINT -> {
                    long[] arr = scratch != null ? scratch.ensureLong(rowCount) : new long[rowCount];
                    Arrays.fill(arr, 0, rowCount, zm.minLong);
                    yield ColumnSegment.ofLong(arr, rowCount, zm, null);
                }
                case DOUBLE -> {
                    double[] arr = scratch != null ? scratch.ensureDouble(rowCount) : new double[rowCount];
                    Arrays.fill(arr, 0, rowCount, zm.minDouble);
                    yield ColumnSegment.ofDouble(arr, rowCount, zm, null);
                }
                case BOOLEAN -> {
                    byte[] arr = scratch != null ? scratch.ensureBool(rowCount) : new byte[rowCount];
                    Arrays.fill(arr, 0, rowCount, (byte) zm.minInt);
                    yield ColumnSegment.ofBoolean(arr, rowCount, zm, null);
                }
                default -> throw new IllegalStateException("CONSTANT not valid for " + type);
            };
        }

        ByteBuffer bb = ByteBuffer.wrap(raw, 0, rawLen).order(ByteOrder.LITTLE_ENDIAN);
        return switch (tag) {
            case TAG_FOR_BITPACK -> {
                int min = bb.getInt();
                int bw = bb.get() & 0xFF;
                int[] out = scratch != null ? scratch.ensureInt(rowCount) : new int[rowCount];
                com.duckdbj.vector.SimdKernels.unpackIntBitpack(raw, bb.position(), rawLen, rowCount, min, bw, out, simd);
                yield ColumnSegment.ofInt(type, out, rowCount, zm, null);
            }
            case TAG_FOR_LONG_BITPACK -> {
                long min = bb.getLong();
                int bw = bb.get() & 0xFF;
                long[] out = scratch != null ? scratch.ensureLong(rowCount) : new long[rowCount];
                com.duckdbj.vector.SimdKernels.unpackLongBitpack(raw, bb.position(), rawLen, rowCount, min, bw, out, simd);
                yield ColumnSegment.ofLong(out, rowCount, zm, null);
            }
            case TAG_DOUBLE_DECIMAL_BITPACK -> {
                long min = bb.getLong();
                double dScale = bb.getInt();
                int bw = bb.get() & 0xFF;
                double[] out = scratch != null ? scratch.ensureDouble(rowCount) : new double[rowCount];
                com.duckdbj.vector.SimdKernels.unpackDoubleDecimalBitpack(
                        raw, bb.position(), rawLen, rowCount, min, dScale, bw, out, simd);
                yield ColumnSegment.ofDouble(out, rowCount, zm, null);
            }
            case TAG_FOR_BITPACK_NULLABLE -> {
                long[] nullBits = readNullBits(bb);
                int min = bb.getInt();
                int bw = bb.get() & 0xFF;
                int[] out = scratch != null ? scratch.ensureInt(rowCount) : new int[rowCount];
                com.duckdbj.vector.SimdKernels.unpackIntBitpack(raw, bb.position(), rawLen, rowCount, min, bw, out, simd);
                yield ColumnSegment.ofInt(type, out, rowCount, zm, nullBits);
            }
            case TAG_FOR_LONG_BITPACK_NULLABLE -> {
                long[] nullBits = readNullBits(bb);
                long min = bb.getLong();
                int bw = bb.get() & 0xFF;
                long[] out = scratch != null ? scratch.ensureLong(rowCount) : new long[rowCount];
                com.duckdbj.vector.SimdKernels.unpackLongBitpack(raw, bb.position(), rawLen, rowCount, min, bw, out, simd);
                yield ColumnSegment.ofLong(out, rowCount, zm, nullBits);
            }
            case TAG_DOUBLE_DECIMAL_BITPACK_NULLABLE -> {
                long[] nullBits = readNullBits(bb);
                long min = bb.getLong();
                double dScale = bb.getInt();
                int bw = bb.get() & 0xFF;
                double[] out = scratch != null ? scratch.ensureDouble(rowCount) : new double[rowCount];
                com.duckdbj.vector.SimdKernels.unpackDoubleDecimalBitpack(
                        raw, bb.position(), rawLen, rowCount, min, dScale, bw, out, simd);
                yield ColumnSegment.ofDouble(out, rowCount, zm, nullBits);
            }
            case TAG_DICT_BITPACK -> {
                long[] nullBits = readNullBits(bb);
                int dictSize = bb.getInt();
                byte[][] dictBytes = new byte[dictSize][];
                for (int d = 0; d < dictSize; d++) {
                    int len = bb.getInt();
                    byte[] b = new byte[len];
                    bb.get(b);
                    dictBytes[d] = b;
                }
                int bw = bb.get() & 0xFF;
                int[] codes = scratch != null ? scratch.ensureInt(rowCount) : new int[rowCount];
                com.duckdbj.vector.SimdKernels.unpackIntBitpack(raw, bb.position(), rawLen, rowCount, 0, bw, codes, simd);
                yield ColumnSegment.ofDictString(codes, dictBytes, null, rowCount, zm, nullBits);
            }
            case TAG_FLAT_STRING -> {
                long[] nullBits = readNullBits(bb);
                int bw = bb.get() & 0xFF;
                int[] lengths = scratch != null ? scratch.ensureStrLengths(rowCount) : new int[rowCount];
                int packedBytes = packedLongWords(rowCount, bw) * 8;
                int packStart = bb.position();
                com.duckdbj.vector.SimdKernels.unpackIntBitpack(
                        raw, packStart, packStart + packedBytes, rowCount, 0, bw, lengths, simd);
                bb.position(packStart + packedBytes);
                int[] offsets = scratch != null ? scratch.ensureStrOffsets(rowCount) : new int[rowCount];
                int pos = 0;
                for (int i = 0; i < rowCount; i++) {
                    offsets[i] = pos;
                    pos += lengths[i];
                }
                int bytesLen = bb.getInt();
                byte[] bytes = scratch != null ? scratch.ensureStrBytes(bytesLen) : new byte[bytesLen];
                bb.get(bytes, 0, bytesLen);
                yield ColumnSegment.ofFlatString(bytes, offsets, lengths, rowCount, zm, nullBits);
            }
            case TAG_FSST_STRING -> {
                long[] nullBits = readNullBits(bb);
                int bw = bb.get() & 0xFF;
                int[] lengths = scratch != null ? scratch.ensureStrLengths(rowCount) : new int[rowCount];
                int packedBytes = packedLongWords(rowCount, bw) * 8;
                int packStart = bb.position();
                com.duckdbj.vector.SimdKernels.unpackIntBitpack(
                        raw, packStart, packStart + packedBytes, rowCount, 0, bw, lengths, simd);
                bb.position(packStart + packedBytes);
                int[] offsets = scratch != null ? scratch.ensureStrOffsets(rowCount) : new int[rowCount];
                int pos = 0;
                for (int i = 0; i < rowCount; i++) {
                    offsets[i] = pos;
                    pos += lengths[i];
                }
                int rawBytesLen = bb.getInt();
                int fsstLen = bb.getInt();
                byte[] bytes = scratch != null ? scratch.ensureStrBytes(rawBytesLen) : new byte[rawBytesLen + 8];
                FsstCodec.decode(raw, bb.position(), fsstLen, bytes, rawBytesLen);
                yield ColumnSegment.ofFlatString(bytes, offsets, lengths, rowCount, zm, nullBits);
            }
            case TAG_RAW -> {
                long[] nullBits = readNullBits(bb);
                yield switch (type) {
                    case INTEGER, DATE -> {
                        int[] out = scratch != null ? scratch.ensureInt(rowCount) : new int[rowCount];
                        bb.asIntBuffer().get(out, 0, rowCount);
                        yield ColumnSegment.ofInt(type, out, rowCount, zm, nullBits);
                    }
                    case BIGINT -> {
                        long[] out = scratch != null ? scratch.ensureLong(rowCount) : new long[rowCount];
                        bb.asLongBuffer().get(out, 0, rowCount);
                        yield ColumnSegment.ofLong(out, rowCount, zm, nullBits);
                    }
                    case DOUBLE -> {
                        double[] out = scratch != null ? scratch.ensureDouble(rowCount) : new double[rowCount];
                        bb.asDoubleBuffer().get(out, 0, rowCount);
                        yield ColumnSegment.ofDouble(out, rowCount, zm, nullBits);
                    }
                    case BOOLEAN -> {
                        byte[] out = scratch != null ? scratch.ensureBool(rowCount) : new byte[rowCount];
                        bb.get(out, 0, rowCount);
                        yield ColumnSegment.ofBoolean(out, rowCount, zm, nullBits);
                    }
                    default -> throw new IllegalStateException("RAW not valid for " + type);
                };
            }
            default -> throw new IllegalArgumentException("Unknown ColumnCodec tag: " + tag);
        };
    }

    // =========================================================================
    // Bit-packing helpers
    // =========================================================================

    static int bitWidth(long unsignedMax) {
        if (unsignedMax <= 0) return 0;
        return 64 - Long.numberOfLeadingZeros(unsignedMax);
    }

    private static int packedLongWords(int count, int bw) {
        if (bw == 0 || count == 0) return 0;
        long totalBits = (long) count * bw;
        return (int) ((totalBits + 63L) >>> 6);
    }

    private static void packIntDeltas(int[] data, int n, int min, int bw, ByteBuffer bb) {
        if (bw == 0) return;
        long cur = 0;
        int bitPos = 0;
        long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
        for (int i = 0; i < n; i++) {
            long delta = ((long) data[i] - (long) min) & mask;
            cur |= (delta << bitPos);
            bitPos += bw;
            if (bitPos >= 64) {
                bb.putLong(cur);
                bitPos -= 64;
                cur = (bitPos == 0) ? 0L : (delta >>> (bw - bitPos));
            }
        }
        if (bitPos > 0) {
            bb.putLong(cur);
        }
    }

    private static void packLongDeltas(long[] data, int n, long min, int bw, ByteBuffer bb) {
        if (bw == 0) return;
        long cur = 0;
        int bitPos = 0;
        long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
        for (int i = 0; i < n; i++) {
            long delta = (data[i] - min) & mask;
            cur |= (delta << bitPos);
            bitPos += bw;
            if (bitPos >= 64) {
                bb.putLong(cur);
                bitPos -= 64;
                cur = (bitPos == 0) ? 0L : (delta >>> (bw - bitPos));
            }
        }
        if (bitPos > 0) {
            bb.putLong(cur);
        }
    }

    private static void packIntDeltasNullable(int[] data, long[] nullBits, int n, int min, int bw, ByteBuffer bb) {
        if (bw == 0) return;
        long cur = 0;
        int bitPos = 0;
        long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
        for (int i = 0; i < n; i++) {
            long delta = ((nullBits[i >>> 6] & (1L << (i & 63))) == 0)
                    ? 0L
                    : (((long) data[i] - (long) min) & mask);
            cur |= (delta << bitPos);
            bitPos += bw;
            if (bitPos >= 64) {
                bb.putLong(cur);
                bitPos -= 64;
                cur = (bitPos == 0) ? 0L : (delta >>> (bw - bitPos));
            }
        }
        if (bitPos > 0) {
            bb.putLong(cur);
        }
    }

    private static void packLongDeltasNullable(long[] data, long[] nullBits, int n, long min, int bw, ByteBuffer bb) {
        if (bw == 0) return;
        long cur = 0;
        int bitPos = 0;
        long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
        for (int i = 0; i < n; i++) {
            long delta = ((nullBits[i >>> 6] & (1L << (i & 63))) == 0)
                    ? 0L
                    : ((data[i] - min) & mask);
            cur |= (delta << bitPos);
            bitPos += bw;
            if (bitPos >= 64) {
                bb.putLong(cur);
                bitPos -= 64;
                cur = (bitPos == 0) ? 0L : (delta >>> (bw - bitPos));
            }
        }
        if (bitPos > 0) {
            bb.putLong(cur);
        }
    }

    private static void writeNullBits(ByteBuffer bb, long[] nullBits) {
        if (nullBits == null) {
            bb.putInt(0);
        } else {
            bb.putInt(nullBits.length);
            for (long w : nullBits) bb.putLong(w);
        }
    }

    private static long[] readNullBits(ByteBuffer bb) {
        int words = bb.getInt();
        if (words == 0) return null;
        long[] bits = new long[words];
        for (int i = 0; i < words; i++) bits[i] = bb.getLong();
        return bits;
    }

    public static String tagName(byte tag) {
        return switch (tag) {
            case TAG_CONSTANT -> "CONSTANT";
            case TAG_FOR_BITPACK -> "FOR_BITPACK";
            case TAG_DOUBLE_DECIMAL_BITPACK -> "DOUBLE_DECIMAL_BITPACK";
            case TAG_DICT_BITPACK -> "DICT_BITPACK";
            case TAG_FLAT_STRING -> "FLAT_STRING";
            case TAG_RAW -> "RAW";
            case TAG_FOR_LONG_BITPACK -> "FOR_LONG_BITPACK";
            case TAG_FSST_STRING -> "FSST_STRING";
            case TAG_FOR_BITPACK_NULLABLE -> "FOR_BITPACK_NULLABLE";
            case TAG_FOR_LONG_BITPACK_NULLABLE -> "FOR_LONG_BITPACK_NULLABLE";
            case TAG_DOUBLE_DECIMAL_BITPACK_NULLABLE -> "DOUBLE_DECIMAL_BITPACK_NULLABLE";
            default -> "UNKNOWN(" + tag + ")";
        };
    }
}
