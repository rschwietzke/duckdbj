package com.duckdbj.vector;

import com.duckdbj.types.DataType;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

/**
 * Dual-mode string vector supporting both:
 *  - Dictionary-encoded mode (integer codes referencing a dictionary array)
 *  - Flat byte arena mode (bytes[], offsets[], lengths[])
 */
public final class StringColumnVector extends ColumnVector {
    private static final byte[] EMPTY_BYTES = new byte[0];
    private static final VarHandle LONG_LE =
            MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);

    public byte[] bytes;
    public int[] offsets;
    public int[] lengths;
    public int bytesUsed;
    private byte[] ownedBytes = EMPTY_BYTES;
    private boolean externalBytes;

    // Optional dictionary encoding
    public boolean isDictionaryEncoded;
    public int[] dictCodes;
    public byte[][] dictValues;
    public int dictSize;

    public StringColumnVector(int capacity) {
        super(DataType.VARCHAR, capacity);
        this.offsets = new int[capacity];
        this.lengths = new int[capacity];
        this.bytes = EMPTY_BYTES;
        this.bytesUsed = 0;
        this.isDictionaryEncoded = false;
    }

    @Override
    public void reset() {
        super.reset();
        if (externalBytes) {
            this.bytes = ownedBytes;
            this.externalBytes = false;
        }
        this.bytesUsed = 0;
        this.isDictionaryEncoded = false;
        this.dictValues = null;
        this.dictSize = 0;
    }

    public void setExternalBuffer(byte[] externalBuf) {
        if (!externalBytes) {
            ownedBytes = this.bytes;
        }
        this.bytes = externalBuf != null ? externalBuf : EMPTY_BYTES;
        this.bytesUsed = -1;
        this.externalBytes = true;
        this.isDictionaryEncoded = false;
        this.dictValues = null;
        this.dictSize = 0;
    }

    @Override
    public void ensureCapacity(int cap) {
        if (offsets.length < cap) {
            int newCap = Math.max(cap, offsets.length * 2);
            offsets = Arrays.copyOf(offsets, newCap);
            lengths = Arrays.copyOf(lengths, newCap);
            if (dictCodes != null) {
                dictCodes = Arrays.copyOf(dictCodes, newCap);
            }
            capacity = newCap;
        }
    }

    public void ensureByteCapacity(int needed) {
        if (externalBytes) {
            this.bytes = ownedBytes;
            this.externalBytes = false;
            this.bytesUsed = 0;
        }
        if (bytes.length < needed) {
            int nextCap = bytes.length == 0 ? Math.max(64, capacity * 16) : bytes.length * 2;
            bytes = Arrays.copyOf(bytes, Math.max(needed, nextCap));
            ownedBytes = bytes;
        }
    }

    public void ensureDictCodes(int cap) {
        if (dictCodes == null || dictCodes.length < cap) {
            dictCodes = new int[Math.max(cap, capacity)];
        }
    }

    public void setString(int row, byte[] src, int off, int len) {
        if (externalBytes) {
            this.bytes = ownedBytes;
            this.externalBytes = false;
            this.bytesUsed = 0;
        }
        ensureCapacity(row + 1);
        ensureByteCapacity(bytesUsed + len);
        System.arraycopy(src, off, bytes, bytesUsed, len);
        offsets[row] = bytesUsed;
        lengths[row] = len;
        bytesUsed += len;
        validity.setValid(row);
    }

    public void setString(int row, String s) {
        byte[] b = s.getBytes(StandardCharsets.UTF_8);
        setString(row, b, 0, b.length);
    }

    public byte[] getBytesRef(int row) {
        return isDictionaryEncoded ? dictValues[dictCodes[row]] : bytes;
    }

    public int getOffset(int row) {
        return isDictionaryEncoded ? 0 : offsets[row];
    }

    public int getLength(int row) {
        return isDictionaryEncoded ? dictValues[dictCodes[row]].length : lengths[row];
    }

    public String getString(int row) {
        if (!validity.isValid(row)) {
            return null;
        }
        if (isDictionaryEncoded) {
            byte[] v = dictValues[dictCodes[row]];
            return new String(v, StandardCharsets.UTF_8);
        }
        return new String(bytes, offsets[row], lengths[row], StandardCharsets.UTF_8);
    }

    @Override
    public Object getBoxed(int row) {
        return getString(row);
    }

    public boolean equalsRow(int row, byte[] target) {
        if (isDictionaryEncoded) {
            byte[] v = dictValues[dictCodes[row]];
            return Arrays.equals(v, target);
        }
        int len = lengths[row];
        if (len != target.length) {
            return false;
        }
        return Arrays.equals(bytes, offsets[row], offsets[row] + len, target, 0, target.length);
    }

    @Override
    public void copyRowFrom(ColumnVector src, int srcRow, int dstRow) {
        StringColumnVector s = (StringColumnVector) src;
        if (!s.validity.isValid(srcRow)) {
            validity.setNull(dstRow, capacity);
            lengths[dstRow] = 0;
            offsets[dstRow] = bytesUsed;
            return;
        }
        if (s.isDictionaryEncoded) {
            byte[] v = s.dictValues[s.dictCodes[srcRow]];
            setString(dstRow, v, 0, v.length);
        } else {
            setString(dstRow, s.bytes, s.offsets[srcRow], s.lengths[srcRow]);
        }
    }

    @Override
    public void copyAllFrom(ColumnVector src, int count, SelectionVector sel) {
        StringColumnVector s = (StringColumnVector) src;
        reset();
        ensureCapacity(count);
        if (s.isDictionaryEncoded) {
            isDictionaryEncoded = true;
            dictValues = s.dictValues;
            dictSize = s.dictSize;
            ensureDictCodes(count);
            if (sel == null) {
                System.arraycopy(s.dictCodes, 0, dictCodes, 0, count);
                validity.copyFrom(s.validity, count);
            } else {
                int n = sel.size;
                int[] idx = sel.indices;
                int[] sc = s.dictCodes;
                int[] dc = dictCodes;
                if (s.validity.allValid) {
                    validity.resetAllValid();
                    for (int i = 0; i < n; i++) {
                        dc[i] = sc[idx[i]];
                    }
                } else {
                    validity.resetAllValid();
                    for (int i = 0; i < n; i++) {
                        int r = idx[i];
                        dc[i] = sc[r];
                        if (!s.validity.isValid(r)) {
                            validity.setNull(i, capacity);
                        }
                    }
                }
            }
            return;
        }

        if (sel == null && !s.externalBytes && s.bytesUsed >= 0) {
            ensureByteCapacity(s.bytesUsed);
            System.arraycopy(s.bytes, 0, bytes, 0, s.bytesUsed);
            System.arraycopy(s.offsets, 0, offsets, 0, count);
            System.arraycopy(s.lengths, 0, lengths, 0, count);
            bytesUsed = s.bytesUsed;
            validity.copyFrom(s.validity, count);
        } else if (sel == null) {
            validity.resetAllValid();
            for (int i = 0; i < count; i++) {
                if (!s.validity.isValid(i)) {
                    validity.setNull(i, capacity);
                    offsets[i] = bytesUsed;
                    lengths[i] = 0;
                } else {
                    setString(i, s.bytes, s.offsets[i], s.lengths[i]);
                }
            }
        } else {
            int n = sel.size;
            int[] idx = sel.indices;
            validity.resetAllValid();
            for (int i = 0; i < n; i++) {
                int r = idx[i];
                if (!s.validity.isValid(r)) {
                    validity.setNull(i, capacity);
                    offsets[i] = bytesUsed;
                    lengths[i] = 0;
                } else {
                    setString(i, s.bytes, s.offsets[r], s.lengths[r]);
                }
            }
        }
    }

    public static boolean containsBytes(byte[] haystack, int hOff, int hLen, byte[] needle) {
        int nLen = needle.length;
        if (nLen == 0) return true;
        if (nLen > hLen) return false;
        byte first = needle[0];
        int max = hOff + hLen - nLen;
        for (int i = hOff; i <= max; i++) {
            if (haystack[i] != first) {
                continue;
            }
            int j = 1;
            while (j < nLen && haystack[i + j] == needle[j]) {
                j++;
            }
            if (j == nLen) {
                return true;
            }
        }
        return false;
    }

    public static int compareBytes(byte[] a, int aOff, int aLen, byte[] b, int bOff, int bLen) {
        return Arrays.compareUnsigned(a, aOff, aOff + aLen, b, bOff, bOff + bLen);
    }

    public static long hashInline16(long f8, long l8, int len) {
        long h = f8 ^ ((long) len * 0x9E3779B97F4A7C15L);
        h = (h ^ (h >>> 30)) * 0xbf58476d1ce4e5b9L;
        if (len > 8) {
            h ^= l8;
            h = (h ^ (h >>> 30)) * 0xbf58476d1ce4e5b9L;
        }
        h = (h ^ (h >>> 27)) * 0x94d049bb133111ebL;
        return h ^ (h >>> 31);
    }

    public static long hashBytes(byte[] buf, int off, int len) {
        if (len <= 16) {
            long f8;
            if (len >= 8) {
                f8 = (long) LONG_LE.get(buf, off);
            } else {
                f8 = 0L;
                for (int i = 0; i < len; i++) {
                    f8 |= (buf[off + i] & 0xFFL) << (i << 3);
                }
            }
            long l8 = len > 8 ? (long) LONG_LE.get(buf, off + len - 8) : 0L;
            return hashInline16(f8, l8, len);
        }
        long h = ((long) len * 0x9E3779B97F4A7C15L) ^ 0xcbf29ce484222325L;
        int end = off + len;
        int limit = end - 8;
        for (int p = off; p < limit; p += 8) {
            h ^= (long) LONG_LE.get(buf, p);
            h = (h ^ (h >>> 30)) * 0xbf58476d1ce4e5b9L;
        }
        h ^= (long) LONG_LE.get(buf, end - 8);
        h = (h ^ (h >>> 30)) * 0xbf58476d1ce4e5b9L;
        h = (h ^ (h >>> 27)) * 0x94d049bb133111ebL;
        return h ^ (h >>> 31);
    }

    public void flattenInPlace(int count) {
        if (!isDictionaryEncoded) return;
        int totalBytes = 0;
        for (int i = 0; i < count; i++) {
            totalBytes += dictValues[dictCodes[i]].length;
        }
        ensureCapacity(count);
        ensureByteCapacity(totalBytes);
        int pos = 0;
        for (int i = 0; i < count; i++) {
            byte[] v = dictValues[dictCodes[i]];
            System.arraycopy(v, 0, bytes, pos, v.length);
            offsets[i] = pos;
            lengths[i] = v.length;
            pos += v.length;
        }
        bytesUsed = pos;
        isDictionaryEncoded = false;
        dictValues = null;
        dictSize = 0;
    }
}
