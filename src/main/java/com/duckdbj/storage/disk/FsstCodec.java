package com.duckdbj.storage.disk;

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.Arrays;

/**
 * Pure Java 21 implementation of FSST (Fast Static Symbol Table) string compression
 * (Boncz, Neumann, Leis — VLDB 2020).
 *
 * <p>Format of an encoded FSST block:
 * <ul>
 *   <li>1 byte: {@code numSymbols} (unsigned 0..255)</li>
 *   <li>For each symbol {@code 0 .. numSymbols - 1}: 1 byte {@code len} (1..8) followed by {@code len} raw bytes</li>
 *   <li>Remaining bytes: compressed code stream where byte {@code 0..numSymbols-1} emits the
 *       corresponding 1..8-byte symbol and byte {@code 0xFF} (255) is an escape followed by
 *       1 literal byte.</li>
 * </ul>
 *
 * <p>Decompression executes a single unaligned 8-byte little-endian {@link VarHandle} store
 * per symbol with no inner length loop when the output buffer has at least 8 bytes of trailing guard space.
 */
public final class FsstCodec {
    private static final int MAX_SYMBOLS = 255;
    private static final int ESCAPE_CODE = 255;
    private static final int SAMPLE_TARGET = 16384;
    private static final int SAMPLE_SLICE = 256;
    private static final int GENERATIONS = 5;

    private static final int TWO_CAP = 1024;
    private static final int TWO_MASK = TWO_CAP - 1;
    private static final int HASH_CAP = 2048;
    private static final int HASH_MASK = HASH_CAP - 1;

    private static final VarHandle LONG_LE =
            MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);

    private static final long[] LEN_MASKS = {
            0L,
            0xFFL,
            0xFFFFL,
            0xFFFFFFL,
            0xFFFFFFFFL,
            0xFFFFFFFFFFL,
            0xFFFFFFFFFFFFL,
            0xFFFFFFFFFFFFFFL,
            -1L
    };

    private FsstCodec() {}

    /**
     * Compresses {@code src[srcOff .. srcOff + srcLen)} with FSST if the resulting block
     * (symbol table header + compressed stream) is strictly smaller than {@code srcLen * maxRatio}.
     * Returns {@code null} if the input is too small or does not compress well enough.
     */
    public static byte[] encodeIfBeneficial(byte[] src, int srcOff, int srcLen, double maxRatio) {
        if (srcLen < 256) return null;
        int budget = (int) (srcLen * maxRatio);
        if (budget <= 16) return null;
        return encodeInternal(src, srcOff, srcLen, budget);
    }

    /**
     * Always compresses {@code src[srcOff .. srcOff + srcLen)} into a valid FSST block.
     */
    public static byte[] encode(byte[] src, int srcOff, int srcLen) {
        return encodeInternal(src, srcOff, srcLen, Integer.MAX_VALUE);
    }

    /**
     * Decodes an FSST block from {@code src[srcOff .. srcOff + srcLen)} into
     * {@code dst[0 .. expectedOutLen)}.
     * When {@code dst.length >= expectedOutLen + 8}, every symbol is decoded via a single
     * branchless 8-byte unaligned {@link VarHandle} store.
     *
     * @return the number of decoded bytes (equals {@code expectedOutLen})
     */
    public static int decode(byte[] src, int srcOff, int srcLen, byte[] dst, int expectedOutLen) {
        int pos = srcOff;
        int end = srcOff + srcLen;
        if (pos >= end) {
            if (expectedOutLen != 0) {
                throw new IllegalArgumentException("Truncated FSST block");
            }
            return 0;
        }
        int numSymbols = src[pos++] & 0xFF;
        long[] symVal = new long[256];
        byte[] symLen = new byte[256];
        for (int c = 0; c < numSymbols; c++) {
            int len = src[pos++] & 0xFF;
            long v = 0L;
            for (int b = 0; b < len; b++) {
                v |= (src[pos++] & 0xFFL) << (b << 3);
            }
            symVal[c] = v;
            symLen[c] = (byte) len;
        }

        int outPos = 0;
        if (dst.length >= expectedOutLen + 8) {
            // Fast path: 8-byte trailing guard allows unconditional 1-instruction LONG_LE stores
            while (pos + 4 <= end) {
                int c0 = src[pos] & 0xFF;
                int c1 = src[pos + 1] & 0xFF;
                int c2 = src[pos + 2] & 0xFF;
                int c3 = src[pos + 3] & 0xFF;
                if (c0 != ESCAPE_CODE && c1 != ESCAPE_CODE && c2 != ESCAPE_CODE && c3 != ESCAPE_CODE) {
                    LONG_LE.set(dst, outPos, symVal[c0]);
                    outPos += symLen[c0];
                    LONG_LE.set(dst, outPos, symVal[c1]);
                    outPos += symLen[c1];
                    LONG_LE.set(dst, outPos, symVal[c2]);
                    outPos += symLen[c2];
                    LONG_LE.set(dst, outPos, symVal[c3]);
                    outPos += symLen[c3];
                    pos += 4;
                } else {
                    pos++;
                    if (c0 == ESCAPE_CODE) {
                        dst[outPos++] = src[pos++];
                    } else {
                        LONG_LE.set(dst, outPos, symVal[c0]);
                        outPos += symLen[c0];
                    }
                }
            }
            while (pos < end) {
                int code = src[pos++] & 0xFF;
                if (code == ESCAPE_CODE) {
                    dst[outPos++] = src[pos++];
                } else {
                    LONG_LE.set(dst, outPos, symVal[code]);
                    outPos += symLen[code];
                }
            }
        } else {
            // Safe path when caller did not allocate +8 guard bytes
            int safeOutLimit = dst.length - 8;
            while (pos < end) {
                int code = src[pos++] & 0xFF;
                if (code == ESCAPE_CODE) {
                    dst[outPos++] = src[pos++];
                } else {
                    int sl = symLen[code];
                    long sv = symVal[code];
                    if (outPos <= safeOutLimit) {
                        LONG_LE.set(dst, outPos, sv);
                        outPos += sl;
                    } else {
                        for (int b = 0; b < sl; b++) {
                            dst[outPos++] = (byte) (sv >>> (b << 3));
                        }
                    }
                }
            }
        }
        if (outPos != expectedOutLen) {
            throw new IllegalStateException("FSST decode length mismatch: got " + outPos + ", expected " + expectedOutLen);
        }
        return outPos;
    }

    // =========================================================================
    // Training & Encoding
    // =========================================================================

    private static byte[] encodeInternal(byte[] src, int srcOff, int srcLen, int maxOutputBytes) {
        if (srcLen == 0) {
            return new byte[]{0};
        }

        // 1. Build representative <= 16 KB sample (padded with +8 bytes for safe LONG_LE reads)
        byte[] sample;
        int sampleLen;
        if (srcLen <= SAMPLE_TARGET) {
            sampleLen = srcLen;
            sample = new byte[sampleLen + 8];
            System.arraycopy(src, srcOff, sample, 0, sampleLen);
        } else {
            int numSlices = SAMPLE_TARGET / SAMPLE_SLICE;
            sampleLen = numSlices * SAMPLE_SLICE;
            sample = new byte[sampleLen + 8];
            long stride = (long) (srcLen - SAMPLE_SLICE) / Math.max(1, numSlices - 1);
            for (int s = 0; s < numSlices; s++) {
                int off = srcOff + (int) (s * stride);
                System.arraycopy(src, off, sample, s * SAMPLE_SLICE, SAMPLE_SLICE);
            }
        }

        // 2. Train symbol table over 5 generations
        SymbolTable table = train(sample, sampleLen);

        // 3. Measure serialized header size
        int headerSize = 1;
        for (int c = 0; c < table.numSymbols; c++) {
            headerSize += 1 + table.symLen[c];
        }
        if (headerSize >= maxOutputBytes) {
            return null;
        }

        // 4. Encode full input buffer
        int outCap = (maxOutputBytes < Integer.MAX_VALUE)
                ? maxOutputBytes
                : (headerSize + srcLen * 2);
        byte[] out = new byte[outCap];
        int outPos = 0;
        out[outPos++] = (byte) table.numSymbols;
        for (int c = 0; c < table.numSymbols; c++) {
            int sl = table.symLen[c];
            long sv = table.symVal[c];
            out[outPos++] = (byte) sl;
            for (int b = 0; b < sl; b++) {
                out[outPos++] = (byte) (sv >>> (b << 3));
            }
        }

        int[] oneByte = table.oneByte;
        short[] twoKey = table.twoKey;
        int[] twoCode = table.twoCode;
        long[] hashVal = table.hashVal;
        long[] hashMask = table.hashMask;
        byte[] hashLen = table.hashLen;
        int[] hashCode = table.hashCode;

        int pos = srcOff;
        int end = srcOff + srcLen;
        int safeEnd = end - 8;
        int outLimit = outCap - 2; // room for a 2-byte escape sequence

        while (pos < end) {
            if (outPos > outLimit) {
                if (maxOutputBytes < Integer.MAX_VALUE) {
                    return null; // exceeded compression budget
                }
                out = Arrays.copyOf(out, out.length * 2);
                outLimit = out.length - 2;
            }
            int rem = end - pos;
            long word = (pos <= safeEnd)
                    ? (long) LONG_LE.get(src, pos)
                    : readTailLongLE(src, pos, end);

            if (rem >= 3) {
                int h = hash3((int) (word & 0xFFFFFFL)) & HASH_MASK;
                int matchedCode = -1;
                int matchedLen = 0;
                while (true) {
                    int c = hashCode[h];
                    if (c == -1) break;
                    int sl = hashLen[h];
                    if (sl <= rem && (word & hashMask[h]) == hashVal[h]) {
                        matchedCode = c;
                        matchedLen = sl;
                        break;
                    }
                    h = (h + 1) & HASH_MASK;
                }
                if (matchedCode != -1) {
                    out[outPos++] = (byte) matchedCode;
                    pos += matchedLen;
                    continue;
                }
            }
            if (rem >= 2) {
                short key2 = (short) (word & 0xFFFFL);
                int h2 = hash2(key2 & 0xFFFF) & TWO_MASK;
                int matchedCode = -1;
                while (true) {
                    int c = twoCode[h2];
                    if (c == -1) break;
                    if (twoKey[h2] == key2) {
                        matchedCode = c;
                        break;
                    }
                    h2 = (h2 + 1) & TWO_MASK;
                }
                if (matchedCode != -1) {
                    out[outPos++] = (byte) matchedCode;
                    pos += 2;
                    continue;
                }
            }
            int b0 = (int) (word & 0xFFL);
            int c1 = oneByte[b0];
            if (c1 != -1) {
                out[outPos++] = (byte) c1;
            } else {
                out[outPos++] = (byte) ESCAPE_CODE;
                out[outPos++] = (byte) b0;
            }
            pos++;
        }

        if (outPos >= maxOutputBytes) {
            return null;
        }
        return (outPos == out.length) ? out : Arrays.copyOf(out, outPos);
    }

    private static SymbolTable train(byte[] sample, int sampleLen) {
        SymbolTable table = new SymbolTable();
        int[] count1 = new int[512];

        // Open-addressed pair frequency map: key = (prevTok << 9) | curTok
        final int pairCap = 16384;
        final int pairMask = pairCap - 1;
        int[] pairKey = new int[pairCap];
        int[] pairCnt = new int[pairCap];
        int[] pairUsedSlots = new int[pairCap];

        // Candidate deduplication map: (val, len) -> gain
        final int candCap = 16384;
        final int candMask = candCap - 1;
        long[] candVal = new long[candCap];
        byte[] candLen = new byte[candCap];
        long[] candGain = new long[candCap];
        int[] candUsedSlots = new int[candCap];

        int[] sampleFracs = {2048, 4096, 8192, 12288, SAMPLE_TARGET};

        for (int gen = 0; gen < GENERATIONS; gen++) {
            Arrays.fill(count1, 0);
            int pairUsed = 0;
            int lim = Math.min(sampleLen, sampleFracs[gen]);

            int prevTok = -1;
            int prevLen = 0;
            int pos = 0;
            while (pos < lim) {
                int rem = lim - pos;
                long word = (long) LONG_LE.get(sample, pos); // sample has +8 guard bytes
                int tok = -1;
                int tokLen = 1;

                if (table.numSymbols > 0) {
                    if (rem >= 3) {
                        int h = hash3((int) (word & 0xFFFFFFL)) & HASH_MASK;
                        while (true) {
                            int c = table.hashCode[h];
                            if (c == -1) break;
                            int sl = table.hashLen[h];
                            if (sl <= rem && (word & table.hashMask[h]) == table.hashVal[h]) {
                                tok = c;
                                tokLen = sl;
                                break;
                            }
                            h = (h + 1) & HASH_MASK;
                        }
                    }
                    if (tok == -1 && rem >= 2) {
                        short key2 = (short) (word & 0xFFFFL);
                        int h2 = hash2(key2 & 0xFFFF) & TWO_MASK;
                        while (true) {
                            int c = table.twoCode[h2];
                            if (c == -1) break;
                            if (table.twoKey[h2] == key2) {
                                tok = c;
                                tokLen = 2;
                                break;
                            }
                            h2 = (h2 + 1) & TWO_MASK;
                        }
                    }
                    if (tok == -1) {
                        int c1 = table.oneByte[(int) (word & 0xFFL)];
                        if (c1 != -1) {
                            tok = c1;
                            tokLen = 1;
                        }
                    }
                }
                if (tok == -1) {
                    tok = 256 + (int) (word & 0xFFL);
                    tokLen = 1;
                }

                count1[tok]++;
                if (prevTok != -1 && prevLen + tokLen <= 8) {
                    int pk = (prevTok << 9) | tok;
                    int slot = hashPair(pk) & pairMask;
                    while (true) {
                        int cnt = pairCnt[slot];
                        if (cnt == 0) {
                            if (pairUsed < pairCap - 2048) {
                                pairKey[slot] = pk;
                                pairCnt[slot] = 1;
                                pairUsedSlots[pairUsed++] = slot;
                            }
                            break;
                        }
                        if (pairKey[slot] == pk) {
                            pairCnt[slot] = cnt + 1;
                            break;
                        }
                        slot = (slot + 1) & pairMask;
                    }
                }
                prevTok = tok;
                prevLen = tokLen;
                pos += tokLen;
            }

            // Collect candidate symbols (single tokens + merged pairs) with their byte gain
            int candUsed = 0;
            for (int t = 0; t < 512; t++) {
                int c = count1[t];
                if (c == 0) continue;
                long sv;
                int sl;
                if (t < 256) {
                    sv = table.symVal[t];
                    sl = table.symLen[t];
                } else {
                    sv = t - 256;
                    sl = 1;
                }
                long gain = (long) c * sl;
                candUsed = addCandidate(candVal, candLen, candGain, candUsedSlots, candUsed, candMask, sv, sl, gain);
            }

            for (int p = 0; p < pairUsed; p++) {
                int slot = pairUsedSlots[p];
                int pk = pairKey[slot];
                int c = pairCnt[slot];
                pairCnt[slot] = 0; // reset for next generation
                int t1 = pk >>> 9;
                int t2 = pk & 511;
                long v1 = (t1 < 256) ? table.symVal[t1] : (t1 - 256);
                int l1 = (t1 < 256) ? table.symLen[t1] : 1;
                long v2 = (t2 < 256) ? table.symVal[t2] : (t2 - 256);
                int l2 = (t2 < 256) ? table.symLen[t2] : 1;
                int mergedLen = l1 + l2;
                long mergedVal = v1 | (v2 << (l1 << 3));
                long gain = (long) c * mergedLen;
                candUsed = addCandidate(candVal, candLen, candGain, candUsedSlots, candUsed, candMask,
                        mergedVal, mergedLen, gain);
            }

            // Extract top <= 255 candidates by gain descending
            long[] topVal = new long[candUsed];
            byte[] topLen = new byte[candUsed];
            long[] topGain = new long[candUsed];
            Integer[] order = new Integer[candUsed];
            for (int i = 0; i < candUsed; i++) {
                int slot = candUsedSlots[i];
                topVal[i] = candVal[slot];
                topLen[i] = candLen[slot];
                topGain[i] = candGain[slot];
                candLen[slot] = 0; // reset for next generation
                order[i] = i;
            }
            Arrays.sort(order, (a, b) -> {
                int cmp = Long.compare(topGain[b], topGain[a]);
                if (cmp != 0) return cmp;
                return Byte.compare(topLen[b], topLen[a]);
            });

            int keep = Math.min(MAX_SYMBOLS, candUsed);
            long[] chosenVal = new long[keep];
            byte[] chosenLen = new byte[keep];
            for (int i = 0; i < keep; i++) {
                int idx = order[i];
                chosenVal[i] = topVal[idx];
                chosenLen[i] = topLen[idx];
            }
            table.rebuild(chosenVal, chosenLen, keep);
        }
        return table;
    }

    private static int addCandidate(long[] candVal, byte[] candLen, long[] candGain,
                                    int[] candUsedSlots, int candUsed, int candMask,
                                    long val, int len, long gain) {
        int slot = hashSym(val, len) & candMask;
        while (true) {
            byte el = candLen[slot];
            if (el == 0) {
                if (candUsed < candLen.length - 1024) {
                    candVal[slot] = val;
                    candLen[slot] = (byte) len;
                    candGain[slot] = gain;
                    candUsedSlots[candUsed++] = slot;
                }
                return candUsed;
            }
            if (el == len && candVal[slot] == val) {
                candGain[slot] += gain;
                return candUsed;
            }
            slot = (slot + 1) & candMask;
        }
    }

    private static int hash2(int v) {
        return (v * 0x9E3779B1) >>> 22;
    }

    private static int hash3(int v) {
        return (v * 0x9E3779B1) >>> 21;
    }

    private static int hashPair(int pk) {
        int h = pk * 0x9E3779B9;
        return h ^ (h >>> 16);
    }

    private static int hashSym(long val, int len) {
        long h = val ^ (len * 0x9E3779B97F4A7C15L);
        h ^= (h >>> 33);
        h *= 0xFF51AFD7ED558CCDL;
        h ^= (h >>> 33);
        return (int) h;
    }

    private static long readTailLongLE(byte[] src, int pos, int end) {
        int rem = Math.min(8, end - pos);
        long word = 0L;
        for (int b = 0; b < rem; b++) {
            word |= (src[pos + b] & 0xFFL) << (b << 3);
        }
        return word;
    }

    private static final class SymbolTable {
        int numSymbols = 0;
        final long[] symVal = new long[MAX_SYMBOLS];
        final byte[] symLen = new byte[MAX_SYMBOLS];

        final int[] oneByte = new int[256];
        final short[] twoKey = new short[TWO_CAP];
        final int[] twoCode = new int[TWO_CAP];
        final long[] hashVal = new long[HASH_CAP];
        final long[] hashMask = new long[HASH_CAP];
        final byte[] hashLen = new byte[HASH_CAP];
        final int[] hashCode = new int[HASH_CAP];

        SymbolTable() {
            Arrays.fill(oneByte, -1);
            Arrays.fill(twoCode, -1);
            Arrays.fill(hashCode, -1);
        }

        void rebuild(long[] vals, byte[] lens, int count) {
            this.numSymbols = count;
            Arrays.fill(oneByte, -1);
            Arrays.fill(twoCode, -1);
            Arrays.fill(hashCode, -1);

            for (int c = 0; c < count; c++) {
                symVal[c] = vals[c];
                symLen[c] = lens[c];
            }

            // Insert 3..8-byte symbols in strictly descending length order so linear probing
            // always encounters the longest matching symbol for any 3-byte prefix first.
            for (int targetLen = 8; targetLen >= 3; targetLen--) {
                long mask = LEN_MASKS[targetLen];
                for (int c = 0; c < count; c++) {
                    if (lens[c] != targetLen) continue;
                    long v = vals[c];
                    int h = hash3((int) (v & 0xFFFFFFL)) & HASH_MASK;
                    while (hashCode[h] != -1) {
                        h = (h + 1) & HASH_MASK;
                    }
                    hashVal[h] = v;
                    hashMask[h] = mask;
                    hashLen[h] = (byte) targetLen;
                    hashCode[h] = c;
                }
            }

            // Insert 2-byte and 1-byte symbols
            for (int c = 0; c < count; c++) {
                int sl = lens[c];
                if (sl == 2) {
                    short k2 = (short) (vals[c] & 0xFFFFL);
                    int h2 = hash2(k2 & 0xFFFF) & TWO_MASK;
                    while (twoCode[h2] != -1) {
                        h2 = (h2 + 1) & TWO_MASK;
                    }
                    twoKey[h2] = k2;
                    twoCode[h2] = c;
                } else if (sl == 1) {
                    oneByte[(int) (vals[c] & 0xFFL)] = c;
                }
            }
        }
    }
}
