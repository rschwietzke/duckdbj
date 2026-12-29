package com.duckdbj.vector;

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorShuffle;
import jdk.incubator.vector.VectorSpecies;

/**
 * Vector API (SIMD) kernels alongside matching scalar implementations.
 * Automatically leverages AVX2 / AVX-512 on x86_64 via SPECIES_PREFERRED.
 */
public final class SimdKernels {
    private static final VectorSpecies<Integer> INT_SPECIES = IntVector.SPECIES_PREFERRED;
    private static final VectorSpecies<Long> LONG_SPECIES = LongVector.SPECIES_PREFERRED;
    private static final VectorSpecies<Double> DOUBLE_SPECIES = DoubleVector.SPECIES_PREFERRED;
    private static final VarHandle LONG_LE = MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);
    private static final VarHandle INT_LE = MethodHandles.byteArrayViewVarHandle(int[].class, ByteOrder.LITTLE_ENDIAN);

    // Precomputed byte-permute shuffles & per-lane bit shifts for 1..25-bit SIMD unpacking
    private static final boolean HAS_512_UNPACK =
            ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN && INT_SPECIES.vectorBitSize() >= 512;
    private static final boolean HAS_256_UNPACK =
            ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN && INT_SPECIES.vectorBitSize() >= 256;

    private static final VectorSpecies<Byte> B512 = ByteVector.SPECIES_512;
    private static final VectorSpecies<Integer> I512 = IntVector.SPECIES_512;
    private static final VectorSpecies<Long> L512 = LongVector.SPECIES_512;
    private static final VectorSpecies<Double> D512 = DoubleVector.SPECIES_512;

    private static final VectorSpecies<Byte> B256 = ByteVector.SPECIES_256;
    private static final VectorSpecies<Integer> I256 = IntVector.SPECIES_256;
    private static final VectorSpecies<Long> L256 = LongVector.SPECIES_256;
    private static final VectorSpecies<Double> D256 = DoubleVector.SPECIES_256;

    @SuppressWarnings("unchecked")
    private static final VectorShuffle<Byte>[] SHUF_512 = new VectorShuffle[26];
    private static final IntVector[] SHIFT_512 = new IntVector[26];

    @SuppressWarnings("unchecked")
    private static final VectorShuffle<Byte>[] SHUF_256 = new VectorShuffle[26];
    private static final IntVector[] SHIFT_256 = new IntVector[26];

    static {
        int[] idx64 = new int[64];
        int[] sh16 = new int[16];
        int[] idx32 = new int[32];
        int[] sh8 = new int[8];
        for (int bw = 1; bw <= 25; bw++) {
            for (int k = 0; k < 16; k++) {
                int bitOff = k * bw;
                int byteOff = bitOff >>> 3;
                sh16[k] = bitOff & 7;
                idx64[k * 4] = byteOff;
                idx64[k * 4 + 1] = byteOff + 1;
                idx64[k * 4 + 2] = byteOff + 2;
                idx64[k * 4 + 3] = byteOff + 3;
            }
            SHUF_512[bw] = VectorShuffle.fromArray(B512, idx64, 0);
            SHIFT_512[bw] = IntVector.fromArray(I512, sh16, 0);

            for (int k = 0; k < 8; k++) {
                int bitOff = k * bw;
                int byteOff = bitOff >>> 3;
                sh8[k] = bitOff & 7;
                idx32[k * 4] = byteOff;
                idx32[k * 4 + 1] = byteOff + 1;
                idx32[k * 4 + 2] = byteOff + 2;
                idx32[k * 4 + 3] = byteOff + 3;
            }
            SHUF_256[bw] = VectorShuffle.fromArray(B256, idx32, 0);
            SHIFT_256[bw] = IntVector.fromArray(I256, sh8, 0);
        }
    }

    private SimdKernels() {}

    public static int filterIntRange(int[] data, int count, int low, boolean lowIncl, int high, boolean highIncl,
                                     int[] outSel, boolean simd) {
        if (!simd) {
            return filterIntRangeScalar(data, count, low, lowIncl, high, highIncl, outSel);
        }
        IntVector vLow = IntVector.broadcast(INT_SPECIES, low);
        IntVector vHigh = IntVector.broadcast(INT_SPECIES, high);
        int lanes = INT_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);
        int upper = INT_SPECIES.loopBound(count);
        int out = 0;
        int i = 0;
        if (lowIncl && highIncl) {
            for (; i < upper; i += lanes) {
                IntVector v = IntVector.fromArray(INT_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GE, vLow).and(v.compare(VectorOperators.LE, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        } else if (lowIncl) {
            for (; i < upper; i += lanes) {
                IntVector v = IntVector.fromArray(INT_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GE, vLow).and(v.compare(VectorOperators.LT, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        } else if (highIncl) {
            for (; i < upper; i += lanes) {
                IntVector v = IntVector.fromArray(INT_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GT, vLow).and(v.compare(VectorOperators.LE, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        } else {
            for (; i < upper; i += lanes) {
                IntVector v = IntVector.fromArray(INT_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GT, vLow).and(v.compare(VectorOperators.LT, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        }
        for (; i < count; i++) {
            int val = data[i];
            boolean okLow = lowIncl ? val >= low : val > low;
            boolean okHigh = highIncl ? val <= high : val < high;
            if (okLow && okHigh) {
                outSel[out++] = i;
            }
        }
        return out;
    }

    public static int filterIntRangeScalar(int[] data, int count, int low, boolean lowIncl, int high, boolean highIncl,
                                           int[] outSel) {
        int out = 0;
        if (lowIncl && !highIncl) {
            for (int i = 0; i < count; i++) {
                int v = data[i];
                if (v >= low && v < high) outSel[out++] = i;
            }
        } else if (lowIncl && highIncl) {
            for (int i = 0; i < count; i++) {
                int v = data[i];
                if (v >= low && v <= high) outSel[out++] = i;
            }
        } else if (!lowIncl && highIncl) {
            for (int i = 0; i < count; i++) {
                int v = data[i];
                if (v > low && v <= high) outSel[out++] = i;
            }
        } else {
            for (int i = 0; i < count; i++) {
                int v = data[i];
                if (v > low && v < high) outSel[out++] = i;
            }
        }
        return out;
    }

    public static int filterIntCmp(int[] data, int count, int val, int cmpOp, int[] outSel, boolean simd) {
        // cmpOp: 0=EQ, 1=NEQ, 2=LT, 3=LE, 4=GT, 5=GE
        if (!simd) {
            return filterIntCmpScalar(data, count, val, cmpOp, outSel);
        }
        IntVector vVal = IntVector.broadcast(INT_SPECIES, val);
        int lanes = INT_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);
        int upper = INT_SPECIES.loopBound(count);
        int out = 0;
        int i = 0;
        switch (cmpOp) {
            case 0 -> {
                for (; i < upper; i += lanes) {
                    long bits = IntVector.fromArray(INT_SPECIES, data, i).compare(VectorOperators.EQ, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 1 -> {
                for (; i < upper; i += lanes) {
                    long bits = IntVector.fromArray(INT_SPECIES, data, i).compare(VectorOperators.NE, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 2 -> {
                for (; i < upper; i += lanes) {
                    long bits = IntVector.fromArray(INT_SPECIES, data, i).compare(VectorOperators.LT, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 3 -> {
                for (; i < upper; i += lanes) {
                    long bits = IntVector.fromArray(INT_SPECIES, data, i).compare(VectorOperators.LE, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 4 -> {
                for (; i < upper; i += lanes) {
                    long bits = IntVector.fromArray(INT_SPECIES, data, i).compare(VectorOperators.GT, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 5 -> {
                for (; i < upper; i += lanes) {
                    long bits = IntVector.fromArray(INT_SPECIES, data, i).compare(VectorOperators.GE, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            default -> throw new IllegalArgumentException("Unknown cmpOp: " + cmpOp);
        }
        for (; i < count; i++) {
            if (evalCmpInt(data[i], val, cmpOp)) {
                outSel[out++] = i;
            }
        }
        return out;
    }

    public static int filterIntCmpScalar(int[] data, int count, int val, int cmpOp, int[] outSel) {
        int out = 0;
        switch (cmpOp) {
            case 0 -> { for (int i = 0; i < count; i++) if (data[i] == val) outSel[out++] = i; }
            case 1 -> { for (int i = 0; i < count; i++) if (data[i] != val) outSel[out++] = i; }
            case 2 -> { for (int i = 0; i < count; i++) if (data[i] < val) outSel[out++] = i; }
            case 3 -> { for (int i = 0; i < count; i++) if (data[i] <= val) outSel[out++] = i; }
            case 4 -> { for (int i = 0; i < count; i++) if (data[i] > val) outSel[out++] = i; }
            case 5 -> { for (int i = 0; i < count; i++) if (data[i] >= val) outSel[out++] = i; }
            default -> throw new IllegalArgumentException("Unknown cmpOp: " + cmpOp);
        }
        return out;
    }

    public static int filterDoubleRange(double[] data, int count, double low, boolean lowIncl, double high, boolean highIncl,
                                        int[] outSel, boolean simd) {
        if (!simd) {
            return filterDoubleRangeScalar(data, count, low, lowIncl, high, highIncl, outSel);
        }
        DoubleVector vLow = DoubleVector.broadcast(DOUBLE_SPECIES, low);
        DoubleVector vHigh = DoubleVector.broadcast(DOUBLE_SPECIES, high);
        int lanes = DOUBLE_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);
        int upper = DOUBLE_SPECIES.loopBound(count);
        int out = 0;
        int i = 0;
        if (lowIncl && highIncl) {
            for (; i < upper; i += lanes) {
                DoubleVector v = DoubleVector.fromArray(DOUBLE_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GE, vLow).and(v.compare(VectorOperators.LE, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        } else if (lowIncl) {
            for (; i < upper; i += lanes) {
                DoubleVector v = DoubleVector.fromArray(DOUBLE_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GE, vLow).and(v.compare(VectorOperators.LT, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        } else if (highIncl) {
            for (; i < upper; i += lanes) {
                DoubleVector v = DoubleVector.fromArray(DOUBLE_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GT, vLow).and(v.compare(VectorOperators.LE, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        } else {
            for (; i < upper; i += lanes) {
                DoubleVector v = DoubleVector.fromArray(DOUBLE_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GT, vLow).and(v.compare(VectorOperators.LT, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        }
        for (; i < count; i++) {
            double val = data[i];
            boolean okLow = lowIncl ? val >= low : val > low;
            boolean okHigh = highIncl ? val <= high : val < high;
            if (okLow && okHigh) {
                outSel[out++] = i;
            }
        }
        return out;
    }

    public static int filterDoubleRangeScalar(double[] data, int count, double low, boolean lowIncl, double high, boolean highIncl,
                                              int[] outSel) {
        int out = 0;
        if (lowIncl && highIncl) {
            for (int i = 0; i < count; i++) {
                double v = data[i];
                if (v >= low && v <= high) outSel[out++] = i;
            }
        } else {
            for (int i = 0; i < count; i++) {
                double v = data[i];
                if ((lowIncl ? v >= low : v > low) && (highIncl ? v <= high : v < high)) outSel[out++] = i;
            }
        }
        return out;
    }

    public static int filterDoubleCmp(double[] data, int count, double val, int cmpOp, int[] outSel, boolean simd) {
        if (!simd) {
            return filterDoubleCmpScalar(data, count, val, cmpOp, outSel);
        }
        DoubleVector vVal = DoubleVector.broadcast(DOUBLE_SPECIES, val);
        int lanes = DOUBLE_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);
        int upper = DOUBLE_SPECIES.loopBound(count);
        int out = 0;
        int i = 0;
        switch (cmpOp) {
            case 0 -> {
                for (; i < upper; i += lanes) {
                    long bits = DoubleVector.fromArray(DOUBLE_SPECIES, data, i).compare(VectorOperators.EQ, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 1 -> {
                for (; i < upper; i += lanes) {
                    long bits = DoubleVector.fromArray(DOUBLE_SPECIES, data, i).compare(VectorOperators.NE, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 2 -> {
                for (; i < upper; i += lanes) {
                    long bits = DoubleVector.fromArray(DOUBLE_SPECIES, data, i).compare(VectorOperators.LT, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 3 -> {
                for (; i < upper; i += lanes) {
                    long bits = DoubleVector.fromArray(DOUBLE_SPECIES, data, i).compare(VectorOperators.LE, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 4 -> {
                for (; i < upper; i += lanes) {
                    long bits = DoubleVector.fromArray(DOUBLE_SPECIES, data, i).compare(VectorOperators.GT, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 5 -> {
                for (; i < upper; i += lanes) {
                    long bits = DoubleVector.fromArray(DOUBLE_SPECIES, data, i).compare(VectorOperators.GE, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            default -> throw new IllegalArgumentException("Unknown cmpOp: " + cmpOp);
        }
        for (; i < count; i++) {
            if (evalCmpDouble(data[i], val, cmpOp)) {
                outSel[out++] = i;
            }
        }
        return out;
    }

    public static int filterDoubleCmpScalar(double[] data, int count, double val, int cmpOp, int[] outSel) {
        int out = 0;
        switch (cmpOp) {
            case 0 -> { for (int i = 0; i < count; i++) if (data[i] == val) outSel[out++] = i; }
            case 1 -> { for (int i = 0; i < count; i++) if (data[i] != val) outSel[out++] = i; }
            case 2 -> { for (int i = 0; i < count; i++) if (data[i] < val) outSel[out++] = i; }
            case 3 -> { for (int i = 0; i < count; i++) if (data[i] <= val) outSel[out++] = i; }
            case 4 -> { for (int i = 0; i < count; i++) if (data[i] > val) outSel[out++] = i; }
            case 5 -> { for (int i = 0; i < count; i++) if (data[i] >= val) outSel[out++] = i; }
            default -> throw new IllegalArgumentException("Unknown cmpOp: " + cmpOp);
        }
        return out;
    }

    public static int filterLongRange(long[] data, int count, long low, boolean lowIncl, long high, boolean highIncl,
                                      int[] outSel, boolean simd) {
        if (!simd) {
            return filterLongRangeScalar(data, count, low, lowIncl, high, highIncl, outSel);
        }
        LongVector vLow = LongVector.broadcast(LONG_SPECIES, low);
        LongVector vHigh = LongVector.broadcast(LONG_SPECIES, high);
        int lanes = LONG_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);
        int upper = LONG_SPECIES.loopBound(count);
        int out = 0;
        int i = 0;
        if (lowIncl && highIncl) {
            for (; i < upper; i += lanes) {
                LongVector v = LongVector.fromArray(LONG_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GE, vLow).and(v.compare(VectorOperators.LE, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        } else if (lowIncl) {
            for (; i < upper; i += lanes) {
                LongVector v = LongVector.fromArray(LONG_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GE, vLow).and(v.compare(VectorOperators.LT, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        } else if (highIncl) {
            for (; i < upper; i += lanes) {
                LongVector v = LongVector.fromArray(LONG_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GT, vLow).and(v.compare(VectorOperators.LE, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        } else {
            for (; i < upper; i += lanes) {
                LongVector v = LongVector.fromArray(LONG_SPECIES, data, i);
                long bits = v.compare(VectorOperators.GT, vLow).and(v.compare(VectorOperators.LT, vHigh)).toLong();
                if (bits == 0L) continue;
                if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
            }
        }
        for (; i < count; i++) {
            long val = data[i];
            boolean okLow = lowIncl ? val >= low : val > low;
            boolean okHigh = highIncl ? val <= high : val < high;
            if (okLow && okHigh) {
                outSel[out++] = i;
            }
        }
        return out;
    }

    public static int filterLongRangeScalar(long[] data, int count, long low, boolean lowIncl, long high, boolean highIncl,
                                            int[] outSel) {
        int out = 0;
        if (lowIncl && highIncl) {
            for (int i = 0; i < count; i++) {
                long v = data[i];
                if (v >= low && v <= high) outSel[out++] = i;
            }
        } else {
            for (int i = 0; i < count; i++) {
                long v = data[i];
                if ((lowIncl ? v >= low : v > low) && (highIncl ? v <= high : v < high)) outSel[out++] = i;
            }
        }
        return out;
    }

    public static int filterLongCmp(long[] data, int count, long val, int cmpOp, int[] outSel, boolean simd) {
        if (!simd) {
            return filterLongCmpScalar(data, count, val, cmpOp, outSel);
        }
        LongVector vVal = LongVector.broadcast(LONG_SPECIES, val);
        int lanes = LONG_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);
        int upper = LONG_SPECIES.loopBound(count);
        int out = 0;
        int i = 0;
        switch (cmpOp) {
            case 0 -> {
                for (; i < upper; i += lanes) {
                    long bits = LongVector.fromArray(LONG_SPECIES, data, i).compare(VectorOperators.EQ, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 1 -> {
                for (; i < upper; i += lanes) {
                    long bits = LongVector.fromArray(LONG_SPECIES, data, i).compare(VectorOperators.NE, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 2 -> {
                for (; i < upper; i += lanes) {
                    long bits = LongVector.fromArray(LONG_SPECIES, data, i).compare(VectorOperators.LT, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 3 -> {
                for (; i < upper; i += lanes) {
                    long bits = LongVector.fromArray(LONG_SPECIES, data, i).compare(VectorOperators.LE, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 4 -> {
                for (; i < upper; i += lanes) {
                    long bits = LongVector.fromArray(LONG_SPECIES, data, i).compare(VectorOperators.GT, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            case 5 -> {
                for (; i < upper; i += lanes) {
                    long bits = LongVector.fromArray(LONG_SPECIES, data, i).compare(VectorOperators.GE, vVal).toLong();
                    if (bits == 0L) continue;
                    if (bits == allMask) { for (int k = 0; k < lanes; k++) outSel[out + k] = i + k; out += lanes; continue; }
                    while (bits != 0) { outSel[out++] = i + Long.numberOfTrailingZeros(bits); bits &= bits - 1; }
                }
            }
            default -> throw new IllegalArgumentException("Unknown cmpOp: " + cmpOp);
        }
        for (; i < count; i++) {
            if (evalCmpLong(data[i], val, cmpOp)) {
                outSel[out++] = i;
            }
        }
        return out;
    }

    public static int filterLongCmpScalar(long[] data, int count, long val, int cmpOp, int[] outSel) {
        int out = 0;
        switch (cmpOp) {
            case 0 -> { for (int i = 0; i < count; i++) if (data[i] == val) outSel[out++] = i; }
            case 1 -> { for (int i = 0; i < count; i++) if (data[i] != val) outSel[out++] = i; }
            case 2 -> { for (int i = 0; i < count; i++) if (data[i] < val) outSel[out++] = i; }
            case 3 -> { for (int i = 0; i < count; i++) if (data[i] <= val) outSel[out++] = i; }
            case 4 -> { for (int i = 0; i < count; i++) if (data[i] > val) outSel[out++] = i; }
            case 5 -> { for (int i = 0; i < count; i++) if (data[i] >= val) outSel[out++] = i; }
            default -> throw new IllegalArgumentException("Unknown cmpOp: " + cmpOp);
        }
        return out;
    }

    private static boolean evalCmpLong(long a, long b, int cmpOp) {
        return switch (cmpOp) {
            case 0 -> a == b;
            case 1 -> a != b;
            case 2 -> a < b;
            case 3 -> a <= b;
            case 4 -> a > b;
            case 5 -> a >= b;
            default -> false;
        };
    }

    public static double sumDouble(double[] data, int count, boolean simd) {
        if (!simd) {
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int i = 0;
            int upper = count & ~3;
            for (; i < upper; i += 4) {
                s0 += data[i];
                s1 += data[i + 1];
                s2 += data[i + 2];
                s3 += data[i + 3];
            }
            double sum = (s0 + s1) + (s2 + s3);
            for (; i < count; i++) {
                sum += data[i];
            }
            return sum;
        }
        DoubleVector acc = DoubleVector.zero(DOUBLE_SPECIES);
        int lanes = DOUBLE_SPECIES.length();
        int upper = DOUBLE_SPECIES.loopBound(count);
        int i = 0;
        for (; i < upper; i += lanes) {
            acc = acc.add(DoubleVector.fromArray(DOUBLE_SPECIES, data, i));
        }
        double sum = acc.reduceLanes(VectorOperators.ADD);
        for (; i < count; i++) {
            sum += data[i];
        }
        return sum;
    }

    public static double sumMulDouble(double[] a, double[] b, int count, boolean simd) {
        if (!simd) {
            double sum = 0;
            for (int i = 0; i < count; i++) {
                sum += a[i] * b[i];
            }
            return sum;
        }
        DoubleVector acc = DoubleVector.zero(DOUBLE_SPECIES);
        int lanes = DOUBLE_SPECIES.length();
        int upper = DOUBLE_SPECIES.loopBound(count);
        int i = 0;
        for (; i < upper; i += lanes) {
            DoubleVector va = DoubleVector.fromArray(DOUBLE_SPECIES, a, i);
            DoubleVector vb = DoubleVector.fromArray(DOUBLE_SPECIES, b, i);
            acc = va.fma(vb, acc);
        }
        double sum = acc.reduceLanes(VectorOperators.ADD);
        for (; i < count; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    public static double sumMulOneMinusDouble(double[] a, double[] b, int count, boolean simd) {
        if (!simd) {
            double sum = 0;
            for (int i = 0; i < count; i++) {
                sum += a[i] * (1.0 - b[i]);
            }
            return sum;
        }
        DoubleVector acc = DoubleVector.zero(DOUBLE_SPECIES);
        DoubleVector one = DoubleVector.broadcast(DOUBLE_SPECIES, 1.0);
        int lanes = DOUBLE_SPECIES.length();
        int upper = DOUBLE_SPECIES.loopBound(count);
        int i = 0;
        for (; i < upper; i += lanes) {
            DoubleVector va = DoubleVector.fromArray(DOUBLE_SPECIES, a, i);
            DoubleVector vb = DoubleVector.fromArray(DOUBLE_SPECIES, b, i);
            acc = va.fma(one.sub(vb), acc);
        }
        double sum = acc.reduceLanes(VectorOperators.ADD);
        for (; i < count; i++) {
            sum += a[i] * (1.0 - b[i]);
        }
        return sum;
    }

    public static void mulOneMinus(double[] a, double[] b, double[] out, int count, boolean simd) {
        if (!simd) {
            for (int i = 0; i < count; i++) {
                out[i] = a[i] * (1.0 - b[i]);
            }
            return;
        }
        DoubleVector one = DoubleVector.broadcast(DOUBLE_SPECIES, 1.0);
        int lanes = DOUBLE_SPECIES.length();
        int upper = DOUBLE_SPECIES.loopBound(count);
        int i = 0;
        for (; i < upper; i += lanes) {
            DoubleVector va = DoubleVector.fromArray(DOUBLE_SPECIES, a, i);
            DoubleVector vb = DoubleVector.fromArray(DOUBLE_SPECIES, b, i);
            va.mul(one.sub(vb)).intoArray(out, i);
        }
        for (; i < count; i++) {
            out[i] = a[i] * (1.0 - b[i]);
        }
    }

    private static VectorOperators.Comparison toVecOp(int cmpOp) {
        return switch (cmpOp) {
            case 0 -> VectorOperators.EQ;
            case 1 -> VectorOperators.NE;
            case 2 -> VectorOperators.LT;
            case 3 -> VectorOperators.LE;
            case 4 -> VectorOperators.GT;
            case 5 -> VectorOperators.GE;
            default -> throw new IllegalArgumentException("Unknown cmpOp: " + cmpOp);
        };
    }

    public static boolean evalCmpInt(int a, int b, int cmpOp) {
        return switch (cmpOp) {
            case 0 -> a == b;
            case 1 -> a != b;
            case 2 -> a < b;
            case 3 -> a <= b;
            case 4 -> a > b;
            case 5 -> a >= b;
            default -> throw new IllegalArgumentException("Unknown cmpOp: " + cmpOp);
        };
    }

    public static boolean evalCmpDouble(double a, double b, int cmpOp) {
        return switch (cmpOp) {
            case 0 -> a == b;
            case 1 -> a != b;
            case 2 -> a < b;
            case 3 -> a <= b;
            case 4 -> a > b;
            case 5 -> a >= b;
            default -> throw new IllegalArgumentException("Unknown cmpOp: " + cmpOp);
        };
    }

    /**
     * Unpacks {@code count} Frame-of-Reference bit-packed integers (0 <= bw <= 31) from
     * little-endian {@code raw[baseOffset .. rawLimit)} into {@code out[0 .. count)}.
     * Uses 16-lane AVX-512 vpermb + vpsrlvd (or 8-lane AVX2) for 1 <= bw <= 25,
     * falling back to branchless 4x-unrolled VarHandle LONG_LE loads.
     */
    public static void unpackIntBitpack(byte[] raw, int baseOffset, int rawLimit,
                                        int count, int min, int bw, int[] out, boolean simd) {
        if (count <= 0) return;
        if (bw == 0) {
            java.util.Arrays.fill(out, 0, count, min);
            return;
        }
        int i = 0;
        if (simd && bw <= 25) {
            int maskVal = (1 << bw) - 1;
            if (HAS_512_UNPACK) {
                VectorShuffle<Byte> shuf = SHUF_512[bw];
                IntVector shifts = SHIFT_512[bw];
                IntVector vMask = IntVector.broadcast(I512, maskVal);
                int stepBytes = bw << 1; // 16 * bw / 8
                int bytePos = baseOffset;
                if (min == 0) {
                    while (i + 16 <= count && bytePos + 64 <= raw.length) {
                        ByteVector.fromArray(B512, raw, bytePos)
                                .rearrange(shuf)
                                .reinterpretAsInts()
                                .lanewise(VectorOperators.LSHR, shifts)
                                .and(vMask)
                                .intoArray(out, i);
                        i += 16;
                        bytePos += stepBytes;
                    }
                } else {
                    IntVector vMin = IntVector.broadcast(I512, min);
                    while (i + 16 <= count && bytePos + 64 <= raw.length) {
                        ByteVector.fromArray(B512, raw, bytePos)
                                .rearrange(shuf)
                                .reinterpretAsInts()
                                .lanewise(VectorOperators.LSHR, shifts)
                                .and(vMask)
                                .add(vMin)
                                .intoArray(out, i);
                        i += 16;
                        bytePos += stepBytes;
                    }
                }
            } else if (HAS_256_UNPACK) {
                VectorShuffle<Byte> shuf = SHUF_256[bw];
                IntVector shifts = SHIFT_256[bw];
                IntVector vMask = IntVector.broadcast(I256, maskVal);
                IntVector vMin = IntVector.broadcast(I256, min);
                int stepBytes = bw; // 8 * bw / 8
                int bytePos = baseOffset;
                while (i + 8 <= count && bytePos + 32 <= raw.length) {
                    ByteVector.fromArray(B256, raw, bytePos)
                            .rearrange(shuf)
                            .reinterpretAsInts()
                            .lanewise(VectorOperators.LSHR, shifts)
                            .and(vMask)
                            .add(vMin)
                            .intoArray(out, i);
                    i += 8;
                    bytePos += stepBytes;
                }
            }
        }

        // Branchless 4x-unrolled VarHandle LONG_LE path for scalar / bw > 25 / SIMD tail
        long mask = (bw == 32) ? 0xFFFFFFFFL : ((1L << bw) - 1L);
        long bitPos = (long) i * bw;
        int safeLen = raw.length - 8;
        long step3 = 3L * bw;
        while (i + 4 <= count && baseOffset + (int) ((bitPos + step3) >>> 3) <= safeLen) {
            long b0 = bitPos;
            long b1 = b0 + bw;
            long b2 = b1 + bw;
            long b3 = b2 + bw;
            long w0 = (long) LONG_LE.get(raw, baseOffset + (int) (b0 >>> 3));
            long w1 = (long) LONG_LE.get(raw, baseOffset + (int) (b1 >>> 3));
            long w2 = (long) LONG_LE.get(raw, baseOffset + (int) (b2 >>> 3));
            long w3 = (long) LONG_LE.get(raw, baseOffset + (int) (b3 >>> 3));
            out[i]     = min + (int) ((w0 >>> ((int) b0 & 7)) & mask);
            out[i + 1] = min + (int) ((w1 >>> ((int) b1 & 7)) & mask);
            out[i + 2] = min + (int) ((w2 >>> ((int) b2 & 7)) & mask);
            out[i + 3] = min + (int) ((w3 >>> ((int) b3 & 7)) & mask);
            i += 4;
            bitPos = b3 + bw;
        }
        while (i < count) {
            int byteIdx = baseOffset + (int) (bitPos >>> 3);
            long word;
            if (byteIdx <= safeLen) {
                word = (long) LONG_LE.get(raw, byteIdx);
            } else {
                word = readTailLongLE(raw, byteIdx, rawLimit);
            }
            out[i++] = min + (int) ((word >>> ((int) bitPos & 7)) & mask);
            bitPos += bw;
        }
    }

    /**
     * Unpacks {@code count} bit-exact scaled decimal doubles (0 <= bw <= 52) from
     * little-endian {@code raw[baseOffset .. rawLimit)} into {@code out[0 .. count)}.
     */
    public static void unpackDoubleDecimalBitpack(byte[] raw, int baseOffset, int rawLimit,
                                                  int count, long min, double dScale, int bw,
                                                  double[] out, boolean simd) {
        if (count <= 0) return;
        if (bw == 0) {
            java.util.Arrays.fill(out, 0, count, min / dScale);
            return;
        }
        int i = 0;
        if (simd && bw <= 25) {
            int maskVal = (1 << bw) - 1;
            double dMin = (double) min;
            if (HAS_512_UNPACK) {
                VectorShuffle<Byte> shuf = SHUF_512[bw];
                IntVector shifts = SHIFT_512[bw];
                IntVector vMask = IntVector.broadcast(I512, maskVal);
                DoubleVector vMin = DoubleVector.broadcast(D512, dMin);
                int stepBytes = bw << 1;
                int bytePos = baseOffset;
                if (dScale == 1.0) {
                    while (i + 16 <= count && bytePos + 64 <= raw.length) {
                        IntVector deltas = ByteVector.fromArray(B512, raw, bytePos)
                                .rearrange(shuf)
                                .reinterpretAsInts()
                                .lanewise(VectorOperators.LSHR, shifts)
                                .and(vMask);
                        DoubleVector lo = (DoubleVector) deltas.convertShape(VectorOperators.I2D, D512, 0);
                        DoubleVector hi = (DoubleVector) deltas.convertShape(VectorOperators.I2D, D512, 1);
                        lo.add(vMin).intoArray(out, i);
                        hi.add(vMin).intoArray(out, i + 8);
                        i += 16;
                        bytePos += stepBytes;
                    }
                } else {
                    DoubleVector vScale = DoubleVector.broadcast(D512, dScale);
                    while (i + 16 <= count && bytePos + 64 <= raw.length) {
                        IntVector deltas = ByteVector.fromArray(B512, raw, bytePos)
                                .rearrange(shuf)
                                .reinterpretAsInts()
                                .lanewise(VectorOperators.LSHR, shifts)
                                .and(vMask);
                        DoubleVector lo = (DoubleVector) deltas.convertShape(VectorOperators.I2D, D512, 0);
                        DoubleVector hi = (DoubleVector) deltas.convertShape(VectorOperators.I2D, D512, 1);
                        lo.add(vMin).div(vScale).intoArray(out, i);
                        hi.add(vMin).div(vScale).intoArray(out, i + 8);
                        i += 16;
                        bytePos += stepBytes;
                    }
                }
            } else if (HAS_256_UNPACK) {
                VectorShuffle<Byte> shuf = SHUF_256[bw];
                IntVector shifts = SHIFT_256[bw];
                IntVector vMask = IntVector.broadcast(I256, maskVal);
                DoubleVector vMin = DoubleVector.broadcast(D256, dMin);
                DoubleVector vScale = DoubleVector.broadcast(D256, dScale);
                int stepBytes = bw;
                int bytePos = baseOffset;
                while (i + 8 <= count && bytePos + 32 <= raw.length) {
                    IntVector deltas = ByteVector.fromArray(B256, raw, bytePos)
                            .rearrange(shuf)
                            .reinterpretAsInts()
                            .lanewise(VectorOperators.LSHR, shifts)
                            .and(vMask);
                    DoubleVector lo = (DoubleVector) deltas.convertShape(VectorOperators.I2D, D256, 0);
                    DoubleVector hi = (DoubleVector) deltas.convertShape(VectorOperators.I2D, D256, 1);
                    lo.add(vMin).div(vScale).intoArray(out, i);
                    hi.add(vMin).div(vScale).intoArray(out, i + 4);
                    i += 8;
                    bytePos += stepBytes;
                }
            }
        }

        // Branchless 4x-unrolled VarHandle LONG_LE path (valid for all bw <= 57 since shift <= 7)
        long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
        long bitPos = (long) i * bw;
        int safeLen = raw.length - 8;
        long step3 = 3L * bw;
        while (i + 4 <= count && baseOffset + (int) ((bitPos + step3) >>> 3) <= safeLen) {
            long b0 = bitPos;
            long b1 = b0 + bw;
            long b2 = b1 + bw;
            long b3 = b2 + bw;
            long w0 = (long) LONG_LE.get(raw, baseOffset + (int) (b0 >>> 3));
            long w1 = (long) LONG_LE.get(raw, baseOffset + (int) (b1 >>> 3));
            long w2 = (long) LONG_LE.get(raw, baseOffset + (int) (b2 >>> 3));
            long w3 = (long) LONG_LE.get(raw, baseOffset + (int) (b3 >>> 3));
            out[i]     = (min + ((w0 >>> ((int) b0 & 7)) & mask)) / dScale;
            out[i + 1] = (min + ((w1 >>> ((int) b1 & 7)) & mask)) / dScale;
            out[i + 2] = (min + ((w2 >>> ((int) b2 & 7)) & mask)) / dScale;
            out[i + 3] = (min + ((w3 >>> ((int) b3 & 7)) & mask)) / dScale;
            i += 4;
            bitPos = b3 + bw;
        }
        while (i < count) {
            int byteIdx = baseOffset + (int) (bitPos >>> 3);
            long word;
            if (byteIdx <= safeLen) {
                word = (long) LONG_LE.get(raw, byteIdx);
            } else {
                word = readTailLongLE(raw, byteIdx, rawLimit);
            }
            long delta = (word >>> ((int) bitPos & 7)) & mask;
            out[i++] = (min + delta) / dScale;
            bitPos += bw;
        }
    }

    /**
     * Unpacks {@code count} Frame-of-Reference bit-packed 64-bit longs (0 <= bw <= 56) from
     * little-endian {@code raw[baseOffset .. rawLimit)} into {@code out[0 .. count)}.
     * Uses 16-lane AVX-512 / 8-lane AVX2 vpermb + I2L widening for 1 <= bw <= 25,
     * falling back to branchless 4x-unrolled VarHandle LONG_LE loads for 26 <= bw <= 56 and tails.
     */
    public static void unpackLongBitpack(byte[] raw, int baseOffset, int rawLimit,
                                         int count, long min, int bw, long[] out, boolean simd) {
        if (count <= 0) return;
        if (bw == 0) {
            java.util.Arrays.fill(out, 0, count, min);
            return;
        }
        int i = 0;
        if (simd && bw <= 25) {
            int maskVal = (1 << bw) - 1;
            if (HAS_512_UNPACK) {
                VectorShuffle<Byte> shuf = SHUF_512[bw];
                IntVector shifts = SHIFT_512[bw];
                IntVector vMask = IntVector.broadcast(I512, maskVal);
                LongVector vMin = LongVector.broadcast(L512, min);
                int stepBytes = bw << 1;
                int bytePos = baseOffset;
                while (i + 16 <= count && bytePos + 64 <= raw.length) {
                    IntVector deltas = ByteVector.fromArray(B512, raw, bytePos)
                            .rearrange(shuf)
                            .reinterpretAsInts()
                            .lanewise(VectorOperators.LSHR, shifts)
                            .and(vMask);
                    LongVector lo = (LongVector) deltas.convertShape(VectorOperators.I2L, L512, 0);
                    LongVector hi = (LongVector) deltas.convertShape(VectorOperators.I2L, L512, 1);
                    lo.add(vMin).intoArray(out, i);
                    hi.add(vMin).intoArray(out, i + 8);
                    i += 16;
                    bytePos += stepBytes;
                }
            } else if (HAS_256_UNPACK) {
                VectorShuffle<Byte> shuf = SHUF_256[bw];
                IntVector shifts = SHIFT_256[bw];
                IntVector vMask = IntVector.broadcast(I256, maskVal);
                LongVector vMin = LongVector.broadcast(L256, min);
                int stepBytes = bw;
                int bytePos = baseOffset;
                while (i + 8 <= count && bytePos + 32 <= raw.length) {
                    IntVector deltas = ByteVector.fromArray(B256, raw, bytePos)
                            .rearrange(shuf)
                            .reinterpretAsInts()
                            .lanewise(VectorOperators.LSHR, shifts)
                            .and(vMask);
                    LongVector lo = (LongVector) deltas.convertShape(VectorOperators.I2L, L256, 0);
                    LongVector hi = (LongVector) deltas.convertShape(VectorOperators.I2L, L256, 1);
                    lo.add(vMin).intoArray(out, i);
                    hi.add(vMin).intoArray(out, i + 4);
                    i += 8;
                    bytePos += stepBytes;
                }
            }
        }

        // Branchless 4x-unrolled VarHandle LONG_LE path (valid for all bw <= 57 since shift <= 7)
        long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
        long bitPos = (long) i * bw;
        int safeLen = raw.length - 8;
        long step3 = 3L * bw;
        while (i + 4 <= count && baseOffset + (int) ((bitPos + step3) >>> 3) <= safeLen) {
            long b0 = bitPos;
            long b1 = b0 + bw;
            long b2 = b1 + bw;
            long b3 = b2 + bw;
            long w0 = (long) LONG_LE.get(raw, baseOffset + (int) (b0 >>> 3));
            long w1 = (long) LONG_LE.get(raw, baseOffset + (int) (b1 >>> 3));
            long w2 = (long) LONG_LE.get(raw, baseOffset + (int) (b2 >>> 3));
            long w3 = (long) LONG_LE.get(raw, baseOffset + (int) (b3 >>> 3));
            out[i]     = min + ((w0 >>> ((int) b0 & 7)) & mask);
            out[i + 1] = min + ((w1 >>> ((int) b1 & 7)) & mask);
            out[i + 2] = min + ((w2 >>> ((int) b2 & 7)) & mask);
            out[i + 3] = min + ((w3 >>> ((int) b3 & 7)) & mask);
            i += 4;
            bitPos = b3 + bw;
        }
        while (i < count) {
            int byteIdx = baseOffset + (int) (bitPos >>> 3);
            long word;
            if (byteIdx <= safeLen) {
                word = (long) LONG_LE.get(raw, byteIdx);
            } else {
                word = readTailLongLE(raw, byteIdx, rawLimit);
            }
            out[i++] = min + ((word >>> ((int) bitPos & 7)) & mask);
            bitPos += bw;
        }
    }

    private static long readTailLongLE(byte[] raw, int byteIdx, int rawLimit) {
        int end = Math.min(raw.length, rawLimit);
        int rem = Math.min(8, end - byteIdx);
        long word = 0L;
        for (int b = 0; b < rem; b++) {
            word |= (raw[byteIdx + b] & 0xFFL) << (b << 3);
        }
        return word;
    }

    public static String speciesInfo() {
        return "IntVector=" + INT_SPECIES.vectorBitSize() + "bit (" + INT_SPECIES.length() + " lanes), "
                + "DoubleVector=" + DOUBLE_SPECIES.vectorBitSize() + "bit (" + DOUBLE_SPECIES.length() + " lanes)";
    }
}
