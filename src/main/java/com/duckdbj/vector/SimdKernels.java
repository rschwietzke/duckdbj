package com.duckdbj.vector;

import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Vector API (SIMD) kernels alongside matching scalar implementations.
 * Automatically leverages AVX2 / AVX-512 on x86_64 via SPECIES_PREFERRED.
 */
public final class SimdKernels {
    private static final VectorSpecies<Integer> INT_SPECIES = IntVector.SPECIES_PREFERRED;
    private static final VectorSpecies<Double> DOUBLE_SPECIES = DoubleVector.SPECIES_PREFERRED;

    private SimdKernels() {}

    public static int filterIntRange(int[] data, int count, int low, boolean lowIncl, int high, boolean highIncl,
                                     int[] outSel, boolean simd) {
        if (!simd) {
            return filterIntRangeScalar(data, count, low, lowIncl, high, highIncl, outSel);
        }
        int out = 0;
        int i = 0;
        int upper = INT_SPECIES.loopBound(count);
        VectorOperators.Comparison opLow = lowIncl ? VectorOperators.GE : VectorOperators.GT;
        VectorOperators.Comparison opHigh = highIncl ? VectorOperators.LE : VectorOperators.LT;
        IntVector vLow = IntVector.broadcast(INT_SPECIES, low);
        IntVector vHigh = IntVector.broadcast(INT_SPECIES, high);
        int lanes = INT_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);

        for (; i < upper; i += lanes) {
            IntVector v = IntVector.fromArray(INT_SPECIES, data, i);
            long bits = v.compare(opLow, vLow).and(v.compare(opHigh, vHigh)).toLong();
            if (bits == 0L) continue;
            if (bits == allMask) {
                for (int k = 0; k < lanes; k++) outSel[out + k] = i + k;
                out += lanes;
                continue;
            }
            while (bits != 0) {
                int tz = Long.numberOfTrailingZeros(bits);
                outSel[out++] = i + tz;
                bits &= bits - 1;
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
        VectorOperators.Comparison op = toVecOp(cmpOp);
        IntVector vVal = IntVector.broadcast(INT_SPECIES, val);
        int lanes = INT_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);
        int upper = INT_SPECIES.loopBound(count);
        int out = 0;
        int i = 0;
        for (; i < upper; i += lanes) {
            IntVector v = IntVector.fromArray(INT_SPECIES, data, i);
            long bits = v.compare(op, vVal).toLong();
            if (bits == 0L) continue;
            if (bits == allMask) {
                for (int k = 0; k < lanes; k++) outSel[out + k] = i + k;
                out += lanes;
                continue;
            }
            while (bits != 0) {
                int tz = Long.numberOfTrailingZeros(bits);
                outSel[out++] = i + tz;
                bits &= bits - 1;
            }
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
        VectorOperators.Comparison opLow = lowIncl ? VectorOperators.GE : VectorOperators.GT;
        VectorOperators.Comparison opHigh = highIncl ? VectorOperators.LE : VectorOperators.LT;
        DoubleVector vLow = DoubleVector.broadcast(DOUBLE_SPECIES, low);
        DoubleVector vHigh = DoubleVector.broadcast(DOUBLE_SPECIES, high);
        int lanes = DOUBLE_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);
        int upper = DOUBLE_SPECIES.loopBound(count);
        int out = 0;
        int i = 0;
        for (; i < upper; i += lanes) {
            DoubleVector v = DoubleVector.fromArray(DOUBLE_SPECIES, data, i);
            long bits = v.compare(opLow, vLow).and(v.compare(opHigh, vHigh)).toLong();
            if (bits == 0L) continue;
            if (bits == allMask) {
                for (int k = 0; k < lanes; k++) outSel[out + k] = i + k;
                out += lanes;
                continue;
            }
            while (bits != 0) {
                int tz = Long.numberOfTrailingZeros(bits);
                outSel[out++] = i + tz;
                bits &= bits - 1;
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
        VectorOperators.Comparison op = toVecOp(cmpOp);
        DoubleVector vVal = DoubleVector.broadcast(DOUBLE_SPECIES, val);
        int lanes = DOUBLE_SPECIES.length();
        long allMask = (lanes == 64) ? -1L : ((1L << lanes) - 1L);
        int upper = DOUBLE_SPECIES.loopBound(count);
        int out = 0;
        int i = 0;
        for (; i < upper; i += lanes) {
            DoubleVector v = DoubleVector.fromArray(DOUBLE_SPECIES, data, i);
            long bits = v.compare(op, vVal).toLong();
            if (bits == 0L) continue;
            if (bits == allMask) {
                for (int k = 0; k < lanes; k++) outSel[out + k] = i + k;
                out += lanes;
                continue;
            }
            while (bits != 0) {
                int tz = Long.numberOfTrailingZeros(bits);
                outSel[out++] = i + tz;
                bits &= bits - 1;
            }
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

    public static String speciesInfo() {
        return "IntVector=" + INT_SPECIES.vectorBitSize() + "bit (" + INT_SPECIES.length() + " lanes), "
                + "DoubleVector=" + DOUBLE_SPECIES.vectorBitSize() + "bit (" + DOUBLE_SPECIES.length() + " lanes)";
    }
}
