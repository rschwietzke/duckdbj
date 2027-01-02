package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import java.util.Arrays;
import java.util.List;

/**
 * Sorts an entire ColumnarBuffer using primitive index sort with NULLS FIRST/LAST and OFFSET/LIMIT support.
 */
public final class SortSink {
    private SortSink() {}

    public static int compareKey(ColumnarBuffer input, BoundExpr.SortKey k, int a, int b) {
        int col = k.colIndex();
        boolean va = input.isValid(col, a);
        boolean vb = input.isValid(col, b);
        if (!va && !vb) return 0;
        if (!va) return k.nullsFirst() ? -1 : 1;
        if (!vb) return k.nullsFirst() ? 1 : -1;
        int c = input.compareRows(col, a, b);
        return k.ascending() ? c : -c;
    }

    static int compareAllKeys(ColumnarBuffer input, BoundExpr.SortKey[] keys, int a, int b) {
        for (BoundExpr.SortKey k : keys) {
            int c = compareKey(input, k, a, b);
            if (c != 0) return c;
        }
        return 0;
    }

    @FunctionalInterface
    private interface RowComparator {
        int compare(int a, int b);
    }

    private static int compareFrom(ColumnarBuffer input, BoundExpr.SortKey[] keys, int startIdx, int a, int b) {
        for (int i = startIdx; i < keys.length; i++) {
            int c = compareKey(input, keys[i], a, b);
            if (c != 0) return c;
        }
        return 0;
    }

    static int sortableIntKey(int v, boolean asc) {
        int u = v ^ Integer.MIN_VALUE;
        return asc ? u : ~u;
    }

    static long sortableLongKey(long v, boolean asc) {
        long u = v ^ Long.MIN_VALUE;
        return asc ? u : ~u;
    }

    static long sortableDoubleKey(double d, boolean asc) {
        if (d == 0.0) d = 0.0; // normalize -0.0 -> +0.0 to match DuckDB SQL ordering
        long b = Double.doubleToLongBits(d);
        long u = (b < 0) ? ~b : (b ^ Long.MIN_VALUE);
        return asc ? u : ~u;
    }

    private static RowComparator buildComparator(ColumnarBuffer input, BoundExpr.SortKey[] keys) {
        return buildComparatorFrom(input, keys, 0);
    }

    private static RowComparator buildComparatorFrom(ColumnarBuffer input, BoundExpr.SortKey[] keys, int startIdx) {
        if (startIdx >= keys.length) {
            return (a, b) -> 0;
        }
        BoundExpr.SortKey k0 = keys[startIdx];
        int c0 = k0.colIndex();
        boolean asc0 = k0.ascending();
        if (input.nullBits[c0] == null) {
            boolean hasTieBreak = (startIdx + 1) < keys.length;
            switch (input.types[c0]) {
                case DOUBLE -> {
                    double[] d0 = input.doubleCols[c0];
                    if (!hasTieBreak) {
                        return asc0
                                ? (a, b) -> Double.compare(d0[a] == 0.0 ? 0.0 : d0[a], d0[b] == 0.0 ? 0.0 : d0[b])
                                : (a, b) -> Double.compare(d0[b] == 0.0 ? 0.0 : d0[b], d0[a] == 0.0 ? 0.0 : d0[a]);
                    }
                    return asc0
                            ? (a, b) -> {
                                int c = Double.compare(d0[a] == 0.0 ? 0.0 : d0[a], d0[b] == 0.0 ? 0.0 : d0[b]);
                                return c != 0 ? c : compareFrom(input, keys, startIdx + 1, a, b);
                            }
                            : (a, b) -> {
                                int c = Double.compare(d0[b] == 0.0 ? 0.0 : d0[b], d0[a] == 0.0 ? 0.0 : d0[a]);
                                return c != 0 ? c : compareFrom(input, keys, startIdx + 1, a, b);
                            };
                }
                case INTEGER, DATE -> {
                    int[] i0 = input.intCols[c0];
                    if (!hasTieBreak) {
                        return asc0 ? (a, b) -> Integer.compare(i0[a], i0[b])
                                    : (a, b) -> Integer.compare(i0[b], i0[a]);
                    }
                    return asc0
                            ? (a, b) -> { int c = Integer.compare(i0[a], i0[b]); return c != 0 ? c : compareFrom(input, keys, startIdx + 1, a, b); }
                            : (a, b) -> { int c = Integer.compare(i0[b], i0[a]); return c != 0 ? c : compareFrom(input, keys, startIdx + 1, a, b); };
                }
                case BIGINT -> {
                    long[] l0 = input.longCols[c0];
                    if (!hasTieBreak) {
                        return asc0 ? (a, b) -> Long.compare(l0[a], l0[b])
                                    : (a, b) -> Long.compare(l0[b], l0[a]);
                    }
                    return asc0
                            ? (a, b) -> { int c = Long.compare(l0[a], l0[b]); return c != 0 ? c : compareFrom(input, keys, startIdx + 1, a, b); }
                            : (a, b) -> { int c = Long.compare(l0[b], l0[a]); return c != 0 ? c : compareFrom(input, keys, startIdx + 1, a, b); };
                }
                default -> {}
            }
        }
        return startIdx == 0
                ? (a, b) -> compareAllKeys(input, keys, a, b)
                : (a, b) -> compareFrom(input, keys, startIdx, a, b);
    }

    /** Stable primitive O(n log n) merge sort (or 11-bit LSD radix sort for large non-null numeric/date key0). */
    static void sortIndices(int[] order, int len, ColumnarBuffer input, List<BoundExpr.SortKey> keyList) {
        sortIndices(order, len, input, keyList, null);
    }

    static void sortIndices(int[] order, int len, ColumnarBuffer input, List<BoundExpr.SortKey> keyList, ExecutionContext ctx) {
        if (len <= 1) return;
        BoundExpr.SortKey[] keys = keyList.toArray(new BoundExpr.SortKey[0]);
        if (len >= 4096) {
            int c0 = keys[0].colIndex();
            DataType t0 = input.types[c0];
            if (input.nullBits[c0] == null
                    && (t0 == DataType.INTEGER || t0 == DataType.DATE
                            || t0 == DataType.BIGINT || t0 == DataType.DOUBLE)) {
                radixSortIndices(order, len, input, keys);
                return;
            }
        }
        RowComparator cmp = buildComparator(input, keys);
        if (len <= 32) {
            insertionSort(order, 0, len, cmp);
            return;
        }
        int[] aux = new int[len];
        if (len < 16_384 || ctx == null || ctx.threads() <= 1) {
            mergeSort(order, aux, 0, len, cmp);
            return;
        }

        int parts = Math.min(ctx.threads(), 8);
        int[] bounds = new int[parts + 1];
        for (int p = 0; p < parts; p++) {
            bounds[p] = (int) (((long) p * len) / parts);
        }
        bounds[parts] = len;

        java.util.List<java.util.concurrent.Future<?>> futures = new java.util.ArrayList<>(parts);
        for (int p = 0; p < parts; p++) {
            final int s = bounds[p];
            final int e = bounds[p + 1];
            futures.add(ctx.executor().submit(() -> mergeSort(order, aux, s, e, cmp)));
        }
        HashJoinBuildSink.waitAll(futures);

        // Bottom-up merge passes ping-ponging between src and dst
        int[] src = order;
        int[] dst = aux;
        int runCount = parts;
        int[] runBounds = bounds;
        while (runCount > 1) {
            int nextCount = (runCount + 1) / 2;
            int[] nextBounds = new int[nextCount + 1];
            nextBounds[0] = 0;
            for (int r = 0; r < runCount; r += 2) {
                int lo = runBounds[r];
                int mid = runBounds[r + 1];
                if (r + 1 >= runCount) {
                    System.arraycopy(src, lo, dst, lo, mid - lo);
                    nextBounds[(r / 2) + 1] = mid;
                } else {
                    int hi = runBounds[r + 2];
                    if (hi - lo >= 32_768 && ctx.threads() > 1) {
                        parallelMerge2Way(src, dst, lo, mid, hi, cmp, ctx);
                    } else {
                        merge2Way(src, dst, lo, mid, hi, lo, cmp);
                    }
                    nextBounds[(r / 2) + 1] = hi;
                }
            }
            int[] tmp = src;
            src = dst;
            dst = tmp;
            runCount = nextCount;
            runBounds = nextBounds;
        }
        if (src != order) {
            System.arraycopy(src, 0, order, 0, len);
        }
    }

    private static void parallelMerge2Way(int[] src, int[] dst, int lo, int mid, int hi,
                                          RowComparator cmp, ExecutionContext ctx) {
        int leftLen = mid - lo;
        int tasks = Math.min(ctx.threads(), Math.max(1, leftLen / 2048));
        if (tasks <= 1) {
            merge2Way(src, dst, lo, mid, hi, lo, cmp);
            return;
        }
        int[] lSplit = new int[tasks + 1];
        int[] rSplit = new int[tasks + 1];
        lSplit[0] = lo;
        rSplit[0] = mid;
        lSplit[tasks] = mid;
        rSplit[tasks] = hi;
        for (int t = 1; t < tasks; t++) {
            int lPos = lo + (int) (((long) t * leftLen) / tasks);
            lSplit[t] = lPos;
            rSplit[t] = lowerBound(src, mid, hi, src[lPos], cmp);
        }
        java.util.List<java.util.concurrent.Future<?>> futures = new java.util.ArrayList<>(tasks);
        for (int t = 0; t < tasks; t++) {
            final int l0 = lSplit[t];
            final int l1 = lSplit[t + 1];
            final int r0 = rSplit[t];
            final int r1 = rSplit[t + 1];
            final int outPos = lo + (l0 - lo) + (r0 - mid);
            futures.add(ctx.executor().submit(() -> merge2Way(src, dst, l0, l1, r0, r1, outPos, cmp)));
        }
        HashJoinBuildSink.waitAll(futures);
    }

    /** First index j in [lo, hi) such that cmp.compare(arr[j], pivot) >= 0. Preserves merge stability. */
    private static int lowerBound(int[] arr, int lo, int hi, int pivot, RowComparator cmp) {
        int l = lo, r = hi;
        while (l < r) {
            int m = (l + r) >>> 1;
            if (cmp.compare(arr[m], pivot) < 0) l = m + 1;
            else r = m;
        }
        return l;
    }

    private static void merge2Way(int[] src, int[] dst, int lo, int mid, int hi, int outPos, RowComparator cmp) {
        merge2Way(src, dst, lo, mid, mid, hi, outPos, cmp);
    }

    private static void merge2Way(int[] src, int[] dst, int l0, int l1, int r0, int r1, int outPos, RowComparator cmp) {
        int i = l0, j = r0, k = outPos;
        while (i < l1 && j < r1) {
            if (cmp.compare(src[i], src[j]) <= 0) {
                dst[k++] = src[i++];
            } else {
                dst[k++] = src[j++];
            }
        }
        if (i < l1) {
            System.arraycopy(src, i, dst, k, l1 - i);
        } else if (j < r1) {
            System.arraycopy(src, j, dst, k, r1 - j);
        }
    }

    private static void insertionSort(int[] a, int lo, int hi, RowComparator cmp) {
        for (int i = lo + 1; i < hi; i++) {
            int v = a[i];
            int j = i - 1;
            while (j >= lo && cmp.compare(a[j], v) > 0) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = v;
        }
    }

    private static void mergeSort(int[] a, int[] aux, int lo, int hi, RowComparator cmp) {
        if (hi - lo <= 32) {
            insertionSort(a, lo, hi, cmp);
            return;
        }
        int mid = (lo + hi) >>> 1;
        mergeSort(a, aux, lo, mid, cmp);
        mergeSort(a, aux, mid, hi, cmp);
        if (cmp.compare(a[mid - 1], a[mid]) <= 0) {
            return;
        }
        System.arraycopy(a, lo, aux, lo, mid - lo);
        int i = lo, j = mid, k = lo;
        while (i < mid && j < hi) {
            if (cmp.compare(aux[i], a[j]) <= 0) {
                a[k++] = aux[i++];
            } else {
                a[k++] = a[j++];
            }
        }
        if (i < mid) {
            System.arraycopy(aux, i, a, k, mid - i);
        }
    }

    private static void radixSortIndices(int[] order, int len, ColumnarBuffer input, BoundExpr.SortKey[] keys) {
        BoundExpr.SortKey k0 = keys[0];
        int c0 = k0.colIndex();
        boolean asc0 = k0.ascending();
        DataType t0 = input.types[c0];
        int[] hist = new int[2048];
        int[] vSrc = order;
        int[] vDst = new int[len];

        if (t0 == DataType.INTEGER || t0 == DataType.DATE) {
            int[] col = input.intCols[c0];
            int[] kSrc = new int[len];
            int[] kDst = new int[len];
            for (int i = 0; i < len; i++) {
                kSrc[i] = sortableIntKey(col[order[i]], asc0);
            }
            for (int shift = 0; shift < 32; shift += 11) {
                Arrays.fill(hist, 0);
                for (int i = 0; i < len; i++) {
                    hist[(kSrc[i] >>> shift) & 0x7FF]++;
                }
                int sum = 0;
                boolean singleBucket = false;
                for (int b = 0; b < 2048; b++) {
                    int cnt = hist[b];
                    if (cnt == len) {
                        singleBucket = true;
                        break;
                    }
                    hist[b] = sum;
                    sum += cnt;
                }
                if (singleBucket) continue;
                for (int i = 0; i < len; i++) {
                    int key = kSrc[i];
                    int pos = hist[(key >>> shift) & 0x7FF]++;
                    kDst[pos] = key;
                    vDst[pos] = vSrc[i];
                }
                int[] tk = kSrc; kSrc = kDst; kDst = tk;
                int[] tv = vSrc; vSrc = vDst; vDst = tv;
            }
            if (vSrc != order) {
                System.arraycopy(vSrc, 0, order, 0, len);
            }
            if (keys.length > 1) {
                RowComparator tieCmp = buildComparatorFrom(input, keys, 1);
                int[] aux = null;
                int i = 0;
                while (i < len) {
                    int kv = kSrc[i];
                    int j = i + 1;
                    while (j < len && kSrc[j] == kv) j++;
                    if (j - i > 1) {
                        if (j - i <= 32) {
                            insertionSort(order, i, j, tieCmp);
                        } else {
                            if (aux == null) aux = new int[len];
                            mergeSort(order, aux, i, j, tieCmp);
                        }
                    }
                    i = j;
                }
            }
        } else {
            long[] kSrc = new long[len];
            long[] kDst = new long[len];
            if (t0 == DataType.BIGINT) {
                long[] col = input.longCols[c0];
                for (int i = 0; i < len; i++) {
                    kSrc[i] = sortableLongKey(col[order[i]], asc0);
                }
            } else {
                double[] col = input.doubleCols[c0];
                for (int i = 0; i < len; i++) {
                    kSrc[i] = sortableDoubleKey(col[order[i]], asc0);
                }
            }
            for (int shift = 0; shift < 64; shift += 11) {
                Arrays.fill(hist, 0);
                for (int i = 0; i < len; i++) {
                    hist[(int) ((kSrc[i] >>> shift) & 0x7FFL)]++;
                }
                int sum = 0;
                boolean singleBucket = false;
                for (int b = 0; b < 2048; b++) {
                    int cnt = hist[b];
                    if (cnt == len) {
                        singleBucket = true;
                        break;
                    }
                    hist[b] = sum;
                    sum += cnt;
                }
                if (singleBucket) continue;
                for (int i = 0; i < len; i++) {
                    long key = kSrc[i];
                    int pos = hist[(int) ((key >>> shift) & 0x7FFL)]++;
                    kDst[pos] = key;
                    vDst[pos] = vSrc[i];
                }
                long[] tk = kSrc; kSrc = kDst; kDst = tk;
                int[] tv = vSrc; vSrc = vDst; vDst = tv;
            }
            if (vSrc != order) {
                System.arraycopy(vSrc, 0, order, 0, len);
            }
            if (keys.length > 1) {
                RowComparator tieCmp = buildComparatorFrom(input, keys, 1);
                int[] aux = null;
                int i = 0;
                while (i < len) {
                    long kv = kSrc[i];
                    int j = i + 1;
                    while (j < len && kSrc[j] == kv) j++;
                    if (j - i > 1) {
                        if (j - i <= 32) {
                            insertionSort(order, i, j, tieCmp);
                        } else {
                            if (aux == null) aux = new int[len];
                            mergeSort(order, aux, i, j, tieCmp);
                        }
                    }
                    i = j;
                }
            }
        }
    }

    /**
     * Iterative 11-bit MSD radix Top-K select + sort returning the sorted row indices of the
     * smallest {@code keep} rows according to {@code keyList} (falls back to full sort for
     * nullable/VARCHAR/BOOLEAN key0 or when {@code n < keep * 2}).
     */
    static int[] selectAndSortTopK(ColumnarBuffer buf, List<BoundExpr.SortKey> keyList, int keep) {
        int n = buf.rowCount;
        if (n == 0 || keep <= 0) {
            return new int[0];
        }
        if (n <= keep) {
            int[] order = new int[n];
            for (int i = 0; i < n; i++) order[i] = i;
            sortIndices(order, n, buf, keyList, null);
            return order;
        }
        BoundExpr.SortKey k0 = keyList.get(0);
        int c0 = k0.colIndex();
        boolean asc0 = k0.ascending();
        DataType t0 = buf.types[c0];
        if (buf.nullBits[c0] == null
                && (t0 == DataType.INTEGER || t0 == DataType.DATE
                        || t0 == DataType.BIGINT || t0 == DataType.DOUBLE)
                && n >= (long) keep * 2L) {
            int[] out = new int[keep];
            int outPos = 0;
            int need = keep;
            int[] cand = null; // null represents implicit 0..n-1
            int candLen = n;
            boolean is32 = (t0 == DataType.INTEGER || t0 == DataType.DATE);
            int shift = is32 ? 21 : 53;
            int[] hist = new int[2048];
            int[] iCol = is32 ? buf.intCols[c0] : null;
            long[] lCol = (t0 == DataType.BIGINT) ? buf.longCols[c0] : null;
            double[] dCol = (t0 == DataType.DOUBLE) ? buf.doubleCols[c0] : null;

            while (true) {
                Arrays.fill(hist, 0);
                if (is32) {
                    if (cand == null) {
                        for (int r = 0; r < n; r++) hist[(sortableIntKey(iCol[r], asc0) >>> shift) & 0x7FF]++;
                    } else {
                        for (int i = 0; i < candLen; i++) hist[(sortableIntKey(iCol[cand[i]], asc0) >>> shift) & 0x7FF]++;
                    }
                } else if (lCol != null) {
                    if (cand == null) {
                        for (int r = 0; r < n; r++) hist[(int) ((sortableLongKey(lCol[r], asc0) >>> shift) & 0x7FFL)]++;
                    } else {
                        for (int i = 0; i < candLen; i++) hist[(int) ((sortableLongKey(lCol[cand[i]], asc0) >>> shift) & 0x7FFL)]++;
                    }
                } else {
                    if (cand == null) {
                        for (int r = 0; r < n; r++) hist[(int) ((sortableDoubleKey(dCol[r], asc0) >>> shift) & 0x7FFL)]++;
                    } else {
                        for (int i = 0; i < candLen; i++) hist[(int) ((sortableDoubleKey(dCol[cand[i]], asc0) >>> shift) & 0x7FFL)]++;
                    }
                }

                int strictCount = 0;
                int cutBucket = 0;
                while (cutBucket < 2047 && strictCount + hist[cutBucket] < need) {
                    strictCount += hist[cutBucket];
                    cutBucket++;
                }
                int boundCount = hist[cutBucket];

                if (strictCount > 0) {
                    if (is32) {
                        if (cand == null) {
                            for (int r = 0; r < n; r++) {
                                if (((sortableIntKey(iCol[r], asc0) >>> shift) & 0x7FF) < cutBucket) out[outPos++] = r;
                            }
                        } else {
                            for (int i = 0; i < candLen; i++) {
                                int r = cand[i];
                                if (((sortableIntKey(iCol[r], asc0) >>> shift) & 0x7FF) < cutBucket) out[outPos++] = r;
                            }
                        }
                    } else if (lCol != null) {
                        if (cand == null) {
                            for (int r = 0; r < n; r++) {
                                if ((int) ((sortableLongKey(lCol[r], asc0) >>> shift) & 0x7FFL) < cutBucket) out[outPos++] = r;
                            }
                        } else {
                            for (int i = 0; i < candLen; i++) {
                                int r = cand[i];
                                if ((int) ((sortableLongKey(lCol[r], asc0) >>> shift) & 0x7FFL) < cutBucket) out[outPos++] = r;
                            }
                        }
                    } else {
                        if (cand == null) {
                            for (int r = 0; r < n; r++) {
                                if ((int) ((sortableDoubleKey(dCol[r], asc0) >>> shift) & 0x7FFL) < cutBucket) out[outPos++] = r;
                            }
                        } else {
                            for (int i = 0; i < candLen; i++) {
                                int r = cand[i];
                                if ((int) ((sortableDoubleKey(dCol[r], asc0) >>> shift) & 0x7FFL) < cutBucket) out[outPos++] = r;
                            }
                        }
                    }
                    need -= strictCount;
                }

                if (need == 0) {
                    sortIndices(out, keep, buf, keyList, null);
                    return out;
                }

                if (boundCount <= Math.max(need * 2, 4096) || shift == 0) {
                    int[] bound = new int[boundCount];
                    int bp = 0;
                    if (is32) {
                        if (cand == null) {
                            for (int r = 0; r < n; r++) {
                                if (((sortableIntKey(iCol[r], asc0) >>> shift) & 0x7FF) == cutBucket) bound[bp++] = r;
                            }
                        } else {
                            for (int i = 0; i < candLen; i++) {
                                int r = cand[i];
                                if (((sortableIntKey(iCol[r], asc0) >>> shift) & 0x7FF) == cutBucket) bound[bp++] = r;
                            }
                        }
                    } else if (lCol != null) {
                        if (cand == null) {
                            for (int r = 0; r < n; r++) {
                                if ((int) ((sortableLongKey(lCol[r], asc0) >>> shift) & 0x7FFL) == cutBucket) bound[bp++] = r;
                            }
                        } else {
                            for (int i = 0; i < candLen; i++) {
                                int r = cand[i];
                                if ((int) ((sortableLongKey(lCol[r], asc0) >>> shift) & 0x7FFL) == cutBucket) bound[bp++] = r;
                            }
                        }
                    } else {
                        if (cand == null) {
                            for (int r = 0; r < n; r++) {
                                if ((int) ((sortableDoubleKey(dCol[r], asc0) >>> shift) & 0x7FFL) == cutBucket) bound[bp++] = r;
                            }
                        } else {
                            for (int i = 0; i < candLen; i++) {
                                int r = cand[i];
                                if ((int) ((sortableDoubleKey(dCol[r], asc0) >>> shift) & 0x7FFL) == cutBucket) bound[bp++] = r;
                            }
                        }
                    }
                    sortIndices(bound, boundCount, buf, keyList, null);
                    if (outPos > 1) {
                        sortIndices(out, outPos, buf, keyList, null);
                    }
                    System.arraycopy(bound, 0, out, outPos, need);
                    return out;
                }

                if (boundCount < candLen) {
                    int[] nextCand = new int[boundCount];
                    int np = 0;
                    if (is32) {
                        if (cand == null) {
                            for (int r = 0; r < n; r++) {
                                if (((sortableIntKey(iCol[r], asc0) >>> shift) & 0x7FF) == cutBucket) nextCand[np++] = r;
                            }
                        } else {
                            for (int i = 0; i < candLen; i++) {
                                int r = cand[i];
                                if (((sortableIntKey(iCol[r], asc0) >>> shift) & 0x7FF) == cutBucket) nextCand[np++] = r;
                            }
                        }
                    } else if (lCol != null) {
                        if (cand == null) {
                            for (int r = 0; r < n; r++) {
                                if ((int) ((sortableLongKey(lCol[r], asc0) >>> shift) & 0x7FFL) == cutBucket) nextCand[np++] = r;
                            }
                        } else {
                            for (int i = 0; i < candLen; i++) {
                                int r = cand[i];
                                if ((int) ((sortableLongKey(lCol[r], asc0) >>> shift) & 0x7FFL) == cutBucket) nextCand[np++] = r;
                            }
                        }
                    } else {
                        if (cand == null) {
                            for (int r = 0; r < n; r++) {
                                if ((int) ((sortableDoubleKey(dCol[r], asc0) >>> shift) & 0x7FFL) == cutBucket) nextCand[np++] = r;
                            }
                        } else {
                            for (int i = 0; i < candLen; i++) {
                                int r = cand[i];
                                if ((int) ((sortableDoubleKey(dCol[r], asc0) >>> shift) & 0x7FFL) == cutBucket) nextCand[np++] = r;
                            }
                        }
                    }
                    cand = nextCand;
                    candLen = boundCount;
                }
                shift = Math.max(0, shift - 11);
            }
        }

        int[] order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        sortIndices(order, n, buf, keyList, null);
        return Arrays.copyOf(order, keep);
    }

    public static ColumnarBuffer sort(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit) {
        return sort(input, keys, limit, 0, null);
    }

    public static ColumnarBuffer sort(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit, int offset) {
        return sort(input, keys, limit, offset, null);
    }

    public static ColumnarBuffer sort(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit, int offset, ExecutionContext ctx) {
        int n = input.rowCount;
        if (n == 0 || limit == 0 || offset >= n) {
            return new ColumnarBuffer(input.types, 0);
        }
        int[] order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        sortIndices(order, n, input, keys, ctx);
        int start = Math.max(0, offset);
        int avail = n - start;
        int outN = (limit >= 0 && limit < avail) ? limit : avail;
        DataType[] types = input.types;
        ColumnarBuffer out = new ColumnarBuffer(types, Math.max(1, outN), false);
        out.rowCount = outN;
        int threads = (ctx != null && outN >= 16_384) ? ctx.threads() : 1;

        for (int c = 0; c < types.length; c++) {
            final int col = c;
            final boolean hasNulls = input.nullBits[col] != null;
            if (hasNulls) {
                int words = (outN + 63) >>> 6;
                long[] dnb = new long[Math.max(1, words)];
                Arrays.fill(dnb, -1L);
                out.nullBits[col] = dnb;
            }
            switch (types[col]) {
                case INTEGER, DATE -> {
                    int[] s = input.intCols[col];
                    int[] d = out.intCols[col];
                    runGather(outN, threads, ctx, (lo, hi) -> {
                        for (int i = lo; i < hi; i++) {
                            d[i] = s[order[start + i]];
                        }
                    });
                }
                case BIGINT -> {
                    long[] s = input.longCols[col];
                    long[] d = out.longCols[col];
                    runGather(outN, threads, ctx, (lo, hi) -> {
                        for (int i = lo; i < hi; i++) {
                            d[i] = s[order[start + i]];
                        }
                    });
                }
                case DOUBLE -> {
                    double[] s = input.doubleCols[col];
                    double[] d = out.doubleCols[col];
                    runGather(outN, threads, ctx, (lo, hi) -> {
                        for (int i = lo; i < hi; i++) {
                            d[i] = s[order[start + i]];
                        }
                    });
                }
                case BOOLEAN -> {
                    byte[] s = input.boolCols[col];
                    byte[] d = out.boolCols[col];
                    runGather(outN, threads, ctx, (lo, hi) -> {
                        for (int i = lo; i < hi; i++) {
                            d[i] = s[order[start + i]];
                        }
                    });
                }
                case VARCHAR -> {
                    byte[] sb = input.strBytes[col];
                    int[] so = input.strOffsets[col];
                    int[] sl = input.strLengths[col];
                    int totalBytes = 0;
                    for (int i = 0; i < outN; i++) {
                        int src = order[start + i];
                        if (!hasNulls || input.isValid(col, src)) {
                            totalBytes += sl[src];
                        }
                    }
                    byte[] db = new byte[Math.max(1, totalBytes)];
                    out.strBytes[col] = db;
                    int[] dso = out.strOffsets[col];
                    int[] dsl = out.strLengths[col];
                    int pos = 0;
                    for (int i = 0; i < outN; i++) {
                        int src = order[start + i];
                        if (hasNulls && !input.isValid(col, src)) {
                            dso[i] = pos;
                            dsl[i] = 0;
                            continue;
                        }
                        int len = sl[src];
                        dso[i] = pos;
                        dsl[i] = len;
                        if (len > 0) {
                            System.arraycopy(sb, so[src], db, pos, len);
                            pos += len;
                        }
                    }
                    out.strBytesUsed[col] = pos;
                }
            }
            if (hasNulls) {
                long[] dnb = out.nullBits[col];
                for (int i = 0; i < outN; i++) {
                    if (!input.isValid(col, order[start + i])) {
                        dnb[i >>> 6] &= ~(1L << (i & 63));
                    }
                }
            }
        }
        return out;
    }

    @FunctionalInterface
    private interface RangeTask {
        void run(int lo, int hi);
    }

    private static void runGather(int n, int threads, ExecutionContext ctx, RangeTask task) {
        if (threads <= 1 || ctx == null) {
            task.run(0, n);
            return;
        }
        int chunk = (n + threads - 1) / threads;
        java.util.List<java.util.concurrent.Future<?>> futures = new java.util.ArrayList<>(threads);
        for (int t = 0; t < threads; t++) {
            final int lo = t * chunk;
            final int hi = Math.min(n, lo + chunk);
            if (lo >= hi) break;
            futures.add(ctx.executor().submit(() -> task.run(lo, hi)));
        }
        HashJoinBuildSink.waitAll(futures);
    }

    public static ColumnarBuffer limit(ColumnarBuffer input, int limit) {
        return limit(input, limit, 0);
    }

    public static ColumnarBuffer limit(ColumnarBuffer input, int limit, int offset) {
        int n = input.rowCount;
        int start = Math.max(0, offset);
        if (limit <= 0 || start >= n) {
            return new ColumnarBuffer(input.types, 0);
        }
        int outN = Math.min(limit, n - start);
        if (start == 0 && outN == n) return input;
        DataType[] types = input.types;
        ColumnarBuffer out = new ColumnarBuffer(types, outN);
        out.rowCount = outN;
        for (int c = 0; c < types.length; c++) {
            switch (types[c]) {
                case INTEGER, DATE -> System.arraycopy(input.intCols[c], start, out.intCols[c], 0, outN);
                case BIGINT -> System.arraycopy(input.longCols[c], start, out.longCols[c], 0, outN);
                case DOUBLE -> System.arraycopy(input.doubleCols[c], start, out.doubleCols[c], 0, outN);
                case BOOLEAN -> System.arraycopy(input.boolCols[c], start, out.boolCols[c], 0, outN);
                case VARCHAR -> {
                    for (int i = 0; i < outN; i++) {
                        int s = start + i;
                        if (input.isValid(c, s)) {
                            out.appendStringRaw(c, i, input.strBytes[c], input.strOffsets[c][s], input.strLengths[c][s]);
                        }
                    }
                }
            }
            if (input.nullBits[c] != null) {
                for (int i = 0; i < outN; i++) {
                    if (!input.isValid(c, start + i)) out.setNull(c, i);
                }
            }
        }
        return out;
    }
}
