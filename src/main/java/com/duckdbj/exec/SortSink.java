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

    /** Stable primitive O(n log n) merge sort on row indices with zero Integer boxing. */
    static void sortIndices(int[] order, int len, ColumnarBuffer input, List<BoundExpr.SortKey> keyList) {
        if (len <= 1) return;
        BoundExpr.SortKey[] keys = keyList.toArray(new BoundExpr.SortKey[0]);
        if (len <= 32) {
            insertionSort(order, 0, len, input, keys);
            return;
        }
        int[] aux = new int[len];
        mergeSort(order, aux, 0, len, input, keys);
    }

    private static void insertionSort(int[] a, int lo, int hi, ColumnarBuffer input, BoundExpr.SortKey[] keys) {
        for (int i = lo + 1; i < hi; i++) {
            int v = a[i];
            int j = i - 1;
            while (j >= lo && compareAllKeys(input, keys, a[j], v) > 0) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = v;
        }
    }

    private static void mergeSort(int[] a, int[] aux, int lo, int hi, ColumnarBuffer input, BoundExpr.SortKey[] keys) {
        if (hi - lo <= 32) {
            insertionSort(a, lo, hi, input, keys);
            return;
        }
        int mid = (lo + hi) >>> 1;
        mergeSort(a, aux, lo, mid, input, keys);
        mergeSort(a, aux, mid, hi, input, keys);
        if (compareAllKeys(input, keys, a[mid - 1], a[mid]) <= 0) {
            return;
        }
        System.arraycopy(a, lo, aux, lo, mid - lo);
        int i = lo, j = mid, k = lo;
        while (i < mid && j < hi) {
            if (compareAllKeys(input, keys, aux[i], a[j]) <= 0) {
                a[k++] = aux[i++];
            } else {
                a[k++] = a[j++];
            }
        }
        if (i < mid) {
            System.arraycopy(aux, i, a, k, mid - i);
        }
    }

    public static ColumnarBuffer sort(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit) {
        return sort(input, keys, limit, 0);
    }

    public static ColumnarBuffer sort(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit, int offset) {
        int n = input.rowCount;
        if (n == 0 || limit == 0 || offset >= n) {
            return new ColumnarBuffer(input.types, 0);
        }
        int[] order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        sortIndices(order, n, input, keys);
        int start = Math.max(0, offset);
        int avail = n - start;
        int outN = (limit >= 0 && limit < avail) ? limit : avail;
        DataType[] types = input.types;
        ColumnarBuffer out = new ColumnarBuffer(types, Math.max(1, outN));
        out.rowCount = outN;
        for (int i = 0; i < outN; i++) {
            int src = order[start + i];
            for (int c = 0; c < types.length; c++) {
                if (!input.isValid(c, src)) {
                    out.setNull(c, i);
                    continue;
                }
                switch (types[c]) {
                    case INTEGER, DATE -> out.intCols[c][i] = input.intCols[c][src];
                    case BIGINT -> out.longCols[c][i] = input.longCols[c][src];
                    case DOUBLE -> out.doubleCols[c][i] = input.doubleCols[c][src];
                    case BOOLEAN -> out.boolCols[c][i] = input.boolCols[c][src];
                    case VARCHAR -> out.appendStringRaw(c, i,
                            input.strBytes[c], input.strOffsets[c][src], input.strLengths[c][src]);
                }
            }
        }
        return out;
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
