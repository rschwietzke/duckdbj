package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import java.util.List;

/**
 * Bounded Top-N heap sink avoiding full sorting of large result sets (e.g., TPC-H Q3 LIMIT 10).
 * Supports NULLS FIRST/LAST and OFFSET.
 */
public final class TopNSink {
    private TopNSink() {}

    public static ColumnarBuffer topN(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit) {
        return topN(input, keys, limit, 0);
    }

    public static ColumnarBuffer topN(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit, int offset) {
        int n = input.rowCount;
        int start = Math.max(0, offset);
        if (limit <= 0 || n == 0 || start >= n) {
            return new ColumnarBuffer(input.types, 0);
        }
        long heapSizeLong = (long) limit + start;
        if (heapSizeLong > n || heapSizeLong > 100_000L || n <= heapSizeLong * 4) {
            return SortSink.sort(input, keys, limit, start);
        }
        int keep = (int) heapSizeLong;
        int[] heap = new int[keep];
        int size = 0;

        for (int r = 0; r < n; r++) {
            if (size < keep) {
                heap[size] = r;
                siftUp(heap, size, input, keys);
                size++;
            } else if (compare(input, keys, r, heap[0]) < 0) {
                heap[0] = r;
                siftDown(heap, size, 0, input, keys);
            }
        }

        Integer[] sorted = new Integer[size];
        for (int i = 0; i < size; i++) sorted[i] = heap[i];
        java.util.Arrays.sort(sorted, (a, b) -> compare(input, keys, a, b));

        int outN = Math.min(limit, Math.max(0, size - start));
        DataType[] types = input.types;
        ColumnarBuffer out = new ColumnarBuffer(types, Math.max(1, outN));
        out.rowCount = outN;
        for (int i = 0; i < outN; i++) {
            int src = sorted[start + i];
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

    private static int compare(ColumnarBuffer buf, List<BoundExpr.SortKey> keys, int a, int b) {
        for (BoundExpr.SortKey k : keys) {
            int c = SortSink.compareKey(buf, k, a, b);
            if (c != 0) return c;
        }
        return 0;
    }

    private static void siftUp(int[] heap, int idx, ColumnarBuffer buf, List<BoundExpr.SortKey> keys) {
        while (idx > 0) {
            int parent = (idx - 1) >>> 1;
            if (compare(buf, keys, heap[idx], heap[parent]) > 0) {
                int tmp = heap[idx];
                heap[idx] = heap[parent];
                heap[parent] = tmp;
                idx = parent;
            } else {
                break;
            }
        }
    }

    private static void siftDown(int[] heap, int size, int idx, ColumnarBuffer buf, List<BoundExpr.SortKey> keys) {
        while (true) {
            int left = (idx << 1) + 1;
            int right = left + 1;
            int largest = idx;
            if (left < size && compare(buf, keys, heap[left], heap[largest]) > 0) largest = left;
            if (right < size && compare(buf, keys, heap[right], heap[largest]) > 0) largest = right;
            if (largest != idx) {
                int tmp = heap[idx];
                heap[idx] = heap[largest];
                heap[largest] = tmp;
                idx = largest;
            } else {
                break;
            }
        }
    }
}
