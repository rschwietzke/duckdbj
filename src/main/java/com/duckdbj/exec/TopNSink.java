package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.BooleanColumnVector;
import com.duckdbj.vector.ColumnVector;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.DoubleColumnVector;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.StringColumnVector;
import java.util.List;

/**
 * Bounded Top-N heap sink avoiding full sorting of large result sets (e.g., TPC-H Q3 LIMIT 10).
 * Keeps a thread-local max-heap (by sort order) of at most K rows and merges cleanly at pipeline end.
 */
public final class TopNSink {
    private TopNSink() {}

    public static ColumnarBuffer topN(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit) {
        int n = input.rowCount;
        if (limit <= 0 || n == 0) {
            return new ColumnarBuffer(input.types, 0);
        }
        if (n <= limit * 4) {
            return SortSink.sort(input, keys, limit);
        }
        // Bounded max-heap of indices into input (root = worst row among current top K)
        int[] heap = new int[limit];
        int size = 0;

        for (int r = 0; r < n; r++) {
            if (size < limit) {
                heap[size] = r;
                siftUp(heap, size, input, keys);
                size++;
            } else if (compare(input, keys, r, heap[0]) < 0) {
                heap[0] = r;
                siftDown(heap, size, 0, input, keys);
            }
        }

        // Extract top K rows in sorted order (sort the tiny K-element array)
        Integer[] sorted = new Integer[size];
        for (int i = 0; i < size; i++) sorted[i] = heap[i];
        java.util.Arrays.sort(sorted, (a, b) -> compare(input, keys, a, b));

        DataType[] types = input.types;
        ColumnarBuffer out = new ColumnarBuffer(types, size);
        out.rowCount = size;
        for (int i = 0; i < size; i++) {
            int src = sorted[i];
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
            int c = buf.compareRows(k.colIndex(), a, b);
            if (c != 0) return k.ascending() ? c : -c;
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
