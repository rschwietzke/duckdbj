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
        return topN(input, keys, limit, 0, null);
    }

    public static ColumnarBuffer topN(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit, int offset) {
        return topN(input, keys, limit, offset, null);
    }

    public static ColumnarBuffer topN(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit, int offset, ExecutionContext ctx) {
        int n = input.rowCount;
        int start = Math.max(0, offset);
        if (limit <= 0 || n == 0 || start >= n) {
            return new ColumnarBuffer(input.types, 0);
        }
        long heapSizeLong = (long) limit + start;
        if (heapSizeLong > n || heapSizeLong > 100_000L || n <= heapSizeLong * 4) {
            return SortSink.sort(input, keys, limit, start, ctx);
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

        SortSink.sortIndices(heap, size, input, keys);

        int outN = Math.min(limit, Math.max(0, size - start));
        DataType[] types = input.types;
        ColumnarBuffer out = new ColumnarBuffer(types, Math.max(1, outN));
        out.rowCount = outN;
        for (int i = 0; i < outN; i++) {
            int src = heap[start + i];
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

    /**
     * Parallel push-based Top-N PhysicalSink: each worker maintains a tiny thread-local
     * bounded max-heap of size (limit + offset) and rejects 99.9%+ of rows via an inline
     * primitive key-0 check before copying any columns. Eliminates full materialization
     * before ORDER BY ... LIMIT K (e.g., H2O G3/G5/G7/G10, CB_Q15/Q39, TAXI_Q5).
     */
    public static final class StreamingTopNSink implements PhysicalSink {
        private final DataType[] types;
        private final List<BoundExpr.SortKey> keys;
        private final int limit;
        private final int offset;
        private final int keep;
        private final int key0Col;
        private final DataType key0Type;
        private final boolean key0Asc;
        private final boolean key0NullsFirst;
        private final java.util.List<LocalHeap> locals = new java.util.ArrayList<>();
        private ColumnarBuffer output;

        public StreamingTopNSink(DataType[] types, List<BoundExpr.SortKey> keys, int limit, int offset) {
            this.types = types;
            this.keys = keys;
            this.limit = limit;
            this.offset = Math.max(0, offset);
            this.keep = limit + this.offset;
            BoundExpr.SortKey k0 = keys.get(0);
            this.key0Col = k0.colIndex();
            this.key0Type = types[key0Col];
            this.key0Asc = k0.ascending();
            this.key0NullsFirst = k0.nullsFirst();
        }

        @Override
        public LocalSinkState createLocalState(ExecutionContext ctx) {
            return new LocalHeap();
        }

        @Override
        public synchronized void combine(LocalSinkState local) {
            locals.add((LocalHeap) local);
        }

        @Override
        public void finalizeSink(ExecutionContext ctx) {
            int total = 0;
            for (LocalHeap lh : locals) total += lh.size;
            if (total == 0) {
                output = new ColumnarBuffer(types, 0);
                return;
            }
            ColumnarBuffer merged = new ColumnarBuffer(types, total);
            for (LocalHeap lh : locals) {
                int s = lh.size;
                for (int i = 0; i < s; i++) {
                    int srcSlot = lh.heap[i];
                    int dstRow = merged.rowCount++;
                    for (int c = 0; c < types.length; c++) {
                        if (!lh.buf.isValid(c, srcSlot)) {
                            merged.setNull(c, dstRow);
                            continue;
                        }
                        switch (types[c]) {
                            case INTEGER, DATE -> merged.intCols[c][dstRow] = lh.buf.intCols[c][srcSlot];
                            case BIGINT -> merged.longCols[c][dstRow] = lh.buf.longCols[c][srcSlot];
                            case DOUBLE -> merged.doubleCols[c][dstRow] = lh.buf.doubleCols[c][srcSlot];
                            case BOOLEAN -> merged.boolCols[c][dstRow] = lh.buf.boolCols[c][srcSlot];
                            case VARCHAR -> merged.appendStringRaw(c, dstRow,
                                    lh.buf.strBytes[c], lh.buf.strOffsets[c][srcSlot], lh.buf.strLengths[c][srcSlot]);
                        }
                    }
                }
            }
            locals.clear();
            output = TopNSink.topN(merged, keys, limit, offset);
        }

        public ColumnarBuffer outputBuffer() {
            return output;
        }

        private final class LocalHeap implements LocalSinkState {
            final ColumnarBuffer buf;
            final int[] heap;
            int size = 0;
            // Periodic string arena compaction so long runs never grow buf.strBytes unboundedly
            private int strReplacements = 0;

            LocalHeap() {
                this.buf = new ColumnarBuffer(types, Math.max(16, keep + 1));
                this.buf.rowCount = keep;
                this.heap = new int[keep];
            }

            @Override
            public void sink(com.duckdbj.vector.DataChunk chunk) {
                int n = chunk.size();
                if (n == 0) return;
                com.duckdbj.vector.SelectionVector sel = chunk.sel;
                int[] idx = sel != null ? sel.indices : null;
                com.duckdbj.vector.ColumnVector v0 = chunk.vectors[key0Col];
                boolean v0AllValid = v0.validity.allValid;

                // Fast inline key-0 rejection once heap is full (handles 99.9%+ of rows in 1 comparison!)
                if (size == keep && v0AllValid && buf.isValid(key0Col, heap[0])) {
                    switch (key0Type) {
                        case DOUBLE -> {
                            double[] d0 = ((com.duckdbj.vector.DoubleColumnVector) v0).data;
                            double rootVal = buf.doubleCols[key0Col][heap[0]];
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                double x = d0[r];
                                if (Double.isNaN(x) || Double.isNaN(rootVal)) {
                                    if (compareChunkRowToSlot(chunk, r, heap[0]) >= 0) continue;
                                } else {
                                    if (key0Asc ? (x > rootVal) : (x < rootVal)) continue;
                                    if (x == rootVal && compareChunkRowToSlot(chunk, r, heap[0]) >= 0) continue;
                                }
                                replaceRoot(chunk, r);
                                if (!buf.isValid(key0Col, heap[0])) {
                                    sinkGeneralFrom(chunk, n, idx, i + 1);
                                    return;
                                }
                                rootVal = buf.doubleCols[key0Col][heap[0]];
                            }
                            return;
                        }
                        case BIGINT -> {
                            long[] l0 = ((com.duckdbj.vector.LongColumnVector) v0).data;
                            long rootVal = buf.longCols[key0Col][heap[0]];
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                long x = l0[r];
                                if (key0Asc ? (x > rootVal) : (x < rootVal)) continue;
                                if (x == rootVal && compareChunkRowToSlot(chunk, r, heap[0]) >= 0) continue;
                                replaceRoot(chunk, r);
                                if (!buf.isValid(key0Col, heap[0])) {
                                    sinkGeneralFrom(chunk, n, idx, i + 1);
                                    return;
                                }
                                rootVal = buf.longCols[key0Col][heap[0]];
                            }
                            return;
                        }
                        case INTEGER, DATE -> {
                            int[] i0 = ((com.duckdbj.vector.IntColumnVector) v0).data;
                            int rootVal = buf.intCols[key0Col][heap[0]];
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                int x = i0[r];
                                if (key0Asc ? (x > rootVal) : (x < rootVal)) continue;
                                if (x == rootVal && compareChunkRowToSlot(chunk, r, heap[0]) >= 0) continue;
                                replaceRoot(chunk, r);
                                if (!buf.isValid(key0Col, heap[0])) {
                                    sinkGeneralFrom(chunk, n, idx, i + 1);
                                    return;
                                }
                                rootVal = buf.intCols[key0Col][heap[0]];
                            }
                            return;
                        }
                        default -> {}
                    }
                }
                sinkGeneralFrom(chunk, n, idx, 0);
            }

            private void sinkGeneralFrom(com.duckdbj.vector.DataChunk chunk, int n, int[] idx, int start) {
                for (int i = start; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    if (size < keep) {
                        int slot = size;
                        writeChunkRowToSlot(chunk, r, slot);
                        heap[size] = slot;
                        siftUp(heap, size, buf, keys);
                        size++;
                    } else if (compareChunkRowToSlot(chunk, r, heap[0]) < 0) {
                        replaceRoot(chunk, r);
                    }
                }
            }

            private void replaceRoot(com.duckdbj.vector.DataChunk chunk, int r) {
                int slot = heap[0];
                writeChunkRowToSlot(chunk, r, slot);
                siftDown(heap, size, 0, buf, keys);
                if (++strReplacements >= Math.max(256, keep * 8)) {
                    strReplacements = 0;
                    compactStrings();
                }
            }

            private void writeChunkRowToSlot(com.duckdbj.vector.DataChunk chunk, int r, int slot) {
                for (int c = 0; c < types.length; c++) {
                    com.duckdbj.vector.ColumnVector v = chunk.vectors[c];
                    if (!v.validity.allValid && !v.validity.isValid(r)) {
                        buf.setNull(c, slot);
                        if (types[c] == DataType.VARCHAR) {
                            buf.strOffsets[c][slot] = buf.strBytesUsed[c];
                            buf.strLengths[c][slot] = 0;
                        }
                        continue;
                    }
                    if (buf.nullBits[c] != null) {
                        buf.nullBits[c][slot >>> 6] |= (1L << (slot & 63));
                    }
                    switch (types[c]) {
                        case INTEGER, DATE -> buf.intCols[c][slot] = ((com.duckdbj.vector.IntColumnVector) v).data[r];
                        case BIGINT -> buf.longCols[c][slot] = ((com.duckdbj.vector.LongColumnVector) v).data[r];
                        case DOUBLE -> buf.doubleCols[c][slot] = ((com.duckdbj.vector.DoubleColumnVector) v).data[r];
                        case BOOLEAN -> buf.boolCols[c][slot] = ((com.duckdbj.vector.BooleanColumnVector) v).data[r];
                        case VARCHAR -> {
                            com.duckdbj.vector.StringColumnVector sv = (com.duckdbj.vector.StringColumnVector) v;
                            buf.appendStringRaw(c, slot, sv.getBytesRef(r), sv.getOffset(r), sv.getLength(r));
                        }
                    }
                }
            }

            private void compactStrings() {
                for (int c = 0; c < types.length; c++) {
                    if (types[c] != DataType.VARCHAR) continue;
                    int totalLen = 0;
                    for (int s = 0; s < size; s++) {
                        if (buf.isValid(c, s)) totalLen += buf.strLengths[c][s];
                    }
                    if (buf.strBytesUsed[c] <= Math.max(4096, totalLen * 4)) continue;
                    byte[] fresh = new byte[Math.max(64, totalLen * 2)];
                    int pos = 0;
                    for (int s = 0; s < size; s++) {
                        if (!buf.isValid(c, s)) {
                            buf.strOffsets[c][s] = pos;
                            buf.strLengths[c][s] = 0;
                        } else {
                            int l = buf.strLengths[c][s];
                            System.arraycopy(buf.strBytes[c], buf.strOffsets[c][s], fresh, pos, l);
                            buf.strOffsets[c][s] = pos;
                            pos += l;
                        }
                    }
                    buf.strBytes[c] = fresh;
                    buf.strBytesUsed[c] = pos;
                }
            }

            private int compareChunkRowToSlot(com.duckdbj.vector.DataChunk chunk, int r, int slot) {
                for (int ki = 0; ki < keys.size(); ki++) {
                    BoundExpr.SortKey k = keys.get(ki);
                    int col = k.colIndex();
                    com.duckdbj.vector.ColumnVector v = chunk.vectors[col];
                    boolean va = v.validity.allValid || v.validity.isValid(r);
                    boolean vb = buf.isValid(col, slot);
                    int cmp;
                    if (!va && !vb) {
                        cmp = 0;
                    } else if (!va) {
                        cmp = k.nullsFirst() ? -1 : 1;
                    } else if (!vb) {
                        cmp = k.nullsFirst() ? 1 : -1;
                    } else {
                        cmp = switch (types[col]) {
                            case INTEGER, DATE -> Integer.compare(((com.duckdbj.vector.IntColumnVector) v).data[r], buf.intCols[col][slot]);
                            case BIGINT -> Long.compare(((com.duckdbj.vector.LongColumnVector) v).data[r], buf.longCols[col][slot]);
                            case DOUBLE -> Double.compare(((com.duckdbj.vector.DoubleColumnVector) v).data[r], buf.doubleCols[col][slot]);
                            case BOOLEAN -> Byte.compare(((com.duckdbj.vector.BooleanColumnVector) v).data[r], buf.boolCols[col][slot]);
                            case VARCHAR -> {
                                com.duckdbj.vector.StringColumnVector sv = (com.duckdbj.vector.StringColumnVector) v;
                                yield com.duckdbj.vector.StringColumnVector.compareBytes(
                                        sv.getBytesRef(r), sv.getOffset(r), sv.getLength(r),
                                        buf.strBytes[col], buf.strOffsets[col][slot], buf.strLengths[col][slot]);
                            }
                        };
                        if (!k.ascending()) cmp = -cmp;
                    }
                    if (cmp != 0) return cmp;
                }
                return 0;
            }
        }
    }
}
