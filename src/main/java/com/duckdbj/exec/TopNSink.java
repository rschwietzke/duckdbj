package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.List;

/**
 * Bounded Top-N heap sink avoiding full sorting of large result sets (e.g., TPC-H Q3 LIMIT 10).
 * Supports NULLS FIRST/LAST and OFFSET.
 */
public final class TopNSink {
    private static final VarHandle LONG_BE =
            MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.BIG_ENDIAN);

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
        private final int[] keyCols;
        private final DataType[] keyTypes;
        private final boolean[] keyAsc;
        private final boolean[] keyNullsFirst;
        private final int limit;
        private final int offset;
        private final int keep;
        private final int key0Col;
        private final DataType key0Type;
        private final boolean key0Asc;
        private final boolean key0NullsFirst;
        private final boolean hasVarcharKey1;
        private final int key1Col;
        private final boolean key1Asc;
        private final java.util.List<LocalHeap> locals = new java.util.ArrayList<>();
        private ColumnarBuffer output;

        public StreamingTopNSink(DataType[] types, List<BoundExpr.SortKey> keys, int limit, int offset) {
            this.types = types;
            this.keys = keys;
            int kc = keys.size();
            this.keyCols = new int[kc];
            this.keyTypes = new DataType[kc];
            this.keyAsc = new boolean[kc];
            this.keyNullsFirst = new boolean[kc];
            for (int i = 0; i < kc; i++) {
                BoundExpr.SortKey k = keys.get(i);
                keyCols[i] = k.colIndex();
                keyTypes[i] = types[k.colIndex()];
                keyAsc[i] = k.ascending();
                keyNullsFirst[i] = k.nullsFirst();
            }
            this.limit = limit;
            this.offset = Math.max(0, offset);
            this.keep = limit + this.offset;
            this.key0Col = keyCols[0];
            this.key0Type = keyTypes[0];
            this.key0Asc = keyAsc[0];
            this.key0NullsFirst = keyNullsFirst[0];
            this.hasVarcharKey1 = kc >= 2 && keyTypes[1] == DataType.VARCHAR;
            this.key1Col = hasVarcharKey1 ? keyCols[1] : -1;
            this.key1Asc = hasVarcharKey1 && keyAsc[1];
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
            output = TopNSink.topN(merged, keys, limit, offset, ctx);
        }

        public ColumnarBuffer outputBuffer() {
            return output;
        }

        private final class LocalHeap implements LocalSinkState {
            final ColumnarBuffer buf;
            final int[] heap;
            int size = 0;
            private boolean root1Valid = false;
            private int root1Len = 0;
            private long root1PrefixBE = 0L;
            // Periodic string arena compaction so long runs never grow buf.strBytes unboundedly
            private int strReplacements = 0;

            LocalHeap() {
                this.buf = new ColumnarBuffer(types, Math.max(16, keep + 1));
                this.buf.rowCount = keep;
                this.heap = new int[keep];
            }

            private void refreshRoot1() {
                if (!hasVarcharKey1 || size == 0) return;
                int slot = heap[0];
                root1Valid = buf.isValid(key1Col, slot);
                if (root1Valid) {
                    int l = buf.strLengths[key1Col][slot];
                    root1Len = l;
                    root1PrefixBE = l >= 8 ? (long) LONG_BE.get(buf.strBytes[key1Col], buf.strOffsets[key1Col][slot]) : 0L;
                } else {
                    root1Len = 0;
                    root1PrefixBE = 0L;
                }
            }

            private boolean tieRejects(com.duckdbj.vector.DataChunk chunk, int r,
                                       com.duckdbj.vector.StringColumnVector sv1, boolean sv1FlatValid) {
                if (keyCols.length == 1) return true;
                if (sv1FlatValid && root1Valid && root1Len >= 8 && sv1.lengths[r] >= 8) {
                    int pcmp = Long.compareUnsigned((long) LONG_BE.get(sv1.bytes, sv1.offsets[r]), root1PrefixBE);
                    if (pcmp != 0) {
                        return key1Asc ? (pcmp > 0) : (pcmp < 0);
                    }
                }
                return compareChunkRowToSlotFrom(chunk, r, heap[0], 1) >= 0;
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
                    com.duckdbj.vector.StringColumnVector sv1 = hasVarcharKey1
                            ? (com.duckdbj.vector.StringColumnVector) chunk.vectors[key1Col] : null;
                    boolean sv1FlatValid = sv1 != null && !sv1.isDictionaryEncoded && sv1.validity.allValid;
                    switch (key0Type) {
                        case DOUBLE -> {
                            double[] d0 = ((com.duckdbj.vector.DoubleColumnVector) v0).data;
                            double rootVal = buf.doubleCols[key0Col][heap[0]];
                            for (int i = 0; i < n; i++) {
                                int r = idx != null ? idx[i] : i;
                                double x = d0[r];
                                if (Double.isNaN(x) || Double.isNaN(rootVal)) {
                                    if (compareChunkRowToSlotFrom(chunk, r, heap[0], 0) >= 0) continue;
                                } else {
                                    if (key0Asc ? (x > rootVal) : (x < rootVal)) continue;
                                    if (x == rootVal && tieRejects(chunk, r, sv1, sv1FlatValid)) continue;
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
                                if (x == rootVal && tieRejects(chunk, r, sv1, sv1FlatValid)) continue;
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
                                if (x == rootVal && tieRejects(chunk, r, sv1, sv1FlatValid)) continue;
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
                        siftUpLocal(size);
                        size++;
                        if (size == keep) refreshRoot1();
                    } else if (compareChunkRowToSlotFrom(chunk, r, heap[0], 0) < 0) {
                        replaceRoot(chunk, r);
                    }
                }
            }

            private void replaceRoot(com.duckdbj.vector.DataChunk chunk, int r) {
                int slot = heap[0];
                writeChunkRowToSlot(chunk, r, slot);
                siftDownLocal(0);
                if (++strReplacements >= Math.max(256, keep * 8)) {
                    strReplacements = 0;
                    compactStrings();
                }
                refreshRoot1();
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
                return compareChunkRowToSlotFrom(chunk, r, slot, 0);
            }

            private int compareChunkRowToSlotFrom(com.duckdbj.vector.DataChunk chunk, int r, int slot, int startKi) {
                int len = keyCols.length;
                for (int ki = startKi; ki < len; ki++) {
                    int col = keyCols[ki];
                    com.duckdbj.vector.ColumnVector v = chunk.vectors[col];
                    boolean va = v.validity.allValid || v.validity.isValid(r);
                    boolean vb = buf.isValid(col, slot);
                    int cmp;
                    if (!va && !vb) {
                        cmp = 0;
                    } else if (!va) {
                        cmp = keyNullsFirst[ki] ? -1 : 1;
                    } else if (!vb) {
                        cmp = keyNullsFirst[ki] ? 1 : -1;
                    } else {
                        cmp = switch (keyTypes[ki]) {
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
                        if (!keyAsc[ki]) cmp = -cmp;
                    }
                    if (cmp != 0) return cmp;
                }
                return 0;
            }

            private int compareSlotsFrom(int a, int b, int startKi) {
                int len = keyCols.length;
                for (int ki = startKi; ki < len; ki++) {
                    int col = keyCols[ki];
                    boolean va = buf.isValid(col, a);
                    boolean vb = buf.isValid(col, b);
                    int cmp;
                    if (!va && !vb) {
                        cmp = 0;
                    } else if (!va) {
                        cmp = keyNullsFirst[ki] ? -1 : 1;
                    } else if (!vb) {
                        cmp = keyNullsFirst[ki] ? 1 : -1;
                    } else {
                        cmp = switch (keyTypes[ki]) {
                            case INTEGER, DATE -> Integer.compare(buf.intCols[col][a], buf.intCols[col][b]);
                            case BIGINT -> Long.compare(buf.longCols[col][a], buf.longCols[col][b]);
                            case DOUBLE -> Double.compare(buf.doubleCols[col][a], buf.doubleCols[col][b]);
                            case BOOLEAN -> Byte.compare(buf.boolCols[col][a], buf.boolCols[col][b]);
                            case VARCHAR -> com.duckdbj.vector.StringColumnVector.compareBytes(
                                    buf.strBytes[col], buf.strOffsets[col][a], buf.strLengths[col][a],
                                    buf.strBytes[col], buf.strOffsets[col][b], buf.strLengths[col][b]);
                        };
                        if (!keyAsc[ki]) cmp = -cmp;
                    }
                    if (cmp != 0) return cmp;
                }
                return 0;
            }

            private int compareSlotsFast(int a, int b) {
                if (buf.nullBits[key0Col] == null) {
                    int cmp = switch (key0Type) {
                        case DOUBLE -> Double.compare(buf.doubleCols[key0Col][a], buf.doubleCols[key0Col][b]);
                        case INTEGER, DATE -> Integer.compare(buf.intCols[key0Col][a], buf.intCols[key0Col][b]);
                        case BIGINT -> Long.compare(buf.longCols[key0Col][a], buf.longCols[key0Col][b]);
                        default -> {
                            yield -2; // sentinel to fall through
                        }
                    };
                    if (cmp != -2) {
                        if (cmp != 0) return key0Asc ? cmp : -cmp;
                        return keyCols.length == 1 ? 0 : compareSlotsFrom(a, b, 1);
                    }
                }
                return compareSlotsFrom(a, b, 0);
            }

            private void siftUpLocal(int idx) {
                int[] h = heap;
                while (idx > 0) {
                    int parent = (idx - 1) >>> 1;
                    if (compareSlotsFast(h[idx], h[parent]) > 0) {
                        int tmp = h[idx];
                        h[idx] = h[parent];
                        h[parent] = tmp;
                        idx = parent;
                    } else {
                        break;
                    }
                }
            }

            private void siftDownLocal(int idx) {
                int[] h = heap;
                int s = size;
                while (true) {
                    int left = (idx << 1) + 1;
                    if (left >= s) break;
                    int right = left + 1;
                    int largest = idx;
                    if (compareSlotsFast(h[left], h[largest]) > 0) largest = left;
                    if (right < s && compareSlotsFast(h[right], h[largest]) > 0) largest = right;
                    if (largest != idx) {
                        int tmp = h[idx];
                        h[idx] = h[largest];
                        h[largest] = tmp;
                        idx = largest;
                    } else {
                        break;
                    }
                }
            }
        }
    }
}
