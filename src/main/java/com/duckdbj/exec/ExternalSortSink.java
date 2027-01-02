package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.StringColumnVector;
import com.duckdbj.vector.VectorConstants;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Future;

/**
 * Out-of-core external K-way merge sort sink.
 *
 * <ul>
 *   <li><b>In-memory fast path</b>: when input fits within {@link ExecutionContext#operatorSpillThresholdBytes()},
 *       zero temp files are created and sorting delegates directly to {@link SortSink#sort}.</li>
 *   <li><b>External spill path</b>: when a worker buffer or the combined input exceeds the threshold,
 *       runs are truncated to {@code limit + offset} via {@link SortSink#selectAndSortTopK} (or sorted
 *       via 11-bit LSD radix sort in {@link SortSink#sortIndices}), spilled lock-free through
 *       {@link SpillManager.RunSpillFile}, and merged via a primitive-specialized array binary min-heap
 *       using single-sift replacement.</li>
 * </ul>
 */
public final class ExternalSortSink implements PhysicalSink {
    private final DataType[] types;
    private final List<BoundExpr.SortKey> keys;
    private final BoundExpr.SortKey[] keyArr;
    private final int key0Col;
    private final DataType key0Type;
    private final boolean key0Asc;
    private final int limit;
    private final int offset;

    private final List<ColumnarBuffer> localBuffers = new ArrayList<>();
    private SpillManager.RunSpillFile spillFile;
    private ExecutionContext lastCtx;
    private ColumnarBuffer outputBuffer;

    public ExternalSortSink(DataType[] types, List<BoundExpr.SortKey> keys, int limit, int offset) {
        this.types = types;
        this.keys = keys;
        this.keyArr = keys.toArray(new BoundExpr.SortKey[0]);
        this.key0Col = keyArr[0].colIndex();
        this.key0Type = types[key0Col];
        this.key0Asc = keyArr[0].ascending();
        this.limit = limit;
        this.offset = Math.max(0, offset);
    }

    private synchronized SpillManager.RunSpillFile getOrCreateSpillFile(ExecutionContext ctx) {
        if (spillFile == null) {
            spillFile = SpillManager.createRunFile(types, ctx);
        }
        return spillFile;
    }

    @Override
    public synchronized void closeOnAbort() {
        localBuffers.clear();
        SpillManager.RunSpillFile sf = spillFile;
        if (sf != null) {
            spillFile = null;
            sf.close();
        }
    }

    private void spillBuffer(ColumnarBuffer buf, ExecutionContext ctx) {
        int n = buf.rowCount;
        if (n == 0) return;
        if (limit == 0) {
            buf.clear();
            return;
        }
        if (limit > 0) {
            long keepLong = (long) limit + offset;
            if (keepLong < n) {
                int[] topOrder = SortSink.selectAndSortTopK(buf, keys, (int) keepLong);
                getOrCreateSpillFile(ctx).appendSortedRun(buf, topOrder, 0, topOrder.length);
                buf.clear();
                return;
            }
        }
        int[] order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        // Pass ctx=null inside PipelineExecutor worker threads to prevent executor deadlock
        SortSink.sortIndices(order, n, buf, keys, null);
        getOrCreateSpillFile(ctx).appendSortedRun(buf, order, 0, n);
        buf.clear();
    }

    private final class LocalState implements LocalSinkState {
        final ExecutionContext ctx;
        final long perWorkerRunBytes;
        final ColumnarBuffer buf;

        LocalState(ExecutionContext ctx, long perWorkerRunBytes) {
            this.ctx = ctx;
            this.perWorkerRunBytes = perWorkerRunBytes;
            this.buf = new ColumnarBuffer(types, 1024);
        }

        @Override
        public void sink(DataChunk chunk) {
            buf.appendChunk(chunk);
            if (buf.estimatedBytes() >= perWorkerRunBytes) {
                spillBuffer(buf, ctx);
            }
        }
    }

    @Override
    public LocalSinkState createLocalState(ExecutionContext ctx) {
        this.lastCtx = ctx;
        long perWorker = Math.max(512L * 1024, ctx.operatorSpillThresholdBytes() / Math.max(1, ctx.threads()));
        return new LocalState(ctx, perWorker);
    }

    @Override
    public synchronized void combine(LocalSinkState localState) {
        LocalState ls = (LocalState) localState;
        if (ls.buf.rowCount > 0) {
            localBuffers.add(ls.buf);
        }
    }

    @Override
    public void finalizeSink(ExecutionContext ctx) {
        this.lastCtx = ctx;
        if (localBuffers.isEmpty()) {
            return;
        }
        long totalEstBytes = 0L;
        for (int i = 0; i < localBuffers.size(); i++) {
            totalEstBytes += localBuffers.get(i).estimatedBytes();
        }
        if (spillFile != null || totalEstBytes > ctx.operatorSpillThresholdBytes()) {
            if (ctx.threads() > 1 && localBuffers.size() > 1) {
                getOrCreateSpillFile(ctx);
                List<Future<?>> futures = new ArrayList<>(localBuffers.size());
                for (int i = 0; i < localBuffers.size(); i++) {
                    final ColumnarBuffer buf = localBuffers.get(i);
                    if (buf.rowCount > 0) {
                        futures.add(ctx.executor().submit(() -> spillBuffer(buf, ctx)));
                    }
                }
                HashJoinBuildSink.waitAll(futures);
            } else {
                for (int i = 0; i < localBuffers.size(); i++) {
                    ColumnarBuffer buf = localBuffers.get(i);
                    if (buf.rowCount > 0) {
                        spillBuffer(buf, ctx);
                    }
                }
            }
            localBuffers.clear();
        }
    }

    public ColumnarBuffer outputBuffer(ExecutionContext ctx) {
        if (outputBuffer != null) {
            return outputBuffer;
        }
        ExecutionContext useCtx = ctx != null ? ctx : lastCtx;

        // Fast path: everything fit in memory
        if (spillFile == null) {
            ColumnarBuffer merged;
            if (localBuffers.isEmpty()) {
                merged = new ColumnarBuffer(types, 0);
            } else if (localBuffers.size() == 1) {
                merged = localBuffers.get(0);
            } else {
                int totalRows = 0;
                for (ColumnarBuffer b : localBuffers) totalRows += b.rowCount;
                merged = new ColumnarBuffer(types, Math.max(1, totalRows));
                for (ColumnarBuffer b : localBuffers) merged.appendFrom(b);
            }
            localBuffers.clear();
            this.outputBuffer = SortSink.sort(merged, keys, limit, offset, useCtx);
            return this.outputBuffer;
        }

        // External K-way merge path with array binary min-heap & single-sift replace
        SpillManager.RunSpillFile sf = this.spillFile;
        this.spillFile = null;
        List<RunCursor> cursors = new ArrayList<>();
        try {
            if (limit == 0) {
                this.outputBuffer = new ColumnarBuffer(types, 0);
                return this.outputBuffer;
            }
            List<SpillManager.RunMeta> runs = sf.runs();
            RunCursor[] heap = new RunCursor[runs.size()];
            int heapSize = 0;
            for (int i = 0; i < runs.size(); i++) {
                SpillManager.RunMeta meta = runs.get(i);
                if (meta.rowCount() == 0) continue;
                SpillManager.RunChunkReader reader = sf.openRunReader(meta);
                RunCursor cursor = new RunCursor(reader, new ColumnarBuffer(types, VectorConstants.STANDARD_VECTOR_SIZE));
                cursors.add(cursor);
                if (cursor.advanceOrLoad()) {
                    heap[heapSize++] = cursor;
                }
            }
            for (int i = (heapSize >>> 1) - 1; i >= 0; i--) {
                siftDown(heap, heapSize, i);
            }

            int initCap = limit > 0 ? Math.min(limit, 262_144) : 4096;
            ColumnarBuffer out = new ColumnarBuffer(types, Math.max(16, initCap));
            int skipped = 0;
            int emitted = 0;
            while (heapSize > 0) {
                RunCursor min = heap[0];
                if (skipped < offset) {
                    skipped++;
                } else {
                    out.appendRowFrom(min.buf, min.pos);
                    emitted++;
                    if (limit > 0 && emitted >= limit) {
                        break;
                    }
                }
                min.pos++;
                if (min.pos < min.buf.rowCount || min.loadNextBlock()) {
                    if (heapSize > 1) siftDown(heap, heapSize, 0);
                } else {
                    heap[0] = heap[--heapSize];
                    if (heapSize > 1) siftDown(heap, heapSize, 0);
                }
            }
            this.outputBuffer = out;
            return out;
        } finally {
            for (RunCursor c : cursors) {
                c.reader.close();
            }
            sf.close();
        }
    }

    private void siftDown(RunCursor[] heap, int size, int idx) {
        RunCursor item = heap[idx];
        int half = size >>> 1;
        while (idx < half) {
            int child = (idx << 1) + 1;
            RunCursor best = heap[child];
            int right = child + 1;
            if (right < size && compareCursorsFast(heap[right], best) < 0) {
                child = right;
                best = heap[right];
            }
            if (compareCursorsFast(item, best) <= 0) {
                break;
            }
            heap[idx] = best;
            idx = child;
        }
        heap[idx] = item;
    }

    private int compareCursorsFast(RunCursor a, RunCursor b) {
        ColumnarBuffer ba = a.buf;
        ColumnarBuffer bb = b.buf;
        if (ba.nullBits[key0Col] == null && bb.nullBits[key0Col] == null) {
            int cmp = switch (key0Type) {
                case DOUBLE -> {
                    double da = ba.doubleCols[key0Col][a.pos];
                    double db = bb.doubleCols[key0Col][b.pos];
                    yield Double.compare(da == 0.0 ? 0.0 : da, db == 0.0 ? 0.0 : db);
                }
                case INTEGER, DATE -> Integer.compare(ba.intCols[key0Col][a.pos], bb.intCols[key0Col][b.pos]);
                case BIGINT -> Long.compare(ba.longCols[key0Col][a.pos], bb.longCols[key0Col][b.pos]);
                default -> -2;
            };
            if (cmp != -2) {
                if (cmp != 0) return key0Asc ? cmp : -cmp;
                return keyArr.length == 1 ? 0 : compareCursorsFrom(a, b, 1);
            }
        }
        return compareCursorsFrom(a, b, 0);
    }

    private int compareCursorsFrom(RunCursor a, RunCursor b, int startIdx) {
        ColumnarBuffer ba = a.buf;
        ColumnarBuffer bb = b.buf;
        int ra = a.pos;
        int rb = b.pos;
        for (int i = startIdx; i < keyArr.length; i++) {
            BoundExpr.SortKey k = keyArr[i];
            int col = k.colIndex();
            boolean va = ba.isValid(col, ra);
            boolean vb = bb.isValid(col, rb);
            if (!va && !vb) continue;
            if (!va) return k.nullsFirst() ? -1 : 1;
            if (!vb) return k.nullsFirst() ? 1 : -1;
            int cmp = switch (ba.types[col]) {
                case INTEGER, DATE -> Integer.compare(ba.intCols[col][ra], bb.intCols[col][rb]);
                case BIGINT -> Long.compare(ba.longCols[col][ra], bb.longCols[col][rb]);
                case DOUBLE -> {
                    double da = ba.doubleCols[col][ra];
                    double db = bb.doubleCols[col][rb];
                    yield Double.compare(da == 0.0 ? 0.0 : da, db == 0.0 ? 0.0 : db);
                }
                case BOOLEAN -> Byte.compare(ba.boolCols[col][ra], bb.boolCols[col][rb]);
                case VARCHAR -> StringColumnVector.compareBytes(
                        ba.strBytes[col], ba.strOffsets[col][ra], ba.strLengths[col][ra],
                        bb.strBytes[col], bb.strOffsets[col][rb], bb.strLengths[col][rb]);
            };
            if (cmp != 0) {
                return k.ascending() ? cmp : -cmp;
            }
        }
        return 0;
    }

    private static final class RunCursor {
        final SpillManager.RunChunkReader reader;
        final ColumnarBuffer buf;
        int pos;

        RunCursor(SpillManager.RunChunkReader reader, ColumnarBuffer buf) {
            this.reader = reader;
            this.buf = buf;
            this.pos = 0;
        }

        boolean advanceOrLoad() {
            if (pos < buf.rowCount) {
                return true;
            }
            return loadNextBlock();
        }

        boolean loadNextBlock() {
            if (!reader.nextBlock(buf)) {
                return false;
            }
            pos = 0;
            return buf.rowCount > 0;
        }
    }
}
