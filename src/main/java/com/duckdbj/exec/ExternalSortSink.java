package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.VectorConstants;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.PriorityQueue;

/**
 * Out-of-core external K-way merge sort sink.
 *
 * <ul>
 *   <li><b>In-memory fast path</b>: when input fits within {@link ExecutionContext#operatorSpillThresholdBytes()},
 *       zero temp files are created and sorting delegates directly to {@link SortSink#sort}.</li>
 *   <li><b>External spill path</b>: when a worker buffer or the combined input exceeds the threshold,
 *       runs are sorted locally (with {@code ctx = null} to avoid nested pool deadlock) and spilled
 *       via {@link SpillManager.RunSpillFile}, then merged via a bounded-memory K-way min-heap that
 *       honors {@code OFFSET} and stops early at {@code LIMIT}.</li>
 * </ul>
 */
public final class ExternalSortSink implements PhysicalSink {
    private final DataType[] types;
    private final List<BoundExpr.SortKey> keys;
    private final BoundExpr.SortKey[] keyArr;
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
        this.limit = limit;
        this.offset = Math.max(0, offset);
    }

    private synchronized SpillManager.RunSpillFile getOrCreateSpillFile(ExecutionContext ctx) {
        if (spillFile == null) {
            spillFile = SpillManager.createRunFile(types, ctx);
        }
        return spillFile;
    }

    private void spillBuffer(ColumnarBuffer buf, ExecutionContext ctx) {
        int n = buf.rowCount;
        if (n == 0) return;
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
            for (int i = 0; i < localBuffers.size(); i++) {
                ColumnarBuffer buf = localBuffers.get(i);
                if (buf.rowCount > 0) {
                    spillBuffer(buf, ctx);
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

        // External K-way merge path
        SpillManager.RunSpillFile sf = this.spillFile;
        this.spillFile = null;
        List<RunCursor> cursors = new ArrayList<>();
        try {
            if (limit == 0) {
                this.outputBuffer = new ColumnarBuffer(types, 0);
                return this.outputBuffer;
            }
            List<SpillManager.RunMeta> runs = sf.runs();
            PriorityQueue<RunCursor> heap = new PriorityQueue<>(
                    Math.max(1, runs.size()),
                    (a, b) -> compareCursors(a, b, keyArr));
            for (int i = 0; i < runs.size(); i++) {
                SpillManager.RunMeta meta = runs.get(i);
                if (meta.rowCount() == 0) continue;
                SpillManager.RunChunkReader reader = sf.openRunReader(meta);
                RunCursor cursor = new RunCursor(reader, new ColumnarBuffer(types, VectorConstants.STANDARD_VECTOR_SIZE));
                cursors.add(cursor);
                if (cursor.advanceOrLoad()) {
                    heap.offer(cursor);
                }
            }

            int initCap = limit > 0 ? Math.min(limit, 65_536) : 4096;
            ColumnarBuffer out = new ColumnarBuffer(types, Math.max(16, initCap));
            int skipped = 0;
            int emitted = 0;
            while (!heap.isEmpty()) {
                RunCursor min = heap.poll();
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
                    heap.offer(min);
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

    private static int compareCursors(RunCursor a, RunCursor b, BoundExpr.SortKey[] keys) {
        ColumnarBuffer ba = a.buf;
        ColumnarBuffer bb = b.buf;
        int ra = a.pos;
        int rb = b.pos;
        for (int i = 0; i < keys.length; i++) {
            BoundExpr.SortKey k = keys[i];
            int col = k.colIndex();
            boolean va = ba.isValid(col, ra);
            boolean vb = bb.isValid(col, rb);
            if (!va && !vb) continue;
            if (!va) return k.nullsFirst() ? -1 : 1;
            if (!vb) return k.nullsFirst() ? 1 : -1;
            int cmp = switch (ba.types[col]) {
                case INTEGER, DATE -> Integer.compare(ba.intCols[col][ra], bb.intCols[col][rb]);
                case BIGINT -> Long.compare(ba.longCols[col][ra], bb.longCols[col][rb]);
                case DOUBLE -> Double.compare(ba.doubleCols[col][ra], bb.doubleCols[col][rb]);
                case BOOLEAN -> Byte.compare(ba.boolCols[col][ra], bb.boolCols[col][rb]);
                case VARCHAR -> {
                    int offA = ba.strOffsets[col][ra], lenA = ba.strLengths[col][ra];
                    int offB = bb.strOffsets[col][rb], lenB = bb.strLengths[col][rb];
                    yield Arrays.compareUnsigned(
                            ba.strBytes[col], offA, offA + lenA,
                            bb.strBytes[col], offB, offB + lenB);
                }
            };
            if (cmp != 0) {
                return k.ascending() ? cmp : -cmp;
            }
        }
        return 0;
    }
}
