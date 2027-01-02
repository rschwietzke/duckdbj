package com.duckdbj.exec;

import com.duckdbj.types.DataType;
import com.duckdbj.vector.BooleanColumnVector;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.DoubleColumnVector;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.StringColumnVector;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;

public final class HashJoinBuildSink implements PhysicalSink {
    public static final int GRACE_PARTS = 64;
    public static final int GRACE_SHIFT = 26;
    private static final int GRACE_FLUSH_ROWS = 1024;

    private final DataType[] buildTypes;
    private final int[] buildKeyCols;
    private final List<ColumnarBuffer> localBuffers = new ArrayList<>();
    private final List<ColumnarBuffer[]> workerPartBuffers = new ArrayList<>();
    private final AtomicLong approxBuildBytes = new AtomicLong();
    private volatile long spillBudgetBytes = Long.MAX_VALUE;
    private volatile boolean externalSpillActive = false;
    private volatile ExecutionContext execCtx;
    private SpillManager.PartitionedSpillFile buildSpill;
    private boolean spilled;
    private HashJoinTable hashTable;

    public HashJoinBuildSink(DataType[] buildTypes, int[] buildKeyCols) {
        this.buildTypes = buildTypes;
        this.buildKeyCols = buildKeyCols;
    }

    public boolean isSpilled() {
        return spilled;
    }

    public SpillManager.PartitionedSpillFile buildSpillFile() {
        return buildSpill;
    }

    static boolean anyKeyNull(DataChunk chunk, int row, int[] keyCols) {
        for (int i = 0; i < keyCols.length; i++) {
            int kc = keyCols[i];
            if (!chunk.vectors[kc].validity.allValid && !chunk.vectors[kc].validity.isValid(row)) {
                return true;
            }
        }
        return false;
    }

    static boolean anyBufKeyNull(ColumnarBuffer buf, int row, int[] keyCols) {
        for (int i = 0; i < keyCols.length; i++) {
            int kc = keyCols[i];
            if (buf.nullBits[kc] != null && !buf.isValid(kc, row)) {
                return true;
            }
        }
        return false;
    }

    static long hashJoinRow(DataChunk chunk, int row, int[] keyCols, DataType[] types) {
        long h = 0xcbf29ce484222325L;
        for (int i = 0; i < keyCols.length; i++) {
            int kc = keyCols[i];
            long kh = switch (types[kc]) {
                case INTEGER, DATE -> HashJoinTable.mix64(((IntColumnVector) chunk.vectors[kc]).data[row]);
                case BIGINT -> HashJoinTable.mix64(((LongColumnVector) chunk.vectors[kc]).data[row]);
                case DOUBLE -> {
                    double d = ((DoubleColumnVector) chunk.vectors[kc]).data[row];
                    yield HashJoinTable.mix64(d == 0.0 ? 0L : Double.doubleToRawLongBits(d));
                }
                case BOOLEAN -> ((BooleanColumnVector) chunk.vectors[kc]).data[row];
                case VARCHAR -> {
                    StringColumnVector sv = (StringColumnVector) chunk.vectors[kc];
                    yield StringColumnVector.hashBytes(sv.getBytesRef(row), sv.getOffset(row), sv.getLength(row));
                }
            };
            h = HashJoinTable.mix64(h ^ kh);
        }
        return h;
    }

    static long hashJoinBufRow(ColumnarBuffer buf, int row, int[] keyCols, DataType[] types) {
        long h = 0xcbf29ce484222325L;
        for (int i = 0; i < keyCols.length; i++) {
            int kc = keyCols[i];
            long kh = switch (types[kc]) {
                case INTEGER, DATE -> HashJoinTable.mix64(buf.intCols[kc][row]);
                case BIGINT -> HashJoinTable.mix64(buf.longCols[kc][row]);
                case DOUBLE -> {
                    double d = buf.doubleCols[kc][row];
                    yield HashJoinTable.mix64(d == 0.0 ? 0L : Double.doubleToRawLongBits(d));
                }
                case BOOLEAN -> buf.boolCols[kc][row];
                case VARCHAR -> StringColumnVector.hashBytes(
                        buf.strBytes[kc], buf.strOffsets[kc][row], buf.strLengths[kc][row]);
            };
            h = HashJoinTable.mix64(h ^ kh);
        }
        return h;
    }

    private void activateExternalSpill() {
        if (!externalSpillActive) {
            synchronized (this) {
                if (!externalSpillActive) {
                    this.buildSpill = SpillManager.createPartitioned(
                            GRACE_PARTS, buildTypes, execCtx, "duckdbj_spill_join_build_");
                    this.externalSpillActive = true;
                }
            }
        }
    }

    @Override
    public synchronized void closeOnAbort() {
        localBuffers.clear();
        workerPartBuffers.clear();
        SpillManager.PartitionedSpillFile sf = buildSpill;
        if (sf != null) {
            buildSpill = null;
            sf.close();
        }
    }

    private void scatterBufferToSpill(ColumnarBuffer src, ColumnarBuffer[] partBufs) {
        int n = src.rowCount;
        if (n == 0) return;
        for (int r = 0; r < n; r++) {
            if (anyBufKeyNull(src, r, buildKeyCols)) continue;
            int p = ((int) hashJoinBufRow(src, r, buildKeyCols, buildTypes)) >>> GRACE_SHIFT;
            ColumnarBuffer pb = partBufs[p];
            if (pb == null) {
                pb = new ColumnarBuffer(buildTypes, GRACE_FLUSH_ROWS, false);
                partBufs[p] = pb;
            }
            pb.appendRowFrom(src, r);
            if (pb.rowCount >= GRACE_FLUSH_ROWS) {
                buildSpill.appendPartition(p, pb);
                pb.clear();
            }
        }
    }

    @Override
    public LocalSinkState createLocalState(ExecutionContext ctx) {
        this.execCtx = ctx;
        this.spillBudgetBytes = ctx.operatorSpillThresholdBytes();
        return new LocalState();
    }

    private final class LocalState implements LocalSinkState {
        ColumnarBuffer buf = new ColumnarBuffer(buildTypes, 1024);
        long lastReportedBytes = 0L;
        ColumnarBuffer[] partBuffers;
        int[] rowParts;
        int[] sortedIdx;
        final int[] partCounts = new int[GRACE_PARTS];
        final int[] partOffsets = new int[GRACE_PARTS];
        final int[] writePos = new int[GRACE_PARTS];

        private void ensurePartBuffers() {
            if (partBuffers == null) {
                partBuffers = new ColumnarBuffer[GRACE_PARTS];
                rowParts = new int[2048];
                sortedIdx = new int[2048];
            }
        }

        private void drainLocalBufToParts() {
            if (buf != null && buf.rowCount > 0) {
                ensurePartBuffers();
                scatterBufferToSpill(buf, partBuffers);
                buf.clear();
                buf = null;
                lastReportedBytes = 0L;
            } else {
                buf = null;
            }
        }

        @Override
        public void sink(DataChunk chunk) {
            int n = chunk.size();
            if (n == 0) return;

            if (!externalSpillActive) {
                buf.appendChunk(chunk);
                long est = buf.estimatedBytes() + (long) buf.rowCount * 16L;
                long delta = est - lastReportedBytes;
                if (delta > 0) {
                    lastReportedBytes = est;
                    if (approxBuildBytes.addAndGet(delta) >= spillBudgetBytes) {
                        activateExternalSpill();
                        drainLocalBufToParts();
                    }
                }
                return;
            }

            ensurePartBuffers();
            drainLocalBufToParts();
            if (rowParts.length < n) {
                rowParts = new int[Math.max(n, rowParts.length * 2)];
                sortedIdx = new int[rowParts.length];
            }
            Arrays.fill(partCounts, 0);
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            boolean anyValid = false;
            for (int i = 0; i < n; i++) {
                int r = idx != null ? idx[i] : i;
                if (anyKeyNull(chunk, r, buildKeyCols)) {
                    rowParts[i] = -1;
                    continue;
                }
                int p = ((int) hashJoinRow(chunk, r, buildKeyCols, buildTypes)) >>> GRACE_SHIFT;
                rowParts[i] = p;
                partCounts[p]++;
                anyValid = true;
            }
            if (!anyValid) return;

            int pos = 0;
            for (int p = 0; p < GRACE_PARTS; p++) {
                partOffsets[p] = pos;
                writePos[p] = pos;
                pos += partCounts[p];
            }
            for (int i = 0; i < n; i++) {
                int p = rowParts[i];
                if (p >= 0) {
                    sortedIdx[writePos[p]++] = idx != null ? idx[i] : i;
                }
            }
            for (int p = 0; p < GRACE_PARTS; p++) {
                int cnt = partCounts[p];
                if (cnt == 0) continue;
                ColumnarBuffer pb = partBuffers[p];
                if (pb == null) {
                    pb = new ColumnarBuffer(buildTypes, GRACE_FLUSH_ROWS, false);
                    partBuffers[p] = pb;
                }
                pb.appendRows(chunk, sortedIdx, partOffsets[p], cnt);
                if (pb.rowCount >= GRACE_FLUSH_ROWS) {
                    buildSpill.appendPartition(p, pb);
                    pb.clear();
                }
            }
        }
    }

    @Override
    public synchronized void combine(LocalSinkState local) {
        LocalState ls = (LocalState) local;
        if (ls.buf != null && ls.buf.rowCount > 0) {
            localBuffers.add(ls.buf);
        }
        if (ls.partBuffers != null) {
            workerPartBuffers.add(ls.partBuffers);
        }
    }

    @Override
    public void finalizeSink(ExecutionContext ctx) {
        if (externalSpillActive) {
            ColumnarBuffer[] flushBufs = new ColumnarBuffer[GRACE_PARTS];
            for (int i = 0; i < localBuffers.size(); i++) {
                scatterBufferToSpill(localBuffers.get(i), flushBufs);
            }
            localBuffers.clear();
            for (int p = 0; p < GRACE_PARTS; p++) {
                if (flushBufs[p] != null && flushBufs[p].rowCount > 0) {
                    buildSpill.appendPartition(p, flushBufs[p]);
                    flushBufs[p].clear();
                }
            }
            for (int i = 0; i < workerPartBuffers.size(); i++) {
                ColumnarBuffer[] pbs = workerPartBuffers.get(i);
                for (int p = 0; p < GRACE_PARTS; p++) {
                    if (pbs[p] != null && pbs[p].rowCount > 0) {
                        buildSpill.appendPartition(p, pbs[p]);
                        pbs[p].clear();
                    }
                    pbs[p] = null;
                }
            }
            workerPartBuffers.clear();
            this.spilled = true;
            return;
        }
        ColumnarBuffer merged;
        if (localBuffers.isEmpty()) {
            merged = new ColumnarBuffer(buildTypes, 0);
        } else if (localBuffers.size() == 1) {
            merged = localBuffers.get(0);
        } else {
            int k = localBuffers.size();
            int[] rowOffsets = new int[k + 1];
            for (int i = 0; i < k; i++) {
                rowOffsets[i + 1] = rowOffsets[i] + localBuffers.get(i).rowCount;
            }
            int totalRows = rowOffsets[k];
            int cols = buildTypes.length;
            merged = ColumnarBuffer.emptyShell(buildTypes, totalRows);
            merged.rowCount = totalRows;
            final ColumnarBuffer dst = merged;
            boolean parallel = totalRows >= 16_384 && ctx.threads() > 1;

            // Merge column-by-column and release each source column immediately so peak heap stays
            // bounded to (localBuffers + 1 column) instead of (2x full table + throwaway string bytes).
            for (int c = 0; c < cols; c++) {
                final int col = c;
                switch (buildTypes[col]) {
                    case INTEGER, DATE -> {
                        int[] d = new int[totalRows];
                        dst.intCols[col] = d;
                        runPerBuffer(k, parallel, ctx, i -> {
                            ColumnarBuffer src = localBuffers.get(i);
                            System.arraycopy(src.intCols[col], 0, d, rowOffsets[i], src.rowCount);
                            src.intCols[col] = null;
                        });
                    }
                    case BIGINT -> {
                        long[] d = new long[totalRows];
                        dst.longCols[col] = d;
                        runPerBuffer(k, parallel, ctx, i -> {
                            ColumnarBuffer src = localBuffers.get(i);
                            System.arraycopy(src.longCols[col], 0, d, rowOffsets[i], src.rowCount);
                            src.longCols[col] = null;
                        });
                    }
                    case DOUBLE -> {
                        double[] d = new double[totalRows];
                        dst.doubleCols[col] = d;
                        runPerBuffer(k, parallel, ctx, i -> {
                            ColumnarBuffer src = localBuffers.get(i);
                            System.arraycopy(src.doubleCols[col], 0, d, rowOffsets[i], src.rowCount);
                            src.doubleCols[col] = null;
                        });
                    }
                    case BOOLEAN -> {
                        byte[] d = new byte[totalRows];
                        dst.boolCols[col] = d;
                        runPerBuffer(k, parallel, ctx, i -> {
                            ColumnarBuffer src = localBuffers.get(i);
                            System.arraycopy(src.boolCols[col], 0, d, rowOffsets[i], src.rowCount);
                            src.boolCols[col] = null;
                        });
                    }
                    case VARCHAR -> {
                        int[] bo = new int[k + 1];
                        for (int i = 0; i < k; i++) {
                            bo[i + 1] = bo[i] + localBuffers.get(i).strBytesUsed[col];
                        }
                        byte[] db = new byte[Math.max(1, bo[k])];
                        int[] dso = new int[totalRows];
                        int[] dsl = new int[totalRows];
                        dst.strBytes[col] = db;
                        dst.strBytesUsed[col] = bo[k];
                        dst.strOffsets[col] = dso;
                        dst.strLengths[col] = dsl;
                        runPerBuffer(k, parallel, ctx, i -> {
                            ColumnarBuffer src = localBuffers.get(i);
                            int bBase = bo[i];
                            int bLen = src.strBytesUsed[col];
                            if (bLen > 0) {
                                System.arraycopy(src.strBytes[col], 0, db, bBase, bLen);
                            }
                            src.strBytes[col] = null;
                            int[] so = src.strOffsets[col];
                            int baseRow = rowOffsets[i];
                            int n = src.rowCount;
                            for (int r = 0; r < n; r++) {
                                dso[baseRow + r] = so[r] + bBase;
                            }
                            src.strOffsets[col] = null;
                            System.arraycopy(src.strLengths[col], 0, dsl, baseRow, n);
                            src.strLengths[col] = null;
                        });
                    }
                }

                boolean hasNulls = false;
                for (int i = 0; i < k; i++) {
                    if (localBuffers.get(i).nullBits[col] != null) {
                        hasNulls = true;
                        break;
                    }
                }
                if (hasNulls) {
                    int words = (totalRows + 63) >>> 6;
                    long[] dnb = new long[Math.max(1, words)];
                    Arrays.fill(dnb, -1L);
                    dst.nullBits[col] = dnb;
                    for (int i = 0; i < k; i++) {
                        ColumnarBuffer src = localBuffers.get(i);
                        if (src.nullBits[col] == null) continue;
                        int base = rowOffsets[i];
                        int n = src.rowCount;
                        for (int r = 0; r < n; r++) {
                            if (!src.isValid(col, r)) {
                                int abs = base + r;
                                dnb[abs >>> 6] &= ~(1L << (abs & 63));
                            }
                        }
                        src.nullBits[col] = null;
                    }
                }
            }
        }
        localBuffers.clear();
        this.hashTable = new HashJoinTable(buildTypes, buildKeyCols, merged, ctx.isBloomFilterEnabled(), ctx);
    }

    private static void runPerBuffer(int k, boolean parallel, ExecutionContext ctx, java.util.function.IntConsumer task) {
        if (parallel) {
            List<Future<?>> futures = new ArrayList<>(k);
            for (int i = 0; i < k; i++) {
                final int idx = i;
                futures.add(ctx.executor().submit(() -> task.accept(idx)));
            }
            waitAll(futures);
        } else {
            for (int i = 0; i < k; i++) {
                task.accept(i);
            }
        }
    }

    static void waitAll(List<Future<?>> futures) {
        try {
            for (Future<?> f : futures) f.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Parallel build interrupted", e);
        } catch (Exception e) {
            Throwable c = e.getCause();
            if (c instanceof RuntimeException re) throw re;
            throw new RuntimeException("Parallel build failed", c);
        }
    }

    public HashJoinTable hashTable() {
        return hashTable;
    }
}
