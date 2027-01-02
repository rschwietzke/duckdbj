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
    static final int GRACE_FLUSH_ROWS = 2048;

    private final DataType[] buildTypes;
    private final int[] buildKeyCols;
    private final long estimatedBuildBytes;
    private final long estimatedBuildRows;
    private final List<ColumnarBuffer> localBuffers = new ArrayList<>();
    private final List<ColumnarBuffer[]> workerPartBuffers = new ArrayList<>();
    private final AtomicLong approxBuildBytes = new AtomicLong();
    private final AtomicLong residentBytes = new AtomicLong();
    private volatile long spillBudgetBytes = Long.MAX_VALUE;
    private volatile long residentBudgetBytes = Long.MAX_VALUE;
    private volatile int residentLimit = 0;
    private volatile int residentInitRows = GRACE_FLUSH_ROWS;
    private volatile boolean externalSpillActive = false;
    private volatile ExecutionContext execCtx;
    private SpillManager.PartitionedSpillFile buildSpill;
    private boolean spilled;
    private int residentCount = 0;
    private HashJoinTable residentTable;
    private HashJoinTable hashTable;

    public HashJoinBuildSink(DataType[] buildTypes, int[] buildKeyCols) {
        this(buildTypes, buildKeyCols, -1L, -1L);
    }

    public HashJoinBuildSink(DataType[] buildTypes, int[] buildKeyCols, long estimatedBuildBytes) {
        this(buildTypes, buildKeyCols, estimatedBuildBytes, -1L);
    }

    public HashJoinBuildSink(DataType[] buildTypes, int[] buildKeyCols,
                             long estimatedBuildBytes, long estimatedBuildRows) {
        this.buildTypes = buildTypes;
        this.buildKeyCols = buildKeyCols;
        this.estimatedBuildBytes = estimatedBuildBytes;
        this.estimatedBuildRows = estimatedBuildRows;
    }

    public boolean isSpilled() {
        return spilled;
    }

    public int residentCount() {
        return residentCount;
    }

    public HashJoinTable residentTable() {
        return residentTable;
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

    /**
     * Computes Grace partition IDs for a chunk with zero per-row dispatch for 1-INT, 1-BIGINT, and 2-INT keys.
     * Both build and probe call this exact method so hashes match identically.
     */
    static boolean computeChunkPartitions(DataChunk chunk, int n, int[] keyCols, DataType[] types,
                                          boolean[] activePart, int[] rowParts, int[] partCounts) {
        Arrays.fill(partCounts, 0);
        SelectionVector sel = chunk.sel;
        int[] idx = sel != null ? sel.indices : null;
        boolean anyValid = false;

        if (keyCols.length == 1) {
            int kc = keyCols[0];
            DataType t0 = types[kc];
            if (t0 == DataType.INTEGER || t0 == DataType.DATE) {
                int[] kd = ((IntColumnVector) chunk.vectors[kc]).data;
                boolean allValid = chunk.vectors[kc].validity.allValid;
                if (allValid && idx == null && activePart == null) {
                    if (n == 0) return false;
                    int prevK = kd[0];
                    int prevP = HashJoinTable.mix32(prevK) >>> GRACE_SHIFT;
                    rowParts[0] = prevP;
                    int run = 1;
                    for (int i = 1; i < n; i++) {
                        int k = kd[i];
                        if (k == prevK) {
                            rowParts[i] = prevP;
                            run++;
                        } else {
                            partCounts[prevP] += run;
                            prevK = k;
                            prevP = HashJoinTable.mix32(k) >>> GRACE_SHIFT;
                            rowParts[i] = prevP;
                            run = 1;
                        }
                    }
                    partCounts[prevP] += run;
                    return true;
                }
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    if (!allValid && !chunk.vectors[kc].validity.isValid(r)) {
                        rowParts[i] = -1;
                        continue;
                    }
                    int p = HashJoinTable.mix32(kd[r]) >>> GRACE_SHIFT;
                    if (activePart != null && !activePart[p]) {
                        rowParts[i] = -1;
                        continue;
                    }
                    rowParts[i] = p;
                    partCounts[p]++;
                    anyValid = true;
                }
                return anyValid;
            }
            if (t0 == DataType.BIGINT) {
                long[] kd = ((LongColumnVector) chunk.vectors[kc]).data;
                boolean allValid = chunk.vectors[kc].validity.allValid;
                if (allValid && idx == null && activePart == null) {
                    for (int i = 0; i < n; i++) {
                        int p = ((int) HashJoinTable.mix64(kd[i])) >>> GRACE_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                    return n > 0;
                }
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    if (!allValid && !chunk.vectors[kc].validity.isValid(r)) {
                        rowParts[i] = -1;
                        continue;
                    }
                    int p = ((int) HashJoinTable.mix64(kd[r])) >>> GRACE_SHIFT;
                    if (activePart != null && !activePart[p]) {
                        rowParts[i] = -1;
                        continue;
                    }
                    rowParts[i] = p;
                    partCounts[p]++;
                    anyValid = true;
                }
                return anyValid;
            }
        } else if (keyCols.length == 2) {
            int kc0 = keyCols[0], kc1 = keyCols[1];
            DataType t0 = types[kc0], t1 = types[kc1];
            if ((t0 == DataType.INTEGER || t0 == DataType.DATE)
                    && (t1 == DataType.INTEGER || t1 == DataType.DATE)) {
                int[] k0 = ((IntColumnVector) chunk.vectors[kc0]).data;
                int[] k1 = ((IntColumnVector) chunk.vectors[kc1]).data;
                boolean av0 = chunk.vectors[kc0].validity.allValid;
                boolean av1 = chunk.vectors[kc1].validity.allValid;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    if ((!av0 && !chunk.vectors[kc0].validity.isValid(r))
                            || (!av1 && !chunk.vectors[kc1].validity.isValid(r))) {
                        rowParts[i] = -1;
                        continue;
                    }
                    int p = ((int) HashJoinTable.mix64(HashJoinTable.packTwoInts(k0[r], k1[r]))) >>> GRACE_SHIFT;
                    if (activePart != null && !activePart[p]) {
                        rowParts[i] = -1;
                        continue;
                    }
                    rowParts[i] = p;
                    partCounts[p]++;
                    anyValid = true;
                }
                return anyValid;
            }
        }

        for (int i = 0; i < n; i++) {
            int r = idx != null ? idx[i] : i;
            if (anyKeyNull(chunk, r, keyCols)) {
                rowParts[i] = -1;
                continue;
            }
            int p = ((int) hashJoinRow(chunk, r, keyCols, types)) >>> GRACE_SHIFT;
            if (activePart != null && !activePart[p]) {
                rowParts[i] = -1;
                continue;
            }
            rowParts[i] = p;
            partCounts[p]++;
            anyValid = true;
        }
        return anyValid;
    }

    /** Exact matching Grace partition-ID computation over a slice of a {@link ColumnarBuffer}. */
    static boolean computeBufPartitions(ColumnarBuffer src, int start, int cnt, int[] keyCols, DataType[] types,
                                        int[] rowParts, int[] partCounts) {
        Arrays.fill(partCounts, 0);
        boolean anyValid = false;
        if (keyCols.length == 1) {
            int kc = keyCols[0];
            DataType t0 = types[kc];
            if (t0 == DataType.INTEGER || t0 == DataType.DATE) {
                int[] kd = src.intCols[kc];
                long[] nb = src.nullBits[kc];
                if (nb == null) {
                    for (int i = 0; i < cnt; i++) {
                        int p = HashJoinTable.mix32(kd[start + i]) >>> GRACE_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                    return cnt > 0;
                }
                for (int i = 0; i < cnt; i++) {
                    int r = start + i;
                    if ((nb[r >>> 6] & (1L << (r & 63))) == 0) {
                        rowParts[i] = -1;
                        continue;
                    }
                    int p = HashJoinTable.mix32(kd[r]) >>> GRACE_SHIFT;
                    rowParts[i] = p;
                    partCounts[p]++;
                    anyValid = true;
                }
                return anyValid;
            }
            if (t0 == DataType.BIGINT) {
                long[] kd = src.longCols[kc];
                long[] nb = src.nullBits[kc];
                if (nb == null) {
                    for (int i = 0; i < cnt; i++) {
                        int p = ((int) HashJoinTable.mix64(kd[start + i])) >>> GRACE_SHIFT;
                        rowParts[i] = p;
                        partCounts[p]++;
                    }
                    return cnt > 0;
                }
                for (int i = 0; i < cnt; i++) {
                    int r = start + i;
                    if ((nb[r >>> 6] & (1L << (r & 63))) == 0) {
                        rowParts[i] = -1;
                        continue;
                    }
                    int p = ((int) HashJoinTable.mix64(kd[r])) >>> GRACE_SHIFT;
                    rowParts[i] = p;
                    partCounts[p]++;
                    anyValid = true;
                }
                return anyValid;
            }
        } else if (keyCols.length == 2) {
            int kc0 = keyCols[0], kc1 = keyCols[1];
            DataType t0 = types[kc0], t1 = types[kc1];
            if ((t0 == DataType.INTEGER || t0 == DataType.DATE)
                    && (t1 == DataType.INTEGER || t1 == DataType.DATE)) {
                int[] k0 = src.intCols[kc0];
                int[] k1 = src.intCols[kc1];
                long[] nb0 = src.nullBits[kc0];
                long[] nb1 = src.nullBits[kc1];
                for (int i = 0; i < cnt; i++) {
                    int r = start + i;
                    if ((nb0 != null && (nb0[r >>> 6] & (1L << (r & 63))) == 0)
                            || (nb1 != null && (nb1[r >>> 6] & (1L << (r & 63))) == 0)) {
                        rowParts[i] = -1;
                        continue;
                    }
                    int p = ((int) HashJoinTable.mix64(HashJoinTable.packTwoInts(k0[r], k1[r]))) >>> GRACE_SHIFT;
                    rowParts[i] = p;
                    partCounts[p]++;
                    anyValid = true;
                }
                return anyValid;
            }
        }
        for (int i = 0; i < cnt; i++) {
            int r = start + i;
            if (anyBufKeyNull(src, r, keyCols)) {
                rowParts[i] = -1;
                continue;
            }
            int p = ((int) hashJoinBufRow(src, r, keyCols, types)) >>> GRACE_SHIFT;
            rowParts[i] = p;
            partCounts[p]++;
            anyValid = true;
        }
        return anyValid;
    }

    private void activateExternalSpill(int initialRes) {
        if (!externalSpillActive) {
            synchronized (this) {
                if (!externalSpillActive) {
                    this.buildSpill = SpillManager.createPartitioned(
                            GRACE_PARTS, buildTypes, execCtx, "duckdbj_spill_join_build_");
                    this.residentLimit = Math.max(0, Math.min(GRACE_PARTS - 1, initialRes));
                    this.externalSpillActive = true;
                }
            }
        }
    }

    private synchronized void shrinkResidentLimit() {
        if (residentBytes.get() > residentBudgetBytes && residentLimit > 0) {
            int step = Math.max(1, residentLimit / 4);
            residentLimit = Math.max(0, residentLimit - step);
        }
    }

    @Override
    public synchronized void closeOnAbort() {
        localBuffers.clear();
        workerPartBuffers.clear();
        residentTable = null;
        residentCount = 0;
        SpillManager.PartitionedSpillFile sf = buildSpill;
        if (sf != null) {
            buildSpill = null;
            sf.close();
        }
    }

    private void scatterBufferToSpill(ColumnarBuffer src, ColumnarBuffer[] partBufs,
                                      int resLimit, long[] partReportedBytes,
                                      Runnable evictHook) {
        int n = src.rowCount;
        if (n == 0) return;
        int[] rowParts = new int[Math.min(n, GRACE_FLUSH_ROWS)];
        int[] sortedIdx = new int[Math.min(n, GRACE_FLUSH_ROWS)];
        int[] partCounts = new int[GRACE_PARTS];
        int[] partOffsets = new int[GRACE_PARTS];
        int[] writePos = new int[GRACE_PARTS];
        for (int off = 0; off < n; off += GRACE_FLUSH_ROWS) {
            if (evictHook != null) {
                evictHook.run();
                resLimit = this.residentLimit;
            }
            int batch = Math.min(GRACE_FLUSH_ROWS, n - off);
            if (!computeBufPartitions(src, off, batch, buildKeyCols, buildTypes, rowParts, partCounts)) {
                continue;
            }
            int pos = 0;
            for (int p = 0; p < GRACE_PARTS; p++) {
                partOffsets[p] = pos;
                writePos[p] = pos;
                pos += partCounts[p];
            }
            for (int i = 0; i < batch; i++) {
                int p = rowParts[i];
                if (p >= 0) {
                    sortedIdx[writePos[p]++] = off + i;
                }
            }
            int curLimit = evictHook != null ? Math.min(resLimit, this.residentLimit) : resLimit;
            for (int p = 0; p < GRACE_PARTS; p++) {
                int cnt = partCounts[p];
                if (cnt == 0) continue;
                ColumnarBuffer pb = partBufs[p];
                if (pb == null) {
                    pb = new ColumnarBuffer(buildTypes, GRACE_FLUSH_ROWS, false);
                    partBufs[p] = pb;
                }
                pb.appendFromIndices(src, sortedIdx, partOffsets[p], cnt);
                if (p < curLimit) {
                    if (partReportedBytes != null) {
                        long est = pb.estimatedBytes() + (long) pb.rowCount * 20L;
                        long delta = est - partReportedBytes[p];
                        if (delta > 0) {
                            partReportedBytes[p] = est;
                            if (residentBytes.addAndGet(delta) > residentBudgetBytes) {
                                shrinkResidentLimit();
                                if (evictHook != null) {
                                    evictHook.run();
                                    curLimit = this.residentLimit;
                                }
                            }
                        }
                    }
                } else if (pb.rowCount >= GRACE_FLUSH_ROWS) {
                    buildSpill.appendPartition(p, pb);
                    pb.clear();
                    if (partReportedBytes != null && partReportedBytes[p] > 0L) {
                        residentBytes.addAndGet(-partReportedBytes[p]);
                        partReportedBytes[p] = 0L;
                    }
                }
            }
        }
    }

    @Override
    public LocalSinkState createLocalState(ExecutionContext ctx) {
        this.execCtx = ctx;
        long spillBudget = ctx.operatorSpillThresholdBytes();
        long resBudget = Math.max(1L * 1024 * 1024, (spillBudget * 2L) / 3L);
        this.spillBudgetBytes = spillBudget;
        this.residentBudgetBytes = resBudget;
        if (estimatedBuildBytes >= spillBudget && !externalSpillActive) {
            long estWithOpen = estimatedBuildBytes + (estimatedBuildBytes / 8L);
            int initRes = (int) Math.min(GRACE_PARTS - 1,
                    Math.max(0L, (resBudget * GRACE_PARTS) / Math.max(1L, estWithOpen)));
            if (estimatedBuildRows > 0) {
                int threads = Math.max(1, ctx.threads());
                this.residentInitRows = (int) Math.min(65_536L,
                        Math.max((long) GRACE_FLUSH_ROWS,
                                (estimatedBuildRows / ((long) GRACE_PARTS * threads)) * 11L / 10L));
            }
            activateExternalSpill(initRes);
        }
        return new LocalState(externalSpillActive);
    }

    private final class LocalState implements LocalSinkState {
        ColumnarBuffer buf;
        long lastReportedBytes = 0L;
        ColumnarBuffer[] partBuffers;
        int[] rowParts;
        int[] sortedIdx;
        final int[] partCounts = new int[GRACE_PARTS];
        final int[] partOffsets = new int[GRACE_PARTS];
        final int[] writePos = new int[GRACE_PARTS];
        final long[] partReportedBytes = new long[GRACE_PARTS];
        int localResidentLimit = GRACE_PARTS;

        LocalState(boolean alreadySpilling) {
            if (alreadySpilling) {
                this.buf = null;
                ensurePartBuffers();
            } else {
                this.buf = new ColumnarBuffer(buildTypes, 1024);
            }
        }

        private void ensurePartBuffers() {
            if (partBuffers == null) {
                partBuffers = new ColumnarBuffer[GRACE_PARTS];
                rowParts = new int[GRACE_FLUSH_ROWS];
                sortedIdx = new int[GRACE_FLUSH_ROWS];
                localResidentLimit = residentLimit;
            }
        }

        private void evictShrunkPartitions() {
            int rl = residentLimit;
            if (rl < localResidentLimit && partBuffers != null) {
                int upper = Math.min(localResidentLimit, GRACE_PARTS);
                for (int p = rl; p < upper; p++) {
                    ColumnarBuffer pb = partBuffers[p];
                    if (pb != null && pb.rowCount > 0) {
                        buildSpill.appendPartition(p, pb);
                        pb.clear();
                    }
                    long rep = partReportedBytes[p];
                    if (rep > 0L) {
                        residentBytes.addAndGet(-rep);
                        partReportedBytes[p] = 0L;
                    }
                }
                localResidentLimit = rl;
            }
        }

        private void drainLocalBufToParts() {
            if (buf != null && buf.rowCount > 0) {
                ensurePartBuffers();
                scatterBufferToSpill(buf, partBuffers, localResidentLimit, partReportedBytes,
                        this::evictShrunkPartitions);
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
                        activateExternalSpill(GRACE_PARTS / 2);
                        drainLocalBufToParts();
                    }
                }
                return;
            }

            ensurePartBuffers();
            drainLocalBufToParts();
            evictShrunkPartitions();
            if (rowParts.length < n) {
                rowParts = new int[Math.max(n, rowParts.length * 2)];
                sortedIdx = new int[rowParts.length];
            }
            if (!computeChunkPartitions(chunk, n, buildKeyCols, buildTypes, null, rowParts, partCounts)) {
                return;
            }

            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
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
                    if (p < localResidentLimit) {
                        int initCap = residentInitRows;
                        pb = new ColumnarBuffer(buildTypes, initCap, false);
                        if (initCap > GRACE_FLUSH_ROWS) {
                            int strCap = Math.min(initCap * 14, 1 << 20);
                            for (int c = 0; c < buildTypes.length; c++) {
                                if (buildTypes[c] == DataType.VARCHAR) {
                                    pb.ensureStringCapacity(c, strCap);
                                }
                            }
                        }
                    } else {
                        pb = new ColumnarBuffer(buildTypes, GRACE_FLUSH_ROWS, false);
                    }
                    partBuffers[p] = pb;
                }
                pb.appendRows(chunk, sortedIdx, partOffsets[p], cnt);
                if (p < localResidentLimit) {
                    long est = pb.estimatedBytes() + (long) pb.rowCount * 20L;
                    long delta = est - partReportedBytes[p];
                    if (delta > 0) {
                        partReportedBytes[p] = est;
                        if (residentBytes.addAndGet(delta) > residentBudgetBytes) {
                            shrinkResidentLimit();
                            evictShrunkPartitions();
                        }
                    }
                } else if (pb.rowCount >= GRACE_FLUSH_ROWS) {
                    buildSpill.appendPartition(p, pb);
                    pb.clear();
                    if (partReportedBytes[p] > 0L) {
                        residentBytes.addAndGet(-partReportedBytes[p]);
                        partReportedBytes[p] = 0L;
                    }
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

    private long estimatePartHashBytes(int rows) {
        if (rows <= 0) return 0L;
        int buckets = Math.max(16, Integer.highestOneBit(Math.max(1, rows * 2 - 1)) << 1);
        boolean isSingleInt = buildKeyCols.length == 1
                && (buildTypes[buildKeyCols[0]] == DataType.INTEGER
                    || buildTypes[buildKeyCols[0]] == DataType.DATE);
        return isSingleInt ? (long) buckets * 8L : ((long) buckets * 4L + (long) rows * 4L);
    }

    @Override
    public void finalizeSink(ExecutionContext ctx) {
        if (externalSpillActive) {
            int lbSize = localBuffers.size();
            if (lbSize > 0) {
                final int rl = this.residentLimit;
                List<ColumnarBuffer[]> extraParts = new ArrayList<>(lbSize);
                if (ctx.threads() > 1 && lbSize > 1) {
                    ColumnarBuffer[][] scattered = new ColumnarBuffer[lbSize][];
                    List<Future<?>> fs = new ArrayList<>(lbSize);
                    for (int i = 0; i < lbSize; i++) {
                        final int idx = i;
                        final ColumnarBuffer lb = localBuffers.get(i);
                        fs.add(ctx.executor().submit(() -> {
                            ColumnarBuffer[] pbs = new ColumnarBuffer[GRACE_PARTS];
                            scatterBufferToSpill(lb, pbs, rl, null, null);
                            for (int p = rl; p < GRACE_PARTS; p++) {
                                if (pbs[p] != null && pbs[p].rowCount > 0) {
                                    buildSpill.appendPartition(p, pbs[p]);
                                    pbs[p].clear();
                                }
                                pbs[p] = null;
                            }
                            scattered[idx] = pbs;
                        }));
                    }
                    waitAll(fs);
                    for (int i = 0; i < lbSize; i++) {
                        extraParts.add(scattered[i]);
                    }
                } else {
                    for (int i = 0; i < lbSize; i++) {
                        ColumnarBuffer[] pbs = new ColumnarBuffer[GRACE_PARTS];
                        scatterBufferToSpill(localBuffers.get(i), pbs, rl, null, null);
                        for (int p = rl; p < GRACE_PARTS; p++) {
                            if (pbs[p] != null && pbs[p].rowCount > 0) {
                                buildSpill.appendPartition(p, pbs[p]);
                                pbs[p].clear();
                            }
                            pbs[p] = null;
                        }
                        extraParts.add(pbs);
                    }
                }
                workerPartBuffers.addAll(extraParts);
                localBuffers.clear();
            }

            int wbSize = workerPartBuffers.size();
            int maxRes = Math.min(this.residentLimit, GRACE_PARTS - 1);
            int[] partRows = new int[GRACE_PARTS];
            long[] partDataBytes = new long[GRACE_PARTS];
            long[][] partStr = new long[GRACE_PARTS][buildTypes.length];
            for (int i = 0; i < wbSize; i++) {
                ColumnarBuffer[] pbs = workerPartBuffers.get(i);
                for (int p = 0; p < maxRes; p++) {
                    ColumnarBuffer pb = pbs[p];
                    if (pb != null && pb.rowCount > 0) {
                        partRows[p] += pb.rowCount;
                        partDataBytes[p] += pb.estimatedBytes();
                        for (int c = 0; c < buildTypes.length; c++) {
                            if (buildTypes[c] == DataType.VARCHAR) {
                                partStr[p][c] += pb.strBytesUsed[c];
                            }
                        }
                    }
                }
            }

            int rc = 0;
            long cumDataBytes = 0L;
            long cumRows = 0L;
            boolean isSingleInt = buildKeyCols.length == 1
                    && (buildTypes[buildKeyCols[0]] == DataType.INTEGER
                        || buildTypes[buildKeyCols[0]] == DataType.DATE);
            for (int p = 0; p < maxRes; p++) {
                int pr = partRows[p];
                long nextRows = cumRows + pr;
                long nextIdxBytes = nextRows == 0L ? 0L
                        : (isSingleInt ? Math.min(64L * 1024 * 1024, nextRows * 12L) : nextRows * 16L);
                if (pr == 0 || (cumDataBytes + partDataBytes[p] + nextIdxBytes <= residentBudgetBytes)) {
                    cumDataBytes += partDataBytes[p];
                    cumRows = nextRows;
                    rc++;
                } else {
                    break;
                }
            }

            // Step A: spill all non-resident partitions [rc .. GRACE_PARTS) in parallel across workers
            final int finalRc = rc;
            if (wbSize > 0) {
                if (ctx.threads() > 1 && wbSize > 1) {
                    List<Future<?>> fs = new ArrayList<>(wbSize);
                    for (int i = 0; i < wbSize; i++) {
                        final ColumnarBuffer[] pbs = workerPartBuffers.get(i);
                        fs.add(ctx.executor().submit(() -> {
                            for (int p = finalRc; p < GRACE_PARTS; p++) {
                                if (pbs[p] != null && pbs[p].rowCount > 0) {
                                    buildSpill.appendPartition(p, pbs[p]);
                                    pbs[p].clear();
                                }
                                pbs[p] = null;
                            }
                        }));
                    }
                    waitAll(fs);
                } else {
                    for (int i = 0; i < wbSize; i++) {
                        ColumnarBuffer[] pbs = workerPartBuffers.get(i);
                        for (int p = finalRc; p < GRACE_PARTS; p++) {
                            if (pbs[p] != null && pbs[p].rowCount > 0) {
                                buildSpill.appendPartition(p, pbs[p]);
                                pbs[p].clear();
                            }
                            pbs[p] = null;
                        }
                    }
                }
            }

            // Step B: merge resident partitions [0 .. rc) into ONE unified HashJoinTable
            List<ColumnarBuffer> resBufs = new ArrayList<>();
            for (int i = 0; i < wbSize; i++) {
                ColumnarBuffer[] pbs = workerPartBuffers.get(i);
                for (int p = 0; p < finalRc; p++) {
                    ColumnarBuffer pb = pbs[p];
                    if (pb != null && pb.rowCount > 0) {
                        resBufs.add(pb);
                    }
                    pbs[p] = null;
                }
            }
            workerPartBuffers.clear();
            if (!resBufs.isEmpty()) {
                ColumnarBuffer resMerged = mergeBuffersColumnByColumn(resBufs, ctx);
                resBufs.clear();
                this.residentTable = new HashJoinTable(
                        buildTypes, buildKeyCols, resMerged, false, ctx, true, false, null);
            } else {
                this.residentTable = null;
            }
            this.residentCount = finalRc;
            this.spilled = true;
            return;
        }
        ColumnarBuffer merged = mergeBuffersColumnByColumn(localBuffers, ctx);
        localBuffers.clear();
        this.hashTable = new HashJoinTable(buildTypes, buildKeyCols, merged, ctx.isBloomFilterEnabled(), ctx);
    }

    private ColumnarBuffer mergeBuffersColumnByColumn(List<ColumnarBuffer> bufs, ExecutionContext ctx) {
        if (bufs.isEmpty()) {
            return new ColumnarBuffer(buildTypes, 0);
        }
        if (bufs.size() == 1) {
            return bufs.get(0);
        }
        int k = bufs.size();
        int[] rowOffsets = new int[k + 1];
        for (int i = 0; i < k; i++) {
            rowOffsets[i + 1] = rowOffsets[i] + bufs.get(i).rowCount;
        }
        int totalRows = rowOffsets[k];
        int cols = buildTypes.length;
        ColumnarBuffer dst = ColumnarBuffer.emptyShell(buildTypes, totalRows);
        dst.rowCount = totalRows;
        boolean parallel = totalRows >= 16_384 && ctx.threads() > 1;

        // Merge column-by-column and release each source column immediately so peak heap stays
        // bounded to (bufs + 1 column) instead of (2x full table + throwaway string bytes).
        for (int c = 0; c < cols; c++) {
            final int col = c;
            switch (buildTypes[col]) {
                case INTEGER, DATE -> {
                    int[] d = new int[totalRows];
                    dst.intCols[col] = d;
                    runPerBuffer(k, parallel, ctx, i -> {
                        ColumnarBuffer src = bufs.get(i);
                        System.arraycopy(src.intCols[col], 0, d, rowOffsets[i], src.rowCount);
                        src.intCols[col] = null;
                    });
                }
                case BIGINT -> {
                    long[] d = new long[totalRows];
                    dst.longCols[col] = d;
                    runPerBuffer(k, parallel, ctx, i -> {
                        ColumnarBuffer src = bufs.get(i);
                        System.arraycopy(src.longCols[col], 0, d, rowOffsets[i], src.rowCount);
                        src.longCols[col] = null;
                    });
                }
                case DOUBLE -> {
                    double[] d = new double[totalRows];
                    dst.doubleCols[col] = d;
                    runPerBuffer(k, parallel, ctx, i -> {
                        ColumnarBuffer src = bufs.get(i);
                        System.arraycopy(src.doubleCols[col], 0, d, rowOffsets[i], src.rowCount);
                        src.doubleCols[col] = null;
                    });
                }
                case BOOLEAN -> {
                    byte[] d = new byte[totalRows];
                    dst.boolCols[col] = d;
                    runPerBuffer(k, parallel, ctx, i -> {
                        ColumnarBuffer src = bufs.get(i);
                        System.arraycopy(src.boolCols[col], 0, d, rowOffsets[i], src.rowCount);
                        src.boolCols[col] = null;
                    });
                }
                case VARCHAR -> {
                    int[] bo = new int[k + 1];
                    for (int i = 0; i < k; i++) {
                        bo[i + 1] = bo[i] + bufs.get(i).strBytesUsed[col];
                    }
                    byte[] db = new byte[Math.max(1, bo[k])];
                    int[] dso = new int[totalRows];
                    int[] dsl = new int[totalRows];
                    dst.strBytes[col] = db;
                    dst.strBytesUsed[col] = bo[k];
                    dst.strOffsets[col] = dso;
                    dst.strLengths[col] = dsl;
                    runPerBuffer(k, parallel, ctx, i -> {
                        ColumnarBuffer src = bufs.get(i);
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
                if (bufs.get(i).nullBits[col] != null) {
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
                    ColumnarBuffer src = bufs.get(i);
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
        return dst;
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
