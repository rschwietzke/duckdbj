package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.VectorConstants;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * External Hybrid Grace Hash Join operators for larger-than-memory build sides.
 *
 * <ol>
 *   <li>{@link HashJoinBuildSink} partitions the build side into {@value HashJoinBuildSink#GRACE_PARTS}
 *       on-disk partitions using specialized fast hashing ({@code mix32} / {@code mix64} /
 *       {@code mix64(packTwoInts)}) when build memory exceeds
 *       {@link ExecutionContext#operatorSpillThresholdBytes()}.</li>
 *   <li>{@link HybridProbePhaseSource} (Phase 1) loads as many build partitions {@code [0 .. residentCount)}
 *       as fit in RAM in parallel, probes them on-the-fly with zero disk I/O during the probe scan,
 *       and spills only probe rows targeting {@code [residentCount .. 63]}.</li>
 *   <li>{@link GraceJoinSource} (Phase 2) processes remaining spilled partitions in parallel using
 *       reusable {@link HashJoinProbeOperator.ProbeState} and zero-copy
 *       {@link SpillManager.PartitionedSpillFile#readPartitionAsChunks}.</li>
 * </ol>
 */
final class GraceHashJoin {
    private static final int PARTS = HashJoinBuildSink.GRACE_PARTS;
    private static final int FLUSH_ROWS = HashJoinBuildSink.GRACE_FLUSH_ROWS;

    private GraceHashJoin() {}

    static final class ProbeSpillSink implements PhysicalSink {
        private final SpillManager.PartitionedSpillFile buildSpill;
        private final DataType[] probeTypes;
        private final int[] probeKeyCols;
        private final boolean[] activePart = new boolean[PARTS];
        private final List<ColumnarBuffer[]> workerPartBuffers = new ArrayList<>();
        private SpillManager.PartitionedSpillFile probeSpill;

        ProbeSpillSink(SpillManager.PartitionedSpillFile buildSpill,
                       HashJoinTable residentTable, int residentCount,
                       DataType[] probeTypes, int[] probeKeyCols) {
            this.buildSpill = buildSpill;
            this.probeTypes = probeTypes;
            this.probeKeyCols = probeKeyCols;
            for (int p = 0; p < PARTS; p++) {
                activePart[p] = (p < residentCount)
                        ? (residentTable != null)
                        : buildSpill.hasPartitionData(p);
            }
        }

        private synchronized SpillManager.PartitionedSpillFile getOrCreateProbeSpill(ExecutionContext ctx) {
            if (probeSpill == null) {
                probeSpill = SpillManager.createPartitioned(PARTS, probeTypes, ctx, "duckdbj_spill_join_probe_");
            }
            return probeSpill;
        }

        SpillManager.PartitionedSpillFile probeSpillFile() {
            return probeSpill;
        }

        private final class LocalState implements LocalSinkState {
            final SpillManager.PartitionedSpillFile sf;
            final ColumnarBuffer[] partBuffers = new ColumnarBuffer[PARTS];
            int[] rowParts = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            int[] sortedIdx = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            final int[] partCounts = new int[PARTS];
            final int[] partOffsets = new int[PARTS];
            final int[] writePos = new int[PARTS];

            LocalState(SpillManager.PartitionedSpillFile sf) {
                this.sf = sf;
            }

            @Override
            public void sink(DataChunk chunk) {
                int n = chunk.size();
                if (n == 0) return;
                if (rowParts.length < n) {
                    rowParts = new int[Math.max(n, rowParts.length * 2)];
                    sortedIdx = new int[rowParts.length];
                }
                if (!HashJoinBuildSink.computeChunkPartitions(
                        chunk, n, probeKeyCols, probeTypes, activePart, rowParts, partCounts)) {
                    return;
                }
                SelectionVector sel = chunk.sel;
                int[] idx = sel != null ? sel.indices : null;
                int pos = 0;
                for (int p = 0; p < PARTS; p++) {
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
                for (int p = 0; p < PARTS; p++) {
                    int cnt = partCounts[p];
                    if (cnt == 0) continue;
                    ColumnarBuffer pb = partBuffers[p];
                    if (pb == null) {
                        pb = new ColumnarBuffer(probeTypes, FLUSH_ROWS, false);
                        partBuffers[p] = pb;
                    }
                    pb.appendRows(chunk, sortedIdx, partOffsets[p], cnt);
                    if (pb.rowCount >= FLUSH_ROWS) {
                        sf.appendPartition(p, pb);
                        pb.clear();
                    }
                }
            }
        }

        @Override
        public LocalSinkState createLocalState(ExecutionContext ctx) {
            return new LocalState(getOrCreateProbeSpill(ctx));
        }

        @Override
        public synchronized void combine(LocalSinkState local) {
            workerPartBuffers.add(((LocalState) local).partBuffers);
        }

        @Override
        public void finalizeSink(ExecutionContext ctx) {
            SpillManager.PartitionedSpillFile sf = probeSpill;
            int wbSize = workerPartBuffers.size();
            if (sf != null && wbSize > 0) {
                if (ctx.threads() > 1 && wbSize > 1) {
                    List<Future<?>> fs = new ArrayList<>(wbSize);
                    for (int i = 0; i < wbSize; i++) {
                        final ColumnarBuffer[] pbs = workerPartBuffers.get(i);
                        fs.add(ctx.executor().submit(() -> {
                            for (int p = 0; p < PARTS; p++) {
                                if (pbs[p] != null && pbs[p].rowCount > 0) {
                                    sf.appendPartition(p, pbs[p]);
                                    pbs[p].clear();
                                }
                                pbs[p] = null;
                            }
                        }));
                    }
                    HashJoinBuildSink.waitAll(fs);
                } else {
                    for (int i = 0; i < wbSize; i++) {
                        ColumnarBuffer[] pbs = workerPartBuffers.get(i);
                        for (int p = 0; p < PARTS; p++) {
                            if (pbs[p] != null && pbs[p].rowCount > 0) {
                                sf.appendPartition(p, pbs[p]);
                                pbs[p].clear();
                            }
                            pbs[p] = null;
                        }
                    }
                }
            }
            workerPartBuffers.clear();
        }

        @Override
        public synchronized void closeOnAbort() {
            workerPartBuffers.clear();
            SpillManager.PartitionedSpillFile sf = probeSpill;
            if (sf != null) {
                probeSpill = null;
                sf.close();
            }
        }
    }

    static final class HybridProbePhaseSource implements PhysicalSource {
        private final PhysicalSource probeSource;
        private final List<PhysicalOperator> probeOps;
        private final SpillManager.PartitionedSpillFile buildSpill;
        private SpillManager.PartitionedSpillFile probeSpill;
        private final DataType[] buildTypes;
        private final int[] buildKeyCols;
        private final DataType[] probeTypes;
        private final int[] probeKeyCols;
        private final DataType[] outputTypes;
        private final BoundExpr residualFilter;
        private final ExecutionContext ctx;

        private final int residentCount;
        private final boolean[] activePart = new boolean[PARTS];
        private final boolean allPartsActive;
        private HashJoinTable residentTable;
        private final List<LocalProbeState> workerStates = new ArrayList<>();
        private final AtomicBoolean closed = new AtomicBoolean(false);
        private volatile boolean transferredToPhase2 = false;

        HybridProbePhaseSource(PhysicalSource probeSource, List<PhysicalOperator> probeOps,
                               SpillManager.PartitionedSpillFile buildSpill,
                               HashJoinTable residentTable, int residentCount,
                               DataType[] buildTypes, int[] buildKeyCols,
                               DataType[] probeTypes, int[] probeKeyCols,
                               DataType[] outputTypes, BoundExpr residualFilter,
                               ExecutionContext ctx) {
            this.probeSource = probeSource;
            this.probeOps = probeOps;
            this.buildSpill = buildSpill;
            this.buildTypes = buildTypes;
            this.buildKeyCols = buildKeyCols;
            this.probeTypes = probeTypes;
            this.probeKeyCols = probeKeyCols;
            this.outputTypes = outputTypes;
            this.residualFilter = residualFilter;
            this.ctx = ctx;
            this.residentCount = residentCount;
            this.residentTable = residentTable;

            boolean allAct = true;
            for (int p = 0; p < PARTS; p++) {
                boolean act = (p < residentCount)
                        ? (residentTable != null)
                        : buildSpill.hasPartitionData(p);
                activePart[p] = act;
                if (!act) allAct = false;
            }
            this.allPartsActive = allAct;
        }

        private synchronized SpillManager.PartitionedSpillFile getOrCreateProbeSpill() {
            if (probeSpill == null) {
                probeSpill = SpillManager.createPartitioned(PARTS, probeTypes, ctx, "duckdbj_spill_join_probe_");
            }
            return probeSpill;
        }

        private final class LocalProbeState {
            final Object probeSrcState;
            final PhysicalOperator.LocalState[] probeOpStates;
            final ColumnarBuffer[] partBuffers = new ColumnarBuffer[PARTS];
            int[] rowParts = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            int[] sortedIdx = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            int[] spillRows = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            int[] spillParts = new int[VectorConstants.STANDARD_VECTOR_SIZE];
            SelectionVector resSel = new SelectionVector(VectorConstants.STANDARD_VECTOR_SIZE);
            final int[] partCounts = new int[PARTS];
            final int[] partOffsets = new int[PARTS];
            final int[] writePos = new int[PARTS];
            final HashJoinProbeOperator.ProbeState residentProbeState;

            LocalProbeState(Object probeSrcState, PhysicalOperator.LocalState[] probeOpStates,
                            HashJoinProbeOperator.ProbeState residentProbeState) {
                this.probeSrcState = probeSrcState;
                this.probeOpStates = probeOpStates;
                this.residentProbeState = residentProbeState;
            }
        }

        @Override
        public int morselCount() {
            return probeSource.morselCount();
        }

        @Override
        public Object createLocalState(ExecutionContext ctx) {
            Object srcSt = probeSource.createLocalState(ctx);
            int opCount = probeOps.size();
            PhysicalOperator.LocalState[] opStates = new PhysicalOperator.LocalState[opCount];
            for (int i = 0; i < opCount; i++) {
                opStates[i] = probeOps.get(i).createLocalState(ctx);
            }
            HashJoinProbeOperator probeOp = new HashJoinProbeOperator(
                    (HashJoinTable) null, probeKeyCols, outputTypes, residualFilter, buildTypes.length);
            LocalProbeState lps = new LocalProbeState(srcSt, opStates, probeOp.createReusableProbeState(ctx));
            synchronized (workerStates) {
                workerStates.add(lps);
            }
            return lps;
        }

        @Override
        public void scanMorsel(int morselId, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
            LocalProbeState st = (LocalProbeState) localState;
            int opCount = probeOps.size();
            PhysicalOperator.Consumer chain = (DataChunk chunk) -> {
                if (chunk.size() > 0) {
                    handleProbeChunk(chunk, st, next);
                }
            };
            for (int i = opCount - 1; i >= 0; i--) {
                final PhysicalOperator.LocalState op = st.probeOpStates[i];
                final PhysicalOperator.Consumer downstream = chain;
                chain = (DataChunk chunk) -> {
                    if (chunk.size() > 0) {
                        op.execute(chunk, downstream);
                    }
                };
            }
            probeSource.scanMorsel(morselId, st.probeSrcState, ctx, chain);
            for (int i = 0; i < opCount; i++) {
                PhysicalOperator.Consumer finishNext = (DataChunk chunk) -> {
                    if (chunk.size() > 0) {
                        handleProbeChunk(chunk, st, next);
                    }
                };
                for (int j = opCount - 1; j > i; j--) {
                    final PhysicalOperator.LocalState opj = st.probeOpStates[j];
                    final PhysicalOperator.Consumer downstream = finishNext;
                    finishNext = (DataChunk chunk) -> {
                        if (chunk.size() > 0) {
                            opj.execute(chunk, downstream);
                        }
                    };
                }
                st.probeOpStates[i].finish(finishNext);
            }
        }

        private void handleProbeChunk(DataChunk chunk, LocalProbeState st, PhysicalOperator.Consumer next) {
            int n = chunk.size();
            if (n == 0) return;
            if (st.rowParts.length < n) {
                int cap = Math.max(n, st.rowParts.length * 2);
                st.rowParts = new int[cap];
                st.sortedIdx = new int[cap];
                st.spillRows = new int[cap];
                st.spillParts = new int[cap];
                st.resSel = new SelectionVector(cap);
            }
            HashJoinTable resHt = this.residentTable;
            int rc = this.residentCount;
            SelectionVector sel = chunk.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] resIdx = st.resSel.indices;
            int[] sRows = st.spillRows;
            int[] sParts = st.spillParts;
            int[] pc = st.partCounts;
            int resCnt = 0;
            int spillCnt = 0;

            if (idx == null && allPartsActive && probeKeyCols.length == 1
                    && (probeTypes[probeKeyCols[0]] == DataType.INTEGER
                        || probeTypes[probeKeyCols[0]] == DataType.DATE)
                    && chunk.vectors[probeKeyCols[0]].validity.allValid) {
                java.util.Arrays.fill(pc, rc, PARTS, 0);
                int[] kd = ((com.duckdbj.vector.IntColumnVector) chunk.vectors[probeKeyCols[0]]).data;
                int prevK = kd[0];
                int prevP = HashJoinTable.mix32(prevK) >>> HashJoinBuildSink.GRACE_SHIFT;
                if (prevP < rc) {
                    resIdx[resCnt++] = 0;
                } else {
                    sRows[spillCnt] = 0;
                    sParts[spillCnt] = prevP;
                    pc[prevP]++;
                    spillCnt++;
                }
                for (int i = 1; i < n; i++) {
                    int k = kd[i];
                    int p;
                    if (k == prevK) {
                        p = prevP;
                    } else {
                        prevK = k;
                        prevP = HashJoinTable.mix32(k) >>> HashJoinBuildSink.GRACE_SHIFT;
                        p = prevP;
                    }
                    if (p < rc) {
                        resIdx[resCnt++] = i;
                    } else {
                        sRows[spillCnt] = i;
                        sParts[spillCnt] = p;
                        pc[p]++;
                        spillCnt++;
                    }
                }
            } else {
                if (!HashJoinBuildSink.computeChunkPartitions(
                        chunk, n, probeKeyCols, probeTypes, allPartsActive ? null : activePart, st.rowParts, pc)) {
                    return;
                }
                int[] rp = st.rowParts;
                for (int i = 0; i < n; i++) {
                    int p = rp[i];
                    if (p < 0) continue;
                    int r = idx != null ? idx[i] : i;
                    if (p < rc) {
                        resIdx[resCnt++] = r;
                    } else {
                        sRows[spillCnt] = r;
                        sParts[spillCnt] = p;
                        spillCnt++;
                    }
                }
            }

            // Direct 1-call resident probe against the unified residentTable (zero buffering/copying!)
            if (resCnt > 0 && resHt != null) {
                st.residentProbeState.resetTable(resHt);
                if (idx == null && resCnt == n) {
                    st.residentProbeState.execute(chunk, next);
                } else {
                    st.resSel.size = resCnt;
                    DataChunk resChunk = new DataChunk(chunk.vectors);
                    resChunk.count = chunk.count;
                    resChunk.sel = st.resSel;
                    st.residentProbeState.execute(resChunk, next);
                }
                st.residentProbeState.resetTable(null);
            }

            // Scatter & spill ONLY non-resident rows [rc .. PARTS)
            if (spillCnt > 0) {
                int[] wp = st.writePos;
                int[] sIdx = st.sortedIdx;
                int pos = 0;
                for (int p = rc; p < PARTS; p++) {
                    st.partOffsets[p] = pos;
                    wp[p] = pos;
                    pos += pc[p];
                }
                int prevP = sParts[0];
                int curPos = wp[prevP];
                sIdx[curPos++] = sRows[0];
                for (int j = 1; j < spillCnt; j++) {
                    int p = sParts[j];
                    if (p == prevP) {
                        sIdx[curPos++] = sRows[j];
                    } else {
                        wp[prevP] = curPos;
                        prevP = p;
                        curPos = wp[p];
                        sIdx[curPos++] = sRows[j];
                    }
                }
                wp[prevP] = curPos;

                for (int p = rc; p < PARTS; p++) {
                    int cnt = pc[p];
                    if (cnt == 0) continue;
                    ColumnarBuffer pb = st.partBuffers[p];
                    if (pb == null) {
                        pb = new ColumnarBuffer(probeTypes, FLUSH_ROWS, false);
                        st.partBuffers[p] = pb;
                    }
                    pb.appendRows(chunk, sIdx, st.partOffsets[p], cnt);
                    if (pb.rowCount >= FLUSH_ROWS) {
                        getOrCreateProbeSpill().appendPartition(p, pb);
                        pb.clear();
                    }
                }
            }
        }

        @Override
        public PhysicalSource nextPhase() {
            // Free unified resident hash table immediately before Phase 2 starts
            this.residentTable = null;

            List<LocalProbeState> states;
            synchronized (workerStates) {
                states = new ArrayList<>(workerStates);
                workerStates.clear();
            }
            if (residentCount < PARTS && !states.isEmpty()) {
                boolean anyRemaining = false;
                for (int i = 0; i < states.size() && !anyRemaining; i++) {
                    ColumnarBuffer[] pbs = states.get(i).partBuffers;
                    for (int p = residentCount; p < PARTS; p++) {
                        if (pbs[p] != null && pbs[p].rowCount > 0) {
                            anyRemaining = true;
                            break;
                        }
                    }
                }
                if (anyRemaining) {
                    final SpillManager.PartitionedSpillFile sf = getOrCreateProbeSpill();
                    if (ctx.threads() > 1 && states.size() > 1) {
                        List<Future<?>> fs = new ArrayList<>(states.size());
                        for (int i = 0; i < states.size(); i++) {
                            final ColumnarBuffer[] pbs = states.get(i).partBuffers;
                            fs.add(ctx.executor().submit(() -> {
                                for (int p = residentCount; p < PARTS; p++) {
                                    if (pbs[p] != null && pbs[p].rowCount > 0) {
                                        sf.appendPartition(p, pbs[p]);
                                        pbs[p].clear();
                                    }
                                    pbs[p] = null;
                                }
                            }));
                        }
                        HashJoinBuildSink.waitAll(fs);
                    } else {
                        for (int i = 0; i < states.size(); i++) {
                            ColumnarBuffer[] pbs = states.get(i).partBuffers;
                            for (int p = residentCount; p < PARTS; p++) {
                                if (pbs[p] != null && pbs[p].rowCount > 0) {
                                    sf.appendPartition(p, pbs[p]);
                                    pbs[p].clear();
                                }
                                pbs[p] = null;
                            }
                        }
                    }
                }
            }

            if (residentCount >= PARTS || probeSpill == null) {
                return null;
            }
            this.transferredToPhase2 = true;
            return new GraceJoinSource(buildSpill, probeSpill, residentCount, null, 0,
                    buildTypes, buildKeyCols, probeTypes, probeKeyCols, outputTypes, residualFilter);
        }

        @Override
        public void close() {
            if (closed.compareAndSet(false, true)) {
                try {
                    probeSource.close();
                } catch (Throwable ignored) {}
                this.residentTable = null;
                synchronized (workerStates) {
                    workerStates.clear();
                }
                if (!transferredToPhase2) {
                    try {
                        if (probeSpill != null) probeSpill.close();
                    } finally {
                        buildSpill.close();
                    }
                }
            }
        }
    }

    static final class GraceJoinSource implements PhysicalSource {
        private final SpillManager.PartitionedSpillFile buildSpill;
        private final SpillManager.PartitionedSpillFile probeSpill;
        private final int startPart;
        private volatile HashJoinTable residentTable;
        private final int residentCount;
        private final DataType[] buildTypes;
        private final int[] buildKeyCols;
        private final DataType[] probeTypes;
        private final int[] probeKeyCols;
        private final DataType[] outputTypes;
        private final BoundExpr residualFilter;
        private final AtomicBoolean closed = new AtomicBoolean(false);

        GraceJoinSource(SpillManager.PartitionedSpillFile buildSpill,
                        SpillManager.PartitionedSpillFile probeSpill,
                        int startPart,
                        HashJoinTable residentTable,
                        int residentCount,
                        DataType[] buildTypes, int[] buildKeyCols,
                        DataType[] probeTypes, int[] probeKeyCols,
                        DataType[] outputTypes, BoundExpr residualFilter) {
            this.buildSpill = buildSpill;
            this.probeSpill = probeSpill;
            this.startPart = startPart;
            this.residentTable = residentTable;
            this.residentCount = residentCount;
            this.buildTypes = buildTypes;
            this.buildKeyCols = buildKeyCols;
            this.probeTypes = probeTypes;
            this.probeKeyCols = probeKeyCols;
            this.outputTypes = outputTypes;
            this.residualFilter = residualFilter;
        }

        private final class LocalOutState {
            final DataChunk probeChunk = DataChunk.allocate(probeTypes, VectorConstants.STANDARD_VECTOR_SIZE);
            final ByteBuffer[] readBufHolder = new ByteBuffer[1];
            final ColumnarBuffer reusableBuild = new ColumnarBuffer(buildTypes, VectorConstants.STANDARD_VECTOR_SIZE, false);
            long[] reusableOpenIntTable;
            final HashJoinProbeOperator.ProbeState probeState;

            LocalOutState(HashJoinProbeOperator.ProbeState probeState) {
                this.probeState = probeState;
            }
        }

        @Override
        public int morselCount() {
            return Math.max(0, PARTS - startPart);
        }

        @Override
        public Object createLocalState(ExecutionContext ctx) {
            HashJoinProbeOperator probeOp = new HashJoinProbeOperator(
                    (HashJoinTable) null, probeKeyCols, outputTypes, residualFilter, buildTypes.length);
            return new LocalOutState(probeOp.createReusableProbeState(ctx));
        }

        @Override
        public void scanMorsel(int idx, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
            int p = startPart + idx;
            if (probeSpill == null || !probeSpill.hasPartitionData(p)) {
                return;
            }
            LocalOutState st = (LocalOutState) localState;
            HashJoinTable partHt;
            boolean usedSpilled = false;
            HashJoinTable res = this.residentTable;
            if (res != null && p < residentCount) {
                partHt = res;
            } else {
                if (!buildSpill.hasPartitionData(p)) {
                    return;
                }
                usedSpilled = true;
                ColumnarBuffer partBuild = st.reusableBuild;
                partBuild.clear();
                buildSpill.readPartitionInto(p, partBuild, st.readBufHolder);
                if (partBuild.rowCount == 0) {
                    return;
                }
                // Pass ctx=null inside PipelineExecutor workers to avoid nested pool deadlock;
                // allowDirectInt=false, buildPayloadDicts=false, reuse worker openIntTable array.
                partHt = new HashJoinTable(
                        buildTypes, buildKeyCols, partBuild, false, null, false, false, st.reusableOpenIntTable);
                if (partHt.openIntTable != null) {
                    st.reusableOpenIntTable = partHt.openIntTable;
                }
            }
            st.probeState.resetTable(partHt);
            probeSpill.readPartitionAsChunks(p, st.probeChunk, st.readBufHolder,
                    chunk -> st.probeState.execute(chunk, next));
            st.probeState.finish(next);
            st.probeState.resetTable(null);
            if (usedSpilled) {
                st.reusableBuild.clear();
            }
        }

        @Override
        public void close() {
            if (closed.compareAndSet(false, true)) {
                this.residentTable = null;
                try {
                    if (probeSpill != null) probeSpill.close();
                } finally {
                    buildSpill.close();
                }
            }
        }
    }
}
