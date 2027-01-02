package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.VectorConstants;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * External Grace Hash Join operators for larger-than-memory build sides.
 *
 * <ol>
 *   <li>{@link HashJoinBuildSink} partitions the build side into {@value HashJoinBuildSink#GRACE_PARTS}
 *       on-disk partitions when build memory exceeds {@link ExecutionContext#operatorSpillThresholdBytes()}.</li>
 *   <li>{@link ProbeSpillSink} partitions the probe side using the exact same hash function,
 *       skipping partitions with no build rows.</li>
 *   <li>{@link GraceJoinSource} processes partitions one-by-one in parallel, building a compact
 *       per-partition {@link HashJoinTable} (with {@code ctx = null} to avoid nested pool deadlock),
 *       streaming matching probe blocks through {@link HashJoinProbeOperator}, and freeing partition
 *       RAM immediately before moving to the next partition.</li>
 * </ol>
 */
final class GraceHashJoin {
    private static final int PARTS = HashJoinBuildSink.GRACE_PARTS;
    private static final int SHIFT = HashJoinBuildSink.GRACE_SHIFT;
    private static final int FLUSH_ROWS = 1024;

    private GraceHashJoin() {}

    static final class ProbeSpillSink implements PhysicalSink {
        private final SpillManager.PartitionedSpillFile buildSpill;
        private final DataType[] probeTypes;
        private final int[] probeKeyCols;
        private final boolean[] activePart = new boolean[PARTS];
        private final List<ColumnarBuffer[]> workerPartBuffers = new ArrayList<>();
        private SpillManager.PartitionedSpillFile probeSpill;

        ProbeSpillSink(SpillManager.PartitionedSpillFile buildSpill, DataType[] probeTypes, int[] probeKeyCols) {
            this.buildSpill = buildSpill;
            this.probeTypes = probeTypes;
            this.probeKeyCols = probeKeyCols;
            for (int p = 0; p < PARTS; p++) {
                activePart[p] = buildSpill.hasPartitionData(p);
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
                Arrays.fill(partCounts, 0);
                SelectionVector sel = chunk.sel;
                int[] idx = sel != null ? sel.indices : null;
                boolean any = false;
                for (int i = 0; i < n; i++) {
                    int r = idx != null ? idx[i] : i;
                    if (HashJoinBuildSink.anyKeyNull(chunk, r, probeKeyCols)) {
                        rowParts[i] = -1;
                        continue;
                    }
                    int p = ((int) HashJoinBuildSink.hashJoinRow(chunk, r, probeKeyCols, probeTypes)) >>> SHIFT;
                    if (!activePart[p]) {
                        rowParts[i] = -1;
                        continue;
                    }
                    rowParts[i] = p;
                    partCounts[p]++;
                    any = true;
                }
                if (!any) return;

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
            if (sf != null) {
                for (int i = 0; i < workerPartBuffers.size(); i++) {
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

    static final class GraceJoinSource implements PhysicalSource {
        private final SpillManager.PartitionedSpillFile buildSpill;
        private final SpillManager.PartitionedSpillFile probeSpill;
        private final DataType[] buildTypes;
        private final int[] buildKeyCols;
        private final DataType[] probeTypes;
        private final int[] probeKeyCols;
        private final DataType[] outputTypes;
        private final BoundExpr residualFilter;
        private final AtomicBoolean closed = new AtomicBoolean(false);

        GraceJoinSource(SpillManager.PartitionedSpillFile buildSpill,
                        SpillManager.PartitionedSpillFile probeSpill,
                        DataType[] buildTypes, int[] buildKeyCols,
                        DataType[] probeTypes, int[] probeKeyCols,
                        DataType[] outputTypes, BoundExpr residualFilter) {
            this.buildSpill = buildSpill;
            this.probeSpill = probeSpill;
            this.buildTypes = buildTypes;
            this.buildKeyCols = buildKeyCols;
            this.probeTypes = probeTypes;
            this.probeKeyCols = probeKeyCols;
            this.outputTypes = outputTypes;
            this.residualFilter = residualFilter;
        }

        private final class LocalOutState {
            final DataChunk probeChunk = DataChunk.allocate(probeTypes, VectorConstants.STANDARD_VECTOR_SIZE);
        }

        @Override
        public int morselCount() {
            return PARTS;
        }

        @Override
        public Object createLocalState(ExecutionContext ctx) {
            return new LocalOutState();
        }

        @Override
        public void scanMorsel(int p, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
            if (probeSpill == null || !buildSpill.hasPartitionData(p) || !probeSpill.hasPartitionData(p)) {
                return;
            }
            LocalOutState st = (LocalOutState) localState;
            ColumnarBuffer partBuild = new ColumnarBuffer(buildTypes, 1024);
            buildSpill.readPartition(p, partBuild::appendFrom);
            if (partBuild.rowCount == 0) {
                return;
            }
            // Pass ctx=null inside PipelineExecutor workers to avoid nested pool deadlock
            HashJoinTable partHt = new HashJoinTable(buildTypes, buildKeyCols, partBuild, false, null);
            HashJoinProbeOperator probeOp = new HashJoinProbeOperator(
                    partHt, probeKeyCols, outputTypes, residualFilter, buildTypes.length);
            PhysicalOperator.LocalState probeState = probeOp.createLocalState(ctx);
            probeSpill.readPartition(p, blk -> blk.emitToConsumer(chunk -> probeState.execute(chunk, next), st.probeChunk));
            probeState.finish(next);
        }

        @Override
        public void close() {
            if (closed.compareAndSet(false, true)) {
                try {
                    if (probeSpill != null) probeSpill.close();
                } finally {
                    buildSpill.close();
                }
            }
        }
    }
}
