package com.duckdbj.exec;

import com.duckdbj.plan.LogicalPlan;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.VectorConstants;
import java.util.ArrayList;
import java.util.List;

/**
 * Compiles an optimized LogicalPlan into push-based pipelines and executes them.
 */
public final class PhysicalPlanner {
    private PhysicalPlanner() {}

    public static ColumnarBuffer execute(LogicalPlan plan, ExecutionContext ctx) {
        // Check if top-level has Sort/TopN/Limit
        if (plan instanceof LogicalPlan.TopN topN) {
            ColumnarBuffer input = execute(topN.input(), ctx);
            return TopNSink.topN(input, topN.keys(), topN.limit(), topN.offset());
        }
        if (plan instanceof LogicalPlan.Sort sort) {
            ColumnarBuffer input = execute(sort.input(), ctx);
            return SortSink.sort(input, sort.keys(), -1, 0);
        }
        if (plan instanceof LogicalPlan.Limit lim) {
            ColumnarBuffer input = execute(lim.input(), ctx);
            return SortSink.limit(input, lim.limit(), lim.offset());
        }

        // Build and execute push pipeline for streaming subtree
        PipelineChain chain = buildPipeline(plan, ctx);
        ColumnarBuffer[] holder = new ColumnarBuffer[1];
        PhysicalSink sink = BufferSink.create(plan.outputTypes(), holder);
        PipelineExecutor.execute(chain.source, chain.operators, sink, ctx);
        return holder[0];
    }

    private record PipelineChain(PhysicalSource source, List<PhysicalOperator> operators) {}

    private static PipelineChain buildPipeline(LogicalPlan plan, ExecutionContext ctx) {
        return switch (plan) {
            case LogicalPlan.SingleRow sr -> new PipelineChain(new SingleRowSource(), new ArrayList<>());
            case LogicalPlan.Scan s -> new PipelineChain(
                    new TableScanSource(s.table(), s.projectedCols(), s.outputTypes(), s.filters()),
                    new ArrayList<>());
            case LogicalPlan.Filter f -> {
                PipelineChain child = buildPipeline(f.input(), ctx);
                child.operators.add(new FilterOperator(f.predicate()));
                yield child;
            }
            case LogicalPlan.Project p -> {
                PipelineChain child = buildPipeline(p.input(), ctx);
                child.operators.add(new ProjectOperator(p.exprs(), p.outputTypes()));
                yield child;
            }
            case LogicalPlan.HashJoin j -> {
                // 1. Execute BUILD side pipeline to completion first
                PipelineChain buildChain = buildPipeline(j.build(), ctx);
                HashJoinBuildSink buildSink = new HashJoinBuildSink(j.build().outputTypes(), j.buildKeyCols());
                PipelineExecutor.execute(buildChain.source, buildChain.operators, buildSink, ctx);

                // 2. Attach probe operator onto PROBE pipeline
                PipelineChain probeChain = buildPipeline(j.probe(), ctx);
                probeChain.operators.add(new HashJoinProbeOperator(
                        buildSink, j.probeKeyCols(), j.outputTypes(), j.residualFilter(), j.build().outputTypes().length));
                yield probeChain;
            }
            case LogicalPlan.Aggregate a -> {
                // Execute input pipeline into HashAggregateSink
                PipelineChain child = buildPipeline(a.input(), ctx);
                HashAggregateSink aggSink = new HashAggregateSink(
                        a.input().outputTypes(), a.groupKeyCols(), a.aggs(), a.outputTypes());
                PipelineExecutor.execute(child.source, child.operators, aggSink, ctx);

                // Return a single-threaded source wrapping the materialized aggregate output buffer
                ColumnarBuffer buf = aggSink.outputBuffer();
                PhysicalSource bufSource = new BufferSource(buf);
                yield new PipelineChain(bufSource, new ArrayList<>());
            }
            case LogicalPlan.Sort s -> {
                ColumnarBuffer sorted = execute(s, ctx);
                yield new PipelineChain(new BufferSource(sorted), new ArrayList<>());
            }
            case LogicalPlan.TopN t -> {
                ColumnarBuffer top = execute(t, ctx);
                yield new PipelineChain(new BufferSource(top), new ArrayList<>());
            }
            case LogicalPlan.Limit l -> {
                ColumnarBuffer lim = execute(l, ctx);
                yield new PipelineChain(new BufferSource(lim), new ArrayList<>());
            }
        };
    }

    private static final class BufferSource implements PhysicalSource {
        private final ColumnarBuffer buf;
        private final int morsels;
        private static final int MORSEL_ROWS = VectorConstants.ROW_GROUP_SIZE;

        BufferSource(ColumnarBuffer buf) {
            this.buf = buf;
            this.morsels = buf.rowCount == 0 ? 0 : (buf.rowCount + MORSEL_ROWS - 1) / MORSEL_ROWS;
        }

        @Override
        public int morselCount() {
            return morsels;
        }

        @Override
        public Object createLocalState(ExecutionContext ctx) {
            return DataChunk.allocate(buf.types, VectorConstants.STANDARD_VECTOR_SIZE);
        }

        @Override
        public void scanMorsel(int morselId, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
            DataChunk chunk = (DataChunk) localState;
            int start = morselId * MORSEL_ROWS;
            int end = Math.min(buf.rowCount, start + MORSEL_ROWS);
            for (int off = start; off < end; off += VectorConstants.STANDARD_VECTOR_SIZE) {
                int len = Math.min(VectorConstants.STANDARD_VECTOR_SIZE, end - off);
                chunk.reset();
                chunk.count = len;
                for (int c = 0; c < buf.types.length; c++) {
                    switch (buf.types[c]) {
                        case INTEGER, DATE -> System.arraycopy(buf.intCols[c], off,
                                ((com.duckdbj.vector.IntColumnVector) chunk.vectors[c]).data, 0, len);
                        case BIGINT -> System.arraycopy(buf.longCols[c], off,
                                ((com.duckdbj.vector.LongColumnVector) chunk.vectors[c]).data, 0, len);
                        case DOUBLE -> System.arraycopy(buf.doubleCols[c], off,
                                ((com.duckdbj.vector.DoubleColumnVector) chunk.vectors[c]).data, 0, len);
                        case BOOLEAN -> System.arraycopy(buf.boolCols[c], off,
                                ((com.duckdbj.vector.BooleanColumnVector) chunk.vectors[c]).data, 0, len);
                        case VARCHAR -> {
                            com.duckdbj.vector.StringColumnVector sv = (com.duckdbj.vector.StringColumnVector) chunk.vectors[c];
                            for (int i = 0; i < len; i++) {
                                if (!buf.isValid(c, off + i)) sv.validity.setNull(i, sv.capacity);
                                else sv.setString(i, buf.strBytes[c], buf.strOffsets[c][off + i], buf.strLengths[c][off + i]);
                            }
                        }
                    }
                    if (buf.nullBits[c] != null) {
                        for (int i = 0; i < len; i++) {
                            if (!buf.isValid(c, off + i)) {
                                chunk.vectors[c].validity.setNull(i, chunk.vectors[c].capacity);
                            }
                        }
                    }
                }
                next.accept(chunk);
            }
        }
    }

    private static final class SingleRowSource implements PhysicalSource {
        @Override public int morselCount() { return 1; }
        @Override public Object createLocalState(ExecutionContext ctx) { return null; }
        @Override public void scanMorsel(int morselId, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
            DataChunk chunk = new DataChunk(new com.duckdbj.vector.ColumnVector[0]);
            chunk.count = 1;
            next.accept(chunk);
        }
    }
}
