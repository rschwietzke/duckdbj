package com.duckdbj.exec;

import com.duckdbj.vector.DataChunk;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Push-based morsel-driven pipeline executor.
 * Workers steal morsels via AtomicInteger, push 2048-row DataChunks through the operator chain,
 * accumulate into thread-local sink states, and combine into the global sink state.
 */
public final class PipelineExecutor {
    private PipelineExecutor() {}

    public static void execute(PhysicalSource source, List<PhysicalOperator> operators,
                               PhysicalSink sink, ExecutionContext ctx) {
        PhysicalSource cur = source;
        List<PhysicalOperator> curOps = operators;
        try {
            while (cur != null) {
                int morsels = cur.morselCount();
                int numThreads = Math.min(ctx.threads(), Math.max(1, morsels));

                if (morsels > 0) {
                    if (numThreads <= 1) {
                        runWorker(cur, curOps, sink, ctx, new AtomicInteger(0), morsels);
                    } else {
                        AtomicInteger nextMorsel = new AtomicInteger(0);
                        List<Future<?>> futures = new ArrayList<>(numThreads);
                        final PhysicalSource activeSrc = cur;
                        final List<PhysicalOperator> activeOps = curOps;
                        for (int t = 0; t < numThreads; t++) {
                            futures.add(ctx.executor().submit(() -> runWorker(activeSrc, activeOps, sink, ctx, nextMorsel, morsels)));
                        }
                        try {
                            for (Future<?> f : futures) {
                                f.get();
                            }
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                            throw new RuntimeException("Pipeline execution interrupted", e);
                        } catch (ExecutionException e) {
                            Throwable c = e.getCause();
                            if (c instanceof RuntimeException re) throw re;
                            throw new RuntimeException("Pipeline execution failed", c);
                        }
                    }
                }
                PhysicalSource next = cur.nextPhase();
                PhysicalSource finished = cur;
                cur = next;
                finished.close();
            }
            sink.finalizeSink(ctx);
        } catch (Throwable t) {
            try {
                sink.closeOnAbort();
            } catch (Throwable ignored) {}
            throw t;
        } finally {
            if (cur != null) {
                try {
                    cur.close();
                } catch (Throwable ignored) {}
            }
        }
    }

    private static void runWorker(PhysicalSource source, List<PhysicalOperator> operators,
                                  PhysicalSink sink, ExecutionContext ctx,
                                  AtomicInteger nextMorsel, int morselCount) {
        Object srcState = source.createLocalState(ctx);
        int opCount = operators.size();
        PhysicalOperator.LocalState[] opStates = new PhysicalOperator.LocalState[opCount];
        for (int i = 0; i < opCount; i++) {
            opStates[i] = operators.get(i).createLocalState(ctx);
        }
        PhysicalSink.LocalSinkState sinkState = sink.createLocalState(ctx);

        // Build push chain from sink backwards
        PhysicalOperator.Consumer chain = sinkState::sink;
        for (int i = opCount - 1; i >= 0; i--) {
            final PhysicalOperator.LocalState op = opStates[i];
            final PhysicalOperator.Consumer next = chain;
            chain = (DataChunk chunk) -> {
                if (chunk.size() > 0) {
                    op.execute(chunk, next);
                }
            };
        }

        int m;
        while ((m = nextMorsel.getAndIncrement()) < morselCount) {
            source.scanMorsel(m, srcState, ctx, chain);
        }
        source.finishLocalState(srcState, ctx, chain);

        // Flush any buffered operator states in forward order
        for (int i = 0; i < opCount; i++) {
            PhysicalOperator.Consumer next = sinkState::sink;
            for (int j = opCount - 1; j > i; j--) {
                final PhysicalOperator.LocalState opj = opStates[j];
                final PhysicalOperator.Consumer nxt = next;
                next = (DataChunk chunk) -> {
                    if (chunk.size() > 0) {
                        opj.execute(chunk, nxt);
                    }
                };
            }
            opStates[i].finish(next);
        }

        sink.combine(sinkState);
    }
}
