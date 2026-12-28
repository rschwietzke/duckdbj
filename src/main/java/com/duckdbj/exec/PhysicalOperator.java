package com.duckdbj.exec;

import com.duckdbj.vector.DataChunk;

public interface PhysicalOperator {
    /**
     * Thread-local mutable state for an operator in a pipeline.
     */
    interface LocalState {
        void execute(DataChunk input, Consumer next);
        default void finish(Consumer next) {}
    }

    @FunctionalInterface
    interface Consumer {
        void accept(DataChunk chunk);
    }

    LocalState createLocalState(ExecutionContext ctx);
}
