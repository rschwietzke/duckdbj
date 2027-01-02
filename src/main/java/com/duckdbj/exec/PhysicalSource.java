package com.duckdbj.exec;

public interface PhysicalSource {
    int morselCount();

    /**
     * Scans a single morsel (e.g., RowGroup) and pushes DataChunks into the consumer.
     */
    void scanMorsel(int morselId, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next);

    Object createLocalState(ExecutionContext ctx);

    default void close() {}
}
