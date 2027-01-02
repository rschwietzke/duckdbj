package com.duckdbj.exec;

import com.duckdbj.vector.DataChunk;

public interface PhysicalSink {
    interface LocalSinkState {
        void sink(DataChunk chunk);
    }

    LocalSinkState createLocalState(ExecutionContext ctx);

    void combine(LocalSinkState local);

    void finalizeSink(ExecutionContext ctx);

    default void closeOnAbort() {}
}
