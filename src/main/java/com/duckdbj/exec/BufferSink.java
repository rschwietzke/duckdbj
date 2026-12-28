package com.duckdbj.exec;

import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;

public final class BufferSink implements PhysicalSink {
    private final DataType[] types;
    private final ColumnarBuffer global = new ColumnarBuffer(new DataType[0], 0);
    private ColumnarBuffer result;

    public BufferSink(DataType[] types) {
        this.types = types;
        this.result = new ColumnarBuffer(types, 1024);
    }

    @Override
    public LocalSinkState createLocalState(ExecutionContext ctx) {
        ColumnarBuffer local = new ColumnarBuffer(types, 1024);
        return local::appendChunk;
    }

    @Override
    public synchronized void combine(LocalSinkState local) {
        // Combine directly by using a dedicated wrapper below
    }

    @Override
    public void finalizeSink(ExecutionContext ctx) {}

    public ColumnarBuffer result() {
        return result;
    }

    // Properly typed local state for BufferSink
    public static PhysicalSink create(DataType[] types, ColumnarBuffer[] outHolder) {
        ColumnarBuffer globalBuf = new ColumnarBuffer(types, 1024);
        outHolder[0] = globalBuf;
        return new PhysicalSink() {
            @Override
            public LocalSinkState createLocalState(ExecutionContext ctx) {
                ColumnarBuffer local = new ColumnarBuffer(types, 1024);
                return new LocalBuf(local);
            }

            @Override
            public synchronized void combine(LocalSinkState local) {
                globalBuf.appendFrom(((LocalBuf) local).buf);
            }

            @Override
            public void finalizeSink(ExecutionContext ctx) {}
        };
    }

    private record LocalBuf(ColumnarBuffer buf) implements LocalSinkState {
        @Override public void sink(DataChunk chunk) { buf.appendChunk(chunk); }
    }
}
