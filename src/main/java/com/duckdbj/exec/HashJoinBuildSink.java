package com.duckdbj.exec;

import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Future;

public final class HashJoinBuildSink implements PhysicalSink {
    private final DataType[] buildTypes;
    private final int[] buildKeyCols;
    private final List<ColumnarBuffer> localBuffers = new ArrayList<>();
    private HashJoinTable hashTable;

    public HashJoinBuildSink(DataType[] buildTypes, int[] buildKeyCols) {
        this.buildTypes = buildTypes;
        this.buildKeyCols = buildKeyCols;
    }

    @Override
    public LocalSinkState createLocalState(ExecutionContext ctx) {
        ColumnarBuffer local = new ColumnarBuffer(buildTypes, 1024);
        return new LocalState(local);
    }

    private record LocalState(ColumnarBuffer buf) implements LocalSinkState {
        @Override
        public void sink(DataChunk chunk) {
            buf.appendChunk(chunk);
        }
    }

    @Override
    public synchronized void combine(LocalSinkState local) {
        ColumnarBuffer buf = ((LocalState) local).buf;
        if (buf.rowCount > 0) {
            localBuffers.add(buf);
        }
    }

    @Override
    public void finalizeSink(ExecutionContext ctx) {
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
