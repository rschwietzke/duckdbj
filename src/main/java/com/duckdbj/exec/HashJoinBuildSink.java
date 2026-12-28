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
            merged = new ColumnarBuffer(buildTypes, totalRows);
            merged.rowCount = totalRows;

            // Pre-allocate exact string buffers and compute per-buffer byte offsets
            int cols = buildTypes.length;
            int[][] strByteOffsets = new int[cols][];
            boolean[] hasAnyNulls = new boolean[cols];
            for (int c = 0; c < cols; c++) {
                if (buildTypes[c] == DataType.VARCHAR) {
                    int[] bo = new int[k + 1];
                    for (int i = 0; i < k; i++) {
                        bo[i + 1] = bo[i] + localBuffers.get(i).strBytesUsed[c];
                    }
                    strByteOffsets[c] = bo;
                    merged.strBytes[c] = new byte[Math.max(1, bo[k])];
                    merged.strBytesUsed[c] = bo[k];
                }
                for (int i = 0; i < k; i++) {
                    if (localBuffers.get(i).nullBits[c] != null) {
                        hasAnyNulls[c] = true;
                        break;
                    }
                }
                if (hasAnyNulls[c]) {
                    int words = (totalRows + 63) >>> 6;
                    merged.nullBits[c] = new long[Math.max(1, words)];
                    Arrays.fill(merged.nullBits[c], -1L);
                }
            }

            final ColumnarBuffer dst = merged;
            if (totalRows >= 16_384 && ctx.threads() > 1) {
                List<Future<?>> futures = new ArrayList<>(k);
                for (int i = 0; i < k; i++) {
                    final int idx = i;
                    final ColumnarBuffer src = localBuffers.get(idx);
                    final int baseRow = rowOffsets[idx];
                    futures.add(ctx.executor().submit(() -> copyBufferSlice(src, dst, baseRow, strByteOffsets, idx)));
                }
                waitAll(futures);
            } else {
                for (int i = 0; i < k; i++) {
                    copyBufferSlice(localBuffers.get(i), dst, rowOffsets[i], strByteOffsets, i);
                }
            }
            // Merge null bitsets safely across word boundaries (sequential since tiny)
            for (int c = 0; c < cols; c++) {
                if (!hasAnyNulls[c]) continue;
                for (int i = 0; i < k; i++) {
                    ColumnarBuffer src = localBuffers.get(i);
                    if (src.nullBits[c] == null) continue;
                    int base = rowOffsets[i];
                    int n = src.rowCount;
                    for (int r = 0; r < n; r++) {
                        if (!src.isValid(c, r)) {
                            int abs = base + r;
                            dst.nullBits[c][abs >>> 6] &= ~(1L << (abs & 63));
                        }
                    }
                }
            }
        }
        localBuffers.clear();
        this.hashTable = new HashJoinTable(buildTypes, buildKeyCols, merged, ctx.isBloomFilterEnabled(), ctx);
    }

    private static void copyBufferSlice(ColumnarBuffer src, ColumnarBuffer dst, int baseRow,
                                        int[][] strByteOffsets, int bufIdx) {
        int n = src.rowCount;
        DataType[] types = dst.types;
        for (int c = 0; c < types.length; c++) {
            switch (types[c]) {
                case INTEGER, DATE -> System.arraycopy(src.intCols[c], 0, dst.intCols[c], baseRow, n);
                case BIGINT -> System.arraycopy(src.longCols[c], 0, dst.longCols[c], baseRow, n);
                case DOUBLE -> System.arraycopy(src.doubleCols[c], 0, dst.doubleCols[c], baseRow, n);
                case BOOLEAN -> System.arraycopy(src.boolCols[c], 0, dst.boolCols[c], baseRow, n);
                case VARCHAR -> {
                    int bBase = strByteOffsets[c][bufIdx];
                    int bLen = src.strBytesUsed[c];
                    if (bLen > 0) {
                        System.arraycopy(src.strBytes[c], 0, dst.strBytes[c], bBase, bLen);
                    }
                    int[] so = src.strOffsets[c];
                    int[] sl = src.strLengths[c];
                    int[] dso = dst.strOffsets[c];
                    int[] dsl = dst.strLengths[c];
                    for (int r = 0; r < n; r++) {
                        dso[baseRow + r] = so[r] + bBase;
                        dsl[baseRow + r] = sl[r];
                    }
                }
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
