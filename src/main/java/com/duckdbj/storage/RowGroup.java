package com.duckdbj.storage;

import com.duckdbj.storage.disk.ColumnCodec;
import com.duckdbj.storage.disk.DuckFileFormat.ColumnBlockMeta;
import com.duckdbj.storage.disk.SegmentBufferPool;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.util.concurrent.atomic.AtomicReferenceArray;

/**
 * Horizontal partition of a Table holding up to ROW_GROUP_SIZE (122,880) rows.
 * Serves as the morsel unit for parallel morsel-driven scans.
 * Can be either materialized in-memory or lazily disk-backed (.duckj) with footer-resident ZoneMaps
 * and an optional byte-budgeted {@link SegmentBufferPool}.
 */
public final class RowGroup {
    private static final int SIMD_GUARD_BYTES = 64;

    private static final ThreadLocal<byte[]> IO_SCRATCH = new ThreadLocal<>();

    public final ColumnSegment[] columns; // non-null when fully in-memory
    public final ZoneMap[] zoneMaps;
    public final int rowCount;

    // Optional disk-backed metadata
    private final FileChannel channel;
    private final ColumnBlockMeta[] metas;
    private final SegmentBufferPool pool;
    private final AtomicReferenceArray<SegmentBufferPool.Entry> poolSlots;

    public RowGroup(ColumnSegment[] columns, int rowCount) {
        this.columns = columns;
        this.rowCount = rowCount;
        this.zoneMaps = new ZoneMap[columns.length];
        for (int i = 0; i < columns.length; i++) {
            this.zoneMaps[i] = columns[i].zoneMap;
        }
        this.channel = null;
        this.metas = null;
        this.pool = null;
        this.poolSlots = null;
    }

    public RowGroup(FileChannel channel, ColumnBlockMeta[] metas, int rowCount, boolean cacheSegments) {
        this(channel, metas, rowCount, cacheSegments ? new SegmentBufferPool(Long.MAX_VALUE) : null);
    }

    public RowGroup(FileChannel channel, ColumnBlockMeta[] metas, int rowCount, SegmentBufferPool pool) {
        this.columns = null;
        this.channel = channel;
        this.metas = metas;
        this.rowCount = rowCount;
        this.zoneMaps = new ZoneMap[metas.length];
        for (int i = 0; i < metas.length; i++) {
            this.zoneMaps[i] = metas[i].zoneMap();
        }
        this.pool = pool;
        this.poolSlots = pool != null ? new AtomicReferenceArray<>(metas.length) : null;
    }

    public boolean isDiskBacked() {
        return columns == null;
    }

    public boolean hasBufferPool() {
        return pool != null;
    }

    public SegmentBufferPool bufferPool() {
        return pool;
    }

    public ColumnBlockMeta blockMeta(int colIdx) {
        return metas != null ? metas[colIdx] : null;
    }

    public ColumnSegment getColumn(int colIdx) {
        return getColumn(colIdx, null, true);
    }

    /**
     * Returns the ColumnSegment for the given schema column index.
     * Uses lock-free O(1) buffer-pool lookup when pooled; on a miss, inserts into the
     * pool when {@code scratch == null} or streams directly into {@code scratch} when
     * scan-resistant bypass is active.
     */
    public ColumnSegment getColumn(int colIdx, ColumnSegment.DecodeScratch scratch, boolean simd) {
        if (columns != null) {
            return columns[colIdx];
        }
        if (pool != null) {
            ColumnSegment cached = pool.get(poolSlots, colIdx);
            if (cached != null) {
                return cached;
            }
            if (scratch == null) {
                ColumnBlockMeta meta = metas[colIdx];
                int len = meta.compressedLen();
                byte[] raw = readBlockScratch(meta.fileOffset(), len);
                // Must allocate owned arrays (scratch = null) when inserting into shared buffer pool
                ColumnSegment decoded = ColumnCodec.decode(
                        meta.type(), rowCount, meta.zoneMap(), meta.encodingTag(), raw, len, null, simd);
                return pool.put(poolSlots, colIdx, decoded);
            }
        }

        ColumnBlockMeta meta = metas[colIdx];
        int len = meta.compressedLen();
        byte[] raw = readBlockScratch(meta.fileOffset(), len);
        return ColumnCodec.decode(
                meta.type(), rowCount, meta.zoneMap(), meta.encodingTag(), raw, len, scratch, simd);
    }

    private static final int MAX_RETAINED_IO_SCRATCH = 4 * 1024 * 1024;

    private byte[] readBlockScratch(long pos, int len) {
        if (len == 0) {
            return new byte[0];
        }
        int needed = len + SIMD_GUARD_BYTES;
        byte[] buf;
        if (needed > MAX_RETAINED_IO_SCRATCH) {
            buf = new byte[needed];
        } else {
            buf = IO_SCRATCH.get();
            if (buf == null || buf.length < needed) {
                int cap = Math.min(MAX_RETAINED_IO_SCRATCH, Math.max(needed, buf == null ? 65536 : buf.length * 2));
                buf = new byte[cap];
                IO_SCRATCH.set(buf);
            }
        }
        ByteBuffer bb = ByteBuffer.wrap(buf, 0, len);
        long p = pos;
        try {
            while (bb.hasRemaining()) {
                int read = channel.read(bb, p);
                if (read < 0) {
                    throw new IOException("Unexpected EOF reading .duckj block at offset " + p);
                }
                p += read;
            }
        } catch (IOException e) {
            throw new UncheckedIOException("Failed reading column block from .duckj", e);
        }
        return buf;
    }
}
