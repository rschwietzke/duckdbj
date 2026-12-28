package com.duckdbj.storage;

import com.duckdbj.storage.disk.ColumnCodec;
import com.duckdbj.storage.disk.DuckFileFormat.ColumnBlockMeta;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.util.concurrent.atomic.AtomicReferenceArray;

/**
 * Horizontal partition of a Table holding up to ROW_GROUP_SIZE (122,880) rows.
 * Serves as the morsel unit for parallel morsel-driven scans.
 * Can be either materialized in-memory or lazily disk-backed (.duckj) with footer-resident ZoneMaps.
 */
public final class RowGroup {
    public final ColumnSegment[] columns; // non-null when fully in-memory
    public final ZoneMap[] zoneMaps;
    public final int rowCount;

    // Optional disk-backed metadata
    private final FileChannel channel;
    private final ColumnBlockMeta[] metas;
    private final AtomicReferenceArray<ColumnSegment> cache; // null when streaming without cache

    public RowGroup(ColumnSegment[] columns, int rowCount) {
        this.columns = columns;
        this.rowCount = rowCount;
        this.zoneMaps = new ZoneMap[columns.length];
        for (int i = 0; i < columns.length; i++) {
            this.zoneMaps[i] = columns[i].zoneMap;
        }
        this.channel = null;
        this.metas = null;
        this.cache = null;
    }

    public RowGroup(FileChannel channel, ColumnBlockMeta[] metas, int rowCount, boolean cacheSegments) {
        this.columns = null;
        this.channel = channel;
        this.metas = metas;
        this.rowCount = rowCount;
        this.zoneMaps = new ZoneMap[metas.length];
        for (int i = 0; i < metas.length; i++) {
            this.zoneMaps[i] = metas[i].zoneMap();
        }
        this.cache = cacheSegments ? new AtomicReferenceArray<>(metas.length) : null;
    }

    public boolean isDiskBacked() {
        return columns == null;
    }

    public ColumnBlockMeta blockMeta(int colIdx) {
        return metas != null ? metas[colIdx] : null;
    }

    /**
     * Returns the ColumnSegment for the given schema column index.
     * For disk-backed RowGroups, reads via thread-safe positional pread and decodes on demand.
     */
    public ColumnSegment getColumn(int colIdx) {
        if (columns != null) {
            return columns[colIdx];
        }
        if (cache != null) {
            ColumnSegment cached = cache.get(colIdx);
            if (cached != null) return cached;
        }
        ColumnBlockMeta meta = metas[colIdx];
        byte[] raw = readBlock(meta);
        ColumnSegment decoded = ColumnCodec.decode(meta.type(), rowCount, meta.zoneMap(), meta.encodingTag(), raw);
        if (cache != null) {
            cache.compareAndSet(colIdx, null, decoded);
            ColumnSegment winner = cache.get(colIdx);
            return winner != null ? winner : decoded;
        }
        return decoded;
    }

    private byte[] readBlock(ColumnBlockMeta meta) {
        int len = meta.compressedLen();
        if (len == 0) {
            return new byte[0];
        }
        byte[] raw = new byte[len];
        ByteBuffer bb = ByteBuffer.wrap(raw);
        long pos = meta.fileOffset();
        try {
            while (bb.hasRemaining()) {
                int read = channel.read(bb, pos);
                if (read < 0) {
                    throw new IOException("Unexpected EOF reading .duckj block at offset " + pos);
                }
                pos += read;
            }
        } catch (IOException e) {
            throw new UncheckedIOException("Failed reading column block from .duckj", e);
        }
        return raw;
    }
}
