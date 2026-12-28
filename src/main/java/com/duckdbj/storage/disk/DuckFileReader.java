package com.duckdbj.storage.disk;

import com.duckdbj.storage.Catalog;
import com.duckdbj.storage.ColumnSchema;
import com.duckdbj.storage.RowGroup;
import com.duckdbj.storage.Table;
import com.duckdbj.storage.TableSchema;
import com.duckdbj.storage.ZoneMap;
import com.duckdbj.types.DataType;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Opens a .duckj file in < 2 ms by reading only its header, trailer, and footer.
 * Registers disk-backed Table/RowGroup descriptors whose ZoneMaps stay resident in RAM
 * while column blocks are lazily decoded via positional FileChannel pread.
 */
public final class DuckFileReader {
    private DuckFileReader() {}

    public static FileChannel open(Path file, Catalog catalog, boolean cacheSegments) throws IOException {
        return open(file, catalog, cacheSegments ? new SegmentBufferPool(Long.MAX_VALUE) : null);
    }

    public static FileChannel open(Path file, Catalog catalog, SegmentBufferPool pool) throws IOException {
        FileChannel ch = FileChannel.open(file, StandardOpenOption.READ);
        try {
            long size = ch.size();
            if (size < DuckFileFormat.HEADER_MAGIC.length + DuckFileFormat.TRAILER_SIZE) {
                throw new IOException("Corrupt .duckj file (too small): " + file);
            }

            // Verify header magic
            ByteBuffer hdr = ByteBuffer.allocate(DuckFileFormat.HEADER_MAGIC.length);
            readFully(ch, hdr, 0);
            if (!Arrays.equals(hdr.array(), DuckFileFormat.HEADER_MAGIC)) {
                throw new IOException("Invalid .duckj header magic: " + file);
            }

            // Read trailer
            ByteBuffer tr = ByteBuffer.allocate(DuckFileFormat.TRAILER_SIZE).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, tr, size - DuckFileFormat.TRAILER_SIZE);
            tr.flip();
            long footerOffset = tr.getLong();
            int footerLen = tr.getInt();
            byte[] tMagic = new byte[4];
            tr.get(tMagic);
            if (!Arrays.equals(tMagic, DuckFileFormat.TRAILER_MAGIC)) {
                throw new IOException("Invalid .duckj trailer magic: " + file);
            }

            // Read & parse footer
            byte[] footerBytes = new byte[footerLen];
            readFully(ch, ByteBuffer.wrap(footerBytes), footerOffset);
            DataInputStream dis = new DataInputStream(new ByteArrayInputStream(footerBytes));
            DataType[] allTypes = DataType.values();

            int tableCount = dis.readInt();
            for (int t = 0; t < tableCount; t++) {
                String name = dis.readUTF();
                int colCount = dis.readInt();
                List<ColumnSchema> cols = new ArrayList<>(colCount);
                DataType[] types = new DataType[colCount];
                for (int c = 0; c < colCount; c++) {
                    String colName = dis.readUTF();
                    DataType dt = allTypes[dis.readByte() & 0xFF];
                    cols.add(new ColumnSchema(colName, dt));
                    types[c] = dt;
                }
                Table table = new Table(name, new TableSchema(cols));
                int rgCount = dis.readInt();
                List<RowGroup> rgs = new ArrayList<>(rgCount);
                for (int r = 0; r < rgCount; r++) {
                    int rowCount = dis.readInt();
                    DuckFileFormat.ColumnBlockMeta[] metas = new DuckFileFormat.ColumnBlockMeta[colCount];
                    for (int c = 0; c < colCount; c++) {
                        byte tag = dis.readByte();
                        long off = dis.readLong();
                        int len = dis.readInt();
                        ZoneMap zm = new ZoneMap();
                        zm.minInt = dis.readInt();
                        zm.maxInt = dis.readInt();
                        zm.minLong = dis.readLong();
                        zm.maxLong = dis.readLong();
                        zm.minDouble = dis.readDouble();
                        zm.maxDouble = dis.readDouble();
                        zm.hasNulls = dis.readBoolean();
                        zm.rowCount = dis.readInt();
                        zm.validCount = dis.readInt();
                        metas[c] = new DuckFileFormat.ColumnBlockMeta(types[c], tag, off, len, zm);
                    }
                    rgs.add(new RowGroup(ch, metas, rowCount, pool));
                }
                table.addRowGroups(rgs);
                catalog.register(table);
            }
            return ch;
        } catch (Throwable ex) {
            ch.close();
            if (ex instanceof IOException io) throw io;
            if (ex instanceof RuntimeException re) throw re;
            throw new IOException("Failed opening .duckj file", ex);
        }
    }

    private static void readFully(FileChannel ch, ByteBuffer bb, long pos) throws IOException {
        long p = pos;
        while (bb.hasRemaining()) {
            int n = ch.read(bb, p);
            if (n < 0) throw new IOException("Unexpected EOF at " + p);
            p += n;
        }
    }
}
