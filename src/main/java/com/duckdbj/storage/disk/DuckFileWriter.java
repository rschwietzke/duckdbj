package com.duckdbj.storage.disk;

import com.duckdbj.storage.ColumnSchema;
import com.duckdbj.storage.CsvLoader;
import com.duckdbj.storage.RowGroup;
import com.duckdbj.storage.Table;
import com.duckdbj.storage.TableSchema;
import com.duckdbj.storage.ZoneMap;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.VectorConstants;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Writes compressed columnar .duckj files.
 * Supports both saving in-memory catalog tables and streaming .tbl -> .duckj ingest
 * with parallel RowGroup compression (keeps peak heap low even at SF 5.0 / 30M rows!).
 */
public final class DuckFileWriter {
    public record TableInput(String name, TableSchema schema, Path csvFile) {}

    private record RgMeta(int rowCount, DuckFileFormat.ColumnBlockMeta[] colMetas) {}
    private record TableMeta(String name, TableSchema schema, List<RgMeta> rowGroups) {}

    private DuckFileWriter() {}

    public static void saveTables(Path outFile, Collection<Table> tables, int threads) throws IOException {
        Files.createDirectories(outFile.toAbsolutePath().getParent());
        ExecutorService pool = threads > 1 ? Executors.newFixedThreadPool(threads) : null;
        try (FileChannel ch = FileChannel.open(outFile,
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE)) {
            long pos = writeHeader(ch);
            List<TableMeta> tableMetas = new ArrayList<>();
            for (Table t : tables) {
                List<RgMeta> rgMetas = new ArrayList<>(t.rowGroupCount());
                pos = writeRowGroups(ch, pos, t.schema, t.rowGroups(), rgMetas, pool);
                tableMetas.add(new TableMeta(t.name, t.schema, rgMetas));
            }
            writeFooterAndTrailer(ch, pos, tableMetas);
        } finally {
            if (pool != null) pool.shutdown();
        }
    }

    /**
     * Streaming table-by-table, chunk-by-chunk parallel .tbl -> compressed .duckj writer.
     * Each source file slice is parsed into RowGroups, compressed immediately, written to disk,
     * and released for GC before moving to the next table.
     */
    public static void ingestCsvFiles(Path outFile, List<TableInput> inputs, byte delimiter,
                                      boolean hasHeader, int threads) throws IOException {
        Files.createDirectories(outFile.toAbsolutePath().getParent());
        ExecutorService pool = threads > 1 ? Executors.newFixedThreadPool(threads) : null;
        try (FileChannel ch = FileChannel.open(outFile,
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE)) {
            long pos = writeHeader(ch);
            List<TableMeta> tableMetas = new ArrayList<>(inputs.size());

            for (TableInput in : inputs) {
                List<RgMeta> rgMetas = new ArrayList<>();
                long fileSize = Files.size(in.csvFile());
                if (fileSize > 0) {
                    int numSlices = (fileSize < 8L * 1024 * 1024 || threads <= 1) ? 1
                            : Math.max(threads, (int) Math.min(64, fileSize / (64L * 1024 * 1024)));
                    long[] starts = new long[numSlices];
                    long[] ends = new long[numSlices];
                    CsvLoader.computeLineSplits(in.csvFile(), hasHeader, numSlices, starts, ends);

                    for (int s = 0; s < numSlices; s++) {
                        if (starts[s] >= ends[s]) continue;
                        Table tmp = new Table(in.name(), in.schema());
                        List<RowGroup> rgs = CsvLoader.loadSlice(tmp, in.csvFile(), starts[s], ends[s], delimiter);
                        pos = writeRowGroups(ch, pos, in.schema(), rgs, rgMetas, pool);
                    }
                }
                tableMetas.add(new TableMeta(in.name(), in.schema(), rgMetas));
            }
            writeFooterAndTrailer(ch, pos, tableMetas);
        } finally {
            if (pool != null) pool.shutdown();
        }
    }

    private static long writeHeader(FileChannel ch) throws IOException {
        writeAll(ch, ByteBuffer.wrap(DuckFileFormat.HEADER_MAGIC));
        return DuckFileFormat.HEADER_MAGIC.length;
    }

    private static long writeRowGroups(FileChannel ch, long pos, TableSchema schema,
                                       List<RowGroup> rgs, List<RgMeta> outMetas,
                                       ExecutorService pool) throws IOException {
        if (rgs.isEmpty()) return pos;
        int numCols = schema.columnCount();
        DataType[] types = schema.types();

        // Compress in parallel batches of up to 8 RowGroups to bound peak RAM
        int batchSize = 8;
        for (int b = 0; b < rgs.size(); b += batchSize) {
            int end = Math.min(rgs.size(), b + batchSize);
            int count = end - b;
            ColumnCodec.EncodedBlock[][] encoded = new ColumnCodec.EncodedBlock[count][];
            if (pool != null && count > 1) {
                List<Future<ColumnCodec.EncodedBlock[]>> futures = new ArrayList<>(count);
                for (int i = 0; i < count; i++) {
                    final RowGroup rg = rgs.get(b + i);
                    futures.add(pool.submit(() -> encodeRowGroup(rg, numCols)));
                }
                for (int i = 0; i < count; i++) {
                    try {
                        encoded[i] = futures.get(i).get();
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        throw new IOException("Compression interrupted", e);
                    } catch (Exception e) {
                        throw new IOException("Compression failed", e.getCause() != null ? e.getCause() : e);
                    }
                }
            } else {
                for (int i = 0; i < count; i++) {
                    encoded[i] = encodeRowGroup(rgs.get(b + i), numCols);
                }
            }

            for (int i = 0; i < count; i++) {
                RowGroup rg = rgs.get(b + i);
                ColumnCodec.EncodedBlock[] blocks = encoded[i];
                DuckFileFormat.ColumnBlockMeta[] colMetas = new DuckFileFormat.ColumnBlockMeta[numCols];
                for (int c = 0; c < numCols; c++) {
                    byte[] data = blocks[c].bytes();
                    if (data.length > 0) {
                        writeAll(ch, ByteBuffer.wrap(data));
                    }
                    colMetas[c] = new DuckFileFormat.ColumnBlockMeta(
                            types[c], blocks[c].tag(), pos, data.length, rg.zoneMaps[c]);
                    pos += data.length;
                }
                outMetas.add(new RgMeta(rg.rowCount, colMetas));
            }
        }
        return pos;
    }

    private static ColumnCodec.EncodedBlock[] encodeRowGroup(RowGroup rg, int numCols) {
        ColumnCodec.EncodedBlock[] blocks = new ColumnCodec.EncodedBlock[numCols];
        for (int c = 0; c < numCols; c++) {
            blocks[c] = ColumnCodec.encode(rg.getColumn(c));
        }
        return blocks;
    }

    private static void writeFooterAndTrailer(FileChannel ch, long footerOffset, List<TableMeta> tables) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream(8192);
        DataOutputStream dos = new DataOutputStream(baos);
        dos.writeInt(tables.size());
        for (TableMeta tm : tables) {
            dos.writeUTF(tm.name());
            dos.writeInt(tm.schema().columnCount());
            for (ColumnSchema cs : tm.schema().columns()) {
                dos.writeUTF(cs.name());
                dos.writeByte(cs.type().ordinal());
            }
            dos.writeInt(tm.rowGroups().size());
            for (RgMeta rg : tm.rowGroups()) {
                dos.writeInt(rg.rowCount());
                for (DuckFileFormat.ColumnBlockMeta cm : rg.colMetas()) {
                    dos.writeByte(cm.encodingTag());
                    dos.writeLong(cm.fileOffset());
                    dos.writeInt(cm.compressedLen());
                    ZoneMap zm = cm.zoneMap();
                    dos.writeInt(zm.minInt);
                    dos.writeInt(zm.maxInt);
                    dos.writeLong(zm.minLong);
                    dos.writeLong(zm.maxLong);
                    dos.writeDouble(zm.minDouble);
                    dos.writeDouble(zm.maxDouble);
                    dos.writeBoolean(zm.hasNulls);
                    dos.writeInt(zm.rowCount);
                    dos.writeInt(zm.validCount);
                }
            }
        }
        dos.flush();
        byte[] footerBytes = baos.toByteArray();
        writeAll(ch, ByteBuffer.wrap(footerBytes));

        ByteBuffer trailer = ByteBuffer.allocate(DuckFileFormat.TRAILER_SIZE).order(ByteOrder.LITTLE_ENDIAN);
        trailer.putLong(footerOffset);
        trailer.putInt(footerBytes.length);
        trailer.put(DuckFileFormat.TRAILER_MAGIC);
        trailer.flip();
        writeAll(ch, trailer);
    }

    private static void writeAll(FileChannel ch, ByteBuffer bb) throws IOException {
        while (bb.hasRemaining()) {
            ch.write(bb);
        }
    }
}
