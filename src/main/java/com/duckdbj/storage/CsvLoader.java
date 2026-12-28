package com.duckdbj.storage;

import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * High-speed parallel zero-allocation CSV / TBL loader.
 * Supports ',' and '|' delimiters (including trailing delimiter in TPC-H .tbl files).
 */
public final class CsvLoader {
    private static final double[] POW10 = {
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
            1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18
    };

    private CsvLoader() {}

    public static long load(Table table, Path file, byte delimiter, boolean hasHeader, int threads) throws IOException {
        long fileSize = Files.size(file);
        if (fileSize == 0) {
            return 0;
        }
        int numChunks = (fileSize < 1_048_576 || threads <= 1) ? 1 : threads;
        long[] starts = new long[numChunks];
        long[] ends = new long[numChunks];
        computeLineSplits(file, hasHeader, numChunks, starts, ends);

        if (numChunks == 1) {
            List<RowGroup> rgs = loadSlice(table, file, starts[0], ends[0], delimiter);
            table.addRowGroups(rgs);
            return table.rowCount();
        }

        ExecutorService pool = Executors.newFixedThreadPool(numChunks);
        try {
            List<Future<List<RowGroup>>> futures = new ArrayList<>(numChunks);
            for (int i = 0; i < numChunks; i++) {
                final long s = starts[i];
                final long e = ends[i];
                if (s >= e) continue;
                futures.add(pool.submit((Callable<List<RowGroup>>) () -> loadSlice(table, file, s, e, delimiter)));
            }
            for (Future<List<RowGroup>> f : futures) {
                table.addRowGroups(f.get());
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while loading CSV", e);
        } catch (ExecutionException e) {
            Throwable c = e.getCause();
            if (c instanceof IOException io) throw io;
            if (c instanceof RuntimeException re) throw re;
            throw new IOException("Failed loading CSV", c);
        } finally {
            pool.shutdown();
        }
        return table.rowCount();
    }

    public static void computeLineSplits(Path file, boolean hasHeader, int numChunks, long[] starts, long[] ends) throws IOException {
        long fileSize = Files.size(file);
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r")) {
            long firstStart = 0;
            if (hasHeader) {
                while (firstStart < fileSize) {
                    int b = raf.read();
                    firstStart++;
                    if (b == '\n' || b == -1) break;
                }
            }
            long dataLen = fileSize - firstStart;
            long chunkSize = dataLen / numChunks;
            starts[0] = firstStart;
            for (int i = 1; i < numChunks; i++) {
                long pos = firstStart + i * chunkSize;
                raf.seek(pos);
                while (pos < fileSize) {
                    int b = raf.read();
                    pos++;
                    if (b == '\n' || b == -1) break;
                }
                starts[i] = pos;
                ends[i - 1] = pos;
            }
            ends[numChunks - 1] = fileSize;
        }
    }

    public static List<RowGroup> loadSlice(Table table, Path file, long start, long end, byte delimiter) throws IOException {
        TableSchema schema = table.schema;
        int numCols = schema.columnCount();
        DataType[] types = schema.types();
        Table.Appender appender = table.appender();

        byte[] buf = new byte[4 * 1024 * 1024]; // 4 MB read buffer
        ByteBuffer bb = ByteBuffer.wrap(buf);
        int bufStart = 0;
        int bufEnd = 0;
        long filePos = start;

        try (FileChannel ch = FileChannel.open(file)) {
            ch.position(start);
            while (true) {
                // Find next newline
                int nl = -1;
                for (int i = bufStart; i < bufEnd; i++) {
                    if (buf[i] == '\n') {
                        nl = i;
                        break;
                    }
                }
                if (nl == -1) {
                    // Compact remaining bytes to front
                    int rem = bufEnd - bufStart;
                    if (rem > 0 && bufStart > 0) {
                        System.arraycopy(buf, bufStart, buf, 0, rem);
                    }
                    bufStart = 0;
                    bufEnd = rem;
                    if (filePos < end) {
                        if (bufEnd == buf.length) {
                            byte[] bigger = new byte[buf.length * 2];
                            System.arraycopy(buf, 0, bigger, 0, bufEnd);
                            buf = bigger;
                            bb = ByteBuffer.wrap(buf);
                        }
                        int toRead = (int) Math.min(buf.length - bufEnd, end - filePos);
                        bb.position(bufEnd);
                        bb.limit(bufEnd + toRead);
                        int read = ch.read(bb);
                        if (read > 0) {
                            bufEnd += read;
                            filePos += read;
                            continue;
                        }
                    }
                    // EOF of slice: process final line if non-empty
                    if (bufEnd > bufStart) {
                        parseLine(buf, bufStart, bufEnd, delimiter, numCols, types, appender);
                    }
                    break;
                }
                int lineEnd = nl;
                if (lineEnd > bufStart && buf[lineEnd - 1] == '\r') {
                    lineEnd--;
                }
                if (lineEnd > bufStart) {
                    parseLine(buf, bufStart, lineEnd, delimiter, numCols, types, appender);
                }
                bufStart = nl + 1;
            }
        }
        return appender.finishDetached();
    }

    private static void parseLine(byte[] buf, int lineStart, int lineEnd, byte delimiter,
                                  int numCols, DataType[] types, Table.Appender appender) {
        appender.beginRow();
        int pos = lineStart;
        for (int col = 0; col < numCols; col++) {
            int fieldStart = pos;
            while (pos < lineEnd && buf[pos] != delimiter) {
                pos++;
            }
            int fieldLen = pos - fieldStart;
            if (fieldLen == 0) {
                appender.appendNull(col);
            } else {
                switch (types[col]) {
                    case INTEGER -> appender.appendInt(col, parseInt(buf, fieldStart, fieldLen));
                    case BIGINT -> appender.appendLong(col, parseLong(buf, fieldStart, fieldLen));
                    case DOUBLE -> appender.appendDouble(col, parseDouble(buf, fieldStart, fieldLen));
                    case DATE -> appender.appendDate(col, DateUtil.parseDate(buf, fieldStart, fieldLen));
                    case BOOLEAN -> appender.appendBoolean(col, parseBoolean(buf, fieldStart, fieldLen));
                    case VARCHAR -> appender.appendString(col, buf, fieldStart, fieldLen);
                }
            }
            if (pos < lineEnd) {
                pos++; // skip delimiter
            }
        }
        appender.endRow();
    }

    public static int parseInt(byte[] buf, int off, int len) {
        int i = off;
        int end = off + len;
        boolean neg = false;
        if (buf[i] == '-') {
            neg = true;
            i++;
        } else if (buf[i] == '+') {
            i++;
        }
        int val = 0;
        while (i < end) {
            val = val * 10 + (buf[i++] - '0');
        }
        return neg ? -val : val;
    }

    public static long parseLong(byte[] buf, int off, int len) {
        int i = off;
        int end = off + len;
        boolean neg = false;
        if (buf[i] == '-') {
            neg = true;
            i++;
        } else if (buf[i] == '+') {
            i++;
        }
        long val = 0;
        while (i < end) {
            val = val * 10 + (buf[i++] - '0');
        }
        return neg ? -val : val;
    }

    public static double parseDouble(byte[] buf, int off, int len) {
        int i = off;
        int end = off + len;
        boolean neg = false;
        if (buf[i] == '-') {
            neg = true;
            i++;
        } else if (buf[i] == '+') {
            i++;
        }
        long intPart = 0;
        int fracDigits = 0;
        boolean seenDot = false;
        int totalDigits = 0;
        while (i < end) {
            byte b = buf[i];
            if (b == '.') {
                seenDot = true;
                i++;
                continue;
            }
            if (b == 'e' || b == 'E') {
                // Fallback for scientific notation
                return Double.parseDouble(new String(buf, off, len, StandardCharsets.US_ASCII));
            }
            int d = b - '0';
            if (d < 0 || d > 9) {
                return Double.parseDouble(new String(buf, off, len, StandardCharsets.US_ASCII));
            }
            totalDigits++;
            if (totalDigits > 15) {
                return Double.parseDouble(new String(buf, off, len, StandardCharsets.US_ASCII));
            }
            intPart = intPart * 10 + d;
            if (seenDot) {
                fracDigits++;
            }
            i++;
        }
        double res = fracDigits == 0 ? (double) intPart : intPart / POW10[fracDigits];
        return neg ? -res : res;
    }

    private static boolean parseBoolean(byte[] buf, int off, int len) {
        if (len == 1) {
            return buf[off] == '1' || buf[off] == 't' || buf[off] == 'T';
        }
        return (buf[off] == 't' || buf[off] == 'T');
    }
}
