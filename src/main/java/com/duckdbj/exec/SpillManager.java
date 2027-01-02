package com.duckdbj.exec;

import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.VectorConstants;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.Consumer;

/**
 * Out-of-core disk spill manager backing external partitioned hash aggregation
 * ({@link PartitionedSpillFile}) and external K-way merge sort ({@link RunSpillFile}).
 *
 * <p>Each spill file lives in {@code java.io.tmpdir}, uses a compact little-endian columnar
 * wire format preserving all 6 {@link DataType}s and NULL validity bits bit-for-bit,
 * supports concurrent positional reads across partitions/runs, and deletes its backing
 * temp file deterministically on {@link AutoCloseable#close()}.
 */
public final class SpillManager {
    private static final int IO_BUF_BYTES = 65536;
    private static final int MAX_TLS_BUF_BYTES = 2 * 1024 * 1024;
    private static final int SORT_BLOCK_ROWS = 4096;
    private static final ThreadLocal<ByteBuffer> TLS_IO_BUF = new ThreadLocal<>();

    private SpillManager() {}

    public record RunMeta(List<long[]> blocks, long totalBytes, int rowCount) {}

    private static ByteBuffer acquireTlsBuffer(int needed) {
        ByteBuffer buf = TLS_IO_BUF.get();
        if (buf == null || buf.capacity() < needed) {
            int cap = Math.max(IO_BUF_BYTES, needed);
            buf = ByteBuffer.allocate(cap).order(ByteOrder.LITTLE_ENDIAN);
            if (cap <= MAX_TLS_BUF_BYTES) {
                TLS_IO_BUF.set(buf);
            }
        }
        buf.clear().limit(needed);
        buf.order(ByteOrder.LITTLE_ENDIAN);
        return buf;
    }

    public static PartitionedSpillFile createPartitioned(int numPartitions, DataType[] types, ExecutionContext ctx) {
        return createPartitioned(numPartitions, types, ctx, "duckdbj_spill_agg_");
    }

    public static PartitionedSpillFile createPartitioned(int numPartitions, DataType[] types, ExecutionContext ctx, String prefix) {
        try {
            Path p = Files.createTempFile(prefix, ".bin");
            FileChannel ch = FileChannel.open(p, StandardOpenOption.READ, StandardOpenOption.WRITE);
            return new PartitionedSpillFile(numPartitions, types, p, ch, ctx);
        } catch (IOException e) {
            throw new UncheckedIOException("Failed creating partitioned spill file", e);
        }
    }

    public static RunSpillFile createRunFile(DataType[] types, ExecutionContext ctx) {
        try {
            Path p = Files.createTempFile("duckdbj_spill_sort_", ".bin");
            FileChannel ch = FileChannel.open(p, StandardOpenOption.READ, StandardOpenOption.WRITE);
            return new RunSpillFile(types, p, ch, ctx);
        } catch (IOException e) {
            throw new UncheckedIOException("Failed creating sort run spill file", e);
        }
    }

    private static final class PosWriter {
        final FileChannel ch;
        final ByteBuffer buf;
        long filePos;
        long written;

        PosWriter(FileChannel ch, long startPos, ByteBuffer buf) {
            this.ch = ch;
            this.buf = buf;
            this.buf.clear();
            this.buf.order(ByteOrder.LITTLE_ENDIAN);
            this.filePos = startPos;
        }

        void ensure(int n) throws IOException {
            if (buf.remaining() < n) {
                flush();
            }
        }

        void putByte(byte v) throws IOException {
            ensure(1);
            buf.put(v);
        }

        void putInt(int v) throws IOException {
            ensure(4);
            buf.putInt(v);
        }

        void putLong(long v) throws IOException {
            ensure(8);
            buf.putLong(v);
        }

        void putDouble(double v) throws IOException {
            ensure(8);
            buf.putDouble(v);
        }

        void putBytes(byte[] src, int off, int len) throws IOException {
            if (len == 0) return;
            if (len <= buf.remaining()) {
                buf.put(src, off, len);
                return;
            }
            flush();
            if (len >= buf.capacity()) {
                ByteBuffer wrap = ByteBuffer.wrap(src, off, len);
                while (wrap.hasRemaining()) {
                    int n = ch.write(wrap, filePos);
                    filePos += n;
                    written += n;
                }
            } else {
                buf.put(src, off, len);
            }
        }

        long flush() throws IOException {
            int rem = buf.position();
            if (rem > 0) {
                buf.flip();
                while (buf.hasRemaining()) {
                    int n = ch.write(buf, filePos);
                    filePos += n;
                    written += n;
                }
                buf.clear();
            }
            return written;
        }
    }

    private static final class PosReader {
        final FileChannel ch;
        final ByteBuffer buf;
        long filePos;
        final long endPos;

        PosReader(FileChannel ch, long startPos, long endPos, ByteBuffer buf) {
            this.ch = ch;
            this.buf = buf;
            this.buf.order(ByteOrder.LITTLE_ENDIAN);
            this.buf.position(0).limit(0);
            this.filePos = startPos;
            this.endPos = endPos;
        }

        boolean hasMore() {
            return buf.hasRemaining() || filePos < endPos;
        }

        private void fill() throws IOException {
            buf.compact();
            long maxRem = endPos - filePos;
            if (maxRem <= 0) {
                buf.flip();
                return;
            }
            int want = (int) Math.min(buf.remaining(), maxRem);
            buf.limit(buf.position() + want);
            while (buf.hasRemaining()) {
                int n = ch.read(buf, filePos);
                if (n < 0) {
                    throw new IOException("Unexpected EOF reading spill file at offset " + filePos);
                }
                filePos += n;
            }
            buf.flip();
        }

        private void ensure(int n) throws IOException {
            while (buf.remaining() < n) {
                int before = buf.remaining();
                fill();
                if (buf.remaining() == before) {
                    throw new IOException("Truncated spill block: needed " + n + " bytes, have " + before);
                }
            }
        }

        byte getByte() throws IOException {
            ensure(1);
            return buf.get();
        }

        int getInt() throws IOException {
            ensure(4);
            return buf.getInt();
        }

        long getLong() throws IOException {
            ensure(8);
            return buf.getLong();
        }

        double getDouble() throws IOException {
            ensure(8);
            return buf.getDouble();
        }

        void getBytes(byte[] dst, int off, int len) throws IOException {
            if (len == 0) return;
            int rem = buf.remaining();
            if (len <= rem) {
                buf.get(dst, off, len);
                return;
            }
            int copied = 0;
            if (rem > 0) {
                buf.get(dst, off, rem);
                copied = rem;
            }
            int left = len - copied;
            if (left >= buf.capacity()) {
                ByteBuffer wrap = ByteBuffer.wrap(dst, off + copied, left);
                while (wrap.hasRemaining()) {
                    int n = ch.read(wrap, filePos);
                    if (n < 0) {
                        throw new IOException("Unexpected EOF reading spill bytes at offset " + filePos);
                    }
                    filePos += n;
                }
            } else {
                ensure(left);
                buf.get(dst, off + copied, left);
            }
        }
    }

    private static void writeBlock(PosWriter w, ColumnarBuffer buf, DataType[] types) throws IOException {
        int n = buf.rowCount;
        w.putInt(n);
        if (n == 0) return;
        int nullWords = (n + 63) >>> 6;
        for (int c = 0; c < types.length; c++) {
            long[] nb = buf.nullBits[c];
            if (nb != null) {
                w.putByte((byte) 1);
                w.putInt(nullWords);
                for (int i = 0; i < nullWords; i++) {
                    w.putLong(nb[i]);
                }
            } else {
                w.putByte((byte) 0);
            }
            switch (types[c]) {
                case INTEGER, DATE -> {
                    int[] arr = buf.intCols[c];
                    for (int i = 0; i < n; i++) w.putInt(arr[i]);
                }
                case BIGINT -> {
                    long[] arr = buf.longCols[c];
                    for (int i = 0; i < n; i++) w.putLong(arr[i]);
                }
                case DOUBLE -> {
                    double[] arr = buf.doubleCols[c];
                    for (int i = 0; i < n; i++) w.putDouble(arr[i]);
                }
                case BOOLEAN -> {
                    byte[] arr = buf.boolCols[c];
                    w.putBytes(arr, 0, n);
                }
                case VARCHAR -> {
                    int[] sl = buf.strLengths[c];
                    int[] so = buf.strOffsets[c];
                    byte[] sb = buf.strBytes[c];
                    int totalBytes = 0;
                    for (int i = 0; i < n; i++) {
                        int len = (nb == null || (nb[i >>> 6] & (1L << (i & 63))) != 0) ? sl[i] : 0;
                        w.putInt(len);
                        totalBytes += len;
                    }
                    w.putInt(totalBytes);
                    if (totalBytes > 0) {
                        for (int i = 0; i < n; i++) {
                            if (nb == null || (nb[i >>> 6] & (1L << (i & 63))) != 0) {
                                int len = sl[i];
                                if (len > 0) w.putBytes(sb, so[i], len);
                            }
                        }
                    }
                }
            }
        }
    }

    private static void writeOrderedSlice(PosWriter w, ColumnarBuffer buf, DataType[] types,
                                          int[] order, int start, int n) throws IOException {
        w.putInt(n);
        if (n == 0) return;
        int nullWords = (n + 63) >>> 6;
        for (int c = 0; c < types.length; c++) {
            long[] srcNb = buf.nullBits[c];
            if (srcNb != null) {
                w.putByte((byte) 1);
                w.putInt(nullWords);
                long word = -1L;
                int wi = 0;
                for (int i = 0; i < n; i++) {
                    int r = order[start + i];
                    if ((srcNb[r >>> 6] & (1L << (r & 63))) == 0) {
                        word &= ~(1L << (i & 63));
                    }
                    if ((i & 63) == 63) {
                        w.putLong(word);
                        word = -1L;
                        wi++;
                    }
                }
                if (wi < nullWords) {
                    w.putLong(word);
                }
            } else {
                w.putByte((byte) 0);
            }
            switch (types[c]) {
                case INTEGER, DATE -> {
                    int[] arr = buf.intCols[c];
                    for (int i = 0; i < n; i++) w.putInt(arr[order[start + i]]);
                }
                case BIGINT -> {
                    long[] arr = buf.longCols[c];
                    for (int i = 0; i < n; i++) w.putLong(arr[order[start + i]]);
                }
                case DOUBLE -> {
                    double[] arr = buf.doubleCols[c];
                    for (int i = 0; i < n; i++) w.putDouble(arr[order[start + i]]);
                }
                case BOOLEAN -> {
                    byte[] arr = buf.boolCols[c];
                    for (int i = 0; i < n; i++) w.putByte(arr[order[start + i]]);
                }
                case VARCHAR -> {
                    int[] sl = buf.strLengths[c];
                    int[] so = buf.strOffsets[c];
                    byte[] sb = buf.strBytes[c];
                    int totalBytes = 0;
                    for (int i = 0; i < n; i++) {
                        int r = order[start + i];
                        int len = (srcNb == null || (srcNb[r >>> 6] & (1L << (r & 63))) != 0) ? sl[r] : 0;
                        w.putInt(len);
                        totalBytes += len;
                    }
                    w.putInt(totalBytes);
                    if (totalBytes > 0) {
                        for (int i = 0; i < n; i++) {
                            int r = order[start + i];
                            if (srcNb == null || (srcNb[r >>> 6] & (1L << (r & 63))) != 0) {
                                int len = sl[r];
                                if (len > 0) w.putBytes(sb, so[r], len);
                            }
                        }
                    }
                }
            }
        }
    }

    private static void readBlockInto(PosReader r, ColumnarBuffer dst, DataType[] types) throws IOException {
        int n = r.getInt();
        dst.clear();
        if (n == 0) return;
        dst.ensureCapacity(n);
        for (int c = 0; c < types.length; c++) {
            byte hasNulls = r.getByte();
            if (hasNulls != 0) {
                int nullWords = r.getInt();
                int capWords = (Math.max(n, VectorConstants.STANDARD_VECTOR_SIZE) + 63) >>> 6;
                long[] nb = dst.nullBits[c];
                if (nb == null || nb.length < Math.max(nullWords, capWords)) {
                    nb = new long[Math.max(nullWords, capWords)];
                    Arrays.fill(nb, -1L);
                    dst.nullBits[c] = nb;
                }
                for (int i = 0; i < nullWords; i++) {
                    nb[i] = r.getLong();
                }
            } else {
                dst.nullBits[c] = null;
            }
            switch (types[c]) {
                case INTEGER, DATE -> {
                    int[] arr = dst.intCols[c];
                    for (int i = 0; i < n; i++) arr[i] = r.getInt();
                }
                case BIGINT -> {
                    long[] arr = dst.longCols[c];
                    for (int i = 0; i < n; i++) arr[i] = r.getLong();
                }
                case DOUBLE -> {
                    double[] arr = dst.doubleCols[c];
                    for (int i = 0; i < n; i++) arr[i] = r.getDouble();
                }
                case BOOLEAN -> {
                    byte[] arr = dst.boolCols[c];
                    r.getBytes(arr, 0, n);
                }
                case VARCHAR -> {
                    int[] sl = dst.strLengths[c];
                    int[] so = dst.strOffsets[c];
                    int pos = 0;
                    for (int i = 0; i < n; i++) {
                        int len = r.getInt();
                        so[i] = pos;
                        sl[i] = len;
                        pos += len;
                    }
                    int totalBytes = r.getInt();
                    dst.ensureStringCapacity(c, totalBytes);
                    if (totalBytes > 0) {
                        r.getBytes(dst.strBytes[c], 0, totalBytes);
                    }
                    dst.strBytesUsed[c] = totalBytes;
                }
            }
        }
        dst.rowCount = n;
    }

    private static int encodedBlockSize(ColumnarBuffer buf, DataType[] types) {
        int n = buf.rowCount;
        int size = 4; // n
        if (n == 0) return size;
        int nullWords = (n + 63) >>> 6;
        for (int c = 0; c < types.length; c++) {
            size += 1; // hasNulls
            long[] nb = buf.nullBits[c];
            if (nb != null) {
                size += 4 + (nullWords << 3);
            }
            switch (types[c]) {
                case INTEGER, DATE -> size += n << 2;
                case BIGINT, DOUBLE -> size += n << 3;
                case BOOLEAN -> size += n;
                case VARCHAR -> {
                    int[] sl = buf.strLengths[c];
                    int totalBytes = 0;
                    if (nb == null) {
                        for (int i = 0; i < n; i++) totalBytes += sl[i];
                    } else {
                        for (int i = 0; i < n; i++) {
                            if ((nb[i >>> 6] & (1L << (i & 63))) != 0) totalBytes += sl[i];
                        }
                    }
                    size += (n << 2) + 4 + totalBytes;
                }
            }
        }
        return size;
    }

    private static void encodeBlock(ColumnarBuffer buf, DataType[] types, ByteBuffer out) {
        int n = buf.rowCount;
        out.putInt(n);
        if (n == 0) return;
        int nullWords = (n + 63) >>> 6;
        for (int c = 0; c < types.length; c++) {
            long[] nb = buf.nullBits[c];
            if (nb != null) {
                out.put((byte) 1);
                out.putInt(nullWords);
                out.asLongBuffer().put(nb, 0, nullWords);
                out.position(out.position() + (nullWords << 3));
            } else {
                out.put((byte) 0);
            }
            switch (types[c]) {
                case INTEGER, DATE -> {
                    out.asIntBuffer().put(buf.intCols[c], 0, n);
                    out.position(out.position() + (n << 2));
                }
                case BIGINT -> {
                    out.asLongBuffer().put(buf.longCols[c], 0, n);
                    out.position(out.position() + (n << 3));
                }
                case DOUBLE -> {
                    out.asDoubleBuffer().put(buf.doubleCols[c], 0, n);
                    out.position(out.position() + (n << 3));
                }
                case BOOLEAN -> out.put(buf.boolCols[c], 0, n);
                case VARCHAR -> {
                    int[] sl = buf.strLengths[c];
                    int[] so = buf.strOffsets[c];
                    byte[] sb = buf.strBytes[c];
                    int totalBytes = 0;
                    if (nb == null) {
                        out.asIntBuffer().put(sl, 0, n);
                        out.position(out.position() + (n << 2));
                        for (int i = 0; i < n; i++) totalBytes += sl[i];
                        out.putInt(totalBytes);
                        if (totalBytes > 0) {
                            int base = so[0];
                            if (so[n - 1] + sl[n - 1] - base == totalBytes) {
                                out.put(sb, base, totalBytes);
                            } else {
                                for (int i = 0; i < n; i++) {
                                    int len = sl[i];
                                    if (len > 0) out.put(sb, so[i], len);
                                }
                            }
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int len = ((nb[i >>> 6] & (1L << (i & 63))) != 0) ? sl[i] : 0;
                            out.putInt(len);
                            totalBytes += len;
                        }
                        out.putInt(totalBytes);
                        if (totalBytes > 0) {
                            for (int i = 0; i < n; i++) {
                                if ((nb[i >>> 6] & (1L << (i & 63))) != 0) {
                                    int len = sl[i];
                                    if (len > 0) out.put(sb, so[i], len);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private static void decodeBlock(ByteBuffer in, ColumnarBuffer dst, DataType[] types) {
        int n = in.getInt();
        dst.clear();
        if (n == 0) return;
        dst.ensureCapacity(n);
        for (int c = 0; c < types.length; c++) {
            byte hasNulls = in.get();
            if (hasNulls != 0) {
                int nullWords = in.getInt();
                int capWords = (Math.max(n, VectorConstants.STANDARD_VECTOR_SIZE) + 63) >>> 6;
                long[] nb = dst.nullBits[c];
                if (nb == null || nb.length < Math.max(nullWords, capWords)) {
                    nb = new long[Math.max(nullWords, capWords)];
                    Arrays.fill(nb, -1L);
                    dst.nullBits[c] = nb;
                }
                in.asLongBuffer().get(nb, 0, nullWords);
                in.position(in.position() + (nullWords << 3));
            } else {
                dst.nullBits[c] = null;
            }
            switch (types[c]) {
                case INTEGER, DATE -> {
                    in.asIntBuffer().get(dst.intCols[c], 0, n);
                    in.position(in.position() + (n << 2));
                }
                case BIGINT -> {
                    in.asLongBuffer().get(dst.longCols[c], 0, n);
                    in.position(in.position() + (n << 3));
                }
                case DOUBLE -> {
                    in.asDoubleBuffer().get(dst.doubleCols[c], 0, n);
                    in.position(in.position() + (n << 3));
                }
                case BOOLEAN -> in.get(dst.boolCols[c], 0, n);
                case VARCHAR -> {
                    int[] sl = dst.strLengths[c];
                    int[] so = dst.strOffsets[c];
                    in.asIntBuffer().get(sl, 0, n);
                    in.position(in.position() + (n << 2));
                    int pos = 0;
                    for (int i = 0; i < n; i++) {
                        so[i] = pos;
                        pos += sl[i];
                    }
                    int totalBytes = in.getInt();
                    dst.ensureStringCapacity(c, totalBytes);
                    if (totalBytes > 0) {
                        in.get(dst.strBytes[c], 0, totalBytes);
                    }
                    dst.strBytesUsed[c] = totalBytes;
                }
            }
        }
        dst.rowCount = n;
    }

    private static void decodeBlockIntoChunk(ByteBuffer in, DataChunk chunk, DataType[] types, int n) {
        chunk.reset();
        chunk.count = n;
        for (int c = 0; c < types.length; c++) {
            com.duckdbj.vector.ColumnVector v = chunk.vectors[c];
            byte hasNulls = in.get();
            if (hasNulls != 0) {
                int nullWords = in.getInt();
                v.validity.ensureAllocated(Math.max(n, v.capacity));
                v.validity.allValid = false;
                in.asLongBuffer().get(v.validity.bits, 0, nullWords);
                in.position(in.position() + (nullWords << 3));
            }
            switch (types[c]) {
                case INTEGER, DATE -> {
                    in.asIntBuffer().get(((com.duckdbj.vector.IntColumnVector) v).data, 0, n);
                    in.position(in.position() + (n << 2));
                }
                case BIGINT -> {
                    in.asLongBuffer().get(((com.duckdbj.vector.LongColumnVector) v).data, 0, n);
                    in.position(in.position() + (n << 3));
                }
                case DOUBLE -> {
                    in.asDoubleBuffer().get(((com.duckdbj.vector.DoubleColumnVector) v).data, 0, n);
                    in.position(in.position() + (n << 3));
                }
                case BOOLEAN -> in.get(((com.duckdbj.vector.BooleanColumnVector) v).data, 0, n);
                case VARCHAR -> {
                    com.duckdbj.vector.StringColumnVector sv = (com.duckdbj.vector.StringColumnVector) v;
                    sv.isDictionaryEncoded = false;
                    int[] vl = sv.lengths;
                    int[] vo = sv.offsets;
                    in.asIntBuffer().get(vl, 0, n);
                    in.position(in.position() + (n << 2));
                    int pos = 0;
                    for (int i = 0; i < n; i++) {
                        vo[i] = pos;
                        pos += vl[i];
                    }
                    int totalBytes = in.getInt();
                    sv.ensureByteCapacity(totalBytes);
                    if (totalBytes > 0) {
                        in.get(sv.bytes, 0, totalBytes);
                    }
                    sv.bytesUsed = totalBytes;
                }
            }
        }
    }

    private static void decodeBlockAppend(ByteBuffer in, ColumnarBuffer dst, DataType[] types) {
        int n = in.getInt();
        if (n == 0) return;
        int base = dst.rowCount;
        dst.ensureCapacity(base + n);
        for (int c = 0; c < types.length; c++) {
            byte hasNulls = in.get();
            if (hasNulls != 0) {
                int nullWords = in.getInt();
                int needWords = (base + n + 63) >>> 6;
                int capWords = (Math.max(base + n, VectorConstants.STANDARD_VECTOR_SIZE) + 63) >>> 6;
                long[] nb = dst.nullBits[c];
                if (nb == null || nb.length < Math.max(needWords, capWords)) {
                    int newLen = Math.max(needWords, capWords);
                    if (nb == null) {
                        nb = new long[newLen];
                        Arrays.fill(nb, -1L);
                    } else {
                        int oldLen = nb.length;
                        nb = Arrays.copyOf(nb, newLen);
                        Arrays.fill(nb, oldLen, newLen, -1L);
                    }
                    dst.nullBits[c] = nb;
                }
                if ((base & 63) == 0) {
                    int wOff = base >>> 6;
                    in.asLongBuffer().get(nb, wOff, nullWords);
                    in.position(in.position() + (nullWords << 3));
                    int remBits = n & 63;
                    if (remBits != 0 && nullWords > 0) {
                        nb[wOff + nullWords - 1] |= (-1L << remBits);
                    }
                } else {
                    for (int wi = 0; wi < nullWords; wi++) {
                        long w = in.getLong();
                        if (w != -1L) {
                            int rowBase = wi << 6;
                            long inv = ~w;
                            while (inv != 0L) {
                                int bit = Long.numberOfTrailingZeros(inv);
                                int i = rowBase + bit;
                                if (i >= n) break;
                                int abs = base + i;
                                nb[abs >>> 6] &= ~(1L << (abs & 63));
                                inv &= (inv - 1L);
                            }
                        }
                    }
                }
            }
            switch (types[c]) {
                case INTEGER, DATE -> {
                    in.asIntBuffer().get(dst.intCols[c], base, n);
                    in.position(in.position() + (n << 2));
                }
                case BIGINT -> {
                    in.asLongBuffer().get(dst.longCols[c], base, n);
                    in.position(in.position() + (n << 3));
                }
                case DOUBLE -> {
                    in.asDoubleBuffer().get(dst.doubleCols[c], base, n);
                    in.position(in.position() + (n << 3));
                }
                case BOOLEAN -> in.get(dst.boolCols[c], base, n);
                case VARCHAR -> {
                    int[] sl = dst.strLengths[c];
                    int[] so = dst.strOffsets[c];
                    in.asIntBuffer().get(sl, base, n);
                    in.position(in.position() + (n << 2));
                    int byteBase = dst.strBytesUsed[c];
                    int pos = byteBase;
                    for (int i = 0; i < n; i++) {
                        so[base + i] = pos;
                        pos += sl[base + i];
                    }
                    int totalBytes = in.getInt();
                    dst.ensureStringCapacity(c, byteBase + totalBytes);
                    if (totalBytes > 0) {
                        in.get(dst.strBytes[c], byteBase, totalBytes);
                    }
                    dst.strBytesUsed[c] = byteBase + totalBytes;
                }
            }
        }
        dst.rowCount = base + n;
    }

    public static final class PartitionedSpillFile implements AutoCloseable {
        private final DataType[] types;
        private final Path tempPath;
        private final FileChannel ch;
        private final ExecutionContext ctx;
        private final List<long[]>[] partBlocks;
        private final int[] partRowCounts;
        private final long[] partTotalBytes;
        private final long[][] partStrBytes;
        private final ReentrantReadWriteLock rwLock = new ReentrantReadWriteLock();
        private long writePos;
        private volatile boolean closed;

        @SuppressWarnings("unchecked")
        PartitionedSpillFile(int numPartitions, DataType[] types, Path tempPath, FileChannel ch, ExecutionContext ctx) {
            this.types = types;
            this.tempPath = tempPath;
            this.ch = ch;
            this.ctx = ctx;
            this.partBlocks = new List[numPartitions];
            this.partRowCounts = new int[numPartitions];
            this.partTotalBytes = new long[numPartitions];
            this.partStrBytes = new long[numPartitions][types.length];
            for (int i = 0; i < numPartitions; i++) {
                this.partBlocks[i] = new ArrayList<>();
            }
        }

        public Path tempPath() {
            return tempPath;
        }

        public synchronized int partitionRowCount(int p) {
            return partRowCounts[p];
        }

        public synchronized long partitionBytes(int p) {
            return partTotalBytes[p];
        }

        public synchronized int partitionStrBytes(int p, int col) {
            return (int) Math.min(Integer.MAX_VALUE - 16L, partStrBytes[p][col]);
        }

        public long appendPartition(int p, ColumnarBuffer buf) {
            if (buf.rowCount == 0) return 0L;
            // Encode block lock-free into worker's thread-local ByteBuffer
            int len = encodedBlockSize(buf, types);
            ByteBuffer bb = acquireTlsBuffer(len);
            encodeBlock(buf, types, bb);
            bb.flip();

            rwLock.readLock().lock();
            try {
                long start;
                synchronized (this) {
                    if (closed) throw new IllegalStateException("PartitionedSpillFile already closed");
                    start = writePos;
                    writePos += len;
                    partBlocks[p].add(new long[]{start, len});
                    partRowCounts[p] += buf.rowCount;
                    partTotalBytes[p] += len;
                    for (int c = 0; c < types.length; c++) {
                        if (types[c] == DataType.VARCHAR) {
                            partStrBytes[p][c] += buf.strBytesUsed[c];
                        }
                    }
                }
                long pos = start;
                while (bb.hasRemaining()) {
                    int n = ch.write(bb, pos);
                    pos += n;
                }
                if (ctx != null) ctx.recordSpillBytes(len);
                return len;
            } catch (IOException e) {
                throw new UncheckedIOException("Failed spilling partition " + p, e);
            } finally {
                rwLock.readLock().unlock();
            }
        }

        public boolean hasPartitionData(int p) {
            List<long[]> blocks = partBlocks[p];
            return blocks != null && !blocks.isEmpty();
        }

        private ByteBuffer readBlockAt(int p, long off, int len, ByteBuffer readBuf) throws IOException {
            if (readBuf == null || readBuf.capacity() < len) {
                readBuf = ByteBuffer.allocate(Math.max(IO_BUF_BYTES, len)).order(ByteOrder.LITTLE_ENDIAN);
            }
            readBuf.clear().limit(len);
            long pos = off;
            while (readBuf.hasRemaining()) {
                int n = ch.read(readBuf, pos);
                if (n < 0) {
                    throw new IOException("Unexpected EOF reading spilled partition " + p + " at offset " + pos);
                }
                pos += n;
            }
            readBuf.flip();
            return readBuf;
        }

        public void readPartition(int p, Consumer<ColumnarBuffer> blockConsumer) {
            List<long[]> blocks;
            synchronized (this) {
                List<long[]> src = partBlocks[p];
                if (src == null || src.isEmpty()) return;
                blocks = new ArrayList<>(src);
            }
            rwLock.readLock().lock();
            try {
                if (closed) return;
                ByteBuffer readBuf = ByteBuffer.allocate(IO_BUF_BYTES).order(ByteOrder.LITTLE_ENDIAN);
                ColumnarBuffer dst = new ColumnarBuffer(types, VectorConstants.STANDARD_VECTOR_SIZE);
                for (int i = 0; i < blocks.size(); i++) {
                    long[] blk = blocks.get(i);
                    readBuf = readBlockAt(p, blk[0], (int) blk[1], readBuf);
                    decodeBlock(readBuf, dst, types);
                    if (dst.rowCount > 0) {
                        blockConsumer.accept(dst);
                    }
                }
            } catch (IOException e) {
                throw new UncheckedIOException("Failed reading spilled partition " + p, e);
            } finally {
                rwLock.readLock().unlock();
            }
        }

        public void readPartitionInto(int p, ColumnarBuffer dst, ByteBuffer[] readBufHolder) {
            List<long[]> blocks;
            int totalRows;
            int[] strTotals = new int[types.length];
            synchronized (this) {
                List<long[]> src = partBlocks[p];
                if (src == null || src.isEmpty()) return;
                blocks = new ArrayList<>(src);
                totalRows = partRowCounts[p];
                for (int c = 0; c < types.length; c++) {
                    if (types[c] == DataType.VARCHAR) {
                        strTotals[c] = (int) Math.min(Integer.MAX_VALUE - 16L, partStrBytes[p][c]);
                    }
                }
            }
            rwLock.readLock().lock();
            try {
                if (closed) return;
                ByteBuffer readBuf = readBufHolder[0];
                dst.ensureCapacity(dst.rowCount + totalRows);
                for (int c = 0; c < types.length; c++) {
                    if (types[c] == DataType.VARCHAR && strTotals[c] > 0) {
                        dst.ensureStringCapacity(c, dst.strBytesUsed[c] + strTotals[c]);
                    }
                }
                for (int i = 0; i < blocks.size(); i++) {
                    long[] blk = blocks.get(i);
                    readBuf = readBlockAt(p, blk[0], (int) blk[1], readBuf);
                    decodeBlockAppend(readBuf, dst, types);
                }
                readBufHolder[0] = readBuf;
            } catch (IOException e) {
                throw new UncheckedIOException("Failed reading spilled partition " + p, e);
            } finally {
                rwLock.readLock().unlock();
            }
        }

        public void readPartitionAsChunks(int p, DataChunk chunk, ByteBuffer[] readBufHolder,
                                          Consumer<DataChunk> chunkConsumer) {
            List<long[]> blocks;
            synchronized (this) {
                List<long[]> src = partBlocks[p];
                if (src == null || src.isEmpty()) return;
                blocks = new ArrayList<>(src);
            }
            rwLock.readLock().lock();
            try {
                if (closed) return;
                ByteBuffer readBuf = readBufHolder[0];
                ColumnarBuffer fallback = null;
                int vecCap = chunk.vectors.length > 0 ? chunk.vectors[0].capacity : VectorConstants.STANDARD_VECTOR_SIZE;
                for (int i = 0; i < blocks.size(); i++) {
                    long[] blk = blocks.get(i);
                    readBuf = readBlockAt(p, blk[0], (int) blk[1], readBuf);
                    int n = readBuf.getInt(0);
                    if (n == 0) continue;
                    if (n <= vecCap) {
                        readBuf.position(4);
                        decodeBlockIntoChunk(readBuf, chunk, types, n);
                        chunkConsumer.accept(chunk);
                    } else {
                        if (fallback == null) {
                            fallback = new ColumnarBuffer(types, n);
                        }
                        decodeBlock(readBuf, fallback, types);
                        fallback.emitToConsumer(chunkConsumer::accept, chunk);
                    }
                }
                readBufHolder[0] = readBuf;
            } catch (IOException e) {
                throw new UncheckedIOException("Failed reading spilled partition " + p, e);
            } finally {
                rwLock.readLock().unlock();
            }
        }

        @Override
        public void close() {
            rwLock.writeLock().lock();
            try {
                if (closed) return;
                closed = true;
                try {
                    ch.close();
                } catch (IOException ignored) {
                } finally {
                    try {
                        Files.deleteIfExists(tempPath);
                    } catch (IOException ignored) {
                    }
                }
            } finally {
                rwLock.writeLock().unlock();
            }
        }
    }

    private static int encodedOrderedSliceSize(ColumnarBuffer buf, DataType[] types,
                                               int[] order, int start, int n) {
        int size = 4; // n
        if (n == 0) return size;
        int nullWords = (n + 63) >>> 6;
        for (int c = 0; c < types.length; c++) {
            size += 1; // hasNulls
            long[] srcNb = buf.nullBits[c];
            if (srcNb != null) {
                size += 4 + (nullWords << 3);
            }
            switch (types[c]) {
                case INTEGER, DATE -> size += n << 2;
                case BIGINT, DOUBLE -> size += n << 3;
                case BOOLEAN -> size += n;
                case VARCHAR -> {
                    int[] sl = buf.strLengths[c];
                    int totalBytes = 0;
                    if (srcNb == null) {
                        for (int i = 0; i < n; i++) totalBytes += sl[order[start + i]];
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = order[start + i];
                            if ((srcNb[r >>> 6] & (1L << (r & 63))) != 0) totalBytes += sl[r];
                        }
                    }
                    size += (n << 2) + 4 + totalBytes;
                }
            }
        }
        return size;
    }

    private static void encodeOrderedSlice(ColumnarBuffer buf, DataType[] types,
                                           int[] order, int start, int n, ByteBuffer out) {
        out.putInt(n);
        if (n == 0) return;
        int nullWords = (n + 63) >>> 6;
        for (int c = 0; c < types.length; c++) {
            long[] srcNb = buf.nullBits[c];
            if (srcNb != null) {
                out.put((byte) 1);
                out.putInt(nullWords);
                long word = -1L;
                int wi = 0;
                for (int i = 0; i < n; i++) {
                    int r = order[start + i];
                    if ((srcNb[r >>> 6] & (1L << (r & 63))) == 0) {
                        word &= ~(1L << (i & 63));
                    }
                    if ((i & 63) == 63) {
                        out.putLong(word);
                        word = -1L;
                        wi++;
                    }
                }
                if (wi < nullWords) {
                    out.putLong(word);
                }
            } else {
                out.put((byte) 0);
            }
            switch (types[c]) {
                case INTEGER, DATE -> {
                    int[] arr = buf.intCols[c];
                    for (int i = 0; i < n; i++) out.putInt(arr[order[start + i]]);
                }
                case BIGINT -> {
                    long[] arr = buf.longCols[c];
                    for (int i = 0; i < n; i++) out.putLong(arr[order[start + i]]);
                }
                case DOUBLE -> {
                    double[] arr = buf.doubleCols[c];
                    for (int i = 0; i < n; i++) out.putDouble(arr[order[start + i]]);
                }
                case BOOLEAN -> {
                    byte[] arr = buf.boolCols[c];
                    for (int i = 0; i < n; i++) out.put(arr[order[start + i]]);
                }
                case VARCHAR -> {
                    int[] sl = buf.strLengths[c];
                    int[] so = buf.strOffsets[c];
                    byte[] sb = buf.strBytes[c];
                    int totalBytes = 0;
                    if (srcNb == null) {
                        for (int i = 0; i < n; i++) {
                            int len = sl[order[start + i]];
                            out.putInt(len);
                            totalBytes += len;
                        }
                        out.putInt(totalBytes);
                        if (totalBytes > 0) {
                            for (int i = 0; i < n; i++) {
                                int r = order[start + i];
                                int len = sl[r];
                                if (len > 0) out.put(sb, so[r], len);
                            }
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = order[start + i];
                            int len = ((srcNb[r >>> 6] & (1L << (r & 63))) != 0) ? sl[r] : 0;
                            out.putInt(len);
                            totalBytes += len;
                        }
                        out.putInt(totalBytes);
                        if (totalBytes > 0) {
                            for (int i = 0; i < n; i++) {
                                int r = order[start + i];
                                if ((srcNb[r >>> 6] & (1L << (r & 63))) != 0) {
                                    int len = sl[r];
                                    if (len > 0) out.put(sb, so[r], len);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    public static final class RunSpillFile implements AutoCloseable {
        private final DataType[] types;
        private final Path tempPath;
        private final FileChannel ch;
        private final ExecutionContext ctx;
        private final List<RunMeta> runs = new ArrayList<>();
        private final ReentrantReadWriteLock rwLock = new ReentrantReadWriteLock();
        private long writePos;
        private volatile boolean closed;

        RunSpillFile(DataType[] types, Path tempPath, FileChannel ch, ExecutionContext ctx) {
            this.types = types;
            this.tempPath = tempPath;
            this.ch = ch;
            this.ctx = ctx;
        }

        public Path tempPath() {
            return tempPath;
        }

        public synchronized List<RunMeta> runs() {
            return new ArrayList<>(runs);
        }

        public RunMeta appendSortedRun(ColumnarBuffer buf, int[] order, int start, int count) {
            List<long[]> blocks = new ArrayList<>((count + SORT_BLOCK_ROWS - 1) / SORT_BLOCK_ROWS);
            long totalWritten = 0L;
            int off = 0;
            try {
                while (off < count) {
                    int blk = Math.min(SORT_BLOCK_ROWS, count - off);
                    int len = encodedOrderedSliceSize(buf, types, order, start + off, blk);
                    ByteBuffer bb = acquireTlsBuffer(len);
                    encodeOrderedSlice(buf, types, order, start + off, blk, bb);
                    bb.flip();

                    rwLock.readLock().lock();
                    try {
                        long blockStart;
                        synchronized (this) {
                            if (closed) throw new IllegalStateException("RunSpillFile already closed");
                            blockStart = writePos;
                            writePos += len;
                        }
                        long pos = blockStart;
                        while (bb.hasRemaining()) {
                            int n = ch.write(bb, pos);
                            pos += n;
                        }
                        blocks.add(new long[]{blockStart, len});
                        totalWritten += len;
                    } finally {
                        rwLock.readLock().unlock();
                    }
                    off += blk;
                }
                RunMeta meta = new RunMeta(blocks, totalWritten, count);
                synchronized (this) {
                    if (closed) throw new IllegalStateException("RunSpillFile already closed");
                    runs.add(meta);
                }
                if (ctx != null) ctx.recordSpillBytes(totalWritten);
                return meta;
            } catch (IOException e) {
                throw new UncheckedIOException("Failed spilling sorted run", e);
            }
        }

        public RunChunkReader openRunReader(RunMeta run) {
            return new RunChunkReader(ch, rwLock, types, run.blocks());
        }

        @Override
        public void close() {
            rwLock.writeLock().lock();
            try {
                if (closed) return;
                closed = true;
                try {
                    ch.close();
                } catch (IOException ignored) {
                } finally {
                    try {
                        Files.deleteIfExists(tempPath);
                    } catch (IOException ignored) {
                    }
                }
            } finally {
                rwLock.writeLock().unlock();
            }
        }
    }

    public static final class RunChunkReader implements AutoCloseable {
        private final FileChannel ch;
        private final ReentrantReadWriteLock rwLock;
        private final DataType[] types;
        private final List<long[]> blocks;
        private int blockIdx;
        private ByteBuffer readBuf = ByteBuffer.allocate(IO_BUF_BYTES).order(ByteOrder.LITTLE_ENDIAN);

        RunChunkReader(FileChannel ch, ReentrantReadWriteLock rwLock, DataType[] types, List<long[]> blocks) {
            this.ch = ch;
            this.rwLock = rwLock;
            this.types = types;
            this.blocks = blocks;
        }

        public boolean nextBlock(ColumnarBuffer dst) {
            if (blockIdx >= blocks.size()) {
                return false;
            }
            long[] blk = blocks.get(blockIdx++);
            long off = blk[0];
            int len = (int) blk[1];
            rwLock.readLock().lock();
            try {
                if (readBuf.capacity() < len) {
                    readBuf = ByteBuffer.allocate(len).order(ByteOrder.LITTLE_ENDIAN);
                }
                readBuf.clear().limit(len);
                long pos = off;
                while (readBuf.hasRemaining()) {
                    int n = ch.read(readBuf, pos);
                    if (n < 0) {
                        throw new IOException("Unexpected EOF reading sorted run block at offset " + pos);
                    }
                    pos += n;
                }
                readBuf.flip();
                decodeBlock(readBuf, dst, types);
                return dst.rowCount > 0;
            } catch (IOException e) {
                throw new UncheckedIOException("Failed reading sorted run block", e);
            } finally {
                rwLock.readLock().unlock();
            }
        }

        @Override
        public void close() {
            // Backing FileChannel is owned and closed by RunSpillFile
        }
    }
}
