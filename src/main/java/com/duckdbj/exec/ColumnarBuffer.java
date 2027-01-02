package com.duckdbj.exec;

import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import com.duckdbj.vector.BooleanColumnVector;
import com.duckdbj.vector.ColumnVector;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.DoubleColumnVector;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.StringColumnVector;
import com.duckdbj.vector.VectorConstants;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

/**
 * Growable Structure-of-Arrays (SoA) columnar buffer for materializing intermediate
 * pipeline results (HashJoin build payloads, Sort buffers, QueryResults) with zero boxing.
 */
public final class ColumnarBuffer {
    private static final byte[] EMPTY_BYTES = new byte[0];

    public final DataType[] types;
    public final int[][] intCols;
    public final long[][] longCols;
    public final double[][] doubleCols;
    public final byte[][] boolCols;
    public final byte[][] strBytes;
    public final int[][] strOffsets;
    public final int[][] strLengths;
    public final int[] strBytesUsed;
    public final long[][] nullBits; // null per col if all valid
    public int rowCount;
    private int capacity;

    public ColumnarBuffer(DataType[] types, int initialCapacity) {
        this(types, initialCapacity, true);
    }

    public ColumnarBuffer(DataType[] types, int initialCapacity, boolean allocStringBytes) {
        this.types = types;
        int n = types.length;
        this.capacity = Math.max(16, initialCapacity);
        this.intCols = new int[n][];
        this.longCols = new long[n][];
        this.doubleCols = new double[n][];
        this.boolCols = new byte[n][];
        this.strBytes = new byte[n][];
        this.strOffsets = new int[n][];
        this.strLengths = new int[n][];
        this.strBytesUsed = new int[n];
        this.nullBits = new long[n][];
        for (int i = 0; i < n; i++) {
            switch (types[i]) {
                case INTEGER, DATE -> intCols[i] = new int[capacity];
                case BIGINT -> longCols[i] = new long[capacity];
                case DOUBLE -> doubleCols[i] = new double[capacity];
                case BOOLEAN -> boolCols[i] = new byte[capacity];
                case VARCHAR -> {
                    strOffsets[i] = new int[capacity];
                    strLengths[i] = new int[capacity];
                    strBytes[i] = allocStringBytes ? new byte[Math.max(64, capacity * 12)] : EMPTY_BYTES;
                }
            }
        }
    }

    private ColumnarBuffer(DataType[] types, int capacity, Void shellMarker) {
        this.types = types;
        int n = types.length;
        this.capacity = capacity;
        this.intCols = new int[n][];
        this.longCols = new long[n][];
        this.doubleCols = new double[n][];
        this.boolCols = new byte[n][];
        this.strBytes = new byte[n][];
        this.strOffsets = new int[n][];
        this.strLengths = new int[n][];
        this.strBytesUsed = new int[n];
        this.nullBits = new long[n][];
    }

    /** Allocates only the outer column-array shells so callers can populate columns one by one. */
    static ColumnarBuffer emptyShell(DataType[] types, int capacity) {
        return new ColumnarBuffer(types, Math.max(16, capacity), (Void) null);
    }

    public ColumnarBuffer(DataType[] types) {
        this(types, 1024, true);
    }

    public void ensureCapacity(int needed) {
        if (needed <= capacity) return;
        int newCap = Math.max(needed, capacity * 2);
        for (int i = 0; i < types.length; i++) {
            switch (types[i]) {
                case INTEGER, DATE -> intCols[i] = Arrays.copyOf(intCols[i], newCap);
                case BIGINT -> longCols[i] = Arrays.copyOf(longCols[i], newCap);
                case DOUBLE -> doubleCols[i] = Arrays.copyOf(doubleCols[i], newCap);
                case BOOLEAN -> boolCols[i] = Arrays.copyOf(boolCols[i], newCap);
                case VARCHAR -> {
                    strOffsets[i] = Arrays.copyOf(strOffsets[i], newCap);
                    strLengths[i] = Arrays.copyOf(strLengths[i], newCap);
                }
            }
            if (nullBits[i] != null) {
                int oldLen = nullBits[i].length;
                int newWords = (newCap + 63) >>> 6;
                if (newWords > oldLen) {
                    nullBits[i] = Arrays.copyOf(nullBits[i], newWords);
                    Arrays.fill(nullBits[i], oldLen, newWords, -1L);
                }
            }
        }
        capacity = newCap;
    }

    public void setNull(int col, int row) {
        if (nullBits[col] == null) {
            int words = (capacity + 63) >>> 6;
            nullBits[col] = new long[words];
            Arrays.fill(nullBits[col], -1L);
        }
        nullBits[col][row >>> 6] &= ~(1L << (row & 63));
    }

    public boolean isValid(int col, int row) {
        long[] nb = nullBits[col];
        return nb == null || (nb[row >>> 6] & (1L << (row & 63))) != 0;
    }

    public void clear() {
        this.rowCount = 0;
        Arrays.fill(this.strBytesUsed, 0);
        for (int c = 0; c < nullBits.length; c++) {
            if (nullBits[c] != null) {
                Arrays.fill(nullBits[c], -1L);
            }
        }
    }

    public void ensureStringCapacity(int col, int neededBytes) {
        byte[] buf = strBytes[col];
        if (neededBytes > buf.length) {
            int nextCap = buf.length == 0 ? 1024 : buf.length * 2;
            strBytes[col] = Arrays.copyOf(buf, Math.max(neededBytes, nextCap));
        }
    }

    public void appendRowFrom(ColumnarBuffer src, int srcRow) {
        int dstRow = rowCount;
        ensureCapacity(dstRow + 1);
        for (int c = 0; c < types.length; c++) {
            if (!src.isValid(c, srcRow)) {
                setNull(c, dstRow);
                if (types[c] == DataType.VARCHAR) {
                    strOffsets[c][dstRow] = strBytesUsed[c];
                    strLengths[c][dstRow] = 0;
                }
                continue;
            }
            switch (types[c]) {
                case INTEGER, DATE -> intCols[c][dstRow] = src.intCols[c][srcRow];
                case BIGINT -> longCols[c][dstRow] = src.longCols[c][srcRow];
                case DOUBLE -> doubleCols[c][dstRow] = src.doubleCols[c][srcRow];
                case BOOLEAN -> boolCols[c][dstRow] = src.boolCols[c][srcRow];
                case VARCHAR -> appendStringRaw(
                        c, dstRow, src.strBytes[c], src.strOffsets[c][srcRow], src.strLengths[c][srcRow]);
            }
        }
        rowCount = dstRow + 1;
    }

    public long estimatedBytes() {
        long b = 64L;
        for (int c = 0; c < types.length; c++) {
            b += switch (types[c]) {
                case INTEGER, DATE -> (long) rowCount * 4L;
                case BIGINT, DOUBLE -> (long) rowCount * 8L;
                case BOOLEAN -> rowCount;
                case VARCHAR -> (long) rowCount * 8L + strBytesUsed[c];
            };
            if (nullBits[c] != null) {
                b += (long) ((rowCount + 63) >>> 6) * 8L;
            }
        }
        return b;
    }

    public void appendChunk(DataChunk chunk) {
        int n = chunk.size();
        if (n == 0) return;
        int base = rowCount;
        ensureCapacity(base + n);
        SelectionVector sel = chunk.sel;
        int[] idx = sel != null ? sel.indices : null;

        for (int c = 0; c < types.length; c++) {
            ColumnVector v = chunk.vectors[c];
            boolean allValid = v.validity.allValid;
            switch (types[c]) {
                case INTEGER, DATE -> {
                    int[] src = ((IntColumnVector) v).data;
                    int[] dst = intCols[c];
                    if (sel == null && allValid) {
                        System.arraycopy(src, 0, dst, base, n);
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            dst[base + i] = src[r];
                            if (!allValid && !v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case BIGINT -> {
                    long[] src = ((LongColumnVector) v).data;
                    long[] dst = longCols[c];
                    if (sel == null && allValid) {
                        System.arraycopy(src, 0, dst, base, n);
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            dst[base + i] = src[r];
                            if (!allValid && !v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case DOUBLE -> {
                    double[] src = ((DoubleColumnVector) v).data;
                    double[] dst = doubleCols[c];
                    if (sel == null && allValid) {
                        System.arraycopy(src, 0, dst, base, n);
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            dst[base + i] = src[r];
                            if (!allValid && !v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case BOOLEAN -> {
                    byte[] src = ((BooleanColumnVector) v).data;
                    byte[] dst = boolCols[c];
                    if (sel == null && allValid) {
                        System.arraycopy(src, 0, dst, base, n);
                    } else {
                        for (int i = 0; i < n; i++) {
                            int r = idx != null ? idx[i] : i;
                            dst[base + i] = src[r];
                            if (!allValid && !v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case VARCHAR -> {
                    StringColumnVector sv = (StringColumnVector) v;
                    for (int i = 0; i < n; i++) {
                        int r = idx != null ? idx[i] : i;
                        if (!allValid && !sv.validity.isValid(r)) {
                            setNull(c, base + i);
                            strOffsets[c][base + i] = strBytesUsed[c];
                            strLengths[c][base + i] = 0;
                        } else {
                            byte[] srcB = sv.getBytesRef(r);
                            int off = sv.getOffset(r);
                            int len = sv.getLength(r);
                            appendStringRaw(c, base + i, srcB, off, len);
                        }
                    }
                }
            }
        }
        rowCount = base + n;
    }

    public void appendStringRaw(int col, int row, byte[] src, int off, int len) {
        int pos = strBytesUsed[col];
        byte[] buf = strBytes[col];
        if (pos + len > buf.length) {
            int nextCap = buf.length == 0 ? 1024 : buf.length * 2;
            buf = Arrays.copyOf(buf, Math.max(pos + len, nextCap));
            strBytes[col] = buf;
        }
        System.arraycopy(src, off, buf, pos, len);
        strOffsets[col][row] = pos;
        strLengths[col][row] = len;
        strBytesUsed[col] = pos + len;
    }

    public void appendFrom(ColumnarBuffer other) {
        int n = other.rowCount;
        if (n == 0) return;
        int base = rowCount;
        ensureCapacity(base + n);
        for (int c = 0; c < types.length; c++) {
            switch (types[c]) {
                case INTEGER, DATE -> System.arraycopy(other.intCols[c], 0, intCols[c], base, n);
                case BIGINT -> System.arraycopy(other.longCols[c], 0, longCols[c], base, n);
                case DOUBLE -> System.arraycopy(other.doubleCols[c], 0, doubleCols[c], base, n);
                case BOOLEAN -> System.arraycopy(other.boolCols[c], 0, boolCols[c], base, n);
                case VARCHAR -> {
                    int ob = other.strBytesUsed[c];
                    int pos = strBytesUsed[c];
                    if (pos + ob > strBytes[c].length) {
                        int nextCap = strBytes[c].length == 0 ? 1024 : strBytes[c].length * 2;
                        strBytes[c] = Arrays.copyOf(strBytes[c], Math.max(pos + ob, nextCap));
                    }
                    System.arraycopy(other.strBytes[c], 0, strBytes[c], pos, ob);
                    for (int i = 0; i < n; i++) {
                        strOffsets[c][base + i] = other.strOffsets[c][i] + pos;
                        strLengths[c][base + i] = other.strLengths[c][i];
                    }
                    strBytesUsed[c] = pos + ob;
                }
            }
            if (other.nullBits[c] != null) {
                for (int i = 0; i < n; i++) {
                    if (!other.isValid(c, i)) setNull(c, base + i);
                }
            }
        }
        rowCount = base + n;
    }

    public void copyRowToVector(int col, int srcRow, ColumnVector dst, int dstRow) {
        if (!isValid(col, srcRow)) {
            dst.validity.setNull(dstRow, dst.capacity);
            return;
        }
        switch (types[col]) {
            case INTEGER, DATE -> ((IntColumnVector) dst).data[dstRow] = intCols[col][srcRow];
            case BIGINT -> ((LongColumnVector) dst).data[dstRow] = longCols[col][srcRow];
            case DOUBLE -> ((DoubleColumnVector) dst).data[dstRow] = doubleCols[col][srcRow];
            case BOOLEAN -> ((BooleanColumnVector) dst).data[dstRow] = boolCols[col][srcRow];
            case VARCHAR -> ((StringColumnVector) dst).setString(dstRow, strBytes[col], strOffsets[col][srcRow], strLengths[col][srcRow]);
        }
    }

    public void copyRowFromChunk(DataChunk chunk, int srcRow, int dstRow) {
        for (int c = 0; c < types.length; c++) {
            ColumnVector v = chunk.vectors[c];
            if (!v.validity.isValid(srcRow)) {
                setNull(c, dstRow);
                continue;
            }
            switch (types[c]) {
                case INTEGER, DATE -> intCols[c][dstRow] = ((IntColumnVector) v).data[srcRow];
                case BIGINT -> longCols[c][dstRow] = ((LongColumnVector) v).data[srcRow];
                case DOUBLE -> doubleCols[c][dstRow] = ((DoubleColumnVector) v).data[srcRow];
                case BOOLEAN -> boolCols[c][dstRow] = ((BooleanColumnVector) v).data[srcRow];
                case VARCHAR -> {
                    StringColumnVector sv = (StringColumnVector) v;
                    appendStringRaw(c, dstRow, sv.getBytesRef(srcRow), sv.getOffset(srcRow), sv.getLength(srcRow));
                }
            }
        }
    }

    public void appendRows(DataChunk chunk, int[] rowIndices, int off, int cnt) {
        if (cnt <= 0) return;
        int base = rowCount;
        ensureCapacity(base + cnt);
        for (int c = 0; c < types.length; c++) {
            ColumnVector v = chunk.vectors[c];
            boolean allValid = v.validity.allValid;
            switch (types[c]) {
                case INTEGER, DATE -> {
                    int[] src = ((IntColumnVector) v).data;
                    int[] dst = intCols[c];
                    if (allValid) {
                        for (int i = 0; i < cnt; i++) dst[base + i] = src[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            dst[base + i] = src[r];
                            if (!v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case BIGINT -> {
                    long[] src = ((LongColumnVector) v).data;
                    long[] dst = longCols[c];
                    if (allValid) {
                        for (int i = 0; i < cnt; i++) dst[base + i] = src[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            dst[base + i] = src[r];
                            if (!v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case DOUBLE -> {
                    double[] src = ((DoubleColumnVector) v).data;
                    double[] dst = doubleCols[c];
                    if (allValid) {
                        for (int i = 0; i < cnt; i++) dst[base + i] = src[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            dst[base + i] = src[r];
                            if (!v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case BOOLEAN -> {
                    byte[] src = ((BooleanColumnVector) v).data;
                    byte[] dst = boolCols[c];
                    if (allValid) {
                        for (int i = 0; i < cnt; i++) dst[base + i] = src[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            dst[base + i] = src[r];
                            if (!v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case VARCHAR -> {
                    StringColumnVector sv = (StringColumnVector) v;
                    int[] dstOff = strOffsets[c];
                    int[] dstLen = strLengths[c];
                    int pos = strBytesUsed[c];
                    if (sv.isDictionaryEncoded) {
                        byte[][] dv = sv.dictValues;
                        int[] codes = sv.dictCodes;
                        int addBytes = 0;
                        if (allValid) {
                            for (int i = 0; i < cnt; i++) addBytes += dv[codes[rowIndices[off + i]]].length;
                        } else {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                if (sv.validity.isValid(r)) addBytes += dv[codes[r]].length;
                            }
                        }
                        byte[] dst = strBytes[c];
                        if (pos + addBytes > dst.length) {
                            int nextCap = dst.length == 0 ? 1024 : dst.length * 2;
                            dst = Arrays.copyOf(dst, Math.max(pos + addBytes, nextCap));
                            strBytes[c] = dst;
                        }
                        if (allValid) {
                            for (int i = 0; i < cnt; i++) {
                                byte[] sb = dv[codes[rowIndices[off + i]]];
                                int l = sb.length;
                                System.arraycopy(sb, 0, dst, pos, l);
                                dstOff[base + i] = pos;
                                dstLen[base + i] = l;
                                pos += l;
                            }
                        } else {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                if (!sv.validity.isValid(r)) {
                                    setNull(c, base + i);
                                    dstOff[base + i] = pos;
                                    dstLen[base + i] = 0;
                                } else {
                                    byte[] sb = dv[codes[r]];
                                    int l = sb.length;
                                    System.arraycopy(sb, 0, dst, pos, l);
                                    dstOff[base + i] = pos;
                                    dstLen[base + i] = l;
                                    pos += l;
                                }
                            }
                        }
                    } else {
                        byte[] srcB = sv.bytes;
                        int[] srcOff = sv.offsets;
                        int[] srcLen = sv.lengths;
                        int addBytes = 0;
                        if (allValid) {
                            for (int i = 0; i < cnt; i++) addBytes += srcLen[rowIndices[off + i]];
                        } else {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                if (sv.validity.isValid(r)) addBytes += srcLen[r];
                            }
                        }
                        byte[] dst = strBytes[c];
                        if (pos + addBytes > dst.length) {
                            int nextCap = dst.length == 0 ? 1024 : dst.length * 2;
                            dst = Arrays.copyOf(dst, Math.max(pos + addBytes, nextCap));
                            strBytes[c] = dst;
                        }
                        if (allValid) {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                int l = srcLen[r];
                                System.arraycopy(srcB, srcOff[r], dst, pos, l);
                                dstOff[base + i] = pos;
                                dstLen[base + i] = l;
                                pos += l;
                            }
                        } else {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                if (!sv.validity.isValid(r)) {
                                    setNull(c, base + i);
                                    dstOff[base + i] = pos;
                                    dstLen[base + i] = 0;
                                } else {
                                    int l = srcLen[r];
                                    System.arraycopy(srcB, srcOff[r], dst, pos, l);
                                    dstOff[base + i] = pos;
                                    dstLen[base + i] = l;
                                    pos += l;
                                }
                            }
                        }
                    }
                    strBytesUsed[c] = pos;
                }
            }
        }
        rowCount = base + cnt;
    }

    /**
     * Gathers {@code cnt} rows from {@code src} at {@code rowIndices[off .. off + cnt)} using
     * tight column-by-column typed loops (all 6 {@link DataType}s + NULL bits + pre-sized strings).
     */
    public void appendFromIndices(ColumnarBuffer src, int[] rowIndices, int off, int cnt) {
        if (cnt <= 0) return;
        int base = rowCount;
        ensureCapacity(base + cnt);
        for (int c = 0; c < types.length; c++) {
            long[] snb = src.nullBits[c];
            boolean hasNulls = (snb != null);
            switch (types[c]) {
                case INTEGER, DATE -> {
                    int[] s = src.intCols[c];
                    int[] d = intCols[c];
                    if (!hasNulls) {
                        for (int i = 0; i < cnt; i++) d[base + i] = s[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            d[base + i] = s[r];
                            if ((snb[r >>> 6] & (1L << (r & 63))) == 0) setNull(c, base + i);
                        }
                    }
                }
                case BIGINT -> {
                    long[] s = src.longCols[c];
                    long[] d = longCols[c];
                    if (!hasNulls) {
                        for (int i = 0; i < cnt; i++) d[base + i] = s[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            d[base + i] = s[r];
                            if ((snb[r >>> 6] & (1L << (r & 63))) == 0) setNull(c, base + i);
                        }
                    }
                }
                case DOUBLE -> {
                    double[] s = src.doubleCols[c];
                    double[] d = doubleCols[c];
                    if (!hasNulls) {
                        for (int i = 0; i < cnt; i++) d[base + i] = s[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            d[base + i] = s[r];
                            if ((snb[r >>> 6] & (1L << (r & 63))) == 0) setNull(c, base + i);
                        }
                    }
                }
                case BOOLEAN -> {
                    byte[] s = src.boolCols[c];
                    byte[] d = boolCols[c];
                    if (!hasNulls) {
                        for (int i = 0; i < cnt; i++) d[base + i] = s[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            d[base + i] = s[r];
                            if ((snb[r >>> 6] & (1L << (r & 63))) == 0) setNull(c, base + i);
                        }
                    }
                }
                case VARCHAR -> {
                    byte[] sb = src.strBytes[c];
                    int[] so = src.strOffsets[c];
                    int[] sl = src.strLengths[c];
                    int addBytes = 0;
                    if (!hasNulls) {
                        for (int i = 0; i < cnt; i++) addBytes += sl[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            if ((snb[r >>> 6] & (1L << (r & 63))) != 0) addBytes += sl[r];
                        }
                    }
                    int pos = strBytesUsed[c];
                    byte[] db = strBytes[c];
                    if (pos + addBytes > db.length) {
                        int nextCap = db.length == 0 ? 1024 : db.length * 2;
                        db = Arrays.copyOf(db, Math.max(pos + addBytes, nextCap));
                        strBytes[c] = db;
                    }
                    int[] dso = strOffsets[c];
                    int[] dsl = strLengths[c];
                    if (!hasNulls) {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            int l = sl[r];
                            if (l > 0) System.arraycopy(sb, so[r], db, pos, l);
                            dso[base + i] = pos;
                            dsl[base + i] = l;
                            pos += l;
                        }
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            if ((snb[r >>> 6] & (1L << (r & 63))) == 0) {
                                setNull(c, base + i);
                                dso[base + i] = pos;
                                dsl[base + i] = 0;
                            } else {
                                int l = sl[r];
                                if (l > 0) System.arraycopy(sb, so[r], db, pos, l);
                                dso[base + i] = pos;
                                dsl[base + i] = l;
                                pos += l;
                            }
                        }
                    }
                    strBytesUsed[c] = pos;
                }
            }
        }
        rowCount = base + cnt;
    }

    /**
     * Same as {@link #appendRows}, except any column with a non-null {@code intOverrides[c]} is
     * stored as a 4-byte {@code int} into {@code intCols[c]} (preserving validity nulls from {@code chunk}).
     */
    public void appendRowsWithIntOverrides(DataChunk chunk, int[][] intOverrides, int[] rowIndices, int off, int cnt) {
        if (cnt <= 0) return;
        int base = rowCount;
        ensureCapacity(base + cnt);
        for (int c = 0; c < types.length; c++) {
            ColumnVector v = chunk.vectors[c];
            boolean allValid = v.validity.allValid;
            int[] ov = intOverrides != null ? intOverrides[c] : null;
            if (ov != null) {
                int[] dst = intCols[c];
                if (allValid) {
                    for (int i = 0; i < cnt; i++) dst[base + i] = ov[rowIndices[off + i]];
                } else {
                    for (int i = 0; i < cnt; i++) {
                        int r = rowIndices[off + i];
                        if (!v.validity.isValid(r)) setNull(c, base + i);
                        else dst[base + i] = ov[r];
                    }
                }
                continue;
            }
            switch (types[c]) {
                case INTEGER, DATE -> {
                    int[] src = ((IntColumnVector) v).data;
                    int[] dst = intCols[c];
                    if (allValid) {
                        for (int i = 0; i < cnt; i++) dst[base + i] = src[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            dst[base + i] = src[r];
                            if (!v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case BIGINT -> {
                    long[] src = ((LongColumnVector) v).data;
                    long[] dst = longCols[c];
                    if (allValid) {
                        for (int i = 0; i < cnt; i++) dst[base + i] = src[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            dst[base + i] = src[r];
                            if (!v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case DOUBLE -> {
                    double[] src = ((DoubleColumnVector) v).data;
                    double[] dst = doubleCols[c];
                    if (allValid) {
                        for (int i = 0; i < cnt; i++) dst[base + i] = src[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            dst[base + i] = src[r];
                            if (!v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case BOOLEAN -> {
                    byte[] src = ((BooleanColumnVector) v).data;
                    byte[] dst = boolCols[c];
                    if (allValid) {
                        for (int i = 0; i < cnt; i++) dst[base + i] = src[rowIndices[off + i]];
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = rowIndices[off + i];
                            dst[base + i] = src[r];
                            if (!v.validity.isValid(r)) setNull(c, base + i);
                        }
                    }
                }
                case VARCHAR -> {
                    StringColumnVector sv = (StringColumnVector) v;
                    int[] dstOff = strOffsets[c];
                    int[] dstLen = strLengths[c];
                    int pos = strBytesUsed[c];
                    if (sv.isDictionaryEncoded) {
                        byte[][] dv = sv.dictValues;
                        int[] codes = sv.dictCodes;
                        int addBytes = 0;
                        if (allValid) {
                            for (int i = 0; i < cnt; i++) addBytes += dv[codes[rowIndices[off + i]]].length;
                        } else {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                if (sv.validity.isValid(r)) addBytes += dv[codes[r]].length;
                            }
                        }
                        byte[] dst = strBytes[c];
                        if (pos + addBytes > dst.length) {
                            int nextCap = dst.length == 0 ? 1024 : dst.length * 2;
                            dst = Arrays.copyOf(dst, Math.max(pos + addBytes, nextCap));
                            strBytes[c] = dst;
                        }
                        if (allValid) {
                            for (int i = 0; i < cnt; i++) {
                                byte[] sb = dv[codes[rowIndices[off + i]]];
                                int l = sb.length;
                                System.arraycopy(sb, 0, dst, pos, l);
                                dstOff[base + i] = pos;
                                dstLen[base + i] = l;
                                pos += l;
                            }
                        } else {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                if (!sv.validity.isValid(r)) {
                                    setNull(c, base + i);
                                    dstOff[base + i] = pos;
                                    dstLen[base + i] = 0;
                                } else {
                                    byte[] sb = dv[codes[r]];
                                    int l = sb.length;
                                    System.arraycopy(sb, 0, dst, pos, l);
                                    dstOff[base + i] = pos;
                                    dstLen[base + i] = l;
                                    pos += l;
                                }
                            }
                        }
                    } else {
                        byte[] srcB = sv.bytes;
                        int[] srcOff = sv.offsets;
                        int[] srcLen = sv.lengths;
                        int addBytes = 0;
                        if (allValid) {
                            for (int i = 0; i < cnt; i++) addBytes += srcLen[rowIndices[off + i]];
                        } else {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                if (sv.validity.isValid(r)) addBytes += srcLen[r];
                            }
                        }
                        byte[] dst = strBytes[c];
                        if (pos + addBytes > dst.length) {
                            int nextCap = dst.length == 0 ? 1024 : dst.length * 2;
                            dst = Arrays.copyOf(dst, Math.max(pos + addBytes, nextCap));
                            strBytes[c] = dst;
                        }
                        if (allValid) {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                int l = srcLen[r];
                                System.arraycopy(srcB, srcOff[r], dst, pos, l);
                                dstOff[base + i] = pos;
                                dstLen[base + i] = l;
                                pos += l;
                            }
                        } else {
                            for (int i = 0; i < cnt; i++) {
                                int r = rowIndices[off + i];
                                if (!sv.validity.isValid(r)) {
                                    setNull(c, base + i);
                                    dstOff[base + i] = pos;
                                    dstLen[base + i] = 0;
                                } else {
                                    int l = srcLen[r];
                                    System.arraycopy(srcB, srcOff[r], dst, pos, l);
                                    dstOff[base + i] = pos;
                                    dstLen[base + i] = l;
                                    pos += l;
                                }
                            }
                        }
                    }
                    strBytesUsed[c] = pos;
                }
            }
        }
        rowCount = base + cnt;
    }

    public void emitToConsumer(PhysicalOperator.Consumer next) {
        if (rowCount == 0) return;
        emitToConsumer(next, DataChunk.allocate(types, VectorConstants.STANDARD_VECTOR_SIZE));
    }

    public void emitToConsumer(PhysicalOperator.Consumer next, DataChunk chunk) {
        if (rowCount == 0) return;
        for (int offset = 0; offset < rowCount; offset += VectorConstants.STANDARD_VECTOR_SIZE) {
            int len = Math.min(VectorConstants.STANDARD_VECTOR_SIZE, rowCount - offset);
            chunk.reset();
            chunk.count = len;
            for (int c = 0; c < types.length; c++) {
                switch (types[c]) {
                    case INTEGER, DATE -> System.arraycopy(intCols[c], offset, ((IntColumnVector) chunk.vectors[c]).data, 0, len);
                    case BIGINT -> System.arraycopy(longCols[c], offset, ((LongColumnVector) chunk.vectors[c]).data, 0, len);
                    case DOUBLE -> System.arraycopy(doubleCols[c], offset, ((DoubleColumnVector) chunk.vectors[c]).data, 0, len);
                    case BOOLEAN -> System.arraycopy(boolCols[c], offset, ((BooleanColumnVector) chunk.vectors[c]).data, 0, len);
                    case VARCHAR -> {
                        StringColumnVector sv = (StringColumnVector) chunk.vectors[c];
                        if (nullBits[c] == null) {
                            int baseOff = strOffsets[c][offset];
                            int endIdx = offset + len - 1;
                            int sliceLen = (strOffsets[c][endIdx] + strLengths[c][endIdx]) - baseOff;
                            sv.ensureByteCapacity(sliceLen);
                            System.arraycopy(strBytes[c], baseOff, sv.bytes, 0, sliceLen);
                            int[] so = strOffsets[c], sl = strLengths[c];
                            int[] vo = sv.offsets, vl = sv.lengths;
                            for (int i = 0; i < len; i++) {
                                vo[i] = so[offset + i] - baseOff;
                                vl[i] = sl[offset + i];
                            }
                            sv.bytesUsed = sliceLen;
                        } else {
                            for (int i = 0; i < len; i++) {
                                if (!isValid(c, offset + i)) {
                                    sv.validity.setNull(i, sv.capacity);
                                } else {
                                    sv.setString(i, strBytes[c], strOffsets[c][offset + i], strLengths[c][offset + i]);
                                }
                            }
                        }
                    }
                }
                if (nullBits[c] != null && types[c] != DataType.VARCHAR) {
                    for (int i = 0; i < len; i++) {
                        if (!isValid(c, offset + i)) {
                            chunk.vectors[c].validity.setNull(i, chunk.vectors[c].capacity);
                        }
                    }
                }
            }
            next.accept(chunk);
        }
    }

    public int compareRows(int col, int a, int b) {
        boolean va = isValid(col, a);
        boolean vb = isValid(col, b);
        if (!va && !vb) return 0;
        if (!va) return 1; // NULLS LAST
        if (!vb) return -1;
        return switch (types[col]) {
            case INTEGER, DATE -> Integer.compare(intCols[col][a], intCols[col][b]);
            case BIGINT -> Long.compare(longCols[col][a], longCols[col][b]);
            case DOUBLE -> Double.compare(doubleCols[col][a], doubleCols[col][b]);
            case BOOLEAN -> Byte.compare(boolCols[col][a], boolCols[col][b]);
            case VARCHAR -> StringColumnVector.compareBytes(
                    strBytes[col], strOffsets[col][a], strLengths[col][a],
                    strBytes[col], strOffsets[col][b], strLengths[col][b]);
        };
    }

    public Object getBoxed(int col, int row) {
        if (!isValid(col, row)) return null;
        return switch (types[col]) {
            case INTEGER -> intCols[col][row];
            case DATE -> DateUtil.formatDate(intCols[col][row]);
            case BIGINT -> longCols[col][row];
            case DOUBLE -> doubleCols[col][row];
            case BOOLEAN -> boolCols[col][row] != 0;
            case VARCHAR -> new String(strBytes[col], strOffsets[col][row], strLengths[col][row], StandardCharsets.UTF_8);
        };
    }
}
