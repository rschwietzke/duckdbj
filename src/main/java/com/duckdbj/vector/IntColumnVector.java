package com.duckdbj.vector;

import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import java.util.Arrays;

public final class IntColumnVector extends ColumnVector {
    public int[] data;

    public IntColumnVector(DataType type, int capacity) {
        super(type, capacity);
        this.data = new int[capacity];
    }

    public IntColumnVector(int capacity) {
        this(DataType.INTEGER, capacity);
    }

    @Override
    public void ensureCapacity(int cap) {
        if (data.length < cap) {
            data = Arrays.copyOf(data, Math.max(cap, data.length * 2));
            capacity = data.length;
        }
    }

    @Override
    public Object getBoxed(int row) {
        if (!validity.isValid(row)) {
            return null;
        }
        return type == DataType.DATE ? DateUtil.formatDate(data[row]) : data[row];
    }

    @Override
    public void copyRowFrom(ColumnVector src, int srcRow, int dstRow) {
        IntColumnVector s = (IntColumnVector) src;
        data[dstRow] = s.data[srcRow];
        if (!s.validity.allValid) {
            if (s.validity.isValid(srcRow)) {
                validity.setValid(dstRow);
            } else {
                validity.setNull(dstRow, capacity);
            }
        }
    }

    @Override
    public void copyAllFrom(ColumnVector src, int count, SelectionVector sel) {
        IntColumnVector s = (IntColumnVector) src;
        ensureCapacity(count);
        if (sel == null) {
            System.arraycopy(s.data, 0, data, 0, count);
            validity.copyFrom(s.validity, count);
        } else {
            int n = sel.size;
            int[] idx = sel.indices;
            int[] sd = s.data;
            int[] dd = this.data;
            if (s.validity.allValid) {
                validity.resetAllValid();
                for (int i = 0; i < n; i++) {
                    dd[i] = sd[idx[i]];
                }
            } else {
                validity.resetAllValid();
                for (int i = 0; i < n; i++) {
                    int r = idx[i];
                    dd[i] = sd[r];
                    if (!s.validity.isValid(r)) {
                        validity.setNull(i, capacity);
                    }
                }
            }
        }
    }
}
