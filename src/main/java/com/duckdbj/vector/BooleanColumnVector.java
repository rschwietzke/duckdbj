package com.duckdbj.vector;

import com.duckdbj.types.DataType;
import java.util.Arrays;

public final class BooleanColumnVector extends ColumnVector {
    public byte[] data; // 0 = false, 1 = true

    public BooleanColumnVector(int capacity) {
        super(DataType.BOOLEAN, capacity);
        this.data = new byte[capacity];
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
        return validity.isValid(row) ? (data[row] != 0) : null;
    }

    @Override
    public void copyRowFrom(ColumnVector src, int srcRow, int dstRow) {
        BooleanColumnVector s = (BooleanColumnVector) src;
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
        BooleanColumnVector s = (BooleanColumnVector) src;
        ensureCapacity(count);
        if (sel == null) {
            System.arraycopy(s.data, 0, data, 0, count);
            validity.copyFrom(s.validity, count);
        } else {
            int n = sel.size;
            int[] idx = sel.indices;
            byte[] sd = s.data;
            byte[] dd = this.data;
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
