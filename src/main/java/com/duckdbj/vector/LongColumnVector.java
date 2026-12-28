package com.duckdbj.vector;

import com.duckdbj.types.DataType;
import java.util.Arrays;

public final class LongColumnVector extends ColumnVector {
    public long[] data;

    public LongColumnVector(int capacity) {
        super(DataType.BIGINT, capacity);
        this.data = new long[capacity];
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
        return validity.isValid(row) ? data[row] : null;
    }

    @Override
    public void copyRowFrom(ColumnVector src, int srcRow, int dstRow) {
        LongColumnVector s = (LongColumnVector) src;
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
        LongColumnVector s = (LongColumnVector) src;
        ensureCapacity(count);
        if (sel == null) {
            System.arraycopy(s.data, 0, data, 0, count);
            validity.copyFrom(s.validity, count);
        } else {
            int n = sel.size;
            int[] idx = sel.indices;
            long[] sd = s.data;
            long[] dd = this.data;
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
