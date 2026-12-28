package com.duckdbj.vector;

import com.duckdbj.types.DataType;

/**
 * A batch of columnar vectors representing up to STANDARD_VECTOR_SIZE (2048) rows.
 * If sel != null, active rows are sel.indices[0..sel.size-1]. Otherwise 0..count-1.
 */
public final class DataChunk {
    public final ColumnVector[] vectors;
    public int count;
    public SelectionVector sel;

    public DataChunk(ColumnVector[] vectors) {
        this.vectors = vectors;
        this.count = 0;
        this.sel = null;
    }

    public static DataChunk allocate(DataType[] types, int capacity) {
        ColumnVector[] vecs = new ColumnVector[types.length];
        for (int i = 0; i < types.length; i++) {
            vecs[i] = ColumnVector.create(types[i], capacity);
        }
        return new DataChunk(vecs);
    }

    public static DataChunk allocate(DataType[] types) {
        return allocate(types, VectorConstants.STANDARD_VECTOR_SIZE);
    }

    public int columnCount() {
        return vectors.length;
    }

    public int size() {
        return sel != null ? sel.size : count;
    }

    public void reset() {
        this.count = 0;
        this.sel = null;
        for (ColumnVector v : vectors) {
            v.reset();
        }
    }

    public void ensureCapacity(int cap) {
        for (ColumnVector v : vectors) {
            v.ensureCapacity(cap);
        }
    }
}
