package com.duckdbj.vector;

public final class SelectionVector {
    public int[] indices;
    public int size;

    public SelectionVector(int capacity) {
        this.indices = new int[capacity];
        this.size = 0;
    }

    public SelectionVector() {
        this(VectorConstants.STANDARD_VECTOR_SIZE);
    }

    public void reset() {
        this.size = 0;
    }

    public void ensureCapacity(int cap) {
        if (indices.length < cap) {
            indices = new int[Math.max(cap, indices.length * 2)];
        }
    }
}
