package com.duckdbj.vector;

import com.duckdbj.types.DataType;

public abstract class ColumnVector {
    public final DataType type;
    public final ValidityMask validity;
    public int capacity;

    protected ColumnVector(DataType type, int capacity) {
        this.type = type;
        this.capacity = capacity;
        this.validity = new ValidityMask(capacity);
    }

    public abstract void ensureCapacity(int cap);

    public void reset() {
        validity.resetAllValid();
    }

    public static ColumnVector create(DataType type, int capacity) {
        return switch (type) {
            case INTEGER, DATE -> new IntColumnVector(type, capacity);
            case BIGINT -> new LongColumnVector(capacity);
            case DOUBLE -> new DoubleColumnVector(capacity);
            case BOOLEAN -> new BooleanColumnVector(capacity);
            case VARCHAR -> new StringColumnVector(capacity);
        };
    }

    public static ColumnVector create(DataType type) {
        return create(type, VectorConstants.STANDARD_VECTOR_SIZE);
    }

    public abstract Object getBoxed(int row);

    public abstract void copyRowFrom(ColumnVector src, int srcRow, int dstRow);

    public abstract void copyAllFrom(ColumnVector src, int count, SelectionVector sel);
}
