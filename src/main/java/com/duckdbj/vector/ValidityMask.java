package com.duckdbj.vector;

import java.util.Arrays;

/**
 * Bitmask tracking non-null rows. Has a zero-overhead allValid fast path.
 */
public final class ValidityMask {
    public long[] bits;
    public boolean allValid;

    public ValidityMask(int capacity) {
        this.allValid = true;
        this.bits = null;
    }

    public ValidityMask() {
        this(VectorConstants.STANDARD_VECTOR_SIZE);
    }

    public void resetAllValid() {
        this.allValid = true;
    }

    public void ensureAllocated(int capacity) {
        int words = (capacity + 63) >>> 6;
        if (bits == null || bits.length < words) {
            long[] newBits = new long[words];
            Arrays.fill(newBits, -1L);
            if (bits != null) {
                System.arraycopy(bits, 0, newBits, 0, bits.length);
            }
            bits = newBits;
        }
    }

    public boolean isValid(int row) {
        if (allValid) {
            return true;
        }
        return (bits[row >>> 6] & (1L << (row & 63))) != 0;
    }

    public void setNull(int row, int capacity) {
        if (allValid) {
            ensureAllocated(capacity);
            Arrays.fill(bits, -1L);
            allValid = false;
        }
        bits[row >>> 6] &= ~(1L << (row & 63));
    }

    public void setValid(int row) {
        if (!allValid) {
            bits[row >>> 6] |= (1L << (row & 63));
        }
    }

    public void copyFrom(ValidityMask src, int count) {
        if (src.allValid) {
            this.allValid = true;
        } else {
            ensureAllocated(count);
            int words = (count + 63) >>> 6;
            System.arraycopy(src.bits, 0, this.bits, 0, words);
            this.allValid = false;
        }
    }
}
