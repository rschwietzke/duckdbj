package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.ColumnVector;
import com.duckdbj.vector.DataChunk;
import java.util.Arrays;
import java.util.List;

/**
 * Sorts an entire ColumnarBuffer using primitive index sort.
 */
public final class SortSink {
    private SortSink() {}

    public static ColumnarBuffer sort(ColumnarBuffer input, List<BoundExpr.SortKey> keys, int limit) {
        int n = input.rowCount;
        if (n == 0) return input;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> {
            for (BoundExpr.SortKey k : keys) {
                int c = input.compareRows(k.colIndex(), a, b);
                if (c != 0) return k.ascending() ? c : -c;
            }
            return 0;
        });
        int outN = (limit >= 0 && limit < n) ? limit : n;
        DataType[] types = input.types;
        ColumnarBuffer out = new ColumnarBuffer(types, outN);
        out.rowCount = outN;
        for (int i = 0; i < outN; i++) {
            int src = order[i];
            for (int c = 0; c < types.length; c++) {
                if (!input.isValid(c, src)) {
                    out.setNull(c, i);
                    continue;
                }
                switch (types[c]) {
                    case INTEGER, DATE -> out.intCols[c][i] = input.intCols[c][src];
                    case BIGINT -> out.longCols[c][i] = input.longCols[c][src];
                    case DOUBLE -> out.doubleCols[c][i] = input.doubleCols[c][src];
                    case BOOLEAN -> out.boolCols[c][i] = input.boolCols[c][src];
                    case VARCHAR -> out.appendStringRaw(c, i,
                            input.strBytes[c], input.strOffsets[c][src], input.strLengths[c][src]);
                }
            }
        }
        return out;
    }

    public static ColumnarBuffer limit(ColumnarBuffer input, int limit) {
        if (input.rowCount <= limit) return input;
        DataType[] types = input.types;
        ColumnarBuffer out = new ColumnarBuffer(types, limit);
        out.rowCount = limit;
        for (int c = 0; c < types.length; c++) {
            switch (types[c]) {
                case INTEGER, DATE -> System.arraycopy(input.intCols[c], 0, out.intCols[c], 0, limit);
                case BIGINT -> System.arraycopy(input.longCols[c], 0, out.longCols[c], 0, limit);
                case DOUBLE -> System.arraycopy(input.doubleCols[c], 0, out.doubleCols[c], 0, limit);
                case BOOLEAN -> System.arraycopy(input.boolCols[c], 0, out.boolCols[c], 0, limit);
                case VARCHAR -> {
                    for (int i = 0; i < limit; i++) {
                        out.appendStringRaw(c, i, input.strBytes[c], input.strOffsets[c][i], input.strLengths[c][i]);
                    }
                }
            }
            if (input.nullBits[c] != null) {
                for (int i = 0; i < limit; i++) {
                    if (!input.isValid(c, i)) out.setNull(c, i);
                }
            }
        }
        return out;
    }
}
