package com.duckdbj.api;

import com.duckdbj.exec.ColumnarBuffer;
import com.duckdbj.types.DataType;
import java.util.ArrayList;
import java.util.List;

public final class QueryResult {
    public final String[] columnNames;
    public final DataType[] columnTypes;
    public final ColumnarBuffer buffer;

    public QueryResult(String[] columnNames, DataType[] columnTypes, ColumnarBuffer buffer) {
        this.columnNames = columnNames;
        this.columnTypes = columnTypes;
        this.buffer = buffer;
    }

    public int rowCount() {
        return buffer.rowCount;
    }

    public int columnCount() {
        return columnNames.length;
    }

    public Object getValue(int row, int col) {
        return buffer.getBoxed(col, row);
    }

    public List<Object[]> toRows() {
        int rows = buffer.rowCount;
        int cols = columnNames.length;
        List<Object[]> out = new ArrayList<>(rows);
        for (int r = 0; r < rows; r++) {
            Object[] row = new Object[cols];
            for (int c = 0; c < cols; c++) {
                row[c] = buffer.getBoxed(c, r);
            }
            out.add(row);
        }
        return out;
    }

    public String prettyPrint(int maxRows) {
        StringBuilder sb = new StringBuilder();
        for (int c = 0; c < columnNames.length; c++) {
            if (c > 0) sb.append(" | ");
            sb.append(columnNames[c]);
        }
        sb.append("\n");
        int show = Math.min(maxRows, buffer.rowCount);
        for (int r = 0; r < show; r++) {
            for (int c = 0; c < columnNames.length; c++) {
                if (c > 0) sb.append(" | ");
                sb.append(buffer.getBoxed(c, r));
            }
            sb.append("\n");
        }
        if (buffer.rowCount > show) {
            sb.append("... (").append(buffer.rowCount).append(" total rows)\n");
        }
        return sb.toString();
    }
}
