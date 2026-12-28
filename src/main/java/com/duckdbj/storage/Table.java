package com.duckdbj.storage;

import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import com.duckdbj.vector.VectorConstants;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicLong;

public final class Table {
    public final String name;
    public final TableSchema schema;
    private final List<RowGroup> rowGroups = new CopyOnWriteArrayList<>();
    private final AtomicLong totalRows = new AtomicLong(0);

    public Table(String name, TableSchema schema) {
        this.name = name;
        this.schema = schema;
    }

    public List<RowGroup> rowGroups() {
        return rowGroups;
    }

    public int rowGroupCount() {
        return rowGroups.size();
    }

    public long rowCount() {
        return totalRows.get();
    }

    public void addRowGroup(RowGroup rg) {
        if (rg.rowCount == 0) return;
        rowGroups.add(rg);
        totalRows.addAndGet(rg.rowCount);
    }

    public void addRowGroups(List<RowGroup> rgs) {
        long added = 0;
        for (RowGroup rg : rgs) {
            if (rg.rowCount > 0) {
                rowGroups.add(rg);
                added += rg.rowCount;
            }
        }
        totalRows.addAndGet(added);
    }

    public Appender appender() {
        return new Appender(this, VectorConstants.ROW_GROUP_SIZE);
    }

    /**
     * Thread-local bulk appender that builds full RowGroups before committing to the Table.
     */
    public static final class Appender {
        private final Table table;
        private final TableSchema schema;
        private final int rowGroupSize;
        private ColumnSegment.Builder[] builders;
        private int rowsInGroup;
        private final List<RowGroup> completed = new ArrayList<>();

        public Appender(Table table, int rowGroupSize) {
            this.table = table;
            this.schema = table.schema;
            this.rowGroupSize = rowGroupSize;
            resetBuilders(Math.min(rowGroupSize, 1024));
        }

        private void resetBuilders(int initialCap) {
            int cols = schema.columnCount();
            builders = new ColumnSegment.Builder[cols];
            for (int i = 0; i < cols; i++) {
                builders[i] = new ColumnSegment.Builder(schema.type(i), initialCap);
            }
            rowsInGroup = 0;
        }

        public void beginRow() {
            if (rowsInGroup >= rowGroupSize) {
                flushGroup();
            }
        }

        public void endRow() {
            rowsInGroup++;
        }

        public void appendNull(int col) {
            builders[col].appendNull();
        }

        public void appendInt(int col, int v) {
            builders[col].appendInt(v);
        }

        public void appendLong(int col, long v) {
            builders[col].appendLong(v);
        }

        public void appendDouble(int col, double v) {
            builders[col].appendDouble(v);
        }

        public void appendBoolean(int col, boolean v) {
            builders[col].appendBoolean(v);
        }

        public void appendString(int col, byte[] buf, int off, int len) {
            builders[col].appendString(buf, off, len);
        }

        public void appendString(int col, String s) {
            builders[col].appendString(s);
        }

        public void appendDate(int col, int epochDays) {
            builders[col].appendInt(epochDays);
        }

        public void appendDate(int col, String iso) {
            builders[col].appendInt(DateUtil.parseDate(iso));
        }

        public void appendObject(int col, Object val) {
            if (val == null) {
                appendNull(col);
                return;
            }
            DataType t = schema.type(col);
            switch (t) {
                case INTEGER -> appendInt(col, ((Number) val).intValue());
                case BIGINT -> appendLong(col, ((Number) val).longValue());
                case DOUBLE -> appendDouble(col, ((Number) val).doubleValue());
                case BOOLEAN -> appendBoolean(col, (Boolean) val);
                case DATE -> {
                    if (val instanceof Integer i) appendDate(col, i);
                    else appendDate(col, val.toString());
                }
                case VARCHAR -> appendString(col, val.toString());
            }
        }

        public RowGroup flushGroup() {
            return flushGroup(true);
        }

        private RowGroup flushGroup(boolean prepareNext) {
            if (rowsInGroup == 0) return null;
            int cols = schema.columnCount();
            ColumnSegment[] segs = new ColumnSegment[cols];
            for (int i = 0; i < cols; i++) {
                segs[i] = builders[i].build();
            }
            RowGroup rg = new RowGroup(segs, rowsInGroup);
            completed.add(rg);
            if (prepareNext) {
                resetBuilders(rowGroupSize);
            } else {
                builders = null;
                rowsInGroup = 0;
            }
            return rg;
        }

        public List<RowGroup> finishDetached() {
            if (rowsInGroup > 0) {
                flushGroup(false);
            }
            List<RowGroup> out = new ArrayList<>(completed);
            completed.clear();
            return out;
        }

        public void commit() {
            table.addRowGroups(finishDetached());
        }
    }
}
