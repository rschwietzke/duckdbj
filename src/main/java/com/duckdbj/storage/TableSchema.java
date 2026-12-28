package com.duckdbj.storage;

import com.duckdbj.types.DataType;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public final class TableSchema {
    private final List<ColumnSchema> columns;
    private final DataType[] types;
    private final String[] names;
    private final Map<String, Integer> nameToIndex;

    public TableSchema(List<ColumnSchema> columns) {
        this.columns = List.copyOf(columns);
        this.types = new DataType[columns.size()];
        this.names = new String[columns.size()];
        this.nameToIndex = new HashMap<>(columns.size() * 2);
        for (int i = 0; i < columns.size(); i++) {
            ColumnSchema c = columns.get(i);
            types[i] = c.type();
            names[i] = c.name();
            nameToIndex.put(c.name().toLowerCase(Locale.ROOT), i);
        }
    }

    public int columnCount() {
        return columns.size();
    }

    public List<ColumnSchema> columns() {
        return columns;
    }

    public ColumnSchema column(int idx) {
        return columns.get(idx);
    }

    public DataType type(int idx) {
        return types[idx];
    }

    public DataType[] types() {
        return types;
    }

    public String name(int idx) {
        return names[idx];
    }

    public String[] names() {
        return names;
    }

    public int findColumn(String name) {
        Integer idx = nameToIndex.get(name.toLowerCase(Locale.ROOT));
        return idx != null ? idx : -1;
    }
}
