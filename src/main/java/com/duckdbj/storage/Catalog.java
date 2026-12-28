package com.duckdbj.storage;

import java.util.Collection;
import java.util.Locale;
import java.util.concurrent.ConcurrentHashMap;

public final class Catalog {
    private final ConcurrentHashMap<String, Table> tables = new ConcurrentHashMap<>();

    public void register(Table table) {
        tables.put(table.name.toLowerCase(Locale.ROOT), table);
    }

    public Table get(String name) {
        return tables.get(name.toLowerCase(Locale.ROOT));
    }

    public Table require(String name) {
        Table t = get(name);
        if (t == null) {
            throw new IllegalArgumentException("Table not found: " + name);
        }
        return t;
    }

    public void drop(String name) {
        tables.remove(name.toLowerCase(Locale.ROOT));
    }

    public boolean exists(String name) {
        return tables.containsKey(name.toLowerCase(Locale.ROOT));
    }

    public Collection<Table> allTables() {
        return tables.values();
    }
}
