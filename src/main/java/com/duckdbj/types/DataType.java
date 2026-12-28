package com.duckdbj.types;

public enum DataType {
    INTEGER,
    BIGINT,
    DOUBLE,
    BOOLEAN,
    DATE,
    VARCHAR;

    public boolean isNumeric() {
        return this == INTEGER || this == BIGINT || this == DOUBLE;
    }

    public boolean isIntegral() {
        return this == INTEGER || this == BIGINT;
    }

    public static DataType commonNumericType(DataType a, DataType b) {
        if (a == b) {
            return a;
        }
        if (a == DOUBLE || b == DOUBLE) {
            return DOUBLE;
        }
        if (a == BIGINT || b == BIGINT) {
            return BIGINT;
        }
        if (a == INTEGER && b == INTEGER) {
            return INTEGER;
        }
        throw new IllegalArgumentException("No common numeric type for " + a + " and " + b);
    }

    public static DataType parse(String name) {
        return switch (name.toUpperCase()) {
            case "INT", "INTEGER", "INT4", "SIGNED" -> INTEGER;
            case "BIGINT", "INT8", "LONG" -> BIGINT;
            case "DOUBLE", "FLOAT8", "REAL", "FLOAT", "DECIMAL", "NUMERIC" -> DOUBLE;
            case "BOOL", "BOOLEAN" -> BOOLEAN;
            case "DATE" -> DATE;
            case "VARCHAR", "TEXT", "STRING", "CHAR" -> VARCHAR;
            default -> throw new IllegalArgumentException("Unsupported SQL type: " + name);
        };
    }
}
