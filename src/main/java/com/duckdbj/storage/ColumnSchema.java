package com.duckdbj.storage;

import com.duckdbj.types.DataType;

public record ColumnSchema(String name, DataType type) {}
