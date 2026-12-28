package com.duckdbj.storage.disk;

import com.duckdbj.storage.ZoneMap;
import com.duckdbj.types.DataType;
import java.nio.charset.StandardCharsets;

public final class DuckFileFormat {
    public static final byte[] HEADER_MAGIC = "DUCKDBJ1".getBytes(StandardCharsets.US_ASCII); // 8 bytes
    public static final byte[] TRAILER_MAGIC = "DJ01".getBytes(StandardCharsets.US_ASCII);   // 4 bytes
    public static final int TRAILER_SIZE = 16; // long footerOffset + int footerLen + 4-byte magic

    public record ColumnBlockMeta(
            DataType type,
            byte encodingTag,
            long fileOffset,
            int compressedLen,
            ZoneMap zoneMap
    ) {}

    private DuckFileFormat() {}
}
