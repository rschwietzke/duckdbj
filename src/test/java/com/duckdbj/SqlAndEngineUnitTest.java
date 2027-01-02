package com.duckdbj;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import com.duckdbj.vector.SimdKernels;
import org.junit.jupiter.api.Test;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

class SqlAndEngineUnitTest {

    @Test
    void testDateUtilRoundTripAndArithmetic() {
        int d = DateUtil.parseDate("1998-12-01");
        assertEquals("1998-12-01", DateUtil.formatDate(d));
        assertEquals(1998, DateUtil.extractYear(d));
        assertEquals(12, DateUtil.extractMonth(d));
        assertEquals(1, DateUtil.extractDay(d));

        assertEquals("1998-09-02", DateUtil.formatDate(DateUtil.addDays(d, -90)));
        assertEquals("1995-01-01", DateUtil.formatDate(DateUtil.addYears(DateUtil.parseDate("1994-01-01"), 1)));
        assertEquals("1996-02-29", DateUtil.formatDate(DateUtil.addYears(DateUtil.parseDate("1996-02-29"), 0)));
        assertEquals("1997-02-28", DateUtil.formatDate(DateUtil.addYears(DateUtil.parseDate("1996-02-29"), 1)));

        byte[] raw = "1995-03-15".getBytes(StandardCharsets.US_ASCII);
        assertEquals(DateUtil.parseDate("1995-03-15"), DateUtil.parseDate(raw, 0, raw.length));
    }

    @Test
    void testSimdVsScalarParity() {
        Random rng = new Random(123);
        int n = 2051; // non-multiple of vector lanes to exercise tail loop
        int[] ints = new int[n];
        double[] a = new double[n];
        double[] b = new double[n];
        for (int i = 0; i < n; i++) {
            ints[i] = rng.nextInt(100);
            a[i] = rng.nextDouble() * 100.0;
            b[i] = rng.nextDouble() * 0.1;
        }
        int[] selScalar = new int[n];
        int[] selSimd = new int[n];

        int cs = SimdKernels.filterIntRange(ints, n, 20, true, 50, false, selScalar, false);
        int cv = SimdKernels.filterIntRange(ints, n, 20, true, 50, false, selSimd, true);
        assertEquals(cs, cv);
        assertArrayEquals(Arrays.copyOf(selScalar, cs), Arrays.copyOf(selSimd, cv));

        for (int op = 0; op < 6; op++) {
            cs = SimdKernels.filterIntCmp(ints, n, 42, op, selScalar, false);
            cv = SimdKernels.filterIntCmp(ints, n, 42, op, selSimd, true);
            assertEquals(cs, cv, "Mismatch for int cmp op " + op);
            assertArrayEquals(Arrays.copyOf(selScalar, cs), Arrays.copyOf(selSimd, cv));

            cs = SimdKernels.filterDoubleCmp(a, n, 50.0, op, selScalar, false);
            cv = SimdKernels.filterDoubleCmp(a, n, 50.0, op, selSimd, true);
            assertEquals(cs, cv, "Mismatch for double cmp op " + op);
            assertArrayEquals(Arrays.copyOf(selScalar, cs), Arrays.copyOf(selSimd, cv));
        }

        double ds = SimdKernels.sumDouble(a, n, false);
        double dv = SimdKernels.sumDouble(a, n, true);
        assertEquals(ds, dv, Math.abs(ds) * 1e-12);

        double ms = SimdKernels.sumMulDouble(a, b, n, false);
        double mv = SimdKernels.sumMulDouble(a, b, n, true);
        assertEquals(ms, mv, Math.abs(ms) * 1e-12);

        double os = SimdKernels.sumMulOneMinusDouble(a, b, n, false);
        double ov = SimdKernels.sumMulOneMinusDouble(a, b, n, true);
        assertEquals(os, ov, Math.abs(os) * 1e-12);
    }

    @Test
    void testBasicSqlAndExplain() {
        try (DuckDBJ db = new DuckDBJ(2)) {
            db.execute("CREATE TABLE items (id INTEGER, grp VARCHAR, val DOUBLE, dt DATE)");
            var app = db.catalog().require("items").appender();
            for (int i = 0; i < 500; i++) {
                app.beginRow();
                app.appendInt(0, i);
                app.appendString(1, (i % 3 == 0) ? "A" : "B");
                app.appendDouble(2, i * 1.5);
                app.appendDate(3, DateUtil.daysFromCivil(1995, 1 + (i % 12), 1 + (i % 28)));
                app.endRow();
            }
            app.commit();

            String sql = "SELECT grp, COUNT(*) AS cnt, SUM(val) AS s FROM items WHERE dt >= DATE '1995-07-01' GROUP BY grp ORDER BY grp";
            String plan = db.explain(sql);
            assertTrue(plan.contains("Scan(items"), "EXPLAIN should contain Scan");
            assertTrue(plan.contains("Filters:"), "EXPLAIN should show pushed-down filter");

            QueryResult res = db.query(sql);
            assertEquals(2, res.rowCount());
            assertEquals("A", res.getValue(0, 0));
            assertEquals("B", res.getValue(1, 0));
            assertEquals(248L, ((Number) res.getValue(0, 1)).longValue() + ((Number) res.getValue(1, 1)).longValue());
        }
    }

    @Test
    void testExplicitInnerJoinAndDerivedTable() {
        try (DuckDBJ db = new DuckDBJ(2)) {
            db.execute("CREATE TABLE a (k INTEGER, v DOUBLE)");
            db.execute("CREATE TABLE b (k INTEGER, label VARCHAR)");
            var aa = db.catalog().require("a").appender();
            for (int i = 1; i <= 10; i++) {
                aa.beginRow(); aa.appendInt(0, i); aa.appendDouble(1, i * 10.0); aa.endRow();
            }
            aa.commit();
            var ba = db.catalog().require("b").appender();
            for (int i = 1; i <= 10; i++) {
                ba.beginRow(); ba.appendInt(0, i); ba.appendString(1, i % 2 == 0 ? "even" : "odd"); ba.endRow();
            }
            ba.commit();

            QueryResult res = db.query("""
                    SELECT lbl, SUM(v) AS total
                    FROM (
                        SELECT b.label AS lbl, a.v AS v
                        FROM a INNER JOIN b ON a.k = b.k
                    ) AS sub
                    GROUP BY lbl
                    ORDER BY total DESC
                    """);
            assertEquals(2, res.rowCount());
            assertEquals("even", res.getValue(0, 0));
            assertEquals(300.0, ((Number) res.getValue(0, 1)).doubleValue(), 1e-9);
            assertEquals("odd", res.getValue(1, 0));
            assertEquals(250.0, ((Number) res.getValue(1, 1)).doubleValue(), 1e-9);
        }
    }

    @Test
    void testColumnCodecRoundTripBitExact() {
        int n = 5000;
        // 1. CONSTANT int
        var cb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.INTEGER, n);
        for (int i = 0; i < n; i++) cb.appendInt(7);
        var constSeg = cb.build();
        var enc = com.duckdbj.storage.disk.ColumnCodec.encode(constSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_CONSTANT, enc.tag());
        assertEquals(0, enc.bytes().length);
        var dec = com.duckdbj.storage.disk.ColumnCodec.decode(constSeg.type, n, constSeg.zoneMap, enc.tag(), enc.bytes());
        assertArrayEquals(constSeg.intData, dec.intData);

        // 2. FOR_BITPACK int
        var fb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.DATE, n);
        for (int i = 0; i < n; i++) fb.appendInt(9000 + (i % 1500));
        var forSeg = fb.build();
        enc = com.duckdbj.storage.disk.ColumnCodec.encode(forSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_FOR_BITPACK, enc.tag());
        dec = com.duckdbj.storage.disk.ColumnCodec.decode(forSeg.type, n, forSeg.zoneMap, enc.tag(), enc.bytes());
        assertArrayEquals(forSeg.intData, dec.intData);

        // 3. DOUBLE_DECIMAL_BITPACK (scale 100) + exact bit preservation
        var db = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.DOUBLE, n);
        for (int i = 0; i < n; i++) db.appendDouble((i % 11) / 100.0);
        var decSeg = db.build();
        enc = com.duckdbj.storage.disk.ColumnCodec.encode(decSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_DOUBLE_DECIMAL_BITPACK, enc.tag());
        dec = com.duckdbj.storage.disk.ColumnCodec.decode(decSeg.type, n, decSeg.zoneMap, enc.tag(), enc.bytes());
        for (int i = 0; i < n; i++) {
            assertEquals(Double.doubleToRawLongBits(decSeg.doubleData[i]), Double.doubleToRawLongBits(dec.doubleData[i]));
        }

        // 4. DOUBLE -0.0 and non-decimal must fall back to RAW bit-exact
        var rb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.DOUBLE, 4);
        rb.appendDouble(-0.0);
        rb.appendDouble(Math.PI);
        rb.appendDouble(1.0 / 3.0);
        rb.appendDouble(123.45);
        var rawSeg = rb.build();
        enc = com.duckdbj.storage.disk.ColumnCodec.encode(rawSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_RAW, enc.tag());
        dec = com.duckdbj.storage.disk.ColumnCodec.decode(rawSeg.type, 4, rawSeg.zoneMap, enc.tag(), enc.bytes());
        for (int i = 0; i < 4; i++) {
            assertEquals(Double.doubleToRawLongBits(rawSeg.doubleData[i]), Double.doubleToRawLongBits(dec.doubleData[i]));
        }

        // 5. DICT_BITPACK string
        var sb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.VARCHAR, n);
        String[] vocab = {"ASIA", "EUROPE", "AMERICA", "AFRICA", "MIDDLE EAST"};
        for (int i = 0; i < n; i++) sb.appendString(vocab[i % vocab.length]);
        var dictSeg = sb.build();
        assertTrue(dictSeg.isDictionaryEncoded);
        enc = com.duckdbj.storage.disk.ColumnCodec.encode(dictSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_DICT_BITPACK, enc.tag());
        dec = com.duckdbj.storage.disk.ColumnCodec.decode(dictSeg.type, n, dictSeg.zoneMap, enc.tag(), enc.bytes());
        assertTrue(dec.isDictionaryEncoded);
        assertArrayEquals(dictSeg.dictCodes, dec.dictCodes);
        assertEquals(dictSeg.findDictCode("ASIA"), dec.findDictCode("ASIA"));

        // 6. FLAT_STRING (> MAX_DICT_SIZE=8192 distinct high-entropy values that stay FLAT_STRING)
        int nFlat = 9000;
        var flb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.VARCHAR, nFlat);
        java.util.Random flatRnd = new java.util.Random(12345L);
        byte[] tmpChars = new byte[12];
        for (int i = 0; i < nFlat; i++) {
            for (int k = 0; k < tmpChars.length; k++) {
                tmpChars[k] = (byte) (33 + flatRnd.nextInt(94));
            }
            flb.appendString(tmpChars, 0, tmpChars.length);
        }
        var flatSeg = flb.build();
        assertFalse(flatSeg.isDictionaryEncoded);
        enc = com.duckdbj.storage.disk.ColumnCodec.encode(flatSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_FLAT_STRING, enc.tag());
        dec = com.duckdbj.storage.disk.ColumnCodec.decode(flatSeg.type, nFlat, flatSeg.zoneMap, enc.tag(), enc.bytes());
        assertArrayEquals(flatSeg.stringLengths, dec.stringLengths);
        assertArrayEquals(flatSeg.stringOffsets, dec.stringOffsets);
        assertArrayEquals(flatSeg.stringBytes, dec.stringBytes);

        // 7. Compressible nullable INTEGER -> TAG_FOR_BITPACK_NULLABLE
        var nb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.INTEGER, 100);
        for (int i = 0; i < 100; i++) {
            if (i % 7 == 0) nb.appendNull();
            else nb.appendInt(i * 3);
        }
        var nullSeg = nb.build();
        enc = com.duckdbj.storage.disk.ColumnCodec.encode(nullSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_FOR_BITPACK_NULLABLE, enc.tag());
        dec = com.duckdbj.storage.disk.ColumnCodec.decode(nullSeg.type, 100, nullSeg.zoneMap, enc.tag(), enc.bytes());
        assertNotNull(dec.nullBits);
        assertArrayEquals(nullSeg.nullBits, dec.nullBits);
        for (int i = 0; i < 100; i++) {
            if (i % 7 != 0) assertEquals(nullSeg.intData[i], dec.intData[i]);
        }

        // 8. Incompressible nullable INTEGER (full 32-bit range) -> TAG_RAW with nulls
        var rawNb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.INTEGER, 100);
        for (int i = 0; i < 100; i++) {
            if (i % 7 == 0) rawNb.appendNull();
            else rawNb.appendInt(i == 1 ? Integer.MIN_VALUE : (i == 2 ? Integer.MAX_VALUE : i));
        }
        var rawNullSeg = rawNb.build();
        enc = com.duckdbj.storage.disk.ColumnCodec.encode(rawNullSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_RAW, enc.tag());
        dec = com.duckdbj.storage.disk.ColumnCodec.decode(rawNullSeg.type, 100, rawNullSeg.zoneMap, enc.tag(), enc.bytes());
        assertNotNull(dec.nullBits);
        assertArrayEquals(rawNullSeg.nullBits, dec.nullBits);
        assertArrayEquals(rawNullSeg.intData, dec.intData);
    }

    @Test
    void testDuckFileSaveAndReopen() throws Exception {
        java.nio.file.Path tmpFile = java.nio.file.Files.createTempFile("duckdbj_test_", ".duckj");
        try {
            String q1 = "SELECT grp, COUNT(*) AS cnt, SUM(val) AS s FROM items WHERE dt >= DATE '1995-07-01' GROUP BY grp ORDER BY grp";
            String q2 = "SELECT id, grp, SUM(val) AS s FROM items GROUP BY id, grp ORDER BY s DESC LIMIT 5";
            QueryResult expected1, expected2;
            try (DuckDBJ db = new DuckDBJ(2)) {
                db.execute("CREATE TABLE items (id INTEGER, grp VARCHAR, val DOUBLE, dt DATE)");
                var app = db.catalog().require("items").appender();
                for (int i = 0; i < 2000; i++) {
                    app.beginRow();
                    app.appendInt(0, i % 50);
                    app.appendString(1, (i % 3 == 0) ? "A" : "B");
                    app.appendDouble(2, (i % 20) * 0.25);
                    app.appendDate(3, DateUtil.daysFromCivil(1995, 1 + (i % 12), 1 + (i % 28)));
                    app.endRow();
                }
                app.commit();
                expected1 = db.query(q1);
                expected2 = db.query(q2);
                db.saveToFile(tmpFile);
            }

            for (boolean cached : new boolean[]{false, true}) {
                try (DuckDBJ reopened = DuckDBJ.open(tmpFile, 4, cached)) {
                    assertTrue(reopened.catalog().require("items").rowGroups().get(0).isDiskBacked());
                    QueryResult r1 = reopened.query(q1);
                    QueryResult r2 = reopened.query(q2);
                    assertEquals(expected1.rowCount(), r1.rowCount());
                    for (int r = 0; r < expected1.rowCount(); r++) {
                        assertEquals(expected1.getValue(r, 0), r1.getValue(r, 0));
                        assertEquals(expected1.getValue(r, 1), r1.getValue(r, 1));
                        assertEquals((Double) expected1.getValue(r, 2), (Double) r1.getValue(r, 2), 1e-9);
                    }
                    assertEquals(expected2.rowCount(), r2.rowCount());
                    for (int r = 0; r < expected2.rowCount(); r++) {
                        assertEquals(expected2.getValue(r, 0), r2.getValue(r, 0));
                        assertEquals(expected2.getValue(r, 1), r2.getValue(r, 1));
                        assertEquals((Double) expected2.getValue(r, 2), (Double) r2.getValue(r, 2), 1e-9);
                    }
                }
            }
        } finally {
            java.nio.file.Files.deleteIfExists(tmpFile);
        }
    }

    @Test
    void testDirectIntJoinAndDuplicateFallback() {
        var types = new com.duckdbj.types.DataType[]{com.duckdbj.types.DataType.INTEGER};
        // Unique dense keys -> DIRECT_INT
        var uniq = new com.duckdbj.exec.ColumnarBuffer(types, 100);
        uniq.rowCount = 100;
        for (int i = 0; i < 100; i++) uniq.intCols[0][i] = 1000 + i;
        var htDirect = new com.duckdbj.exec.HashJoinTable(types, new int[]{0}, uniq, true);
        assertEquals(com.duckdbj.exec.HashJoinTable.Mode.DIRECT_INT, htDirect.mode);
        assertNotNull(htDirect.directRow);
        assertEquals(42, htDirect.directRow[1042 - htDirect.minInt]);

        // Duplicate key -> falls back cleanly to INT_KEY
        var dup = new com.duckdbj.exec.ColumnarBuffer(types, 100);
        dup.rowCount = 100;
        for (int i = 0; i < 100; i++) dup.intCols[0][i] = 1000 + (i % 50);
        var htFallback = new com.duckdbj.exec.HashJoinTable(types, new int[]{0}, dup, true);
        assertEquals(com.duckdbj.exec.HashJoinTable.Mode.INT_KEY, htFallback.mode);
    }

    @Test
    void testSimdBitUnpackAllBitWidths() {
        Random rng = new Random(2026);
        int[] counts = {1, 15, 16, 17, 63, 64, 65, 2051};
        for (int count : counts) {
            // Test all integer bit widths 0..31
            for (int bw = 0; bw <= 31; bw++) {
                int min = -10_000 + bw * 37;
                int maxDelta = (bw == 0) ? 0 : (bw == 31 ? Integer.MAX_VALUE : ((1 << bw) - 1));
                var b = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.INTEGER, count);
                for (int i = 0; i < count; i++) {
                    int delta = (bw == 0) ? 0 : (i == 0 ? maxDelta : (bw == 31 ? (rng.nextInt() & 0x3FFFFFFF) : rng.nextInt(maxDelta + 1)));
                    // Keep min + delta within signed 32-bit int when bw == 31
                    int val = (bw == 31) ? delta : (min + delta);
                    b.appendInt(val);
                }
                var seg = b.build();
                var enc = com.duckdbj.storage.disk.ColumnCodec.encode(seg);
                byte[] padded = Arrays.copyOf(enc.bytes(), enc.bytes().length + 64);
                var scratch = new com.duckdbj.storage.ColumnSegment.DecodeScratch();

                var decScalar = com.duckdbj.storage.disk.ColumnCodec.decode(
                        seg.type, count, seg.zoneMap, enc.tag(), enc.bytes(), enc.bytes().length, null, false);
                var decSimdUnpadded = com.duckdbj.storage.disk.ColumnCodec.decode(
                        seg.type, count, seg.zoneMap, enc.tag(), enc.bytes(), enc.bytes().length, null, true);
                var decSimdPadded = com.duckdbj.storage.disk.ColumnCodec.decode(
                        seg.type, count, seg.zoneMap, enc.tag(), padded, enc.bytes().length, scratch, true);

                assertArrayEquals(seg.intData, Arrays.copyOf(decScalar.intData, count), "int scalar bw=" + bw + " n=" + count);
                assertArrayEquals(seg.intData, Arrays.copyOf(decSimdUnpadded.intData, count), "int simd unpadded bw=" + bw + " n=" + count);
                assertArrayEquals(seg.intData, Arrays.copyOf(decSimdPadded.intData, count), "int simd padded bw=" + bw + " n=" + count);
            }
        }

        // Test DOUBLE_DECIMAL_BITPACK across representative bit-widths (including SIMD 1..25 and >25 fallback)
        int count = 1037;
        for (int bw : new int[]{1, 4, 7, 12, 17, 24, 25, 26, 33, 42}) {
            long maxDelta = (1L << bw) - 1L;
            var db = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.DOUBLE, count);
            for (int i = 0; i < count; i++) {
                long delta = (i == 0) ? 0L : (i == 1 ? maxDelta : (Math.abs(rng.nextLong()) % (maxDelta + 1L)));
                db.appendDouble((1000L + delta) / 100.0);
            }
            var seg = db.build();
            var enc = com.duckdbj.storage.disk.ColumnCodec.encode(seg);
            assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_DOUBLE_DECIMAL_BITPACK, enc.tag(), "Expected decimal bitpack for bw=" + bw);
            byte[] padded = Arrays.copyOf(enc.bytes(), enc.bytes().length + 64);
            var decScalar = com.duckdbj.storage.disk.ColumnCodec.decode(
                    seg.type, count, seg.zoneMap, enc.tag(), padded, enc.bytes().length, null, false);
            var decSimd = com.duckdbj.storage.disk.ColumnCodec.decode(
                    seg.type, count, seg.zoneMap, enc.tag(), padded, enc.bytes().length, null, true);
            for (int i = 0; i < count; i++) {
                long expectedBits = Double.doubleToRawLongBits(seg.doubleData[i]);
                assertEquals(expectedBits, Double.doubleToRawLongBits(decScalar.doubleData[i]), "double scalar bw=" + bw + " row=" + i);
                assertEquals(expectedBits, Double.doubleToRawLongBits(decSimd.doubleData[i]), "double simd bw=" + bw + " row=" + i);
            }
        }
    }

    @Test
    void testBoundedSegmentBufferPoolEvictionAndConcurrency() throws Exception {
        java.nio.file.Path tmpFile = java.nio.file.Files.createTempFile("duckdbj_pool_test_", ".duckj");
        try {
            String sql = "SELECT grp, SUM(v1 + v2) AS s, COUNT(*) AS c FROM big WHERE k >= 10 GROUP BY grp ORDER BY grp";
            QueryResult expected;
            // 300,000 rows -> 3 RowGroups (122,880 + 122,880 + 54,240); uncompressed columns ~7.5 MB total
            try (DuckDBJ db = new DuckDBJ(4)) {
                db.execute("CREATE TABLE big (k INTEGER, grp VARCHAR, v1 DOUBLE, v2 DOUBLE)");
                var app = db.catalog().require("big").appender();
                String[] grps = {"ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON"};
                for (int i = 0; i < 300_000; i++) {
                    app.beginRow();
                    app.appendInt(0, i % 1000);
                    app.appendString(1, grps[i % grps.length]);
                    app.appendDouble(2, (i % 500) * 0.25);
                    app.appendDouble(3, (i % 100) * 0.50);
                    app.endRow();
                }
                app.commit();
                expected = db.query(sql);
                db.saveToFile(tmpFile);
            }

            // 1. Tight 2.8 MB pool (< 7.5 MB total table; each double col is ~2.4 MB, int/dict col ~1.2 MB):
            //    - Alternating SUM(v1) and SUM(v2) admits each 2.4 MB column and forces Clock-LRU eviction.
            //    - Running full 7.2 MB query exercises scan-resistant partial admission (pins filter col k, streams wide cols).
            long tightBudget = 2_800_000L;
            try (DuckDBJ pooled = DuckDBJ.open(tmpFile, 4, tightBudget)) {
                var pool = pooled.bufferPool();
                assertNotNull(pool);
                pooled.query("SELECT SUM(v1) FROM big");
                pooled.query("SELECT SUM(v2) FROM big");
                assertTrue(pool.evictions() > 0, "Alternating 2.4 MB columns in 2.8 MB pool should evict via Clock-LRU");
                assertTrue(pool.usedBytes() <= tightBudget, "Pool exceeded maxBytes: " + pool.usedBytes());

                pool.resetStats();
                for (int iter = 0; iter < 3; iter++) {
                    QueryResult res = pooled.query(sql);
                    assertEquals(expected.rowCount(), res.rowCount());
                    for (int r = 0; r < expected.rowCount(); r++) {
                        assertEquals(expected.getValue(r, 0), res.getValue(r, 0));
                        assertEquals((Double) expected.getValue(r, 1), (Double) res.getValue(r, 1), 1e-6);
                        assertEquals(expected.getValue(r, 2), res.getValue(r, 2));
                    }
                    assertTrue(pool.usedBytes() <= tightBudget, "Pool exceeded maxBytes: " + pool.usedBytes());
                }
                assertTrue(pool.hits() >= 6, "Scan-resistant admission should pin filter col k and hit on iters 2 & 3");
            }

            // 2. Generous 16 MB pool -> 0 evictions and 100% cache hits on 2nd query
            try (DuckDBJ warm = DuckDBJ.open(tmpFile, 4, 16L * 1024 * 1024)) {
                var pool = warm.bufferPool();
                assertNotNull(pool);
                warm.query(sql);
                assertEquals(0L, pool.evictions());
                pool.resetStats();
                QueryResult res2 = warm.query(sql);
                assertEquals(0L, pool.misses(), "Second query should have 0 misses");
                assertTrue(pool.hits() > 0, "Second query should hit cached segments");
                assertEquals(expected.rowCount(), res2.rowCount());
            }

            // 3. Streaming 0-byte pool -> zero SegmentBufferPool, reusable DecodeScratch path
            try (DuckDBJ stream = DuckDBJ.open(tmpFile, 4, 0L)) {
                assertNull(stream.bufferPool());
                QueryResult res3 = stream.query(sql);
                assertEquals(expected.rowCount(), res3.rowCount());
                for (int r = 0; r < expected.rowCount(); r++) {
                    assertEquals((Double) expected.getValue(r, 1), (Double) res3.getValue(r, 1), 1e-6);
                }
            }
        } finally {
            java.nio.file.Files.deleteIfExists(tmpFile);
        }
    }

    @Test
    void testAdaptiveRadixHighCardMultiKeyAndMixedNullAgg() {
        // 30,000 rows (~15 chunks), > 15,000 distinct groups so workers cross PRE_AGG_LIMIT (4096) into 64-way radix partitioning.
        // Rows 0..10,000 have all non-null keys (fast paths in preAgg), and rows >= 10,000 introduce NULL keys (general path + radix scatter)!
        String[] queries = {
                "SELECT k1, SUM(v), COUNT(*) FROM hc GROUP BY k1 ORDER BY k1 NULLS FIRST",
                "SELECT k1, k2, SUM(v), COUNT(*) FROM hc GROUP BY k1, k2 ORDER BY k1 NULLS FIRST, k2 NULLS FIRST",
                "SELECT k1, k2, k3, SUM(v) FROM hc GROUP BY k1, k2, k3 ORDER BY k1 NULLS FIRST, k2 NULLS FIRST, k3 NULLS FIRST",
                "SELECT s1, k2, SUM(v), MIN(v), MAX(v) FROM hc GROUP BY s1, k2 ORDER BY s1 NULLS FIRST, k2 NULLS FIRST",
                "SELECT s1, SUM(v), COUNT(v) FROM hc GROUP BY s1 ORDER BY s1 NULLS FIRST"
        };

        QueryResult[] expected = new QueryResult[queries.length];
        try (DuckDBJ ref = new DuckDBJ(1)) {
            ref.setSimdEnabled(false);
            populateHighCardMixedNullTable(ref);
            for (int q = 0; q < queries.length; q++) {
                expected[q] = ref.query(queries[q]);
                assertTrue(expected[q].rowCount() > 10_000, "Query " + q + " should produce >10K groups, got " + expected[q].rowCount());
            }
        }

        for (boolean simd : new boolean[]{false, true}) {
            try (DuckDBJ par = new DuckDBJ(4)) {
                par.setSimdEnabled(simd);
                populateHighCardMixedNullTable(par);
                for (int q = 0; q < queries.length; q++) {
                    QueryResult actual = par.query(queries[q]);
                    assertEquals(expected[q].rowCount(), actual.rowCount(), "Row count mismatch for q=" + q + " simd=" + simd);
                    int cols = expected[q].columnCount();
                    for (int r = 0; r < expected[q].rowCount(); r++) {
                        for (int c = 0; c < cols; c++) {
                            Object ev = expected[q].getValue(r, c);
                            Object av = actual.getValue(r, c);
                            if (ev instanceof Double ed && av instanceof Double ad) {
                                assertEquals(ed, ad, 1e-6, "Value mismatch q=" + q + " row=" + r + " col=" + c);
                            } else {
                                assertEquals(ev, av, "Value mismatch q=" + q + " row=" + r + " col=" + c);
                            }
                        }
                    }
                }
            }
        }
    }

    private static void populateHighCardMixedNullTable(DuckDBJ db) {
        db.execute("CREATE TABLE hc (k1 INTEGER, k2 INTEGER, k3 INTEGER, s1 VARCHAR, v DOUBLE)");
        var app = db.catalog().require("hc").appender();
        for (int i = 0; i < 40_000; i++) {
            int g = i % 22_000;
            app.beginRow();
            if (i >= 10_000 && (i % 97 == 0)) app.appendNull(0);
            else app.appendInt(0, g);

            if (i >= 10_000 && (i % 113 == 0)) app.appendNull(1);
            else app.appendInt(1, g % 5_000);

            if (i >= 10_000 && (i % 131 == 0)) app.appendNull(2);
            else app.appendInt(2, g % 1_000);

            if (i >= 10_000 && (i % 89 == 0)) app.appendNull(3);
            else app.appendString(3, "key_" + g);

            if (i % 149 == 0) app.appendNull(4);
            else app.appendDouble(4, (i % 250) * 0.5);
            app.endRow();
        }
        app.commit();
    }

    @Test
    void testDistinctAggregatesPositionalGroupByAndDateCoercion() throws Exception {
        try (DuckDBJ db = new DuckDBJ(4);
             java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            String ddl = "CREATE TABLE hits_mini (region INTEGER, uid BIGINT, dt DATE, url VARCHAR, w INTEGER)";
            db.execute(ddl);
            st.execute(ddl);

            String[] inserts = {
                    "INSERT INTO hits_mini VALUES (1, 100, DATE '2013-07-01', 'https://a.example/1', 1920)",
                    "INSERT INTO hits_mini VALUES (1, 100, DATE '2013-07-15', 'https://a.example/2', 1920)",
                    "INSERT INTO hits_mini VALUES (1, 200, DATE '2013-07-20', 'https://b.example/1', 1440)",
                    "INSERT INTO hits_mini VALUES (1, NULL, DATE '2013-07-25', 'https://c.example/1', 1280)",
                    "INSERT INTO hits_mini VALUES (2, 300, DATE '2013-06-30', 'https://d.example/1', 1024)",
                    "INSERT INTO hits_mini VALUES (2, 300, DATE '2013-07-10', 'https://d.example/1', 2560)",
                    "INSERT INTO hits_mini VALUES (3, NULL, DATE '2013-07-05', NULL, NULL)"
            };
            for (String ins : inserts) {
                db.execute(ins);
                st.execute(ins);
            }

            String[] queries = {
                    "SELECT COUNT(DISTINCT uid) FROM hits_mini",
                    "SELECT COUNT(DISTINCT uid), COUNT(*), AVG(w) FROM hits_mini WHERE dt > '2099-01-01'",
                    "SELECT region, COUNT(DISTINCT uid) AS u FROM hits_mini GROUP BY region ORDER BY u DESC, region ASC",
                    "SELECT region, SUM(w), COUNT(*) AS c, AVG(w), MIN(url), COUNT(DISTINCT uid) AS u FROM hits_mini GROUP BY 1 ORDER BY region",
                    "SELECT 1, url, COUNT(*) AS c FROM hits_mini WHERE dt >= '2013-07-01' AND dt <= '2013-07-31' AND url IS NOT NULL GROUP BY 1, url ORDER BY c DESC, url ASC",
                    "SELECT COUNT(*) FROM hits_mini WHERE dt BETWEEN '2013-07-01' AND '2013-07-20'"
            };

            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int threads : new int[]{1, 4}) {
                    db.setThreads(threads);
                    QueryResult actual = db.query(sql);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + threads + "]", expected, actual);
                }
            }
        }
    }

    @Test
    void testFsstCodecRoundTripAndColumnCodec() {
        // 1. Edge cases: empty, 1-byte, binary with 0x00 and 0xFF, UTF-8
        byte[][] edgeCases = {
                new byte[0],
                new byte[]{42},
                new byte[]{(byte) 0xFF, 0x00, (byte) 0xFF, (byte) 0xFF, 0x01, 0x00},
                "héllo🚀world—日本語—0xFF".getBytes(java.nio.charset.StandardCharsets.UTF_8)
        };
        for (byte[] raw : edgeCases) {
            byte[] comp = com.duckdbj.storage.disk.FsstCodec.encode(raw, 0, raw.length);
            byte[] outPadded = new byte[raw.length + 8];
            assertEquals(raw.length, com.duckdbj.storage.disk.FsstCodec.decode(comp, 0, comp.length, outPadded, raw.length));
            assertArrayEquals(raw, java.util.Arrays.copyOf(outPadded, raw.length));

            byte[] outExact = new byte[raw.length];
            assertEquals(raw.length, com.duckdbj.storage.disk.FsstCodec.decode(comp, 0, comp.length, outExact, raw.length));
            assertArrayEquals(raw, outExact);
        }

        // 2. High-entropy random bytes should fall back (encodeIfBeneficial returns null)
        byte[] rnd = new byte[8192];
        new java.util.Random(42).nextBytes(rnd);
        assertNull(com.duckdbj.storage.disk.FsstCodec.encodeIfBeneficial(rnd, 0, rnd.length, 0.88));

        // 3. ColumnSegment -> ColumnCodec TAG_FSST_STRING round-trip (patterned IDs + URLs + NULLs)
        int rows = 10_000; // > MAX_DICT_SIZE (8192) so flat string -> FSST
        com.duckdbj.storage.ColumnSegment.Builder b =
                new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.VARCHAR, rows);
        String[] expected = new String[rows];
        for (int i = 0; i < rows; i++) {
            if (i % 500 == 0) {
                b.appendNull();
                expected[i] = null;
            } else {
                String s = "https://shop.example.com/item/id" + String.format("%09d", i) + "?ref=search";
                b.appendString(s);
                expected[i] = s;
            }
        }
        com.duckdbj.storage.ColumnSegment seg = b.build();
        assertFalse(seg.isDictionaryEncoded);
        var enc = com.duckdbj.storage.disk.ColumnCodec.encode(seg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_FSST_STRING, enc.tag());
        assertTrue(enc.bytes().length < seg.stringBytes.length * 0.70,
                "Expected FSST to achieve >30% compression on URLs, got " + enc.bytes().length + " vs " + seg.stringBytes.length);

        com.duckdbj.storage.ColumnSegment.DecodeScratch scratch = new com.duckdbj.storage.ColumnSegment.DecodeScratch();
        for (boolean useScratch : new boolean[]{false, true}) {
            com.duckdbj.storage.ColumnSegment dec = com.duckdbj.storage.disk.ColumnCodec.decode(
                    com.duckdbj.types.DataType.VARCHAR, rows, seg.zoneMap, enc.tag(), enc.bytes(), enc.bytes().length,
                    useScratch ? scratch : null, true);
            for (int i = 0; i < rows; i++) {
                boolean valid = dec.nullBits == null || ((dec.nullBits[i >>> 6] & (1L << (i & 63))) != 0);
                if (expected[i] == null) {
                    assertFalse(valid, "Row " + i + " should be NULL");
                } else {
                    assertTrue(valid);
                    String actual = new String(dec.stringBytes, dec.stringOffsets[i], dec.stringLengths[i],
                            java.nio.charset.StandardCharsets.UTF_8);
                    assertEquals(expected[i], actual, "Mismatch at row " + i);
                }
            }
        }
    }

    @Test
    void testBigintForBitpackRoundTripAndEdgeCases() {
        int n = 5000;
        long[][] datasets = {
                // bw ~ 13 (SIMD path) with large 64-bit base
                java.util.stream.LongStream.range(0, n).map(i -> 4_000_000_000_000_000_000L + (i * 3) % 7000).toArray(),
                // bw ~ 40 (VarHandle 4x path) with negative base
                java.util.stream.LongStream.range(0, n).map(i -> -500_000_000_000L + i * 200_000_000L).toArray(),
                // bw = 56 (max FoR width)
                java.util.stream.LongStream.range(0, n).map(i -> (i % 2 == 0) ? 0L : ((1L << 56) - 1L)).toArray(),
                // overflow range -> must fall back to TAG_RAW cleanly
                java.util.stream.LongStream.range(0, n).map(i -> (i % 2 == 0) ? Long.MIN_VALUE : Long.MAX_VALUE).toArray()
        };
        byte[] expectedTags = {
                com.duckdbj.storage.disk.ColumnCodec.TAG_FOR_LONG_BITPACK,
                com.duckdbj.storage.disk.ColumnCodec.TAG_FOR_LONG_BITPACK,
                com.duckdbj.storage.disk.ColumnCodec.TAG_FOR_LONG_BITPACK,
                com.duckdbj.storage.disk.ColumnCodec.TAG_RAW
        };

        com.duckdbj.storage.ColumnSegment.DecodeScratch scratch = new com.duckdbj.storage.ColumnSegment.DecodeScratch();
        for (int d = 0; d < datasets.length; d++) {
            long[] vals = datasets[d];
            com.duckdbj.storage.ColumnSegment.Builder b =
                    new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.BIGINT, n);
            for (long v : vals) b.appendLong(v);
            com.duckdbj.storage.ColumnSegment seg = b.build();
            var enc = com.duckdbj.storage.disk.ColumnCodec.encode(seg);
            assertEquals(expectedTags[d], enc.tag(), "Unexpected tag for dataset " + d);

            for (boolean simd : new boolean[]{false, true}) {
                for (boolean useScratch : new boolean[]{false, true}) {
                    com.duckdbj.storage.ColumnSegment dec = com.duckdbj.storage.disk.ColumnCodec.decode(
                            com.duckdbj.types.DataType.BIGINT, n, seg.zoneMap, enc.tag(), enc.bytes(), enc.bytes().length,
                            useScratch ? scratch : null, simd);
                    for (int i = 0; i < n; i++) {
                        assertEquals(vals[i], dec.longData[i],
                                "Mismatch dataset=" + d + " simd=" + simd + " row=" + i);
                    }
                }
            }
        }
    }

    @Test
    void testStreamingTopNAndProbeDictJoinCacheParity() throws Exception {
        try (DuckDBJ db = new DuckDBJ(4);
             java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            String ddlProbe = "CREATE TABLE p_dict (k VARCHAR, g1 INTEGER, v DOUBLE)";
            String ddlBuild = "CREATE TABLE b_dict (k VARCHAR, payload VARCHAR, w BIGINT)";
            db.execute(ddlProbe);
            db.execute(ddlBuild);
            st.execute(ddlProbe);
            st.execute(ddlBuild);

            // Populate 5,000 distinct probe keys (> 4096, <= 8192) across 30,000 rows -> 8K dictionary
            var pApp = db.catalog().require("p_dict").appender();
            var bApp = db.catalog().require("b_dict").appender();
            try (java.sql.PreparedStatement psP = conn.prepareStatement("INSERT INTO p_dict VALUES (?, ?, ?)");
                 java.sql.PreparedStatement psB = conn.prepareStatement("INSERT INTO b_dict VALUES (?, ?, ?)")) {
                // Build side: keys 0..2999 unique, keys 3000..3199 duplicated twice (multi-match -3), keys 3200..4999 missing (-1)
                for (int k = 0; k < 3200; k++) {
                    String ks = String.format("id%06d", k);
                    String pay = "pay_" + (k % 100);
                    long w = 1000L + k;
                    bApp.beginRow(); bApp.appendString(0, ks); bApp.appendString(1, pay); bApp.appendLong(2, w); bApp.endRow();
                    psB.setString(1, ks); psB.setString(2, pay); psB.setLong(3, w); psB.addBatch();
                    if (k >= 3000) {
                        bApp.beginRow(); bApp.appendString(0, ks); bApp.appendString(1, pay + "_dup"); bApp.appendLong(2, w + 10); bApp.endRow();
                        psB.setString(1, ks); psB.setString(2, pay + "_dup"); psB.setLong(3, w + 10); psB.addBatch();
                    }
                }
                bApp.commit();
                psB.executeBatch();

                for (int i = 0; i < 30_000; i++) {
                    int k = i % 5000;
                    String ks = String.format("id%06d", k);
                    int g1 = i % 200;
                    double v = (i % 97 == 0) ? Double.NaN : (i % 1000) * 0.25;
                    pApp.beginRow();
                    if (i % 1000 == 0) pApp.appendNull(0); else pApp.appendString(0, ks);
                    pApp.appendInt(1, g1);
                    if (i % 97 == 0) pApp.appendNull(2); else pApp.appendDouble(2, v);
                    pApp.endRow();

                    if (i % 1000 == 0) psP.setNull(1, java.sql.Types.VARCHAR); else psP.setString(1, ks);
                    psP.setInt(2, g1);
                    if (i % 97 == 0) psP.setNull(3, java.sql.Types.DOUBLE); else psP.setDouble(3, v);
                    psP.addBatch();
                    if (i % 5000 == 4999) psP.executeBatch();
                }
                pApp.commit();
                psP.executeBatch();
            }

            // Confirm p_dict.k is dictionary encoded thanks to MAX_DICT_SIZE = 8192
            assertTrue(db.catalog().require("p_dict").rowGroups().get(0).getColumn(0).isDictionaryEncoded);

            String[] queries = {
                    // Direct probe-dictionary join cache: 0-match (-1), 1-match (>=0), multi-match (-3)
                    "SELECT COUNT(*), SUM(b.w), SUM(p.v) FROM p_dict p INNER JOIN b_dict b ON p.k = b.k",
                    // Streaming AggOutputSource -> StreamingTopNSink with DOUBLE DESC + tie-breaker + OFFSET
                    "SELECT p.k, SUM(p.v) AS sv, COUNT(*) AS cnt FROM p_dict p GROUP BY p.k ORDER BY sv DESC, p.k ASC LIMIT 15 OFFSET 5",
                    // Streaming AggOutputSource -> StreamingTopNSink with BIGINT ASC + NULL key
                    "SELECT p.g1, p.k, COUNT(*) AS cnt, SUM(p.v) AS sv FROM p_dict p GROUP BY p.g1, p.k ORDER BY cnt DESC, p.k ASC LIMIT 20"
            };
            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int threads : new int[]{1, 4}) {
                    db.setThreads(threads);
                    QueryResult actual = db.query(sql);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + threads + "]", expected, actual);
                }
            }
        }
    }

    @Test
    void testDistinctCaseAndInAggregatesDoNotCollide() {
        try (DuckDBJ db = new DuckDBJ(2)) {
            db.execute("CREATE TABLE t (grp VARCHAR, prio VARCHAR, val INTEGER)");
            var app = db.catalog().require("t").appender();
            String[] grps = {"MAIL", "SHIP"};
            String[] prios = {"1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW", null};
            for (int i = 0; i < 120; i++) {
                app.beginRow();
                app.appendString(0, grps[i & 1]);
                String p = prios[i % prios.length];
                if (p == null) app.appendNull(1);
                else app.appendString(1, p);
                app.appendInt(2, i + 1);
                app.endRow();
            }
            app.commit();

            String sql = """
                    SELECT
                        grp,
                        SUM(CASE WHEN prio = '1-URGENT' OR prio = '2-HIGH' THEN 1 ELSE 0 END) AS high_cnt,
                        SUM(CASE WHEN prio <> '1-URGENT' AND prio <> '2-HIGH' THEN 1 ELSE 0 END) AS low_cnt,
                        SUM(CASE WHEN prio IN ('1-URGENT') THEN val ELSE 0 END) AS urgent_sum,
                        SUM(CASE WHEN prio IN ('2-HIGH', '3-MEDIUM') THEN val ELSE 0 END) AS mid_sum
                    FROM t
                    GROUP BY grp
                    ORDER BY grp
                    """;

            String plan = db.explain(sql);
            java.util.Set<String> aggArgs = new java.util.HashSet<>();
            java.util.regex.Matcher m = java.util.regex.Pattern.compile("_agg_arg_\\d+").matcher(plan);
            while (m.find()) aggArgs.add(m.group());
            assertEquals(4, aggArgs.size(),
                    "Distinct CASE/IN aggregates must produce 4 distinct _agg_arg_ projections, got " + aggArgs + ":\n" + plan);
            assertFalse(plan.contains("IN (...)"), "IN list pretty() should render literal values:\n" + plan);
            assertFalse(plan.contains("CASE ... END"), "CASE pretty() should render branches:\n" + plan);

            QueryResult res = db.query(sql);
            assertEquals(2, res.rowCount());
            // Compute exact expected values in Java
            for (int g = 0; g < 2; g++) {
                String grp = grps[g];
                long expHigh = 0, expLow = 0, expUrgent = 0, expMid = 0;
                for (int i = 0; i < 120; i++) {
                    if (!grps[i & 1].equals(grp)) continue;
                    String p = prios[i % prios.length];
                    int v = i + 1;
                    if (p != null) {
                        if (p.equals("1-URGENT") || p.equals("2-HIGH")) expHigh++;
                        else expLow++;
                        if (p.equals("1-URGENT")) expUrgent += v;
                        if (p.equals("2-HIGH") || p.equals("3-MEDIUM")) expMid += v;
                    }
                }
                assertEquals(grp, res.getValue(g, 0));
                assertEquals(expHigh, ((Number) res.getValue(g, 1)).longValue(), "high_cnt for " + grp);
                assertEquals(expLow, ((Number) res.getValue(g, 2)).longValue(), "low_cnt for " + grp);
                assertEquals(expUrgent, ((Number) res.getValue(g, 3)).longValue(), "urgent_sum for " + grp);
                assertEquals(expMid, ((Number) res.getValue(g, 4)).longValue(), "mid_sum for " + grp);
            }
        }
    }

    @Test
    void testOrFactoringAndImpliedSingleTablePushdown() {
        try (DuckDBJ db = new DuckDBJ(2)) {
            db.execute("CREATE TABLE part (p_partkey INTEGER, p_brand VARCHAR, p_size INTEGER)");
            db.execute("CREATE TABLE lineitem (l_partkey INTEGER, l_qty DOUBLE, l_mode VARCHAR)");
            db.execute("CREATE TABLE n1 (n_key INTEGER, n_name VARCHAR)");
            db.execute("CREATE TABLE n2 (n_key INTEGER, n_name VARCHAR)");
            db.execute("CREATE TABLE orders (o_n1 INTEGER, o_n2 INTEGER, o_val DOUBLE)");

            var pa = db.catalog().require("part").appender();
            String[] brands = {"B1", "B2", "B3"};
            for (int i = 1; i <= 30; i++) {
                pa.beginRow();
                pa.appendInt(0, i);
                pa.appendString(1, brands[i % 3]);
                pa.appendInt(2, i);
                pa.endRow();
            }
            pa.commit();

            var la = db.catalog().require("lineitem").appender();
            String[] modes = {"AIR", "AIR REG", "SHIP", "TRUCK", null};
            for (int i = 0; i < 60; i++) {
                la.beginRow();
                la.appendInt(0, 1 + (i % 30));
                la.appendDouble(1, (i % 30) + 1.0);
                String m = modes[i % modes.length];
                if (m == null) la.appendNull(2);
                else la.appendString(2, m);
                la.endRow();
            }
            la.commit();

            var n1a = db.catalog().require("n1").appender();
            var n2a = db.catalog().require("n2").appender();
            String[] nations = {"FRANCE", "GERMANY", "USA", "JAPAN"};
            for (int i = 0; i < nations.length; i++) {
                n1a.beginRow(); n1a.appendInt(0, i); n1a.appendString(1, nations[i]); n1a.endRow();
                n2a.beginRow(); n2a.appendInt(0, i); n2a.appendString(1, nations[i]); n2a.endRow();
            }
            n1a.commit();
            n2a.commit();

            var oa = db.catalog().require("orders").appender();
            for (int a = 0; a < nations.length; a++) {
                for (int b = 0; b < nations.length; b++) {
                    oa.beginRow();
                    oa.appendInt(0, a);
                    oa.appendInt(1, b);
                    oa.appendDouble(2, (a + 1) * 10.0 + b);
                    oa.endRow();
                }
            }
            oa.commit();

            // Case A: Q19-style unfactored OR join with reversed equality operand in branch 2
            String qA = """
                    SELECT SUM(l_qty) AS total
                    FROM lineitem, part
                    WHERE (p_partkey = l_partkey AND p_brand = 'B1' AND l_mode IN ('AIR', 'AIR REG') AND l_qty <= 10)
                       OR (l_partkey = p_partkey AND p_brand = 'B2' AND l_mode IN ('AIR', 'AIR REG') AND l_qty >= 20)
                    """;
            String planA = db.explain(qA);
            assertFalse(planA.contains("HashJoin(keys=[]"), "OR factoring must extract join key:\n" + planA);
            assertTrue(planA.contains("Scan(part") && planA.contains("Filters:"), "Expected filters pushed to part/lineitem:\n" + planA);
            int partLine = planA.indexOf("Scan(part");
            int lineLine = planA.indexOf("Scan(lineitem");
            assertTrue(planA.substring(partLine).contains("Filters:") && planA.substring(lineLine).contains("Filters:"),
                    "Both part and lineitem scans should receive pushed filters:\n" + planA);

            double expA = 0.0;
            for (int i = 0; i < 60; i++) {
                int pk = 1 + (i % 30);
                String br = brands[pk % 3];
                String m = modes[i % modes.length];
                double q = (i % 30) + 1.0;
                boolean okMode = "AIR".equals(m) || "AIR REG".equals(m);
                if (okMode && ((br.equals("B1") && q <= 10.0) || (br.equals("B2") && q >= 20.0))) {
                    expA += q;
                }
            }
            assertEquals(expA, ((Number) db.query(qA).getValue(0, 0)).doubleValue(), 1e-6);

            // Case B: Q7-style cross-table OR — must push IN filters to both n1 and n2 AND reject (FR,FR)/(DE,DE)
            String qB = """
                    SELECT n1.n_name, n2.n_name, SUM(o_val) AS rev
                    FROM orders, n1, n2
                    WHERE o_n1 = n1.n_key
                      AND o_n2 = n2.n_key
                      AND ((n1.n_name = 'FRANCE' AND n2.n_name = 'GERMANY')
                           OR (n1.n_name = 'GERMANY' AND n2.n_name = 'FRANCE'))
                    GROUP BY n1.n_name, n2.n_name
                    ORDER BY n1.n_name
                    """;
            String planB = db.explain(qB);
            int n1Pos = planB.indexOf("Scan(n1");
            int n2Pos = planB.indexOf("Scan(n2");
            assertTrue(n1Pos >= 0 && n2Pos >= 0, "Expected scans for n1 and n2:\n" + planB);
            int n1End = planB.indexOf("Scan(", n1Pos + 1);
            int n2End = planB.indexOf("Scan(", n2Pos + 1);
            String n1Block = planB.substring(n1Pos, n1End >= 0 ? n1End : planB.length());
            String n2Block = planB.substring(n2Pos, n2End >= 0 ? n2End : planB.length());
            assertTrue(n1Block.contains("Filters:"), "n1 scan must get implied OR filter:\n" + planB);
            assertTrue(n2Block.contains("Filters:"), "n2 scan must get implied OR filter:\n" + planB);

            QueryResult resB = db.query(qB);
            assertEquals(2, resB.rowCount());
            assertEquals("FRANCE", resB.getValue(0, 0));
            assertEquals("GERMANY", resB.getValue(0, 1));
            assertEquals(11.0, ((Number) resB.getValue(0, 2)).doubleValue(), 1e-6);
            assertEquals("GERMANY", resB.getValue(1, 0));
            assertEquals("FRANCE", resB.getValue(1, 1));
            assertEquals(20.0, ((Number) resB.getValue(1, 2)).doubleValue(), 1e-6);

            // Case C: Unsound pushdown guard — branch 2 does not constrain n1
            String qC = """
                    SELECT COUNT(*) AS cnt
                    FROM orders, n1, n2
                    WHERE o_n1 = n1.n_key
                      AND o_n2 = n2.n_key
                      AND ((n1.n_name = 'FRANCE' AND n2.n_name = 'GERMANY')
                           OR (n2.n_name = 'USA'))
                    """;
            // (FRANCE, GERMANY) = 1 + all 4 (*, USA) = 5 rows
            assertEquals(5L, ((Number) db.query(qC).getValue(0, 0)).longValue());

            // Case D: Dictionary IN / NOT IN with NULLs (3-valued logic)
            assertEquals(36L, ((Number) db.query("SELECT COUNT(*) FROM lineitem WHERE l_mode IN ('AIR', 'AIR REG', 'SHIP')").getValue(0, 0)).longValue());
            assertEquals(12L, ((Number) db.query("SELECT COUNT(*) FROM lineitem WHERE l_mode NOT IN ('AIR', 'AIR REG', 'SHIP')").getValue(0, 0)).longValue());
            assertEquals(0L, ((Number) db.query("SELECT COUNT(*) FROM lineitem WHERE l_mode NOT IN ('AIR', NULL)").getValue(0, 0)).longValue());
        }
    }

    @Test
    void testAggregateEstimateDoesNotOverflowAfterJoinOptimization() {
        try (DuckDBJ db = new DuckDBJ(2)) {
            db.execute("CREATE TABLE a (ak INTEGER, av DOUBLE)");
            db.execute("CREATE TABLE b (bk INTEGER, bv DOUBLE)");
            db.execute("CREATE TABLE c (ck INTEGER, cv DOUBLE)");
            var aa = db.catalog().require("a").appender();
            var ba = db.catalog().require("b").appender();
            var ca = db.catalog().require("c").appender();
            for (int i = 0; i < 500; i++) {
                aa.beginRow(); aa.appendInt(0, i); aa.appendDouble(1, i); aa.endRow();
                ba.beginRow(); ba.appendInt(0, i); ba.appendDouble(1, i); ba.endRow();
                ca.beginRow(); ca.appendInt(0, i); ca.appendDouble(1, i); ca.endRow();
            }
            aa.commit(); ba.commit(); ca.commit();

            String sql = "SELECT ak, SUM(cv) AS s FROM a, b, c WHERE ak = bk AND bk = ck GROUP BY ak";
            String plan = db.explain(sql);
            int aggIdx = plan.indexOf("Aggregate(");
            assertTrue(aggIdx >= 0, "Expected Aggregate node:\n" + plan);
            int estIdx = plan.indexOf("est=", aggIdx);
            int endIdx = plan.indexOf(")", estIdx);
            long est = Long.parseLong(plan.substring(estIdx + 4, endIdx));
            assertTrue(est > 0 && est <= 500,
                    "Aggregate est should reflect post-DP join cardinality (<= 500), got " + est + " in:\n" + plan);
        }
    }

    @Test
    void testNullableNumericColumnCodecCompressionAndRoundTrip() throws Exception {
        int n = 122_880;
        Random rng = new Random(99L);

        // 1. INTEGER with 1% NULLs (negative + small positive range)
        var ib = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.INTEGER, n);
        // 2. DATE with 1% NULLs
        var dtab = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.DATE, n);
        // 3. BIGINT with 1% NULLs (large base + narrow delta)
        var lb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.BIGINT, n);
        // 4. DOUBLE scale=100 with 1% NULLs
        var db2 = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.DOUBLE, n);
        // 5. All-NULL INTEGER
        var allNullInt = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.INTEGER, 1024);
        // 6. All-NULL DOUBLE
        var allNullDbl = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.DOUBLE, 1024);
        // 7. 50%-NULL BIGINT
        var halfNullLong = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.BIGINT, 4096);

        int baseDate = DateUtil.parseDate("2020-01-01");
        for (int i = 0; i < n; i++) {
            boolean isNull = (i % 100 == 0);
            if (isNull) {
                ib.appendNull();
                dtab.appendNull();
                lb.appendNull();
                db2.appendNull();
            } else {
                ib.appendInt(-50 + rng.nextInt(500));
                dtab.appendInt(baseDate + rng.nextInt(365));
                lb.appendLong(100_000_000_000_000L + rng.nextInt(10_000));
                db2.appendDouble((100 + rng.nextInt(50_000)) / 100.0);
            }
        }
        for (int i = 0; i < 1024; i++) { allNullInt.appendNull(); allNullDbl.appendNull(); }
        for (int i = 0; i < 4096; i++) {
            if ((i & 1) == 0) halfNullLong.appendNull();
            else halfNullLong.appendLong(5_000_000_000L + (i & 255));
        }

        com.duckdbj.storage.ColumnSegment[] segs = {
                ib.build(), dtab.build(), lb.build(), db2.build(),
                allNullInt.build(), allNullDbl.build(), halfNullLong.build()
        };
        int[] rawUncompSizes = {n * 4, n * 4, n * 8, n * 8, 1024 * 4, 1024 * 8, 4096 * 8};

        for (int si = 0; si < segs.length; si++) {
            com.duckdbj.storage.ColumnSegment seg = segs[si];
            com.duckdbj.storage.disk.ColumnCodec.EncodedBlock enc = com.duckdbj.storage.disk.ColumnCodec.encode(seg);
            assertNotEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_RAW, enc.tag(),
                    "Nullable segment #" + si + " (" + seg.type + ") must not fall back to TAG_RAW");
            assertTrue(enc.bytes().length < rawUncompSizes[si] / 2,
                    "Nullable segment #" + si + " (" + seg.type + ") expected <50% raw size, got "
                            + enc.bytes().length + " vs " + rawUncompSizes[si]);

            byte[] padded = Arrays.copyOf(enc.bytes(), enc.bytes().length + 64);
            for (boolean simd : new boolean[]{false, true}) {
                for (boolean useScratch : new boolean[]{false, true}) {
                    var scratch = useScratch ? new com.duckdbj.storage.ColumnSegment.DecodeScratch() : null;
                    var dec = com.duckdbj.storage.disk.ColumnCodec.decode(
                            seg.type, seg.rowCount, seg.zoneMap, enc.tag(), padded, enc.bytes().length, scratch, simd);
                    assertArrayEquals(seg.nullBits, dec.nullBits, "nullBits mismatch for seg #" + si);
                    for (int r = 0; r < seg.rowCount; r++) {
                        boolean valid = seg.nullBits == null || (seg.nullBits[r >>> 6] & (1L << (r & 63))) != 0;
                        if (!valid) continue;
                        switch (seg.type) {
                            case INTEGER, DATE -> assertEquals(seg.intData[r], dec.intData[r], "seg #" + si + " r=" + r);
                            case BIGINT -> assertEquals(seg.longData[r], dec.longData[r], "seg #" + si + " r=" + r);
                            case DOUBLE -> assertEquals(
                                    Double.doubleToRawLongBits(seg.doubleData[r]),
                                    Double.doubleToRawLongBits(dec.doubleData[r]),
                                    "seg #" + si + " r=" + r);
                            default -> {}
                        }
                    }
                }
            }
        }

        // End-to-end .duckj save/reopen parity in Stream (0L) and Pool (16MB) modes
        java.nio.file.Path tmp = java.nio.file.Files.createTempFile("duckj_null_codec_", ".duckj");
        try {
            String sql = "SELECT COUNT(*), COUNT(k), SUM(k), MIN(k), MAX(k), COUNT(b), SUM(b), COUNT(v), SUM(v), MIN(v), MAX(v) FROM nt";
            QueryResult expected;
            try (DuckDBJ db = new DuckDBJ(2)) {
                db.execute("CREATE TABLE nt (k INTEGER, b BIGINT, v DOUBLE)");
                var app = db.catalog().require("nt").appender();
                for (int i = 0; i < 150_000; i++) {
                    app.beginRow();
                    if (i % 100 == 0) {
                        app.appendNull(0); app.appendNull(1); app.appendNull(2);
                    } else {
                        app.appendInt(0, (i % 1000) - 250);
                        app.appendLong(1, 10_000_000_000L + (i % 5000));
                        app.appendDouble(2, (i % 2000) / 100.0);
                    }
                    app.endRow();
                }
                app.commit();
                expected = db.query(sql);
                db.saveToFile(tmp);
            }
            for (long poolBytes : new long[]{0L, 16L * 1024 * 1024}) {
                try (DuckDBJ reopened = DuckDBJ.open(tmp, 2, poolBytes)) {
                    QueryResult actual = reopened.query(sql);
                    assertEquals(expected.rowCount(), actual.rowCount());
                    for (int c = 0; c < expected.columnCount(); c++) {
                        assertEquals(String.valueOf(expected.getValue(0, c)), String.valueOf(actual.getValue(0, c)),
                                "pool=" + poolBytes + " col=" + c);
                    }
                }
            }
        } finally {
            java.nio.file.Files.deleteIfExists(tmp);
        }
    }

    @Test
    void testProjectOperatorZeroCopyPassThroughAndParity() {
        var types = new com.duckdbj.types.DataType[]{
                com.duckdbj.types.DataType.VARCHAR,
                com.duckdbj.types.DataType.DOUBLE,
                com.duckdbj.types.DataType.DOUBLE
        };
        var input = com.duckdbj.vector.DataChunk.allocate(types, 2048);
        var sv = (com.duckdbj.vector.StringColumnVector) input.vectors[0];
        var dv1 = (com.duckdbj.vector.DoubleColumnVector) input.vectors[1];
        var dv2 = (com.duckdbj.vector.DoubleColumnVector) input.vectors[2];
        byte[][] dict = {"A".getBytes(StandardCharsets.UTF_8), "B".getBytes(StandardCharsets.UTF_8)};
        sv.isDictionaryEncoded = true;
        sv.dictValues = dict;
        sv.dictSize = 2;
        sv.ensureDictCodes(2048);
        for (int i = 0; i < 2048; i++) {
            sv.dictCodes[i] = i & 1;
            dv1.data[i] = i * 1.5;
            dv2.data[i] = (i % 10) * 0.01;
        }
        input.count = 2048;
        var sel = new com.duckdbj.vector.SelectionVector(2048);
        for (int i = 0; i < 1900; i++) sel.indices[i] = i + (i / 13); // ~93% selectivity, sparse indices
        sel.size = 1900;
        input.sel = sel;

        try (var ctx = new com.duckdbj.exec.ExecutionContext(1)) {
            // Subtest A: pure ColRef projection -> zero-copy pass-through preserving sel & vector refs
            var pureProj = new com.duckdbj.exec.ProjectOperator(
                    java.util.List.of(
                            new com.duckdbj.plan.BoundExpr.ColRef(1, "d1", com.duckdbj.types.DataType.DOUBLE),
                            new com.duckdbj.plan.BoundExpr.ColRef(0, "s0", com.duckdbj.types.DataType.VARCHAR)
                    ),
                    new com.duckdbj.types.DataType[]{com.duckdbj.types.DataType.DOUBLE, com.duckdbj.types.DataType.VARCHAR}
            );
            var stA = pureProj.createLocalState(ctx);
            com.duckdbj.vector.DataChunk[] emittedA = new com.duckdbj.vector.DataChunk[1];
            stA.execute(input, c -> emittedA[0] = c);
            assertNotNull(emittedA[0]);
            assertSame(sel, emittedA[0].sel, "Pure ColRef projection must preserve SelectionVector zero-copy");
            assertEquals(input.count, emittedA[0].count);
            assertSame(input.vectors[1], emittedA[0].vectors[0]);
            assertSame(input.vectors[0], emittedA[0].vectors[1]);

            // Subtest B: Q1-style high-selectivity safe DOUBLE arithmetic + ColRef pass-through
            var exprQ1 = new com.duckdbj.plan.BoundExpr.Binary("*",
                    new com.duckdbj.plan.BoundExpr.ColRef(1, "d1", com.duckdbj.types.DataType.DOUBLE),
                    new com.duckdbj.plan.BoundExpr.Binary("-",
                            com.duckdbj.plan.BoundExpr.Const.ofDouble(1.0),
                            new com.duckdbj.plan.BoundExpr.ColRef(2, "d2", com.duckdbj.types.DataType.DOUBLE),
                            com.duckdbj.types.DataType.DOUBLE),
                    com.duckdbj.types.DataType.DOUBLE);
            var mixedProj = new com.duckdbj.exec.ProjectOperator(
                    java.util.List.of(
                            new com.duckdbj.plan.BoundExpr.ColRef(0, "s0", com.duckdbj.types.DataType.VARCHAR),
                            new com.duckdbj.plan.BoundExpr.ColRef(1, "d1", com.duckdbj.types.DataType.DOUBLE),
                            exprQ1
                    ),
                    types
            );
            var stB = mixedProj.createLocalState(ctx);
            com.duckdbj.vector.DataChunk[] emittedB = new com.duckdbj.vector.DataChunk[1];
            stB.execute(input, c -> emittedB[0] = c);
            assertNotNull(emittedB[0]);
            assertSame(sel, emittedB[0].sel, "High-selectivity safe DOUBLE projection must preserve SelectionVector zero-copy");
            assertSame(input.vectors[0], emittedB[0].vectors[0]);
            assertSame(input.vectors[1], emittedB[0].vectors[1]);
            var outD = ((com.duckdbj.vector.DoubleColumnVector) emittedB[0].vectors[2]).data;
            for (int i = 0; i < sel.size; i++) {
                int r = sel.indices[i];
                double expected = dv1.data[r] * (1.0 - dv2.data[r]);
                assertEquals(Double.doubleToRawLongBits(expected), Double.doubleToRawLongBits(outD[r]),
                        "Bit mismatch at selected slot " + r);
            }

            // Subtest C: low selectivity (<75%) & division fall back to compaction
            var lowSel = new com.duckdbj.vector.SelectionVector(2048);
            for (int i = 0; i < 500; i++) lowSel.indices[i] = i * 4 + 1;
            lowSel.size = 500;
            input.sel = lowSel;
            dv2.data[0] = 0.0; // unselected row has zero
            var stLow = mixedProj.createLocalState(ctx);
            com.duckdbj.vector.DataChunk[] emittedLow = new com.duckdbj.vector.DataChunk[1];
            stLow.execute(input, c -> emittedLow[0] = c);
            assertNull(emittedLow[0].sel, "Low-selectivity chunk must compact to dense");
            assertEquals(500, emittedLow[0].count);

            input.sel = sel;
            var divExpr = new com.duckdbj.plan.BoundExpr.Binary("/",
                    new com.duckdbj.plan.BoundExpr.ColRef(1, "d1", com.duckdbj.types.DataType.DOUBLE),
                    new com.duckdbj.plan.BoundExpr.ColRef(2, "d2", com.duckdbj.types.DataType.DOUBLE),
                    com.duckdbj.types.DataType.DOUBLE);
            var divProj = new com.duckdbj.exec.ProjectOperator(
                    java.util.List.of(divExpr),
                    new com.duckdbj.types.DataType[]{com.duckdbj.types.DataType.DOUBLE});
            var stDiv = divProj.createLocalState(ctx);
            com.duckdbj.vector.DataChunk[] emittedDiv = new com.duckdbj.vector.DataChunk[1];
            stDiv.execute(input, c -> emittedDiv[0] = c);
            assertNull(emittedDiv[0].sel, "Division expression must compact to dense");
            assertEquals(1900, emittedDiv[0].count);

            dv1.validity.setNull(10, 2048);
            var stNull = mixedProj.createLocalState(ctx);
            com.duckdbj.vector.DataChunk[] emittedNull = new com.duckdbj.vector.DataChunk[1];
            stNull.execute(input, c -> emittedNull[0] = c);
            assertNull(emittedNull[0].sel, "Nullable computed input must compact to dense");
            assertEquals(1900, emittedNull[0].count);
        }
    }

    @Test
    void testParallelSortSinkCorrectnessStabilityAndEdgeCases() {
        int n = 60_000;
        var types = new com.duckdbj.types.DataType[]{
                com.duckdbj.types.DataType.INTEGER,
                com.duckdbj.types.DataType.DOUBLE,
                com.duckdbj.types.DataType.BIGINT,
                com.duckdbj.types.DataType.VARCHAR,
                com.duckdbj.types.DataType.DOUBLE,
                com.duckdbj.types.DataType.INTEGER // original row id for stability check
        };
        var buf = new com.duckdbj.exec.ColumnarBuffer(types, n);
        Random rng = new Random(777L);
        for (int i = 0; i < n; i++) {
            buf.intCols[0][i] = rng.nextInt(200) - 100; // heavy ties for stability test
            buf.doubleCols[1][i] = (rng.nextInt(10_000) - 5_000) * 0.25;
            buf.longCols[2][i] = rng.nextLong() % 1_000_000L;
            byte[] s = ("k_" + (rng.nextInt(5000))).getBytes(StandardCharsets.UTF_8);
            buf.appendStringRaw(3, i, s, 0, s.length);
            if (i % 20 == 0) {
                buf.setNull(4, i);
            } else {
                buf.doubleCols[4][i] = (rng.nextInt(2000) - 1000) * 0.5;
            }
            buf.intCols[5][i] = i;
        }
        buf.rowCount = n;

        var specs = java.util.List.of(
                new Object[]{java.util.List.of(
                        new com.duckdbj.plan.BoundExpr.SortKey(1, false),
                        new com.duckdbj.plan.BoundExpr.SortKey(0, true)), 100, 25_000},
                new Object[]{java.util.List.of(
                        new com.duckdbj.plan.BoundExpr.SortKey(0, true)), -1, 0},
                new Object[]{java.util.List.of(
                        new com.duckdbj.plan.BoundExpr.SortKey(2, false)), -1, 0},
                new Object[]{java.util.List.of(
                        new com.duckdbj.plan.BoundExpr.SortKey(4, true, true)), -1, 0},
                new Object[]{java.util.List.of(
                        new com.duckdbj.plan.BoundExpr.SortKey(4, false, false)), -1, 0},
                new Object[]{java.util.List.of(
                        new com.duckdbj.plan.BoundExpr.SortKey(3, true)), -1, 0}
        );

        try (var ctx4 = new com.duckdbj.exec.ExecutionContext(4)) {
            for (int si = 0; si < specs.size(); si++) {
                @SuppressWarnings("unchecked")
                var keys = (java.util.List<com.duckdbj.plan.BoundExpr.SortKey>) specs.get(si)[0];
                int lim = (Integer) specs.get(si)[1];
                int off = (Integer) specs.get(si)[2];
                var seq = com.duckdbj.exec.SortSink.sort(buf, keys, lim, off);
                var par = com.duckdbj.exec.SortSink.sort(buf, keys, lim, off, ctx4);
                assertEquals(seq.rowCount, par.rowCount, "case=" + si + " rowCount mismatch");
                for (int r = 0; r < seq.rowCount; r++) {
                    for (int c = 0; c < types.length; c++) {
                        assertEquals(seq.getBoxed(c, r), par.getBoxed(c, r),
                                "case=" + si + " row=" + r + " col=" + c + " mismatch");
                    }
                }
            }
        }
    }

    @Test
    void testParallelHashJoinBuildParityAcrossAllModes() throws Exception {
        try (DuckDBJ db = new DuckDBJ(4);
             java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            String[] ddls = {
                    "CREATE TABLE b_direct (k INTEGER, v DOUBLE)",
                    "CREATE TABLE b_int (k INTEGER, v DOUBLE)",
                    "CREATE TABLE b_long (k BIGINT, k1 INTEGER, k2 INTEGER, v DOUBLE)",
                    "CREATE TABLE b_str (k VARCHAR, v DOUBLE)",
                    "CREATE TABLE p (kd INTEGER, ki INTEGER, kl BIGINT, k1 INTEGER, k2 INTEGER, ks VARCHAR, w DOUBLE)"
            };
            for (String ddl : ddls) {
                db.execute(ddl);
                st.execute(ddl);
            }

            java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckj_pjoin_");
            try {
                // b_direct: 60K unique dense ints
                var bd = new StringBuilder();
                for (int i = 0; i < 60_000; i++) bd.append(i).append(',').append(i * 0.5).append('\n');
                java.nio.file.Path fbd = dir.resolve("bd.csv");
                java.nio.file.Files.writeString(fbd, bd);

                // b_int: 60K rows with duplicates and ~5% NULL keys
                var bi = new StringBuilder();
                Random rng = new Random(42L);
                for (int i = 0; i < 60_000; i++) {
                    if (i % 20 == 0) bi.append(',').append(i).append('\n');
                    else bi.append(rng.nextInt(30_000)).append(',').append(i & 255).append('\n');
                }
                java.nio.file.Path fbi = dir.resolve("bi.csv");
                java.nio.file.Files.writeString(fbi, bi);

                // b_long: 60K rows (BIGINT + 2xINT composite) with duplicates and NULLs
                var bl = new StringBuilder();
                for (int i = 0; i < 60_000; i++) {
                    if (i % 25 == 0) bl.append(",,,").append(i & 127).append('\n');
                    else bl.append(10_000_000_000L + rng.nextInt(30_000)).append(',')
                           .append(rng.nextInt(300)).append(',')
                           .append(rng.nextInt(100)).append(',')
                           .append(i & 127).append('\n');
                }
                java.nio.file.Path fbl = dir.resolve("bl.csv");
                java.nio.file.Files.writeString(fbl, bl);

                // b_str: 50K unique strings + NULLs
                var bs = new StringBuilder();
                for (int i = 0; i < 50_000; i++) {
                    if (i % 50 == 0) bs.append(',').append(i & 63).append('\n');
                    else bs.append("str_key_").append(i).append(',').append(i & 63).append('\n');
                }
                java.nio.file.Path fbs = dir.resolve("bs.csv");
                java.nio.file.Files.writeString(fbs, bs);

                // p: 120K probe rows
                var pp = new StringBuilder();
                for (int i = 0; i < 120_000; i++) {
                    if (i % 17 == 0) {
                        pp.append(",,,,,,").append(i & 31).append('\n');
                    } else {
                        pp.append(rng.nextInt(70_000)).append(',')
                          .append(rng.nextInt(35_000)).append(',')
                          .append(10_000_000_000L + rng.nextInt(35_000)).append(',')
                          .append(rng.nextInt(350)).append(',')
                          .append(rng.nextInt(120)).append(',')
                          .append("str_key_").append(rng.nextInt(60_000)).append(',')
                          .append(i & 31).append('\n');
                    }
                }
                java.nio.file.Path fp = dir.resolve("p.csv");
                java.nio.file.Files.writeString(fp, pp);

                String[] names = {"b_direct", "b_int", "b_long", "b_str", "p"};
                java.nio.file.Path[] files = {fbd, fbi, fbl, fbs, fp};
                for (int i = 0; i < names.length; i++) {
                    db.loadCsv(names[i], files[i], ',', false);
                    st.execute("COPY " + names[i] + " FROM '" + files[i].toAbsolutePath() + "' (DELIMITER ',', HEADER false)");
                }

                String[] queries = {
                        "SELECT COUNT(*), SUM(b.v), SUM(p.w) FROM p JOIN b_direct b ON p.kd = b.k",
                        "SELECT COUNT(*), SUM(b.v), SUM(p.w) FROM p JOIN b_int b ON p.ki = b.k",
                        "SELECT COUNT(*), SUM(b.v), SUM(p.w) FROM p JOIN b_long b ON p.kl = b.k",
                        "SELECT COUNT(*), SUM(b.v), SUM(p.w) FROM p JOIN b_long b ON p.k1 = b.k1 AND p.k2 = b.k2",
                        "SELECT COUNT(*), SUM(b.v), SUM(p.w) FROM p JOIN b_str b ON p.ks = b.k"
                };
                for (String sql : queries) {
                    var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                    for (int t : new int[]{1, 4}) {
                        db.setThreads(t);
                        db.setBloomFilterEnabled(true);
                        QueryResult actual = db.query(sql);
                        DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                    }
                }
            } finally {
                try (var walk = java.nio.file.Files.walk(dir)) {
                    walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                        try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                    });
                }
            }
        }
    }

    @Test
    void testHashJoinTableRadixPartitionShiftCacheLineAlignmentAndNoBloomParity() throws Exception {
        // 1. Verify cache-line-aligned shift when Bloom filter is active and fits within buckets
        assertEquals(12, com.duckdbj.exec.HashJoinTable.radixPartitionShift(65_536, 16_384, 4, true));
        assertEquals(11, com.duckdbj.exec.HashJoinTable.radixPartitionShift(65_536, 16_384, 8, true));
        // When Bloom is disabled or too small for 64-byte cache-line isolation, partition by head[] high bits
        assertEquals(14, com.duckdbj.exec.HashJoinTable.radixPartitionShift(65_536, 16_384, 4, false));
        assertEquals(14, com.duckdbj.exec.HashJoinTable.radixPartitionShift(65_536, 16, 4, true));
        assertEquals(13, com.duckdbj.exec.HashJoinTable.radixPartitionShift(65_536, 32, 8, true));
        assertEquals(14, com.duckdbj.exec.HashJoinTable.radixPartitionShift(65_536, 131_072, 4, true));

        // 2. Verify 1T vs 4T parity for INT_KEY (with duplicates), LONG_KEY, and STR_KEY with bloom=false and bloom=true
        try (DuckDBJ db = new DuckDBJ(4)) {
            db.execute("CREATE TABLE hj_int (k INTEGER, v DOUBLE)");
            db.execute("CREATE TABLE hj_long (k BIGINT, v DOUBLE)");
            db.execute("CREATE TABLE hj_str (k VARCHAR, v DOUBLE)");
            db.execute("CREATE TABLE hj_probe (ki INTEGER, kl BIGINT, ks VARCHAR, w DOUBLE)");

            var ai = db.catalog().require("hj_int").appender();
            var al = db.catalog().require("hj_long").appender();
            var as = db.catalog().require("hj_str").appender();
            var ap = db.catalog().require("hj_probe").appender();
            Random rng = new Random(1337L);
            for (int i = 0; i < 40_000; i++) {
                if (i % 19 == 0) {
                    ai.beginRow(); ai.appendNull(0); ai.appendDouble(1, i); ai.endRow();
                    al.beginRow(); al.appendNull(0); al.appendDouble(1, i); al.endRow();
                    as.beginRow(); as.appendNull(0); as.appendDouble(1, i); as.endRow();
                } else {
                    int key = rng.nextInt(15_000); // duplicates force INT_KEY (not DIRECT_INT)
                    ai.beginRow(); ai.appendInt(0, key); ai.appendDouble(1, i & 127); ai.endRow();
                    al.beginRow(); al.appendLong(0, 1_000_000_000L + key); al.appendDouble(1, i & 127); al.endRow();
                    as.beginRow(); as.appendString(0, "k_" + key); as.appendDouble(1, i & 127); as.endRow();
                }
            }
            for (int i = 0; i < 60_000; i++) {
                ap.beginRow();
                if (i % 23 == 0) {
                    ap.appendNull(0); ap.appendNull(1); ap.appendNull(2);
                } else {
                    int key = rng.nextInt(20_000);
                    ap.appendInt(0, key);
                    ap.appendLong(1, 1_000_000_000L + key);
                    ap.appendString(2, "k_" + key);
                }
                ap.appendDouble(3, i & 63);
                ap.endRow();
            }
            ai.commit(); al.commit(); as.commit(); ap.commit();

            String[] queries = {
                    "SELECT COUNT(*), SUM(b.v), SUM(p.w) FROM hj_probe p JOIN hj_int b ON p.ki = b.k",
                    "SELECT COUNT(*), SUM(b.v), SUM(p.w) FROM hj_probe p JOIN hj_long b ON p.kl = b.k",
                    "SELECT COUNT(*), SUM(b.v), SUM(p.w) FROM hj_probe p JOIN hj_str b ON p.ks = b.k"
            };
            for (String sql : queries) {
                db.setThreads(1);
                db.setBloomFilterEnabled(false);
                QueryResult expected = db.query(sql);

                for (boolean bloom : new boolean[]{false, true}) {
                    db.setThreads(4);
                    db.setBloomFilterEnabled(bloom);
                    QueryResult actual = db.query(sql);
                    assertEquals(expected.rowCount(), actual.rowCount(), sql + " bloom=" + bloom);
                    assertEquals(expected.getValue(0, 0), actual.getValue(0, 0), sql + " count bloom=" + bloom);
                    assertEquals((Double) expected.getValue(0, 1), (Double) actual.getValue(0, 1), 1e-6, sql + " sum(b.v) bloom=" + bloom);
                    assertEquals((Double) expected.getValue(0, 2), (Double) actual.getValue(0, 2), 1e-6, sql + " sum(p.w) bloom=" + bloom);
                }
            }
        }
    }

    @Test
    void testCountDistinctVarcharFastPathEdgeCasesAndParity() {
        var countSpec = new com.duckdbj.plan.BoundExpr.AggSpec(
                com.duckdbj.plan.BoundExpr.AggSpec.AggFunc.COUNT,
                new com.duckdbj.plan.BoundExpr.ColRef(1, "v", com.duckdbj.types.DataType.VARCHAR),
                com.duckdbj.types.DataType.BIGINT, "c", false);
        var sumSpec = new com.duckdbj.plan.BoundExpr.AggSpec(
                com.duckdbj.plan.BoundExpr.AggSpec.AggFunc.SUM,
                new com.duckdbj.plan.BoundExpr.ColRef(1, "v", com.duckdbj.types.DataType.VARCHAR),
                com.duckdbj.types.DataType.BIGINT, "s", false);
        var minSpec = new com.duckdbj.plan.BoundExpr.AggSpec(
                com.duckdbj.plan.BoundExpr.AggSpec.AggFunc.MIN,
                new com.duckdbj.plan.BoundExpr.ColRef(1, "v", com.duckdbj.types.DataType.VARCHAR),
                com.duckdbj.types.DataType.VARCHAR, "m", false);

        assertTrue(com.duckdbj.exec.DistinctHashAggregateSink.isFastCountDistinctVarcharEligible(
                0, new com.duckdbj.types.DataType[0], true, 1, com.duckdbj.types.DataType.VARCHAR, java.util.List.of(countSpec)));
        assertTrue(com.duckdbj.exec.DistinctHashAggregateSink.isFastCountDistinctVarcharEligible(
                1, new com.duckdbj.types.DataType[]{com.duckdbj.types.DataType.VARCHAR}, true, 1, com.duckdbj.types.DataType.VARCHAR, java.util.List.of(countSpec, countSpec)));
        assertFalse(com.duckdbj.exec.DistinctHashAggregateSink.isFastCountDistinctVarcharEligible(
                1, new com.duckdbj.types.DataType[]{com.duckdbj.types.DataType.INTEGER}, true, 1, com.duckdbj.types.DataType.VARCHAR, java.util.List.of(countSpec)));
        assertFalse(com.duckdbj.exec.DistinctHashAggregateSink.isFastCountDistinctVarcharEligible(
                2, new com.duckdbj.types.DataType[]{com.duckdbj.types.DataType.VARCHAR, com.duckdbj.types.DataType.VARCHAR}, true, 1, com.duckdbj.types.DataType.VARCHAR, java.util.List.of(countSpec)));
        assertFalse(com.duckdbj.exec.DistinctHashAggregateSink.isFastCountDistinctVarcharEligible(
                1, new com.duckdbj.types.DataType[]{com.duckdbj.types.DataType.VARCHAR}, true, 1, com.duckdbj.types.DataType.VARCHAR, java.util.List.of(sumSpec)));
        assertFalse(com.duckdbj.exec.DistinctHashAggregateSink.isFastCountDistinctVarcharEligible(
                1, new com.duckdbj.types.DataType[]{com.duckdbj.types.DataType.VARCHAR}, true, 1, com.duckdbj.types.DataType.VARCHAR, java.util.List.of(minSpec)));

        try (DuckDBJ db = new DuckDBJ(4)) {
            db.execute("CREATE TABLE cd_empty (grp VARCHAR, val VARCHAR)");
            db.execute("CREATE TABLE cd_edge (grp VARCHAR, val VARCHAR, keep INTEGER)");
            db.execute("CREATE TABLE cd_flat (grp VARCHAR, val VARCHAR)");

            var ae = db.catalog().require("cd_edge").appender();
            String[] vals = {
                    "",
                    "a",
                    "ab",
                    "abcdefgh",           // len 8
                    "abcdefghi",          // len 9
                    "abcdefghijklmnop",   // len 16
                    "PREFIX12_MIDDLE_A_SUFFIX12", // len 26, same first8 & last8
                    "PREFIX12_MIDDLE_B_SUFFIX12", // len 26, same first8 & last8
                    "PREFIX12_MIDDLE_C_SUFFIX12",
                    "héllo_wörld_ß",      // multi-byte UTF-8
                    "héllo_wörld_€"
            };
            String[] grps = {"g1", "g2", "g3", "g_all_null", "g_filtered_out"};
            for (int i = 0; i < 25_000; i++) {
                ae.beginRow();
                if (i % 50 == 0) {
                    ae.appendNull(0);
                    ae.appendString(1, vals[i % vals.length]);
                    ae.appendInt(2, 1);
                } else {
                    String g = grps[i % grps.length];
                    ae.appendString(0, g);
                    if (g.equals("g_all_null") || i % 11 == 0) ae.appendNull(1);
                    else ae.appendString(1, vals[i % vals.length]);
                    ae.appendInt(2, g.equals("g_filtered_out") ? 0 : 1);
                }
                ae.endRow();
            }
            ae.commit();

            var af = db.catalog().require("cd_flat").appender();
            for (int i = 0; i < 22_000; i++) {
                af.beginRow();
                // >9000 distinct values in both grp and val so both columns are flat-encoded
                int gk = i % 9500;
                int vk = i % 11000;
                af.appendString(0, "flat_grp_" + gk);
                if (i % 13 == 0) af.appendNull(1);
                else af.appendString(1, "PREFIX12_V_" + vk + "_SUFFIX12");
                af.endRow();
            }
            af.commit();

            String[] queries = {
                    "SELECT COUNT(DISTINCT val) FROM cd_empty",
                    "SELECT grp, COUNT(DISTINCT val) FROM cd_empty GROUP BY grp ORDER BY grp NULLS FIRST",
                    "SELECT COUNT(DISTINCT val) FROM cd_edge",
                    "SELECT grp, COUNT(DISTINCT val) FROM cd_edge GROUP BY grp ORDER BY grp NULLS FIRST",
                    "SELECT grp, COUNT(DISTINCT val) FROM cd_edge WHERE keep = 1 GROUP BY grp ORDER BY grp NULLS FIRST",
                    "SELECT grp, COUNT(DISTINCT val), COUNT(DISTINCT val) FROM cd_edge GROUP BY grp ORDER BY grp NULLS FIRST",
                    "SELECT COUNT(DISTINCT val) FROM cd_flat",
                    "SELECT grp, COUNT(DISTINCT val) FROM cd_flat GROUP BY grp ORDER BY grp NULLS FIRST"
            };
            for (String sql : queries) {
                db.setThreads(1);
                db.setSimdEnabled(false);
                QueryResult expected = db.query(sql);

                for (int t : new int[]{1, 4}) {
                    db.setThreads(t);
                    db.setSimdEnabled(true);
                    QueryResult actual = db.query(sql);
                    assertEquals(expected.rowCount(), actual.rowCount(), sql + " [T=" + t + "]");
                    for (int r = 0; r < expected.rowCount(); r++) {
                        for (int c = 0; c < expected.columnCount(); c++) {
                            assertEquals(expected.getValue(r, c), actual.getValue(r, c),
                                    sql + " [T=" + t + ", r=" + r + ", c=" + c + "]");
                        }
                    }
                }
            }
            // Explicitly verify empty table & filtered-out group & all-null group semantics
            QueryResult emptyScalar = db.query("SELECT COUNT(DISTINCT val) FROM cd_empty");
            assertEquals(1, emptyScalar.rowCount());
            assertEquals(0L, emptyScalar.getValue(0, 0));

            QueryResult emptyGrp = db.query("SELECT grp, COUNT(DISTINCT val) FROM cd_empty GROUP BY grp");
            assertEquals(0, emptyGrp.rowCount());

            QueryResult filtered = db.query("SELECT grp, COUNT(DISTINCT val) FROM cd_edge WHERE keep = 1 GROUP BY grp ORDER BY grp NULLS FIRST");
            for (int r = 0; r < filtered.rowCount(); r++) {
                assertNotEquals("g_filtered_out", filtered.getValue(r, 0));
                if ("g_all_null".equals(filtered.getValue(r, 0))) {
                    assertEquals(0L, filtered.getValue(r, 1));
                }
            }
        }
    }

    @Test
    void testSimdBranchlessLutFilterParityAndExactSizedOutSel() {
        int[] counts = {0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 2047, 2048};
        Random rng = new Random(2027L);
        for (int n : counts) {
            int[] ints = new int[n];
            long[] longs = new long[n];
            double[] doubles = new double[n];
            for (int i = 0; i < n; i++) {
                if (i == 0) {
                    ints[i] = Integer.MIN_VALUE;
                    longs[i] = Long.MIN_VALUE;
                    doubles[i] = Double.NaN;
                } else if (i == 1) {
                    ints[i] = Integer.MAX_VALUE;
                    longs[i] = Long.MAX_VALUE;
                    doubles[i] = -0.0;
                } else if (i == 2) {
                    ints[i] = 42;
                    longs[i] = 42L;
                    doubles[i] = 42.0;
                } else {
                    ints[i] = rng.nextInt(100) - 50;
                    longs[i] = rng.nextInt(100) - 50;
                    doubles[i] = (i % 29 == 0) ? Double.NaN : (rng.nextInt(100) - 50) * 0.5;
                }
            }
            // Exact-sized output buffers guarantee zero OOB writes on 100%-match/partial/0%-match masks
            int[] selSc = new int[n];
            int[] selSi = new int[n];
            for (boolean li : new boolean[]{false, true}) {
                for (boolean hi : new boolean[]{false, true}) {
                    for (int[] bounds : new int[][]{{-20, 20}, {-100, 100}, {100, -100}, {0, 0}}) {
                        int cs = SimdKernels.filterIntRange(ints, n, bounds[0], li, bounds[1], hi, selSc, false);
                        int cv = SimdKernels.filterIntRange(ints, n, bounds[0], li, bounds[1], hi, selSi, true);
                        assertEquals(cs, cv, "intRange n=" + n);
                        assertArrayEquals(Arrays.copyOf(selSc, cs), Arrays.copyOf(selSi, cv));

                        cs = SimdKernels.filterLongRange(longs, n, bounds[0], li, bounds[1], hi, selSc, false);
                        cv = SimdKernels.filterLongRange(longs, n, bounds[0], li, bounds[1], hi, selSi, true);
                        assertEquals(cs, cv, "longRange n=" + n);
                        assertArrayEquals(Arrays.copyOf(selSc, cs), Arrays.copyOf(selSi, cv));

                        cs = SimdKernels.filterDoubleRange(doubles, n, bounds[0], li, bounds[1], hi, selSc, false);
                        cv = SimdKernels.filterDoubleRange(doubles, n, bounds[0], li, bounds[1], hi, selSi, true);
                        assertEquals(cs, cv, "doubleRange n=" + n);
                        assertArrayEquals(Arrays.copyOf(selSc, cs), Arrays.copyOf(selSi, cv));
                    }
                }
            }
            for (int op = 0; op < 6; op++) {
                for (int target : new int[]{-100, 0, 42, 100}) {
                    int cs = SimdKernels.filterIntCmp(ints, n, target, op, selSc, false);
                    int cv = SimdKernels.filterIntCmp(ints, n, target, op, selSi, true);
                    assertEquals(cs, cv, "intCmp n=" + n + " op=" + op);
                    assertArrayEquals(Arrays.copyOf(selSc, cs), Arrays.copyOf(selSi, cv));

                    cs = SimdKernels.filterLongCmp(longs, n, target, op, selSc, false);
                    cv = SimdKernels.filterLongCmp(longs, n, target, op, selSi, true);
                    assertEquals(cs, cv, "longCmp n=" + n + " op=" + op);
                    assertArrayEquals(Arrays.copyOf(selSc, cs), Arrays.copyOf(selSi, cv));

                    cs = SimdKernels.filterDoubleCmp(doubles, n, target, op, selSc, false);
                    cv = SimdKernels.filterDoubleCmp(doubles, n, target, op, selSi, true);
                    assertEquals(cs, cv, "doubleCmp n=" + n + " op=" + op);
                    assertArrayEquals(Arrays.copyOf(selSc, cs), Arrays.copyOf(selSi, cv));
                }
            }
        }

        // Undersized outSel fallback safety when caller allocates fewer slots than count
        int[] smallInts = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        long[] smallLongs = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        double[] smallDoubles = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        int[] tiny = new int[2];
        assertEquals(1, SimdKernels.filterIntCmp(smallInts, smallInts.length, 10, 0, tiny, true));
        assertEquals(9, tiny[0]);
        assertEquals(1, SimdKernels.filterIntRange(smallInts, smallInts.length, 10, true, 10, true, tiny, true));
        assertEquals(9, tiny[0]);
        assertEquals(1, SimdKernels.filterLongCmp(smallLongs, smallLongs.length, 10L, 0, tiny, true));
        assertEquals(9, tiny[0]);
        assertEquals(1, SimdKernels.filterLongRange(smallLongs, smallLongs.length, 10L, true, 10L, true, tiny, true));
        assertEquals(9, tiny[0]);
        assertEquals(1, SimdKernels.filterDoubleCmp(smallDoubles, smallDoubles.length, 10.0, 0, tiny, true));
        assertEquals(9, tiny[0]);
        assertEquals(1, SimdKernels.filterDoubleRange(smallDoubles, smallDoubles.length, 10.0, true, 10.0, true, tiny, true));
        assertEquals(9, tiny[0]);
    }

    @Test
    void testInline16StringRoundTripAndMultiKeyCanonicalDictAggParity() throws Exception {
        // 1. Bit-exact round-trip of loadFirst8 / loadLast8 / writeInline16 across lengths 0..16
        byte[] buf = new byte[32];
        byte[][] samples = {
                new byte[0],
                new byte[]{(byte) 0xFF},
                new byte[]{0x00, 0x7F},
                new byte[]{0x01, 0x02, 0x03},
                new byte[]{0x10, 0x20, 0x30, 0x40},
                "56789".getBytes(StandardCharsets.UTF_8),
                "abcdef".getBytes(StandardCharsets.UTF_8),
                "héllo!".getBytes(StandardCharsets.UTF_8), // 7 bytes UTF-8
                new byte[]{(byte) 0x80, (byte) 0xFE, 0x00, 0x01, (byte) 0xFF, 0x55, (byte) 0xAA, 0x7F}, // 8 bytes
                "123456789".getBytes(StandardCharsets.UTF_8), // 9
                "0123456789".getBytes(StandardCharsets.UTF_8), // 10
                "abcdefghijk".getBytes(StandardCharsets.UTF_8), // 11
                "abcdefghijkl".getBytes(StandardCharsets.UTF_8), // 12
                "0123456789abc".getBytes(StandardCharsets.UTF_8), // 13
                "0123456789abcd".getBytes(StandardCharsets.UTF_8), // 14
                "0123456789abcde".getBytes(StandardCharsets.UTF_8), // 15
                "0123456789abcdef".getBytes(StandardCharsets.UTF_8) // 16
        };
        for (int len = 0; len <= 16; len++) {
            byte[] s = samples[len];
            assertEquals(len, s.length);
            long f8 = com.duckdbj.exec.HashAggregateSink.loadFirst8(s, 0, len);
            long l8 = com.duckdbj.exec.HashAggregateSink.loadLast8(s, 0, len);
            Arrays.fill(buf, (byte) 0xCC);
            com.duckdbj.exec.HashAggregateSink.writeInline16(buf, 3, len, f8, l8);
            assertArrayEquals(s, Arrays.copyOfRange(buf, 3, 3 + len), "inline16 len=" + len);
            // Verify zero bytes written outside [3, 3 + len)
            for (int k = 0; k < 3; k++) assertEquals((byte) 0xCC, buf[k]);
            for (int k = 3 + len; k < buf.length; k++) assertEquals((byte) 0xCC, buf[k]);
        }
        // Also test multi-byte UTF-8 for len 16
        byte[] utf16 = "éééééééé".getBytes(StandardCharsets.UTF_8);
        assertEquals(16, utf16.length);
        long uf = com.duckdbj.exec.HashAggregateSink.loadFirst8(utf16, 0, 16);
        long ul = com.duckdbj.exec.HashAggregateSink.loadLast8(utf16, 0, 16);
        Arrays.fill(buf, (byte) 0x55);
        com.duckdbj.exec.HashAggregateSink.writeInline16(buf, 0, 16, uf, ul);
        assertArrayEquals(utf16, Arrays.copyOfRange(buf, 0, 16));

        // 2. Multi-key 6-key (H2O_G10-like), 5-key (CB_Q39-like), and mixed dict+flat canonical column parity
        try (DuckDBJ db = new DuckDBJ(4);
             java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            String ddl6 = "CREATE TABLE t6 (id1 VARCHAR, id2 VARCHAR, id3 VARCHAR, id4 INTEGER, id5 INTEGER, id6 INTEGER, v3 DOUBLE, keep INTEGER)";
            String ddlMix = "CREATE TABLE tmix (c1 VARCHAR, c2 VARCHAR, c3 INTEGER, v DOUBLE)";
            db.execute(ddl6); st.execute(ddl6);
            db.execute(ddlMix); st.execute(ddlMix);

            java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckj_r4_mkey_");
            try {
                // t6: 30,000 rows (> PRE_AGG_LIMIT 16,384)
                StringBuilder sb6 = new StringBuilder(30_000 * 64);
                String[] d1 = {"id001", "id002", "id003", "id004", "filtered_out"};
                String[] d2 = {"grpA", "grpB", "grpC", "grpD"};
                Random rng = new Random(404L);
                for (int i = 0; i < 30_000; i++) {
                    String s1, s2, s3;
                    int i4 = i % 10, i5 = i % 20, i6 = i % 25000;
                    int keep = 1;
                    String v3Str;
                    if (i == 0) {
                        // All-NULL v3 group
                        s1 = "id001"; s2 = "grpA"; s3 = "ALL_NULL_V3_GROUP";
                        i4 = 99; i5 = 99; i6 = 99999; v3Str = "";
                    } else if (i % 97 == 0) {
                        s1 = ""; s2 = d2[i % d2.length]; s3 = ""; // NULL id1 + empty string id3
                        v3Str = String.valueOf((i % 7) * 1.5);
                    } else if (i % 53 == 0) {
                        s1 = "id002"; s2 = ""; s3 = "PREFIX12_MID_" + (i % 9500) + "_SUFFIX12"; // >16B shared prefix/suffix
                        v3Str = "";
                    } else {
                        s1 = d1[i % d1.length];
                        if (s1.equals("filtered_out")) keep = 0;
                        s2 = d2[rng.nextInt(d2.length)];
                        int k3 = i % 9500;
                        if (k3 == 1) s3 = "a";
                        else if (k3 == 2) s3 = "abcdefgh"; // len 8
                        else if (k3 == 3) s3 = "abcdefghi"; // len 9
                        else if (k3 == 4) s3 = "0123456789abcdef"; // len 16
                        else if (k3 % 3 == 0) s3 = "PREFIX12_MID_" + k3 + "_SUFFIX12"; // >16B
                        else s3 = "id_" + k3;
                        v3Str = (i % 19 == 0) ? "" : String.valueOf((i % 13) * 0.25);
                    }
                    sb6.append(s1).append(',').append(s2).append(',').append(s3).append(',')
                       .append(i % 41 == 0 ? "" : i4).append(',')
                       .append(i % 43 == 0 ? "" : i5).append(',')
                       .append(i6).append(',')
                       .append(v3Str).append(',')
                       .append(keep).append('\n');
                }
                java.nio.file.Path f6 = dir.resolve("t6.csv");
                java.nio.file.Files.writeString(f6, sb6);
                db.loadCsv("t6", f6, ',', false);
                st.execute("COPY t6 FROM '" + f6.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                // tmix: RG0 (122,880 rows) has dict-encoded c1 (<=10 distinct), RG1 forces flat-encoded c1 (>9,000 distinct)
                // Keep smaller with explicit 2 row groups via appender + flush
                var am = db.catalog().require("tmix").appender();
                StringBuilder sbm = new StringBuilder();
                for (int i = 0; i < 122_880; i++) {
                    String c1 = "dict_" + (i % 8);
                    String c2 = "k2_" + (i % 5);
                    int c3 = i % 3;
                    double v = (i % 11) * 0.5;
                    am.beginRow(); am.appendString(0, c1); am.appendString(1, c2); am.appendInt(2, c3); am.appendDouble(3, v); am.endRow();
                    sbm.append(c1).append(',').append(c2).append(',').append(c3).append(',').append(v).append('\n');
                }
                for (int i = 0; i < 10_000; i++) {
                    String c1 = "flat_mix_" + i;
                    String c2 = "k2_" + (i % 5);
                    int c3 = i % 3;
                    double v = (i % 11) * 0.5;
                    am.beginRow(); am.appendString(0, c1); am.appendString(1, c2); am.appendInt(2, c3); am.appendDouble(3, v); am.endRow();
                    sbm.append(c1).append(',').append(c2).append(',').append(c3).append(',').append(v).append('\n');
                }
                am.commit();
                java.nio.file.Path fm = dir.resolve("tmix.csv");
                java.nio.file.Files.writeString(fm, sbm);
                st.execute("COPY tmix FROM '" + fm.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                String[] queries = {
                        // Streaming TopN (emitChunks path)
                        """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS s, COUNT(*) AS c
                        FROM t6 WHERE keep = 1
                        GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY c DESC, id3 ASC NULLS FIRST, id1 ASC NULLS FIRST, id2 ASC NULLS FIRST, id4 ASC NULLS FIRST, id5 ASC NULLS FIRST, id6 ASC NULLS FIRST
                        LIMIT 25
                        """,
                        // Full materialization (outputBuffer / materializeIntoParallel path)
                        """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS s, COUNT(*) AS c
                        FROM t6 WHERE keep = 1
                        GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY id1 ASC NULLS FIRST, id2 ASC NULLS FIRST, id3 ASC NULLS FIRST, id4 ASC NULLS FIRST, id5 ASC NULLS FIRST, id6 ASC NULLS FIRST
                        LIMIT 5000
                        """,
                        // CB_Q39-style 5-key query (3 INT + 2 VARCHAR + CASE)
                        """
                        SELECT id4, id5, id6,
                               CASE WHEN id4 = 0 AND id5 = 0 THEN id1 ELSE '' END AS src,
                               id3 AS dst,
                               COUNT(*) AS pv
                        FROM t6 WHERE keep = 1
                        GROUP BY id4, id5, id6, src, dst
                        ORDER BY pv DESC, id4 ASC NULLS FIRST, id5 ASC NULLS FIRST, id6 ASC NULLS FIRST, src ASC NULLS FIRST, dst ASC NULLS FIRST
                        LIMIT 20 OFFSET 10
                        """,
                        // Mixed dict (RG0) + flat (RG1) canonical column query
                        """
                        SELECT c1, c2, c3, SUM(v) AS s, COUNT(*) AS cnt
                        FROM tmix
                        GROUP BY c1, c2, c3
                        ORDER BY cnt DESC, c1 ASC, c2 ASC, c3 ASC
                        LIMIT 30
                        """
                };
                for (String sql : queries) {
                    var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                    for (int t : new int[]{1, 4}) {
                        for (boolean simd : new boolean[]{false, true}) {
                            db.setThreads(t);
                            db.setSimdEnabled(simd);
                            QueryResult actual = db.query(sql);
                            DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + ", simd=" + simd + "]", expected, actual);
                        }
                    }
                }
            } finally {
                try (var walk = java.nio.file.Files.walk(dir)) {
                    walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                        try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                    });
                }
            }
        }
    }

    @Test
    void testPackedThreeIntAndDirectPrimitiveRadixAggWithNullTransition() throws Exception {
        try (DuckDBJ db = new DuckDBJ(4);
             java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            String ddl = "CREATE TABLE t3 (k0 INTEGER, k1 INTEGER, k2 INTEGER, v DOUBLE)";
            String ddlNn = "CREATE TABLE t3_nn (k0 INTEGER, k1 INTEGER, k2 INTEGER, v DOUBLE)";
            db.execute(ddl); st.execute(ddl);
            db.execute(ddlNn); st.execute(ddlNn);

            java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckj_r4_t3_");
            try {
                // t3: first 25,000 rows all non-null (keeps lazy countStates null through radix switch & flushes),
                //     last 10,000 rows introduce NULL keys, NULL v on existing groups, and brand-new all-NULL-v groups.
                StringBuilder sb = new StringBuilder(35_000 * 24);
                for (int i = 0; i < 25_000; i++) {
                    sb.append(i).append(',').append(i % 200).append(',').append(i % 7).append(',').append((i % 17) * 0.5).append('\n');
                }
                for (int i = 0; i < 10_000; i++) {
                    if (i < 500) {
                        // Brand-new groups where v is ALWAYS NULL
                        sb.append(50_000 + i).append(',').append(i % 50).append(',').append(i % 3).append(',').append('\n');
                    } else if (i % 13 == 0) {
                        sb.append(',').append(i % 200).append(',').append(i % 7).append(',').append(1.25).append('\n');
                    } else if (i % 11 == 0) {
                        sb.append(i % 25_000).append(',').append(',').append(i % 7).append(',').append(2.5).append('\n');
                    } else if (i % 9 == 0) {
                        sb.append(i % 25_000).append(',').append(i % 200).append(',').append(',').append(3.75).append('\n');
                    } else {
                        // Existing group with NULL v
                        sb.append(i % 25_000).append(',').append(i % 200).append(',').append(i % 7).append(',').append('\n');
                    }
                }
                java.nio.file.Path f3 = dir.resolve("t3.csv");
                java.nio.file.Files.writeString(f3, sb);
                db.loadCsv("t3", f3, ',', false);
                st.execute("COPY t3 FROM '" + f3.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                // t3_nn: 30,000 all-non-null rows (exercises direct primitive ring buffers + lazy countStates==null end-to-end)
                StringBuilder sbNn = new StringBuilder(30_000 * 24);
                for (int i = 0; i < 30_000; i++) {
                    int k0 = i % 22_000;
                    sbNn.append(k0).append(',').append(k0 % 100).append(',').append(k0 % 5).append(',').append((i % 19) * 0.25).append('\n');
                }
                java.nio.file.Path fNn = dir.resolve("t3_nn.csv");
                java.nio.file.Files.writeString(fNn, sbNn);
                db.loadCsv("t3_nn", fNn, ',', false);
                st.execute("COPY t3_nn FROM '" + fNn.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                String[] queries = {
                        "SELECT k0, SUM(v) FROM t3 GROUP BY k0 ORDER BY k0 NULLS FIRST LIMIT 50",
                        "SELECT k0, k1, SUM(v) FROM t3 GROUP BY k0, k1 ORDER BY k0 NULLS FIRST, k1 NULLS FIRST LIMIT 50",
                        "SELECT k0, k1, k2, SUM(v) FROM t3 GROUP BY k0, k1, k2 ORDER BY k0 NULLS FIRST, k1 NULLS FIRST, k2 NULLS FIRST LIMIT 50",
                        "SELECT k0, k1, k2, SUM(v) FROM t3 WHERE k0 >= 50000 GROUP BY k0, k1, k2 ORDER BY k0 LIMIT 50",
                        "SELECT k0, k1, k2, AVG(v) FROM t3 GROUP BY k0, k1, k2 ORDER BY k0 NULLS FIRST, k1 NULLS FIRST, k2 NULLS FIRST LIMIT 50",
                        "SELECT k0, k1, k2, COUNT(*) FROM t3 GROUP BY k0, k1, k2 ORDER BY k0 NULLS FIRST, k1 NULLS FIRST, k2 NULLS FIRST LIMIT 50",
                        "SELECT DISTINCT k0, k1, k2 FROM t3 ORDER BY k0 NULLS FIRST, k1 NULLS FIRST, k2 NULLS FIRST LIMIT 50",
                        "SELECT SUM(v) FROM t3 WHERE k0 = -999999",
                        "SELECT k0, SUM(v) FROM t3 WHERE k0 = -999999 GROUP BY k0",
                        "SELECT k0, SUM(v) FROM t3_nn GROUP BY k0 ORDER BY k0 LIMIT 50",
                        "SELECT k0, k1, SUM(v) FROM t3_nn GROUP BY k0, k1 ORDER BY k0, k1 LIMIT 50",
                        "SELECT k0, k1, k2, SUM(v) FROM t3_nn GROUP BY k0, k1, k2 ORDER BY k0, k1, k2 LIMIT 50",
                        "SELECT k0, k1, k2, COUNT(*) FROM t3_nn GROUP BY k0, k1, k2 ORDER BY k0, k1, k2 LIMIT 50",
                        "SELECT DISTINCT k0, k1, k2 FROM t3_nn ORDER BY k0, k1, k2 LIMIT 50"
                };
                for (String sql : queries) {
                    var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                    for (int t : new int[]{1, 4}) {
                        db.setThreads(t);
                        db.setSimdEnabled(true);
                        QueryResult actual = db.query(sql);
                        DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                    }
                }
            } finally {
                try (var walk = java.nio.file.Files.walk(dir)) {
                    walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                        try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                    });
                }
            }
        }
    }

    @Test
    void testFlatVarcharBufferPoolEstimateGuard() throws Exception {
        assertTrue(com.duckdbj.exec.TableScanSource.FLAT_VARCHAR_EST_BYTES_PER_ROW >= 40L,
                "Flat VARCHAR pool admission estimate should guard against under-estimating wide strings");
        java.nio.file.Path tmp = java.nio.file.Files.createTempFile("duckj_flat_pool_", ".duckj");
        try {
            int rows = 150_000;
            String sql = "SELECT COUNT(*) FROM fw WHERE k >= 10 AND s <> ''";
            long expectedCnt;
            try (DuckDBJ db = new DuckDBJ(4)) {
                db.execute("CREATE TABLE fw (k INTEGER, s VARCHAR)");
                var app = db.catalog().require("fw").appender();
                for (int i = 0; i < rows; i++) {
                    app.beginRow();
                    app.appendInt(0, i % 100);
                    // > 9000 unique strings -> flat encoded, ~40 bytes/row
                    app.appendString(1, "wide_flat_payload_prefix_" + i + "_0123456789abcdef");
                    app.endRow();
                }
                app.commit();
                expectedCnt = (Long) db.query(sql).getValue(0, 0);
                db.saveToFile(tmp);
            }
            // Tight 4 MB pool: filter col k (~0.6 MB) fits; wide flat VARCHAR s (~6.6 MB estimated) MUST bypass pool
            long budget = 4L * 1024 * 1024;
            try (DuckDBJ pooled = DuckDBJ.open(tmp, 4, budget)) {
                var pool = pooled.bufferPool();
                for (int iter = 0; iter < 3; iter++) {
                    QueryResult res = pooled.query(sql);
                    assertEquals(expectedCnt, res.getValue(0, 0));
                    assertTrue(pool.usedBytes() <= budget);
                }
                assertTrue(pool.evictions() == 0, "Wide flat VARCHAR should bypass pool instead of thrashing/evicting");
                assertTrue(pool.hits() > 0, "Filter column k should remain pinned in pool");
            }
        } finally {
            java.nio.file.Files.deleteIfExists(tmp);
        }
    }

    @Test
    void testWordHashBytesMatchesInline16AndPrefixTieBreakTopN() throws Exception {
        // 1. Exhaustive hashBytes == hashInline16 for lengths 0..16 with non-zero offset, high bytes, 0x00, UTF-8
        byte[] padded = new byte[64];
        Random rng = new Random(505L);
        for (int len = 0; len <= 16; len++) {
            Arrays.fill(padded, (byte) 0xAA);
            for (int i = 0; i < len; i++) {
                padded[3 + i] = (i % 3 == 0) ? (byte) 0x00 : (byte) (0x80 + ((i * 19 + len) & 0x7F));
            }
            long hBytes = com.duckdbj.vector.StringColumnVector.hashBytes(padded, 3, len);
            long f8 = com.duckdbj.exec.HashAggregateSink.loadFirst8(padded, 3, len);
            long l8 = com.duckdbj.exec.HashAggregateSink.loadLast8(padded, 3, len);
            long hInline = com.duckdbj.vector.StringColumnVector.hashInline16(f8, l8, len);
            assertEquals(hBytes, hInline, "hashBytes vs hashInline16 mismatch at len=" + len);

            rng.nextBytes(padded);
            long hBytesR = com.duckdbj.vector.StringColumnVector.hashBytes(padded, 7, len);
            long f8R = com.duckdbj.exec.HashAggregateSink.loadFirst8(padded, 7, len);
            long l8R = com.duckdbj.exec.HashAggregateSink.loadLast8(padded, 7, len);
            assertEquals(hBytesR, com.duckdbj.vector.StringColumnVector.hashInline16(f8R, l8R, len),
                    "random hashInline16 mismatch at len=" + len);
        }
        byte[] utf = "héllo_wörld!é".getBytes(StandardCharsets.UTF_8);
        assertTrue(utf.length <= 16);
        assertEquals(
                com.duckdbj.vector.StringColumnVector.hashBytes(utf, 0, utf.length),
                com.duckdbj.vector.StringColumnVector.hashInline16(
                        com.duckdbj.exec.HashAggregateSink.loadFirst8(utf, 0, utf.length),
                        com.duckdbj.exec.HashAggregateSink.loadLast8(utf, 0, utf.length),
                        utf.length));

        // 2. Long strings (>16B) differing at byte 0, middle byte, or last byte must produce distinct hashes
        for (int len : new int[]{17, 24, 31, 32, 64}) {
            byte[] base = new byte[len];
            for (int i = 0; i < len; i++) base[i] = (byte) ('a' + (i % 26));
            long hBase = com.duckdbj.vector.StringColumnVector.hashBytes(base, 0, len);
            for (int pos : new int[]{0, len / 2, len - 1}) {
                byte[] mod = base.clone();
                mod[pos] ^= 1;
                long hMod = com.duckdbj.vector.StringColumnVector.hashBytes(mod, 0, len);
                assertNotEquals(hBase, hMod, "hashBytes collision len=" + len + " pos=" + pos);
            }
        }

        // 3. TopN prefix tie-break cross-check (50,000 rows, all tying on cnt=1)
        try (DuckDBJ db = new DuckDBJ(4);
             java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            String ddl = "CREATE TABLE tie_t (k VARCHAR, v INTEGER)";
            db.execute(ddl); st.execute(ddl);
            java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckj_r5_tie_");
            try {
                StringBuilder sb = new StringBuilder(50_000 * 24);
                for (int i = 0; i < 50_000; i++) {
                    String s;
                    if (i % 500 == 0) s = ""; // NULL
                    else if (i % 13 == 0) s = "a" + (i % 99); // < 8 bytes
                    else if (i % 11 == 0) s = String.format(java.util.Locale.ROOT, "e%07d", i); // == 8 bytes
                    else if (i % 7 == 0) s = String.format(java.util.Locale.ROOT, "PREFIX01_%06d", i); // shared 8B prefix, > 8B
                    else s = String.format(java.util.Locale.ROOT, "k%09d", i); // len 10
                    sb.append(s).append(',').append(i).append('\n');
                }
                java.nio.file.Path f = dir.resolve("tie.csv");
                java.nio.file.Files.writeString(f, sb);
                db.loadCsv("tie_t", f, ',', false);
                st.execute("COPY tie_t FROM '" + f.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                String[] queries = {
                        "SELECT k, COUNT(*) AS cnt FROM tie_t GROUP BY k ORDER BY cnt DESC, k ASC NULLS FIRST LIMIT 25",
                        "SELECT k, COUNT(*) AS cnt FROM tie_t GROUP BY k ORDER BY cnt DESC, k ASC NULLS LAST LIMIT 25",
                        "SELECT k, COUNT(*) AS cnt FROM tie_t GROUP BY k ORDER BY cnt DESC, k DESC NULLS FIRST LIMIT 25",
                        "SELECT k, COUNT(*) AS cnt FROM tie_t GROUP BY k ORDER BY cnt DESC, k DESC NULLS LAST LIMIT 25"
                };
                for (String sql : queries) {
                    var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                    for (int t : new int[]{1, 4}) {
                        db.setThreads(t);
                        db.setSimdEnabled(true);
                        QueryResult actual = db.query(sql);
                        DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                    }
                }
            } finally {
                try (var walk = java.nio.file.Files.walk(dir)) {
                    walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                        try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                    });
                }
            }
        }
    }

    @Test
    void testOneStrInlineDirectRadixAggParityAndMixedLenFallback() throws Exception {
        try (DuckDBJ db = new DuckDBJ(4);
             java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            String ddl = "CREATE TABLE s1 (id3 VARCHAR, v1 INTEGER, v2 INTEGER, v3 DOUBLE)";
            db.execute(ddl); st.execute(ddl);
            String ddlNn = "CREATE TABLE s1_nn (id3 VARCHAR, v1 INTEGER, v2 INTEGER, v3 DOUBLE)";
            db.execute(ddlNn); st.execute(ddlNn);
            java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckj_r5_s1_");
            try {
                // s1: mixed lengths 0..16, >16B overflow in same chunks, NULL keys, NULL v1/v2/v3
                StringBuilder sb = new StringBuilder(35_000 * 36);
                for (int i = 0; i < 35_000; i++) {
                    int g = i % 22_000;
                    String key;
                    if (i % 101 == 0) key = ""; // NULL key
                    else if (g == 1) key = "x";
                    else if (g == 2) key = "len8key!";
                    else if (g == 3) key = "0123456789abcdef"; // len 16
                    else if (g % 19 == 0) key = "LONG_OVERFLOW_PFX_" + g + "_END12345"; // > 16B
                    else if (g % 23 == 0) key = "s" + g; // len 2..6
                    else key = String.format(java.util.Locale.ROOT, "id%010d", g); // len 12
                    String v1 = (i % 37 == 0) ? "" : String.valueOf((i % 100) + 1);
                    String v2 = (i % 41 == 0) ? "" : String.valueOf((i % 50) + 1);
                    String v3 = (i % 43 == 0) ? "" : String.valueOf((i % 29) * 0.5);
                    sb.append(key).append(',').append(v1).append(',').append(v2).append(',').append(v3).append('\n');
                }
                java.nio.file.Path f1 = dir.resolve("s1.csv");
                java.nio.file.Files.writeString(f1, sb);
                db.loadCsv("s1", f1, ',', false);
                st.execute("COPY s1 FROM '" + f1.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                // s1_nn: pure non-null 35,000 rows (exercises direct inline-16B ring buffer fast path)
                StringBuilder sbNn = new StringBuilder(35_000 * 28);
                for (int i = 0; i < 35_000; i++) {
                    int g = i % 22_000;
                    String key = (g % 17 == 0)
                            ? "OVERFLOW_MIX_" + g + "_TAIL987654321"
                            : String.format(java.util.Locale.ROOT, "id%010d", g);
                    sbNn.append(key).append(',').append((i % 100) + 1).append(',').append((i % 50) + 1)
                        .append(',').append((i % 29) * 0.25).append('\n');
                }
                java.nio.file.Path fNn = dir.resolve("s1_nn.csv");
                java.nio.file.Files.writeString(fNn, sbNn);
                db.loadCsv("s1_nn", fNn, ',', false);
                st.execute("COPY s1_nn FROM '" + fNn.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                String[] queries = {
                        "SELECT id3, SUM(v1) AS v1, AVG(v3) AS v3 FROM s1 GROUP BY id3 ORDER BY v1 DESC NULLS LAST, id3 ASC NULLS FIRST LIMIT 20",
                        "SELECT id3, MAX(v1) - MIN(v2) AS range_v1_v2 FROM s1 GROUP BY id3 ORDER BY range_v1_v2 DESC NULLS LAST, id3 ASC NULLS FIRST LIMIT 20",
                        "SELECT id3, COUNT(*) AS cnt FROM s1 GROUP BY id3 ORDER BY cnt DESC, id3 ASC NULLS FIRST LIMIT 25",
                        "SELECT DISTINCT id3 FROM s1 ORDER BY id3 ASC NULLS FIRST LIMIT 200",
                        "SELECT id3, SUM(v1) AS v1, AVG(v3) AS v3 FROM s1_nn GROUP BY id3 ORDER BY v1 DESC, id3 ASC LIMIT 20",
                        "SELECT id3, MAX(v1) - MIN(v2) AS range_v1_v2 FROM s1_nn GROUP BY id3 ORDER BY range_v1_v2 DESC, id3 ASC LIMIT 20",
                        "SELECT id3, COUNT(*) AS cnt FROM s1_nn GROUP BY id3 ORDER BY cnt DESC, id3 ASC LIMIT 20",
                        "SELECT id3, SUM(v1) AS v1, AVG(v3) AS v3 FROM s1_nn GROUP BY id3 ORDER BY id3 ASC"
                };
                for (String sql : queries) {
                    var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                    for (int t : new int[]{1, 4}) {
                        for (boolean simd : new boolean[]{false, true}) {
                            db.setThreads(t);
                            db.setSimdEnabled(simd);
                            QueryResult actual = db.query(sql);
                            DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + ", simd=" + simd + "]", expected, actual);
                        }
                    }
                }
            } finally {
                try (var walk = java.nio.file.Files.walk(dir)) {
                    walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                        try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                    });
                }
            }
        }
    }

    @Test
    void testPackedBlockMultiKeyAggParityWithNullsOverflowAndRehash() throws Exception {
        try (DuckDBJ db = new DuckDBJ(4);
             java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            String ddlA = "CREATE TABLE pk_nn (id1 VARCHAR, id2 VARCHAR, id3 VARCHAR, id4 INTEGER, id5 INTEGER, id6 INTEGER, v3 DOUBLE)";
            String ddlB = "CREATE TABLE pk_mix (id1 VARCHAR, id2 VARCHAR, id3 VARCHAR, id4 INTEGER, id5 INTEGER, id6 INTEGER, v3 DOUBLE)";
            db.execute(ddlA); st.execute(ddlA);
            db.execute(ddlB); st.execute(ddlB);

            java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckj_r5_pk_");
            try {
                // Table A (all_nn): 50,000 rows, id1/id2 dict <= 100, id3 flat len 12, > 25,000 distinct groups (multiple blocks + rehashes)
                StringBuilder sbA = new StringBuilder(50_000 * 48);
                Random rng = new Random(606L);
                for (int i = 0; i < 50_000; i++) {
                    int g = (i < 35_000) ? i : rng.nextInt(35_000);
                    String id1 = String.format(java.util.Locale.ROOT, "id%03d", (g % 80) + 1);
                    String id2 = String.format(java.util.Locale.ROOT, "id%03d", ((g * 7) % 80) + 1);
                    String id3 = String.format(java.util.Locale.ROOT, "id%010d", g + 1);
                    int id4 = (g % 97) + 1;
                    int id5 = ((g * 3) % 89) + 1;
                    int id6 = (g % 25_000) + 1;
                    double v3 = ((i % 31) + 1) * 0.25;
                    sbA.append(id1).append(',').append(id2).append(',').append(id3).append(',')
                       .append(id4).append(',').append(id5).append(',').append(id6).append(',')
                       .append(v3).append('\n');
                }
                java.nio.file.Path fA = dir.resolve("pk_nn.csv");
                java.nio.file.Files.writeString(fA, sbA);
                db.loadCsv("pk_nn", fA, ',', false);
                st.execute("COPY pk_nn FROM '" + fA.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                // Table B (mixed): first 30,000 rows non-null <=16B; last 20,000 introduce NULL keys in every col,
                // NULL v3 on existing & brand-new all-NULL groups, and >16B strings with shared first-8 and last-8 bytes
                StringBuilder sbB = new StringBuilder(50_000 * 56);
                for (int i = 0; i < 30_000; i++) {
                    int g = i;
                    sbB.append(String.format(java.util.Locale.ROOT, "id%03d", (g % 50) + 1)).append(',')
                       .append(String.format(java.util.Locale.ROOT, "id%03d", (g % 40) + 1)).append(',')
                       .append(String.format(java.util.Locale.ROOT, "id%010d", g + 1)).append(',')
                       .append(g % 20).append(',').append(g % 30).append(',').append(g)
                       .append(',').append(((i % 19) + 1) * 0.5).append('\n');
                }
                for (int i = 0; i < 20_000; i++) {
                    int g = i;
                    String id1, id2, id3, id4, id5, id6, v3;
                    if (i < 500) {
                        id1 = "id001"; id2 = "id002"; id3 = String.format(java.util.Locale.ROOT, "allnull%05d", i);
                        id4 = "99"; id5 = "99"; id6 = String.valueOf(900_000 + i); v3 = "";
                    } else if (i % 17 == 0) {
                        id1 = "id003"; id2 = "id004";
                        id3 = "SAMEPFX8_MID_" + (i % 2000) + "_SAMESFX8";
                        id4 = "5"; id5 = "6"; id6 = String.valueOf(i % 2000);
                        v3 = (i % 34 == 0) ? "" : "1.25";
                    } else if (i % 23 == 0) {
                        id1 = ""; id2 = "id002"; id3 = "k_" + (i % 5000);
                        id4 = String.valueOf(g % 20); id5 = String.valueOf(g % 30); id6 = String.valueOf(g % 5000); v3 = "2.5";
                    } else if (i % 29 == 0) {
                        id1 = "id001"; id2 = ""; id3 = "k_" + (i % 5000);
                        id4 = ""; id5 = String.valueOf(g % 30); id6 = String.valueOf(g % 5000); v3 = "3.0";
                    } else if (i % 31 == 0) {
                        id1 = "id001"; id2 = "id002"; id3 = "";
                        id4 = String.valueOf(g % 20); id5 = ""; id6 = ""; v3 = "";
                    } else {
                        id1 = String.format(java.util.Locale.ROOT, "id%03d", (g % 50) + 1);
                        id2 = String.format(java.util.Locale.ROOT, "id%03d", (g % 40) + 1);
                        id3 = String.format(java.util.Locale.ROOT, "id%010d", g + 1);
                        id4 = String.valueOf(g % 20);
                        id5 = String.valueOf(g % 30);
                        id6 = String.valueOf(g);
                        v3 = (i % 3 == 0) ? "" : "0.75";
                    }
                    sbB.append(id1).append(',').append(id2).append(',').append(id3).append(',')
                       .append(id4).append(',').append(id5).append(',').append(id6).append(',')
                       .append(v3).append('\n');
                }
                java.nio.file.Path fB = dir.resolve("pk_mix.csv");
                java.nio.file.Files.writeString(fB, sbB);
                db.loadCsv("pk_mix", fB, ',', false);
                st.execute("COPY pk_mix FROM '" + fB.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                String[] queries = {
                        """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS v3, COUNT(*) AS cnt
                        FROM pk_nn GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY cnt DESC, id3 ASC, id1 ASC, id2 ASC, id4 ASC, id5 ASC, id6 ASC LIMIT 25
                        """,
                        """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS v3, COUNT(*) AS cnt
                        FROM pk_nn GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY v3 DESC, id3 ASC, id1 ASC, id2 ASC, id4 ASC, id5 ASC, id6 ASC LIMIT 25
                        """,
                        """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS v3, COUNT(*) AS cnt
                        FROM pk_nn GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY id1 ASC, id2 ASC, id3 ASC, id4 ASC, id5 ASC, id6 ASC LIMIT 5000
                        """,
                        """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS v3, COUNT(*) AS cnt
                        FROM pk_mix GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY cnt DESC, id3 ASC NULLS FIRST, id1 ASC NULLS FIRST, id2 ASC NULLS FIRST, id4 ASC NULLS FIRST, id5 ASC NULLS FIRST, id6 ASC NULLS FIRST LIMIT 25
                        """,
                        """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS v3, COUNT(*) AS cnt
                        FROM pk_mix GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY v3 DESC NULLS LAST, id3 ASC NULLS FIRST, id1 ASC NULLS FIRST, id2 ASC NULLS FIRST, id4 ASC NULLS FIRST, id5 ASC NULLS FIRST, id6 ASC NULLS FIRST LIMIT 25
                        """,
                        """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS v3, COUNT(*) AS cnt
                        FROM pk_mix GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY id1 ASC NULLS FIRST, id2 ASC NULLS FIRST, id3 ASC NULLS FIRST, id4 ASC NULLS FIRST, id5 ASC NULLS FIRST, id6 ASC NULLS FIRST LIMIT 5000
                        """
                };
                for (String sql : queries) {
                    var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                    for (int t : new int[]{1, 4}) {
                        db.setThreads(t);
                        db.setSimdEnabled(true);
                        QueryResult actual = db.query(sql);
                        DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                    }
                }
            } finally {
                try (var walk = java.nio.file.Files.walk(dir)) {
                    walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                        try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                    });
                }
            }
        }
    }

    @Test
    void testBlockPoolDirtyReuseAndTwoPhaseHighUniquenessPackedAgg() throws Exception {
        try (DuckDBJ db = new DuckDBJ(4);
             java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            String ddlA = "CREATE TABLE r5b_a (id1 VARCHAR, id2 VARCHAR, id3 VARCHAR, id4 INTEGER, id5 INTEGER, id6 INTEGER, v1 INTEGER, v2 INTEGER, v3 DOUBLE)";
            String ddlB = "CREATE TABLE r5b_b (id1 VARCHAR, id2 VARCHAR, id3 VARCHAR, id4 INTEGER, id5 INTEGER, id6 INTEGER, v1 INTEGER, v2 INTEGER, v3 DOUBLE)";
            db.execute(ddlA); st.execute(ddlA);
            db.execute(ddlB); st.execute(ddlB);

            java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckj_r5b_");
            try {
                // Table A: 25,000 rows, high-uniqueness (>20,000 unique 6-key groups), dict id1/id2, 12-byte flat id3,
                // all-negative v1/v2 for G7 MAX/MIN correctness (detects bogus 0-init!).
                StringBuilder sbA = new StringBuilder(25_000 * 56);
                for (int i = 0; i < 25_000; i++) {
                    int g3 = i < 22_000 ? i : (i % 1_000);
                    String id1 = "id" + String.format("%03d", i % 10);
                    String id2 = "id" + String.format("%03d", (i / 10) % 10);
                    String id3 = "id" + String.format("%010d", g3);
                    int id4 = i % 100;
                    int id5 = (i * 3) % 100;
                    int id6 = i;
                    int v1 = -1000 + (i % 500);
                    int v2 = -2000 + ((i * 7) % 500);
                    double v3 = (i % 17) * 1.25 + 0.5;
                    sbA.append(id1).append(',').append(id2).append(',').append(id3).append(',')
                            .append(id4).append(',').append(id5).append(',').append(id6).append(',')
                            .append(v1).append(',').append(v2).append(',').append(v3).append('\n');
                }
                java.nio.file.Path fA = dir.resolve("r5b_a.csv");
                java.nio.file.Files.writeString(fA, sbA);
                db.loadCsv("r5b_a", fA, ',', false);
                st.execute("COPY r5b_a FROM '" + fA.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                // Table B: dirty-block-reuse torture test — all-NULL v3 groups, mixed NULL/non-NULL v3, NULL keys,
                // >16B id3 overflow strings, and all-negative v1/v2 with NULL v1/v2 groups.
                StringBuilder sbB = new StringBuilder(25_000 * 68);
                for (int i = 0; i < 25_000; i++) {
                    String id1 = (i % 29 == 0) ? "" : "id" + String.format("%03d", i % 8);
                    String id2 = (i % 31 == 0) ? "" : "id" + String.format("%03d", (i / 8) % 8);
                    String id3 = (i % 37 == 0) ? ""
                            : (i % 13 == 0 ? ("overflow_r5b_string_" + String.format("%06d", i % 2000))
                            : ("id" + String.format("%010d", i % 21_000)));
                    String id4 = (i % 41 == 0) ? "" : String.valueOf(i % 50);
                    String id5 = (i % 43 == 0) ? "" : String.valueOf((i * 5) % 50);
                    String id6 = (i % 47 == 0) ? "" : String.valueOf(i % 21_000);
                    String v1 = (i % 19 == 0 || i < 400) ? "" : String.valueOf(-1000 + (i % 400));
                    String v2 = (i % 23 == 0 || i < 400) ? "" : String.valueOf(-1500 + ((i * 3) % 400));
                    // First 500 distinct keys (i < 500) have ALWAYS-NULL v3; others mix NULL and non-NULL.
                    String v3 = (i < 500 || i % 5 == 0) ? "" : String.valueOf(((i % 11) + 1) * 0.75);
                    sbB.append(id1).append(',').append(id2).append(',').append(id3).append(',')
                            .append(id4).append(',').append(id5).append(',').append(id6).append(',')
                            .append(v1).append(',').append(v2).append(',').append(v3).append('\n');
                }
                java.nio.file.Path fB = dir.resolve("r5b_b.csv");
                java.nio.file.Files.writeString(fB, sbB);
                db.loadCsv("r5b_b", fB, ',', false);
                st.execute("COPY r5b_b FROM '" + fB.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

                // Query A: high-uniqueness 6-key packed agg on 4T -> populates & releases AggBlockPool
                String qA = """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS v3, COUNT(*) AS cnt
                        FROM r5b_a GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY cnt DESC, id3 ASC, id1 ASC, id2 ASC, id4 ASC, id5 ASC, id6 ASC LIMIT 30
                        """;
                var expA = DuckDbCrossCheckTest.runDuckDb(conn, qA);
                db.setThreads(4);
                db.setSimdEnabled(true);
                DuckDbCrossCheckTest.assertResultsMatch("Query A [T=4]", expA, db.query(qA));
                assertTrue(com.duckdbj.exec.HashAggregateSink.AggBlockPool.pooledBlockCount() > 0,
                        "Expected AggBlockPool to retain released packed blocks after high-uniqueness query");

                // Query B: immediately reuse dirty pooled blocks on all-NULL/mixed-NULL/overflow/NULL-key table
                String qB1 = """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS sv3, AVG(v3) AS av3, COUNT(v3) AS cv3, COUNT(*) AS cnt
                        FROM r5b_b GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY id1 ASC NULLS FIRST, id2 ASC NULLS FIRST, id3 ASC NULLS FIRST, id4 ASC NULLS FIRST, id5 ASC NULLS FIRST, id6 ASC NULLS FIRST
                        LIMIT 200
                        """;
                String qB2 = """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS sv3, AVG(v3) AS av3, COUNT(v3) AS cv3, COUNT(*) AS cnt
                        FROM r5b_b GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY sv3 ASC NULLS FIRST, id3 ASC NULLS FIRST, id6 ASC NULLS FIRST, id1 ASC NULLS FIRST, id2 ASC NULLS FIRST, id4 ASC NULLS FIRST, id5 ASC NULLS FIRST
                        LIMIT 200
                        """;
                // Query B3: streaming emitChunks path with LIMIT 25 and NULLs/overflow
                String qB3 = """
                        SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS sv3, COUNT(*) AS cnt
                        FROM r5b_b GROUP BY id1, id2, id3, id4, id5, id6
                        ORDER BY cnt DESC, id3 ASC NULLS FIRST, id1 ASC NULLS FIRST, id2 ASC NULLS FIRST, id4 ASC NULLS FIRST, id5 ASC NULLS FIRST, id6 ASC NULLS FIRST
                        LIMIT 25
                        """;
                // Query C: H2O_G3-like specialized 1-string inline ring
                String qC = "SELECT id3, SUM(v1) AS s1, AVG(v3) AS a3 FROM r5b_a GROUP BY id3 ORDER BY s1 DESC, id3 ASC LIMIT 25";
                // Query D: H2O_G7-like specialized 1-string inline ring with ALL-negative v1, v2
                String qD = "SELECT id3, MAX(v1) - MIN(v2) AS rng FROM r5b_a GROUP BY id3 ORDER BY rng DESC, id3 ASC LIMIT 25";
                // Query D2: H2O_G7-like with NULL v1/v2, NULL keys, and >16B strings
                String qD2 = "SELECT id3, MAX(v1) - MIN(v2) AS rng FROM r5b_b GROUP BY id3 ORDER BY rng DESC NULLS LAST, id3 ASC NULLS FIRST LIMIT 50";

                for (String sql : new String[]{qA, qB1, qB2, qB3, qC, qD, qD2}) {
                    var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                    for (int t : new int[]{1, 4}) {
                        db.setThreads(t);
                        db.setSimdEnabled(true);
                        QueryResult actual = db.query(sql);
                        DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                    }
                }
            } finally {
                try (var walk = java.nio.file.Files.walk(dir)) {
                    walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                        try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                    });
                }
            }
        }
    }

    @Test
    void testOffHeapSegmentBufferPoolAllTypesEvictionAndConcurrency() throws Exception {
        java.nio.file.Path tmpFile = java.nio.file.Files.createTempFile("duckdbj_offheap_pool_", ".duckj");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement()) {
            st.execute("CREATE TABLE oh_t (k INTEGER, l BIGINT, d DOUBLE, dt DATE, b BOOLEAN, dstr VARCHAR, fstr VARCHAR)");
            String q1 = "SELECT dstr, COUNT(*) AS cnt, COUNT(fstr) AS cf, SUM(l) AS sl, SUM(d) AS sd FROM oh_t WHERE k >= 100 AND dstr = 'TAG_3' GROUP BY dstr ORDER BY dstr";
            String q2 = "SELECT b, COUNT(*) AS cnt, COUNT(dt) AS cdt, MIN(k) AS mnk, MAX(k) AS mxk FROM oh_t WHERE dt >= DATE '2020-01-10' GROUP BY b ORDER BY b NULLS FIRST";
            String q3 = "SELECT COUNT(*) AS cnt, COUNT(k) AS ck, COUNT(l) AS cl, COUNT(d) AS cd, COUNT(fstr) AS cf, SUM(d) AS sd FROM oh_t";

            try (DuckDBJ db = new DuckDBJ(4)) {
                db.execute("CREATE TABLE oh_t (k INTEGER, l BIGINT, d DOUBLE, dt DATE, b BOOLEAN, dstr VARCHAR, fstr VARCHAR)");
                var app = db.catalog().require("oh_t").appender();
                String[] tags = new String[16];
                for (int i = 0; i < tags.length; i++) tags[i] = "TAG_" + i;
                int baseEpoch = com.duckdbj.types.DateUtil.parseDate("2020-01-01");
                for (int i = 0; i < 260_000; i++) {
                    boolean isNull = (i % 19 == 0);
                    app.beginRow();
                    if (isNull) {
                        app.appendNull(0);
                        app.appendNull(1);
                        app.appendNull(2);
                        app.appendNull(3);
                        app.appendNull(4);
                        app.appendNull(5);
                        app.appendNull(6);
                    } else {
                        int k = (i % 2000) - 500;
                        long l = ((long) (i % 5000) - 2500L) * 10_000L;
                        double d = ((i % 700) - 350) * 0.25;
                        int dtDays = baseEpoch + (i % 365);
                        boolean b = (i & 1) == 0;
                        String dstr = tags[i % tags.length];
                        int padLen = i % 33;
                        String fstr = "KEY_" + (i % 15_000) + "_" + "x".repeat(padLen);
                        app.appendInt(0, k);
                        app.appendLong(1, l);
                        app.appendDouble(2, d);
                        app.appendDate(3, dtDays);
                        app.appendBoolean(4, b);
                        app.appendString(5, dstr);
                        app.appendString(6, fstr);
                    }
                    app.endRow();
                }
                app.commit();
                db.saveToFile(tmpFile);

                // Load identical dataset into DuckDB C++ via CSV export from temp file
                java.nio.file.Path csvFile = java.nio.file.Files.createTempFile("duckdbj_offheap_csv_", ".csv");
                try {
                    try (java.io.BufferedWriter w = java.nio.file.Files.newBufferedWriter(csvFile)) {
                        for (int i = 0; i < 260_000; i++) {
                            if (i % 19 == 0) {
                                w.write(",,,,,,\n");
                            } else {
                                int k = (i % 2000) - 500;
                                long l = ((long) (i % 5000) - 2500L) * 10_000L;
                                double d = ((i % 700) - 350) * 0.25;
                                String dtStr = com.duckdbj.types.DateUtil.formatDate(baseEpoch + (i % 365));
                                boolean b = (i & 1) == 0;
                                String dstr = tags[i % tags.length];
                                String fstr = "KEY_" + (i % 15_000) + "_" + "x".repeat(i % 33);
                                w.write(k + "," + l + "," + d + "," + dtStr + "," + b + "," + dstr + "," + fstr + "\n");
                            }
                        }
                    }
                    st.execute("COPY oh_t FROM '" + csvFile.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");
                } finally {
                    java.nio.file.Files.deleteIfExists(csvFile);
                }
            }

            var exp1 = DuckDbCrossCheckTest.runDuckDb(conn, q1);
            var exp2 = DuckDbCrossCheckTest.runDuckDb(conn, q2);
            var exp3 = DuckDbCrossCheckTest.runDuckDb(conn, q3);

            // 1. Tight 3.5 MB pool -> off-heap direct buffers, Clock-LRU eviction, direct buffer pooling, 4T concurrency
            long tightBudget = 3_500_000L;
            try (DuckDBJ pooled = DuckDBJ.open(tmpFile, 4, tightBudget)) {
                var pool = pooled.bufferPool();
                assertNotNull(pool);

                // Alternate scans across distinct columns to force evictions and buffer reuse
                pooled.query("SELECT SUM(l) FROM oh_t");
                pooled.query("SELECT SUM(d) FROM oh_t");
                pooled.query("SELECT COUNT(fstr) FROM oh_t");
                assertTrue(pool.offHeapBytes() > 0, "Expected off-heap direct buffer bytes > 0");
                assertTrue(pool.evictions() > 0, "Expected Clock-LRU evictions in tight 3.5 MB pool");
                assertTrue(pool.usedBytes() <= tightBudget, "Pool exceeded budget: " + pool.usedBytes());
                assertTrue(pool.pooledDirectBufferCount() > 0, "Expected evicted direct buffers to be recycled into pool");

                var exec = java.util.concurrent.Executors.newFixedThreadPool(4);
                try {
                    java.util.List<java.util.concurrent.Future<?>> futures = new java.util.ArrayList<>();
                    for (int t = 0; t < 4; t++) {
                        futures.add(exec.submit(() -> {
                            for (int iter = 0; iter < 4; iter++) {
                                DuckDbCrossCheckTest.assertResultsMatch("offheap q1", exp1, pooled.query(q1));
                                DuckDbCrossCheckTest.assertResultsMatch("offheap q2", exp2, pooled.query(q2));
                                DuckDbCrossCheckTest.assertResultsMatch("offheap q3", exp3, pooled.query(q3));
                            }
                        }));
                    }
                    for (var f : futures) f.get();
                } finally {
                    exec.shutdown();
                }
                assertTrue(pool.usedBytes() <= tightBudget, "Pool exceeded budget after concurrency: " + pool.usedBytes());

                pool.clear();
                assertEquals(0L, pool.offHeapBytes(), "clear() must release all live off-heap bytes");
                assertEquals(0, pool.pooledDirectBufferCount(), "clear() must clear pooled direct buffers");
            }

            // 2. Generous 32 MB pool -> 0 evictions, 0 misses on 2nd query, off-heap bytes > 0
            try (DuckDBJ warm = DuckDBJ.open(tmpFile, 4, 32L * 1024 * 1024)) {
                var pool = warm.bufferPool();
                assertNotNull(pool);
                DuckDbCrossCheckTest.assertResultsMatch("warm q1", exp1, warm.query(q1));
                DuckDbCrossCheckTest.assertResultsMatch("warm q2", exp2, warm.query(q2));
                DuckDbCrossCheckTest.assertResultsMatch("warm q3", exp3, warm.query(q3));
                assertTrue(pool.offHeapBytes() > 0, "Expected off-heap direct buffer bytes > 0 in 32 MB pool");
                assertEquals(0L, pool.evictions(), "32 MB pool should have 0 evictions");
                pool.resetStats();
                DuckDbCrossCheckTest.assertResultsMatch("warm q1 #2", exp1, warm.query(q1));
                DuckDbCrossCheckTest.assertResultsMatch("warm q2 #2", exp2, warm.query(q2));
                DuckDbCrossCheckTest.assertResultsMatch("warm q3 #2", exp3, warm.query(q3));
                assertEquals(0L, pool.misses(), "Second run in 32 MB pool should have 0 misses");
                assertTrue(pool.hits() > 0, "Second run should hit off-heap pool");
            }
        } finally {
            java.nio.file.Files.deleteIfExists(tmpFile);
        }
    }

    @Test
    void testDynamicSemiJoinBitsetAndBloomFilterPushdown() throws Exception {
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_dynjoin_r6_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddlFact = "CREATE TABLE fact (pk INTEGER, sk INTEGER, lk BIGINT, v DOUBLE)";
            String ddlDimP = "CREATE TABLE dim_p (pk INTEGER, grp VARCHAR)";
            String ddlDimS = "CREATE TABLE dim_s (sk INTEGER, cat VARCHAR)";
            String ddlDimDup = "CREATE TABLE dim_dup (pk INTEGER, tag VARCHAR)";
            String ddlDimL = "CREATE TABLE dim_l (lk BIGINT, w DOUBLE)";
            String ddlDimPair = "CREATE TABLE dim_pair (pk INTEGER, sk INTEGER, cost DOUBLE)";
            for (String ddl : new String[]{ddlFact, ddlDimP, ddlDimS, ddlDimDup, ddlDimL, ddlDimPair}) {
                db.execute(ddl);
                st.execute(ddl);
            }

            StringBuilder sbFact = new StringBuilder(1 << 20);
            for (int i = 0; i < 80_000; i++) {
                String pk = (i % 37 == 0) ? "" : String.valueOf((i % 20_000) - 500);
                String sk = (i % 29 == 0) ? "" : String.valueOf((i % 2_000) + 1);
                String lk = (i % 41 == 0) ? "" : String.valueOf(i % 2 == 0
                        ? 1_000_000_000L + (i % 20_000)
                        : -1_000_000_000L - (i % 20_000));
                double v = ((i % 97) + 1) * 0.5;
                sbFact.append(pk).append(',').append(sk).append(',').append(lk).append(',').append(v).append('\n');
            }
            java.nio.file.Path fFact = dir.resolve("fact.csv");
            java.nio.file.Files.writeString(fFact, sbFact);
            db.loadCsv("fact", fFact, ',', false);
            st.execute("COPY fact FROM '" + fFact.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            // dim_p: ~5% sparse pk across the entire [-500, 19499] min-max span (min/max alone prunes 0%!)
            StringBuilder sbDimP = new StringBuilder();
            for (int pk = -500; pk < 19_500; pk += 20) {
                sbDimP.append(pk).append(",G").append(Math.abs(pk) % 5).append('\n');
            }
            // Add the very last key so min-max range matches the full fact range
            sbDimP.append(19_499).append(",G0\n");
            java.nio.file.Path fDimP = dir.resolve("dim_p.csv");
            java.nio.file.Files.writeString(fDimP, sbDimP);
            db.loadCsv("dim_p", fDimP, ',', false);
            st.execute("COPY dim_p FROM '" + fDimP.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            // dim_s: ~20% sparse sk across [1, 2000]
            StringBuilder sbDimS = new StringBuilder();
            for (int sk = 1; sk <= 2000; sk += 5) {
                sbDimS.append(sk).append(",C").append(sk % 4).append('\n');
            }
            sbDimS.append(2000).append(",C0\n");
            java.nio.file.Path fDimS = dir.resolve("dim_s.csv");
            java.nio.file.Files.writeString(fDimS, sbDimS);
            db.loadCsv("dim_s", fDimS, ',', false);
            st.execute("COPY dim_s FROM '" + fDimS.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            // dim_dup: duplicate keys forcing HashJoinTable.Mode.INT_KEY with Bloom filter
            StringBuilder sbDimDup = new StringBuilder();
            for (int pk = -500; pk < 19_500; pk += 20) {
                sbDimDup.append(pk).append(",T1\n");
                sbDimDup.append(pk).append(",T2\n");
            }
            sbDimDup.append(19_499).append(",T1\n");
            java.nio.file.Path fDimDup = dir.resolve("dim_dup.csv");
            java.nio.file.Files.writeString(fDimDup, sbDimDup);
            db.loadCsv("dim_dup", fDimDup, ',', false);
            st.execute("COPY dim_dup FROM '" + fDimDup.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            // dim_l: ~5% sparse BIGINT keys (both negative & positive) plus NULL key
            StringBuilder sbDimL = new StringBuilder();
            for (int i = 0; i < 20_000; i += 20) {
                sbDimL.append(1_000_000_000L + i).append(",1.5\n");
                sbDimL.append(-1_000_000_000L - i).append(",2.5\n");
            }
            sbDimL.append(",9.9\n");
            java.nio.file.Path fDimL = dir.resolve("dim_l.csv");
            java.nio.file.Files.writeString(fDimL, sbDimL);
            db.loadCsv("dim_l", fDimL, ',', false);
            st.execute("COPY dim_l FROM '" + fDimL.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            // dim_pair: ~1% sparse (pk, sk) pairs across the full [-500, 19499] x [1, 2000] range (TPCH_Q9 style)
            StringBuilder sbDimPair = new StringBuilder();
            for (int i = 0; i < 20_000; i += 100) {
                int pk = i - 500;
                int sk = (i % 2_000) + 1;
                sbDimPair.append(pk).append(',').append(sk).append(',').append((i % 13) * 0.25).append('\n');
            }
            sbDimPair.append(19_499).append(',').append(2000).append(",1.25\n");
            sbDimPair.append(",10,2.5\n");
            sbDimPair.append("100,,3.5\n");
            java.nio.file.Path fDimPair = dir.resolve("dim_pair.csv");
            java.nio.file.Files.writeString(fDimPair, sbDimPair);
            db.loadCsv("dim_pair", fDimPair, ',', false);
            st.execute("COPY dim_pair FROM '" + fDimPair.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            // Directly verify HashJoinTable bitset API on sparse DIRECT_INT table
            var bufP = new com.duckdbj.exec.ColumnarBuffer(new DataType[]{DataType.INTEGER}, 3);
            bufP.intCols[0][0] = -500;
            bufP.intCols[0][1] = 0;
            bufP.intCols[0][2] = 19_499;
            bufP.rowCount = 3;
            var htDirect = new com.duckdbj.exec.HashJoinTable(
                    new DataType[]{DataType.INTEGER}, new int[]{0}, bufP, true, null);
            assertEquals(com.duckdbj.exec.HashJoinTable.Mode.DIRECT_INT, htDirect.mode);
            assertEquals(3, htDirect.validKeyCount);
            long[] bits = htDirect.getOrBuildDirectBitset();
            assertNotNull(bits, "Expected DIRECT_INT HashJoinTable to build exact semi-join bitset");
            assertTrue((bits[0] & 1L) != 0);
            assertTrue((bits[500 >>> 6] & (1L << (500 & 63))) != 0);
            assertEquals(0L, bits[1 >>> 6] & (1L << (1 & 63)));

            // Directly verify PACKED_TWO_INT_BLOOM factory
            assertNotNull(com.duckdbj.exec.TableScanSource.DynamicJoinFilter.forPackedTwoIntBloom(
                    0, 1, new long[16], 15, 0.01));

            String[] queries = {
                    // 1. Single sparse DIRECT_INT join
                    "SELECT dp.grp, COUNT(*) AS cnt, SUM(f.v) AS sv FROM fact f JOIN dim_p dp ON f.pk = dp.pk GROUP BY dp.grp ORDER BY dp.grp",
                    // 2. 2-way sparse star join (tests probe column offset shifting across HashJoinProbeOperator!)
                    "SELECT dp.grp, ds.cat, COUNT(*) AS cnt, SUM(f.v) AS sv FROM fact f JOIN dim_p dp ON f.pk = dp.pk JOIN dim_s ds ON f.sk = ds.sk GROUP BY dp.grp, ds.cat ORDER BY dp.grp, ds.cat",
                    // 3. Duplicate-key INT_KEY Bloom filter join
                    "SELECT dd.tag, COUNT(*) AS cnt, SUM(f.v) AS sv FROM fact f JOIN dim_dup dd ON f.pk = dd.pk GROUP BY dd.tag ORDER BY dd.tag",
                    // 4. Sparse BIGINT LONG_KEY Bloom filter join (with negative keys & NULLs)
                    "SELECT COUNT(*) AS cnt, SUM(f.v * dl.w) AS sw FROM fact f JOIN dim_l dl ON f.lk = dl.lk",
                    // 5. Empty filtered build side
                    "SELECT COUNT(*) AS cnt FROM fact f JOIN dim_p dp ON f.pk = dp.pk WHERE dp.grp = 'NONE'",
                    // 6. Sparse 2-key (INT, INT) PACKED_TWO_INT_BLOOM join (TPCH_Q9 style)
                    "SELECT COUNT(*) AS cnt, SUM(f.v - dp.cost) AS net FROM fact f JOIN dim_pair dp ON f.pk = dp.pk AND f.sk = dp.sk"
            };

            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int t : new int[]{1, 4}) {
                    for (boolean simd : new boolean[]{false, true}) {
                        db.setThreads(t);
                        db.setSimdEnabled(simd);
                        QueryResult actual = db.query(sql);
                        DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + ", simd=" + simd + "]", expected, actual);
                    }
                }
            }
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testTwoPhaseIntLongAndDirectCountDistinctRollup() throws Exception {
        // Eligibility helper checks
        var colRef = new com.duckdbj.plan.BoundExpr.ColRef(1, "_dist_key", DataType.BIGINT);
        var countAgg = new com.duckdbj.plan.BoundExpr.AggSpec(
                com.duckdbj.plan.BoundExpr.AggSpec.AggFunc.COUNT, colRef, DataType.BIGINT, "c", false);
        var sumAgg = new com.duckdbj.plan.BoundExpr.AggSpec(
                com.duckdbj.plan.BoundExpr.AggSpec.AggFunc.SUM, colRef, DataType.BIGINT, "s", false);
        assertTrue(com.duckdbj.exec.DistinctHashAggregateSink.isDirectCountDistinctIntKeyEligible(
                1, new DataType[]{DataType.INTEGER}, java.util.List.of(countAgg)));
        assertTrue(com.duckdbj.exec.DistinctHashAggregateSink.isDirectCountDistinctIntKeyEligible(
                1, new DataType[]{DataType.DATE}, java.util.List.of(countAgg, countAgg)));
        assertFalse(com.duckdbj.exec.DistinctHashAggregateSink.isDirectCountDistinctIntKeyEligible(
                1, new DataType[]{DataType.INTEGER}, java.util.List.of(sumAgg)));
        assertFalse(com.duckdbj.exec.DistinctHashAggregateSink.isDirectCountDistinctIntKeyEligible(
                1, new DataType[]{DataType.VARCHAR}, java.util.List.of(countAgg)));

        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_cd_il_r6_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddl = "CREATE TABLE cd_il (reg INTEGER, uid BIGINT, m1 INTEGER, m2 DOUBLE)";
            db.execute(ddl);
            st.execute(ddl);

            StringBuilder sb = new StringBuilder(1 << 20);
            for (int i = 0; i < 60_000; i++) {
                String reg;
                String uid;
                if (i < 40) {
                    // reg groups where ALL uid values are NULL -> COUNT(DISTINCT uid) MUST be 0!
                    reg = (i % 2 == 0) ? "99999" : "-99999";
                    uid = "";
                } else if (i < 120) {
                    // NULL reg with both non-NULL and NULL uid
                    reg = "";
                    uid = (i % 3 == 0) ? "" : String.valueOf(500_000L + (i % 10));
                } else if (i < 200) {
                    // Integer.MIN_VALUE and negative reg values
                    reg = (i % 2 == 0) ? String.valueOf(Integer.MIN_VALUE) : String.valueOf(-(i % 7) - 1);
                    uid = (i % 5 == 0) ? "" : String.valueOf(100_000L + (i % 15));
                } else {
                    // > 20,000 distinct (reg, uid) pairs with duplicates across chunks
                    int r = i % 50;
                    long u = 1_000_000_000L + (i % 25_000);
                    reg = String.valueOf(r);
                    uid = (i % 17 == 0) ? "" : String.valueOf(u);
                }
                int m1 = (i % 11) - 5;
                double m2 = (i % 23) * 0.5;
                sb.append(reg).append(',').append(uid).append(',').append(m1).append(',').append(m2).append('\n');
            }
            java.nio.file.Path csv = dir.resolve("cd_il.csv");
            java.nio.file.Files.writeString(csv, sb);
            db.loadCsv("cd_il", csv, ',', false);
            st.execute("COPY cd_il FROM '" + csv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            String[] queries = {
                    // Pure COUNT(DISTINCT uid) (CB_Q08 path)
                    "SELECT reg, COUNT(DISTINCT uid) AS u FROM cd_il GROUP BY reg ORDER BY reg NULLS FIRST",
                    // Duplicate COUNT(DISTINCT uid) columns
                    "SELECT reg, COUNT(DISTINCT uid) AS u1, COUNT(DISTINCT uid) AS u2 FROM cd_il GROUP BY reg ORDER BY reg NULLS FIRST",
                    // Mixed regular + distinct (CB_Q09 path)
                    "SELECT reg, SUM(m1) AS sm1, COUNT(*) AS cnt, AVG(m2) AS am2, COUNT(DISTINCT uid) AS u FROM cd_il GROUP BY reg ORDER BY reg NULLS FIRST",
                    // Empty filtered input
                    "SELECT reg, COUNT(DISTINCT uid) AS u FROM cd_il WHERE reg = 7777777 GROUP BY reg"
            };

            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int t : new int[]{1, 4}) {
                    db.setThreads(t);
                    db.setSimdEnabled(true);
                    QueryResult actual = db.query(sql);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                }
            }
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testSpillManagerRoundTripAllTypesAndNulls() throws Exception {
        DataType[] types = {
                DataType.INTEGER, DataType.DATE, DataType.BIGINT,
                DataType.DOUBLE, DataType.BOOLEAN, DataType.VARCHAR
        };
        int rows = 5_000;
        var src = new com.duckdbj.exec.ColumnarBuffer(types, rows);
        int baseDate = DateUtil.parseDate("2021-03-15");
        String[] sampleStrs = {"", "alpha", "héllo-wörld-🚀", "longer_value_0123456789_abcdef"};
        for (int r = 0; r < rows; r++) {
            if (r % 11 == 0) {
                for (int c = 0; c < types.length; c++) src.setNull(c, r);
            } else {
                int iv = (r == 1) ? Integer.MIN_VALUE : ((r % 200) - 100);
                int dt = baseDate + (r % 500) - 250;
                long lv = (r == 2) ? Long.MIN_VALUE : ((long) r - 2500L) * 1_000_000L;
                double dv = (r == 3) ? -0.0 : ((r % 97) - 48) * 0.25;
                byte bv = (byte) (r & 1);
                byte[] sb = sampleStrs[r % sampleStrs.length].getBytes(StandardCharsets.UTF_8);
                src.intCols[0][r] = iv;
                src.intCols[1][r] = dt;
                src.longCols[2][r] = lv;
                src.doubleCols[3][r] = dv;
                src.boolCols[4][r] = bv;
                src.appendStringRaw(5, r, sb, 0, sb.length);
            }
        }
        src.rowCount = rows;

        try (var ctx = new com.duckdbj.exec.ExecutionContext(2)) {
            // 1. PartitionedSpillFile round-trip across 4 partitions
            java.nio.file.Path partPath;
            try (var pf = com.duckdbj.exec.SpillManager.createPartitioned(4, types, ctx)) {
                partPath = pf.tempPath();
                assertTrue(java.nio.file.Files.exists(partPath));
                for (int p = 0; p < 4; p++) {
                    if (p == 2) continue; // leave partition 2 empty
                    int subCount = 1250;
                    var sub = new com.duckdbj.exec.ColumnarBuffer(types, subCount);
                    for (int i = 0; i < subCount; i++) {
                        sub.appendRowFrom(src, p * subCount + i);
                    }
                    assertTrue(pf.appendPartition(p, sub) > 0);
                }
                assertTrue(pf.hasPartitionData(0));
                assertFalse(pf.hasPartitionData(2));
                assertTrue(ctx.totalSpilledBytes() > 0);

                for (int p = 0; p < 4; p++) {
                    final int part = p;
                    int[] readTotal = {0};
                    pf.readPartition(part, blk -> {
                        for (int i = 0; i < blk.rowCount; i++) {
                            int expectedRow = part * 1250 + readTotal[0] + i;
                            assertBufferRowEquals(src, expectedRow, blk, i, types);
                        }
                        readTotal[0] += blk.rowCount;
                    });
                    assertEquals(p == 2 ? 0 : 1250, readTotal[0]);
                }
            }
            assertFalse(java.nio.file.Files.exists(partPath), "PartitionedSpillFile must delete temp file on close()");

            // 2. RunSpillFile round-trip with arbitrary permutation order[]
            int[] order = new int[rows];
            for (int i = 0; i < rows; i++) order[i] = rows - 1 - i; // reverse order
            java.nio.file.Path runPath;
            try (var rf = com.duckdbj.exec.SpillManager.createRunFile(types, ctx)) {
                runPath = rf.tempPath();
                var meta = rf.appendSortedRun(src, order, 0, rows);
                assertEquals(rows, meta.rowCount());
                var dst = new com.duckdbj.exec.ColumnarBuffer(types, 2048);
                int seen = 0;
                try (var reader = rf.openRunReader(meta)) {
                    while (reader.nextBlock(dst)) {
                        for (int i = 0; i < dst.rowCount; i++) {
                            assertBufferRowEquals(src, order[seen + i], dst, i, types);
                        }
                        seen += dst.rowCount;
                    }
                }
                assertEquals(rows, seen);
            }
            assertFalse(java.nio.file.Files.exists(runPath), "RunSpillFile must delete temp file on close()");
        }
    }

    private static void assertBufferRowEquals(
            com.duckdbj.exec.ColumnarBuffer exp, int er,
            com.duckdbj.exec.ColumnarBuffer act, int ar, DataType[] types) {
        for (int c = 0; c < types.length; c++) {
            boolean ev = exp.isValid(c, er);
            boolean av = act.isValid(c, ar);
            assertEquals(ev, av, "Null mismatch at col=" + c + " expRow=" + er + " actRow=" + ar);
            if (!ev) continue;
            switch (types[c]) {
                case INTEGER, DATE -> assertEquals(exp.intCols[c][er], act.intCols[c][ar]);
                case BIGINT -> assertEquals(exp.longCols[c][er], act.longCols[c][ar]);
                case DOUBLE -> assertEquals(
                        Double.doubleToRawLongBits(exp.doubleCols[c][er]),
                        Double.doubleToRawLongBits(act.doubleCols[c][ar]));
                case BOOLEAN -> assertEquals(exp.boolCols[c][er], act.boolCols[c][ar]);
                case VARCHAR -> {
                    int el = exp.strLengths[c][er];
                    int al = act.strLengths[c][ar];
                    assertEquals(el, al);
                    assertTrue(Arrays.equals(
                            exp.strBytes[c], exp.strOffsets[c][er], exp.strOffsets[c][er] + el,
                            act.strBytes[c], act.strOffsets[c][ar], act.strOffsets[c][ar] + al));
                }
            }
        }
    }

    @Test
    void testOutOfCoreExternalHashAggregateSpillParity() throws Exception {
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_ooc_agg_r7_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddl = "CREATE TABLE ooc_agg (k1 INTEGER, k2 INTEGER, k3 INTEGER, ks VARCHAR, v1 DOUBLE, v2 BIGINT)";
            db.execute(ddl);
            st.execute(ddl);

            StringBuilder sb = new StringBuilder(1 << 21);
            for (int i = 0; i < 80_000; i++) {
                int group = i % 40_000;
                String k1 = (i % 41 == 0) ? "" : String.valueOf((group % 200) - 50);
                String k2 = (i % 53 == 0) ? "" : String.valueOf((group / 200) % 20);
                String k3 = (i % 67 == 0) ? "" : String.valueOf(group / 4000);
                String ks = (i % 31 == 0) ? "" : (i % 7 == 0 ? "" : "STR_GROUP_" + (group % 500) + "_EXTRA_PADDING");
                String v1 = (i % 17 == 0) ? "" : String.valueOf(((i % 101) - 50) * 0.25);
                String v2 = (i % 23 == 0) ? "" : String.valueOf(((long) (i % 97) - 48L) * 100L);
                sb.append(k1).append(',').append(k2).append(',').append(k3).append(',')
                        .append(ks).append(',').append(v1).append(',').append(v2).append('\n');
            }
            java.nio.file.Path csv = dir.resolve("ooc_agg.csv");
            java.nio.file.Files.writeString(csv, sb);
            db.loadCsv("ooc_agg", csv, ',', false);
            st.execute("COPY ooc_agg FROM '" + csv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            // Force strict 3 MB memory limit -> 1 MB operator spill threshold
            db.setMemoryLimitBytes(3L * 1024 * 1024);
            db.resetSpillStats();

            String[] queries = {
                    // 1. 3-INT + SUM(DOUBLE) (OOC_AGG_30M shape)
                    "SELECT k1, k2, k3, SUM(v1) AS sv FROM ooc_agg GROUP BY k1, k2, k3 "
                            + "ORDER BY sv DESC NULLS LAST, k1 ASC NULLS FIRST, k2 ASC NULLS FIRST, k3 ASC NULLS FIRST LIMIT 50",
                    // 2. 1-INT + SUM/COUNT/AVG (OOC_AGG_7_5M shape)
                    "SELECT k1, SUM(v1) AS sv, COUNT(*) AS cnt, AVG(v1) AS av FROM ooc_agg GROUP BY k1 "
                            + "ORDER BY k1 NULLS FIRST LIMIT 100",
                    // 3. Multi-key with VARCHAR + NULLs (general/packed path)
                    "SELECT k1, ks, SUM(v2) AS sv2, MIN(v1) AS mn, MAX(v1) AS mx, COUNT(v1) AS cv FROM ooc_agg "
                            + "GROUP BY k1, ks ORDER BY k1 NULLS FIRST, ks NULLS FIRST LIMIT 100",
                    // 4. Unbounded output (no LIMIT -> materializes via BufferSink)
                    "SELECT k1, COUNT(*) AS cnt FROM ooc_agg GROUP BY k1 ORDER BY k1 NULLS FIRST"
            };

            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int t : new int[]{1, 4}) {
                    db.setThreads(t);
                    db.setSimdEnabled(true);
                    QueryResult actual = db.query(sql);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                }
            }
            assertTrue(db.totalSpilledBytes() > 0, "Expected external HashAggregate spill under 3 MB memory limit");
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testOutOfCoreExternalMergeSortSpillParity() throws Exception {
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_ooc_sort_r7_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddl = "CREATE TABLE ooc_sort (id INTEGER, k BIGINT, price DOUBLE, dt DATE, flag BOOLEAN, name VARCHAR)";
            db.execute(ddl);
            st.execute(ddl);

            int baseDate = DateUtil.parseDate("2018-01-01");
            Random rng = new Random(42);
            StringBuilder sb = new StringBuilder(1 << 21);
            for (int i = 0; i < 80_000; i++) {
                String id = String.valueOf(i);
                String k = (i % 19 == 0) ? "" : String.valueOf((long) (rng.nextInt(50_000) - 25_000) * 1000L);
                String price = (i % 13 == 0) ? "" : String.valueOf((rng.nextInt(2000) - 1000) * 0.25);
                String dt = (i % 23 == 0) ? "" : DateUtil.formatDate(baseDate + rng.nextInt(1500));
                String flag = (i % 17 == 0) ? "" : String.valueOf((i & 1) == 0);
                String name = (i % 11 == 0) ? "" : "ITEM_" + (rng.nextInt(4000)) + "_" + "z".repeat(i % 12);
                sb.append(id).append(',').append(k).append(',').append(price).append(',')
                        .append(dt).append(',').append(flag).append(',').append(name).append('\n');
            }
            java.nio.file.Path csv = dir.resolve("ooc_sort.csv");
            java.nio.file.Files.writeString(csv, sb);
            db.loadCsv("ooc_sort", csv, ',', false);
            st.execute("COPY ooc_sort FROM '" + csv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            // Force strict 3 MB memory limit -> multiple sorted runs spilled to disk
            db.setMemoryLimitBytes(3L * 1024 * 1024);
            db.resetSpillStats();

            String[] queries = {
                    "SELECT id, price, dt, name FROM ooc_sort ORDER BY price DESC NULLS LAST, id ASC NULLS FIRST LIMIT 6000",
                    "SELECT id, k, name FROM ooc_sort ORDER BY name ASC NULLS FIRST, k DESC NULLS LAST, id ASC NULLS FIRST LIMIT 5000 OFFSET 250",
                    "SELECT id, flag, dt, price FROM ooc_sort ORDER BY flag ASC NULLS LAST, dt DESC NULLS FIRST, id ASC NULLS FIRST",
                    "SELECT id, price FROM ooc_sort WHERE id = -99999999 ORDER BY price DESC"
            };

            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int t : new int[]{1, 4}) {
                    db.setThreads(t);
                    db.setSimdEnabled(true);
                    QueryResult actual = db.query(sql);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                }
            }
            assertTrue(db.totalSpilledBytes() > 0, "Expected external merge sort spill under 3 MB memory limit");
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testOutOfCoreGraceHashJoinSpillParity() throws Exception {
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_ooc_join_r8_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddlBuild = "CREATE TABLE ooc_j_build (k1 INTEGER, k2 INTEGER, sk VARCHAR, v DOUBLE, payload VARCHAR)";
            String ddlProbe = "CREATE TABLE ooc_j_probe (pk1 INTEGER, pk2 INTEGER, psk VARCHAR, pv DOUBLE)";
            db.execute(ddlBuild);
            st.execute(ddlBuild);
            db.execute(ddlProbe);
            st.execute(ddlProbe);

            Random rng = new Random(12345);
            StringBuilder sbBuild = new StringBuilder(1 << 22);
            for (int i = 0; i < 60_000; i++) {
                String k1 = (i % 10 == 0) ? "" : String.valueOf((i % 5 == 0) ? rng.nextInt(12_000) : i);
                String k2 = (i % 10 == 3) ? "" : String.valueOf(rng.nextInt(25));
                String sk = (i % 10 == 7) ? "" : "KEY_" + ((i % 5 == 0) ? rng.nextInt(10_000) : i);
                String v = String.valueOf((rng.nextInt(1000) - 500) * 0.5);
                String payload = "PL_" + i + "_" + "x".repeat(i % 24);
                sbBuild.append(k1).append(',').append(k2).append(',').append(sk).append(',')
                        .append(v).append(',').append(payload).append('\n');
            }
            java.nio.file.Path buildCsv = dir.resolve("ooc_j_build.csv");
            java.nio.file.Files.writeString(buildCsv, sbBuild);
            db.loadCsv("ooc_j_build", buildCsv, ',', false);
            st.execute("COPY ooc_j_build FROM '" + buildCsv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            StringBuilder sbProbe = new StringBuilder(1 << 22);
            for (int i = 0; i < 90_000; i++) {
                String pk1 = (i % 11 == 0) ? "" : String.valueOf((i % 4 == 0) ? (100_000 + i) : rng.nextInt(60_000));
                String pk2 = (i % 13 == 0) ? "" : String.valueOf(rng.nextInt(25));
                String psk = (i % 12 == 0) ? "" : "KEY_" + ((i % 4 == 0) ? (100_000 + i) : rng.nextInt(60_000));
                String pv = String.valueOf((rng.nextInt(1000) - 500) * 0.5);
                sbProbe.append(pk1).append(',').append(pk2).append(',').append(psk).append(',').append(pv).append('\n');
            }
            java.nio.file.Path probeCsv = dir.resolve("ooc_j_probe.csv");
            java.nio.file.Files.writeString(probeCsv, sbProbe);
            db.loadCsv("ooc_j_probe", probeCsv, ',', false);
            st.execute("COPY ooc_j_probe FROM '" + probeCsv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            java.nio.file.Path tmpDir = java.nio.file.Path.of(System.getProperty("java.io.tmpdir"));
            java.util.Set<java.nio.file.Path> beforeSpill = new java.util.HashSet<>();
            try (var ds = java.nio.file.Files.newDirectoryStream(tmpDir, "duckdbj_spill_*")) {
                for (var p : ds) beforeSpill.add(p.getFileName());
            }

            db.setMemoryLimitBytes(2L * 1024 * 1024);
            db.resetSpillStats();

            String[] queries = {
                    "SELECT COUNT(*), COUNT(payload), SUM(v + pv) FROM ooc_j_build, ooc_j_probe WHERE k1 = pk1",
                    "SELECT COUNT(*), SUM(v) FROM ooc_j_build, ooc_j_probe WHERE k1 = pk1 AND k2 = pk2 AND v < pv",
                    "SELECT COUNT(*), SUM(pv) FROM ooc_j_build, ooc_j_probe WHERE sk = psk",
                    "SELECT COUNT(*) FROM ooc_j_build, ooc_j_probe WHERE k1 = pk1 AND k1 = -999999"
            };
            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int t : new int[]{1, 4}) {
                    db.setThreads(t);
                    db.setSimdEnabled(true);
                    QueryResult actual = db.query(sql);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                }
            }
            assertTrue(db.totalSpilledBytes() > 0, "Expected Grace hash join spill under 3 MB memory limit");
            java.util.List<java.nio.file.Path> leaked = new java.util.ArrayList<>();
            try (var ds = java.nio.file.Files.newDirectoryStream(tmpDir, "duckdbj_spill_*")) {
                for (var p : ds) {
                    if (!beforeSpill.contains(p.getFileName())) leaked.add(p);
                }
            }
            assertTrue(leaked.isEmpty(), "Spill files leaked: " + leaked);
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testStreamingTopNLargeLimitParity() throws Exception {
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_topn_r8_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddl = "CREATE TABLE ooc_topn_r8 (id INTEGER, price DOUBLE, dt DATE, name VARCHAR)";
            db.execute(ddl);
            st.execute(ddl);

            int baseDate = DateUtil.parseDate("2015-01-01");
            Random rng = new Random(77);
            StringBuilder sb = new StringBuilder(1 << 21);
            for (int i = 0; i < 60_000; i++) {
                String price = (i % 13 == 0) ? "" : String.valueOf((rng.nextInt(4000) - 2000) * 0.25);
                String dt = (i % 19 == 0) ? "" : DateUtil.formatDate(baseDate + rng.nextInt(2500));
                String name = (i % 11 == 0) ? "" : "NM_" + rng.nextInt(5000) + "_" + "a".repeat(i % 10);
                sb.append(i).append(',').append(price).append(',').append(dt).append(',').append(name).append('\n');
            }
            java.nio.file.Path csv = dir.resolve("ooc_topn_r8.csv");
            java.nio.file.Files.writeString(csv, sb);
            db.loadCsv("ooc_topn_r8", csv, ',', false);
            st.execute("COPY ooc_topn_r8 FROM '" + csv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            String[] queries = {
                    "SELECT id, price, dt, name FROM ooc_topn_r8 ORDER BY price DESC NULLS LAST, id ASC NULLS FIRST LIMIT 25000 OFFSET 500",
                    "SELECT id, price, dt, name FROM ooc_topn_r8 ORDER BY name ASC NULLS FIRST, price DESC NULLS LAST, id ASC LIMIT 12000 OFFSET 200"
            };
            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int t : new int[]{1, 4}) {
                    db.setThreads(t);
                    db.setSimdEnabled(true);
                    QueryResult actual = db.query(sql);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                }
            }
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testOneIntSumDoubleCountStarRunCombinedParity() throws Exception {
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_oi_run_r8_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddl1 = "CREATE TABLE oi_run_nn (k INTEGER, v DOUBLE)";
            String ddl2 = "CREATE TABLE oi_run_null (k INTEGER, v DOUBLE)";
            db.execute(ddl1); st.execute(ddl1);
            db.execute(ddl2); st.execute(ddl2);

            Random rng = new Random(99);
            StringBuilder sb1 = new StringBuilder(1 << 21);
            StringBuilder sb2 = new StringBuilder(1 << 21);
            int key = 1;
            int rem = 0;
            for (int i = 0; i < 100_000; i++) {
                if (rem == 0) {
                    key++;
                    rem = 3 + rng.nextInt(4); // 3-6 consecutive duplicate rows per key
                }
                rem--;
                double val = (rng.nextInt(10_000) + 1) * 0.125;
                sb1.append(key).append(',').append(val).append('\n');
                sb2.append(key).append(',').append((i % 20 == 0) ? "" : String.valueOf(val)).append('\n');
            }
            java.nio.file.Path csv1 = dir.resolve("oi_run_nn.csv");
            java.nio.file.Path csv2 = dir.resolve("oi_run_null.csv");
            java.nio.file.Files.writeString(csv1, sb1);
            java.nio.file.Files.writeString(csv2, sb2);
            db.loadCsv("oi_run_nn", csv1, ',', false);
            st.execute("COPY oi_run_nn FROM '" + csv1.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");
            db.loadCsv("oi_run_null", csv2, ',', false);
            st.execute("COPY oi_run_null FROM '" + csv2.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            String[] queries = {
                    "SELECT k, SUM(v) AS s, COUNT(*) AS c FROM oi_run_nn GROUP BY k ORDER BY s DESC, k ASC LIMIT 50",
                    "SELECT k, COUNT(*) AS c, SUM(v) AS s FROM oi_run_nn GROUP BY k ORDER BY s DESC, k ASC LIMIT 50",
                    "SELECT k, SUM(v) AS s, COUNT(*) AS c FROM oi_run_null GROUP BY k ORDER BY s DESC NULLS LAST, k ASC LIMIT 50"
            };
            for (long memLimit : new long[]{256L * 1024 * 1024, 2L * 1024 * 1024}) {
                db.setMemoryLimitBytes(memLimit);
                for (String sql : queries) {
                    var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                    for (int t : new int[]{1, 4}) {
                        db.setThreads(t);
                        db.setSimdEnabled(true);
                        QueryResult actual = db.query(sql);
                        DuckDbCrossCheckTest.assertResultsMatch(sql + " [mem=" + memLimit + " T=" + t + "]", expected, actual);
                    }
                }
            }
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testRadixSortAllEdgeCasesParity() throws Exception {
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_radix_r9_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddl = "CREATE TABLE radix_edge_r9 (id INTEGER, iv INTEGER, lv BIGINT, dv DOUBLE, dt DATE)";
            db.execute(ddl);
            st.execute(ddl);

            int baseDate = DateUtil.parseDate("1970-01-01");
            int maxDateDays = DateUtil.parseDate("2030-12-31") - baseDate;
            int[] intEdges = {Integer.MIN_VALUE, -1, 0, 1, Integer.MAX_VALUE};
            long[] longEdges = {Long.MIN_VALUE, -1L, 0L, 1L, Long.MAX_VALUE};
            double[] dblEdges = {-1e100, -1.5, -0.0, 0.0, 1e100};

            Random rng = new Random(2027);
            StringBuilder sb = new StringBuilder(1 << 21);
            for (int i = 0; i < 20_000; i++) {
                int iv = (i % 50 == 0) ? intEdges[(i / 50) % intEdges.length] : (rng.nextInt(1000) - 500);
                long lv = (i % 50 == 1) ? longEdges[(i / 50) % longEdges.length] : ((long) (rng.nextInt(2000) - 1000) * 1_000_000L);
                String dvStr;
                if (i % 50 == 2) {
                    dvStr = String.valueOf(dblEdges[(i / 50) % dblEdges.length]);
                } else {
                    dvStr = String.valueOf(1000.0 + (rng.nextInt(50) * 0.001));
                }
                String dt = DateUtil.formatDate(baseDate + rng.nextInt(maxDateDays));
                sb.append(i).append(',').append(iv).append(',').append(lv).append(',')
                        .append(dvStr).append(',').append(dt).append('\n');
            }
            java.nio.file.Path csv = dir.resolve("radix_edge_r9.csv");
            java.nio.file.Files.writeString(csv, sb);
            db.loadCsv("radix_edge_r9", csv, ',', false);
            st.execute("COPY radix_edge_r9 FROM '" + csv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            String[] queries = {
                    "SELECT id, dv FROM radix_edge_r9 ORDER BY dv DESC, id ASC",
                    "SELECT id, dv FROM radix_edge_r9 ORDER BY dv ASC, id DESC",
                    "SELECT id, iv FROM radix_edge_r9 ORDER BY iv ASC, id DESC",
                    "SELECT id, iv FROM radix_edge_r9 ORDER BY iv DESC, id ASC",
                    "SELECT id, lv FROM radix_edge_r9 ORDER BY lv ASC, id ASC",
                    "SELECT id, lv FROM radix_edge_r9 ORDER BY lv DESC, id DESC",
                    "SELECT id, dt FROM radix_edge_r9 ORDER BY dt DESC, id ASC"
            };
            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int t : new int[]{1, 4}) {
                    db.setThreads(t);
                    db.setSimdEnabled(true);
                    QueryResult actual = db.query(sql);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, actual);
                }
            }
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testExternalSortTruncatedRunSpillAndUnboundedParity() throws Exception {
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_sort_r9_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddl = "CREATE TABLE ooc_sort_r9 (id INTEGER, grp INTEGER, price DOUBLE, dt DATE, name VARCHAR)";
            db.execute(ddl);
            st.execute(ddl);

            int baseDate = DateUtil.parseDate("2018-01-01");
            Random rng = new Random(9001);
            StringBuilder sb = new StringBuilder(1 << 22);
            for (int i = 0; i < 100_000; i++) {
                int grp = i % 3;
                double price = 1000.0 + (rng.nextInt(50_000) * 0.001);
                String dt = DateUtil.formatDate(baseDate + rng.nextInt(1500));
                String name = "ROW_" + (i % 1000) + "_" + "x".repeat(i % 16);
                sb.append(i).append(',').append(grp).append(',').append(price).append(',')
                        .append(dt).append(',').append(name).append('\n');
            }
            java.nio.file.Path csv = dir.resolve("ooc_sort_r9.csv");
            java.nio.file.Files.writeString(csv, sb);
            db.loadCsv("ooc_sort_r9", csv, ',', false);
            st.execute("COPY ooc_sort_r9 FROM '" + csv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            java.nio.file.Path tmpDir = java.nio.file.Path.of(System.getProperty("java.io.tmpdir"));
            java.util.Set<java.nio.file.Path> beforeSpill = new java.util.HashSet<>();
            try (var ds = java.nio.file.Files.newDirectoryStream(tmpDir, "duckdbj_spill_*")) {
                for (var p : ds) beforeSpill.add(p.getFileName());
            }

            db.setMemoryLimitBytes(3L * 1024 * 1024);

            // Query 1: bounded LIMIT (run T=4 first to measure truncated run spill bytes)
            String q1 = "SELECT id, grp, price, dt, name FROM ooc_sort_r9 ORDER BY price DESC, id ASC LIMIT 5000 OFFSET 200";
            var exp1 = DuckDbCrossCheckTest.runDuckDb(conn, q1);
            db.resetSpillStats();
            db.setThreads(4);
            db.setSimdEnabled(true);
            QueryResult act1t4 = db.query(q1);
            long spilledBounded = db.totalSpilledBytes();
            DuckDbCrossCheckTest.assertResultsMatch(q1 + " [T=4]", exp1, act1t4);
            assertTrue(spilledBounded > 0, "Expected external sort spill under 3 MB memory limit");
            assertTrue(spilledBounded < 2_500_000L,
                    "Expected truncated runs to spill < 2.5 MB, got " + spilledBounded + " bytes");

            db.setThreads(1);
            DuckDbCrossCheckTest.assertResultsMatch(q1 + " [T=1]", exp1, db.query(q1));

            // Query 2: heavily skewed key-0 bounded LIMIT (only 3 distinct grp values)
            String q2 = "SELECT id, grp, price, name FROM ooc_sort_r9 ORDER BY grp ASC, id DESC LIMIT 4000 OFFSET 100";
            var exp2 = DuckDbCrossCheckTest.runDuckDb(conn, q2);
            for (int t : new int[]{1, 4}) {
                db.setThreads(t);
                DuckDbCrossCheckTest.assertResultsMatch(q2 + " [T=" + t + "]", exp2, db.query(q2));
            }

            // Query 3: unbounded full external merge sort (no LIMIT)
            String q3 = "SELECT id, price, dt FROM ooc_sort_r9 ORDER BY price ASC, id ASC";
            var exp3 = DuckDbCrossCheckTest.runDuckDb(conn, q3);
            db.resetSpillStats();
            for (int t : new int[]{1, 4}) {
                db.setThreads(t);
                DuckDbCrossCheckTest.assertResultsMatch(q3 + " [T=" + t + "]", exp3, db.query(q3));
            }
            assertTrue(db.totalSpilledBytes() > 0, "Expected unbounded external sort spill under 3 MB memory limit");

            java.util.List<java.nio.file.Path> leaked = new java.util.ArrayList<>();
            try (var ds = java.nio.file.Files.newDirectoryStream(tmpDir, "duckdbj_spill_*")) {
                for (var p : ds) {
                    if (!beforeSpill.contains(p.getFileName())) leaked.add(p);
                }
            }
            assertTrue(leaked.isEmpty(), "Spill files leaked: " + leaked);
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testHybridGraceHashJoinResidentAndSpilledParity() throws Exception {
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_hybrid_r10_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddlBuild = "CREATE TABLE hyb_build (k1 INTEGER, k2 INTEGER, sk VARCHAR, v DOUBLE, payload VARCHAR)";
            String ddlProbe = "CREATE TABLE hyb_probe (pk1 INTEGER, pk2 INTEGER, psk VARCHAR, pv DOUBLE, ptxt VARCHAR)";
            db.execute(ddlBuild); st.execute(ddlBuild);
            db.execute(ddlProbe); st.execute(ddlProbe);

            Random rng = new Random(202710);
            StringBuilder sbBuild = new StringBuilder(1 << 23);
            for (int i = 0; i < 80_000; i++) {
                String k1 = (i % 10 == 0) ? "" : String.valueOf((i % 7 == 0) ? rng.nextInt(15_000) : i);
                String k2 = (i % 10 == 3) ? "" : String.valueOf(rng.nextInt(30));
                String sk = (i % 10 == 7) ? "" : "HYB_" + ((i % 7 == 0) ? rng.nextInt(12_000) : i);
                String v = String.valueOf((rng.nextInt(2000) - 1000) * 0.25);
                String payload = "BP_" + i + "_" + "p".repeat(20 + (i % 21));
                sbBuild.append(k1).append(',').append(k2).append(',').append(sk).append(',')
                        .append(v).append(',').append(payload).append('\n');
            }
            java.nio.file.Path buildCsv = dir.resolve("hyb_build.csv");
            java.nio.file.Files.writeString(buildCsv, sbBuild);
            db.loadCsv("hyb_build", buildCsv, ',', false);
            st.execute("COPY hyb_build FROM '" + buildCsv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            StringBuilder sbProbe = new StringBuilder(1 << 23);
            for (int i = 0; i < 120_000; i++) {
                String pk1 = (i % 11 == 0) ? "" : String.valueOf((i % 5 == 0) ? (200_000 + i) : rng.nextInt(80_000));
                String pk2 = (i % 13 == 0) ? "" : String.valueOf(rng.nextInt(30));
                String psk = (i % 12 == 0) ? "" : "HYB_" + ((i % 5 == 0) ? (200_000 + i) : rng.nextInt(80_000));
                String pv = String.valueOf((rng.nextInt(2000) - 1000) * 0.25);
                String ptxt = "PR_" + i + "_" + "q".repeat(12 + (i % 16));
                sbProbe.append(pk1).append(',').append(pk2).append(',').append(psk).append(',')
                        .append(pv).append(',').append(ptxt).append('\n');
            }
            java.nio.file.Path probeCsv = dir.resolve("hyb_probe.csv");
            java.nio.file.Files.writeString(probeCsv, sbProbe);
            db.loadCsv("hyb_probe", probeCsv, ',', false);
            st.execute("COPY hyb_probe FROM '" + probeCsv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            java.nio.file.Path tmpDir = java.nio.file.Path.of(System.getProperty("java.io.tmpdir"));
            java.util.Set<java.nio.file.Path> beforeSpill = new java.util.HashSet<>();
            try (var ds = java.nio.file.Files.newDirectoryStream(tmpDir, "duckdbj_spill_*")) {
                for (var p : ds) beforeSpill.add(p.getFileName());
            }

            db.setMemoryLimitBytes(6L * 1024 * 1024);

            // Query 1: single INT key join + VARCHAR build & probe payloads (T=4 first to measure Hybrid Grace spill reduction)
            String q1 = "SELECT COUNT(*), COUNT(payload), COUNT(ptxt), SUM(v + pv) FROM hyb_build, hyb_probe WHERE k1 = pk1";
            var exp1 = DuckDbCrossCheckTest.runDuckDb(conn, q1);
            db.resetSpillStats();
            db.setThreads(4);
            db.setSimdEnabled(true);
            QueryResult act1t4 = db.query(q1);
            long spilled = db.totalSpilledBytes();
            DuckDbCrossCheckTest.assertResultsMatch(q1 + " [T=4]", exp1, act1t4);
            assertTrue(spilled > 0, "Expected Hybrid Grace hash join spill under 6 MB memory limit");
            assertTrue(spilled < 7_500_000L,
                    "Expected Hybrid Grace to keep resident partitions in RAM and spill < 7.5 MB (baseline full spill 8.82 MB), got " + spilled + " bytes");

            db.setThreads(1);
            DuckDbCrossCheckTest.assertResultsMatch(q1 + " [T=1]", exp1, db.query(q1));

            // Remaining join shapes across T=1 and T=4
            String[] queries = {
                    "SELECT COUNT(*), SUM(v), SUM(pv) FROM hyb_build, hyb_probe WHERE k1 = pk1 AND k2 = pk2 AND v < pv",
                    "SELECT COUNT(*), COUNT(ptxt), SUM(pv) FROM hyb_build, hyb_probe WHERE sk = psk",
                    "SELECT COUNT(*) FROM hyb_build, hyb_probe WHERE k1 = pk1 AND pk1 = -999999"
            };
            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int t : new int[]{1, 4}) {
                    db.setThreads(t);
                    db.setSimdEnabled(true);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, db.query(sql));
                }
            }

            java.util.List<java.nio.file.Path> leaked = new java.util.ArrayList<>();
            try (var ds = java.nio.file.Files.newDirectoryStream(tmpDir, "duckdbj_spill_*")) {
                for (var p : ds) {
                    if (!beforeSpill.contains(p.getFileName())) leaked.add(p);
                }
            }
            assertTrue(leaked.isEmpty(), "Spill files leaked: " + leaked);
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testStringColumnVectorExternalBufferAndZeroCopyJoin() throws Exception {
        // 1. Direct StringColumnVector external buffer semantics: copyAllFrom, reset, setString must not mutate external array
        byte[] backing = "alpha_beta_gamma".getBytes(java.nio.charset.StandardCharsets.UTF_8);
        byte[] backingSnapshot = backing.clone();

        com.duckdbj.vector.StringColumnVector src = new com.duckdbj.vector.StringColumnVector(8);
        src.setExternalBuffer(backing);
        src.offsets[0] = 0;  src.lengths[0] = 5; // "alpha"
        src.offsets[1] = 6;  src.lengths[1] = 4; // "beta"
        src.offsets[2] = 0;  src.lengths[2] = 0;
        src.validity.setNull(2, src.capacity);
        src.offsets[3] = 11; src.lengths[3] = 5; // "gamma"

        com.duckdbj.vector.StringColumnVector dst = new com.duckdbj.vector.StringColumnVector(8);
        dst.copyAllFrom(src, 4, null);
        assertEquals("alpha", dst.getString(0));
        assertEquals("beta", dst.getString(1));
        assertNull(dst.getString(2));
        assertEquals("gamma", dst.getString(3));

        // setString after setExternalBuffer must detach instead of mutating backing[]
        src.setString(0, "OVERWRITTEN_VALUE");
        assertArrayEquals(backingSnapshot, backing, "setString must not mutate external backing array");
        assertEquals("OVERWRITTEN_VALUE", src.getString(0));

        // reset after setExternalBuffer must restore owned buffer cleanly
        src.setExternalBuffer(backing);
        src.reset();
        src.setString(0, "DETACHED");
        assertArrayEquals(backingSnapshot, backing, "reset + setString must not mutate external backing array");
        assertEquals("DETACHED", src.getString(0));

        // 2. End-to-end SQL joins outputting VARCHAR build payloads (zero-copy view into GROUP BY, LIKE, ORDER BY, COUNT)
        java.nio.file.Path dir = java.nio.file.Files.createTempDirectory("duckdbj_extbuf_r10b_");
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String ddlB = "CREATE TABLE eb_b (k INTEGER, txt VARCHAR, v DOUBLE)";
            String ddlP = "CREATE TABLE eb_p (pk INTEGER, pv DOUBLE)";
            db.execute(ddlB); st.execute(ddlB);
            db.execute(ddlP); st.execute(ddlP);

            // > 8192 distinct strings forces HashJoinTable to skip buildPayloadDictionaries so flushBatch uses external buffer view
            StringBuilder sbB = new StringBuilder(1 << 21);
            for (int i = 0; i < 20_000; i++) {
                String txt = (i % 13 == 0) ? "" : ("STR_" + i + "_VAL_" + (i % 97) + "_end");
                sbB.append(i).append(',').append(txt).append(',').append((i % 50) * 0.5).append('\n');
            }
            java.nio.file.Path bCsv = dir.resolve("eb_b.csv");
            java.nio.file.Files.writeString(bCsv, sbB);
            db.loadCsv("eb_b", bCsv, ',', false);
            st.execute("COPY eb_b FROM '" + bCsv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            StringBuilder sbP = new StringBuilder(1 << 21);
            Random rng = new Random(102030);
            for (int i = 0; i < 40_000; i++) {
                int pk = (i % 9 == 0) ? (50_000 + i) : rng.nextInt(20_000);
                sbP.append(pk).append(',').append((i % 30) * 0.25).append('\n');
            }
            java.nio.file.Path pCsv = dir.resolve("eb_p.csv");
            java.nio.file.Files.writeString(pCsv, sbP);
            db.loadCsv("eb_p", pCsv, ',', false);
            st.execute("COPY eb_p FROM '" + pCsv.toAbsolutePath() + "' (DELIMITER ',', HEADER false)");

            String[] queries = {
                    "SELECT COUNT(txt), COUNT(*), SUM(v + pv) FROM eb_b, eb_p WHERE k = pk",
                    "SELECT txt, COUNT(*) AS c, SUM(pv) AS s FROM eb_b, eb_p WHERE k = pk AND txt LIKE '%_VAL_7_%' GROUP BY txt ORDER BY c DESC, txt ASC LIMIT 20",
                    "SELECT k, txt, pv FROM eb_b, eb_p WHERE k = pk AND k < 50 ORDER BY k ASC, pv DESC LIMIT 40"
            };
            // Exercise both in-memory and spilled Hybrid Grace paths across T=1 and T=4
            for (long memLimit : new long[]{128L * 1024 * 1024, 2L * 1024 * 1024}) {
                db.setMemoryLimitBytes(memLimit);
                for (String sql : queries) {
                    var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                    for (int t : new int[]{1, 4}) {
                        db.setThreads(t);
                        DuckDbCrossCheckTest.assertResultsMatch(sql + " [mem=" + memLimit + ",T=" + t + "]", expected, db.query(sql));
                    }
                }
            }
        } finally {
            try (var walk = java.nio.file.Files.walk(dir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                    try { java.nio.file.Files.deleteIfExists(path); } catch (Exception ignored) {}
                });
            }
        }
    }

    @Test
    void testOpenIntHashJoinEdgeCases() throws Exception {
        // 1. Direct HashJoinTable openIntTable unit check with sentinel keys (-1, 0, MIN_VALUE, MAX_VALUE) and NULLs
        DataType[] types = {DataType.INTEGER, DataType.INTEGER};
        com.duckdbj.exec.ColumnarBuffer uniqueBuf = new com.duckdbj.exec.ColumnarBuffer(types, 16);
        int[] uniqueKeys = {0, -1, Integer.MIN_VALUE, Integer.MAX_VALUE, 42, -42, 7};
        for (int i = 0; i < uniqueKeys.length; i++) {
            uniqueBuf.intCols[0][i] = uniqueKeys[i];
            uniqueBuf.intCols[1][i] = i + 100;
        }
        uniqueBuf.intCols[0][uniqueKeys.length] = 999;
        uniqueBuf.setNull(0, uniqueKeys.length);
        uniqueBuf.intCols[1][uniqueKeys.length] = 999;
        uniqueBuf.rowCount = uniqueKeys.length + 1;

        com.duckdbj.exec.HashJoinTable htUnique = new com.duckdbj.exec.HashJoinTable(
                types, new int[]{0}, uniqueBuf, false);
        assertEquals(com.duckdbj.exec.HashJoinTable.Mode.INT_KEY, htUnique.mode);
        assertNotNull(htUnique.openIntTable, "Single-threaded INT_KEY table should use openIntTable");
        assertTrue(htUnique.uniqueIntKeys, "Table with unique non-null keys should set uniqueIntKeys=true");
        assertEquals(uniqueKeys.length, htUnique.validKeyCount);

        com.duckdbj.exec.ColumnarBuffer dupBuf = new com.duckdbj.exec.ColumnarBuffer(types, 16);
        int[] dupKeys = {0, -1, Integer.MIN_VALUE, Integer.MAX_VALUE, -1, Integer.MIN_VALUE, 0};
        for (int i = 0; i < dupKeys.length; i++) {
            dupBuf.intCols[0][i] = dupKeys[i];
            dupBuf.intCols[1][i] = i;
        }
        dupBuf.rowCount = dupKeys.length;
        com.duckdbj.exec.HashJoinTable htDup = new com.duckdbj.exec.HashJoinTable(
                types, new int[]{0}, dupBuf, false);
        assertEquals(com.duckdbj.exec.HashJoinTable.Mode.INT_KEY, htDup.mode);
        assertNotNull(htDup.openIntTable);
        assertFalse(htDup.uniqueIntKeys, "Duplicate keys must set uniqueIntKeys=false");

        // 2. End-to-end SQL parity against DuckDB C++ for unique, duplicate, NULL, and sentinel keys
        try (java.sql.Connection conn = java.sql.DriverManager.getConnection("jdbc:duckdb:");
             java.sql.Statement st = conn.createStatement();
             DuckDBJ db = new DuckDBJ(4)) {
            String[] ddls = {
                    "CREATE TABLE oi_unique (k INTEGER, v INTEGER)",
                    "CREATE TABLE oi_dup (k INTEGER, v INTEGER)",
                    "CREATE TABLE oi_probe (pk INTEGER, pv INTEGER)"
            };
            for (String d : ddls) { db.execute(d); st.execute(d); }

            // Unique build keys with extreme sentinel values + NULL (wide range avoids DIRECT_INT)
            String[] uVals = {
                    "(0, 10)", "(-1, 20)", "(" + Integer.MIN_VALUE + ", 30)", "(" + Integer.MAX_VALUE + ", 40)",
                    "(42, 50)", "(-42, 60)", "(NULL, 70)"
            };
            for (String v : uVals) {
                db.execute("INSERT INTO oi_unique VALUES " + v);
                st.execute("INSERT INTO oi_unique VALUES " + v);
            }

            // Duplicate build keys with extreme sentinel values + NULL
            String[] dVals = {
                    "(0, 1)", "(0, 2)", "(-1, 3)", "(-1, 4)",
                    "(" + Integer.MIN_VALUE + ", 5)", "(" + Integer.MIN_VALUE + ", 6)",
                    "(" + Integer.MAX_VALUE + ", 7)", "(NULL, 8)", "(NULL, 9)"
            };
            for (String v : dVals) {
                db.execute("INSERT INTO oi_dup VALUES " + v);
                st.execute("INSERT INTO oi_dup VALUES " + v);
            }

            // Probe rows covering all hits, misses, and NULLs (including exact 100% match sequence for probeIdentity)
            String[] pVals = {
                    "(0, 100)", "(-1, 200)", "(" + Integer.MIN_VALUE + ", 300)", "(" + Integer.MAX_VALUE + ", 400)",
                    "(42, 500)", "(-42, 600)", "(999, 700)", "(NULL, 800)", "(-1, 900)"
            };
            for (String v : pVals) {
                db.execute("INSERT INTO oi_probe VALUES " + v);
                st.execute("INSERT INTO oi_probe VALUES " + v);
            }

            String[] queries = {
                    "SELECT COUNT(*), SUM(v), SUM(pv) FROM oi_unique, oi_probe WHERE k = pk",
                    "SELECT k, v, pv FROM oi_unique, oi_probe WHERE k = pk ORDER BY k ASC, pv ASC",
                    "SELECT COUNT(*), SUM(v), SUM(pv) FROM oi_dup, oi_probe WHERE k = pk",
                    "SELECT k, v, pv FROM oi_dup, oi_probe WHERE k = pk ORDER BY k ASC, v ASC, pv ASC",
                    "SELECT COUNT(*), SUM(v), SUM(pv) FROM oi_unique, oi_probe WHERE k = pk AND pk IS NOT NULL AND pk <> 999"
            };
            for (String sql : queries) {
                var expected = DuckDbCrossCheckTest.runDuckDb(conn, sql);
                for (int t : new int[]{1, 4}) {
                    db.setThreads(t);
                    DuckDbCrossCheckTest.assertResultsMatch(sql + " [T=" + t + "]", expected, db.query(sql));
                }
            }
        }
    }
}






