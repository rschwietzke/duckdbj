package com.duckdbj;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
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

        // 6. FLAT_STRING (> 4096 distinct values)
        var flb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.VARCHAR, n);
        for (int i = 0; i < n; i++) flb.appendString("unique_val_" + i);
        var flatSeg = flb.build();
        assertFalse(flatSeg.isDictionaryEncoded);
        enc = com.duckdbj.storage.disk.ColumnCodec.encode(flatSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_FLAT_STRING, enc.tag());
        dec = com.duckdbj.storage.disk.ColumnCodec.decode(flatSeg.type, n, flatSeg.zoneMap, enc.tag(), enc.bytes());
        assertArrayEquals(flatSeg.stringLengths, dec.stringLengths);
        assertArrayEquals(flatSeg.stringOffsets, dec.stringOffsets);
        assertArrayEquals(flatSeg.stringBytes, dec.stringBytes);

        // 7. RAW with nulls
        var nb = new com.duckdbj.storage.ColumnSegment.Builder(com.duckdbj.types.DataType.INTEGER, 100);
        for (int i = 0; i < 100; i++) {
            if (i % 7 == 0) nb.appendNull();
            else nb.appendInt(i * 3);
        }
        var nullSeg = nb.build();
        enc = com.duckdbj.storage.disk.ColumnCodec.encode(nullSeg);
        assertEquals(com.duckdbj.storage.disk.ColumnCodec.TAG_RAW, enc.tag());
        dec = com.duckdbj.storage.disk.ColumnCodec.decode(nullSeg.type, 100, nullSeg.zoneMap, enc.tag(), enc.bytes());
        assertNotNull(dec.nullBits);
        assertArrayEquals(nullSeg.nullBits, dec.nullBits);
        assertArrayEquals(nullSeg.intData, dec.intData);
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
}
