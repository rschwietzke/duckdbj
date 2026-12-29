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
}


