package com.duckdbj;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.slt.SqlLogicTestRunner;
import com.duckdbj.storage.ColumnSchema;
import com.duckdbj.storage.Table;
import com.duckdbj.storage.TableSchema;
import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.Date;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.ResultSetMetaData;
import java.sql.Statement;
import java.sql.Types;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Differential SQL fuzzer validating DuckDBJ against real DuckDB C++ (duckdb_jdbc)
 * across 5 execution modes (1T scalar, 4T SIMD, Bloom off, .duckj cache=false, .duckj cache=true)
 * on edge-case schemas (empty, single-row, NULL-heavy, UTF-8, >4096 distinct strings, multi-RowGroup,
 * boundary ints/longs/dates, and >5,000 duplicate join fan-out).
 */
public class DuckDbDifferentialFuzzerTest {
    private static final double FLOAT_TOL = 1e-5;
    private static final String[] DICT_STRS = {
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta",
            "", "über", "日本語", "naïve", "foo_bar", "UPPER"
    };

    private record FuzzQuery(String tag, String sql, boolean ordered) {}

    @Test
    void testDifferentialFuzzerAgainstDuckDb() throws Exception {
        Path duckjFile = Files.createTempFile("duckdbj_fuzz_", ".duckj");
        try (DuckDBJ memDb = new DuckDBJ(4);
             Connection duckConn = DriverManager.getConnection("jdbc:duckdb:")) {

            loadDatasets(memDb, duckConn);
            memDb.saveToFile(duckjFile);

            try (DuckDBJ diskCold = DuckDBJ.open(duckjFile, 2, false);
                 DuckDBJ diskWarm = DuckDBJ.open(duckjFile, 4, true)) {
                diskCold.setSimdEnabled(true);
                diskWarm.setSimdEnabled(true);

                List<FuzzQuery> queries = generateQueries(new Random(20261228L));
                List<String> failures = new ArrayList<>();
                int passed = 0;

                for (int qi = 0; qi < queries.size(); qi++) {
                    FuzzQuery fq = queries.get(qi);
                    List<Object[]> expected = runDuckDb(duckConn, fq.sql());
                    boolean ok = true;

                    // Mode 1: 1T scalar
                    memDb.setThreads(1);
                    memDb.setSimdEnabled(false);
                    memDb.setBloomFilterEnabled(true);
                    ok &= checkMode(failures, "1T-scalar", qi, fq, expected, memDb);

                    // Mode 2: 4T SIMD
                    memDb.setThreads(4);
                    memDb.setSimdEnabled(true);
                    memDb.setBloomFilterEnabled(true);
                    ok &= checkMode(failures, "4T-SIMD", qi, fq, expected, memDb);

                    // Mode 3: 4T SIMD Bloom off
                    memDb.setThreads(4);
                    memDb.setSimdEnabled(true);
                    memDb.setBloomFilterEnabled(false);
                    ok &= checkMode(failures, "4T-noBloom", qi, fq, expected, memDb);

                    // Mode 4: .duckj cache=false
                    ok &= checkMode(failures, "disk-cold", qi, fq, expected, diskCold);

                    // Mode 5: .duckj cache=true
                    ok &= checkMode(failures, "disk-warm", qi, fq, expected, diskWarm);

                    if (ok) passed++;
                }
                if (!failures.isEmpty()) {
                    StringBuilder msg = new StringBuilder();
                    msg.append(failures.size()).append(" failure(s) across ").append(queries.size()).append(" queries:\n");
                    int show = Math.min(20, failures.size());
                    for (int i = 0; i < show; i++) msg.append("---\n").append(failures.get(i)).append('\n');
                    if (failures.size() > show) msg.append("... and ").append(failures.size() - show).append(" more\n");
                    throw new AssertionError(msg.toString());
                }
                assertEquals(queries.size(), passed);
                System.out.printf("FUZZER OK: %d queries x 5 DuckDBJ modes (%d total executions) matched DuckDB C++ 100%%%n",
                        passed, passed * 5);
            }
        } finally {
            Files.deleteIfExists(duckjFile);
        }
    }

    private static boolean checkMode(List<String> failures, String mode, int qi, FuzzQuery fq,
                                     List<Object[]> expected, DuckDBJ db) {
        try {
            verify(mode, qi, fq, expected, db.query(fq.sql()));
            return true;
        } catch (Throwable t) {
            failures.add(t.getMessage() != null ? t.getMessage() : t.toString());
            return false;
        }
    }

    private static void loadDatasets(DuckDBJ db, Connection conn) throws Exception {
        Random rng = new Random(1337L);

        // 1. empty_t (0 rows)
        createBoth(db, conn, "empty_t",
                "id INTEGER, v DOUBLE, s VARCHAR, d DATE, flag BOOLEAN, b BIGINT",
                List.of(
                        new ColumnSchema("id", DataType.INTEGER),
                        new ColumnSchema("v", DataType.DOUBLE),
                        new ColumnSchema("s", DataType.VARCHAR),
                        new ColumnSchema("d", DataType.DATE),
                        new ColumnSchema("flag", DataType.BOOLEAN),
                        new ColumnSchema("b", DataType.BIGINT)));

        // 2. single_t (1 row)
        createBoth(db, conn, "single_t",
                "id INTEGER, v DOUBLE, s VARCHAR, d DATE, flag BOOLEAN, b BIGINT",
                List.of(
                        new ColumnSchema("id", DataType.INTEGER),
                        new ColumnSchema("v", DataType.DOUBLE),
                        new ColumnSchema("s", DataType.VARCHAR),
                        new ColumnSchema("d", DataType.DATE),
                        new ColumnSchema("flag", DataType.BOOLEAN),
                        new ColumnSchema("b", DataType.BIGINT)));
        {
            Table.Appender app = db.catalog().require("single_t").appender();
            try (PreparedStatement ps = conn.prepareStatement("INSERT INTO single_t VALUES (?,?,?,?,?,?)")) {
                int ep = DateUtil.parseDate("1996-02-29");
                Object[] row = {42, -3.5, "solo", ep, true, 100_000_000_000L};
                appendBoth(app, ps, row, new DataType[]{DataType.INTEGER, DataType.DOUBLE, DataType.VARCHAR, DataType.DATE, DataType.BOOLEAN, DataType.BIGINT});
                ps.executeBatch();
            }
            app.commit();
        }

        // 3. edge_t (5,000 rows, ~15% NULLs, boundary values, UTF-8, >4096 distinct strings)
        DataType[] edgeTypes = {DataType.INTEGER, DataType.INTEGER, DataType.DOUBLE, DataType.BIGINT, DataType.VARCHAR, DataType.DATE, DataType.BOOLEAN, DataType.VARCHAR};
        createBoth(db, conn, "edge_t",
                "id INTEGER, grp INTEGER, v DOUBLE, b BIGINT, s VARCHAR, d DATE, flag BOOLEAN, k_str VARCHAR",
                List.of(
                        new ColumnSchema("id", DataType.INTEGER),
                        new ColumnSchema("grp", DataType.INTEGER),
                        new ColumnSchema("v", DataType.DOUBLE),
                        new ColumnSchema("b", DataType.BIGINT),
                        new ColumnSchema("s", DataType.VARCHAR),
                        new ColumnSchema("d", DataType.DATE),
                        new ColumnSchema("flag", DataType.BOOLEAN),
                        new ColumnSchema("k_str", DataType.VARCHAR)));
        {
            Table.Appender app = db.catalog().require("edge_t").appender();
            int[] boundaryInts = {0, -1, 1, Integer.MIN_VALUE / 2, Integer.MAX_VALUE / 2};
            long[] boundaryLongs = {0L, -1L, 1L, Long.MIN_VALUE / 4, Long.MAX_VALUE / 4};
            int[] boundaryDates = {
                    DateUtil.parseDate("1970-01-01"),
                    DateUtil.parseDate("1996-02-29"),
                    DateUtil.parseDate("1995-03-15"),
                    DateUtil.parseDate("2000-01-01"),
                    DateUtil.parseDate("2025-12-31")
            };
            try (Statement st = conn.createStatement()) {
                StringBuilder batch = new StringBuilder();
                int inBatch = 0;
                for (int i = 0; i < 5_000; i++) {
                    Integer id = rng.nextInt(100) < 12 ? null : (i < 5 ? boundaryInts[i] : rng.nextInt(200) - 50);
                    Integer grp = rng.nextInt(100) < 15 ? null : rng.nextInt(12);
                    Double v = rng.nextInt(100) < 15 ? null : (i == 0 ? -0.0 : (i == 1 ? 0.0 : Math.round((rng.nextDouble() * 200.0 - 100.0) * 100.0) / 100.0));
                    Long b = rng.nextInt(100) < 15 ? null : (i < 5 ? boundaryLongs[i] : (long) (rng.nextInt(1000) - 500));
                    String s = rng.nextInt(100) < 15 ? null
                            : (i < 4 ? DICT_STRS[6 + i] : ("s_" + i + (i % 97 == 0 ? "_über" : "")));
                    Integer d = rng.nextInt(100) < 15 ? null : boundaryDates[rng.nextInt(boundaryDates.length)];
                    Boolean flag = rng.nextInt(100) < 15 ? null : rng.nextBoolean();
                    String kStr = rng.nextInt(100) < 15 ? null : DICT_STRS[rng.nextInt(DICT_STRS.length)];
                    Object[] row = {id, grp, v, b, s, d, flag, kStr};
                    appendRowJ(app, row, edgeTypes);
                    inBatch = appendRowSql(st, "edge_t", batch, inBatch, row, edgeTypes, 1000);
                }
                flushSql(st, "edge_t", batch, inBatch);
            }
            app.commit();
        }

        // 4. dim_a (200 unique rows -> DIRECT_INT)
        DataType[] dimATypes = {DataType.INTEGER, DataType.INTEGER, DataType.DOUBLE, DataType.VARCHAR};
        createBoth(db, conn, "dim_a",
                "a_id INTEGER, a_grp INTEGER, a_val DOUBLE, a_str VARCHAR",
                List.of(
                        new ColumnSchema("a_id", DataType.INTEGER),
                        new ColumnSchema("a_grp", DataType.INTEGER),
                        new ColumnSchema("a_val", DataType.DOUBLE),
                        new ColumnSchema("a_str", DataType.VARCHAR)));
        {
            Table.Appender app = db.catalog().require("dim_a").appender();
            try (Statement st = conn.createStatement()) {
                StringBuilder batch = new StringBuilder();
                int inBatch = 0;
                for (int i = 1; i <= 200; i++) {
                    Integer aGrp = i % 11 == 0 ? null : i % 8;
                    Double aVal = i % 13 == 0 ? null : Math.round(rng.nextDouble() * 500.0 * 100.0) / 100.0;
                    String aStr = i % 9 == 0 ? null : DICT_STRS[i % DICT_STRS.length];
                    Object[] row = {i, aGrp, aVal, aStr};
                    appendRowJ(app, row, dimATypes);
                    inBatch = appendRowSql(st, "dim_a", batch, inBatch, row, dimATypes, 500);
                }
                flushSql(st, "dim_a", batch, inBatch);
            }
            app.commit();
        }

        // 5. dim_b (600 rows with duplicate & NULL keys -> INT_KEY / LONG_KEY / GENERAL)
        DataType[] dimBTypes = {DataType.INTEGER, DataType.INTEGER, DataType.BIGINT, DataType.VARCHAR, DataType.DOUBLE};
        createBoth(db, conn, "dim_b",
                "b_id INTEGER, b_grp INTEGER, b_bg BIGINT, b_str VARCHAR, b_val DOUBLE",
                List.of(
                        new ColumnSchema("b_id", DataType.INTEGER),
                        new ColumnSchema("b_grp", DataType.INTEGER),
                        new ColumnSchema("b_bg", DataType.BIGINT),
                        new ColumnSchema("b_str", DataType.VARCHAR),
                        new ColumnSchema("b_val", DataType.DOUBLE)));
        {
            Table.Appender app = db.catalog().require("dim_b").appender();
            try (Statement st = conn.createStatement()) {
                StringBuilder batch = new StringBuilder();
                int inBatch = 0;
                for (int i = 0; i < 600; i++) {
                    Integer bId = rng.nextInt(100) < 12 ? null : rng.nextInt(200);
                    Integer bGrp = rng.nextInt(100) < 12 ? null : rng.nextInt(8);
                    Long bBg = rng.nextInt(100) < 12 ? null : (long) rng.nextInt(150);
                    String bStr = rng.nextInt(100) < 12 ? null : DICT_STRS[rng.nextInt(DICT_STRS.length)];
                    Double bVal = rng.nextInt(100) < 12 ? null : Math.round(rng.nextDouble() * 300.0 * 100.0) / 100.0;
                    Object[] row = {bId, bGrp, bBg, bStr, bVal};
                    appendRowJ(app, row, dimBTypes);
                    inBatch = appendRowSql(st, "dim_b", batch, inBatch, row, dimBTypes, 500);
                }
                flushSql(st, "dim_b", batch, inBatch);
            }
            app.commit();
        }

        // 6. fact_t (130,000 rows spanning 2 RowGroups)
        DataType[] factTypes = {
                DataType.INTEGER, DataType.INTEGER, DataType.INTEGER, DataType.INTEGER,
                DataType.INTEGER, DataType.DOUBLE, DataType.DATE, DataType.VARCHAR,
                DataType.BOOLEAN, DataType.BIGINT
        };
        createBoth(db, conn, "fact_t",
                "f_id INTEGER, a_id INTEGER, b_id INTEGER, grp INTEGER, qty INTEGER, price DOUBLE, d DATE, tag VARCHAR, flag BOOLEAN, big_k BIGINT",
                List.of(
                        new ColumnSchema("f_id", DataType.INTEGER),
                        new ColumnSchema("a_id", DataType.INTEGER),
                        new ColumnSchema("b_id", DataType.INTEGER),
                        new ColumnSchema("grp", DataType.INTEGER),
                        new ColumnSchema("qty", DataType.INTEGER),
                        new ColumnSchema("price", DataType.DOUBLE),
                        new ColumnSchema("d", DataType.DATE),
                        new ColumnSchema("tag", DataType.VARCHAR),
                        new ColumnSchema("flag", DataType.BOOLEAN),
                        new ColumnSchema("big_k", DataType.BIGINT)));
        {
            Table.Appender app = db.catalog().require("fact_t").appender();
            int baseDate = DateUtil.parseDate("1995-01-01");
            try (Statement st = conn.createStatement()) {
                StringBuilder batch = new StringBuilder(131072);
                int inBatch = 0;
                for (int i = 0; i < 130_000; i++) {
                    Integer aId = rng.nextInt(100) < 10 ? null : 1 + rng.nextInt(220); // some miss dim_a
                    Integer bId = rng.nextInt(100) < 10 ? null : rng.nextInt(220);
                    Integer grp = rng.nextInt(100) < 10 ? null : rng.nextInt(50);
                    Integer qty = rng.nextInt(100) < 10 ? null : rng.nextInt(60) - 5;
                    Double price = rng.nextInt(100) < 10 ? null : Math.round((rng.nextDouble() * 100.0) * 100.0) / 100.0;
                    Integer d = baseDate + rng.nextInt(1000);
                    String tag = rng.nextInt(100) < 10 ? null : DICT_STRS[rng.nextInt(DICT_STRS.length)];
                    Boolean flag = rng.nextInt(100) < 10 ? null : rng.nextBoolean();
                    Long bigK = rng.nextInt(100) < 10 ? null : (long) rng.nextInt(180);
                    Object[] row = {i, aId, bId, grp, qty, price, d, tag, flag, bigK};
                    appendRowJ(app, row, factTypes);
                    inBatch = appendRowSql(st, "fact_t", batch, inBatch, row, factTypes, 2000);
                }
                flushSql(st, "fact_t", batch, inBatch);
            }
            app.commit();
        }

        // 7. Duplicate fan-out tables (>5,000 matching rows per probe row -> verifies flushBatch mid-chunk flush)
        DataType[] twoInt = {DataType.INTEGER, DataType.INTEGER};
        createBoth(db, conn, "fan_l", "k INTEGER, v INTEGER",
                List.of(new ColumnSchema("k", DataType.INTEGER), new ColumnSchema("v", DataType.INTEGER)));
        createBoth(db, conn, "fan_r", "k INTEGER, w INTEGER",
                List.of(new ColumnSchema("k", DataType.INTEGER), new ColumnSchema("w", DataType.INTEGER)));
        {
            Table.Appender al = db.catalog().require("fan_l").appender();
            try (Statement st = conn.createStatement()) {
                StringBuilder batch = new StringBuilder();
                int inBatch = 0;
                for (Object[] row : new Object[][]{{1, 10}, {2, 20}, {null, 30}}) {
                    appendRowJ(al, row, twoInt);
                    inBatch = appendRowSql(st, "fan_l", batch, inBatch, row, twoInt, 100);
                }
                flushSql(st, "fan_l", batch, inBatch);
            }
            al.commit();

            Table.Appender ar = db.catalog().require("fan_r").appender();
            try (Statement st = conn.createStatement()) {
                StringBuilder batch = new StringBuilder(65536);
                int inBatch = 0;
                for (int i = 0; i < 5_500; i++) {
                    Object[] row = {1, i};
                    appendRowJ(ar, row, twoInt);
                    inBatch = appendRowSql(st, "fan_r", batch, inBatch, row, twoInt, 2000);
                }
                for (Object[] row : new Object[][]{{null, -1}, {99, -2}}) {
                    appendRowJ(ar, row, twoInt);
                    inBatch = appendRowSql(st, "fan_r", batch, inBatch, row, twoInt, 2000);
                }
                flushSql(st, "fan_r", batch, inBatch);
            }
            ar.commit();
        }
    }

    private static void appendRowJ(Table.Appender app, Object[] row, DataType[] types) {
        app.beginRow();
        for (int c = 0; c < types.length; c++) app.appendObject(c, row[c]);
        app.endRow();
    }

    private static int appendRowSql(Statement st, String table, StringBuilder batch, int inBatch,
                                    Object[] row, DataType[] types, int maxBatch) throws Exception {
        if (inBatch > 0) batch.append(',');
        batch.append('(');
        for (int c = 0; c < types.length; c++) {
            if (c > 0) batch.append(',');
            Object v = row[c];
            if (v == null) {
                batch.append("NULL");
            } else {
                switch (types[c]) {
                    case INTEGER, BIGINT -> batch.append(v);
                    case DOUBLE -> {
                        double d = (Double) v;
                        batch.append(d == 0.0 ? "0.0" : d);
                    }
                    case BOOLEAN -> batch.append((Boolean) v ? "true" : "false");
                    case DATE -> batch.append("DATE '").append(DateUtil.formatDate((Integer) v)).append('\'');
                    case VARCHAR -> batch.append('\'').append(((String) v).replace("'", "''")).append('\'');
                }
            }
        }
        batch.append(')');
        inBatch++;
        if (inBatch >= maxBatch) {
            flushSql(st, table, batch, inBatch);
            return 0;
        }
        return inBatch;
    }

    private static void flushSql(Statement st, String table, StringBuilder batch, int inBatch) throws Exception {
        if (inBatch == 0) return;
        st.execute("INSERT INTO " + table + " VALUES " + batch);
        batch.setLength(0);
    }

    private static void createBoth(DuckDBJ db, Connection conn, String name, String sqlCols, List<ColumnSchema> cols) throws Exception {
        db.catalog().register(new Table(name, new TableSchema(cols)));
        try (Statement st = conn.createStatement()) {
            st.execute("CREATE TABLE " + name + " (" + sqlCols + ")");
        }
    }

    private static void appendBoth(Table.Appender app, PreparedStatement ps, Object[] row, DataType[] types) throws Exception {
        app.beginRow();
        for (int c = 0; c < types.length; c++) {
            Object v = row[c];
            app.appendObject(c, v);
            if (v == null) {
                ps.setNull(c + 1, switch (types[c]) {
                    case INTEGER -> Types.INTEGER;
                    case BIGINT -> Types.BIGINT;
                    case DOUBLE -> Types.DOUBLE;
                    case BOOLEAN -> Types.BOOLEAN;
                    case DATE -> Types.DATE;
                    case VARCHAR -> Types.VARCHAR;
                });
            } else {
                switch (types[c]) {
                    case INTEGER -> ps.setInt(c + 1, (Integer) v);
                    case BIGINT -> ps.setLong(c + 1, (Long) v);
                    case DOUBLE -> ps.setDouble(c + 1, (Double) v);
                    case BOOLEAN -> ps.setBoolean(c + 1, (Boolean) v);
                    case DATE -> ps.setDate(c + 1, Date.valueOf(DateUtil.formatDate((Integer) v)));
                    case VARCHAR -> ps.setString(c + 1, (String) v);
                }
            }
        }
        app.endRow();
        ps.addBatch();
    }

    private static List<FuzzQuery> generateQueries(Random rng) {
        List<FuzzQuery> q = new ArrayList<>();

        // Dedicated fan-out duplicate join (>5000 matches)
        q.add(new FuzzQuery("fanout", "SELECT COUNT(*), SUM(fan_r.w), MIN(fan_r.w), MAX(fan_r.w) FROM fan_l INNER JOIN fan_r ON fan_l.k = fan_r.k", false));
        q.add(new FuzzQuery("fanout-rev", "SELECT fan_l.k, COUNT(*), SUM(fan_l.v) FROM fan_r INNER JOIN fan_l ON fan_r.k = fan_l.k GROUP BY fan_l.k", false));

        // Group 1: 40 single-table filter + projection + ORDER BY + LIMIT/OFFSET + DISTINCT queries
        String[] singleTables = {"empty_t", "single_t", "edge_t", "fact_t"};
        for (int i = 0; i < 40; i++) {
            String tbl = singleTables[i % singleTables.length];
            String where = randomPredicate(rng, tbl);
            String nullOrder = rng.nextBoolean() ? "NULLS FIRST" : "NULLS LAST";
            String dir = rng.nextBoolean() ? "ASC" : "DESC";
            String lim = "LIMIT " + (rng.nextInt(15) + (i % 7 == 0 ? 0 : 1)) + " OFFSET " + rng.nextInt(5);
            String sql = switch (tbl) {
                case "empty_t", "single_t" -> switch (i % 4) {
                    case 0 -> "SELECT id, COALESCE(v, -9.5), CASE WHEN flag THEN 'T' ELSE 'F' END FROM " + tbl + " WHERE " + where + " ORDER BY id " + dir + " " + nullOrder + " " + lim;
                    case 1 -> "SELECT DISTINCT s, flag FROM " + tbl + " WHERE " + where;
                    case 2 -> "SELECT id, EXTRACT(YEAR FROM d), b + 1 FROM " + tbl + " WHERE " + where;
                    default -> "SELECT COUNT(*), COUNT(v), COUNT(1), COUNT(NULL), SUM(v), AVG(v), MIN(s), MAX(s), MIN(flag), MAX(flag) FROM " + tbl + " WHERE " + where;
                };
                case "edge_t" -> switch (i % 5) {
                    case 0 -> "SELECT id, grp, COALESCE(v, -1.0), k_str FROM edge_t WHERE " + where + " ORDER BY v " + dir + " " + nullOrder + ", id ASC " + nullOrder + ", grp ASC NULLS FIRST, k_str ASC NULLS FIRST " + lim;
                    case 1 -> "SELECT DISTINCT grp, flag FROM edge_t WHERE " + where;
                    case 2 -> "SELECT id, s, EXTRACT(MONTH FROM d) FROM edge_t WHERE " + where + " ORDER BY s " + dir + " " + nullOrder + ", id ASC NULLS FIRST " + lim;
                    case 3 -> "SELECT id, CASE WHEN v > 0 THEN 'pos' WHEN v < 0 THEN 'neg' ELSE 'other' END, COALESCE(k_str, 'none') FROM edge_t WHERE " + where + " ORDER BY id " + nullOrder + ", k_str ASC NULLS FIRST, v ASC NULLS FIRST " + lim;
                    default -> "SELECT DISTINCT k_str, d FROM edge_t WHERE " + where;
                };
                default -> switch (i % 4) {
                    case 0 -> "SELECT f_id, grp, qty, price FROM fact_t WHERE " + where + " ORDER BY price " + dir + " " + nullOrder + ", f_id ASC " + lim;
                    case 1 -> "SELECT DISTINCT grp, tag FROM fact_t WHERE " + where;
                    case 2 -> "SELECT f_id, COALESCE(qty, -99), COALESCE(tag, 'nil') FROM fact_t WHERE " + where + " ORDER BY f_id DESC " + lim;
                    default -> "SELECT f_id, EXTRACT(YEAR FROM d), EXTRACT(DAY FROM d) FROM fact_t WHERE " + where + " ORDER BY f_id ASC " + lim;
                };
            };
            q.add(new FuzzQuery("G1-filter-" + i, sql, false));
        }

        // Group 2: 50 aggregation queries (0/1/2/3 keys, HAVING, exprs over aggs, hidden ORDER BY, LIMIT/OFFSET)
        String[] factKeys = {"grp", "tag", "flag", "d", "big_k", "qty"};
        String[] edgeKeys = {"grp", "k_str", "flag", "d", "b", "s"};
        for (int i = 0; i < 50; i++) {
            boolean useEdge = (i % 3 == 0);
            String tbl = useEdge ? "edge_t" : "fact_t";
            String[] keys = useEdge ? edgeKeys : factKeys;
            int numKeys = i % 4; // 0, 1, 2, 3
            StringBuilder gcols = new StringBuilder();
            StringBuilder gsel = new StringBuilder();
            List<String> chosen = new ArrayList<>();
            for (int k = 0; k < numKeys; k++) {
                String kc = keys[rng.nextInt(keys.length)];
                if (chosen.contains(kc)) continue;
                chosen.add(kc);
                if (gcols.length() > 0) gcols.append(", ");
                gcols.append(kc);
                gsel.append(kc).append(", ");
            }
            String numCol = useEdge ? "v" : "price";
            String intCol = useEdge ? "id" : "qty";
            String strCol = useEdge ? "k_str" : "tag";
            String aggList = switch (i % 5) {
                case 0 -> "COUNT(*), COUNT(" + intCol + "), SUM(" + intCol + "), AVG(" + numCol + ")";
                case 1 -> "COUNT(*), SUM(" + numCol + "), MIN(" + numCol + "), MAX(" + numCol + ")";
                case 2 -> "COUNT(1), COUNT(NULL), MIN(" + strCol + "), MAX(" + strCol + ")";
                case 3 -> "COUNT(*), SUM(" + intCol + ") + 5, CASE WHEN COUNT(" + intCol + ") = 0 THEN 0 ELSE 1 END";
                default -> "COUNT(*), MIN(flag), MAX(flag), SUM(" + numCol + ")";
            };
            String where = randomPredicate(rng, tbl);
            String having = (numKeys > 0 && rng.nextBoolean())
                    ? " HAVING COUNT(*) >= " + (1 + rng.nextInt(5)) + (rng.nextBoolean() ? " AND SUM(" + numCol + ") IS NOT NULL" : "")
                    : "";
            String orderLim = "";
            if (numKeys > 0 && rng.nextInt(3) == 0) {
                StringBuilder tb = new StringBuilder();
                for (String c : chosen) tb.append(", ").append(c).append(" ASC NULLS FIRST");
                orderLim = " ORDER BY COUNT(*) DESC" + tb + " LIMIT 10";
            }
            String sql = "SELECT " + gsel + aggList + " FROM " + tbl + " WHERE " + where
                    + (numKeys > 0 ? " GROUP BY " + gcols : "") + having + orderLim;
            q.add(new FuzzQuery("G2-agg-" + i, sql, false));
        }

        // Group 3: 45 join queries (DIRECT_INT, INT_KEY, LONG_KEY, packed 2-int, string GENERAL, non-equi, self-join, 3-way, empty)
        for (int i = 0; i < 45; i++) {
            String sql = switch (i % 9) {
                // DIRECT_INT: dim_a ⋈ fact_t
                case 0 -> "SELECT dim_a.a_grp, COUNT(*), SUM(fact_t.price), AVG(dim_a.a_val) FROM dim_a INNER JOIN fact_t ON dim_a.a_id = fact_t.a_id WHERE " + randomPredicate(rng, "fact_t") + " GROUP BY dim_a.a_grp";
                // Duplicate INT_KEY: dim_b ⋈ fact_t
                case 1 -> "SELECT dim_b.b_grp, COUNT(*), SUM(fact_t.qty), MIN(dim_b.b_val) FROM dim_b INNER JOIN fact_t ON dim_b.b_id = fact_t.b_id WHERE " + randomPredicate(rng, "fact_t") + " GROUP BY dim_b.b_grp";
                // LONG_KEY: dim_b.b_bg = fact_t.big_k
                case 2 -> "SELECT dim_b.b_grp, COUNT(*), SUM(dim_b.b_val) FROM dim_b INNER JOIN fact_t ON dim_b.b_bg = fact_t.big_k WHERE dim_b.b_val > " + rng.nextInt(150) + " GROUP BY dim_b.b_grp";
                // 2-key packed int: dim_b(b_id, b_grp) ⋈ fact_t(b_id, grp)
                case 3 -> "SELECT COUNT(*), SUM(fact_t.price), MAX(dim_b.b_val) FROM dim_b INNER JOIN fact_t ON dim_b.b_id = fact_t.b_id AND dim_b.b_grp = fact_t.grp";
                // String GENERAL join
                case 4 -> "SELECT dim_a.a_str, COUNT(*), SUM(edge_t.v) FROM dim_a INNER JOIN edge_t ON dim_a.a_str = edge_t.k_str GROUP BY dim_a.a_str";
                // Non-equi residual on join
                case 5 -> "SELECT COUNT(*), SUM(dim_a.a_val), SUM(dim_b.b_val) FROM dim_a INNER JOIN dim_b ON dim_a.a_id = dim_b.b_id AND dim_a.a_val > dim_b.b_val";
                // 3-way join: dim_a ⋈ fact_t ⋈ dim_b
                case 6 -> "SELECT dim_a.a_grp, dim_b.b_grp, COUNT(*), SUM(fact_t.price) FROM dim_a, fact_t, dim_b WHERE dim_a.a_id = fact_t.a_id AND fact_t.b_id = dim_b.b_id AND fact_t.qty > " + (10 + rng.nextInt(30)) + " GROUP BY dim_a.a_grp, dim_b.b_grp";
                // Self-join with NULL keys
                case 7 -> "SELECT a1.a_grp, COUNT(*), SUM(a2.a_val) FROM dim_a a1 INNER JOIN dim_a a2 ON a1.a_grp = a2.a_grp WHERE a1.a_id <= 50 GROUP BY a1.a_grp";
                // Join against empty_t
                default -> "SELECT COUNT(*), SUM(fact_t.price) FROM fact_t INNER JOIN empty_t ON fact_t.a_id = empty_t.id";
            };
            q.add(new FuzzQuery("G3-join-" + i, sql, false));
        }

        // Group 4: 25 edge_t stress queries (UTF-8, NULLs, boundary ints/longs/dates, DISTINCT, ORDER BY ties)
        String[] utf8Pats = {"'%über%'", "'%日本語%'", "'s_1%'", "'%a%'", "''"};
        for (int i = 0; i < 25; i++) {
            String pat = utf8Pats[i % utf8Pats.length];
            String nullOrd = rng.nextBoolean() ? "NULLS FIRST" : "NULLS LAST";
            String dir = rng.nextBoolean() ? "ASC" : "DESC";
            String sql = switch (i % 5) {
                case 0 -> "SELECT COUNT(*), MIN(s), MAX(s) FROM edge_t WHERE s LIKE " + pat + " OR s IS NULL";
                case 1 -> "SELECT id, b, d, s FROM edge_t WHERE s NOT LIKE " + pat + " ORDER BY b " + dir + " " + nullOrd + ", d " + dir + " " + nullOrd + ", s ASC NULLS FIRST, id ASC NULLS FIRST LIMIT 12 OFFSET " + rng.nextInt(5);
                case 2 -> "SELECT k_str, COUNT(*), MIN(b), MAX(b), MIN(d), MAX(d) FROM edge_t GROUP BY k_str ORDER BY k_str " + nullOrd;
                case 3 -> "SELECT DISTINCT id, grp, flag FROM edge_t WHERE id IN (0, -1, 1, NULL, " + (rng.nextInt(50) - 10) + ")";
                default -> "SELECT grp, COUNT(*) FROM edge_t WHERE id NOT IN (1, 2, 3" + (i % 2 == 0 ? ", NULL" : "") + ") GROUP BY grp";
            };
            q.add(new FuzzQuery("G4-edge-" + i, sql, false));
        }

        return q;
    }

    private static String randomPredicate(Random rng, String tbl) {
        return switch (tbl) {
            case "empty_t", "single_t" -> switch (rng.nextInt(6)) {
                case 0 -> "id > 0";
                case 1 -> "v IS NOT NULL OR flag = true";
                case 2 -> "s LIKE '%o%'";
                case 3 -> "id IN (42, NULL, 99)";
                case 4 -> "id NOT IN (1, 2, 3)";
                default -> "1 = 1";
            };
            case "edge_t" -> switch (rng.nextInt(8)) {
                case 0 -> "grp BETWEEN " + rng.nextInt(5) + " AND " + (5 + rng.nextInt(7));
                case 1 -> "NOT (flag AND v > 0)";
                case 2 -> "k_str IN ('alpha', 'über', '', NULL)";
                case 3 -> "k_str NOT IN ('alpha', 'beta')";
                case 4 -> "s LIKE 's_1%' OR k_str = '日本語'";
                case 5 -> "v IS NULL OR (v >= -20.0 AND 50.0 >= v)";
                case 6 -> "d >= DATE '1996-02-29' AND b <= 200";
                default -> "grp IS NOT NULL OR flag IS NULL";
            };
            default -> switch (rng.nextInt(8)) {
                case 0 -> "qty BETWEEN " + rng.nextInt(15) + " AND " + (20 + rng.nextInt(30));
                case 1 -> "qty NOT BETWEEN 10 AND 30";
                case 2 -> "price > " + rng.nextInt(60) + " OR tag = 'über'";
                case 3 -> "NOT (flag OR qty < 0)";
                case 4 -> "tag IN ('alpha', 'beta', '', '日本語')";
                case 5 -> "tag NOT IN ('gamma', 'delta', NULL)";
                case 6 -> "10 <= qty AND d < DATE '1997-01-01'";
                default -> "qty IS NOT NULL AND price IS NOT NULL";
            };
        };
    }

    private static List<Object[]> runDuckDb(Connection conn, String sql) throws Exception {
        List<Object[]> rows = new ArrayList<>();
        try (Statement st = conn.createStatement();
             ResultSet rs = st.executeQuery(sql)) {
            ResultSetMetaData md = rs.getMetaData();
            int cols = md.getColumnCount();
            while (rs.next()) {
                Object[] row = new Object[cols];
                for (int c = 0; c < cols; c++) row[c] = rs.getObject(c + 1);
                rows.add(row);
            }
        }
        return rows;
    }

    private static void verify(String mode, int qi, FuzzQuery fq, List<Object[]> expected, QueryResult qr) {
        List<Object[]> actual = qr.toRows();
        if (actual.size() != expected.size()) {
            throw new AssertionError("[" + mode + "] #" + qi + " (" + fq.tag() + ") row count mismatch: expected "
                    + expected.size() + ", got " + actual.size() + "\nSQL: " + fq.sql()
                    + "\nExp sample: " + sample(expected) + "\nAct sample: " + sample(actual));
        }
        if (expected.isEmpty()) return;
        int cols = expected.get(0).length;
        if (actual.get(0).length != cols) {
            throw new AssertionError("[" + mode + "] #" + qi + " (" + fq.tag() + ") col count mismatch: expected "
                    + cols + ", got " + actual.get(0).length + "\nSQL: " + fq.sql());
        }

        List<String[]> expFmt = fmtRows(expected);
        List<String[]> actFmt = fmtRows(actual);
        if (!fq.ordered()) {
            Comparator<String[]> cmp = (a, b) -> {
                for (int c = 0; c < a.length; c++) {
                    int k = a[c].compareTo(b[c]);
                    if (k != 0) return k;
                }
                return 0;
            };
            expFmt.sort(cmp);
            actFmt.sort(cmp);
        }

        for (int r = 0; r < expFmt.size(); r++) {
            for (int c = 0; c < cols; c++) {
                if (!cellsMatch(expFmt.get(r)[c], actFmt.get(r)[c])) {
                    throw new AssertionError("[" + mode + "] #" + qi + " (" + fq.tag() + ") mismatch at row " + r
                            + " col " + c + " exp=[" + expFmt.get(r)[c] + "] act=[" + actFmt.get(r)[c] + "]"
                            + "\nSQL: " + fq.sql()
                            + "\nExp sample: " + sampleStr(expFmt) + "\nAct sample: " + sampleStr(actFmt));
                }
            }
        }
    }

    private static List<String[]> fmtRows(List<Object[]> rows) {
        List<String[]> out = new ArrayList<>(rows.size());
        for (Object[] row : rows) {
            String[] s = new String[row.length];
            for (int c = 0; c < row.length; c++) {
                String raw = SqlLogicTestRunner.formatCell(row[c]);
                // Canonicalize numeric strings so sorting aligns e.g. 12 and 12.0
                if (row[c] instanceof Double d) {
                    s[c] = String.format(Locale.ROOT, "%.5f", d == 0.0 ? 0.0 : d);
                } else if (row[c] instanceof Float f) {
                    s[c] = String.format(Locale.ROOT, "%.5f", f == 0.0f ? 0.0f : f);
                } else if (row[c] instanceof java.math.BigDecimal bd) {
                    s[c] = String.format(Locale.ROOT, "%.5f", bd.doubleValue() == 0.0 ? 0.0 : bd.doubleValue());
                } else {
                    s[c] = raw;
                }
            }
            out.add(s);
        }
        return out;
    }

    private static boolean cellsMatch(String exp, String act) {
        if (exp.equals("NULL") || act.equals("NULL")) return exp.equals(act);
        if (exp.equals(act)) return true;
        try {
            double e = Double.parseDouble(exp);
            double a = Double.parseDouble(act);
            if (Double.isNaN(e) && Double.isNaN(a)) return true;
            if (e == a) return true;
            double diff = Math.abs(e - a);
            double scale = Math.max(Math.abs(e), Math.abs(a));
            return diff <= Math.max(FLOAT_TOL, FLOAT_TOL * scale);
        } catch (NumberFormatException ignored) {
            return false;
        }
    }

    private static String sample(List<Object[]> rows) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(5, rows.size()); i++) {
            sb.append(Arrays.toString(rows.get(i))).append(" ");
        }
        return sb.toString();
    }

    private static String sampleStr(List<String[]> rows) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(5, rows.size()); i++) {
            sb.append(Arrays.toString(rows.get(i))).append(" ");
        }
        return sb.toString();
    }
}
