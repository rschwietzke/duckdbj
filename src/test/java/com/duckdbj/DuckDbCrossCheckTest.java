package com.duckdbj;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.bench.TpchDataGenerator;
import com.duckdbj.bench.TpchQueries;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies exact query result parity between DuckDBJ and real DuckDB (duckdb_jdbc)
 * across M1-M6 and TPC-H Q1, Q6, Q3, Q5, Q9 at SF 0.05 in {1T, 4T} x {scalar, SIMD}.
 */
class DuckDbCrossCheckTest {
    private static DuckDBJ duckdbj;
    private static Connection duckdbConn;

    @BeforeAll
    static void setup(@TempDir Path tempDir) throws Exception {
        TpchDataGenerator.generate(tempDir, 0.05);

        duckdbj = new DuckDBJ(4);
        duckdbConn = DriverManager.getConnection("jdbc:duckdb:");
        try (Statement st = duckdbConn.createStatement()) {
            for (TpchDataGenerator.TableSpec ts : TpchDataGenerator.TABLES) {
                Path file = tempDir.resolve(ts.fileName());
                duckdbj.execute(ts.ddl());
                duckdbj.loadCsv(ts.name(), file, '|', false);

                st.execute(ts.ddl());
                st.execute("COPY " + ts.name() + " FROM '" + file.toAbsolutePath() + "' (DELIMITER '|', HEADER false)");
            }
        }
    }

    @AfterAll
    static void teardown() throws Exception {
        if (duckdbConn != null) duckdbConn.close();
        if (duckdbj != null) duckdbj.close();
    }

    @Test
    void crossCheckAllQueriesAgainstRealDuckDb() throws Exception {
        int[][] configs = {{1, 0}, {1, 1}, {4, 0}, {4, 1}}; // {threads, simd}

        for (TpchQueries.NamedQuery nq : TpchQueries.ALL_BENCHMARKS) {
            List<Object[]> expected = runDuckDb(duckdbConn, nq.sql());
            for (int[] cfg : configs) {
                duckdbj.setThreads(cfg[0]);
                duckdbj.setSimdEnabled(cfg[1] == 1);
                QueryResult actual = duckdbj.query(nq.sql());
                assertResultsMatch(nq.name() + " [T=" + cfg[0] + ", SIMD=" + (cfg[1] == 1) + "]", expected, actual);
            }
        }
    }

    public static List<Object[]> runDuckDb(Connection conn, String sql) throws Exception {
        List<Object[]> rows = new ArrayList<>();
        try (Statement st = conn.createStatement(); ResultSet rs = st.executeQuery(sql)) {
            int cols = rs.getMetaData().getColumnCount();
            while (rs.next()) {
                Object[] row = new Object[cols];
                for (int c = 1; c <= cols; c++) {
                    row[c - 1] = rs.getObject(c);
                }
                rows.add(row);
            }
        }
        return rows;
    }

    public static void assertResultsMatch(String label, List<Object[]> expected, QueryResult actual) {
        assertEquals(expected.size(), actual.rowCount(),
                label + ": row count mismatch. Expected " + expected.size() + " got " + actual.rowCount());
        if (expected.isEmpty()) return;
        int cols = expected.get(0).length;
        assertEquals(cols, actual.columnCount(), label + ": column count mismatch");

        for (int r = 0; r < expected.size(); r++) {
            Object[] er = expected.get(r);
            for (int c = 0; c < cols; c++) {
                Object ev = er[c];
                Object av = actual.getValue(r, c);
                if (ev == null || av == null) {
                    assertEquals(ev, av, label + " row=" + r + " col=" + c + " null mismatch");
                    continue;
                }
                if (ev instanceof Number en && av instanceof Number an) {
                    if (ev instanceof Double || ev instanceof Float || av instanceof Double || av instanceof Float) {
                        double ed = en.doubleValue();
                        double ad = an.doubleValue();
                        double tol = Math.max(1e-6, Math.abs(ed) * 1e-6);
                        assertEquals(ed, ad, tol, label + " row=" + r + " col=" + c + " double mismatch: expected " + ed + " got " + ad);
                    } else {
                        assertEquals(en.longValue(), an.longValue(),
                                label + " row=" + r + " col=" + c + " integer mismatch: expected " + en + " got " + an);
                    }
                } else {
                    assertEquals(ev.toString(), av.toString(),
                            label + " row=" + r + " col=" + c + " value mismatch");
                }
            }
        }
    }
}
