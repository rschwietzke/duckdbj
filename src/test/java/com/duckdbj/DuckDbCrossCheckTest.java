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

    @Test
    @org.junit.jupiter.api.Timeout(value = 15, unit = java.util.concurrent.TimeUnit.SECONDS)
    void crossCheckExtendedTpchQueriesAgainstRealDuckDb() throws Exception {
        String q7 = """
                SELECT supp_nation, cust_nation, l_year, SUM(volume) AS revenue
                FROM (
                    SELECT
                        n1.n_name AS supp_nation,
                        n2.n_name AS cust_nation,
                        EXTRACT(YEAR FROM l_shipdate) AS l_year,
                        l_extendedprice * (1 - l_discount) AS volume
                    FROM supplier, lineitem, orders, customer, nation n1, nation n2
                    WHERE s_suppkey = l_suppkey
                      AND o_orderkey = l_orderkey
                      AND c_custkey = o_custkey
                      AND s_nationkey = n1.n_nationkey
                      AND c_nationkey = n2.n_nationkey
                      AND ((n1.n_name = 'FRANCE' AND n2.n_name = 'GERMANY')
                           OR (n1.n_name = 'GERMANY' AND n2.n_name = 'FRANCE'))
                      AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
                ) AS shipping
                GROUP BY supp_nation, cust_nation, l_year
                ORDER BY supp_nation, cust_nation, l_year
                """;
        String q10 = """
                SELECT
                    c_custkey,
                    c_name,
                    SUM(l_extendedprice * (1 - l_discount)) AS revenue,
                    c_acctbal,
                    n_name,
                    c_address,
                    c_phone,
                    c_comment
                FROM customer, orders, lineitem, nation
                WHERE c_custkey = o_custkey
                  AND l_orderkey = o_orderkey
                  AND o_orderdate >= DATE '1993-10-01'
                  AND o_orderdate < DATE '1994-01-01'
                  AND l_returnflag = 'R'
                  AND c_nationkey = n_nationkey
                GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment
                ORDER BY revenue DESC
                LIMIT 20
                """;
        String q12 = """
                SELECT
                    l_shipmode,
                    SUM(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count,
                    SUM(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count
                FROM orders, lineitem
                WHERE o_orderkey = l_orderkey
                  AND l_shipmode IN ('MAIL', 'SHIP')
                  AND l_commitdate < l_receiptdate
                  AND l_shipdate < l_commitdate
                  AND l_receiptdate >= DATE '1994-01-01'
                  AND l_receiptdate < DATE '1995-01-01'
                GROUP BY l_shipmode
                ORDER BY l_shipmode
                """;
        String q14 = """
                SELECT
                    100.00 * SUM(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END)
                        / SUM(l_extendedprice * (1 - l_discount)) AS promo_revenue
                FROM lineitem, part
                WHERE l_partkey = p_partkey
                  AND l_shipdate >= DATE '1995-09-01'
                  AND l_shipdate < DATE '1995-10-01'
                """;
        String q19 = """
                SELECT SUM(l_extendedprice * (1 - l_discount)) AS revenue
                FROM lineitem, part
                WHERE (
                    p_partkey = l_partkey
                    AND p_brand = 'Brand#12'
                    AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
                    AND l_quantity >= 1 AND l_quantity <= 11
                    AND p_size BETWEEN 1 AND 5
                    AND l_shipmode IN ('AIR', 'AIR REG')
                    AND l_shipinstruct = 'DELIVER IN PERSON'
                ) OR (
                    p_partkey = l_partkey
                    AND p_brand = 'Brand#23'
                    AND p_container IN ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
                    AND l_quantity >= 10 AND l_quantity <= 20
                    AND p_size BETWEEN 1 AND 10
                    AND l_shipmode IN ('AIR', 'AIR REG')
                    AND l_shipinstruct = 'DELIVER IN PERSON'
                ) OR (
                    p_partkey = l_partkey
                    AND p_brand = 'Brand#34'
                    AND p_container IN ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
                    AND l_quantity >= 20 AND l_quantity <= 30
                    AND p_size BETWEEN 1 AND 15
                    AND l_shipmode IN ('AIR', 'AIR REG')
                    AND l_shipinstruct = 'DELIVER IN PERSON'
                )
                """;

        String q19Plan = duckdbj.explain(q19);
        assertFalse(q19Plan.contains("HashJoin(keys=[]"), "Unfactored TPCH_Q19 must not become a cross join:\n" + q19Plan);

        List<TpchQueries.NamedQuery> extended = List.of(
                new TpchQueries.NamedQuery("TPCH_Q7", q7),
                new TpchQueries.NamedQuery("TPCH_Q10", q10),
                new TpchQueries.NamedQuery("TPCH_Q12", q12),
                new TpchQueries.NamedQuery("TPCH_Q14", q14),
                new TpchQueries.NamedQuery("TPCH_Q19", q19)
        );
        int[][] configs = {{1, 0}, {1, 1}, {4, 0}, {4, 1}};
        for (TpchQueries.NamedQuery nq : extended) {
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
