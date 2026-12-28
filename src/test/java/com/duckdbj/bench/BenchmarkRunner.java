package com.duckdbj.bench;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.vector.SimdKernels;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Full TPC-H SF 1.0 benchmark suite comparing DuckDBJ (Java 21) vs real DuckDB C++ (duckdb_jdbc).
 */
public final class BenchmarkRunner {
    private static final double DEFAULT_SF = 1.0;
    private static final int WARMUP_ITERS = 5;
    private static final int MEASURE_ITERS = 11;

    public static void main(String[] args) throws Exception {
        double sf = args.length > 0 ? Double.parseDouble(args[0]) : DEFAULT_SF;
        int maxThreads = Runtime.getRuntime().availableProcessors();
        Path dataDir = Path.of("target", "tpch_sf" + (sf == Math.rint(sf) ? String.valueOf((int) sf) : String.valueOf(sf)));

        System.out.println("=== DuckDBJ vs Real DuckDB Benchmark (SF " + sf + ") ===");
        System.out.println("Java: " + System.getProperty("java.version") + " | CPUs: " + maxThreads
                + " | MaxHeap: " + (Runtime.getRuntime().maxMemory() / (1024 * 1024)) + " MB");
        System.out.println("SIMD: " + SimdKernels.speciesInfo());

        if (!Files.exists(dataDir.resolve("lineitem.tbl"))) {
            System.out.print("Generating TPC-H SF " + sf + " data into " + dataDir + " ... ");
            long t0 = System.nanoTime();
            TpchDataGenerator.generate(dataDir, sf);
            System.out.printf("done (%.2fs)%n", (System.nanoTime() - t0) / 1e9);
        }

        long totalBytes = 0;
        for (TpchDataGenerator.TableSpec ts : TpchDataGenerator.TABLES) {
            totalBytes += Files.size(dataDir.resolve(ts.fileName()));
        }
        double totalMB = totalBytes / (1024.0 * 1024.0);
        System.out.printf("Total dataset size on disk: %.1f MB%n%n", totalMB);

        // 1. Load benchmark: DuckDBJ
        DuckDBJ duckdbj = new DuckDBJ(maxThreads);
        long jLoadStart = System.nanoTime();
        for (TpchDataGenerator.TableSpec ts : TpchDataGenerator.TABLES) {
            duckdbj.execute(ts.ddl());
            duckdbj.loadCsv(ts.name(), dataDir.resolve(ts.fileName()), '|', false);
        }
        double jLoadMs = (System.nanoTime() - jLoadStart) / 1e6;

        // 2. Load benchmark: Real DuckDB
        Connection conn = DriverManager.getConnection("jdbc:duckdb:");
        long dLoadStart;
        try (Statement st = conn.createStatement()) {
            st.execute("PRAGMA threads=" + maxThreads);
            dLoadStart = System.nanoTime();
            for (TpchDataGenerator.TableSpec ts : TpchDataGenerator.TABLES) {
                Path file = dataDir.resolve(ts.fileName());
                st.execute(ts.ddl());
                st.execute("COPY " + ts.name() + " FROM '" + file.toAbsolutePath() + "' (DELIMITER '|', HEADER false)");
            }
        }
        double dLoadMs = (System.nanoTime() - dLoadStart) / 1e6;

        System.out.println("=== Load Benchmark ===");
        System.out.printf("DuckDBJ (%dT): %7.1f ms (%.1f MB/s)%n", maxThreads, jLoadMs, totalMB / (jLoadMs / 1000.0));
        System.out.printf("DuckDB  (%dT): %7.1f ms (%.1f MB/s)  [ratio: %.2fx]%n%n",
                maxThreads, dLoadMs, totalMB / (dLoadMs / 1000.0), jLoadMs / dLoadMs);

        // Print row counts
        System.out.println("lineitem rows: " + duckdbj.catalog().require("lineitem").rowCount()
                + " | orders rows: " + duckdbj.catalog().require("orders").rowCount()
                + " | part rows: " + duckdbj.catalog().require("part").rowCount());
        System.out.println();

        // 3. Verify parity at SF 1.0 & print EXPLAIN for TPC-H queries
        System.out.println("=== Query Plans (EXPLAIN) ===");
        for (TpchQueries.NamedQuery nq : TpchQueries.ALL_BENCHMARKS) {
            if (nq.name().startsWith("TPCH_")) {
                System.out.println("--- " + nq.name() + " ---");
                System.out.print(duckdbj.explain(nq.sql()));
            }
        }
        System.out.println();

        System.out.println("=== Query Benchmarks (median ms, " + WARMUP_ITERS + " warmup / " + MEASURE_ITERS + " measured) ===");
        System.out.printf("%-20s | %9s | %9s | %9s | %9s | %9s | %8s | %s%n",
                "Query", "J-1T-Sc", "J-4T-Sc", "J-4T-SIMD", "D-1T", "D-4T", "J4/D4", "Check");
        System.out.println("-".repeat(106));

        for (TpchQueries.NamedQuery nq : TpchQueries.ALL_BENCHMARKS) {
            // Reference result & parity check
            List<Object[]> expected = runDuckDbRows(conn, nq.sql());
            duckdbj.setThreads(maxThreads);
            duckdbj.setSimdEnabled(true);
            QueryResult checkRes = duckdbj.query(nq.sql());
            checkMatch(nq.name(), expected, checkRes);

            double j1Sc = benchDuckDBJ(duckdbj, nq.sql(), 1, false);
            double j4Sc = benchDuckDBJ(duckdbj, nq.sql(), maxThreads, false);
            double j4Simd = benchDuckDBJ(duckdbj, nq.sql(), maxThreads, true);
            double d1 = benchDuckDb(conn, nq.sql(), 1);
            double d4 = benchDuckDb(conn, nq.sql(), maxThreads);
            double bestJ = Math.min(j4Sc, j4Simd);

            System.out.printf("%-20s | %9.2f | %9.2f | %9.2f | %9.2f | %9.2f | %7.2fx | OK%n",
                    nq.name(), j1Sc, j4Sc, j4Simd, d1, d4, bestJ / d4);
        }

        conn.close();
        duckdbj.close();
    }

    private static double benchDuckDBJ(DuckDBJ db, String sql, int threads, boolean simd) {
        db.setThreads(threads);
        db.setSimdEnabled(simd);
        for (int i = 0; i < WARMUP_ITERS; i++) {
            db.query(sql);
        }
        double[] times = new double[MEASURE_ITERS];
        for (int i = 0; i < MEASURE_ITERS; i++) {
            long t0 = System.nanoTime();
            db.query(sql);
            times[i] = (System.nanoTime() - t0) / 1e6;
        }
        Arrays.sort(times);
        return times[MEASURE_ITERS / 2];
    }

    private static double benchDuckDb(Connection conn, String sql, int threads) throws Exception {
        try (Statement st = conn.createStatement()) {
            st.execute("PRAGMA threads=" + threads);
            for (int i = 0; i < WARMUP_ITERS; i++) {
                try (ResultSet rs = st.executeQuery(sql)) {
                    while (rs.next()) {
                        // consume
                    }
                }
            }
            double[] times = new double[MEASURE_ITERS];
            for (int i = 0; i < MEASURE_ITERS; i++) {
                long t0 = System.nanoTime();
                try (ResultSet rs = st.executeQuery(sql)) {
                    int cols = rs.getMetaData().getColumnCount();
                    while (rs.next()) {
                        for (int c = 1; c <= cols; c++) {
                            rs.getObject(c);
                        }
                    }
                }
                times[i] = (System.nanoTime() - t0) / 1e6;
            }
            Arrays.sort(times);
            return times[MEASURE_ITERS / 2];
        }
    }

    private static List<Object[]> runDuckDbRows(Connection conn, String sql) throws Exception {
        List<Object[]> rows = new ArrayList<>();
        try (Statement st = conn.createStatement(); ResultSet rs = st.executeQuery(sql)) {
            int cols = rs.getMetaData().getColumnCount();
            while (rs.next()) {
                Object[] row = new Object[cols];
                for (int c = 1; c <= cols; c++) row[c - 1] = rs.getObject(c);
                rows.add(row);
            }
        }
        return rows;
    }

    private static void checkMatch(String label, List<Object[]> expected, QueryResult actual) {
        if (expected.size() != actual.rowCount()) {
            throw new AssertionError(label + " row count mismatch: expected " + expected.size() + " got " + actual.rowCount());
        }
        if (expected.isEmpty()) return;
        int cols = expected.get(0).length;
        for (int r = 0; r < expected.size(); r++) {
            Object[] er = expected.get(r);
            for (int c = 0; c < cols; c++) {
                Object ev = er[c];
                Object av = actual.getValue(r, c);
                if (ev == null && av == null) continue;
                if (ev instanceof Number en && av instanceof Number an) {
                    if (ev instanceof Double || ev instanceof Float || av instanceof Double || av instanceof Float) {
                        double ed = en.doubleValue();
                        double ad = an.doubleValue();
                        double tol = Math.max(1e-5, Math.abs(ed) * 1e-6);
                        if (Math.abs(ed - ad) > tol) {
                            throw new AssertionError(label + " r=" + r + " c=" + c + " expected=" + ed + " actual=" + ad);
                        }
                    } else if (en.longValue() != an.longValue()) {
                        throw new AssertionError(label + " r=" + r + " c=" + c + " expected=" + en + " actual=" + an);
                    }
                } else if (!String.valueOf(ev).equals(String.valueOf(av))) {
                    throw new AssertionError(label + " r=" + r + " c=" + c + " expected=" + ev + " actual=" + av);
                }
            }
        }
    }
}
