package com.duckdbj.bench;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.sql.Ast;
import com.duckdbj.sql.Parser;
import com.duckdbj.storage.ColumnSchema;
import com.duckdbj.storage.TableSchema;
import com.duckdbj.storage.disk.DuckFileWriter;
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
 * Benchmarks persistent compressed columnar storage (.duckj) vs persistent DuckDB (.duckdb)
 * at any scale factor (e.g., 1.0 = 6M lineitem rows, 5.0 = 30M lineitem rows / ~4 GB raw).
 */
public final class DiskBenchmarkRunner {
    private static final int WARMUP_ITERS = 3;
    private static final int MEASURE_ITERS = 7;

    public static void main(String[] args) throws Exception {
        double sf = args.length > 0 ? Double.parseDouble(args[0]) : 1.0;
        String sfTag = (sf == Math.rint(sf)) ? String.valueOf((int) sf) : String.valueOf(sf);
        int threads = Runtime.getRuntime().availableProcessors();

        Path dataDir = Path.of("target", "tpch_sf" + sfTag);
        Path duckjFile = Path.of("target", "tpch_sf" + sfTag + ".duckj");
        Path duckdbFile = Path.of("target", "tpch_sf" + sfTag + ".duckdb");

        System.out.println("=== DuckDBJ (.duckj) vs DuckDB (.duckdb) Persistent Storage Benchmark (SF " + sfTag + ") ===");
        System.out.println("Java: " + System.getProperty("java.version") + " | CPUs: " + threads
                + " | MaxHeap: " + (Runtime.getRuntime().maxMemory() / (1024 * 1024)) + " MB");

        // 1. Ensure .tbl files exist
        if (!Files.exists(dataDir.resolve("lineitem.tbl"))) {
            System.out.print("Generating TPC-H SF " + sfTag + " .tbl data into " + dataDir + " ... ");
            long t0 = System.nanoTime();
            TpchDataGenerator.generate(dataDir, sf);
            System.out.printf("done (%.2fs)%n", (System.nanoTime() - t0) / 1e9);
        }

        long rawBytes = 0;
        for (TpchDataGenerator.TableSpec ts : TpchDataGenerator.TABLES) {
            rawBytes += Files.size(dataDir.resolve(ts.fileName()));
        }

        // 2. Build .duckj if missing (streaming parallel ingest!)
        double jIngestMs = -1;
        if (!Files.exists(duckjFile)) {
            System.out.print("Ingesting .tbl -> " + duckjFile + " (streaming parallel) ... ");
            List<DuckFileWriter.TableInput> inputs = new ArrayList<>();
            for (TpchDataGenerator.TableSpec ts : TpchDataGenerator.TABLES) {
                Ast.CreateTableStmt ct = (Ast.CreateTableStmt) Parser.parse(ts.ddl());
                List<ColumnSchema> cols = ct.columns().stream()
                        .map(c -> new ColumnSchema(c.name(), c.type()))
                        .toList();
                inputs.add(new DuckFileWriter.TableInput(ts.name(), new TableSchema(cols), dataDir.resolve(ts.fileName())));
            }
            long t0 = System.nanoTime();
            DuckFileWriter.ingestCsvFiles(duckjFile, inputs, (byte) '|', false, threads);
            jIngestMs = (System.nanoTime() - t0) / 1e6;
            System.out.printf("done (%.1f ms)%n", jIngestMs);
        }

        // 3. Build .duckdb if missing
        double dIngestMs = -1;
        if (!Files.exists(duckdbFile)) {
            System.out.print("Ingesting .tbl -> " + duckdbFile + " ... ");
            long t0 = System.nanoTime();
            try (Connection c = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath());
                 Statement st = c.createStatement()) {
                st.execute("PRAGMA threads=" + threads);
                for (TpchDataGenerator.TableSpec ts : TpchDataGenerator.TABLES) {
                    st.execute(ts.ddl());
                    st.execute("COPY " + ts.name() + " FROM '" + dataDir.resolve(ts.fileName()).toAbsolutePath()
                            + "' (DELIMITER '|', HEADER false)");
                }
                st.execute("CHECKPOINT");
            }
            dIngestMs = (System.nanoTime() - t0) / 1e6;
            System.out.printf("done (%.1f ms)%n", dIngestMs);
        }

        long duckjBytes = Files.size(duckjFile);
        long duckdbBytes = Files.size(duckdbFile);
        double rawMB = rawBytes / (1024.0 * 1024.0);
        double jMB = duckjBytes / (1024.0 * 1024.0);
        double dMB = duckdbBytes / (1024.0 * 1024.0);

        System.out.println("\n=== Storage Size & Compression ===");
        System.out.printf("Raw .tbl   : %8.1f MB (1.00x)%n", rawMB);
        System.out.printf(".duckj     : %8.1f MB (%.2fx smaller)%n", jMB, rawMB / jMB);
        System.out.printf(".duckdb    : %8.1f MB (%.2fx smaller)%n", dMB, rawMB / dMB);
        if (jIngestMs > 0 && dIngestMs > 0) {
            System.out.printf("Ingest J/D : %7.1f ms (%.1f MB/s) vs %7.1f ms (%.1f MB/s) [%.2fx]%n",
                    jIngestMs, rawMB / (jIngestMs / 1000.0),
                    dIngestMs, rawMB / (dIngestMs / 1000.0), jIngestMs / dIngestMs);
        }

        // 4. Open latency
        long t0 = System.nanoTime();
        try (DuckDBJ db = DuckDBJ.open(duckjFile, threads, false)) {
            double jOpenMs = (System.nanoTime() - t0) / 1e6;
            long rowCount = db.catalog().require("lineitem").rowCount();
            t0 = System.nanoTime();
            try (Connection c = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath())) {
                double dOpenMs = (System.nanoTime() - t0) / 1e6;
                System.out.printf("Open latency: .duckj = %.2f ms | .duckdb = %.2f ms | lineitem rows = %d%n%n",
                        jOpenMs, dOpenMs, rowCount);
            }
        }

        // 5. Cold-open first-query benchmark (fresh handle per query) + Parity check
        System.out.println("=== Query Benchmarks (median ms, " + WARMUP_ITERS + "w/" + MEASURE_ITERS + "m warm, 1st run cold-open) ===");
        System.out.printf("%-20s | %9s | %9s | %9s | %9s | %9s | %8s | %s%n",
                "Query", "J-Cold", "D-Cold", "J-Stream", "J-Cached", "D-Warm", "JC/DW", "Check");
        System.out.println("-".repeat(106));

        boolean enableCache = sf <= 2.5; // keep SF 5.0 cached pass optional to stay well within 8GB heap
        try (DuckDBJ jStream = DuckDBJ.open(duckjFile, threads, false);
             DuckDBJ jCached = enableCache ? DuckDBJ.open(duckjFile, threads, true) : null;
             Connection dWarm = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath());
             Statement dSt = dWarm.createStatement()) {
            dSt.execute("PRAGMA threads=" + threads);

            for (TpchQueries.NamedQuery nq : TpchQueries.ALL_BENCHMARKS) {
                // Parity check
                List<Object[]> expected = runDuckDbRows(dSt, nq.sql());
                QueryResult res = jStream.query(nq.sql());
                checkMatch(nq.name(), expected, res);

                // Cold-open first query (fresh DB handle, OS page cache may be warm)
                double jCold = coldDuckDBJ(duckjFile, threads, nq.sql());
                double dCold = coldDuckDb(duckdbFile, threads, nq.sql());

                // Warm repeated queries
                double js = benchDuckDBJ(jStream, nq.sql());
                double jc = enableCache ? benchDuckDBJ(jCached, nq.sql()) : js;
                double dw = benchDuckDb(dSt, nq.sql());

                double ratio = (enableCache ? jc : js) / dw;
                String jcStr = enableCache ? String.format("%9.2f", jc) : "      n/a";
                System.out.printf("%-20s | %9.2f | %9.2f | %9.2f | %s | %9.2f | %7.2fx | OK%n",
                        nq.name(), jCold, dCold, js, jcStr, dw, ratio);
            }
        }
    }

    private static double coldDuckDBJ(Path file, int threads, String sql) throws Exception {
        long t0 = System.nanoTime();
        try (DuckDBJ db = DuckDBJ.open(file, threads, false)) {
            db.query(sql);
        }
        return (System.nanoTime() - t0) / 1e6;
    }

    private static double coldDuckDb(Path file, int threads, String sql) throws Exception {
        long t0 = System.nanoTime();
        try (Connection c = DriverManager.getConnection("jdbc:duckdb:" + file.toAbsolutePath());
             Statement st = c.createStatement()) {
            st.execute("PRAGMA threads=" + threads);
            try (ResultSet rs = st.executeQuery(sql)) {
                int cols = rs.getMetaData().getColumnCount();
                while (rs.next()) {
                    for (int i = 1; i <= cols; i++) rs.getObject(i);
                }
            }
        }
        return (System.nanoTime() - t0) / 1e6;
    }

    private static double benchDuckDBJ(DuckDBJ db, String sql) {
        for (int i = 0; i < WARMUP_ITERS; i++) db.query(sql);
        double[] times = new double[MEASURE_ITERS];
        for (int i = 0; i < MEASURE_ITERS; i++) {
            long t0 = System.nanoTime();
            db.query(sql);
            times[i] = (System.nanoTime() - t0) / 1e6;
        }
        Arrays.sort(times);
        return times[MEASURE_ITERS / 2];
    }

    private static double benchDuckDb(Statement st, String sql) throws Exception {
        for (int i = 0; i < WARMUP_ITERS; i++) {
            try (ResultSet rs = st.executeQuery(sql)) {
                while (rs.next()) {}
            }
        }
        double[] times = new double[MEASURE_ITERS];
        for (int i = 0; i < MEASURE_ITERS; i++) {
            long t0 = System.nanoTime();
            try (ResultSet rs = st.executeQuery(sql)) {
                int cols = rs.getMetaData().getColumnCount();
                while (rs.next()) {
                    for (int c = 1; c <= cols; c++) rs.getObject(c);
                }
            }
            times[i] = (System.nanoTime() - t0) / 1e6;
        }
        Arrays.sort(times);
        return times[MEASURE_ITERS / 2];
    }

    private static List<Object[]> runDuckDbRows(Statement st, String sql) throws Exception {
        List<Object[]> rows = new ArrayList<>();
        try (ResultSet rs = st.executeQuery(sql)) {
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
