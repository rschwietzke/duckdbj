package com.duckdbj.bench;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.storage.ColumnSegment;
import com.duckdbj.storage.RowGroup;
import com.duckdbj.storage.Table;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.duckdb.DuckDBAppender;
import org.duckdb.DuckDBConnection;

/**
 * Benchmarks pure programmatic write throughput (ZERO disk read) in DuckDBJ vs DuckDB C++
 * (native DuckDBAppender), focusing on numeric rows, highly redundant strings (16 and 2,000 distinct),
 * 100% unique short strings (12B), 100% unique long strings (32B), and mixed redundant+unique event rows.
 */
public final class WriteBenchmarkRunner {
    private static final int ROWS = 2_000_000;
    private static final int WARMUP = 2;
    private static final int ITERS = 5;

    public static void main(String[] args) throws Exception {
        int threads = Runtime.getRuntime().availableProcessors();
        System.out.println("=== DuckDBJ vs DuckDB C++ Pure Programmatic Write Benchmark (Zero Disk Read) ===");
        System.out.println("Java: " + System.getProperty("java.version") + " | CPUs: " + threads
                + " | Rows/run: " + String.format("%,d", ROWS)
                + " | MaxHeap: " + (Runtime.getRuntime().maxMemory() / (1024 * 1024)) + " MB\n");

        // Pre-generate string pools in RAM so benchmark measures pure engine write speed (zero String formatting overhead)
        System.out.print("Pre-generating in-memory string datasets (" + String.format("%,d", ROWS) + " unique strings) ... ");
        long tGen = System.nanoTime();
        String[] dict16 = new String[16];
        byte[][] dict16Bytes = new byte[16][];
        for (int i = 0; i < 16; i++) {
            dict16[i] = String.format("REGION_CLUSTER_%02d_OK", i); // 20B
            dict16Bytes[i] = dict16[i].getBytes(StandardCharsets.UTF_8);
        }

        String[] dict2000 = new String[2000];
        byte[][] dict2000Bytes = new byte[2000][];
        for (int i = 0; i < 2000; i++) {
            dict2000[i] = String.format("merchant_category_%04d", i); // 22B
            dict2000Bytes[i] = dict2000[i].getBytes(StandardCharsets.UTF_8);
        }

        String[] dict32Svc = new String[32];
        byte[][] dict32SvcBytes = new byte[32][];
        for (int i = 0; i < 32; i++) {
            dict32Svc[i] = String.format("svc-checkout-prod-%02d", i); // 20B
            dict32SvcBytes[i] = dict32Svc[i].getBytes(StandardCharsets.UTF_8);
        }

        String[] uniq12 = new String[ROWS];
        byte[][] uniq12Bytes = new byte[ROWS][];
        String[] uniq32 = new String[ROWS];
        byte[][] uniq32Bytes = new byte[ROWS][];
        for (int i = 0; i < ROWS; i++) {
            String s12 = formatFixed12(i); // exact 12 ASCII bytes ("id_000000000")
            uniq12[i] = s12;
            uniq12Bytes[i] = s12.getBytes(StandardCharsets.UTF_8);

            String s32 = formatFixed32(i); // exact 32 ASCII bytes ("evt-000000000-trace-9f8e7d6c5b4a")
            uniq32[i] = s32;
            uniq32Bytes[i] = s32.getBytes(StandardCharsets.UTF_8);
        }
        System.out.printf("done (%.2fs)%n%n", (System.nanoTime() - tGen) / 1e9);

        ExecutorService pool = Executors.newFixedThreadPool(threads);
        try {
            System.out.println("=== 1. Pure In-Memory Write Throughput (median ms for 2,000,000 rows, 2w/5m) ===");
            System.out.printf("%-26s | %9s | %9s | %9s | %9s | %9s | %9s | %9s | %7s%n",
                    "Workload (2.0M rows)", "J-1T-Str", "J-1T-Utf8", "J-4T-Str", "J-4T-Utf8", "D-1T-App", "D-4T-App", "D-4T-SQL*", "J-RAM");
            System.out.println("-".repeat(122));

            // W1: Numeric only (id INT, k INT, v1 DOUBLE, v2 DOUBLE) = 24B/row
            runCase("W1_numeric_only (24B/row)",
                    "CREATE TABLE t (id INTEGER, k INTEGER, v1 DOUBLE, v2 DOUBLE)",
                    (app, s, e, utf8) -> {
                        for (int i = s; i < e; i++) {
                            app.beginRow();
                            app.appendInt(0, i);
                            app.appendInt(1, i & 0xFFFF);
                            app.appendDouble(2, i * 0.25);
                            app.appendDouble(3, (i & 255) * 0.01);
                            app.endRow();
                        }
                    },
                    (dapp, s, e) -> {
                        for (int i = s; i < e; i++) {
                            dapp.beginRow();
                            dapp.append(i);
                            dapp.append(i & 0xFFFF);
                            dapp.append(i * 0.25);
                            dapp.append((i & 255) * 0.01);
                            dapp.endRow();
                        }
                    }, pool, threads);

            // W2: Highly redundant strings (16 distinct, 20B)
            runCase("W2_redundant_16str (20B)",
                    "CREATE TABLE t (id INTEGER, tag VARCHAR, v DOUBLE)",
                    (app, s, e, utf8) -> {
                        if (utf8) {
                            for (int i = s; i < e; i++) {
                                byte[] b = dict16Bytes[i & 15];
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, b, 0, b.length);
                                app.appendDouble(2, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        } else {
                            for (int i = s; i < e; i++) {
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, dict16[i & 15]);
                                app.appendDouble(2, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        }
                    },
                    (dapp, s, e) -> {
                        for (int i = s; i < e; i++) {
                            dapp.beginRow();
                            dapp.append(i);
                            dapp.append(dict16[i & 15]);
                            dapp.append((i & 1023) * 0.5);
                            dapp.endRow();
                        }
                    }, pool, threads);

            // W3: Medium-cardinality redundant strings (2,000 distinct, 22B)
            runCase("W3_redundant_2Kstr (22B)",
                    "CREATE TABLE t (id INTEGER, tag VARCHAR, v DOUBLE)",
                    (app, s, e, utf8) -> {
                        if (utf8) {
                            for (int i = s; i < e; i++) {
                                byte[] b = dict2000Bytes[i % 2000];
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, b, 0, b.length);
                                app.appendDouble(2, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        } else {
                            for (int i = s; i < e; i++) {
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, dict2000[i % 2000]);
                                app.appendDouble(2, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        }
                    },
                    (dapp, s, e) -> {
                        for (int i = s; i < e; i++) {
                            dapp.beginRow();
                            dapp.append(i);
                            dapp.append(dict2000[i % 2000]);
                            dapp.append((i & 1023) * 0.5);
                            dapp.endRow();
                        }
                    }, pool, threads);

            // W4: 100% Unique short strings (12B — fits DuckDB's 12B inline string_t)
            runCase("W4_unique_short (12B)",
                    "CREATE TABLE t (id INTEGER, uid VARCHAR, v DOUBLE)",
                    (app, s, e, utf8) -> {
                        if (utf8) {
                            for (int i = s; i < e; i++) {
                                byte[] b = uniq12Bytes[i];
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, b, 0, b.length);
                                app.appendDouble(2, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        } else {
                            for (int i = s; i < e; i++) {
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, uniq12[i]);
                                app.appendDouble(2, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        }
                    },
                    (dapp, s, e) -> {
                        for (int i = s; i < e; i++) {
                            dapp.beginRow();
                            dapp.append(i);
                            dapp.append(uniq12[i]);
                            dapp.append((i & 1023) * 0.5);
                            dapp.endRow();
                        }
                    }, pool, threads);

            // W5: 100% Unique long strings (32B — spills DuckDB string heap & DuckDBJ flat arena)
            runCase("W5_unique_long (32B)",
                    "CREATE TABLE t (id INTEGER, payload VARCHAR, v DOUBLE)",
                    (app, s, e, utf8) -> {
                        if (utf8) {
                            for (int i = s; i < e; i++) {
                                byte[] b = uniq32Bytes[i];
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, b, 0, b.length);
                                app.appendDouble(2, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        } else {
                            for (int i = s; i < e; i++) {
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, uniq32[i]);
                                app.appendDouble(2, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        }
                    },
                    (dapp, s, e) -> {
                        for (int i = s; i < e; i++) {
                            dapp.beginRow();
                            dapp.append(i);
                            dapp.append(uniq32[i]);
                            dapp.append((i & 1023) * 0.5);
                            dapp.endRow();
                        }
                    }, pool, threads);

            // W6: Mixed realistic log/event stream (32 redundant service strings + 2M unique 32B trace IDs)
            runCase("W6_mixed_red+uniq (52B)",
                    "CREATE TABLE t (id INTEGER, svc VARCHAR, trace VARCHAR, v DOUBLE)",
                    (app, s, e, utf8) -> {
                        if (utf8) {
                            for (int i = s; i < e; i++) {
                                byte[] b0 = dict32SvcBytes[i & 31];
                                byte[] b1 = uniq32Bytes[i];
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, b0, 0, b0.length);
                                app.appendString(2, b1, 0, b1.length);
                                app.appendDouble(3, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        } else {
                            for (int i = s; i < e; i++) {
                                app.beginRow();
                                app.appendInt(0, i);
                                app.appendString(1, dict32Svc[i & 31]);
                                app.appendString(2, uniq32[i]);
                                app.appendDouble(3, (i & 1023) * 0.5);
                                app.endRow();
                            }
                        }
                    },
                    (dapp, s, e) -> {
                        for (int i = s; i < e; i++) {
                            dapp.beginRow();
                            dapp.append(i);
                            dapp.append(dict32Svc[i & 31]);
                            dapp.append(uniq32[i]);
                            dapp.append((i & 1023) * 0.5);
                            dapp.endRow();
                        }
                    }, pool, threads);

            // 2. Write-then-Persist to Disk (Zero Disk Read -> Compressed .duckj vs .duckdb)
            System.out.println("\n=== 2. Write + Persist to Disk (Zero Disk Read -> Compressed File, 2,000,000 rows) ===");
            System.out.printf("%-26s | %12s | %12s | %10s | %10s%n",
                    "Workload", "DuckDBJ->duckj", "DuckDB->duckdb", ".duckj MB", ".duckdb MB");
            System.out.println("-".repeat(82));
            benchWriteToDisk("W2_redundant_16str", "CREATE TABLE t (id INTEGER, tag VARCHAR, v DOUBLE)",
                    (app, s, e, u) -> {
                        for (int i = s; i < e; i++) {
                            byte[] b = dict16Bytes[i & 15];
                            app.beginRow(); app.appendInt(0, i); app.appendString(1, b, 0, b.length); app.appendDouble(2, (i & 1023) * 0.5); app.endRow();
                        }
                    },
                    (dapp, s, e) -> {
                        for (int i = s; i < e; i++) {
                            dapp.beginRow(); dapp.append(i); dapp.append(dict16[i & 15]); dapp.append((i & 1023) * 0.5); dapp.endRow();
                        }
                    }, pool, threads);

            benchWriteToDisk("W5_unique_long (32B)", "CREATE TABLE t (id INTEGER, payload VARCHAR, v DOUBLE)",
                    (app, s, e, u) -> {
                        for (int i = s; i < e; i++) {
                            byte[] b = uniq32Bytes[i];
                            app.beginRow(); app.appendInt(0, i); app.appendString(1, b, 0, b.length); app.appendDouble(2, (i & 1023) * 0.5); app.endRow();
                        }
                    },
                    (dapp, s, e) -> {
                        for (int i = s; i < e; i++) {
                            dapp.beginRow(); dapp.append(i); dapp.append(uniq32[i]); dapp.append((i & 1023) * 0.5); dapp.endRow();
                        }
                    }, pool, threads);
        } finally {
            pool.shutdown();
        }
    }

    @FunctionalInterface
    private interface JRangeWriter {
        void write(Table.Appender app, int start, int end, boolean utf8);
    }

    @FunctionalInterface
    private interface DRangeWriter {
        void write(DuckDBAppender app, int start, int end) throws Exception;
    }

    private static void runCase(String label, String ddl, JRangeWriter jw, DRangeWriter dw,
                                ExecutorService pool, int threads) throws Exception {
        // Warmup + measure DuckDBJ 1T String, 1T UTF-8, 4T String, 4T UTF-8
        double[] retainedMB = new double[1];
        double j1Str = benchJWrite(ddl, jw, 1, false, pool, retainedMB);
        double j1Utf = benchJWrite(ddl, jw, 1, true, pool, retainedMB);
        double j4Str = benchJWrite(ddl, jw, threads, false, pool, retainedMB);
        double j4Utf = benchJWrite(ddl, jw, threads, true, pool, retainedMB);

        double d1 = benchDWrite(ddl, dw, 1, pool, threads);
        double d4 = benchDWrite(ddl, dw, threads, pool, threads);
        double dSql4 = benchDInternalSqlWrite(ddl, dw, threads);

        System.out.printf("%-26s | %6.1f ms | %6.1f ms | %6.1f ms | %6.1f ms | %6.1f ms | %6.1f ms | %6.1f ms | %4.1f MB%n",
                label, j1Str, j1Utf, j4Str, j4Utf, d1, d4, dSql4, retainedMB[0]);
    }

    /**
     * Pure C++ engine-internal table write (ZERO JNI per-row overhead):
     * populates 't' once, then measures CREATE TABLE dst ... + INSERT INTO dst SELECT * FROM t.
     */
    private static double benchDInternalSqlWrite(String ddl, DRangeWriter dw, int threads) throws Exception {
        String dstDdl = ddl.replaceFirst("CREATE TABLE t ", "CREATE TABLE dst ");
        try (DuckDBConnection conn = (DuckDBConnection) DriverManager.getConnection("jdbc:duckdb:")) {
            try (Statement st = conn.createStatement()) {
                st.execute("PRAGMA threads=" + threads);
                st.execute(ddl);
            }
            try (DuckDBAppender app = conn.createAppender("main", "t")) {
                dw.write(app, 0, ROWS);
            }
            double[] times = new double[ITERS];
            try (Statement st = conn.createStatement()) {
                for (int iter = -WARMUP; iter < ITERS; iter++) {
                    st.execute("DROP TABLE IF EXISTS dst");
                    long t0 = System.nanoTime();
                    st.execute(dstDdl);
                    st.execute("INSERT INTO dst SELECT * FROM t");
                    double ms = (System.nanoTime() - t0) / 1e6;
                    if (iter >= 0) times[iter] = ms;
                }
            }
            Arrays.sort(times);
            return times[ITERS / 2];
        }
    }

    private static double benchJWrite(String ddl, JRangeWriter jw, int workers, boolean utf8,
                                      ExecutorService pool, double[] outMB) throws Exception {
        double[] times = new double[ITERS];
        for (int iter = -WARMUP; iter < ITERS; iter++) {
            System.gc();
            long t0 = System.nanoTime();
            try (DuckDBJ db = new DuckDBJ(workers)) {
                db.execute(ddl);
                Table t = db.catalog().require("t");
                if (workers == 1) {
                    Table.Appender app = t.appender();
                    jw.write(app, 0, ROWS, utf8);
                    app.commit();
                } else {
                    List<Future<List<RowGroup>>> futs = new ArrayList<>(workers);
                    int chunk = (ROWS + workers - 1) / workers;
                    for (int w = 0; w < workers; w++) {
                        int s = w * chunk;
                        int e = Math.min(ROWS, s + chunk);
                        futs.add(pool.submit(() -> {
                            Table.Appender app = t.appender();
                            jw.write(app, s, e, utf8);
                            return app.finishDetached();
                        }));
                    }
                    for (Future<List<RowGroup>> f : futs) {
                        t.addRowGroups(f.get());
                    }
                }
                double ms = (System.nanoTime() - t0) / 1e6;
                if (t.rowCount() != ROWS) throw new AssertionError("Expected " + ROWS + " got " + t.rowCount());
                if (iter >= 0) {
                    times[iter] = ms;
                    if (iter == ITERS - 1) {
                        long est = 0;
                        for (RowGroup rg : t.rowGroups()) {
                            for (int c = 0; c < t.schema.columnCount(); c++) {
                                est += rg.getColumn(c).estimatedBytes();
                            }
                        }
                        outMB[0] = est / (1024.0 * 1024.0);
                    }
                }
            }
        }
        Arrays.sort(times);
        return times[ITERS / 2];
    }

    private static double benchDWrite(String ddl, DRangeWriter dw, int workers,
                                      ExecutorService pool, int pragmaThreads) throws Exception {
        double[] times = new double[ITERS];
        for (int iter = -WARMUP; iter < ITERS; iter++) {
            System.gc();
            long t0 = System.nanoTime();
            try (DuckDBConnection conn = (DuckDBConnection) DriverManager.getConnection("jdbc:duckdb:")) {
                try (Statement st = conn.createStatement()) {
                    st.execute("PRAGMA threads=" + pragmaThreads);
                    st.execute(ddl);
                }
                if (workers == 1) {
                    try (DuckDBAppender app = conn.createAppender("main", "t")) {
                        dw.write(app, 0, ROWS);
                    }
                } else {
                    DuckDBConnection[] dups = new DuckDBConnection[workers];
                    for (int w = 0; w < workers; w++) dups[w] = (DuckDBConnection) conn.duplicate();
                    List<Future<?>> futs = new ArrayList<>(workers);
                    int chunk = (ROWS + workers - 1) / workers;
                    for (int w = 0; w < workers; w++) {
                        final int wi = w;
                        final int s = w * chunk;
                        final int e = Math.min(ROWS, s + chunk);
                        futs.add(pool.submit(() -> {
                            try (DuckDBConnection dc = dups[wi];
                                 DuckDBAppender app = dc.createAppender("main", "t")) {
                                dw.write(app, s, e);
                            }
                            return null;
                        }));
                    }
                    for (Future<?> f : futs) f.get();
                }
                double ms = (System.nanoTime() - t0) / 1e6;
                try (Statement st = conn.createStatement(); ResultSet rs = st.executeQuery("SELECT COUNT(*) FROM t")) {
                    rs.next();
                    if (rs.getLong(1) != ROWS) throw new AssertionError("DuckDB row mismatch");
                }
                if (iter >= 0) times[iter] = ms;
            }
        }
        Arrays.sort(times);
        return times[ITERS / 2];
    }

    private static void benchWriteToDisk(String label, String ddl, JRangeWriter jw, DRangeWriter dw,
                                         ExecutorService pool, int threads) throws Exception {
        Path jFile = Files.createTempFile("duckdbj_write_", ".duckj");
        Path dFile = Files.createTempFile("duckdb_write_", ".duckdb");
        Files.deleteIfExists(dFile); // DuckDB wants to create its own db file
        try {
            long t0 = System.nanoTime();
            try (DuckDBJ db = new DuckDBJ(threads)) {
                db.execute(ddl);
                Table t = db.catalog().require("t");
                List<Future<List<RowGroup>>> futs = new ArrayList<>(threads);
                int chunk = (ROWS + threads - 1) / threads;
                for (int w = 0; w < threads; w++) {
                    int s = w * chunk, e = Math.min(ROWS, s + chunk);
                    futs.add(pool.submit(() -> {
                        Table.Appender app = t.appender();
                        jw.write(app, s, e, true);
                        return app.finishDetached();
                    }));
                }
                for (Future<List<RowGroup>> f : futs) t.addRowGroups(f.get());
                db.saveToFile(jFile);
            }
            double jMs = (System.nanoTime() - t0) / 1e6;
            double jMB = Files.size(jFile) / (1024.0 * 1024.0);

            t0 = System.nanoTime();
            try (DuckDBConnection conn = (DuckDBConnection) DriverManager.getConnection("jdbc:duckdb:" + dFile.toAbsolutePath())) {
                try (Statement st = conn.createStatement()) {
                    st.execute("PRAGMA threads=" + threads);
                    st.execute(ddl);
                }
                DuckDBConnection[] dups = new DuckDBConnection[threads];
                for (int w = 0; w < threads; w++) dups[w] = (DuckDBConnection) conn.duplicate();
                List<Future<?>> futs = new ArrayList<>(threads);
                int chunk = (ROWS + threads - 1) / threads;
                for (int w = 0; w < threads; w++) {
                    final int wi = w, s = w * chunk, e = Math.min(ROWS, s + chunk);
                    futs.add(pool.submit(() -> {
                        try (DuckDBConnection dc = dups[wi];
                             DuckDBAppender app = dc.createAppender("main", "t")) {
                            dw.write(app, s, e);
                        }
                        return null;
                    }));
                }
                for (Future<?> f : futs) f.get();
                try (Statement st = conn.createStatement()) {
                    st.execute("CHECKPOINT");
                }
            }
            double dMs = (System.nanoTime() - t0) / 1e6;
            double dMB = Files.size(dFile) / (1024.0 * 1024.0);

            System.out.printf("%-26s | %9.1f ms | %9.1f ms | %7.2f MB | %7.2f MB%n",
                    label, jMs, dMs, jMB, dMB);
        } finally {
            Files.deleteIfExists(jFile);
            Files.deleteIfExists(dFile);
            Files.deleteIfExists(Path.of(dFile + ".wal"));
        }
    }

    private static String formatFixed12(int n) {
        char[] c = {'i', 'd', '_', '0', '0', '0', '0', '0', '0', '0', '0', '0'};
        int x = n;
        for (int p = 11; p >= 3 && x > 0; p--) {
            c[p] = (char) ('0' + (x % 10));
            x /= 10;
        }
        return new String(c);
    }

    private static String formatFixed32(int n) {
        char[] c = "evt-000000000-trace-9f8e7d6c5b4a".toCharArray();
        int x = n;
        for (int p = 12; p >= 4 && x > 0; p--) {
            c[p] = (char) ('0' + (x % 10));
            x /= 10;
        }
        return new String(c);
    }
}
