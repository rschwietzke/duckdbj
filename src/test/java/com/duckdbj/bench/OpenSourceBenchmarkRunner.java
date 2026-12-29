package com.duckdbj.bench;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.sql.Ast;
import com.duckdbj.sql.Parser;
import com.duckdbj.storage.ColumnSchema;
import com.duckdbj.storage.TableSchema;
import com.duckdbj.storage.disk.DuckFileWriter;
import com.duckdbj.storage.disk.SegmentBufferPool;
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
import java.util.Locale;

/**
 * Head-to-head benchmark harness comparing DuckDBJ (pure Java 21 + Vector API SIMD)
 * against official DuckDB C++ (org.duckdb:duckdb_jdbc) across 5 popular open-source
 * DuckDB benchmark suites:
 *
 *  1. 1brc       - One Billion Row Challenge (weather stations, ';'-delimited UTF-8)
 *  2. h2o        - H2O.ai / DuckDB Labs db-benchmark (GroupBy G1 + Join J1)
 *  3. clickbench - ClickBench Web Analytics ('hits' flat-table OLAP)
 *  4. taxi       - NYC TLC Yellow/Green Taxi Rides + 265 Spatial Zones
 *  5. ssb        - Star Schema Benchmark (Flights 1-4: lineorder + 4 dimensions)
 *
 * Usage:
 *   java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" \
 *        com.duckdbj.bench.OpenSourceBenchmarkRunner [all|1brc|h2o|clickbench|taxi|ssb] [scaleFactor] [includeDisk:true|false]
 */
public final class OpenSourceBenchmarkRunner {
    private static final int MEM_WARMUP = 3;
    private static final int MEM_ITERS = 7;
    private static final int DISK_WARMUP = 2;
    private static final int DISK_ITERS = 5;
    private static final double HEAVY_THRESHOLD_MS = 250.0;
    private static final long POOL_BUDGET_BYTES = 256L * 1024 * 1024; // 256 MB bounded Clock-LRU pool

    private record SuiteSummary(
            String id,
            String title,
            long totalRows,
            double rawMB,
            double jMemLoadMs,
            double dMemLoadMs,
            double jHeapMB,
            double dMemMB,
            int queryCount,
            int memWins,
            double memGeomeanRatio,
            double jTotalMemMs,
            double dTotalMemMs,
            double duckjMB,
            double duckdbMB,
            double jDiskIngestMs,
            double dDiskIngestMs,
            int diskPoolWins,
            double diskStreamGeomean,
            double diskPoolGeomean,
            double poolHitRatePct
    ) {}

    public static void main(String[] args) throws Exception {
        String target = args.length > 0 ? args[0] : "all";
        double sf = args.length > 1 ? Double.parseDouble(args[1]) : 1.0;
        boolean includeDisk = args.length <= 2 || Boolean.parseBoolean(args[2]);
        int maxThreads = Runtime.getRuntime().availableProcessors();

        List<OpenSourceWorkloads.WorkloadSuite> suites = target.equalsIgnoreCase("all")
                ? OpenSourceWorkloads.ALL_SUITES
                : List.of(OpenSourceWorkloads.findSuite(target));

        String duckDbVer = queryOfficialDuckDbVersion();
        String sfTag = (sf == Math.rint(sf)) ? String.valueOf((int) sf) : String.valueOf(sf);

        System.out.println("==============================================================================================================");
        System.out.println("  DuckDBJ (Pure Java 21) vs Official DuckDB (" + duckDbVer + ") — Open-Source Analytical Benchmark Suite");
        System.out.println("==============================================================================================================");
        System.out.println("Java Runtime : " + System.getProperty("java.version") + " (" + System.getProperty("java.vm.name") + ")");
        System.out.println("Official DB  : DuckDB C++ " + duckDbVer + " via org.duckdb:duckdb_jdbc");
        System.out.println("Hardware/VM  : " + maxThreads + " vCPUs | MaxHeap "
                + (Runtime.getRuntime().maxMemory() / (1024 * 1024)) + " MB | SIMD " + SimdKernels.speciesInfo());
        System.out.println("Scale Factor : " + sfTag + " | Suites: "
                + String.join(", ", suites.stream().map(OpenSourceWorkloads.WorkloadSuite::id).toList())
                + " | Persistent Storage Bench: " + includeDisk);
        System.out.println();

        List<SuiteSummary> summaries = new ArrayList<>();
        for (OpenSourceWorkloads.WorkloadSuite suite : suites) {
            summaries.add(runSuite(suite, sf, sfTag, maxThreads, includeDisk));
            forceGc();
        }

        printGrandSummary(summaries, maxThreads, includeDisk);
    }

    private static SuiteSummary runSuite(
            OpenSourceWorkloads.WorkloadSuite suite,
            double sf,
            String sfTag,
            int maxThreads,
            boolean includeDisk) throws Exception {

        Path suiteDir = Path.of("target", "osbench_sf" + sfTag, suite.id());
        Path firstFile = suiteDir.resolve(suite.tables().get(0).fileName());

        System.out.println("##############################################################################################################");
        System.out.println("### Suite: " + suite.title() + " [" + suite.id() + "]");
        System.out.println("### Origin: " + suite.originUrl());
        System.out.println("##############################################################################################################");

        if (!Files.exists(firstFile)) {
            System.out.print("Generating dataset in " + suiteDir + " (SF " + sfTag + ") ... ");
            long t0 = System.nanoTime();
            suite.generator().generate(suiteDir, sf);
            System.out.printf("done (%.2fs)%n", (System.nanoTime() - t0) / 1e9);
        }

        long rawBytes = 0;
        for (OpenSourceWorkloads.TableFileSpec ts : suite.tables()) {
            rawBytes += Files.size(suiteDir.resolve(ts.fileName()));
        }
        double rawMB = rawBytes / (1024.0 * 1024.0);

        // ---------------------------------------------------------------------
        // 1. In-Memory CSV / TBL Load & Footprint Benchmark
        // ---------------------------------------------------------------------
        forceGc();
        long heapBefore = usedHeapBytes();

        DuckDBJ memDb = new DuckDBJ(maxThreads);
        long tJ0 = System.nanoTime();
        long totalRows = 0;
        for (OpenSourceWorkloads.TableFileSpec ts : suite.tables()) {
            memDb.execute(ts.ddl());
            totalRows += memDb.loadCsv(ts.name(), suiteDir.resolve(ts.fileName()), ts.delimiter(), false);
        }
        double jMemLoadMs = (System.nanoTime() - tJ0) / 1e6;
        forceGc();
        double jHeapMB = Math.max(0L, usedHeapBytes() - heapBefore) / (1024.0 * 1024.0);

        Connection memConn = DriverManager.getConnection("jdbc:duckdb:");
        double dMemLoadMs;
        double dMemMB;
        try (Statement st = memConn.createStatement()) {
            st.execute("PRAGMA threads=" + maxThreads);
            long tD0 = System.nanoTime();
            for (OpenSourceWorkloads.TableFileSpec ts : suite.tables()) {
                Path file = suiteDir.resolve(ts.fileName());
                st.execute(ts.ddl());
                st.execute("COPY " + ts.name() + " FROM '" + file.toAbsolutePath()
                        + "' (DELIMITER '" + ts.delimiter() + "', HEADER false)");
            }
            dMemLoadMs = (System.nanoTime() - tD0) / 1e6;
            dMemMB = queryDuckDbMemoryMB(st);
        }

        System.out.printf("Dataset      : %,d total rows across %d table(s) | %.1f MB raw CSV/TBL%n",
                totalRows, suite.tables().size(), rawMB);
        System.out.printf("In-Mem Load  : DuckDBJ (%dT) = %7.1f ms (%6.1f MB/s, %5.2f M rows/s, live heap ~%.1f MB)%n",
                maxThreads, jMemLoadMs, rawMB / (jMemLoadMs / 1000.0), (totalRows / 1e6) / (jMemLoadMs / 1000.0), jHeapMB);
        System.out.printf("               DuckDB  (%dT) = %7.1f ms (%6.1f MB/s, %5.2f M rows/s, engine mem ~%.1f MB) [J/D: %.2fx]%n%n",
                maxThreads, dMemLoadMs, rawMB / (dMemLoadMs / 1000.0), (totalRows / 1e6) / (dMemLoadMs / 1000.0), dMemMB, jMemLoadMs / dMemLoadMs);

        // ---------------------------------------------------------------------
        // 2. In-Memory Query Latency Benchmark + Exact Parity Verification
        // ---------------------------------------------------------------------
        System.out.printf("--- In-Memory Queries (median ms, %dw/%dm; adaptive 2w/3m if >%.0f ms) ---%n",
                MEM_WARMUP, MEM_ITERS, HEAVY_THRESHOLD_MS);
        System.out.printf("%-26s | %9s | %9s | %9s | %9s | %9s | %8s | %s%n",
                "Query", "J-1T-Sc", "J-4T-Sc", "J-4T-SIMD", "D-1T", "D-4T", "J4/D4", "Parity");
        System.out.println("-".repeat(112));

        int qCount = suite.queries().size();
        int memWins = 0;
        double logRatioSum = 0.0;
        double jTotalMemMs = 0.0;
        double dTotalMemMs = 0.0;
        List<List<Object[]>> expectedResults = new ArrayList<>(qCount);

        for (TpchQueries.NamedQuery nq : suite.queries()) {
            List<Object[]> expected = runDuckDbRows(memConn, nq.sql());
            expectedResults.add(expected);

            memDb.setThreads(maxThreads);
            memDb.setSimdEnabled(true);
            QueryResult check = memDb.query(nq.sql());
            checkMatch(suite.id() + "/" + nq.name(), expected, check);

            double j1Sc = benchDuckDBJ(memDb, nq.sql(), 1, false, MEM_WARMUP, MEM_ITERS);
            double j4Sc = benchDuckDBJ(memDb, nq.sql(), maxThreads, false, MEM_WARMUP, MEM_ITERS);
            double j4Simd = benchDuckDBJ(memDb, nq.sql(), maxThreads, true, MEM_WARMUP, MEM_ITERS);
            double d1 = benchDuckDb(memConn, nq.sql(), 1, MEM_WARMUP, MEM_ITERS);
            double d4 = benchDuckDb(memConn, nq.sql(), maxThreads, MEM_WARMUP, MEM_ITERS);

            double bestJ4 = Math.min(j4Sc, j4Simd);
            double ratio = bestJ4 / d4;
            if (bestJ4 < d4) memWins++;
            logRatioSum += Math.log(ratio);
            jTotalMemMs += bestJ4;
            dTotalMemMs += d4;

            System.out.printf("%-26s | %9.2f | %9.2f | %9.2f | %9.2f | %9.2f | %7.2fx | OK (%d rows)%n",
                    nq.name(), j1Sc, j4Sc, j4Simd, d1, d4, ratio, expected.size());
        }

        double memGeomean = Math.exp(logRatioSum / qCount);
        System.out.println("-".repeat(112));
        System.out.printf("%-26s | %9s | %9s | %9.2f | %9s | %9.2f | %7.2fx | Wins: %d/%d (geomean)%n%n",
                "SUITE TOTAL / GEOMEAN", "-", "-", jTotalMemMs, "-", dTotalMemMs, memGeomean, memWins, qCount);

        memConn.close();
        memDb.close();

        // ---------------------------------------------------------------------
        // 3. Persistent Storage Benchmark (.duckj vs .duckdb)
        // ---------------------------------------------------------------------
        double duckjMB = 0.0;
        double duckdbMB = 0.0;
        double jDiskIngestMs = 0.0;
        double dDiskIngestMs = 0.0;
        int diskPoolWins = 0;
        double diskStreamGeomean = 1.0;
        double diskPoolGeomean = 1.0;
        double poolHitRatePct = 0.0;

        if (includeDisk) {
            Path duckjFile = suiteDir.resolve(suite.id() + ".duckj");
            Path duckdbFile = suiteDir.resolve(suite.id() + ".duckdb");
            Files.deleteIfExists(duckjFile);
            Files.deleteIfExists(duckdbFile);
            Files.deleteIfExists(Path.of(duckdbFile.toString() + ".wal"));

            // Streaming CSV -> .duckj ingest
            char delim = suite.tables().get(0).delimiter();
            List<DuckFileWriter.TableInput> inputs = new ArrayList<>();
            for (OpenSourceWorkloads.TableFileSpec ts : suite.tables()) {
                Ast.CreateTableStmt ct = (Ast.CreateTableStmt) Parser.parse(ts.ddl());
                List<ColumnSchema> cols = ct.columns().stream()
                        .map(c -> new ColumnSchema(c.name(), c.type()))
                        .toList();
                inputs.add(new DuckFileWriter.TableInput(ts.name(), new TableSchema(cols), suiteDir.resolve(ts.fileName())));
            }
            long tJi = System.nanoTime();
            DuckFileWriter.ingestCsvFiles(duckjFile, inputs, (byte) delim, false, maxThreads);
            jDiskIngestMs = (System.nanoTime() - tJi) / 1e6;

            // Streaming CSV -> .duckdb + CHECKPOINT
            long tDi = System.nanoTime();
            try (Connection dc = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath());
                 Statement st = dc.createStatement()) {
                st.execute("PRAGMA threads=" + maxThreads);
                for (OpenSourceWorkloads.TableFileSpec ts : suite.tables()) {
                    st.execute(ts.ddl());
                    st.execute("COPY " + ts.name() + " FROM '" + suiteDir.resolve(ts.fileName()).toAbsolutePath()
                            + "' (DELIMITER '" + ts.delimiter() + "', HEADER false)");
                }
                st.execute("CHECKPOINT");
            }
            dDiskIngestMs = (System.nanoTime() - tDi) / 1e6;

            duckjMB = Files.size(duckjFile) / (1024.0 * 1024.0);
            duckdbMB = Files.size(duckdbFile) / (1024.0 * 1024.0);

            long tOpenJ = System.nanoTime();
            double jOpenMs;
            try (DuckDBJ tmp = DuckDBJ.open(duckjFile, maxThreads, 0L)) {
                jOpenMs = (System.nanoTime() - tOpenJ) / 1e6;
            }
            long tOpenD = System.nanoTime();
            double dOpenMs;
            try (Connection tmp = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath())) {
                dOpenMs = (System.nanoTime() - tOpenD) / 1e6;
            }

            System.out.printf("--- Persistent Storage (.duckj vs .duckdb, %dT SIMD, %dw/%dm) ---%n",
                    maxThreads, DISK_WARMUP, DISK_ITERS);
            System.out.printf("File Size    : Raw = %.1f MB | .duckj = %.2f MB (%.2fx) | .duckdb = %.2f MB (%.2fx)%n",
                    rawMB, duckjMB, rawMB / duckjMB, duckdbMB, rawMB / duckdbMB);
            System.out.printf("Disk Ingest  : .duckj = %.1f ms (%.1f MB/s) | .duckdb = %.1f ms (%.1f MB/s) [J/D: %.2fx]%n",
                    jDiskIngestMs, rawMB / (jDiskIngestMs / 1000.0),
                    dDiskIngestMs, rawMB / (dDiskIngestMs / 1000.0), jDiskIngestMs / dDiskIngestMs);
            System.out.printf("Open Latency : .duckj = %.2f ms | .duckdb = %.2f ms%n%n", jOpenMs, dOpenMs);

            System.out.printf("%-26s | %12s | %12s | %12s | %9s | %9s | %s%n",
                    "Query", "J-Stream 0MB", "J-Pool 256MB", "DuckDB-Disk", "Strm/Duck", "Pool/Duck", "Parity");
            System.out.println("-".repeat(104));

            double logStreamSum = 0.0;
            double logPoolSum = 0.0;

            try (DuckDBJ streamDb = DuckDBJ.open(duckjFile, maxThreads, 0L);
                 DuckDBJ poolDb = DuckDBJ.open(duckjFile, maxThreads, POOL_BUDGET_BYTES);
                 Connection diskConn = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath())) {

                streamDb.setSimdEnabled(true);
                poolDb.setSimdEnabled(true);

                for (int qi = 0; qi < qCount; qi++) {
                    TpchQueries.NamedQuery nq = suite.queries().get(qi);
                    List<Object[]> expected = expectedResults.get(qi);

                    checkMatch(suite.id() + "/" + nq.name() + " [stream]", expected, streamDb.query(nq.sql()));
                    checkMatch(suite.id() + "/" + nq.name() + " [pool]", expected, poolDb.query(nq.sql()));

                    double jStream = benchDuckDBJ(streamDb, nq.sql(), maxThreads, true, DISK_WARMUP, DISK_ITERS);
                    double jPool = benchDuckDBJ(poolDb, nq.sql(), maxThreads, true, DISK_WARMUP, DISK_ITERS);
                    double dDisk = benchDuckDb(diskConn, nq.sql(), maxThreads, DISK_WARMUP, DISK_ITERS);

                    if (jPool < dDisk) diskPoolWins++;
                    logStreamSum += Math.log(jStream / dDisk);
                    logPoolSum += Math.log(jPool / dDisk);

                    System.out.printf("%-26s | %12.2f | %12.2f | %12.2f | %8.2fx | %8.2fx | OK%n",
                            nq.name(), jStream, jPool, dDisk, jStream / dDisk, jPool / dDisk);
                }

                SegmentBufferPool bp = poolDb.bufferPool();
                if (bp != null && (bp.hits() + bp.misses()) > 0) {
                    poolHitRatePct = (100.0 * bp.hits()) / (bp.hits() + bp.misses());
                }
            }

            diskStreamGeomean = Math.exp(logStreamSum / qCount);
            diskPoolGeomean = Math.exp(logPoolSum / qCount);
            System.out.println("-".repeat(104));
            System.out.printf("%-26s | %12s | %12s | %12s | %8.2fx | %8.2fx | Wins: %d/%d (Pool hit %.1f%%)%n%n",
                    "DISK GEOMEAN", "-", "-", "-", diskStreamGeomean, diskPoolGeomean, diskPoolWins, qCount, poolHitRatePct);
        }

        return new SuiteSummary(
                suite.id(), suite.title(), totalRows, rawMB,
                jMemLoadMs, dMemLoadMs, jHeapMB, dMemMB,
                qCount, memWins, memGeomean, jTotalMemMs, dTotalMemMs,
                duckjMB, duckdbMB, jDiskIngestMs, dDiskIngestMs,
                diskPoolWins, diskStreamGeomean, diskPoolGeomean, poolHitRatePct
        );
    }

    private static void printGrandSummary(List<SuiteSummary> list, int maxThreads, boolean includeDisk) {
        System.out.println("==============================================================================================================");
        System.out.println("  GRAND SUMMARY: DuckDBJ (Java 21) vs Official DuckDB C++ (" + maxThreads + " Threads)");
        System.out.println("==============================================================================================================");
        System.out.printf("%-12s | %9s | %7s | %9s | %9s | %8s | %9s | %9s | %8s%n",
                "Suite", "Rows", "Raw MB", "Load J/D", "Mem Wins", "Mem Geo", ".duckj MB", ".duckdb", "Pool Geo");
        System.out.println("-".repeat(108));

        long allRows = 0;
        double allRawMB = 0;
        int allQueries = 0;
        int allMemWins = 0;
        int allDiskWins = 0;
        double weightedLogMem = 0;
        double weightedLogPool = 0;
        double weightedLogStream = 0;
        double totalJLoad = 0;
        double totalDLoad = 0;
        double totalDuckjMB = 0;
        double totalDuckdbMB = 0;

        for (SuiteSummary s : list) {
            allRows += s.totalRows;
            allRawMB += s.rawMB;
            allQueries += s.queryCount;
            allMemWins += s.memWins;
            allDiskWins += s.diskPoolWins;
            weightedLogMem += Math.log(s.memGeomeanRatio) * s.queryCount;
            weightedLogPool += Math.log(s.diskPoolGeomean) * s.queryCount;
            weightedLogStream += Math.log(s.diskStreamGeomean) * s.queryCount;
            totalJLoad += s.jMemLoadMs;
            totalDLoad += s.dMemLoadMs;
            totalDuckjMB += s.duckjMB;
            totalDuckdbMB += s.duckdbMB;

            System.out.printf("%-12s | %9s | %7.1f | %8.2fx | %4d / %-2d | %7.2fx | %9s | %9s | %8s%n",
                    s.id,
                    String.format(Locale.ROOT, "%.2fM", s.totalRows / 1e6),
                    s.rawMB,
                    s.jMemLoadMs / s.dMemLoadMs,
                    s.memWins, s.queryCount,
                    s.memGeomeanRatio,
                    includeDisk ? String.format(Locale.ROOT, "%.1f", s.duckjMB) : "-",
                    includeDisk ? String.format(Locale.ROOT, "%.1f", s.duckdbMB) : "-",
                    includeDisk ? String.format(Locale.ROOT, "%.2fx", s.diskPoolGeomean) : "-");
        }

        System.out.println("-".repeat(108));
        double overallMemGeo = Math.exp(weightedLogMem / allQueries);
        double overallPoolGeo = Math.exp(weightedLogPool / allQueries);
        double overallStreamGeo = Math.exp(weightedLogStream / allQueries);
        System.out.printf("%-12s | %9s | %7.1f | %8.2fx | %4d / %-2d | %7.2fx | %9s | %9s | %8s%n",
                "OVERALL",
                String.format(Locale.ROOT, "%.2fM", allRows / 1e6),
                allRawMB,
                totalJLoad / totalDLoad,
                allMemWins, allQueries,
                overallMemGeo,
                includeDisk ? String.format(Locale.ROOT, "%.1f", totalDuckjMB) : "-",
                includeDisk ? String.format(Locale.ROOT, "%.1f", totalDuckdbMB) : "-",
                includeDisk ? String.format(Locale.ROOT, "%.2fx", overallPoolGeo) : "-");
        if (includeDisk) {
            System.out.printf("Persistent wins (J-Pool 256MB < DuckDB-Disk): %d/%d queries | J-Stream (0MB) geomean: %.2fx | J-Pool (256MB) geomean: %.2fx%n",
                    allDiskWins, allQueries, overallStreamGeo, overallPoolGeo);
        }
        System.out.println("Ratio < 1.00x means DuckDBJ (Java 21) is faster than official DuckDB C++; 100% of queries verified bit/tolerance-exact.");
    }

    private static double benchDuckDBJ(DuckDBJ db, String sql, int threads, boolean simd, int warmup, int iters) {
        db.setThreads(threads);
        db.setSimdEnabled(simd);
        long w0 = System.nanoTime();
        db.query(sql);
        double firstMs = (System.nanoTime() - w0) / 1e6;
        int effWarmup = firstMs > 1000.0 ? 1 : (firstMs > HEAVY_THRESHOLD_MS ? Math.min(2, warmup) : warmup);
        int effIters = firstMs > HEAVY_THRESHOLD_MS ? Math.min(3, iters) : iters;
        for (int i = 1; i < effWarmup; i++) {
            db.query(sql);
        }
        double[] times = new double[effIters];
        for (int i = 0; i < effIters; i++) {
            long t0 = System.nanoTime();
            db.query(sql);
            times[i] = (System.nanoTime() - t0) / 1e6;
        }
        Arrays.sort(times);
        return times[effIters / 2];
    }

    private static double benchDuckDb(Connection conn, String sql, int threads, int warmup, int iters) throws Exception {
        try (Statement st = conn.createStatement()) {
            st.execute("PRAGMA threads=" + threads);
            long w0 = System.nanoTime();
            consumeResultSet(st, sql);
            double firstMs = (System.nanoTime() - w0) / 1e6;
            int effWarmup = firstMs > 1000.0 ? 1 : (firstMs > HEAVY_THRESHOLD_MS ? Math.min(2, warmup) : warmup);
            int effIters = firstMs > HEAVY_THRESHOLD_MS ? Math.min(3, iters) : iters;
            for (int i = 1; i < effWarmup; i++) {
                consumeResultSet(st, sql);
            }
            double[] times = new double[effIters];
            for (int i = 0; i < effIters; i++) {
                long t0 = System.nanoTime();
                consumeResultSet(st, sql);
                times[i] = (System.nanoTime() - t0) / 1e6;
            }
            Arrays.sort(times);
            return times[effIters / 2];
        }
    }

    private static void consumeResultSet(Statement st, String sql) throws Exception {
        try (ResultSet rs = st.executeQuery(sql)) {
            int cols = rs.getMetaData().getColumnCount();
            while (rs.next()) {
                for (int c = 1; c <= cols; c++) {
                    rs.getObject(c);
                }
            }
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

    private static String queryOfficialDuckDbVersion() throws Exception {
        try (Connection c = DriverManager.getConnection("jdbc:duckdb:");
             Statement st = c.createStatement();
             ResultSet rs = st.executeQuery("SELECT version()")) {
            return rs.next() ? rs.getString(1) : "unknown";
        }
    }

    private static double queryDuckDbMemoryMB(Statement st) {
        try (ResultSet rs = st.executeQuery("SELECT COALESCE(SUM(memory_usage_bytes), 0) FROM duckdb_memory()")) {
            if (rs.next()) {
                return rs.getLong(1) / (1024.0 * 1024.0);
            }
        } catch (Exception ignored) {
        }
        return 0.0;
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
                if (ev == null || av == null) {
                    throw new AssertionError(label + " r=" + r + " c=" + c + " null mismatch: expected=" + ev + " actual=" + av);
                }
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

    private static void forceGc() throws InterruptedException {
        System.gc();
        Thread.sleep(40);
        System.gc();
    }

    private static long usedHeapBytes() {
        Runtime rt = Runtime.getRuntime();
        return rt.totalMemory() - rt.freeMemory();
    }
}
