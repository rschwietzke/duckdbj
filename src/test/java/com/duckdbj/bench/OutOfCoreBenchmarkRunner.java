package com.duckdbj.bench;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.storage.disk.SegmentBufferPool;
import com.duckdbj.vector.SimdKernels;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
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
 * Larger-than-memory out-of-core benchmark comparing DuckDBJ (off-heap SegmentBufferPool +
 * external partitioned HashAggregate + external K-way merge sort) against official DuckDB C++
 * under matching strict memory limits and disk temp spilling.
 *
 * <p>Usage: {@code OutOfCoreBenchmarkRunner [sf=5.0] [poolMB=256] [duckMemLimit=512MB]}
 */
public final class OutOfCoreBenchmarkRunner {
    private static final int WARMUP_ITERS = 1;
    private static final int MEASURE_ITERS = 3;

    private static final List<TpchQueries.NamedQuery> OOC_EXTRAS = List.of(
            new TpchQueries.NamedQuery("OOC_AGG_7_5M",
                    "SELECT l_orderkey, SUM(l_extendedprice) AS rev, COUNT(*) AS cnt "
                            + "FROM lineitem GROUP BY l_orderkey ORDER BY rev DESC, l_orderkey ASC LIMIT 20"),
            new TpchQueries.NamedQuery("OOC_AGG_30M",
                    "SELECT l_orderkey, l_shipdate, l_linenumber, SUM(l_extendedprice) AS rev "
                            + "FROM lineitem GROUP BY l_orderkey, l_shipdate, l_linenumber "
                            + "ORDER BY rev DESC, l_orderkey ASC, l_shipdate ASC, l_linenumber ASC LIMIT 20"),
            new TpchQueries.NamedQuery("OOC_SORT_50K",
                    "SELECT l_orderkey, l_partkey, l_extendedprice, l_shipdate "
                            + "FROM lineitem WHERE l_shipdate >= DATE '1997-01-01' "
                            + "ORDER BY l_extendedprice DESC, l_orderkey ASC, l_partkey ASC LIMIT 50000"),
            new TpchQueries.NamedQuery("OOC_SORT_SPILL",
                    "SELECT l_orderkey, l_partkey, l_linenumber, l_extendedprice, l_discount, l_shipdate "
                            + "FROM lineitem WHERE l_shipdate >= DATE '1995-01-01' "
                            + "ORDER BY l_extendedprice DESC, l_orderkey ASC, l_linenumber ASC LIMIT 120000"),
            new TpchQueries.NamedQuery("OOC_JOIN_LARGE",
                    "SELECT COUNT(o_comment) AS cnt, SUM(o_totalprice) AS tot, SUM(l_extendedprice) AS rev "
                            + "FROM orders, lineitem WHERE o_orderkey = l_orderkey")
    );

    private record GcSnap(long count, long timeMs) {
        static GcSnap capture() {
            long c = 0, t = 0;
            for (GarbageCollectorMXBean bean : ManagementFactory.getGarbageCollectorMXBeans()) {
                long bc = bean.getCollectionCount();
                long bt = bean.getCollectionTime();
                if (bc > 0) c += bc;
                if (bt > 0) t += bt;
            }
            return new GcSnap(c, t);
        }
    }

    public static void main(String[] args) throws Exception {
        double sf = args.length > 0 ? Double.parseDouble(args[0]) : 5.0;
        long poolMB = args.length > 1 ? Long.parseLong(args[1]) : 256L;
        String duckMemLimit = args.length > 2 ? args[2] : "512MB";

        int threads = Runtime.getRuntime().availableProcessors();
        String sfTag = (sf == Math.rint(sf)) ? String.valueOf((int) sf) : String.valueOf(sf);
        Path duckjFile = Path.of("target", "tpch_sf" + sfTag + ".duckj");
        Path duckdbFile = Path.of("target", "tpch_sf" + sfTag + ".duckdb");
        if (!Files.exists(duckjFile) || !Files.exists(duckdbFile)) {
            DiskBenchmarkRunner.main(new String[]{sfTag});
        }

        List<TpchQueries.NamedQuery> queries = new ArrayList<>(TpchQueries.ALL_BENCHMARKS);
        queries.addAll(OOC_EXTRAS);

        Path duckTmpDir = Files.createTempDirectory("duckdb_ooc_tmp_");
        try {
            long maxHeapMB = Runtime.getRuntime().maxMemory() / (1024 * 1024);
            System.out.printf("=== Out-of-Core Larger-Than-Memory Benchmark (SF %s | .duckj=%.1f MB, .duckdb=%.1f MB) ===%n",
                    sfTag, Files.size(duckjFile) / (1024.0 * 1024.0), Files.size(duckdbFile) / (1024.0 * 1024.0));
            System.out.printf("Java: %s | CPUs: %d | MaxHeap: %d MB | J-Pool: %d MB (off-heap) | DuckDB memory_limit: %s%n",
                    System.getProperty("java.version"), threads, maxHeapMB, poolMB, duckMemLimit);
            System.out.println("SIMD: " + SimdKernels.speciesInfo());
            System.out.println();

            System.out.printf("%-19s | %10s | %10s | %8s | %10s | %8s | %s%n",
                    "Query", "J-OOC (ms)", "D-OOC (ms)", "J / D", "Spill (MB)", "Peak MB", "Check");
            System.out.println("-".repeat(86));

            long poolBytes = poolMB > 0 ? poolMB * 1024L * 1024L : 0L;
            long opMemLimitBytes = Math.max(64L * 1024 * 1024, (Runtime.getRuntime().maxMemory() * 3L) / 5L);

            GcSnap gcBefore = GcSnap.capture();
            long overallPeakMB = usedHeapMB();
            int wins = 0;
            double logSum = 0.0;
            long totalSpillBytes = 0L;
            double poolHitPct = 0.0;
            long poolHits = 0, poolMisses = 0, poolEvictions = 0, poolOffHeapMB = 0;

            try (DuckDBJ jdb = DuckDBJ.open(duckjFile, threads, poolBytes);
                 Connection dConn = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath());
                 Statement dSt = dConn.createStatement()) {
                jdb.setMemoryLimitBytes(opMemLimitBytes);
                dSt.execute("PRAGMA threads=" + threads);
                dSt.execute("SET memory_limit='" + duckMemLimit + "'");
                dSt.execute("SET temp_directory='" + duckTmpDir.toAbsolutePath() + "'");

                for (TpchQueries.NamedQuery nq : queries) {
                    jdb.resetSpillStats();
                    List<Object[]> expected = runDuckDbRows(dSt, nq.sql());
                    QueryResult checkRes = jdb.query(nq.sql());
                    checkMatch(nq.name(), expected, checkRes);
                    expected = null;
                    checkRes = null;

                    double[] jTimes = new double[MEASURE_ITERS];
                    double[] dTimes = new double[MEASURE_ITERS];
                    long qPeakMB = usedHeapMB();
                    for (int w = 0; w < WARMUP_ITERS; w++) {
                        jdb.query(nq.sql());
                        drainDuckDb(dSt, nq.sql());
                    }
                    jdb.resetSpillStats();
                    for (int i = 0; i < MEASURE_ITERS; i++) {
                        long t0 = System.nanoTime();
                        jdb.query(nq.sql());
                        jTimes[i] = (System.nanoTime() - t0) / 1e6;
                        qPeakMB = Math.max(qPeakMB, usedHeapMB());
                    }
                    long qSpillBytes = jdb.totalSpilledBytes() / MEASURE_ITERS;
                    totalSpillBytes += jdb.totalSpilledBytes();
                    overallPeakMB = Math.max(overallPeakMB, qPeakMB);

                    for (int i = 0; i < MEASURE_ITERS; i++) {
                        long t0 = System.nanoTime();
                        drainDuckDb(dSt, nq.sql());
                        dTimes[i] = (System.nanoTime() - t0) / 1e6;
                    }
                    Arrays.sort(jTimes);
                    Arrays.sort(dTimes);
                    double jMed = jTimes[MEASURE_ITERS / 2];
                    double dMed = dTimes[MEASURE_ITERS / 2];
                    double ratio = jMed / dMed;
                    if (jMed < dMed) wins++;
                    logSum += Math.log(ratio);

                    System.out.printf("%-19s | %10.2f | %10.2f | %7.2fx | %10.1f | %8d | OK%n",
                            nq.name(), jMed, dMed, ratio, qSpillBytes / (1024.0 * 1024.0), qPeakMB);
                }

                SegmentBufferPool pool = jdb.bufferPool();
                if (pool != null) {
                    poolHits = pool.hits();
                    poolMisses = pool.misses();
                    poolEvictions = pool.evictions();
                    poolOffHeapMB = pool.offHeapBytes() / (1024 * 1024);
                    if (poolHits + poolMisses > 0) {
                        poolHitPct = (100.0 * poolHits) / (poolHits + poolMisses);
                    }
                }
            }

            GcSnap gcAfter = GcSnap.capture();
            double geomean = Math.exp(logSum / queries.size());
            System.out.println("-".repeat(86));
            System.out.printf("SUMMARY: Wins=%d/%d | Geomean=%.2fx | TotalSpill=%.1f MB | PeakHeap=%d MB | GC=%d (%d ms)%n",
                    wins, queries.size(), geomean, totalSpillBytes / (1024.0 * 1024.0),
                    overallPeakMB, gcAfter.count() - gcBefore.count(), gcAfter.timeMs() - gcBefore.timeMs());
            if (poolBytes > 0) {
                System.out.printf("POOL   : offHeap=%d MB | hits=%d, misses=%d (%.1f%% hit), evictions=%d%n",
                        poolOffHeapMB, poolHits, poolMisses, poolHitPct, poolEvictions);
            }
        } finally {
            try (var walk = Files.walk(duckTmpDir)) {
                walk.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                    try { Files.deleteIfExists(p); } catch (Exception ignored) {}
                });
            }
        }
    }

    private static long usedHeapMB() {
        Runtime rt = Runtime.getRuntime();
        return (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024);
    }

    private static void drainDuckDb(Statement st, String sql) throws Exception {
        try (ResultSet rs = st.executeQuery(sql)) {
            int cols = rs.getMetaData().getColumnCount();
            while (rs.next()) {
                for (int c = 1; c <= cols; c++) rs.getObject(c);
            }
        }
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
