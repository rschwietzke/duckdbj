package com.duckdbj.bench;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.storage.ColumnSegment;
import com.duckdbj.storage.disk.ColumnCodec;
import com.duckdbj.storage.disk.SegmentBufferPool;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.SimdKernels;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Comprehensive JDK 21 benchmark harness for DuckDBJ vs DuckDB C++:
 *  - Mode "codec": Bit-unpacking microbenchmark (Legacy branching+alloc vs Branchless Scalar+Scratch vs AVX-512 SIMD+Scratch)
 *  - Mode "agg":   Group-by cardinality & thread-scaling sweep (8 to 1,000,000 groups, 1-key & 2-key)
 *  - Mode "disk1": Persistent SF 1.0 (.duckj vs .duckdb) across Cold, Stream (0MB), Pool-64MB, Pool-256MB, Cached, DuckDB-128MB, DuckDB-Warm + GC & pool stats
 *  - Mode "disk5": Persistent SF 5.0 (30M rows, 4.1GB raw) across Cold, Stream (0MB), Pool-512MB, Pool-1536MB, DuckDB-512MB, DuckDB-Warm + GC & pool stats
 *  - Mode "xmx5":  Low-memory stress test on SF 5.0 (30M rows) under tight -Xmx heap limits
 */
public final class DeepDiveBenchmarkRunner {

    public static void main(String[] args) throws Exception {
        String mode = args.length > 0 ? args[0] : "all";
        System.out.println("Java: " + System.getProperty("java.version")
                + " (" + System.getProperty("java.vm.name") + ")"
                + " | CPUs: " + Runtime.getRuntime().availableProcessors()
                + " | MaxHeap: " + (Runtime.getRuntime().maxMemory() / (1024 * 1024)) + " MB");
        System.out.println("SIMD: " + SimdKernels.speciesInfo());
        System.out.println();

        switch (mode) {
            case "codec" -> runCodecMicrobench();
            case "agg" -> runAggCardinalitySweep();
            case "disk1" -> runDiskSuite(1.0);
            case "disk5" -> runDiskSuite(5.0);
            case "xmx5" -> runLowHeapStressSf5();
            case "all" -> {
                runCodecMicrobench();
                runAggCardinalitySweep();
                runDiskSuite(1.0);
                runDiskSuite(5.0);
            }
            default -> throw new IllegalArgumentException("Unknown mode: " + mode);
        }
    }

    // =========================================================================
    // 1. Codec Bit-Unpacking Microbenchmark
    // =========================================================================
    private static void runCodecMicrobench() {
        final int rows = 122_880; // exact DuckDBJ RowGroup size
        final int blocks = 64;    // 7,864,320 values per iteration
        final int warmup = 15;
        final int iters = 25;
        Random rng = new Random(42);

        System.out.println("=== 1. ColumnCodec Bit-Unpacking Microbenchmark (122,880 rows x 64 blocks = 7.86M values/pass) ===");
        System.out.printf("%-26s | %4s | %11s | %11s | %11s | %10s | %9s%n",
                "Encoding / Column Profile", "Bits", "Legacy-Alloc", "Scalar+Scr", "SIMD+Scr", "Decoded GB/s", "Speedup");
        System.out.println("-".repeat(102));

        int[] intWidths = {3, 6, 12, 16, 20, 24};
        String[] intLabels = {
                "FOR_INT (linenumber)",
                "FOR_INT (low-range)",
                "FOR_DATE (shipdate ~12b)",
                "FOR_INT (suppkey ~16b)",
                "FOR_INT (partkey ~20b)",
                "FOR_INT (orderkey ~24b)"
        };
        for (int idx = 0; idx < intWidths.length; idx++) {
            int bw = intWidths[idx];
            int maxDelta = (1 << bw) - 1;
            ColumnSegment.Builder b = new ColumnSegment.Builder(DataType.INTEGER, rows);
            for (int i = 0; i < rows; i++) {
                b.appendInt(1000 + (i == 0 ? 0 : (i == 1 ? maxDelta : rng.nextInt(maxDelta + 1))));
            }
            ColumnSegment seg = b.build();
            ColumnCodec.EncodedBlock enc = ColumnCodec.encode(seg);
            byte[] padded = Arrays.copyOf(enc.bytes(), enc.bytes().length + 64);
            int rawLen = enc.bytes().length;
            ColumnSegment.DecodeScratch scratch = new ColumnSegment.DecodeScratch();

            // Warmup all 3 paths
            long sink = 0;
            for (int w = 0; w < warmup; w++) {
                for (int blk = 0; blk < blocks; blk++) {
                    sink += legacyDecodeForInt(padded, rawLen, rows)[rows - 1];
                    sink += ColumnCodec.decode(DataType.INTEGER, rows, seg.zoneMap, enc.tag(), padded, rawLen, scratch, false).intData[rows - 1];
                    sink += ColumnCodec.decode(DataType.INTEGER, rows, seg.zoneMap, enc.tag(), padded, rawLen, scratch, true).intData[rows - 1];
                }
            }

            double legMs = medianMs(iters, () -> {
                long s = 0;
                for (int blk = 0; blk < blocks; blk++) s += legacyDecodeForInt(padded, rawLen, rows)[rows - 1];
                return s;
            });
            double scMs = medianMs(iters, () -> {
                long s = 0;
                for (int blk = 0; blk < blocks; blk++) {
                    s += ColumnCodec.decode(DataType.INTEGER, rows, seg.zoneMap, enc.tag(), padded, rawLen, scratch, false).intData[rows - 1];
                }
                return s;
            });
            double simdMs = medianMs(iters, () -> {
                long s = 0;
                for (int blk = 0; blk < blocks; blk++) {
                    s += ColumnCodec.decode(DataType.INTEGER, rows, seg.zoneMap, enc.tag(), padded, rawLen, scratch, true).intData[rows - 1];
                }
                return s;
            });
            if (sink == 0x123456789L) System.out.println(sink);

            double totalValues = (double) rows * blocks;
            double decodedBytes = totalValues * 4.0;
            double legMrows = (totalValues / 1e6) / (legMs / 1000.0);
            double scMrows = (totalValues / 1e6) / (scMs / 1000.0);
            double simdMrows = (totalValues / 1e6) / (simdMs / 1000.0);
            double simdGBs = (decodedBytes / 1e9) / (simdMs / 1000.0);

            System.out.printf("%-26s | %4d | %7.0f M/s | %7.0f M/s | %7.0f M/s | %7.2f GB/s | %7.2fx%n",
                    intLabels[idx], bw, legMrows, scMrows, simdMrows, simdGBs, legMs / simdMs);
        }

        // Decimal doubles: scale=1 (l_quantity, 6b), scale=100 (l_discount 4b, l_extendedprice 17b, wide price 24b)
        int[][] decSpecs = {{1, 6}, {100, 4}, {100, 17}, {100, 24}};
        String[] decLabels = {
                "DEC_DBL s=1 (quantity)",
                "DEC_DBL s=100 (discount)",
                "DEC_DBL s=100 (extprice)",
                "DEC_DBL s=100 (wide 24b)"
        };
        for (int idx = 0; idx < decSpecs.length; idx++) {
            int scale = decSpecs[idx][0];
            int bw = decSpecs[idx][1];
            long maxDelta = (1L << bw) - 1L;
            ColumnSegment.Builder b = new ColumnSegment.Builder(DataType.DOUBLE, rows);
            for (int i = 0; i < rows; i++) {
                long delta = (i == 0) ? 0L : (i == 1 ? maxDelta : rng.nextInt((int) maxDelta + 1));
                b.appendDouble((100L + delta) / (double) scale);
            }
            ColumnSegment seg = b.build();
            ColumnCodec.EncodedBlock enc = ColumnCodec.encode(seg);
            byte[] padded = Arrays.copyOf(enc.bytes(), enc.bytes().length + 64);
            int rawLen = enc.bytes().length;
            ColumnSegment.DecodeScratch scratch = new ColumnSegment.DecodeScratch();

            double sinkD = 0;
            for (int w = 0; w < warmup; w++) {
                for (int blk = 0; blk < blocks; blk++) {
                    sinkD += legacyDecodeDecimalDouble(padded, rawLen, rows)[rows - 1];
                    sinkD += ColumnCodec.decode(DataType.DOUBLE, rows, seg.zoneMap, enc.tag(), padded, rawLen, scratch, false).doubleData[rows - 1];
                    sinkD += ColumnCodec.decode(DataType.DOUBLE, rows, seg.zoneMap, enc.tag(), padded, rawLen, scratch, true).doubleData[rows - 1];
                }
            }

            double legMs = medianMs(iters, () -> {
                long s = 0;
                for (int blk = 0; blk < blocks; blk++) s += (long) legacyDecodeDecimalDouble(padded, rawLen, rows)[rows - 1];
                return s;
            });
            double scMs = medianMs(iters, () -> {
                long s = 0;
                for (int blk = 0; blk < blocks; blk++) {
                    s += (long) ColumnCodec.decode(DataType.DOUBLE, rows, seg.zoneMap, enc.tag(), padded, rawLen, scratch, false).doubleData[rows - 1];
                }
                return s;
            });
            double simdMs = medianMs(iters, () -> {
                long s = 0;
                for (int blk = 0; blk < blocks; blk++) {
                    s += (long) ColumnCodec.decode(DataType.DOUBLE, rows, seg.zoneMap, enc.tag(), padded, rawLen, scratch, true).doubleData[rows - 1];
                }
                return s;
            });
            if (sinkD == -123456.789) System.out.println(sinkD);

            double totalValues = (double) rows * blocks;
            double decodedBytes = totalValues * 8.0;
            double legMrows = (totalValues / 1e6) / (legMs / 1000.0);
            double scMrows = (totalValues / 1e6) / (scMs / 1000.0);
            double simdMrows = (totalValues / 1e6) / (simdMs / 1000.0);
            double simdGBs = (decodedBytes / 1e9) / (simdMs / 1000.0);

            System.out.printf("%-26s | %4d | %7.0f M/s | %7.0f M/s | %7.0f M/s | %7.2f GB/s | %7.2fx%n",
                    decLabels[idx], bw, legMrows, scMrows, simdMrows, simdGBs, legMs / simdMs);
        }
        System.out.println();
    }

    private static int[] legacyDecodeForInt(byte[] raw, int rawLen, int n) {
        ByteBuffer bb = ByteBuffer.wrap(raw, 0, rawLen).order(ByteOrder.LITTLE_ENDIAN);
        int min = bb.getInt();
        int bw = bb.get() & 0xFF;
        int[] out = new int[n];
        if (bw == 0) {
            Arrays.fill(out, min);
            return out;
        }
        int words = (int) (((long) n * bw + 63L) >>> 6);
        long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
        long cur = bb.getLong();
        int wordsRead = 1;
        int bitPos = 0;
        for (int i = 0; i < n; i++) {
            long val;
            if (bitPos + bw <= 64) {
                val = (cur >>> bitPos) & mask;
                bitPos += bw;
                if (bitPos == 64 && wordsRead < words) {
                    cur = bb.getLong();
                    wordsRead++;
                    bitPos = 0;
                }
            } else {
                int loBits = 64 - bitPos;
                long lo = cur >>> bitPos;
                cur = bb.getLong();
                wordsRead++;
                int hiBits = bw - loBits;
                long hi = cur & ((1L << hiBits) - 1L);
                val = (lo | (hi << loBits)) & mask;
                bitPos = hiBits;
            }
            out[i] = min + (int) val;
        }
        return out;
    }

    private static double[] legacyDecodeDecimalDouble(byte[] raw, int rawLen, int n) {
        ByteBuffer bb = ByteBuffer.wrap(raw, 0, rawLen).order(ByteOrder.LITTLE_ENDIAN);
        long min = bb.getLong();
        double dScale = bb.getInt();
        int bw = bb.get() & 0xFF;
        double[] out = new double[n];
        if (bw == 0) {
            Arrays.fill(out, min / dScale);
            return out;
        }
        int words = (int) (((long) n * bw + 63L) >>> 6);
        long mask = (bw == 64) ? -1L : ((1L << bw) - 1L);
        long cur = bb.getLong();
        int wordsRead = 1;
        int bitPos = 0;
        for (int i = 0; i < n; i++) {
            long val;
            if (bitPos + bw <= 64) {
                val = (cur >>> bitPos) & mask;
                bitPos += bw;
                if (bitPos == 64 && wordsRead < words) {
                    cur = bb.getLong();
                    wordsRead++;
                    bitPos = 0;
                }
            } else {
                int loBits = 64 - bitPos;
                long lo = cur >>> bitPos;
                cur = bb.getLong();
                wordsRead++;
                int hiBits = bw - loBits;
                long hi = cur & ((1L << hiBits) - 1L);
                val = (lo | (hi << loBits)) & mask;
                bitPos = hiBits;
            }
            out[i] = (min + val) / dScale;
        }
        return out;
    }

    // =========================================================================
    // 2. Aggregation Cardinality & Thread-Scaling Sweep (SF 1.0 lineitem, 6M rows)
    // =========================================================================
    private static void runAggCardinalitySweep() throws Exception {
        int threads = Runtime.getRuntime().availableProcessors();
        Path dataDir = Path.of("target", "tpch_sf1");
        Path lineitemTbl = dataDir.resolve("lineitem.tbl");
        if (!Files.exists(lineitemTbl)) {
            TpchDataGenerator.generate(dataDir, 1.0);
        }

        System.out.println("=== 2. Aggregation Cardinality & Parallel Scaling Sweep (SF 1.0 lineitem: 6.0M rows in memory) ===");
        TpchDataGenerator.TableSpec liSpec = TpchDataGenerator.TABLES.stream()
                .filter(t -> t.name().equals("lineitem")).findFirst().orElseThrow();

        try (DuckDBJ jdb = new DuckDBJ(threads);
             Connection dconn = DriverManager.getConnection("jdbc:duckdb:")) {
            jdb.execute(liSpec.ddl());
            jdb.loadCsv("lineitem", lineitemTbl, '|', false);
            try (Statement st = dconn.createStatement()) {
                st.execute("PRAGMA threads=" + threads);
                st.execute(liSpec.ddl());
                st.execute("COPY lineitem FROM '" + lineitemTbl.toAbsolutePath() + "' (DELIMITER '|', HEADER false)");
            }

            System.out.printf("%-34s | %9s | %9s | %8s | %9s | %9s | %8s%n",
                    "Grouping Workload (6.0M rows)", "J-1T (ms)", "J-4T (ms)", "J-Speed", "D-1T (ms)", "D-4T (ms)", "J4 / D4");
            System.out.println("-".repeat(100));

            String[][] specs = {
                    {"1-Int: l_linenumber (7 grps)",
                            "SELECT l_linenumber, SUM(l_extendedprice) AS s FROM lineitem GROUP BY l_linenumber ORDER BY s DESC LIMIT 10"},
                    {"1-Date: l_shipdate (~2.5K grps)",
                            "SELECT l_shipdate, SUM(l_extendedprice) AS s FROM lineitem GROUP BY l_shipdate ORDER BY s DESC LIMIT 10"},
                    {"1-Int: l_suppkey (10K grps)",
                            "SELECT l_suppkey, SUM(l_extendedprice) AS s FROM lineitem GROUP BY l_suppkey ORDER BY s DESC LIMIT 10"},
                    {"2-Int: suppkey,linenum (70K grps)",
                            "SELECT l_suppkey, l_linenumber, SUM(l_extendedprice) AS s FROM lineitem GROUP BY l_suppkey, l_linenumber ORDER BY s DESC LIMIT 10"},
                    {"1-Int: l_partkey (200K grps)",
                            "SELECT l_partkey, SUM(l_extendedprice) AS s FROM lineitem GROUP BY l_partkey ORDER BY s DESC LIMIT 10"},
                    {"2-Int: partkey,linenum (~1.26M)",
                            "SELECT l_partkey, l_linenumber, SUM(l_extendedprice) AS s FROM lineitem GROUP BY l_partkey, l_linenumber ORDER BY s DESC LIMIT 10"},
                    {"1-Int: l_orderkey (1.5M grps)",
                            "SELECT l_orderkey, SUM(l_extendedprice) AS s FROM lineitem GROUP BY l_orderkey ORDER BY s DESC LIMIT 10"},
                    {"3-Int: order,ship,line (~6.0M)",
                            "SELECT l_orderkey, l_shipdate, l_linenumber, SUM(l_extendedprice) AS s FROM lineitem GROUP BY l_orderkey, l_shipdate, l_linenumber ORDER BY s DESC LIMIT 10"}
            };

            jdb.setSimdEnabled(true);
            for (String[] sp : specs) {
                String label = sp[0];
                String sql = sp[1];
                System.gc();
                double j1 = benchJ(jdb, sql, 1, 3, 7);
                System.gc();
                double j4 = benchJ(jdb, sql, threads, 3, 7);
                double d1 = benchD(dconn, sql, 1, 3, 7);
                double d4 = benchD(dconn, sql, threads, 3, 7);
                System.out.printf("%-34s | %9.2f | %9.2f | %7.2fx | %9.2f | %9.2f | %7.2fx%n",
                        label, j1, j4, j1 / j4, d1, d4, j4 / d4);
            }
        }
        System.out.println();
    }

    // =========================================================================
    // 3. Persistent .duckj vs .duckdb + Bounded LRU Buffer Pools + GC Metrics
    // =========================================================================
    private static void runDiskSuite(double sf) throws Exception {
        int threads = Runtime.getRuntime().availableProcessors();
        String sfTag = (sf == Math.rint(sf)) ? String.valueOf((int) sf) : String.valueOf(sf);
        Path duckjFile = Path.of("target", "tpch_sf" + sfTag + ".duckj");
        Path duckdbFile = Path.of("target", "tpch_sf" + sfTag + ".duckdb");
        if (!Files.exists(duckjFile) || !Files.exists(duckdbFile)) {
            DiskBenchmarkRunner.main(new String[]{sfTag});
        }

        boolean isSf1 = sf <= 1.5;
        int warmup = isSf1 ? 3 : 2;
        int iters = isSf1 ? 7 : 5;
        long poolSmallBytes = isSf1 ? 64L * 1024 * 1024 : 512L * 1024 * 1024;
        long poolLargeBytes = isSf1 ? 256L * 1024 * 1024 : 1536L * 1024 * 1024;
        String poolSmallLabel = isSf1 ? "J-64MB" : "J-512MB";
        String poolLargeLabel = isSf1 ? "J-256MB" : "J-1.5GB";
        String duckBoundedPragma = isSf1 ? "128MB" : "512MB";
        String duckBoundedLabel = isSf1 ? "D-128MB" : "D-512MB";

        System.out.printf("=== Persistent Storage & Bounded Buffer Pool Benchmark (SF %s | .duckj=%.1f MB, .duckdb=%.1f MB) ===%n",
                sfTag, Files.size(duckjFile) / (1024.0 * 1024.0), Files.size(duckdbFile) / (1024.0 * 1024.0));

        if (isSf1) {
            System.out.printf("%-19s | %7s | %7s | %8s | %8s | %8s | %8s | %8s | %8s | %5s%n",
                    "Query", "J-Cold", "D-Cold", "J-Stream", poolSmallLabel, poolLargeLabel, "J-Cache", duckBoundedLabel, "D-Warm", "Check");
            System.out.println("-".repeat(112));
        } else {
            System.out.printf("%-19s | %7s | %7s | %8s | %8s | %8s | %8s | %8s | %5s%n",
                    "Query", "J-Cold", "D-Cold", "J-Stream", poolSmallLabel, poolLargeLabel, duckBoundedLabel, "D-Warm", "Check");
            System.out.println("-".repeat(101));
        }

        GcSnapshot gcBeforeStream;
        GcSnapshot gcAfterStream;
        double[] jColdArr = new double[TpchQueries.ALL_BENCHMARKS.size()];
        double[] dColdArr = new double[TpchQueries.ALL_BENCHMARKS.size()];
        double[] jStreamArr = new double[TpchQueries.ALL_BENCHMARKS.size()];
        double[] jSmallArr = new double[TpchQueries.ALL_BENCHMARKS.size()];
        double[] jLargeArr = new double[TpchQueries.ALL_BENCHMARKS.size()];
        double[] jCacheArr = new double[TpchQueries.ALL_BENCHMARKS.size()];
        double[] dBoundArr = new double[TpchQueries.ALL_BENCHMARKS.size()];
        double[] dWarmArr = new double[TpchQueries.ALL_BENCHMARKS.size()];

        // Phase A: Parity check + Cold-open latency
        try (DuckDBJ jVerify = DuckDBJ.open(duckjFile, threads, 0L);
             Connection dConn = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath());
             Statement dSt = dConn.createStatement()) {
            dSt.execute("PRAGMA threads=" + threads);
            for (int qi = 0; qi < TpchQueries.ALL_BENCHMARKS.size(); qi++) {
                TpchQueries.NamedQuery nq = TpchQueries.ALL_BENCHMARKS.get(qi);
                List<Object[]> expected = runDuckDbRows(dSt, nq.sql());
                checkMatch(nq.name(), expected, jVerify.query(nq.sql()));
                jColdArr[qi] = coldJ(duckjFile, threads, nq.sql());
                dColdArr[qi] = coldD(duckdbFile, threads, nq.sql());
            }
        }

        // Phase B: J-Stream (0 MB pool) isolated with GC & live-heap tracking
        System.gc();
        Thread.sleep(50);
        long streamBaseHeapMB = usedHeapMB();
        gcBeforeStream = GcSnapshot.capture();
        long streamPeakUsedMB = streamBaseHeapMB;
        try (DuckDBJ jStream = DuckDBJ.open(duckjFile, threads, 0L)) {
            for (int qi = 0; qi < TpchQueries.ALL_BENCHMARKS.size(); qi++) {
                TpchQueries.NamedQuery nq = TpchQueries.ALL_BENCHMARKS.get(qi);
                jStreamArr[qi] = benchDiskJ(jStream, nq.sql(), warmup, iters);
                streamPeakUsedMB = Math.max(streamPeakUsedMB, usedHeapMB());
            }
        }
        gcAfterStream = GcSnapshot.capture();
        System.gc();
        Thread.sleep(50);
        long streamAfterGcHeapMB = usedHeapMB();

        // Phase C: J-Pool-Small (64 MB at SF1, 512 MB at SF5)
        System.gc();
        GcSnapshot gcBeforeSmall = GcSnapshot.capture();
        long smallUsedBytes;
        long smallHits, smallMisses, smallEvictions;
        try (DuckDBJ jSmall = DuckDBJ.open(duckjFile, threads, poolSmallBytes)) {
            SegmentBufferPool pool = jSmall.bufferPool();
            for (int qi = 0; qi < TpchQueries.ALL_BENCHMARKS.size(); qi++) {
                TpchQueries.NamedQuery nq = TpchQueries.ALL_BENCHMARKS.get(qi);
                jSmallArr[qi] = benchDiskJ(jSmall, nq.sql(), warmup, iters);
            }
            smallUsedBytes = pool.usedBytes();
            smallHits = pool.hits();
            smallMisses = pool.misses();
            smallEvictions = pool.evictions();
        }
        GcSnapshot gcAfterSmall = GcSnapshot.capture();

        // Phase D: J-Pool-Large (256 MB at SF1, 1536 MB at SF5)
        System.gc();
        GcSnapshot gcBeforeLarge = GcSnapshot.capture();
        long largeUsedBytes;
        long largeHits, largeMisses, largeEvictions;
        try (DuckDBJ jLarge = DuckDBJ.open(duckjFile, threads, poolLargeBytes)) {
            SegmentBufferPool pool = jLarge.bufferPool();
            for (int qi = 0; qi < TpchQueries.ALL_BENCHMARKS.size(); qi++) {
                TpchQueries.NamedQuery nq = TpchQueries.ALL_BENCHMARKS.get(qi);
                jLargeArr[qi] = benchDiskJ(jLarge, nq.sql(), warmup, iters);
            }
            largeUsedBytes = pool.usedBytes();
            largeHits = pool.hits();
            largeMisses = pool.misses();
            largeEvictions = pool.evictions();
        }
        GcSnapshot gcAfterLarge = GcSnapshot.capture();

        // Phase E: J-Cached (unbounded, SF 1.0 only)
        long fullCacheLiveMB = 0;
        if (isSf1) {
            System.gc();
            long before = usedHeapMB();
            try (DuckDBJ jCache = DuckDBJ.open(duckjFile, threads, true)) {
                for (int qi = 0; qi < TpchQueries.ALL_BENCHMARKS.size(); qi++) {
                    TpchQueries.NamedQuery nq = TpchQueries.ALL_BENCHMARKS.get(qi);
                    jCacheArr[qi] = benchDiskJ(jCache, nq.sql(), warmup, iters);
                }
                System.gc();
                Thread.sleep(50);
                fullCacheLiveMB = Math.max(0, usedHeapMB() - before);
            }
        }

        // Phase F: DuckDB bounded memory_limit & DuckDB default warm
        System.gc();
        try (Connection dBound = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath());
             Statement stB = dBound.createStatement()) {
            stB.execute("PRAGMA threads=" + threads);
            stB.execute("PRAGMA memory_limit='" + duckBoundedPragma + "'");
            for (int qi = 0; qi < TpchQueries.ALL_BENCHMARKS.size(); qi++) {
                dBoundArr[qi] = benchDiskD(stB, TpchQueries.ALL_BENCHMARKS.get(qi).sql(), warmup, iters);
            }
        }
        try (Connection dWarm = DriverManager.getConnection("jdbc:duckdb:" + duckdbFile.toAbsolutePath());
             Statement stW = dWarm.createStatement()) {
            stW.execute("PRAGMA threads=" + threads);
            for (int qi = 0; qi < TpchQueries.ALL_BENCHMARKS.size(); qi++) {
                dWarmArr[qi] = benchDiskD(stW, TpchQueries.ALL_BENCHMARKS.get(qi).sql(), warmup, iters);
            }
        }

        for (int qi = 0; qi < TpchQueries.ALL_BENCHMARKS.size(); qi++) {
            String name = TpchQueries.ALL_BENCHMARKS.get(qi).name();
            if (isSf1) {
                System.out.printf("%-19s | %7.2f | %7.2f | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f |    OK%n",
                        name, jColdArr[qi], dColdArr[qi], jStreamArr[qi], jSmallArr[qi], jLargeArr[qi],
                        jCacheArr[qi], dBoundArr[qi], dWarmArr[qi]);
            } else {
                System.out.printf("%-19s | %7.2f | %7.2f | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f |    OK%n",
                        name, jColdArr[qi], dColdArr[qi], jStreamArr[qi], jSmallArr[qi], jLargeArr[qi],
                        dBoundArr[qi], dWarmArr[qi]);
            }
        }

        System.out.println("\n--- Memory, Buffer Pool & GC Telemetry (SF " + sfTag + ", across all "
                + (TpchQueries.ALL_BENCHMARKS.size() * (warmup + iters)) + " query executions per mode) ---");
        System.out.printf("J-Stream (0 MB pool) : baseHeap=%d MB, postGcHeap=%d MB, maxObservedHeap=%d MB | GC count=%d, GC pause=%d ms%n",
                streamBaseHeapMB, streamAfterGcHeapMB, streamPeakUsedMB,
                gcAfterStream.count - gcBeforeStream.count, gcAfterStream.timeMs - gcBeforeStream.timeMs);
        System.out.printf("%-20s : poolUsed=%.1f / %.1f MB | hits=%d, misses=%d (%.1f%% hit), evictions=%d | GC count=%d, GC pause=%d ms%n",
                poolSmallLabel, smallUsedBytes / (1024.0 * 1024.0), poolSmallBytes / (1024.0 * 1024.0),
                smallHits, smallMisses, 100.0 * smallHits / Math.max(1, smallHits + smallMisses), smallEvictions,
                gcAfterSmall.count - gcBeforeSmall.count, gcAfterSmall.timeMs - gcBeforeSmall.timeMs);
        System.out.printf("%-20s : poolUsed=%.1f / %.1f MB | hits=%d, misses=%d (%.1f%% hit), evictions=%d | GC count=%d, GC pause=%d ms%n",
                poolLargeLabel, largeUsedBytes / (1024.0 * 1024.0), poolLargeBytes / (1024.0 * 1024.0),
                largeHits, largeMisses, 100.0 * largeHits / Math.max(1, largeHits + largeMisses), largeEvictions,
                gcAfterLarge.count - gcBeforeLarge.count, gcAfterLarge.timeMs - gcBeforeLarge.timeMs);
        if (isSf1) {
            System.out.printf("J-Cache (unbounded)  : retained decoded segments ~%d MB live heap%n", fullCacheLiveMB);
        }
        System.out.println();
    }

    // =========================================================================
    // 4. Low-Memory JVM Stress Test on SF 5.0 (30M rows, 4.1 GB raw)
    // =========================================================================
    private static void runLowHeapStressSf5() throws Exception {
        int threads = Runtime.getRuntime().availableProcessors();
        Path duckjFile = Path.of("target", "tpch_sf5.duckj");
        long maxHeapMB = Runtime.getRuntime().maxMemory() / (1024 * 1024);
        System.out.println("=== Low-Memory Stress Test on SF 5.0 (30.0M lineitem rows, 4.1 GB raw) under MaxHeap=" + maxHeapMB + " MB ===");
        GcSnapshot g0 = GcSnapshot.capture();
        try (DuckDBJ db = DuckDBJ.open(duckjFile, threads, 0L)) {
            for (TpchQueries.NamedQuery nq : TpchQueries.ALL_BENCHMARKS) {
                long t0 = System.nanoTime();
                QueryResult res = db.query(nq.sql());
                double ms = (System.nanoTime() - t0) / 1e6;
                System.out.printf("%-20s | %8.2f ms | rows=%6d | usedHeap=%4d / %4d MB%n",
                        nq.name(), ms, res.rowCount(), usedHeapMB(), maxHeapMB);
            }
        }
        GcSnapshot g1 = GcSnapshot.capture();
        System.out.printf("Completed all 11 SF 5.0 queries under MaxHeap=%d MB! Total GC count=%d, GC pause=%d ms%n",
                maxHeapMB, g1.count - g0.count, g1.timeMs - g0.timeMs);
    }

    // =========================================================================
    // Helpers
    // =========================================================================
    @FunctionalInterface
    private interface LongWork {
        long run();
    }

    private static double medianMs(int iters, LongWork work) {
        double[] times = new double[iters];
        long sink = 0;
        for (int i = 0; i < iters; i++) {
            long t0 = System.nanoTime();
            sink ^= work.run();
            times[i] = (System.nanoTime() - t0) / 1e6;
        }
        if (sink == 0x7FFFFFFFFFFFFFFFL) System.out.print("");
        Arrays.sort(times);
        return times[iters / 2];
    }

    private static double benchJ(DuckDBJ db, String sql, int threads, int warmup, int iters) {
        db.setThreads(threads);
        for (int i = 0; i < warmup; i++) db.query(sql);
        double[] times = new double[iters];
        for (int i = 0; i < iters; i++) {
            long t0 = System.nanoTime();
            db.query(sql);
            times[i] = (System.nanoTime() - t0) / 1e6;
        }
        Arrays.sort(times);
        return times[iters / 2];
    }

    private static double benchD(Connection conn, String sql, int threads, int warmup, int iters) throws Exception {
        try (Statement st = conn.createStatement()) {
            st.execute("PRAGMA threads=" + threads);
            return benchDiskD(st, sql, warmup, iters);
        }
    }

    private static double benchDiskJ(DuckDBJ db, String sql, int warmup, int iters) {
        for (int i = 0; i < warmup; i++) db.query(sql);
        double[] times = new double[iters];
        for (int i = 0; i < iters; i++) {
            long t0 = System.nanoTime();
            db.query(sql);
            times[i] = (System.nanoTime() - t0) / 1e6;
        }
        Arrays.sort(times);
        return times[iters / 2];
    }

    private static double benchDiskD(Statement st, String sql, int warmup, int iters) throws Exception {
        for (int i = 0; i < warmup; i++) {
            try (ResultSet rs = st.executeQuery(sql)) {
                while (rs.next()) {}
            }
        }
        double[] times = new double[iters];
        for (int i = 0; i < iters; i++) {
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
        return times[iters / 2];
    }

    private static double coldJ(Path file, int threads, String sql) throws Exception {
        long t0 = System.nanoTime();
        try (DuckDBJ db = DuckDBJ.open(file, threads, 0L)) {
            db.query(sql);
        }
        return (System.nanoTime() - t0) / 1e6;
    }

    private static double coldD(Path file, int threads, String sql) throws Exception {
        long t0 = System.nanoTime();
        try (Connection c = DriverManager.getConnection("jdbc:duckdb:" + file.toAbsolutePath());
             Statement st = c.createStatement()) {
            st.execute("PRAGMA threads=" + threads);
            try (ResultSet rs = st.executeQuery(sql)) {
                int cols = rs.getMetaData().getColumnCount();
                while (rs.next()) {
                    for (int col = 1; col <= cols; col++) rs.getObject(col);
                }
            }
        }
        return (System.nanoTime() - t0) / 1e6;
    }

    private static long usedHeapMB() {
        Runtime rt = Runtime.getRuntime();
        return (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024);
    }

    private record GcSnapshot(long count, long timeMs) {
        static GcSnapshot capture() {
            long c = 0, t = 0;
            for (GarbageCollectorMXBean bean : ManagementFactory.getGarbageCollectorMXBeans()) {
                long bc = bean.getCollectionCount();
                long bt = bean.getCollectionTime();
                if (bc > 0) c += bc;
                if (bt > 0) t += bt;
            }
            return new GcSnapshot(c, t);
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
