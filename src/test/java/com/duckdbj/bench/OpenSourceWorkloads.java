package com.duckdbj.bench;

import com.duckdbj.types.DateUtil;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Deterministic dataset generators and canonical SQL query suites for five popular
 * open-source analytical benchmarks widely used in the DuckDB ecosystem:
 *
 *  1. 1BRC        - Gunnar Morling's One Billion Row Challenge (weather stations, ';'-delimited UTF-8)
 *  2. H2O / DuckDB Labs db-benchmark - GroupBy (G1) & Join (J1) benchmark suites
 *  3. ClickBench  - ClickHouse web analytics 'hits' flat-table OLAP benchmark
 *  4. NYC Taxi    - NYC TLC Yellow/Green Taxi trips + 265-zone spatial lookup joins
 *  5. SSB         - Pat O'Neil's Star Schema Benchmark (Flights 1-4: lineorder + 4 dimensions)
 */
public final class OpenSourceWorkloads {

    public record TableFileSpec(String name, String ddl, String fileName, char delimiter) {}

    public record WorkloadSuite(
            String id,
            String title,
            String originUrl,
            List<TableFileSpec> tables,
            List<TpchQueries.NamedQuery> queries,
            DatasetGenerator generator
    ) {}

    @FunctionalInterface
    public interface DatasetGenerator {
        void generate(Path dir, double scaleFactor) throws IOException;
    }

    private OpenSourceWorkloads() {}

    // =========================================================================
    // 1. One Billion Row Challenge (1BRC - gunnarmorling/1brc)
    // =========================================================================

    private record StationSpec(String name, double meanTemp) {}

    private static final StationSpec[] STATIONS_1BRC = {
            new StationSpec("Abha", 18.0), new StationSpec("Abidjan", 26.0),
            new StationSpec("Abéché", 29.4), new StationSpec("Accra", 26.4),
            new StationSpec("Addis Ababa", 16.0), new StationSpec("Adelaide", 17.3),
            new StationSpec("Aden", 29.1), new StationSpec("Ahvaz", 25.4),
            new StationSpec("Albuquerque", 14.0), new StationSpec("Alexandria", 20.0),
            new StationSpec("Algiers", 18.2), new StationSpec("Alice Springs", 21.0),
            new StationSpec("Almaty", 10.0), new StationSpec("Amsterdam", 10.2),
            new StationSpec("Anadyr", -6.9), new StationSpec("Anchorage", 2.8),
            new StationSpec("Andorra la Vella", 9.8), new StationSpec("Ankara", 12.0),
            new StationSpec("Antananarivo", 17.9), new StationSpec("Arkhangelsk", 1.3),
            new StationSpec("Ashgabat", 17.1), new StationSpec("Astana", 3.5),
            new StationSpec("Athens", 19.2), new StationSpec("Atlanta", 17.0),
            new StationSpec("Auckland", 15.2), new StationSpec("Austin", 20.7),
            new StationSpec("Baghdad", 22.8), new StationSpec("Baku", 15.1),
            new StationSpec("Baltimore", 13.1), new StationSpec("Bamako", 27.8),
            new StationSpec("Bangkok", 28.6), new StationSpec("Barcelona", 18.2),
            new StationSpec("Beijing", 12.9), new StationSpec("Beirut", 20.9),
            new StationSpec("Belgrade", 12.5), new StationSpec("Berlin", 10.3),
            new StationSpec("Bogotá", 13.5), new StationSpec("Boston", 10.9),
            new StationSpec("Brasília", 21.4), new StationSpec("Brisbane", 21.4),
            new StationSpec("Brussels", 10.5), new StationSpec("Bucharest", 10.8),
            new StationSpec("Budapest", 11.3), new StationSpec("Buenos Aires", 17.5),
            new StationSpec("Cairo", 21.4), new StationSpec("Calgary", 4.4),
            new StationSpec(" Cape Town".trim(), 16.7), new StationSpec("Caracas", 21.4),
            new StationSpec("Casablanca", 17.8), new StationSpec("Chicago", 9.8),
            new StationSpec("Chișinău", 10.2), new StationSpec("Colombo", 27.4),
            new StationSpec("Copenhagen", 9.1), new StationSpec("Dakar", 24.0),
            new StationSpec("Dallas", 19.0), new StationSpec("Damascus", 17.0),
            new StationSpec("Dar es Salaam", 25.8), new StationSpec("Darwin", 27.6),
            new StationSpec("Delhi", 25.0), new StationSpec("Denver", 10.4),
            new StationSpec("Detroit", 10.0), new StationSpec("Dhaka", 25.9),
            new StationSpec("Dikson", -11.1), new StationSpec("Djibouti", 29.9),
            new StationSpec("Dublin", 9.8), new StationSpec("Edmonton", 4.2),
            new StationSpec("Fairbanks", -2.3), new StationSpec("Frankfurt", 10.6),
            new StationSpec("Halifax", 7.5), new StationSpec("Hamburg", 9.7),
            new StationSpec("Hanoi", 23.6), new StationSpec("Harare", 18.4),
            new StationSpec("Havana", 25.2), new StationSpec("Helsinki", 5.9),
            new StationSpec("Ho Chi Minh City", 27.4), new StationSpec("Hong Kong", 23.3),
            new StationSpec("Honolulu", 25.4), new StationSpec("Houston", 20.8),
            new StationSpec(" Irkutsk".trim(), 1.0), new StationSpec("Istanbul", 13.9),
            new StationSpec("Jakarta", 26.7), new StationSpec("Jerusalem", 18.3),
            new StationSpec("Johannesburg", 15.5), new StationSpec("Kabul", 12.1),
            new StationSpec("Kampala", 20.0), new StationSpec("Karachi", 26.0),
            new StationSpec("Kathmandu", 18.3), new StationSpec("Khartoum", 29.9),
            new StationSpec("Kiev", 8.4), new StationSpec("Kinshasa", 25.3),
            new StationSpec("Kolkata", 26.7), new StationSpec("Kraków", 9.3),
            new StationSpec("Kuala Lumpur", 27.3), new StationSpec("Kuwait City", 25.7),
            new StationSpec("La Paz", 23.7), new StationSpec("Lagos", 26.8),
            new StationSpec("Lahore", 24.3), new StationSpec("Lima", 19.2),
            new StationSpec("Lisbon", 17.5), new StationSpec("London", 11.3),
            new StationSpec("Los Angeles", 18.6), new StationSpec("Madrid", 15.0),
            new StationSpec("Malmö", 9.2), new StationSpec("Manila", 28.4),
            new StationSpec("Melbourne", 15.1), new StationSpec("Mexico City", 17.5),
            new StationSpec("Miami", 24.9), new StationSpec("Milan", 13.0),
            new StationSpec("Minneapolis", 7.8), new StationSpec("Montréal", 6.8),
            new StationSpec("Moscow", 5.8), new StationSpec("Mumbai", 27.1),
            new StationSpec("Munich", 8.8), new StationSpec("Nairobi", 17.8),
            new StationSpec("New York City", 12.9), new StationSpec("Oslo", 5.7),
            new StationSpec("Ottawa", 6.6), new StationSpec("Paris", 12.3),
            new StationSpec("Prague", 8.4), new StationSpec("Reykjavík", 4.3),
            new StationSpec("Riyadh", 26.0), new StationSpec("Rome", 15.2),
            new StationSpec("São Paulo", 19.7), new StationSpec("Seoul", 12.5),
            new StationSpec("Singapore", 27.0), new StationSpec("Stockholm", 6.6),
            new StationSpec("Sydney", 17.7), new StationSpec("Tokyo", 15.4),
            new StationSpec("Toronto", 9.4), new StationSpec("Tromsø", 2.9),
            new StationSpec("Ürümqi", 7.4), new StationSpec("Vienna", 10.4),
            new StationSpec("Warsaw", 8.5), new StationSpec("Yakutsk", -8.8),
            new StationSpec("Yaoundé", 23.8), new StationSpec("Zürich", 9.3)
    };

    public static final WorkloadSuite SUITE_1BRC = new WorkloadSuite(
            "1brc",
            "One Billion Row Challenge (Weather Stations)",
            "https://github.com/gunnarmorling/1brc",
            List.of(new TableFileSpec(
                    "measurements",
                    "CREATE TABLE measurements (station VARCHAR, temperature DOUBLE)",
                    "measurements.csv",
                    ';')),
            List.of(
                    new TpchQueries.NamedQuery("1BRC_Q1_canonical", """
                            SELECT
                                station,
                                MIN(temperature) AS min_t,
                                AVG(temperature) AS mean_t,
                                MAX(temperature) AS max_t
                            FROM measurements
                            GROUP BY station
                            ORDER BY station
                            """),
                    new TpchQueries.NamedQuery("1BRC_Q2_extremes_having", """
                            SELECT
                                station,
                                COUNT(*) AS readings,
                                AVG(temperature) AS avg_t,
                                MAX(temperature) - MIN(temperature) AS swing
                            FROM measurements
                            GROUP BY station
                            HAVING AVG(temperature) > 26.0 OR AVG(temperature) < 0.0
                            ORDER BY avg_t DESC, station ASC
                            """),
                    new TpchQueries.NamedQuery("1BRC_Q3_subzero_scan", """
                            SELECT
                                COUNT(*) AS subzero_cnt,
                                AVG(temperature) AS subzero_avg,
                                MIN(temperature) AS coldest
                            FROM measurements
                            WHERE temperature < 0.0
                            """),
                    new TpchQueries.NamedQuery("1BRC_Q4_climate_bands", """
                            SELECT
                                CASE
                                    WHEN temperature < 0.0 THEN '1_freezing'
                                    WHEN temperature < 15.0 THEN '2_cool'
                                    WHEN temperature < 28.0 THEN '3_warm'
                                    ELSE '4_hot'
                                END AS band,
                                COUNT(*) AS readings,
                                AVG(temperature) AS avg_t
                            FROM measurements
                            GROUP BY band
                            ORDER BY band
                            """)
            ),
            OpenSourceWorkloads::generate1Brc
    );

    private static void generate1Brc(Path dir, double sf) throws IOException {
        Files.createDirectories(dir);
        int rows = Math.max(50_000, (int) Math.round(10_000_000 * sf));
        Path out = dir.resolve("measurements.csv");
        Random rng = new Random(20240101L);
        int nStations = STATIONS_1BRC.length;

        try (BufferedWriter w = newWriter(out)) {
            StringBuilder sb = new StringBuilder(128);
            for (int i = 0; i < rows; i++) {
                StationSpec st = STATIONS_1BRC[rng.nextInt(nStations)];
                // Fast approximate Gaussian (Irwin-Hall 4-uniform sum centered at 0, sd ~10.0)
                double g = ((rng.nextDouble() + rng.nextDouble() + rng.nextDouble() + rng.nextDouble()) - 2.0) * 17.32;
                int tenths = (int) Math.round((st.meanTemp + g) * 10.0);
                if (tenths < -999) tenths = -999;
                if (tenths > 999) tenths = 999;

                sb.setLength(0);
                sb.append(st.name).append(';');
                appendTenths(sb, tenths);
                sb.append('\n');
                w.write(sb.toString());
            }
        }
    }

    // =========================================================================
    // 2. H2O.ai / DuckDB Labs db-benchmark (duckdblabs/db-benchmark)
    // =========================================================================

    public static final WorkloadSuite SUITE_H2O = new WorkloadSuite(
            "h2o",
            "H2O.ai / DuckDB Labs db-benchmark (GroupBy + Join)",
            "https://github.com/duckdblabs/db-benchmark",
            List.of(
                    new TableFileSpec("h2o_groupby", """
                            CREATE TABLE h2o_groupby (
                                id1 VARCHAR,
                                id2 VARCHAR,
                                id3 VARCHAR,
                                id4 INTEGER,
                                id5 INTEGER,
                                id6 INTEGER,
                                v1 INTEGER,
                                v2 INTEGER,
                                v3 DOUBLE
                            )""", "h2o_groupby.csv", ','),
                    new TableFileSpec("h2o_small", """
                            CREATE TABLE h2o_small (
                                id1 INTEGER,
                                id4 VARCHAR,
                                v2 DOUBLE
                            )""", "h2o_small.csv", ','),
                    new TableFileSpec("h2o_medium", """
                            CREATE TABLE h2o_medium (
                                id1 INTEGER,
                                id2 INTEGER,
                                id4 VARCHAR,
                                id5 VARCHAR,
                                v2 DOUBLE
                            )""", "h2o_medium.csv", ','),
                    new TableFileSpec("h2o_big", """
                            CREATE TABLE h2o_big (
                                id1 INTEGER,
                                id2 INTEGER,
                                id3 INTEGER,
                                id4 VARCHAR,
                                id5 VARCHAR,
                                id6 VARCHAR,
                                v2 DOUBLE
                            )""", "h2o_big.csv", ','),
                    new TableFileSpec("h2o_x", """
                            CREATE TABLE h2o_x (
                                id1 INTEGER,
                                id2 INTEGER,
                                id3 INTEGER,
                                id4 VARCHAR,
                                id5 VARCHAR,
                                id6 VARCHAR,
                                v1 DOUBLE
                            )""", "h2o_x.csv", ',')
            ),
            List.of(
                    new TpchQueries.NamedQuery("H2O_G1_str_lowcard",
                            "SELECT id1, SUM(v1) AS v1 FROM h2o_groupby GROUP BY id1 ORDER BY id1"),
                    new TpchQueries.NamedQuery("H2O_G2_2str_medcard",
                            "SELECT id1, id2, SUM(v1) AS v1 FROM h2o_groupby GROUP BY id1, id2 ORDER BY id1, id2"),
                    new TpchQueries.NamedQuery("H2O_G3_str_highcard",
                            "SELECT id3, SUM(v1) AS v1, AVG(v3) AS v3 FROM h2o_groupby GROUP BY id3 ORDER BY v1 DESC, id3 ASC LIMIT 20"),
                    new TpchQueries.NamedQuery("H2O_G4_int_lowcard_3avg",
                            "SELECT id4, AVG(v1) AS v1, AVG(v2) AS v2, AVG(v3) AS v3 FROM h2o_groupby GROUP BY id4 ORDER BY id4"),
                    new TpchQueries.NamedQuery("H2O_G5_int_highcard_3sum",
                            "SELECT id6, SUM(v1) AS v1, SUM(v2) AS v2, SUM(v3) AS v3 FROM h2o_groupby GROUP BY id6 ORDER BY v3 DESC, id6 ASC LIMIT 20"),
                    new TpchQueries.NamedQuery("H2O_G7_str_range",
                            "SELECT id3, MAX(v1) - MIN(v2) AS range_v1_v2 FROM h2o_groupby GROUP BY id3 ORDER BY range_v1_v2 DESC, id3 ASC LIMIT 20"),
                    new TpchQueries.NamedQuery("H2O_G10_6key_all", """
                            SELECT id1, id2, id3, id4, id5, id6, SUM(v3) AS v3, COUNT(*) AS cnt
                            FROM h2o_groupby
                            GROUP BY id1, id2, id3, id4, id5, id6
                            ORDER BY cnt DESC, id3 ASC, id1 ASC, id2 ASC, id4 ASC, id5 ASC, id6 ASC
                            LIMIT 20
                            """),
                    new TpchQueries.NamedQuery("H2O_J1_small_int",
                            "SELECT COUNT(*) AS cnt, SUM(x.v1) AS sum_v1, SUM(s.v2) AS sum_v2 FROM h2o_x x JOIN h2o_small s ON x.id1 = s.id1"),
                    new TpchQueries.NamedQuery("H2O_J2_medium_int",
                            "SELECT COUNT(*) AS cnt, SUM(x.v1) AS sum_v1, SUM(m.v2) AS sum_v2 FROM h2o_x x JOIN h2o_medium m ON x.id2 = m.id2"),
                    new TpchQueries.NamedQuery("H2O_J4_medium_varchar",
                            "SELECT COUNT(*) AS cnt, SUM(x.v1) AS sum_v1, SUM(m.v2) AS sum_v2 FROM h2o_x x JOIN h2o_medium m ON x.id5 = m.id5"),
                    new TpchQueries.NamedQuery("H2O_J5_big_int",
                            "SELECT COUNT(*) AS cnt, SUM(x.v1) AS sum_v1, SUM(b.v2) AS sum_v2 FROM h2o_x x JOIN h2o_big b ON x.id3 = b.id3")
            ),
            OpenSourceWorkloads::generateH2o
    );

    private static void generateH2o(Path dir, double sf) throws IOException {
        Files.createDirectories(dir);
        int n = Math.max(50_000, (int) Math.round(5_000_000 * sf));
        int k = 100;
        // Keep highCard > 4096 even on small scale factors so non-dictionary string path is exercised
        int highCard = Math.max(5_000, n / k);

        String[] lowIds = new String[k];
        for (int i = 0; i < k; i++) {
            lowIds[i] = String.format(Locale.ROOT, "id%03d", i + 1);
        }
        String[] highIds = new String[highCard];
        for (int i = 0; i < highCard; i++) {
            highIds[i] = String.format(Locale.ROOT, "id%010d", i + 1);
        }

        Random rng = new Random(108L);
        try (BufferedWriter w = newWriter(dir.resolve("h2o_groupby.csv"))) {
            StringBuilder sb = new StringBuilder(128);
            for (int i = 0; i < n; i++) {
                sb.setLength(0);
                sb.append(lowIds[rng.nextInt(k)]).append(',')
                  .append(lowIds[rng.nextInt(k)]).append(',')
                  .append(highIds[rng.nextInt(highCard)]).append(',')
                  .append(1 + rng.nextInt(k)).append(',')
                  .append(1 + rng.nextInt(k)).append(',')
                  .append(1 + rng.nextInt(highCard)).append(',')
                  .append(1 + rng.nextInt(5)).append(',')
                  .append(1 + rng.nextInt(15)).append(',');
                appendCents(sb, rng.nextInt(10_000));
                sb.append('\n');
                w.write(sb.toString());
            }
        }

        // Join tables with H2O's 90% overlap between LHS (1..card) and RHS ((card/10 + 1)..(card + card/10))
        int smallCard = 50;
        int smallShift = smallCard / 10; // 5 -> 90% overlap
        int medCard = Math.max(500, n / 1_000);
        int medShift = medCard / 10;
        int bigCard = Math.max(5_000, n / 5);
        int bigShift = bigCard / 10;

        try (BufferedWriter w = newWriter(dir.resolve("h2o_small.csv"))) {
            StringBuilder sb = new StringBuilder(64);
            for (int i = 1; i <= smallCard; i++) {
                int id1 = i + smallShift;
                sb.setLength(0);
                sb.append(id1).append(",id").append(id1).append(',');
                appendCents(sb, 100 + rng.nextInt(9_900));
                sb.append('\n');
                w.write(sb.toString());
            }
        }

        try (BufferedWriter w = newWriter(dir.resolve("h2o_medium.csv"))) {
            StringBuilder sb = new StringBuilder(96);
            for (int i = 1; i <= medCard; i++) {
                int id1 = 1 + smallShift + rng.nextInt(smallCard);
                int id2 = i + medShift;
                sb.setLength(0);
                sb.append(id1).append(',').append(id2)
                  .append(",id").append(id1).append(",id").append(id2).append(',');
                appendCents(sb, 100 + rng.nextInt(9_900));
                sb.append('\n');
                w.write(sb.toString());
            }
        }

        try (BufferedWriter w = newWriter(dir.resolve("h2o_big.csv"))) {
            StringBuilder sb = new StringBuilder(128);
            for (int i = 1; i <= bigCard; i++) {
                int id1 = 1 + smallShift + rng.nextInt(smallCard);
                int id2 = 1 + medShift + rng.nextInt(medCard);
                int id3 = i + bigShift;
                sb.setLength(0);
                sb.append(id1).append(',').append(id2).append(',').append(id3)
                  .append(",id").append(id1).append(",id").append(id2).append(",id").append(id3).append(',');
                appendCents(sb, 100 + rng.nextInt(9_900));
                sb.append('\n');
                w.write(sb.toString());
            }
        }

        try (BufferedWriter w = newWriter(dir.resolve("h2o_x.csv"))) {
            StringBuilder sb = new StringBuilder(128);
            for (int i = 0; i < n; i++) {
                int id1 = 1 + rng.nextInt(smallCard);
                int id2 = 1 + rng.nextInt(medCard);
                int id3 = 1 + rng.nextInt(bigCard);
                sb.setLength(0);
                sb.append(id1).append(',').append(id2).append(',').append(id3)
                  .append(",id").append(id1).append(",id").append(id2).append(",id").append(id3).append(',');
                appendCents(sb, 100 + rng.nextInt(9_900));
                sb.append('\n');
                w.write(sb.toString());
            }
        }
    }

    // =========================================================================
    // 3. ClickBench Web Analytics (ClickHouse/ClickBench - 'hits' table)
    // =========================================================================

    private static final String[] CB_PHRASES = buildClickBenchPhrases();
    private static final String[] CB_URLS = buildClickBenchUrls();
    private static final String[] CB_TITLES = buildClickBenchTitles();
    private static final String[] CB_REFERERS = {
            "direct",
            "https://www.google.com/search",
            "https://news.ycombinator.com/item",
            "https://github.com/duckdb/duckdb",
            "https://www.reddit.com/r/dataengineering",
            "https://duckdb.org/docs/sql/introduction",
            "https://benchmark.clickhouse.com/",
            "https://stackoverflow.com/questions/tagged/sql"
    };
    private static final String[] CB_PHONE_MODELS = {
            "iPhone15,2", "iPhone14,5", "Pixel8Pro", "SM-S918B", "SM-A546B", "Xiaomi13", "OnePlus11", "iPad14,3"
    };
    private static final int[] CB_WIDTHS = {360, 390, 412, 768, 1280, 1366, 1440, 1536, 1920, 2560, 3840};
    private static final int[] CB_REGIONS = {
            213, 2, 10001, 10174, 225, 187, 157, 149, 983, 54, 43, 35, 65, 172, 193, 208, 77, 88, 99, 120
    };

    private static String[] buildClickBenchPhrases() {
        String[] roots = {
                "duckdb", "clickbench", "java 21 simd", "columnar database", "parquet reader",
                "olap benchmark", "hash join", "vectorized execution", "nyc taxi sql", "tpch sf1",
                "star schema", "weather stations 1brc", "google analytics", "open source bi", "sql optimizer",
                "radix aggregation", "zone maps", "dictionary encoding", "buffer pool lru", "arrow flight"
        };
        String[] suffixes = {
                "tutorial", "performance", "vs duckdb", "github", "benchmark", "docs", "example",
                "download", "architecture", "guide", "2026", "comparison", "memory usage", "csv import", "query"
        };
        List<String> out = new ArrayList<>();
        for (String r : roots) {
            out.add(r);
            for (String s : suffixes) {
                out.add(r + " " + s);
            }
        }
        return out.toArray(new String[0]);
    }

    private static String[] buildClickBenchUrls() {
        String[] list = new String[1024];
        for (int i = 0; i < list.length; i++) {
            if (i % 12 == 0) {
                list[i] = "https://www.google.com/search?q=analytics+topic+" + i;
            } else if (i % 19 == 0) {
                list[i] = "https://blog.example.org/posts/google-cloud-olap-" + i;
            } else {
                list[i] = "https://portal-" + (i & 31) + ".example.com/section/" + (i % 64) + "/page-" + i + ".html";
            }
        }
        return list;
    }

    private static String[] buildClickBenchTitles() {
        String[] list = new String[256];
        for (int i = 0; i < list.length; i++) {
            if (i % 10 == 0) {
                list[i] = "Google Analytics & Open Source Data Insights #" + i;
            } else {
                list[i] = "Portal Article #" + i + " - Real-Time Web Telemetry";
            }
        }
        return list;
    }

    public static final WorkloadSuite SUITE_CLICKBENCH = new WorkloadSuite(
            "clickbench",
            "ClickBench Web Analytics ('hits' Workload)",
            "https://github.com/ClickHouse/ClickBench",
            List.of(new TableFileSpec("hits", """
                    CREATE TABLE hits (
                        WatchID BIGINT,
                        JavaEnable INTEGER,
                        Title VARCHAR,
                        GoodEvent INTEGER,
                        EventDate DATE,
                        CounterID INTEGER,
                        ClientIP INTEGER,
                        RegionID INTEGER,
                        UserID BIGINT,
                        OS INTEGER,
                        UserAgent INTEGER,
                        URL VARCHAR,
                        Referer VARCHAR,
                        IsRefresh INTEGER,
                        ResolutionWidth INTEGER,
                        ResolutionHeight INTEGER,
                        IsMobile INTEGER,
                        MobilePhone INTEGER,
                        MobilePhoneModel VARCHAR,
                        TraficSourceID INTEGER,
                        SearchEngineID INTEGER,
                        SearchPhrase VARCHAR,
                        AdvEngineID INTEGER,
                        IsLink INTEGER,
                        IsDownload INTEGER,
                        DontCountHits INTEGER
                    )""", "hits.tbl", '|')),
            List.of(
                    new TpchQueries.NamedQuery("CB_Q00_count_all",
                            "SELECT COUNT(*) FROM hits"),
                    new TpchQueries.NamedQuery("CB_Q01_adv_filtered",
                            "SELECT COUNT(*) FROM hits WHERE AdvEngineID <> 0"),
                    new TpchQueries.NamedQuery("CB_Q02_multi_agg",
                            "SELECT SUM(AdvEngineID), COUNT(*), AVG(ResolutionWidth) FROM hits"),
                    new TpchQueries.NamedQuery("CB_Q03_avg_userid",
                            "SELECT AVG(UserID) FROM hits"),
                    new TpchQueries.NamedQuery("CB_Q04_uniq_users",
                            "SELECT COUNT(DISTINCT UserID) FROM hits"),
                    new TpchQueries.NamedQuery("CB_Q06_date_bounds",
                            "SELECT MIN(EventDate), MAX(EventDate) FROM hits"),
                    new TpchQueries.NamedQuery("CB_Q07_adv_engines",
                            "SELECT AdvEngineID, COUNT(*) AS c FROM hits WHERE AdvEngineID <> 0 GROUP BY AdvEngineID ORDER BY c DESC, AdvEngineID ASC"),
                    new TpchQueries.NamedQuery("CB_Q08_region_uniq",
                            "SELECT RegionID, COUNT(DISTINCT UserID) AS u FROM hits GROUP BY RegionID ORDER BY u DESC, RegionID ASC LIMIT 10"),
                    new TpchQueries.NamedQuery("CB_Q09_region_mixed",
                            "SELECT RegionID, SUM(AdvEngineID), COUNT(*) AS c, AVG(ResolutionWidth), COUNT(DISTINCT UserID) FROM hits GROUP BY RegionID ORDER BY c DESC, RegionID ASC LIMIT 10"),
                    new TpchQueries.NamedQuery("CB_Q12_top_phrases",
                            "SELECT SearchPhrase, COUNT(*) AS c FROM hits WHERE SearchPhrase <> '' GROUP BY SearchPhrase ORDER BY c DESC, SearchPhrase ASC LIMIT 10"),
                    new TpchQueries.NamedQuery("CB_Q15_top_users",
                            "SELECT UserID, COUNT(*) AS c FROM hits GROUP BY UserID ORDER BY c DESC, UserID ASC LIMIT 10"),
                    new TpchQueries.NamedQuery("CB_Q19_point_userid",
                            "SELECT COUNT(*) FROM hits WHERE UserID = 435090932899640449"),
                    new TpchQueries.NamedQuery("CB_Q20_url_like_google",
                            "SELECT COUNT(*) FROM hits WHERE URL LIKE '%google%'"),
                    new TpchQueries.NamedQuery("CB_Q21_google_min_url",
                            "SELECT SearchPhrase, MIN(URL), COUNT(*) AS c FROM hits WHERE URL LIKE '%google%' AND SearchPhrase <> '' GROUP BY SearchPhrase ORDER BY c DESC, SearchPhrase ASC LIMIT 10"),
                    new TpchQueries.NamedQuery("CB_Q36_counter62_july", """
                            SELECT URL, COUNT(*) AS PageViews
                            FROM hits
                            WHERE CounterID = 62
                              AND EventDate >= '2013-07-01'
                              AND EventDate <= '2013-07-31'
                              AND DontCountHits = 0
                              AND IsRefresh = 0
                              AND URL <> ''
                            GROUP BY URL
                            ORDER BY PageViews DESC, URL ASC
                            LIMIT 10
                            """),
                    new TpchQueries.NamedQuery("CB_Q39_traffic_flow", """
                            SELECT
                                TraficSourceID,
                                SearchEngineID,
                                AdvEngineID,
                                CASE WHEN (SearchEngineID = 0 AND AdvEngineID = 0) THEN Referer ELSE '' END AS Src,
                                URL AS Dst,
                                COUNT(*) AS PageViews
                            FROM hits
                            WHERE CounterID = 62
                              AND EventDate >= '2013-07-01'
                              AND EventDate <= '2013-07-31'
                              AND IsRefresh = 0
                            GROUP BY TraficSourceID, SearchEngineID, AdvEngineID, Src, Dst
                            ORDER BY PageViews DESC, TraficSourceID ASC, SearchEngineID ASC, AdvEngineID ASC, Src ASC, Dst ASC
                            LIMIT 10 OFFSET 50
                            """)
            ),
            OpenSourceWorkloads::generateClickBench
    );

    private static void generateClickBench(Path dir, double sf) throws IOException {
        Files.createDirectories(dir);
        int rows = Math.max(50_000, (int) Math.round(3_000_000 * sf));
        int userPool = Math.max(10_000, rows / 6);
        int baseEpoch = DateUtil.parseDate("2013-06-15"); // spans 2013-06-15 .. 2013-08-15 (62 days)

        String[] datePool = new String[62];
        for (int d = 0; d < datePool.length; d++) {
            datePool[d] = DateUtil.formatDate(baseEpoch + d);
        }

        Random rng = new Random(20130715L);
        try (BufferedWriter w = newWriter(dir.resolve("hits.tbl"))) {
            StringBuilder sb = new StringBuilder(256);
            for (int i = 0; i < rows; i++) {
                long watchId = 5_000_000_000_000_000L + i * 13L;
                int javaEnable = (i & 3) == 0 ? 0 : 1;
                // Chronological progression + 1-day local jitter -> realistic EventDate ZoneMaps
                int dayIdx = Math.min(61, Math.max(0, (int) ((long) i * 62L / rows) + (rng.nextInt(3) - 1)));
                int counterId = (rng.nextInt(4) == 0) ? 62 : (100 + rng.nextInt(250));
                int clientIp = 0x0A000000 + rng.nextInt(200_000);
                int regionId = (rng.nextInt(3) != 0)
                        ? CB_REGIONS[rng.nextInt(6)]
                        : CB_REGIONS[rng.nextInt(CB_REGIONS.length)];

                long userId;
                if (i % 25_000 == 42) {
                    userId = 435090932899640449L; // canonical ClickBench Q19 UserID
                } else if (rng.nextInt(4) == 0) {
                    // Heavy hitters (power-law active users)
                    userId = 100_000_000_000_000L + (rng.nextInt(512) * 7919L);
                } else {
                    userId = 100_000_000_000_000L + (rng.nextInt(userPool) * 7919L);
                }

                int urlIdx = (rng.nextInt(3) == 0) ? rng.nextInt(64) : rng.nextInt(CB_URLS.length);
                String url = CB_URLS[urlIdx];
                String title = CB_TITLES[urlIdx & (CB_TITLES.length - 1)];
                String referer = CB_REFERERS[rng.nextInt(CB_REFERERS.length)];
                int isRefresh = (rng.nextInt(10) == 0) ? 1 : 0;
                int resW = CB_WIDTHS[rng.nextInt(CB_WIDTHS.length)];
                int resH = (resW * 9) / 16;
                int isMobile = (resW <= 412) ? 1 : 0;
                int mobilePhone = isMobile == 1 ? (1 + (i & 7)) : 0;
                String phoneModel = isMobile == 1 ? CB_PHONE_MODELS[i & (CB_PHONE_MODELS.length - 1)] : "";

                boolean hasSearch = rng.nextInt(5) == 0; // 20% search visits
                int searchEngineId = hasSearch ? (1 + rng.nextInt(6)) : 0;
                String searchPhrase = "";
                if (hasSearch) {
                    int pIdx = (rng.nextInt(2) == 0) ? rng.nextInt(32) : rng.nextInt(CB_PHRASES.length);
                    searchPhrase = CB_PHRASES[pIdx];
                }

                int advEngineId = (rng.nextInt(16) == 0) ? (1 + rng.nextInt(24)) : 0;
                int trafficSrc = hasSearch ? 2 : (advEngineId != 0 ? 3 : (rng.nextInt(4) - 1));
                int isLink = (rng.nextInt(5) == 0) ? 1 : 0;
                int isDownload = (rng.nextInt(50) == 0) ? 1 : 0;
                int dontCount = (rng.nextInt(25) == 0) ? 1 : 0;

                sb.setLength(0);
                sb.append(watchId).append('|')
                  .append(javaEnable).append('|')
                  .append(title).append('|')
                  .append(1).append('|')
                  .append(datePool[dayIdx]).append('|')
                  .append(counterId).append('|')
                  .append(clientIp).append('|')
                  .append(regionId).append('|')
                  .append(userId).append('|')
                  .append(1 + (i & 7)).append('|')
                  .append(1 + (i % 12)).append('|')
                  .append(url).append('|')
                  .append(referer).append('|')
                  .append(isRefresh).append('|')
                  .append(resW).append('|')
                  .append(resH).append('|')
                  .append(isMobile).append('|')
                  .append(mobilePhone).append('|')
                  .append(phoneModel).append('|')
                  .append(trafficSrc).append('|')
                  .append(searchEngineId).append('|')
                  .append(searchPhrase).append('|')
                  .append(advEngineId).append('|')
                  .append(isLink).append('|')
                  .append(isDownload).append('|')
                  .append(dontCount).append('\n');
                w.write(sb.toString());
            }
        }
    }

    // =========================================================================
    // 4. NYC TLC Yellow & Green Taxi Benchmark (duckdb/taxi-benchmark + Zones)
    // =========================================================================

    private static final String[] NYC_BOROUGHS = {
            "Manhattan", "Queens", "Brooklyn", "Bronx", "Staten Island", "EWR"
    };
    private static final String[] MANHATTAN_ZONES = {
            "Midtown Center", "Upper East Side North", "Upper East Side South", "Midtown East",
            "Times Sq/Theatre District", "Penn Station/Madison Sq West", "Union Sq", "Chelsea",
            "East Village", "West Village", "Lincoln Square East", "Upper West Side South",
            "Financial District North", "TriBeCa/Civic Center", "Gramercy", "Murray Hill"
    };

    public static final WorkloadSuite SUITE_TAXI = new WorkloadSuite(
            "taxi",
            "NYC TLC Yellow & Green Taxi Rides (+ 265 Spatial Zones)",
            "https://github.com/duckdb/taxi-benchmark",
            List.of(
                    new TableFileSpec("taxi_zones", """
                            CREATE TABLE taxi_zones (
                                location_id INTEGER,
                                borough VARCHAR,
                                zone_name VARCHAR,
                                service_zone VARCHAR
                            )""", "taxi_zones.csv", ','),
                    new TableFileSpec("taxi_trips", """
                            CREATE TABLE taxi_trips (
                                trip_id BIGINT,
                                cab_type VARCHAR,
                                vendor_id VARCHAR,
                                pickup_date DATE,
                                pickup_hour INTEGER,
                                passenger_count INTEGER,
                                trip_distance DOUBLE,
                                distance_miles INTEGER,
                                pu_location_id INTEGER,
                                do_location_id INTEGER,
                                payment_type VARCHAR,
                                fare_amount DOUBLE,
                                tip_amount DOUBLE,
                                tolls_amount DOUBLE,
                                total_amount DOUBLE
                            )""", "taxi_trips.csv", ',')
            ),
            List.of(
                    new TpchQueries.NamedQuery("TAXI_Q1_cab_type",
                            "SELECT cab_type, COUNT(*) AS rides FROM taxi_trips GROUP BY cab_type ORDER BY cab_type"),
                    new TpchQueries.NamedQuery("TAXI_Q2_passenger_fare",
                            "SELECT passenger_count, AVG(total_amount) AS avg_total, COUNT(*) AS rides FROM taxi_trips GROUP BY passenger_count ORDER BY passenger_count"),
                    new TpchQueries.NamedQuery("TAXI_Q3_passenger_year", """
                            SELECT
                                passenger_count,
                                EXTRACT(YEAR FROM pickup_date) AS yr,
                                COUNT(*) AS rides
                            FROM taxi_trips
                            GROUP BY passenger_count, yr
                            ORDER BY yr, passenger_count
                            """),
                    new TpchQueries.NamedQuery("TAXI_Q4_year_dist_cube", """
                            SELECT
                                passenger_count,
                                EXTRACT(YEAR FROM pickup_date) AS yr,
                                distance_miles,
                                COUNT(*) AS rides
                            FROM taxi_trips
                            GROUP BY passenger_count, yr, distance_miles
                            ORDER BY yr ASC, rides DESC, passenger_count ASC, distance_miles ASC
                            LIMIT 20
                            """),
                    new TpchQueries.NamedQuery("TAXI_Q5_top_od_zones", """
                            SELECT
                                pz.borough AS pu_borough,
                                pz.zone_name AS pu_zone,
                                dz.zone_name AS do_zone,
                                COUNT(*) AS trips,
                                AVG(t.total_amount) AS avg_fare,
                                SUM(t.tip_amount) AS total_tips
                            FROM taxi_trips t, taxi_zones pz, taxi_zones dz
                            WHERE t.pu_location_id = pz.location_id
                              AND t.do_location_id = dz.location_id
                              AND t.payment_type = 'CRD'
                            GROUP BY pu_borough, pu_zone, do_zone
                            ORDER BY trips DESC, pu_zone ASC, do_zone ASC
                            LIMIT 15
                            """),
                    new TpchQueries.NamedQuery("TAXI_Q6_airport_rush", """
                            SELECT
                                t.pickup_hour,
                                dz.borough AS dest_borough,
                                COUNT(*) AS trips,
                                AVG(t.trip_distance) AS avg_miles,
                                AVG(t.tip_amount / t.fare_amount) AS avg_tip_ratio
                            FROM taxi_trips t
                            JOIN taxi_zones pz ON t.pu_location_id = pz.location_id
                            JOIN taxi_zones dz ON t.do_location_id = dz.location_id
                            WHERE pz.service_zone = 'Airports'
                              AND t.fare_amount > 0.0
                            GROUP BY t.pickup_hour, dest_borough
                            ORDER BY trips DESC, t.pickup_hour ASC, dest_borough ASC
                            LIMIT 20
                            """)
            ),
            OpenSourceWorkloads::generateTaxi
    );

    private static void generateTaxi(Path dir, double sf) throws IOException {
        Files.createDirectories(dir);
        int trips = Math.max(50_000, (int) Math.round(5_000_000 * sf));

        // 1. 265 authentic NYC TLC taxi zones (IDs 1..265, with 1=Newark, 132=JFK, 138=LaGuardia)
        try (BufferedWriter w = newWriter(dir.resolve("taxi_zones.csv"))) {
            for (int id = 1; id <= 265; id++) {
                String borough;
                String zoneName;
                String serviceZone;
                if (id == 1) {
                    borough = "EWR";
                    zoneName = "Newark Airport";
                    serviceZone = "Airports";
                } else if (id == 132) {
                    borough = "Queens";
                    zoneName = "JFK Airport";
                    serviceZone = "Airports";
                } else if (id == 138) {
                    borough = "Queens";
                    zoneName = "LaGuardia Airport";
                    serviceZone = "Airports";
                } else if (id <= 70) {
                    borough = "Manhattan";
                    zoneName = (id - 2 < MANHATTAN_ZONES.length)
                            ? MANHATTAN_ZONES[id - 2]
                            : ("Manhattan Zone " + id);
                    serviceZone = "Yellow Zone";
                } else if (id <= 145) {
                    borough = "Queens";
                    zoneName = "Queens Zone " + id;
                    serviceZone = "Boro Zone";
                } else if (id <= 210) {
                    borough = "Brooklyn";
                    zoneName = "Brooklyn Zone " + id;
                    serviceZone = "Boro Zone";
                } else if (id <= 250) {
                    borough = "Bronx";
                    zoneName = "Bronx Zone " + id;
                    serviceZone = "Boro Zone";
                } else {
                    borough = "Staten Island";
                    zoneName = "Staten Island Zone " + id;
                    serviceZone = "Boro Zone";
                }
                w.write(id + "," + borough + "," + zoneName + "," + serviceZone + "\n");
            }
        }

        // 2. Taxi trips across 2019-01-01 .. 2024-12-31 (2,192 days)
        int startEpoch = DateUtil.parseDate("2019-01-01");
        int totalDays = 2192;
        String[] datePool = new String[totalDays];
        for (int d = 0; d < totalDays; d++) {
            datePool[d] = DateUtil.formatDate(startEpoch + d);
        }
        String[] payments = {"CRD", "CRD", "CRD", "CSH", "CRD", "CSH", "NOC", "DIS"};
        String[] vendors = {"VTS", "CMT", "DDS"};
        int[] airportIds = {132, 138, 1};

        Random rng = new Random(20241016L);
        try (BufferedWriter w = newWriter(dir.resolve("taxi_trips.csv"))) {
            StringBuilder sb = new StringBuilder(160);
            for (int i = 0; i < trips; i++) {
                boolean isYellow = rng.nextInt(12) != 0; // ~91.7% yellow, ~8.3% green
                String cabType = isYellow ? "yellow" : "green";
                String vendor = vendors[i % 3];
                int dayIdx = Math.min(totalDays - 1, Math.max(0, (int) ((long) i * totalDays / trips) + (rng.nextInt(5) - 2)));
                int hour = (rng.nextInt(3) == 0) ? (7 + rng.nextInt(12)) : rng.nextInt(24);
                int pax = (rng.nextInt(4) != 0) ? (1 + rng.nextInt(2)) : (1 + rng.nextInt(6));

                int puLoc;
                int doLoc;
                int distCents;
                int rRoute = rng.nextInt(20);
                if (rRoute == 0) {
                    // Airport pickup
                    puLoc = airportIds[rng.nextInt(airportIds.length)];
                    doLoc = 2 + rng.nextInt(210);
                    distCents = 800 + rng.nextInt(1600); // 8.00 .. 24.00 miles
                } else if (rRoute <= 14) {
                    // Core Manhattan corridors (2..17)
                    puLoc = 2 + rng.nextInt(16);
                    doLoc = 2 + rng.nextInt(24);
                    distCents = 60 + rng.nextInt(540); // 0.60 .. 6.00 miles
                } else {
                    puLoc = 2 + rng.nextInt(263);
                    doLoc = 2 + rng.nextInt(263);
                    distCents = 120 + rng.nextInt(1200);
                }

                int distMilesRounded = (distCents + 50) / 100;
                String pay = payments[rng.nextInt(payments.length)];
                int fareCents = 350 + (distCents * 280) / 100;
                int tipCents = pay.equals("CRD") ? (fareCents * (12 + rng.nextInt(14))) / 100 : 0;
                int tollCents = (rRoute == 0) ? 694 : 0;
                int totalCents = fareCents + tipCents + tollCents + 130;

                sb.setLength(0);
                sb.append(1_000_000_000L + i).append(',')
                  .append(cabType).append(',')
                  .append(vendor).append(',')
                  .append(datePool[dayIdx]).append(',')
                  .append(hour).append(',')
                  .append(pax).append(',');
                appendCents(sb, distCents);
                sb.append(',').append(distMilesRounded).append(',')
                  .append(puLoc).append(',')
                  .append(doLoc).append(',')
                  .append(pay).append(',');
                appendCents(sb, fareCents);
                sb.append(',');
                appendCents(sb, tipCents);
                sb.append(',');
                appendCents(sb, tollCents);
                sb.append(',');
                appendCents(sb, totalCents);
                sb.append('\n');
                w.write(sb.toString());
            }
        }
    }

    // =========================================================================
    // 5. Star Schema Benchmark (SSB - O'Neil et al., Flights 1-4)
    // =========================================================================

    private static final int[] SSB_NATION_REGIONS = {
            0, 1, 1, 1, 4,
            0, 3, 3, 2, 2,
            4, 4, 2, 4, 0,
            0, 0, 1, 2, 3,
            4, 2, 3, 3, 1
    };

    public static final WorkloadSuite SUITE_SSB = new WorkloadSuite(
            "ssb",
            "Star Schema Benchmark (SSB Flights 1-4)",
            "https://www.cs.umb.edu/~poneil/StarSchemaB.PDF",
            List.of(
                    new TableFileSpec("dwdate", """
                            CREATE TABLE dwdate (
                                d_datekey INTEGER,
                                d_date VARCHAR,
                                d_year INTEGER,
                                d_yearmonthnum INTEGER,
                                d_weeknuminyear INTEGER
                            )""", "dwdate.tbl", '|'),
                    new TableFileSpec("customer", """
                            CREATE TABLE customer (
                                c_custkey INTEGER,
                                c_name VARCHAR,
                                c_city VARCHAR,
                                c_nation VARCHAR,
                                c_region VARCHAR,
                                c_mktsegment VARCHAR
                            )""", "customer.tbl", '|'),
                    new TableFileSpec("supplier", """
                            CREATE TABLE supplier (
                                s_suppkey INTEGER,
                                s_name VARCHAR,
                                s_city VARCHAR,
                                s_nation VARCHAR,
                                s_region VARCHAR
                            )""", "supplier.tbl", '|'),
                    new TableFileSpec("part", """
                            CREATE TABLE part (
                                p_partkey INTEGER,
                                p_name VARCHAR,
                                p_mfgr VARCHAR,
                                p_category VARCHAR,
                                p_brand VARCHAR,
                                p_color VARCHAR,
                                p_size INTEGER
                            )""", "part.tbl", '|'),
                    new TableFileSpec("lineorder", """
                            CREATE TABLE lineorder (
                                lo_orderkey INTEGER,
                                lo_linenumber INTEGER,
                                lo_custkey INTEGER,
                                lo_partkey INTEGER,
                                lo_suppkey INTEGER,
                                lo_orderdate INTEGER,
                                lo_quantity INTEGER,
                                lo_extendedprice INTEGER,
                                lo_discount INTEGER,
                                lo_revenue INTEGER,
                                lo_supplycost INTEGER
                            )""", "lineorder.tbl", '|')
            ),
            List.of(
                    new TpchQueries.NamedQuery("SSB_Q1_1_flight1", """
                            SELECT SUM(lo_extendedprice * lo_discount) AS revenue
                            FROM lineorder, dwdate
                            WHERE lo_orderdate = d_datekey
                              AND d_year = 1993
                              AND lo_discount BETWEEN 1 AND 3
                              AND lo_quantity < 25
                            """),
                    new TpchQueries.NamedQuery("SSB_Q1_3_flight1", """
                            SELECT SUM(lo_extendedprice * lo_discount) AS revenue
                            FROM lineorder, dwdate
                            WHERE lo_orderdate = d_datekey
                              AND d_weeknuminyear = 6
                              AND d_year = 1994
                              AND lo_discount BETWEEN 5 AND 7
                              AND lo_quantity BETWEEN 26 AND 35
                            """),
                    new TpchQueries.NamedQuery("SSB_Q2_1_flight2", """
                            SELECT SUM(lo_revenue) AS lo_revenue, d_year, p_brand
                            FROM lineorder, dwdate, part, supplier
                            WHERE lo_orderdate = d_datekey
                              AND lo_partkey = p_partkey
                              AND lo_suppkey = s_suppkey
                              AND p_category = 'MFGR#12'
                              AND s_region = 'AMERICA'
                            GROUP BY d_year, p_brand
                            ORDER BY d_year, p_brand
                            """),
                    new TpchQueries.NamedQuery("SSB_Q3_1_flight3", """
                            SELECT c_nation, s_nation, d_year, SUM(lo_revenue) AS revenue
                            FROM customer, lineorder, supplier, dwdate
                            WHERE lo_custkey = c_custkey
                              AND lo_suppkey = s_suppkey
                              AND lo_orderdate = d_datekey
                              AND c_region = 'ASIA'
                              AND s_region = 'ASIA'
                              AND d_year >= 1992
                              AND d_year <= 1997
                            GROUP BY c_nation, s_nation, d_year
                            ORDER BY d_year ASC, revenue DESC, c_nation ASC, s_nation ASC
                            """),
                    new TpchQueries.NamedQuery("SSB_Q4_1_flight4", """
                            SELECT d_year, c_nation, SUM(lo_revenue - lo_supplycost) AS profit
                            FROM dwdate, customer, supplier, part, lineorder
                            WHERE lo_custkey = c_custkey
                              AND lo_suppkey = s_suppkey
                              AND lo_partkey = p_partkey
                              AND lo_orderdate = d_datekey
                              AND c_region = 'AMERICA'
                              AND s_region = 'AMERICA'
                              AND (p_mfgr = 'MFGR#1' OR p_mfgr = 'MFGR#2')
                            GROUP BY d_year, c_nation
                            ORDER BY d_year, c_nation
                            """),
                    new TpchQueries.NamedQuery("SSB_Q4_3_flight4", """
                            SELECT d_year, s_city, p_brand, SUM(lo_revenue - lo_supplycost) AS profit
                            FROM dwdate, customer, supplier, part, lineorder
                            WHERE lo_custkey = c_custkey
                              AND lo_suppkey = s_suppkey
                              AND lo_partkey = p_partkey
                              AND lo_orderdate = d_datekey
                              AND c_region = 'AMERICA'
                              AND s_nation = 'UNITED STATES'
                              AND (d_year = 1997 OR d_year = 1998)
                              AND p_category = 'MFGR#14'
                            GROUP BY d_year, s_city, p_brand
                            ORDER BY d_year, s_city, p_brand
                            """)
            ),
            OpenSourceWorkloads::generateSsb
    );

    private static void generateSsb(Path dir, double sf) throws IOException {
        Files.createDirectories(dir);
        int nCust = Math.max(1_500, (int) Math.round(30_000 * sf));
        int nSupp = Math.max(200, (int) Math.round(2_000 * sf));
        int nPart = Math.max(10_000, (int) Math.round(200_000 * sf));
        int nLineOrder = Math.max(60_000, (int) Math.round(6_000_000 * sf));

        // 1. dwdate: 1992-01-01 .. 1998-12-31 (2,557 days)
        int startEpoch = DateUtil.parseDate("1992-01-01");
        int endEpoch = DateUtil.parseDate("1998-12-31");
        int numDates = endEpoch - startEpoch + 1;
        int[] dateKeys = new int[numDates];

        try (BufferedWriter w = newWriter(dir.resolve("dwdate.tbl"))) {
            int dayOfYear = 0;
            int prevYear = -1;
            for (int i = 0; i < numDates; i++) {
                int ep = startEpoch + i;
                int yr = DateUtil.extractYear(ep);
                int mo = DateUtil.extractMonth(ep);
                int dy = DateUtil.extractDay(ep);
                if (yr != prevYear) {
                    dayOfYear = 1;
                    prevYear = yr;
                } else {
                    dayOfYear++;
                }
                int dateKey = yr * 10_000 + mo * 100 + dy;
                int ym = yr * 100 + mo;
                int week = ((dayOfYear - 1) / 7) + 1;
                dateKeys[i] = dateKey;
                w.write(dateKey + "|" + DateUtil.formatDate(ep) + "|" + yr + "|" + ym + "|" + week + "\n");
            }
        }

        // Precompute SSB city codes ("UNITED KI1", "UNITED ST0".."UNITED ST9", etc.)
        String[][] nationCities = new String[TpchDataGenerator.NATIONS.length][10];
        for (int n = 0; n < TpchDataGenerator.NATIONS.length; n++) {
            String nat = TpchDataGenerator.NATIONS[n];
            String prefix = nat.length() >= 9 ? nat.substring(0, 9) : String.format(Locale.ROOT, "%-9s", nat);
            for (int c = 0; c < 10; c++) {
                nationCities[n][c] = prefix + c;
            }
        }

        Random rng = new Random(19930101L);

        // 2. customer
        try (BufferedWriter w = newWriter(dir.resolve("customer.tbl"))) {
            StringBuilder sb = new StringBuilder(128);
            for (int k = 1; k <= nCust; k++) {
                int natIdx = rng.nextInt(TpchDataGenerator.NATIONS.length);
                String nation = TpchDataGenerator.NATIONS[natIdx];
                String region = TpchDataGenerator.REGIONS[SSB_NATION_REGIONS[natIdx]];
                String city = nationCities[natIdx][rng.nextInt(10)];
                String seg = TpchDataGenerator.MKT_SEGMENTS[rng.nextInt(TpchDataGenerator.MKT_SEGMENTS.length)];
                sb.setLength(0);
                sb.append(k).append("|Customer#").append(k).append('|')
                  .append(city).append('|').append(nation).append('|')
                  .append(region).append('|').append(seg).append('\n');
                w.write(sb.toString());
            }
        }

        // 3. supplier
        try (BufferedWriter w = newWriter(dir.resolve("supplier.tbl"))) {
            StringBuilder sb = new StringBuilder(128);
            for (int k = 1; k <= nSupp; k++) {
                int natIdx = rng.nextInt(TpchDataGenerator.NATIONS.length);
                String nation = TpchDataGenerator.NATIONS[natIdx];
                String region = TpchDataGenerator.REGIONS[SSB_NATION_REGIONS[natIdx]];
                String city = nationCities[natIdx][rng.nextInt(10)];
                sb.setLength(0);
                sb.append(k).append("|Supplier#").append(k).append('|')
                  .append(city).append('|').append(nation).append('|')
                  .append(region).append('\n');
                w.write(sb.toString());
            }
        }

        // 4. part (MFGR#1..5, category MFGR#11..55, brand MFGR#1101..5540)
        String[] colors = {"almond", "blue", "coral", "green", "ivory", "metallic", "navy", "red", "silver", "yellow"};
        try (BufferedWriter w = newWriter(dir.resolve("part.tbl"))) {
            StringBuilder sb = new StringBuilder(128);
            for (int k = 1; k <= nPart; k++) {
                int m = 1 + rng.nextInt(5);
                int cat = m * 10 + (1 + rng.nextInt(5));
                int brand = cat * 100 + (1 + rng.nextInt(40));
                sb.setLength(0);
                sb.append(k).append("|Part#").append(k)
                  .append("|MFGR#").append(m)
                  .append("|MFGR#").append(cat)
                  .append("|MFGR#").append(brand).append('|')
                  .append(colors[rng.nextInt(colors.length)]).append('|')
                  .append(1 + rng.nextInt(50)).append('\n');
                w.write(sb.toString());
            }
        }

        // 5. lineorder (bounded integer prices so extendedprice * discount never overflows int32)
        try (BufferedWriter w = newWriter(dir.resolve("lineorder.tbl"))) {
            StringBuilder sb = new StringBuilder(128);
            int orderKey = 1;
            int lineNum = 0;
            int linesInOrder = 4;
            int orderCust = 1 + rng.nextInt(nCust);
            int orderDateIdx = 0;

            for (int i = 0; i < nLineOrder; i++) {
                if (lineNum >= linesInOrder) {
                    orderKey++;
                    lineNum = 0;
                    linesInOrder = 1 + rng.nextInt(7);
                    orderCust = 1 + rng.nextInt(nCust);
                    orderDateIdx = Math.min(numDates - 1,
                            Math.max(0, (int) ((long) i * numDates / nLineOrder) + (rng.nextInt(7) - 3)));
                }
                lineNum++;
                int partKey = 1 + rng.nextInt(nPart);
                int suppKey = 1 + rng.nextInt(nSupp);
                int qty = 1 + rng.nextInt(50);
                int unitPrice = 900 + (partKey % 1100); // 900..1999 -> max extPrice = 99,950 (x10 = 999,500 << INT_MAX)
                int extPrice = qty * unitPrice;
                int discount = rng.nextInt(11); // 0..10
                int revenue = (extPrice * (100 - discount)) / 100;
                int supplyCost = (unitPrice * 60) / 100;

                sb.setLength(0);
                sb.append(orderKey).append('|')
                  .append(lineNum).append('|')
                  .append(orderCust).append('|')
                  .append(partKey).append('|')
                  .append(suppKey).append('|')
                  .append(dateKeys[orderDateIdx]).append('|')
                  .append(qty).append('|')
                  .append(extPrice).append('|')
                  .append(discount).append('|')
                  .append(revenue).append('|')
                  .append(supplyCost).append('\n');
                w.write(sb.toString());
            }
        }
    }

    // =========================================================================
    // Registry & Fast Formatting Helpers
    // =========================================================================

    public static final List<WorkloadSuite> ALL_SUITES = List.of(
            SUITE_1BRC,
            SUITE_H2O,
            SUITE_CLICKBENCH,
            SUITE_TAXI,
            SUITE_SSB
    );

    public static WorkloadSuite findSuite(String id) {
        for (WorkloadSuite s : ALL_SUITES) {
            if (s.id().equalsIgnoreCase(id)) {
                return s;
            }
        }
        throw new IllegalArgumentException("Unknown open-source benchmark suite '" + id
                + "'. Available: 1brc, h2o, clickbench, taxi, ssb, all");
    }

    private static BufferedWriter newWriter(Path path) throws IOException {
        return new BufferedWriter(
                Files.newBufferedWriter(path, StandardCharsets.UTF_8),
                1 << 20 // 1 MB write buffer
        );
    }

    private static void appendTenths(StringBuilder sb, int tenths) {
        if (tenths < 0) {
            sb.append('-');
            tenths = -tenths;
        }
        sb.append(tenths / 10).append('.').append(tenths % 10);
    }

    private static void appendCents(StringBuilder sb, int cents) {
        if (cents < 0) {
            sb.append('-');
            cents = -cents;
        }
        sb.append(cents / 100).append('.');
        int rem = cents % 100;
        if (rem < 10) sb.append('0');
        sb.append(rem);
    }
}
