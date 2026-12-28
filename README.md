# DuckDBJ

A vectorized, columnar, morsel-driven analytical SQL engine written in **pure Java 21** with **zero runtime dependencies**. Built to explore how close idiomatic JVM engineering (primitive columnar arrays, Java 21 Vector API AVX-512 SIMD, dictionary encoding, zone maps, subset-DP join ordering, Bloom filters, parallel hash joins, bounded two-phase 64-way radix aggregation, scan-resistant Clock-LRU buffer management, and compressed persistent `.duckj` storage) can get to real C++ DuckDB (`org.duckdb:duckdb_jdbc:2.0.1.0`).

## Architecture

- **Types & Vectors** (`com.duckdbj.types`, `com.duckdbj.vector`)
  - 2048-row `DataChunk` batches with `SelectionVector` late materialization and `ValidityMask` (`allValid` fast path).
  - Primitive columnar vectors (`IntColumnVector`, `LongColumnVector`, `DoubleColumnVector`, `BooleanColumnVector`) and dual-mode `StringColumnVector` (flat UTF-8 byte arena + dictionary encoding).
  - `SimdKernels` using Java 21's Vector API (`jdk.incubator.vector`, AVX-512 16-lane `int` / 8-lane `double` on this host):
    - Dense SIMD comparisons, range filters, and `FMA` reductions with all-zero/all-ones mask fast paths.
    - **AVX-512 `vpermb` + `vpsrlvd` SIMD bit-unpacking** (`unpackIntBitpack`, `unpackDoubleDecimalBitpack`) with precomputed 16-lane/8-lane byte-permute tables (`1..25` bits) and 4×-unrolled branchless `VarHandle` `LONG_LE` fallbacks (**26–44 GB/s** decoded on 1 core).
  - Zero-allocation Howard Hinnant `DateUtil` representing SQL `DATE` as `int` epoch days.
- **In-Memory & Persistent Storage** (`com.duckdbj.storage`, `com.duckdbj.storage.disk`)
  - Immutable `RowGroup`s (`122,880` rows = 60 chunks) of flat primitive `ColumnSegment`s with per-segment min/max `ZoneMap`s.
  - Lock-free parallel `Table.Appender` and `ColumnSegment.Builder` with zero-allocation ASCII `String` scratch encoding, automatic per-segment `VARCHAR` dictionary encoding (`≤ 4,096` distinct values) with automatic fallback to contiguous UTF-8 byte arenas on high-cardinality strings, and lazy `findDictCode` lookup.
  - Parallel zero-allocation byte-buffer `CsvLoader` splitting large files across worker threads on newline boundaries.
  - **Single-file compressed `.duckj` format & Buffer Manager** (`ColumnCodec`, `SegmentBufferPool`, `DuckFileWriter`, `DuckFileReader`):
    - Encodings: `CONSTANT` (0-byte payload), `FOR_BITPACK` (Frame-of-Reference + bit-packing for `INTEGER`/`DATE`), lossless IEEE-754 bit-exact `DOUBLE_DECIMAL_BITPACK` (scale `1` or `100` + FoR + bit-packing), `DICT_BITPACK`, `FLAT_STRING` (bit-packed lengths + raw UTF-8 bytes), and `RAW` (little-endian fallback + optional null bitset).
    - Footer-resident `ZoneMap`s (zero disk I/O during planning/pruning) and lock-free positional `FileChannel.read(buf, pos)` (`pread`) with `+64`-byte SIMD guard-padded thread-local I/O scratch.
    - **Zero-allocation streaming scans** via per-column `ColumnSegment.DecodeScratch` (`DuckDBJ.open(file, threads, 0L)` — queries 4.1 GB / 30M-row datasets inside a `-Xmx512m` heap).
    - **Bounded Second-Chance Clock-LRU `SegmentBufferPool`** (`DuckDBJ.open(file, threads, bufferPoolBytes)`) with lock-free `O(1)` slot hits and **scan-resistant column-wise working-set admission** in `TableScanSource` (pins filter and narrow key columns up to 70% of the pool on oversized fact scans while streaming wide payload columns via `DecodeScratch`, eliminating cyclic LRU thrashing and Old-Gen GC churn).
- **SQL Frontend & Optimizer** (`com.duckdbj.sql`, `com.duckdbj.plan`)
  - Hand-rolled lexer, recursive-descent parser, and sealed AST (`SELECT`, `DISTINCT`, `FROM` with aliases/comma joins/`INNER|LEFT|RIGHT|FULL|CROSS JOIN`/derived subqueries, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY` with `NULLS FIRST|LAST`, `LIMIT`/`OFFSET`, `CREATE/DROP TABLE`, `INSERT`, `EXPLAIN`).
  - `Binder` supporting 3-valued logic, `GROUP BY` and `ORDER BY` aliases, implicit numeric promotions, aggregates (`SUM`, `AVG`, `COUNT(*)`, `COUNT`, `MIN`, `MAX`), `COALESCE`/`NULLIF`, `DATE +/- INTERVAL`, `EXTRACT`, `CAST`, `CASE`, `BETWEEN`, `LIKE`, `IN`, `IS NULL`.
  - Cost-based `Optimizer`: constant folding, conjunctive predicate pushdown, equivalence-class propagation, exact bottom-up **subset-DP join ordering** (`n ≤ 10`, greedy fallback for `n > 10`) using `ZoneMap`-derived NDV and equivalence-class deduplication, top-down projection pruning, and `Limit(Sort)` → `TopN` rewrite.
- **Execution Engine** (`com.duckdbj.exec`, `com.duckdbj.api`)
  - Push-based, morsel-driven `PipelineExecutor` over `RowGroup` morsels with thread-local operator and sink states.
  - `TableScanSource` with `ZoneMap` skipping, all-match bypassing, range-predicate fusion, selectivity ordering, late materialization, lazy disk-block decoding, and dictionary-code filter pushdown.
  - `HashJoinBuildSink` / `HashJoinTable` / `HashJoinProbeOperator`:
    - Parallel zero-reallocation build buffer merging and disjoint-bucket linking (`n ≥ 32,768`).
    - `DIRECT_INT` `O(1)` direct-indexed array mode (`≤ 16×` range density, `≤ 16M` slots) for unique `INTEGER`/`DATE` keys, plus `INT_KEY`, packed 2×`int` `LONG_KEY`, and `GENERAL` modes with 64-bit word Bloom + min/max range pre-filtering and outer-join support.
  - `HashAggregateSink`:
    - Scalar SIMD fast path and 1-/2-column dictionary-encoded string direct-lookup fast paths (zero hashing on Q1, M3, Q5).
    - **Bounded Two-Phase 64-Way Radix Aggregation** (`AdaptiveRadixState`) for all multi-threaded keyed aggregations (`ONE_INT`, `TWO_INT`, `THREE_INT`, `STR_INT`, general): L2-resident pre-aggregation up to `16,384` groups, then 64-way radix scattering through bounded `2,048`-row ring buffers (`~8 MB` fixed across 4 threads) flushing into 64 lock-striped partition tables with fused `SUM(DOUBLE)` probe+accumulate loops.
  - Bounded binary-heap `TopNSink` and primitive-index `SortSink`.
- **Correctness Verification** (`src/test`)
  - Unit tests covering all 32 SIMD bit-unpacking bit-widths, bit-exact `DOUBLE_DECIMAL_BITPACK` round-trips, bounded Clock-LRU eviction & scan-resistant admission, and high-cardinality mixed-`NULL` radix aggregation (`SqlAndEngineUnitTest`).
  - 44 multi-mode TPC-H SF 0.05 parity checks (`DuckDbCrossCheckTest`), **11 DuckDB SQLLogicTest `.test` suites** × 4 execution modes (`SqlLogicSuiteTest`), and **162 randomized SQL queries × 5 modes = 810 differential fuzzer executions** verified directly against DuckDB C++ (`DuckDbDifferentialFuzzerTest`).

## Build & Run

Requires **Java 21** and **Maven 3.9+** (`jdk.incubator.vector` is used for SIMD kernels; test dependencies are JUnit 5 and `duckdb_jdbc:2.0.1.0`).

```bash
# Run full test suite (unit, cross-checks, 11 SQLLogicTest suites, 810 differential fuzzer runs)
mvn test

# Build test classpath once
CP="target/classes:target/test-classes:$(mvn -q dependency:build-classpath -Dmdep.outputFile=/dev/stdout -DincludeScope=test)"

# 1. In-memory TPC-H SF 1.0 benchmark vs real DuckDB C++
java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" com.duckdbj.bench.BenchmarkRunner 1.0

# 2. Deep-dive suite: SIMD codec microbench, 7-to-6M group-by sweep, SF 1.0 & SF 5.0 bounded buffer pools, -Xmx512m stress
java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" com.duckdbj.bench.DeepDiveBenchmarkRunner codec
java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" com.duckdbj.bench.DeepDiveBenchmarkRunner agg
java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" com.duckdbj.bench.DeepDiveBenchmarkRunner disk1
java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" com.duckdbj.bench.DeepDiveBenchmarkRunner disk5
java --add-modules jdk.incubator.vector -Xmx512m -cp "$CP" com.duckdbj.bench.DeepDiveBenchmarkRunner xmx5

# 3. Pure programmatic write benchmark (zero disk read: numeric, redundant strings, unique strings)
java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" com.duckdbj.bench.WriteBenchmarkRunner
```

## Benchmark Results (vs DuckDB C++ 2.0.1.0 on JDK 21)

Measured on Linux x86_64, 4 vCPUs (Intel Xeon Platinum 8581C, AVX-512), 15 GiB RAM, OpenJDK 21.0.13. Every query at SF 0.05, SF 1.0, and SF 5.0 passed exact parity checks (`OK`) against DuckDB C++.

### 1. In-Memory SF 1.0 (`806.5 MB` raw, `lineitem`: `5,996,074` rows, 5w/11m median ms)

DuckDBJ is faster than C++ DuckDB (`Best J4 / D4 < 1.00×`) on **10 of 11** queries:

| Query | DuckDBJ 1T-Sc | DuckDBJ 4T-Sc | DuckDBJ 4T-SIMD | DuckDB 1T | DuckDB 4T | Best J4 / D4 | Parity |
|-------|--------------:|--------------:|----------------:|----------:|----------:|-------------:|:------:|
| `M1_scan_sum` | 3.74 | **1.53** | 1.62 | 6.81 | 2.64 | **0.58×** | OK |
| `M2_filter_sum` | 27.51 | 7.96 | **6.56** | 23.08 | 7.20 | **0.91×** | OK |
| `M3_group_lowcard` | 24.79 | **7.62** | 7.94 | 136.39 | 37.41 | **0.20×** | OK |
| `M4_group_highcard` | 199.65 | 44.43 | **40.05** | 169.19 | 68.18 | **0.59×** | OK |
| `M5_hash_join` | 33.17 | 16.21 | **14.79** | 98.95 | 43.31 | **0.34×** | OK |
| `M6_like_filter` | 7.64 | 3.90 | **2.51** | 6.21 | 4.63 | **0.54×** | OK |
| `TPCH_Q1` | 137.28 | **39.01** | 44.31 | 231.44 | 61.39 | **0.64×** | OK |
| `TPCH_Q6` | 26.45 | 12.42 | **7.39** | 25.23 | 8.13 | **0.91×** | OK |
| `TPCH_Q3` | 53.51 | **20.13** | 27.80 | 42.86 | 20.55 | **0.98×** | OK |
| `TPCH_Q5` | 64.30 | **21.28** | 23.77 | 52.01 | 22.36 | **0.95×** | OK |
| `TPCH_Q9` | 257.38 | **88.00** | 88.91 | 229.51 | 69.92 | 1.26× | OK |

### 2. Persistent Compressed Storage & Bounded Buffer Pools (`.duckj` vs `.duckdb`)

#### File Size, Ingest & Open Latency

| Scale Factor | Raw `.tbl` | `.duckj` | `.duckdb` | Ingest (J / D) | Open Latency (J / D) |
|--------------|-----------:|---------:|----------:|---------------:|---------------------:|
| **SF 1.0** (6.0M `lineitem`) | 806.5 MB | **130.8 MB (6.17×)** | 133.3 MB (6.05×) | **3.67 s** / 5.55 s (0.66×) | **3.74 ms** / 12.40 ms |
| **SF 5.0** (30.0M `lineitem`) | 4,104.5 MB | 672.3 MB (6.11×) | **655.8 MB (6.26×)** | 20.34 s / **19.24 s** (1.06×) | **7.51 ms** / 14.55 ms |

#### SF 1.0 Persistent Queries (median ms, 3w/7m)

| Query | J-Cold | D-Cold | J-Stream (`0 MB`) | J-Pool `64 MB` | J-Pool `256 MB` | J-Cached | DuckDB `128 MB` | DuckDB Warm | Parity |
|-------|-------:|-------:|------------------:|---------------:|----------------:|---------:|----------------:|------------:|:------:|
| `M1_scan_sum` | 9.88 | 6.60 | 3.56 | 2.13 | **1.40** | **1.17** | 4.54 | 4.43 | OK |
| `M2_filter_sum` | 28.45 | 22.22 | 14.33 | 12.05 | **10.90** | **6.58** | 14.11 | 12.21 | OK |
| `M3_group_lowcard` | 23.34 | 18.46 | 25.36 | **10.18** | **11.27** | **8.45** | 16.14 | 14.53 | OK |
| `M4_group_highcard` | **74.31** | 102.87 | **57.89** | **46.96** | **51.31** | **47.47** | 158.97 | 61.58 | OK |
| `M5_hash_join` | 93.44 | 59.84 | **20.21** | **20.57** | **17.06** | **17.83** | 52.55 | 43.29 | OK |
| `M6_like_filter` | 24.46 | 9.48 | **5.90** | **3.55** | **2.33** | **4.14** | 7.33 | 6.61 | OK |
| `TPCH_Q1` | 108.40 | 46.86 | 50.82 | 54.32 | 40.89 | 40.88 | 33.25 | 32.41 | OK |
| `TPCH_Q6` | 17.32 | 16.89 | 14.73 | 11.74 | **7.61** | **8.73** | 11.69 | 11.30 | OK |
| `TPCH_Q3` | 117.91 | 41.24 | 31.55 | **25.77** | **28.64** | 24.08 | 30.40 | 28.70 | OK |
| `TPCH_Q5` | 104.50 | 49.06 | 31.44 | 27.24 | **23.70** | **21.42** | 34.71 | 25.02 | OK |
| `TPCH_Q9` | 147.46 | 86.01 | 104.87 | 92.62 | 84.83 | 91.66 | 92.69 | 73.29 | OK |

*SF 1.0 Telemetry (110 query runs/mode)*: `J-Stream` retains `3 MB` post-GC heap (`106 ms` total GC); `J-64MB` achieves a **93.9% hit rate** (`132 ms` GC); `J-256MB` achieves a **96.0% hit rate** (`114 ms` GC) vs `374 MB` retained in unbounded `J-Cached`.

#### SF 5.0 Persistent Queries (`29,993,335` `lineitem` rows, `4.1 GB` raw, median ms, 2w/5m)

| Query | J-Cold | D-Cold | J-Stream (`0 MB`) | J-Pool `512 MB` | J-Pool `1.5 GB` | DuckDB `512 MB` | DuckDB Warm | J-512MB / D-512MB | Parity |
|-------|-------:|-------:|------------------:|----------------:|----------------:|----------------:|------------:|------------------:|:------:|
| `M1_scan_sum` | **27.03** | 31.96 | **16.04** | **10.35** | **5.81** | 20.06 | 16.99 | **0.52×** | OK |
| `M2_filter_sum` | 71.10 | 54.61 | 55.58 | 55.45 | **41.60** | 51.47 | 48.34 | 1.08× | OK |
| `M3_group_lowcard` | 86.93 | 82.09 | **42.74** | **38.75** | **38.31** | 62.69 | 58.71 | **0.62×** | OK |
| `M4_group_highcard` | **476.55** | 485.61 | **324.93** | **309.66** | **309.94** | 775.12 | 427.07 | **0.40×** | OK |
| `M5_hash_join` | **149.06** | 354.75 | **81.84** | **79.88** | **92.03** | 167.39 | 175.81 | **0.48×** | OK |
| `M6_like_filter` | 31.20 | 22.41 | 15.30 | **10.22** | **9.27** | 14.60 | 13.78 | **0.70×** | OK |
| `TPCH_Q1` | 253.26 | 160.56 | 225.26 | 214.22 | 167.01 | 153.79 | 147.26 | 1.39× | OK |
| `TPCH_Q6` | 74.58 | 67.17 | 59.14 | 54.42 | **50.04** | 49.54 | 57.96 | 1.10× | OK |
| `TPCH_Q3` | 458.98 | 160.57 | 155.58 | 149.31 | 142.15 | 105.55 | 102.70 | 1.41× | OK |
| `TPCH_Q5` | 264.16 | 124.58 | 168.75 | 157.81 | 127.27 | 121.25 | 119.60 | 1.30× | OK |
| `TPCH_Q9` | 649.65 | 419.17 | 611.59 | 587.18 | 509.99 | 428.43 | 388.24 | 1.37× | OK |

*SF 5.0 Telemetry & Tight-Heap Stress (`2.31 billion` rows scanned per mode)*:
- `J-Stream (0 MB pool)`: `14 MB` post-GC heap, **`220 ms` total GC pause across 77 runs (`2.86 ms/query`)**; runs **all 11/11 SF 5.0 queries inside `-Xmx512m`** (`175 ms` total GC) and **10/11 queries (including `1M`-group `M4`, `Q1`, `Q3`, `Q5`, `Q6`) inside `-Xmx256m`**.
- `J-512MB`: **89.1% hit rate** (`635 ms` GC); `J-1.5GB`: **94.7% hit rate** (`935 ms` GC).

### 3. Single-Core AVX-512 Bit-Unpacking & Programmatic In-Memory Write Throughput

- **Single-Core AVX-512 Bit-Unpacking (`122,880` rows × 64 blocks)**:
  - `FOR_BITPACK` integers (`3..24` bits): **6.47–7.56 billion ints/s** (**25.9–30.2 GB/s**, **8.7×–11.1×** over scalar branching).
  - `DOUBLE_DECIMAL_BITPACK` (`scale=1`): **5.50 billion doubles/s** (**44.0 GB/s**, **26.9×** speedup); `scale=100`: **1.43–1.47 billion doubles/s** (**11.5–11.8 GB/s**, **9.1×–9.4×** speedup).

- **Pure Programmatic Write Throughput (`2,000,000` rows, Zero Disk Read, 2w/5m median ms)**:

| Workload (`2.0M` rows) | J-1T (`String`) | J-1T (`byte[]`) | J-4T (`String`) | J-4T (`byte[]`) | DuckDB 1T Appender | DuckDB 4T Appender | DuckDB 4T Internal SQL* | DuckDBJ Retained RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1_numeric_only` (`24 B/row`) | 26.9 ms | 26.4 ms | 12.0 ms | **10.1 ms** *(198M/s)* | 1,006.8 ms | 320.1 ms | 11.0 ms | 45.8 MB |
| `W2_redundant_16str` (`16` distinct `20 B`) | 85.5 ms | 59.6 ms | 26.4 ms | **17.6 ms** *(114M/s)* | 1,369.6 ms | 410.9 ms | **16.0 ms** | **30.5 MB** *(dict)* |
| `W3_redundant_2Kstr` (`2,000` distinct `22 B`) | 129.2 ms | 92.5 ms | 35.0 ms | **28.3 ms** *(71M/s)* | 1,395.3 ms | 438.7 ms | **19.3 ms** | **32.3 MB** *(dict)* |
| `W4_unique_short` (`2.0M` unique `12 B`) | 66.3 ms | 55.3 ms | **20.6 ms** *(97M/s)* | 23.7 ms | 1,382.7 ms | 411.0 ms | 20.9 ms | 61.0 MB |
| `W5_unique_long` (`2.0M` unique `32 B`) | 125.8 ms | 67.4 ms | 37.5 ms | **25.1 ms** *(80M/s)* | 1,399.2 ms | 415.6 ms | **19.0 ms** | 99.2 MB |
| `W6_mixed_red+uniq` (`32` red + `2.0M` uniq `32 B`) | 202.2 ms | 96.0 ms | 62.6 ms | **29.3 ms** *(68M/s)* | 1,944.0 ms | 618.4 ms | 45.3 ms | 106.8 MB |

*(`DuckDB 4T Internal SQL*` measures pure C++ `INSERT INTO dst SELECT * FROM src` inside DuckDB with zero Java/JNI crossing, whereas `DuckDB Appender` crosses JNI from Java.)*
