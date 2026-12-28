# DuckDBJ

A vectorized, columnar, morsel-driven analytical SQL engine written in **pure Java 21** with **zero runtime dependencies**. Built to explore how close idiomatic JVM engineering (primitive columnar arrays, Java 21 Vector API SIMD, dictionary encoding, zone maps, subset-DP join ordering, Bloom filters, parallel hash joins, radix-partitioned aggregation, and compressed persistent `.duckj` storage) can get to real C++ DuckDB (`org.duckdb:duckdb_jdbc:2.0.1.0`).

## Architecture

- **Types & Vectors** (`com.duckdbj.types`, `com.duckdbj.vector`)
  - 2048-row `DataChunk` batches with `SelectionVector` late materialization and `ValidityMask` (`allValid` fast path).
  - Primitive columnar vectors (`IntColumnVector`, `LongColumnVector`, `DoubleColumnVector`, `BooleanColumnVector`) and dual-mode `StringColumnVector` (flat UTF-8 byte arena + dictionary encoding).
  - `SimdKernels` using Java 21's Vector API (`jdk.incubator.vector`, AVX-512 16-lane `int` / 8-lane `double` on this host) with all-zero/all-ones mask fast paths and matching scalar fallbacks.
  - Zero-allocation Howard Hinnant `DateUtil` representing SQL `DATE` as `int` epoch days.
- **In-Memory & Persistent Storage** (`com.duckdbj.storage`, `com.duckdbj.storage.disk`)
  - Immutable `RowGroup`s (122,880 rows = 60 chunks) of flat primitive `ColumnSegment`s with per-segment min/max `ZoneMap`s.
  - Automatic per-segment `VARCHAR` dictionary encoding when distinct values ≤ 4096.
  - Parallel zero-allocation byte-buffer `CsvLoader` splitting large files across worker threads on newline boundaries (supports `,` and `|`, including trailing `|` in TPC-H `.tbl` files).
  - **Single-file compressed `.duckj` format** (`ColumnCodec`, `DuckFileWriter`, `DuckFileReader`):
    - Encodings: `CONSTANT` (0-byte payload), `FOR_BITPACK` (Frame-of-Reference + bit-packing for `INTEGER`/`DATE`), lossless bit-exact `DOUBLE_DECIMAL_BITPACK` (scale `1` or `100` + FoR + bit-packing), `DICT_BITPACK` (decodes directly back to dictionary-encoded `ColumnSegment`), `FLAT_STRING` (bit-packed lengths + raw UTF-8 bytes), and `RAW` (little-endian fallback + optional null bitset).
    - Footer-resident `ZoneMap`s (zero disk I/O during planning/pruning) and lock-free positional `FileChannel.read(buf, pos)` (`pread`) with optional segment caching (`DuckDBJ.open(file, threads, cacheSegments)`).
    - Streaming parallel `.tbl` → `.duckj` ingest (`DuckFileWriter.ingestCsvFiles`) keeping peak RAM low even on 4+ GB datasets.
- **SQL Frontend & Optimizer** (`com.duckdbj.sql`, `com.duckdbj.plan`)
  - Hand-rolled lexer, recursive-descent parser, and sealed AST (`SELECT`, `FROM` with aliases/comma joins/`INNER JOIN ... ON`/derived subqueries, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `CREATE/DROP TABLE`, `EXPLAIN`).
  - `Binder` supporting `GROUP BY` and `ORDER BY` aliases, implicit numeric promotions, aggregates (`SUM`, `AVG`, `COUNT(*)`, `COUNT`, `MIN`, `MAX`), `DATE +/- INTERVAL`, `EXTRACT`, `CAST`, `CASE`, `BETWEEN`, `LIKE`, `IN`, `IS NULL`.
  - Cost-based `Optimizer`: constant folding, conjunctive predicate pushdown, equivalence-class propagation, exact bottom-up **subset-DP join ordering** (`n ≤ 10`, greedy fallback for `n > 10`) using `ZoneMap`-derived NDV and equivalence-class deduplication, top-down projection pruning (`PruneResult`), and `Limit(Sort)` → `TopN` rewrite.
- **Execution Engine** (`com.duckdbj.exec`, `com.duckdbj.api`)
  - Push-based, morsel-driven `PipelineExecutor` over `RowGroup` morsels with thread-local operator and sink states.
  - `TableScanSource` with `ZoneMap` skipping, all-match bypassing, range-predicate fusion, selectivity ordering, late materialization, lazy disk-block decoding, and dictionary-code filter pushdown.
  - `ExprEvaluator` with dense SIMD filters, `SelectionVector`-aware primitive filter loops, vectorized `DOUBLE` arithmetic trees (reusable scratch buffers), and zero-allocation UTF-8 `LIKE` matching.
  - `HashJoinBuildSink` / `HashJoinTable` / `HashJoinProbeOperator`:
    - Parallel zero-reallocation build buffer merging and disjoint-bucket linking (`n ≥ 32,768`).
    - `DIRECT_INT` O(1) direct-indexed array mode for dense unique `INTEGER`/`DATE` keys (automatic fallback to chained `INT_KEY` on duplicates).
    - `INT_KEY`, packed 2×`int` `LONG_KEY`, and `GENERAL` modes with 64-bit word Bloom + min/max range pre-filtering and batched match gathering.
  - `HashAggregateSink`:
    - Scalar SIMD fast path.
    - 16-way **parallel radix-partitioned `ONE_INT`** aggregation with parallel merge and materialization.
    - Specialized `TWO_INT`, `THREE_INT` (Q3), and `STR_INT` (Q9) fast paths.
    - 1- and 2-column dictionary-encoded string direct-lookup fast paths (zero hashing on Q1, M3, Q5).
  - Bounded binary-heap `TopNSink` and primitive-index `SortSink`.

## Build & Run

Requires **Java 21** and **Maven 3.9+** (`jdk.incubator.vector` is used for SIMD kernels; test dependencies are JUnit 5 and `duckdb_jdbc:2.0.1.0`).

```bash
# Run unit tests (codecs, .duckj round-trip, DIRECT_INT, SQL) and 44 DuckDB C++ cross-checks (SF 0.05)
mvn test

# Run the in-memory TPC-H SF 1.0 benchmark vs real DuckDB C++
CP="target/classes:target/test-classes:$(mvn -q dependency:build-classpath -Dmdep.outputFile=/dev/stdout -DincludeScope=test)"
java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" com.duckdbj.bench.BenchmarkRunner 1.0

# Run the persistent .duckj vs .duckdb benchmark at SF 1.0 or SF 5.0 (30M rows)
java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" com.duckdbj.bench.DiskBenchmarkRunner 1.0
java --add-modules jdk.incubator.vector -Xmx8g -cp "$CP" com.duckdbj.bench.DiskBenchmarkRunner 5.0
```

## Benchmark Results (vs DuckDB C++ 2.0.1.0)

Measured on Linux x86_64, 4 vCPUs (Intel Xeon Platinum 8581C, AVX-512), 15 GiB RAM, OpenJDK 21.0.13, `-Xmx8g`. Every query at SF 0.05, SF 1.0, and SF 5.0 passed exact parity checks (`OK`) against DuckDB C++.

### 1. In-Memory SF 1.0 (806.5 MB raw, `lineitem`: 5,996,074 rows, 5w/11m median ms)

| Query | DuckDBJ 1T-Sc | DuckDBJ 4T-Sc | DuckDBJ 4T-SIMD | DuckDB 1T | DuckDB 4T | Best J4 / D4 | Parity |
|-------|--------------:|--------------:|----------------:|----------:|----------:|-------------:|:------:|
| `M1_scan_sum` | 3.78 | 1.64 | **1.25** | 7.07 | 2.74 | **0.45×** | OK |
| `M2_filter_sum` | 32.14 | 9.20 | **6.28** | 36.09 | 9.43 | **0.67×** | OK |
| `M3_group_lowcard` | 29.45 | 7.97 | **7.79** | 130.81 | 44.00 | **0.18×** | OK |
| `M4_group_highcard` | 174.59 | 207.11 | **201.15** | 170.68 | 74.25 | 2.71× | OK |
| `M5_hash_join` | 147.55 | 82.14 | **23.95** | 102.33 | 52.59 | **0.46×** | OK |
| `M6_like_filter` | 6.33 | **2.34** | 2.73 | 6.28 | 4.33 | **0.54×** | OK |
| `TPCH_Q1` | 139.35 | **37.88** | 45.24 | 249.12 | 62.70 | **0.60×** | OK |
| `TPCH_Q6` | 41.40 | 9.66 | **6.67** | 35.44 | 9.54 | **0.70×** | OK |
| `TPCH_Q3` | 76.74 | **34.06** | 45.87 | 62.12 | 26.12 | 1.30× | OK |
| `TPCH_Q5` | 76.82 | 25.32 | **24.58** | 55.01 | 23.99 | 1.02× | OK |
| `TPCH_Q9` | 265.23 | 97.35 | **94.08** | 230.89 | 83.14 | 1.13× | OK |

*(Note: `M4_group_highcard` ran in 81.74 ms cached / 93.41 ms streaming in the SF 1.0 disk runner below — 1.15× vs DuckDB — while this run showed 4T radix-partition variance on the shared 4-vCPU VM.)*

### 2. Persistent Compressed Storage (`.duckj` vs `.duckdb`)

#### File Size, Ingest & Open Latency

| Scale Factor | Raw `.tbl` | `.duckj` | `.duckdb` | Ingest (J / D) | Open Latency (J / D) |
|--------------|-----------:|---------:|----------:|---------------:|---------------------:|
| **SF 1.0** (6.0M `lineitem`) | 806.5 MB | **130.8 MB (6.17×)** | 133.3 MB (6.05×) | **3.67 s** / 5.55 s (0.66×) | **3.74 ms** / 12.40 ms |
| **SF 5.0** (30.0M `lineitem`) | 4,104.5 MB | 672.3 MB (6.11×) | **655.8 MB (6.26×)** | 20.34 s / **19.24 s** (1.06×) | **7.51 ms** / 14.55 ms |

#### SF 1.0 Persistent Queries (median ms, 3w/7m warm, 1st run cold-open)

| Query | J-Cold | D-Cold | J-Stream | J-Cached | D-Warm | JC / DW | Parity |
|-------|-------:|-------:|---------:|---------:|-------:|--------:|:------:|
| `M1_scan_sum` | 16.17 | 7.49 | 13.70 | **2.03** | 4.82 | **0.42×** | OK |
| `M2_filter_sum` | 83.78 | 37.55 | 32.78 | **7.19** | 11.42 | **0.63×** | OK |
| `M3_group_lowcard` | 52.67 | 22.84 | 28.44 | **8.16** | 14.32 | **0.57×** | OK |
| `M4_group_highcard` | 131.27 | 138.42 | 93.41 | 81.74 | 71.15 | 1.15× | OK |
| `M5_hash_join` | 138.91 | 59.49 | **28.50** | **17.60** | 51.36 | **0.34×** | OK |
| `M6_like_filter` | 26.08 | 7.42 | 4.13 | **2.78** | 6.28 | **0.44×** | OK |
| `TPCH_Q1` | 402.44 | 38.02 | 74.35 | 36.66 | 34.10 | 1.07× | OK |
| `TPCH_Q6` | 43.95 | 15.72 | 31.70 | **8.84** | 11.90 | **0.74×** | OK |
| `TPCH_Q3` | 136.45 | 65.49 | 81.69 | 37.10 | 26.01 | 1.43× | OK |
| `TPCH_Q5` | 155.09 | 58.04 | 60.24 | **29.66** | 29.80 | **1.00×** | OK |
| `TPCH_Q9` | 229.30 | 99.03 | 147.65 | 102.03 | 79.75 | 1.28× | OK |

#### SF 5.0 Persistent Queries (29,993,335 `lineitem` rows, 4.1 GB raw, streaming `.duckj` vs warm `.duckdb`)

| Query | J-Cold | D-Cold | J-Stream (no cache) | D-Warm (buffer pool) | JS / DW | Parity |
|-------|-------:|-------:|--------------------:|---------------------:|--------:|:------:|
| `M1_scan_sum` | 49.39 | 19.99 | 38.78 | 17.73 | 2.19× | OK |
| `M2_filter_sum` | 180.76 | 60.19 | 145.91 | 50.36 | 2.90× | OK |
| `M3_group_lowcard` | 102.23 | 59.86 | 96.26 | 62.44 | 1.54× | OK |
| `M4_group_highcard` | 687.80 | 574.89 | 619.43 | 424.10 | 1.46× | OK |
| `M5_hash_join` | 302.77 | 231.85 | **140.03** | 184.98 | **0.76×** | OK |
| `M6_like_filter` | 22.29 | 19.17 | 20.50 | 16.08 | 1.27× | OK |
| `TPCH_Q1` | 344.84 | 148.99 | 337.92 | 164.63 | 2.05× | OK |
| `TPCH_Q6` | 141.11 | 51.79 | 143.06 | 58.61 | 2.44× | OK |
| `TPCH_Q3` | 373.98 | 127.74 | 319.29 | 99.24 | 3.22× | OK |
| `TPCH_Q5` | 328.94 | 150.69 | 285.13 | 120.75 | 2.36× | OK |
| `TPCH_Q9` | 660.34 | 394.19 | 716.50 | 377.98 | 1.90× | OK |

### Optimization Progression (4T Median ms, SF 1.0 In-Memory)

| Query | Baseline | Pass #1 | Pass #2 | Overall Speedup | Key Changes |
|-------|---------:|--------:|--------:|----------------:|-------------|
| `M2_filter_sum` | 35.35 | 6.36 | **6.28** | **5.6×** | Fused range scan, SIMD zero/all-ones masks, vectorized `DOUBLE` math |
| `M3_group_lowcard` | 52.31 | 8.94 | **7.79** | **6.7×** | 2-column dictionary direct-lookup aggregation (zero hashing) |
| `M5_hash_join` | 91.11 | 67.02 | **23.95** | **3.8×** | Batched match gathering, parallel build, `DIRECT_INT` O(1) lookup |
| `TPCH_Q1` | 155.87 | 38.03 | **37.88** | **4.1×** | Dictionary direct-lookup agg, dense all-match preservation |
| `TPCH_Q6` | 23.06 | 7.11 | **6.67** | **3.5×** | Fused range scan, SIMD mask fast paths, vectorized `DOUBLE` math |
| `TPCH_Q5` | >180,000 (canceled) | 23.39 | **24.58** | **>7,300×** | Subset-DP join ordering + equivalence-class NDV & key dedup |
| `TPCH_Q9` | not reached | 108.39 | **94.08** | — | Subset-DP + 2-key `LONG_KEY` + Bloom + `STR_INT` agg fast path |

> **Notes on methodology**: DuckDBJ `.duckj` streaming mode (`J-Stream`) reads and decompresses every required column from disk on every run (no segment caching), whereas `D-Warm` queries DuckDB's warm in-process buffer pool and `J-Cached` caches decoded `ColumnSegment`s after first access. Both engines query identical TPC-H datasets generated by `TpchDataGenerator`.
