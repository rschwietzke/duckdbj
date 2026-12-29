package com.duckdbj;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.bench.OpenSourceWorkloads;
import com.duckdbj.bench.TpchQueries;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Verifies 100% query result parity between DuckDBJ and official DuckDB C++ (duckdb_jdbc)
 * across all 5 open-source benchmark suites (1BRC, H2O.ai/DuckDB Labs db-benchmark,
 * ClickBench, NYC TLC Taxi, and Star Schema Benchmark) in {1T, 4T} x {Scalar, SIMD}
 * plus persistent .duckj zero-cache streaming.
 */
class OpenSourceBenchmarksCrossCheckTest {

    @Test
    void verifyAllOpenSourceSuitesAgainstOfficialDuckDb(@TempDir Path tempDir) throws Exception {
        int[][] modes = {{1, 0}, {1, 1}, {4, 0}, {4, 1}}; // {threads, simd}
        int totalChecked = 0;

        for (OpenSourceWorkloads.WorkloadSuite suite : OpenSourceWorkloads.ALL_SUITES) {
            Path suiteDir = tempDir.resolve(suite.id());
            suite.generator().generate(suiteDir, 0.01);

            Path duckjFile = suiteDir.resolve(suite.id() + ".duckj");

            try (DuckDBJ memDb = new DuckDBJ(4);
                 Connection duckConn = DriverManager.getConnection("jdbc:duckdb:");
                 Statement st = duckConn.createStatement()) {

                st.execute("PRAGMA threads=4");
                for (OpenSourceWorkloads.TableFileSpec ts : suite.tables()) {
                    Path csv = suiteDir.resolve(ts.fileName());
                    memDb.execute(ts.ddl());
                    memDb.loadCsv(ts.name(), csv, ts.delimiter(), false);

                    st.execute(ts.ddl());
                    st.execute("COPY " + ts.name() + " FROM '" + csv.toAbsolutePath()
                            + "' (DELIMITER '" + ts.delimiter() + "', HEADER false)");
                }

                memDb.saveToFile(duckjFile);

                try (DuckDBJ streamDb = DuckDBJ.open(duckjFile, 4, 0L)) {
                    for (TpchQueries.NamedQuery nq : suite.queries()) {
                        List<Object[]> expected = DuckDbCrossCheckTest.runDuckDb(duckConn, nq.sql());

                        for (int[] cfg : modes) {
                            memDb.setThreads(cfg[0]);
                            memDb.setSimdEnabled(cfg[1] == 1);
                            QueryResult actual = memDb.query(nq.sql());
                            DuckDbCrossCheckTest.assertResultsMatch(
                                    suite.id() + "/" + nq.name() + " [mem T=" + cfg[0] + ", SIMD=" + (cfg[1] == 1) + "]",
                                    expected, actual);
                            totalChecked++;
                        }

                        streamDb.setSimdEnabled(true);
                        QueryResult diskActual = streamDb.query(nq.sql());
                        DuckDbCrossCheckTest.assertResultsMatch(
                                suite.id() + "/" + nq.name() + " [.duckj stream 4T-SIMD]",
                                expected, diskActual);
                        totalChecked++;
                    }
                }
            }
        }

        System.out.println("OPEN-SOURCE SUITES OK: " + OpenSourceWorkloads.ALL_SUITES.size()
                + " suites, " + totalChecked + " multi-mode query executions matched official DuckDB 100%");
    }
}
