package com.duckdbj;

import com.duckdbj.slt.SqlLogicTestRunner;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * Discovers and executes all DuckDB SQLLogicTest (.test) suites in src/test/resources/sqllogictest/.
 * Each suite is verified across DuckDBJ (1T scalar, 4T SIMD, .duckj persistent round-trip) and DuckDB C++.
 */
public class SqlLogicSuiteTest {
    private static final Path ROOT = Path.of("src/test/resources/sqllogictest");

    @TestFactory
    List<DynamicTest> sqlLogicSuites() throws IOException {
        try (Stream<Path> stream = Files.walk(ROOT)) {
            List<Path> files = stream
                    .filter(p -> Files.isRegularFile(p) && p.toString().endsWith(".test"))
                    .sorted(Comparator.comparing(Path::toString))
                    .toList();
            return files.stream().map(file -> {
                String relName = ROOT.relativize(file).toString().replace('\\', '/');
                return DynamicTest.dynamicTest(relName, () -> {
                    SqlLogicTestRunner.RunSummary summary = SqlLogicTestRunner.runAllModes(relName, file);
                    System.out.printf("SLT OK %-48s stmts=%2d errs=%2d queries=%2d skipped=%d (4 modes)%n",
                            summary.name(), summary.statements(), summary.errorsChecked(),
                            summary.queries(), summary.skipped());
                });
            }).toList();
        }
    }
}
