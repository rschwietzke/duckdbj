package com.duckdbj.slt;

import com.duckdbj.api.DuckDBJ;
import com.duckdbj.api.QueryResult;
import com.duckdbj.types.DateUtil;
import java.io.IOException;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.Date;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.ResultSetMetaData;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * Runner for standard DuckDB SQLLogicTest (.test) files.
 * Executes each file across:
 *  1. DuckDBJ 1T scalar (threads=1, simd=false)
 *  2. DuckDBJ 4T SIMD (threads=4, simd=true)
 *  3. DuckDBJ persistent .duckj round-trip (saveToFile -> open(cache=false))
 *  4. Real DuckDB C++ (duckdb_jdbc) to verify test expectations themselves
 */
public final class SqlLogicTestRunner {
    private static final double FLOAT_TOL = 1e-5;

    public record RunSummary(String name, int statements, int errorsChecked, int queries, int skipped) {}

    public enum SortMode { NOSORT, ROWSORT, VALUESORT }

    sealed interface Entry permits StmtEntry, QueryEntry {}

    record StmtEntry(int line, boolean expectError, String sql) implements Entry {}

    record QueryEntry(int line, String types, SortMode sortMode, String sql, List<String[]> expectedRows) implements Entry {}

    record ParsedFile(List<Entry> entries, int skipped) {}

    public static ParsedFile parse(Path file) throws IOException {
        List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        return parseLines(lines, file.toString());
    }

    public static ParsedFile parseLines(List<String> rawLines, String sourceName) {
        List<Entry> entries = new ArrayList<>();
        int skipped = 0;
        int n = rawLines.size();
        int i = 0;

        while (i < n) {
            String line = rawLines.get(i).stripTrailing();
            String trimmed = line.trim();
            if (trimmed.isEmpty() || trimmed.startsWith("#")) {
                i++;
                continue;
            }
            if (trimmed.equalsIgnoreCase("halt")) {
                break;
            }

            String[] parts = trimmed.split("\\s+");
            String directive = parts[0].toLowerCase(Locale.ROOT);

            switch (directive) {
                case "require", "require-env", "mode", "load", "skipif", "onlyif",
                     "hash-threshold", "statement-skip", "query-skip", "restart", "concurrentloop", "loop", "endloop", "foreach", "endforeach" -> {
                    skipped++;
                    i++;
                }
                case "pragma" -> {
                    skipped++;
                    i++;
                }
                case "statement" -> {
                    if (parts.length < 2) {
                        throw new IllegalArgumentException(sourceName + ":" + (i + 1) + " malformed statement directive: " + line);
                    }
                    int startLine = i + 1;
                    boolean expectError = parts[1].equalsIgnoreCase("error");
                    boolean isOk = parts[1].equalsIgnoreCase("ok");
                    if (!expectError && !isOk) {
                        skipped++;
                        i++;
                        while (i < n && !rawLines.get(i).trim().isEmpty()) i++;
                        continue;
                    }
                    i++;
                    StringBuilder sql = new StringBuilder();
                    while (i < n) {
                        String l = rawLines.get(i).stripTrailing();
                        String t = l.trim();
                        if (t.isEmpty() || t.equals("----")) break;
                        sql.append(l).append('\n');
                        i++;
                    }
                    // Consume optional expected error text after ----
                    if (i < n && rawLines.get(i).trim().equals("----")) {
                        i++;
                        while (i < n && !rawLines.get(i).trim().isEmpty()) i++;
                    }
                    String sqlStr = stripTrailingSemicolon(sql.toString().trim());
                    String upper = sqlStr.toUpperCase(Locale.ROOT);
                    if (upper.startsWith("SET ") || upper.startsWith("PRAGMA ")) {
                        skipped++;
                    } else if (!sqlStr.isEmpty()) {
                        entries.add(new StmtEntry(startLine, expectError, sqlStr));
                    }
                }
                case "query" -> {
                    if (parts.length < 2) {
                        throw new IllegalArgumentException(sourceName + ":" + (i + 1) + " malformed query directive: " + line);
                    }
                    int startLine = i + 1;
                    String types = parts[1].toUpperCase(Locale.ROOT);
                    SortMode sortMode = SortMode.NOSORT;
                    if (parts.length >= 3) {
                        String sm = parts[2].toLowerCase(Locale.ROOT);
                        if (sm.equals("rowsort")) sortMode = SortMode.ROWSORT;
                        else if (sm.equals("valuesort")) sortMode = SortMode.VALUESORT;
                    }
                    i++;
                    StringBuilder sql = new StringBuilder();
                    while (i < n) {
                        String l = rawLines.get(i).stripTrailing();
                        if (l.trim().equals("----")) break;
                        if (l.trim().isEmpty() && sql.length() > 0) break;
                        sql.append(l).append('\n');
                        i++;
                    }
                    List<String> expectedLines = new ArrayList<>();
                    if (i < n && rawLines.get(i).trim().equals("----")) {
                        i++;
                        while (i < n) {
                            String l = rawLines.get(i).stripTrailing();
                            if (l.trim().isEmpty()) break;
                            expectedLines.add(l);
                            i++;
                        }
                    }
                    List<String[]> expectedRows = parseExpectedRows(expectedLines, types.length(), sourceName, startLine);
                    String sqlStr = stripTrailingSemicolon(sql.toString().trim());
                    entries.add(new QueryEntry(startLine, types, sortMode, sqlStr, expectedRows));
                }
                default -> {
                    throw new IllegalArgumentException(sourceName + ":" + (i + 1) + " unknown SQLLogicTest directive: " + line);
                }
            }
        }
        return new ParsedFile(entries, skipped);
    }

    private static String stripTrailingSemicolon(String s) {
        String r = s.trim();
        while (r.endsWith(";")) r = r.substring(0, r.length() - 1).trim();
        return r;
    }

    private static List<String[]> parseExpectedRows(List<String> lines, int colCount, String source, int lineNo) {
        if (lines.isEmpty()) return List.of();
        boolean hasTab = false;
        for (String l : lines) {
            if (l.indexOf('\t') >= 0) {
                hasTab = true;
                break;
            }
        }
        List<String[]> rows = new ArrayList<>();
        if (hasTab || colCount <= 1) {
            for (String l : lines) {
                String[] cells = l.split("\t", -1);
                if (cells.length != colCount) {
                    throw new IllegalArgumentException(source + ":" + lineNo + " expected " + colCount
                            + " columns per row, got " + cells.length + " in line: [" + l + "]");
                }
                rows.add(cells);
            }
        } else {
            if (lines.size() % colCount != 0) {
                throw new IllegalArgumentException(source + ":" + lineNo + " flattened expected lines ("
                        + lines.size() + ") not divisible by column count (" + colCount + ")");
            }
            for (int r = 0; r < lines.size(); r += colCount) {
                String[] row = new String[colCount];
                for (int c = 0; c < colCount; c++) row[c] = lines.get(r + c);
                rows.add(row);
            }
        }
        return rows;
    }

    public static RunSummary runAllModes(String testName, Path file) throws Exception {
        ParsedFile pf = parse(file);
        RunSummary s1 = runDuckDbJ(testName, pf, 1, false, false);
        runDuckDbJ(testName, pf, 4, true, false);
        runDuckDbJ(testName, pf, 2, true, true);
        runDuckDbOracle(testName, pf);
        return s1;
    }

    public static RunSummary runDuckDbJ(String testName, ParsedFile pf, int threads, boolean simd, boolean diskRoundTrip) throws IOException {
        String modeLabel = diskRoundTrip ? "DuckDBJ(.duckj)" : ("DuckDBJ(" + threads + "T," + (simd ? "SIMD" : "scalar") + ")");
        int stmts = 0, errs = 0, queries = 0;
        Path tmpFile = diskRoundTrip ? Files.createTempFile("duckdbj_slt_", ".duckj") : null;
        DuckDBJ writeDb = new DuckDBJ(threads);
        writeDb.setSimdEnabled(simd);
        DuckDBJ readDb = null;
        boolean dirty = true;

        try {
            for (Entry e : pf.entries()) {
                if (e instanceof StmtEntry se) {
                    if (se.expectError()) {
                        boolean threw = false;
                        try {
                            writeDb.execute(se.sql());
                        } catch (Exception ex) {
                            threw = true;
                        }
                        if (!threw) {
                            throw new AssertionError("[" + modeLabel + "] " + testName + ":" + se.line()
                                    + " expected ERROR but succeeded: " + se.sql());
                        }
                        errs++;
                    } else {
                        try {
                            writeDb.execute(se.sql());
                            dirty = true;
                        } catch (Exception ex) {
                            throw new AssertionError("[" + modeLabel + "] " + testName + ":" + se.line()
                                    + " statement failed: " + se.sql() + " -> " + ex.getMessage(), ex);
                        }
                        stmts++;
                    }
                } else if (e instanceof QueryEntry qe) {
                    DuckDBJ target = writeDb;
                    if (diskRoundTrip && !writeDb.catalog().allTables().isEmpty()) {
                        if (dirty || readDb == null) {
                            if (readDb != null) {
                                readDb.close();
                                readDb = null;
                            }
                            writeDb.saveToFile(tmpFile);
                            readDb = DuckDBJ.open(tmpFile, threads, false);
                            readDb.setSimdEnabled(simd);
                            dirty = false;
                        }
                        target = readDb;
                    }
                    QueryResult qr;
                    try {
                        qr = target.query(qe.sql());
                    } catch (Exception ex) {
                        throw new AssertionError("[" + modeLabel + "] " + testName + ":" + qe.line()
                                + " query failed: " + qe.sql() + " -> " + ex.getMessage(), ex);
                    }
                    List<Object[]> actual = qr.toRows();
                    verifyResult(modeLabel, testName, qe, actual);
                    queries++;
                }
            }
        } finally {
            if (readDb != null) readDb.close();
            writeDb.close();
            if (tmpFile != null) Files.deleteIfExists(tmpFile);
        }
        return new RunSummary(testName, stmts, errs, queries, pf.skipped());
    }

    public static void runDuckDbOracle(String testName, ParsedFile pf) throws SQLException {
        String modeLabel = "DuckDB-C++";
        try (Connection conn = DriverManager.getConnection("jdbc:duckdb:")) {
            for (Entry e : pf.entries()) {
                if (e instanceof StmtEntry se) {
                    if (se.expectError()) {
                        boolean threw = false;
                        try (Statement st = conn.createStatement()) {
                            st.execute(se.sql());
                        } catch (SQLException ex) {
                            threw = true;
                        }
                        if (!threw) {
                            throw new AssertionError("[" + modeLabel + "] " + testName + ":" + se.line()
                                    + " expected ERROR but succeeded: " + se.sql());
                        }
                    } else {
                        try (Statement st = conn.createStatement()) {
                            st.execute(se.sql());
                        } catch (SQLException ex) {
                            throw new AssertionError("[" + modeLabel + "] " + testName + ":" + se.line()
                                    + " statement failed: " + se.sql() + " -> " + ex.getMessage(), ex);
                        }
                    }
                } else if (e instanceof QueryEntry qe) {
                    List<Object[]> actual = new ArrayList<>();
                    try (Statement st = conn.createStatement();
                         ResultSet rs = st.executeQuery(qe.sql())) {
                        ResultSetMetaData md = rs.getMetaData();
                        int cols = md.getColumnCount();
                        while (rs.next()) {
                            Object[] row = new Object[cols];
                            for (int c = 0; c < cols; c++) {
                                row[c] = rs.getObject(c + 1);
                            }
                            actual.add(row);
                        }
                    } catch (SQLException ex) {
                        throw new AssertionError("[" + modeLabel + "] " + testName + ":" + qe.line()
                                + " query failed: " + qe.sql() + " -> " + ex.getMessage(), ex);
                    }
                    verifyResult(modeLabel, testName, qe, actual);
                }
            }
        }
    }

    private static void verifyResult(String modeLabel, String testName, QueryEntry qe, List<Object[]> actual) {
        int expCols = qe.types().length();
        List<String[]> expRows = qe.expectedRows();

        if (!actual.isEmpty() && actual.get(0).length != expCols) {
            throw new AssertionError("[" + modeLabel + "] " + testName + ":" + qe.line()
                    + " column count mismatch (expected " + expCols + ", got " + actual.get(0).length
                    + ") for SQL: " + qe.sql());
        }
        if (actual.size() != expRows.size()) {
            throw new AssertionError("[" + modeLabel + "] " + testName + ":" + qe.line()
                    + " row count mismatch (expected " + expRows.size() + ", got " + actual.size()
                    + ") for SQL:\n" + qe.sql()
                    + "\nExpected:\n" + formatStringRows(expRows)
                    + "\nActual:\n" + formatObjRows(actual));
        }

        if (qe.sortMode() == SortMode.VALUESORT) {
            List<String> expVals = new ArrayList<>();
            List<String> actVals = new ArrayList<>();
            for (int r = 0; r < expRows.size(); r++) {
                for (int c = 0; c < expCols; c++) {
                    char t = qe.types().charAt(c);
                    expVals.add(canonicalizeExpected(expRows.get(r)[c], t));
                    actVals.add(canonicalizeActual(actual.get(r)[c], t));
                }
            }
            expVals.sort(Comparator.naturalOrder());
            actVals.sort(Comparator.naturalOrder());
            for (int i = 0; i < expVals.size(); i++) {
                if (!cellsEqual(expVals.get(i), actVals.get(i), 'T')) {
                    throw new AssertionError("[" + modeLabel + "] " + testName + ":" + qe.line()
                            + " valuesort mismatch at idx " + i + ": expected=" + expVals.get(i)
                            + " actual=" + actVals.get(i) + "\nSQL: " + qe.sql());
                }
            }
            return;
        }

        if (qe.sortMode() == SortMode.ROWSORT) {
            List<String[]> expSorted = new ArrayList<>();
            List<String[]> actSorted = new ArrayList<>();
            for (int r = 0; r < expRows.size(); r++) {
                String[] er = new String[expCols];
                String[] ar = new String[expCols];
                for (int c = 0; c < expCols; c++) {
                    char t = qe.types().charAt(c);
                    er[c] = canonicalizeExpected(expRows.get(r)[c], t);
                    ar[c] = canonicalizeActual(actual.get(r)[c], t);
                }
                expSorted.add(er);
                actSorted.add(ar);
            }
            Comparator<String[]> cmp = (a, b) -> {
                for (int c = 0; c < a.length; c++) {
                    int k = a[c].compareTo(b[c]);
                    if (k != 0) return k;
                }
                return 0;
            };
            expSorted.sort(cmp);
            actSorted.sort(cmp);
            for (int r = 0; r < expSorted.size(); r++) {
                for (int c = 0; c < expCols; c++) {
                    if (!cellsEqual(expSorted.get(r)[c], actSorted.get(r)[c], qe.types().charAt(c))) {
                        throw new AssertionError("[" + modeLabel + "] " + testName + ":" + qe.line()
                                + " rowsort mismatch at row " + r + " col " + c
                                + "\nSQL: " + qe.sql()
                                + "\nExpected:\n" + formatStringRows(expSorted)
                                + "\nActual:\n" + formatStringRows(actSorted));
                    }
                }
            }
            return;
        }

        for (int r = 0; r < expRows.size(); r++) {
            for (int c = 0; c < expCols; c++) {
                char t = qe.types().charAt(c);
                String exp = expRows.get(r)[c];
                String act = formatCell(actual.get(r)[c]);
                if (!cellsEqual(exp, act, t)) {
                    throw new AssertionError("[" + modeLabel + "] " + testName + ":" + qe.line()
                            + " mismatch at row " + r + " col " + c
                            + " (expected=[" + exp + "], actual=[" + act + "])"
                            + "\nSQL: " + qe.sql()
                            + "\nExpected:\n" + formatStringRows(expRows)
                            + "\nActual:\n" + formatObjRows(actual));
                }
            }
        }
    }

    private static String canonicalizeExpected(String s, char type) {
        if (s.equals("NULL")) return "NULL";
        if (s.equals("(empty)")) return "";
        if (type == 'R') {
            double d = Double.parseDouble(s);
            if (d == 0.0) d = 0.0;
            return String.format(Locale.ROOT, "%.5f", d);
        }
        if (type == 'I') {
            try {
                return Long.toString(Long.parseLong(s));
            } catch (NumberFormatException ignored) {
                return Long.toString(Math.round(Double.parseDouble(s)));
            }
        }
        if (type == 'B') {
            return s.toLowerCase(Locale.ROOT);
        }
        return s;
    }

    private static String canonicalizeActual(Object v, char type) {
        String s = formatCell(v);
        if (s.equals("NULL")) return "NULL";
        if (s.equals("(empty)")) return "";
        if (type == 'R') {
            double d = Double.parseDouble(s);
            if (d == 0.0) d = 0.0;
            return String.format(Locale.ROOT, "%.5f", d);
        }
        if (type == 'I') {
            try {
                return Long.toString(Long.parseLong(s));
            } catch (NumberFormatException ignored) {
                return Long.toString(Math.round(Double.parseDouble(s)));
            }
        }
        if (type == 'B') {
            return s.toLowerCase(Locale.ROOT);
        }
        return s;
    }

    private static boolean cellsEqual(String exp, String act, char type) {
        if (exp.equals("NULL") || act.equals("NULL")) {
            return exp.equals(act);
        }
        if (exp.equals("(empty)")) exp = "";
        if (act.equals("(empty)")) act = "";
        if (type == 'I') {
            if (exp.equals(act)) return true;
            try {
                return new BigDecimal(exp).compareTo(new BigDecimal(act)) == 0;
            } catch (NumberFormatException ignored) {
                return false;
            }
        }
        if (type == 'R') {
            try {
                double e = Double.parseDouble(exp);
                double a = Double.parseDouble(act);
                if (Double.isNaN(e) && Double.isNaN(a)) return true;
                if (e == a) return true;
                double diff = Math.abs(e - a);
                double scale = Math.max(Math.abs(e), Math.abs(a));
                return diff <= Math.max(FLOAT_TOL, FLOAT_TOL * scale);
            } catch (NumberFormatException ignored) {
                return false;
            }
        }
        if (type == 'B') {
            return exp.equalsIgnoreCase(act);
        }
        if (exp.equals(act)) return true;
        // Handle boolean text representation in T columns (true/false)
        if ((exp.equalsIgnoreCase("true") || exp.equalsIgnoreCase("false"))
                && (act.equalsIgnoreCase("true") || act.equalsIgnoreCase("false"))) {
            return exp.equalsIgnoreCase(act);
        }
        return false;
    }

    public static String formatCell(Object v) {
        if (v == null) return "NULL";
        if (v instanceof Boolean b) return b ? "true" : "false";
        if (v instanceof Date d) return d.toLocalDate().toString();
        if (v instanceof java.sql.Timestamp ts) {
            java.time.LocalDateTime ldt = ts.toLocalDateTime();
            if (ldt.toLocalTime().equals(java.time.LocalTime.MIDNIGHT)) {
                return ldt.toLocalDate().toString();
            }
            return ts.toString();
        }
        if (v instanceof java.time.LocalDate ld) return ld.toString();
        if (v instanceof BigInteger bi) return bi.toString();
        if (v instanceof BigDecimal bd) return bd.stripTrailingZeros().toPlainString();
        if (v instanceof Double d) {
            if (d == 0.0) return "0.0";
            return Double.toString(d);
        }
        if (v instanceof Float f) {
            if (f == 0.0f) return "0.0";
            return Float.toString(f);
        }
        String s = v.toString();
        return s.isEmpty() ? "(empty)" : s;
    }

    private static String formatStringRows(List<String[]> rows) {
        StringBuilder sb = new StringBuilder();
        int limit = Math.min(rows.size(), 25);
        for (int r = 0; r < limit; r++) {
            sb.append("  ").append(String.join("\t", rows.get(r))).append('\n');
        }
        if (rows.size() > limit) sb.append("  ... (").append(rows.size()).append(" total)\n");
        return sb.toString();
    }

    private static String formatObjRows(List<Object[]> rows) {
        StringBuilder sb = new StringBuilder();
        int limit = Math.min(rows.size(), 25);
        for (int r = 0; r < limit; r++) {
            Object[] row = rows.get(r);
            String[] s = new String[row.length];
            for (int c = 0; c < row.length; c++) s[c] = formatCell(row[c]);
            sb.append("  ").append(String.join("\t", s)).append('\n');
        }
        if (rows.size() > limit) sb.append("  ... (").append(rows.size()).append(" total)\n");
        return sb.toString();
    }
}
