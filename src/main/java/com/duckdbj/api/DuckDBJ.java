package com.duckdbj.api;

import com.duckdbj.exec.ColumnarBuffer;
import com.duckdbj.exec.ExecutionContext;
import com.duckdbj.exec.PhysicalPlanner;
import com.duckdbj.plan.Binder;
import com.duckdbj.plan.LogicalPlan;
import com.duckdbj.plan.Optimizer;
import com.duckdbj.plan.PlanPrinter;
import com.duckdbj.sql.Ast;
import com.duckdbj.sql.Parser;
import com.duckdbj.storage.Catalog;
import com.duckdbj.storage.ColumnSchema;
import com.duckdbj.storage.CsvLoader;
import com.duckdbj.storage.Table;
import com.duckdbj.storage.TableSchema;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/**
 * Public entry point for DuckDBJ — a vectorized, columnar, morsel-driven SQL engine in pure Java 21.
 */
public final class DuckDBJ implements AutoCloseable {
    private final Catalog catalog;
    private final ExecutionContext ctx;

    public DuckDBJ() {
        this(Runtime.getRuntime().availableProcessors());
    }

    public DuckDBJ(int threads) {
        this.catalog = new Catalog();
        this.ctx = new ExecutionContext(threads);
    }

    public Catalog catalog() {
        return catalog;
    }

    public ExecutionContext context() {
        return ctx;
    }

    public void setThreads(int threads) {
        ctx.setThreads(threads);
    }

    public int threads() {
        return ctx.threads();
    }

    public void setSimdEnabled(boolean enabled) {
        ctx.setSimdEnabled(enabled);
    }

    public boolean isSimdEnabled() {
        return ctx.isSimdEnabled();
    }

    public void setBloomFilterEnabled(boolean enabled) {
        ctx.setBloomFilterEnabled(enabled);
    }

    public boolean isBloomFilterEnabled() {
        return ctx.isBloomFilterEnabled();
    }

    public void setMemoryLimitBytes(long bytes) {
        ctx.setMemoryLimitBytes(bytes);
    }

    public long memoryLimitBytes() {
        return ctx.memoryLimitBytes();
    }

    public long totalSpilledBytes() {
        return ctx.totalSpilledBytes();
    }

    public void resetSpillStats() {
        ctx.resetSpillStats();
    }

    public void execute(String sql) {
        Ast.Statement stmt = Parser.parse(sql);
        switch (stmt) {
            case Ast.CreateTableStmt ct -> {
                if (ct.ifNotExists() && catalog.exists(ct.tableName())) {
                    return;
                }
                List<ColumnSchema> cols = ct.columns().stream()
                        .map(c -> new ColumnSchema(c.name(), c.type()))
                        .toList();
                catalog.register(new Table(ct.tableName(), new TableSchema(cols)));
            }
            case Ast.DropTableStmt dt -> {
                if (dt.ifExists() || catalog.exists(dt.tableName())) {
                    catalog.drop(dt.tableName());
                } else {
                    throw new IllegalArgumentException("Table does not exist: " + dt.tableName());
                }
            }
            case Ast.InsertStmt ins -> executeInsert(ins);
            case Ast.SelectStmt sel -> query(sel);
            case Ast.ExplainStmt ex -> explain(ex.query());
        }
    }

    private void executeInsert(Ast.InsertStmt ins) {
        Table table = catalog.require(ins.tableName());
        TableSchema schema = table.schema;
        int tableCols = schema.columnCount();
        int[] colMap;
        if (ins.columns().isEmpty()) {
            colMap = new int[tableCols];
            for (int i = 0; i < tableCols; i++) colMap[i] = i;
        } else {
            colMap = new int[ins.columns().size()];
            for (int i = 0; i < colMap.length; i++) {
                int idx = schema.findColumn(ins.columns().get(i));
                if (idx < 0) throw new IllegalArgumentException("Unknown column in INSERT: " + ins.columns().get(i));
                colMap[i] = idx;
            }
        }
        Table.Appender app = table.appender();
        for (List<Ast.Expr> row : ins.rows()) {
            if (row.size() != colMap.length) {
                throw new IllegalArgumentException("INSERT expected " + colMap.length + " values, got " + row.size());
            }
            Object[] rowVals = new Object[tableCols];
            for (int i = 0; i < colMap.length; i++) {
                rowVals[colMap[i]] = evalInsertConst(row.get(i));
            }
            app.beginRow();
            for (int c = 0; c < tableCols; c++) {
                app.appendObject(c, rowVals[c]);
            }
            app.endRow();
        }
        app.commit();
    }

    private static Object evalInsertConst(Ast.Expr expr) {
        return switch (expr) {
            case Ast.NullLit n -> null;
            case Ast.IntLit i -> i.value();
            case Ast.LongLit l -> l.value();
            case Ast.DoubleLit d -> d.value();
            case Ast.StringLit s -> s.value();
            case Ast.BoolLit b -> b.value();
            case Ast.DateLit d -> d.epochDays();
            case Ast.UnaryExpr u -> {
                Object op = evalInsertConst(u.operand());
                if (op == null) yield null;
                if (u.op().equals("-")) {
                    if (op instanceof Integer i) yield -i;
                    if (op instanceof Long l) yield -l;
                    if (op instanceof Double d) yield -d;
                }
                if (u.op().equals("NOT") && op instanceof Boolean b) yield !b;
                throw new IllegalArgumentException("Unsupported unary INSERT expr: " + u);
            }
            case Ast.CastExpr ce -> {
                Object v = evalInsertConst(ce.expr());
                if (v == null) yield null;
                yield switch (ce.targetType()) {
                    case INTEGER -> ((Number) v).intValue();
                    case BIGINT -> ((Number) v).longValue();
                    case DOUBLE -> ((Number) v).doubleValue();
                    case BOOLEAN -> (v instanceof Boolean b) ? b : Boolean.parseBoolean(v.toString());
                    case DATE -> (v instanceof Integer i) ? i : com.duckdbj.types.DateUtil.parseDate(v.toString());
                    case VARCHAR -> v.toString();
                };
            }
            case Ast.BinaryExpr b -> {
                Object l = evalInsertConst(b.left());
                Object r = evalInsertConst(b.right());
                if (l == null || r == null) yield null;
                if (b.left() instanceof Ast.DateLit dl && b.right() instanceof Ast.IntervalLit iv) {
                    int sign = b.op().equals("+") ? 1 : -1;
                    int amt = sign * iv.amount();
                    yield switch (iv.unit()) {
                        case "DAY" -> com.duckdbj.types.DateUtil.addDays(dl.epochDays(), amt);
                        case "MONTH" -> com.duckdbj.types.DateUtil.addMonths(dl.epochDays(), amt);
                        case "YEAR" -> com.duckdbj.types.DateUtil.addYears(dl.epochDays(), amt);
                        default -> throw new IllegalArgumentException("Unsupported interval unit: " + iv.unit());
                    };
                }
                if (l instanceof Number ln && r instanceof Number rn) {
                    boolean isDbl = (l instanceof Double) || (r instanceof Double) || b.op().equals("/");
                    if (isDbl) {
                        double a = ln.doubleValue(), c = rn.doubleValue();
                        yield switch (b.op()) {
                            case "+" -> a + c;
                            case "-" -> a - c;
                            case "*" -> a * c;
                            case "/" -> a / c;
                            default -> throw new IllegalArgumentException("Unsupported INSERT op: " + b.op());
                        };
                    } else {
                        long a = ln.longValue(), c = rn.longValue();
                        yield switch (b.op()) {
                            case "+" -> a + c;
                            case "-" -> a - c;
                            case "*" -> a * c;
                            default -> throw new IllegalArgumentException("Unsupported INSERT op: " + b.op());
                        };
                    }
                }
                throw new IllegalArgumentException("Unsupported INSERT binary expr: " + b);
            }
            default -> throw new IllegalArgumentException("Unsupported expression in INSERT VALUES: " + expr);
        };
    }

    public QueryResult query(String sql) {
        Ast.Statement stmt = Parser.parse(sql);
        if (stmt instanceof Ast.SelectStmt sel) {
            return query(sel);
        }
        if (stmt instanceof Ast.ExplainStmt ex) {
            String planStr = explain(ex.query());
            ColumnarBuffer buf = new ColumnarBuffer(new com.duckdbj.types.DataType[]{com.duckdbj.types.DataType.VARCHAR}, 1);
            buf.rowCount = 1;
            byte[] b = planStr.getBytes(java.nio.charset.StandardCharsets.UTF_8);
            buf.appendStringRaw(0, 0, b, 0, b.length);
            return new QueryResult(new String[]{"plan"}, buf.types, buf);
        }
        throw new IllegalArgumentException("Expected SELECT statement, got: " + stmt.getClass().getSimpleName());
    }

    public QueryResult query(Ast.SelectStmt stmt) {
        LogicalPlan bound = new Binder(catalog).bind(stmt);
        LogicalPlan opt = Optimizer.optimize(bound);
        ColumnarBuffer out = PhysicalPlanner.execute(opt, ctx);
        return new QueryResult(opt.outputNames(), opt.outputTypes(), out);
    }

    public String explain(String sql) {
        Ast.Statement stmt = Parser.parse(sql);
        Ast.SelectStmt sel = stmt instanceof Ast.ExplainStmt ex ? ex.query() : (Ast.SelectStmt) stmt;
        return explain(sel);
    }

    public String explain(Ast.SelectStmt stmt) {
        LogicalPlan bound = new Binder(catalog).bind(stmt);
        LogicalPlan opt = Optimizer.optimize(bound);
        return PlanPrinter.format(opt);
    }

    public long loadCsv(String tableName, Path file, char delimiter, boolean hasHeader) throws IOException {
        Table t = catalog.require(tableName);
        return CsvLoader.load(t, file, (byte) delimiter, hasHeader, ctx.threads());
    }

    public void saveToFile(Path outFile) throws IOException {
        com.duckdbj.storage.disk.DuckFileWriter.saveTables(outFile, catalog.allTables(), ctx.threads());
    }

    public static DuckDBJ open(Path file, int threads, boolean cacheSegments) throws IOException {
        return open(file, threads, cacheSegments ? Long.MAX_VALUE : 0L);
    }

    public static DuckDBJ open(Path file, int threads, long bufferPoolBytes) throws IOException {
        DuckDBJ db = new DuckDBJ(threads);
        com.duckdbj.storage.disk.SegmentBufferPool pool =
                bufferPoolBytes > 0 ? new com.duckdbj.storage.disk.SegmentBufferPool(bufferPoolBytes) : null;
        java.nio.channels.FileChannel ch = com.duckdbj.storage.disk.DuckFileReader.open(file, db.catalog, pool);
        db.bufferPool = pool;
        db.openChannels.add(ch);
        return db;
    }

    public com.duckdbj.storage.disk.SegmentBufferPool bufferPool() {
        return bufferPool;
    }

    private com.duckdbj.storage.disk.SegmentBufferPool bufferPool;
    private final java.util.List<java.nio.channels.FileChannel> openChannels = new java.util.ArrayList<>();

    @Override
    public void close() {
        ctx.close();
        if (bufferPool != null) {
            bufferPool.clear();
        }
        for (java.nio.channels.FileChannel ch : openChannels) {
            try {
                ch.close();
            } catch (IOException ignored) {}
        }
        openChannels.clear();
    }
}
