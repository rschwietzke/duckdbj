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
            case Ast.SelectStmt sel -> query(sel);
            case Ast.ExplainStmt ex -> explain(ex.query());
        }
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
        DuckDBJ db = new DuckDBJ(threads);
        java.nio.channels.FileChannel ch = com.duckdbj.storage.disk.DuckFileReader.open(file, db.catalog, cacheSegments);
        db.openChannels.add(ch);
        return db;
    }

    private final java.util.List<java.nio.channels.FileChannel> openChannels = new java.util.ArrayList<>();

    @Override
    public void close() {
        ctx.close();
        for (java.nio.channels.FileChannel ch : openChannels) {
            try {
                ch.close();
            } catch (IOException ignored) {}
        }
        openChannels.clear();
    }
}
