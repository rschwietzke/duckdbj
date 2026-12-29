package com.duckdbj.sql;

import com.duckdbj.types.DataType;
import java.util.List;

public final class Ast {
    private Ast() {}

    public sealed interface Statement permits SelectStmt, CreateTableStmt, DropTableStmt, InsertStmt, ExplainStmt {}

    public record ExplainStmt(SelectStmt query) implements Statement {}

    public record DropTableStmt(String tableName, boolean ifExists) implements Statement {}

    public record ColumnDef(String name, DataType type) {}

    public record CreateTableStmt(String tableName, boolean ifNotExists, List<ColumnDef> columns) implements Statement {}

    public record InsertStmt(String tableName, List<String> columns, List<List<Expr>> rows) implements Statement {}

    public record SelectItem(Expr expr, String alias) {}

    public sealed interface TableRef permits BaseTableRef, DerivedTableRef, JoinRef {}

    public record BaseTableRef(String tableName, String alias) implements TableRef {}

    public record DerivedTableRef(SelectStmt subquery, String alias) implements TableRef {}

    public record JoinRef(TableRef left, TableRef right, Expr onCondition) implements TableRef {}

    public record OrderItem(Expr expr, boolean ascending, Boolean nullsFirst) {
        public OrderItem(Expr expr, boolean ascending) {
            this(expr, ascending, null);
        }
    }

    public record SelectStmt(
            boolean distinct,
            List<SelectItem> selectItems,
            List<TableRef> from,
            Expr where,
            List<Expr> groupBy,
            Expr having,
            List<OrderItem> orderBy,
            Integer limit,
            Integer offset
    ) implements Statement {
        public SelectStmt(List<SelectItem> selectItems, List<TableRef> from, Expr where,
                          List<Expr> groupBy, Expr having, List<OrderItem> orderBy, Integer limit) {
            this(false, selectItems, from, where, groupBy, having, orderBy, limit, null);
        }
    }

    public sealed interface Expr permits
            IntLit, LongLit, DoubleLit, StringLit, BoolLit, DateLit, IntervalLit, NullLit,
            ColRef, StarRef, UnaryExpr, BinaryExpr, BetweenExpr, LikeExpr, InListExpr,
            IsNullExpr, FuncCall, ExtractExpr, CastExpr, CoalesceExpr, CaseExpr {}

    public record IntLit(int value) implements Expr {}
    public record LongLit(long value) implements Expr {}
    public record DoubleLit(double value) implements Expr {}
    public record StringLit(String value) implements Expr {}
    public record BoolLit(boolean value) implements Expr {}
    public record DateLit(int epochDays, String raw) implements Expr {}
    public record IntervalLit(int amount, String unit) implements Expr {} // DAY, MONTH, YEAR
    public record NullLit() implements Expr {}

    public record ColRef(String qualifier, String column) implements Expr {}
    public record StarRef(String qualifier) implements Expr {}

    public record UnaryExpr(String op, Expr operand) implements Expr {} // "-", "NOT"
    public record BinaryExpr(String op, Expr left, Expr right) implements Expr {}
    public record BetweenExpr(Expr expr, Expr low, Expr high, boolean negated) implements Expr {}
    public record LikeExpr(Expr expr, String pattern, boolean negated) implements Expr {}
    public record InListExpr(Expr expr, List<Expr> values, boolean negated) implements Expr {}
    public record IsNullExpr(Expr expr, boolean negated) implements Expr {}
    public record FuncCall(String name, List<Expr> args, boolean isStar, boolean distinct) implements Expr {
        public FuncCall(String name, List<Expr> args, boolean isStar) {
            this(name, args, isStar, false);
        }
    }
    public record ExtractExpr(String field, Expr expr) implements Expr {} // YEAR, MONTH, DAY
    public record CastExpr(Expr expr, DataType targetType) implements Expr {}
    public record CoalesceExpr(List<Expr> args) implements Expr {}
    public record CaseWhen(Expr condition, Expr result) {}
    public record CaseExpr(List<CaseWhen> branches, Expr elseExpr) implements Expr {}
}
