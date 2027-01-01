package com.duckdbj.plan;

import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import java.nio.charset.StandardCharsets;
import java.util.BitSet;
import java.util.List;

/**
 * Typed bound expressions referencing input columns by integer index.
 */
public sealed interface BoundExpr permits
        BoundExpr.Const,
        BoundExpr.ColRef,
        BoundExpr.Unary,
        BoundExpr.Binary,
        BoundExpr.Between,
        BoundExpr.Like,
        BoundExpr.InList,
        BoundExpr.IsNull,
        BoundExpr.Extract,
        BoundExpr.Cast,
        BoundExpr.AggRef,
        BoundExpr.Coalesce,
        BoundExpr.Case {

    DataType type();

    void collectColumns(BitSet out);

    BoundExpr remap(int[] map);

    String pretty();

    default String canonicalKey() { return pretty(); }

    record Const(DataType type, Object value, byte[] stringBytes) implements BoundExpr {
        public static Const ofInt(int v) { return new Const(DataType.INTEGER, v, null); }
        public static Const ofLong(long v) { return new Const(DataType.BIGINT, v, null); }
        public static Const ofDouble(double v) { return new Const(DataType.DOUBLE, v, null); }
        public static Const ofBool(boolean v) { return new Const(DataType.BOOLEAN, v, null); }
        public static Const ofDate(int epochDays) { return new Const(DataType.DATE, epochDays, null); }
        public static Const ofString(String s) { return new Const(DataType.VARCHAR, s, s.getBytes(StandardCharsets.UTF_8)); }
        public static Const ofNull(DataType type) { return new Const(type, null, null); }
        public static Const ofInterval(int amt, String unit) { return new Const(DataType.INTEGER, new int[]{amt}, unit.getBytes(StandardCharsets.UTF_8)); }

        public boolean isNull() { return value == null; }
        public int asInt() { return ((Number) value).intValue(); }
        public long asLong() { return ((Number) value).longValue(); }
        public double asDouble() { return ((Number) value).doubleValue(); }
        public boolean asBool() { return (Boolean) value; }
        public String asString() { return (String) value; }

        @Override public void collectColumns(BitSet out) {}
        @Override public BoundExpr remap(int[] map) { return this; }
        @Override public String pretty() {
            if (value == null) return "NULL";
            if (type == DataType.DATE) return "DATE '" + DateUtil.formatDate((Integer) value) + "'";
            if (type == DataType.VARCHAR) return "'" + value + "'";
            return value.toString();
        }
        @Override public String canonicalKey() {
            if (value == null) return "NULL:" + type;
            if (value instanceof int[] arr && stringBytes != null) {
                return "INTERVAL:" + arr[0] + ":" + new String(stringBytes, StandardCharsets.UTF_8);
            }
            if (type == DataType.VARCHAR) {
                return "VARCHAR:'" + value + "'";
            }
            if (type == DataType.DOUBLE) {
                return "DOUBLE:" + Double.doubleToRawLongBits((Double) value);
            }
            return type + ":" + value;
        }
    }

    record ColRef(int index, String name, DataType type) implements BoundExpr {
        @Override public void collectColumns(BitSet out) { out.set(index); }
        @Override public BoundExpr remap(int[] map) {
            int mapped = map[index];
            if (mapped < 0) {
                throw new IllegalStateException("Column " + name + " (idx " + index + ") not present in remap");
            }
            return new ColRef(mapped, name, type);
        }
        @Override public String pretty() { return name; }
        @Override public String canonicalKey() { return "COL#" + index + ":" + type; }
    }

    record Unary(String op, BoundExpr operand, DataType type) implements BoundExpr {
        @Override public void collectColumns(BitSet out) { operand.collectColumns(out); }
        @Override public BoundExpr remap(int[] map) { return new Unary(op, operand.remap(map), type); }
        @Override public String pretty() { return op + "(" + operand.pretty() + ")"; }
        @Override public String canonicalKey() { return op + "(" + operand.canonicalKey() + "):" + type; }
    }

    record Binary(String op, BoundExpr left, BoundExpr right, DataType type) implements BoundExpr {
        @Override public void collectColumns(BitSet out) {
            left.collectColumns(out);
            right.collectColumns(out);
        }
        @Override public BoundExpr remap(int[] map) {
            return new Binary(op, left.remap(map), right.remap(map), type);
        }
        @Override public String pretty() {
            return "(" + left.pretty() + " " + op + " " + right.pretty() + ")";
        }
        @Override public String canonicalKey() {
            return "(" + left.canonicalKey() + " " + op + " " + right.canonicalKey() + "):" + type;
        }
    }

    record Between(BoundExpr expr, BoundExpr low, BoundExpr high, boolean negated) implements BoundExpr {
        @Override public DataType type() { return DataType.BOOLEAN; }
        @Override public void collectColumns(BitSet out) {
            expr.collectColumns(out);
            low.collectColumns(out);
            high.collectColumns(out);
        }
        @Override public BoundExpr remap(int[] map) {
            return new Between(expr.remap(map), low.remap(map), high.remap(map), negated);
        }
        @Override public String pretty() {
            return expr.pretty() + (negated ? " NOT BETWEEN " : " BETWEEN ") + low.pretty() + " AND " + high.pretty();
        }
        @Override public String canonicalKey() {
            return expr.canonicalKey() + (negated ? " NOT BETWEEN " : " BETWEEN ")
                    + low.canonicalKey() + " AND " + high.canonicalKey();
        }
    }

    record Like(BoundExpr expr, String pattern, byte[] needle, LikeKind kind, boolean negated) implements BoundExpr {
        public enum LikeKind { EXACT, PREFIX, SUFFIX, CONTAINS, GENERAL }

        public static Like create(BoundExpr expr, String pattern, boolean negated) {
            int firstPct = pattern.indexOf('%');
            int lastPct = pattern.lastIndexOf('%');
            boolean hasUnderscore = pattern.indexOf('_') >= 0;
            LikeKind kind;
            String core;
            if (hasUnderscore) {
                kind = LikeKind.GENERAL;
                core = pattern;
            } else if (firstPct == -1) {
                kind = LikeKind.EXACT;
                core = pattern;
            } else if (firstPct == 0 && lastPct == pattern.length() - 1 && pattern.indexOf('%', 1) == pattern.length() - 1) {
                kind = LikeKind.CONTAINS;
                core = pattern.substring(1, pattern.length() - 1);
            } else if (firstPct == pattern.length() - 1) {
                kind = LikeKind.PREFIX;
                core = pattern.substring(0, pattern.length() - 1);
            } else if (firstPct == 0 && lastPct == 0) {
                kind = LikeKind.SUFFIX;
                core = pattern.substring(1);
            } else {
                kind = LikeKind.GENERAL;
                core = pattern;
            }
            return new Like(expr, pattern, core.getBytes(StandardCharsets.UTF_8), kind, negated);
        }

        @Override public DataType type() { return DataType.BOOLEAN; }
        @Override public void collectColumns(BitSet out) { expr.collectColumns(out); }
        @Override public BoundExpr remap(int[] map) { return new Like(expr.remap(map), pattern, needle, kind, negated); }
        @Override public String pretty() {
            return expr.pretty() + (negated ? " NOT LIKE '" : " LIKE '") + pattern + "'";
        }
        @Override public String canonicalKey() {
            return expr.canonicalKey() + (negated ? " NOT LIKE '" : " LIKE '") + pattern + "'";
        }
    }

    record InList(BoundExpr expr, List<BoundExpr> values, boolean negated) implements BoundExpr {
        @Override public DataType type() { return DataType.BOOLEAN; }
        @Override public void collectColumns(BitSet out) {
            expr.collectColumns(out);
            for (BoundExpr v : values) v.collectColumns(out);
        }
        @Override public BoundExpr remap(int[] map) {
            return new InList(expr.remap(map), values.stream().map(v -> v.remap(map)).toList(), negated);
        }
        @Override public String pretty() {
            StringBuilder sb = new StringBuilder();
            sb.append(expr.pretty()).append(negated ? " NOT IN (" : " IN (");
            for (int i = 0; i < values.size(); i++) {
                if (i > 0) sb.append(", ");
                sb.append(values.get(i).pretty());
            }
            return sb.append(')').toString();
        }
        @Override public String canonicalKey() {
            StringBuilder sb = new StringBuilder();
            sb.append(expr.canonicalKey()).append(negated ? " NOT IN (" : " IN (");
            for (int i = 0; i < values.size(); i++) {
                if (i > 0) sb.append(", ");
                sb.append(values.get(i).canonicalKey());
            }
            return sb.append(')').toString();
        }
    }

    record IsNull(BoundExpr expr, boolean negated) implements BoundExpr {
        @Override public DataType type() { return DataType.BOOLEAN; }
        @Override public void collectColumns(BitSet out) { expr.collectColumns(out); }
        @Override public BoundExpr remap(int[] map) { return new IsNull(expr.remap(map), negated); }
        @Override public String pretty() {
            return expr.pretty() + (negated ? " IS NOT NULL" : " IS NULL");
        }
        @Override public String canonicalKey() {
            return expr.canonicalKey() + (negated ? " IS NOT NULL" : " IS NULL");
        }
    }

    record Extract(String field, BoundExpr expr) implements BoundExpr {
        @Override public DataType type() { return DataType.INTEGER; }
        @Override public void collectColumns(BitSet out) { expr.collectColumns(out); }
        @Override public BoundExpr remap(int[] map) { return new Extract(field, expr.remap(map)); }
        @Override public String pretty() { return "EXTRACT(" + field + " FROM " + expr.pretty() + ")"; }
        @Override public String canonicalKey() { return "EXTRACT(" + field + " FROM " + expr.canonicalKey() + ")"; }
    }

    record Cast(BoundExpr expr, DataType targetType) implements BoundExpr {
        @Override public DataType type() { return targetType; }
        @Override public void collectColumns(BitSet out) { expr.collectColumns(out); }
        @Override public BoundExpr remap(int[] map) { return new Cast(expr.remap(map), targetType); }
        @Override public String pretty() { return "CAST(" + expr.pretty() + " AS " + targetType + ")"; }
        @Override public String canonicalKey() { return "CAST(" + expr.canonicalKey() + " AS " + targetType + ")"; }
    }

    record AggRef(int aggIndex, String label, DataType type) implements BoundExpr {
        @Override public void collectColumns(BitSet out) { out.set(aggIndex); }
        @Override public BoundExpr remap(int[] map) { return new AggRef(map[aggIndex], label, type); }
        @Override public String pretty() { return label; }
        @Override public String canonicalKey() { return "AGG#" + aggIndex + ":" + type; }
    }

    record CaseBranch(BoundExpr cond, BoundExpr result) {}

    record Case(List<CaseBranch> branches, BoundExpr elseExpr, DataType type) implements BoundExpr {
        @Override public void collectColumns(BitSet out) {
            for (CaseBranch b : branches) {
                b.cond().collectColumns(out);
                b.result().collectColumns(out);
            }
            if (elseExpr != null) elseExpr.collectColumns(out);
        }
        @Override public BoundExpr remap(int[] map) {
            return new Case(
                    branches.stream().map(b -> new CaseBranch(b.cond().remap(map), b.result().remap(map))).toList(),
                    elseExpr != null ? elseExpr.remap(map) : null,
                    type
            );
        }
        @Override public String pretty() {
            StringBuilder sb = new StringBuilder("CASE");
            for (CaseBranch b : branches) {
                sb.append(" WHEN ").append(b.cond().pretty()).append(" THEN ").append(b.result().pretty());
            }
            if (elseExpr != null) {
                sb.append(" ELSE ").append(elseExpr.pretty());
            }
            return sb.append(" END").toString();
        }
        @Override public String canonicalKey() {
            StringBuilder sb = new StringBuilder("CASE");
            for (CaseBranch b : branches) {
                sb.append(" WHEN ").append(b.cond().canonicalKey()).append(" THEN ").append(b.result().canonicalKey());
            }
            if (elseExpr != null) {
                sb.append(" ELSE ").append(elseExpr.canonicalKey());
            }
            return sb.append(" END:").append(type).toString();
        }
    }

    record Coalesce(List<BoundExpr> args, DataType type) implements BoundExpr {
        @Override public void collectColumns(BitSet out) {
            for (BoundExpr a : args) a.collectColumns(out);
        }
        @Override public BoundExpr remap(int[] map) {
            return new Coalesce(args.stream().map(a -> a.remap(map)).toList(), type);
        }
        @Override public String pretty() {
            return "COALESCE(" + String.join(", ", args.stream().map(BoundExpr::pretty).toList()) + ")";
        }
        @Override public String canonicalKey() {
            return "COALESCE(" + String.join(", ", args.stream().map(BoundExpr::canonicalKey).toList()) + "):" + type;
        }
    }

    record AggSpec(AggFunc func, BoundExpr arg, DataType outputType, String label, boolean distinct) {
        public enum AggFunc { SUM, AVG, COUNT_STAR, COUNT, MIN, MAX }

        public AggSpec(AggFunc func, BoundExpr arg, DataType outputType, String label) {
            this(func, arg, outputType, label, false);
        }

        public void collectColumns(BitSet out) {
            if (arg != null) arg.collectColumns(out);
        }

        public AggSpec remap(int[] map) {
            return new AggSpec(func, arg != null ? arg.remap(map) : null, outputType, label, distinct);
        }

        public String pretty() {
            if (func == AggFunc.COUNT_STAR) return "COUNT(*)";
            return func + "(" + (distinct ? "DISTINCT " : "") + (arg != null ? arg.pretty() : "") + ")";
        }
    }

    record SortKey(int colIndex, boolean ascending, boolean nullsFirst) {
        public SortKey(int colIndex, boolean ascending) {
            this(colIndex, ascending, false);
        }
    }
}
