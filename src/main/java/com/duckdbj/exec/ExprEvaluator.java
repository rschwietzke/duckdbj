package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import com.duckdbj.vector.BooleanColumnVector;
import com.duckdbj.vector.ColumnVector;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.DoubleColumnVector;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.SimdKernels;
import com.duckdbj.vector.StringColumnVector;
import com.duckdbj.vector.VectorConstants;
import java.util.Arrays;

/**
 * Vectorized expression and predicate evaluator operating on 2048-row DataChunks.
 * Includes:
 *  - Dense SIMD filter fast paths (keeps sel=null when 100% of rows match!)
 *  - SelectionVector-aware tight primitive filter loops (zero AST recursion!)
 *  - Vectorized DOUBLE arithmetic tree evaluation using thread-local scratch arrays
 *  - Dictionary-code string equality and zero-allocation UTF-8 LIKE matching
 */
public final class ExprEvaluator {
    private static final ThreadLocal<double[][]> DOUBLE_SCRATCH = ThreadLocal.withInitial(() -> {
        double[][] pool = new double[8][];
        for (int i = 0; i < pool.length; i++) pool[i] = new double[VectorConstants.STANDARD_VECTOR_SIZE];
        return pool;
    });

    private ExprEvaluator() {}

    public static int cmpOpCode(String op) {
        return switch (op) {
            case "=" -> 0;
            case "<>" -> 1;
            case "<" -> 2;
            case "<=" -> 3;
            case ">" -> 4;
            case ">=" -> 5;
            default -> -1;
        };
    }

    /**
     * Filters chunk in-place by updating chunk.sel. Returns active row count.
     * Preserves chunk.sel == null when all rows match a dense filter!
     */
    public static int applyFilter(BoundExpr pred, DataChunk chunk, SelectionVector scratch, boolean simd) {
        int active = chunk.size();
        if (active == 0) return 0;

        if (pred instanceof BoundExpr.Binary b && b.op().equals("AND")) {
            int rem = applyFilter(b.left(), chunk, scratch, simd);
            if (rem == 0) return 0;
            return applyFilter(b.right(), chunk, scratch, simd);
        }

        // Dense fast paths using SIMD / tight primitive loops
        if (chunk.sel == null) {
            int n = -1;
            if (pred instanceof BoundExpr.Between bt && !bt.negated()
                    && bt.expr() instanceof BoundExpr.ColRef cr
                    && bt.low() instanceof BoundExpr.Const lo && bt.high() instanceof BoundExpr.Const hi) {
                ColumnVector v = chunk.vectors[cr.index()];
                if (v.validity.allValid) {
                    if (cr.type() == DataType.INTEGER || cr.type() == DataType.DATE) {
                        n = SimdKernels.filterIntRange(((IntColumnVector) v).data, chunk.count,
                                lo.asInt(), true, hi.asInt(), true, scratch.indices, simd);
                    } else if (cr.type() == DataType.DOUBLE) {
                        n = SimdKernels.filterDoubleRange(((DoubleColumnVector) v).data, chunk.count,
                                lo.asDouble(), true, hi.asDouble(), true, scratch.indices, simd);
                    }
                }
            } else if (pred instanceof BoundExpr.Binary b) {
                int cmp = cmpOpCode(b.op());
                if (cmp >= 0 && b.left() instanceof BoundExpr.ColRef cr && b.right() instanceof BoundExpr.Const c && !c.isNull()) {
                    ColumnVector v = chunk.vectors[cr.index()];
                    if (v.validity.allValid) {
                        if (cr.type() == DataType.INTEGER || cr.type() == DataType.DATE) {
                            n = SimdKernels.filterIntCmp(((IntColumnVector) v).data, chunk.count,
                                    c.asInt(), cmp, scratch.indices, simd);
                        } else if (cr.type() == DataType.DOUBLE) {
                            n = SimdKernels.filterDoubleCmp(((DoubleColumnVector) v).data, chunk.count,
                                    c.asDouble(), cmp, scratch.indices, simd);
                        } else if (cr.type() == DataType.VARCHAR && (cmp == 0 || cmp == 1)) {
                            n = filterStringEqDense((StringColumnVector) v, chunk.count, c.stringBytes(), cmp == 0, scratch.indices);
                        }
                    }
                }
            } else if (pred instanceof BoundExpr.Like lk && lk.expr() instanceof BoundExpr.ColRef cr) {
                StringColumnVector sv = (StringColumnVector) chunk.vectors[cr.index()];
                int out = 0;
                for (int i = 0; i < chunk.count; i++) {
                    if (sv.validity.isValid(i) && evalLike(sv, i, lk)) {
                        scratch.indices[out++] = i;
                    }
                }
                n = out;
            }
            if (n >= 0) {
                if (n == chunk.count) {
                    chunk.sel = null; // keep dense!
                } else {
                    scratch.size = n;
                    chunk.sel = scratch;
                }
                return n;
            }
        } else {
            // SelectionVector-aware tight primitive filter loops (zero AST dispatch!)
            int[] inIdx = chunk.sel.indices;
            int cnt = chunk.sel.size;
            int[] outIdx = scratch.indices;
            int out = -1;

            if (pred instanceof BoundExpr.Between bt && !bt.negated()
                    && bt.expr() instanceof BoundExpr.ColRef cr
                    && bt.low() instanceof BoundExpr.Const lo && bt.high() instanceof BoundExpr.Const hi) {
                ColumnVector v = chunk.vectors[cr.index()];
                if (v.validity.allValid) {
                    out = 0;
                    if (cr.type() == DataType.INTEGER || cr.type() == DataType.DATE) {
                        int[] d = ((IntColumnVector) v).data;
                        int lv = lo.asInt(), hv = hi.asInt();
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            int val = d[r];
                            if (val >= lv && val <= hv) outIdx[out++] = r;
                        }
                    } else if (cr.type() == DataType.DOUBLE) {
                        double[] d = ((DoubleColumnVector) v).data;
                        double lv = lo.asDouble(), hv = hi.asDouble();
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            double val = d[r];
                            if (val >= lv && val <= hv) outIdx[out++] = r;
                        }
                    } else {
                        out = -1;
                    }
                }
            } else if (pred instanceof BoundExpr.Binary b) {
                int cmp = cmpOpCode(b.op());
                if (cmp >= 0 && b.left() instanceof BoundExpr.ColRef cr && b.right() instanceof BoundExpr.Const c && !c.isNull()) {
                    ColumnVector v = chunk.vectors[cr.index()];
                    if (v.validity.allValid) {
                        if (cr.type() == DataType.INTEGER || cr.type() == DataType.DATE) {
                            out = filterIntCmpSel(((IntColumnVector) v).data, inIdx, cnt, c.asInt(), cmp, outIdx);
                        } else if (cr.type() == DataType.DOUBLE) {
                            out = filterDoubleCmpSel(((DoubleColumnVector) v).data, inIdx, cnt, c.asDouble(), cmp, outIdx);
                        } else if (cr.type() == DataType.VARCHAR && (cmp == 0 || cmp == 1)) {
                            out = filterStringEqSel((StringColumnVector) v, inIdx, cnt, c.stringBytes(), cmp == 0, outIdx);
                        }
                    }
                }
            }
            if (out >= 0) {
                scratch.size = out;
                chunk.sel = scratch;
                return out;
            }
        }

        // General path
        int[] outIdx = scratch.indices;
        int out = 0;
        if (chunk.sel == null) {
            for (int i = 0; i < chunk.count; i++) {
                if (evalPredicateRow(pred, chunk, i)) {
                    outIdx[out++] = i;
                }
            }
            if (out == chunk.count) {
                chunk.sel = null;
                return out;
            }
        } else {
            int[] inIdx = chunk.sel.indices;
            int n = chunk.sel.size;
            for (int i = 0; i < n; i++) {
                int r = inIdx[i];
                if (evalPredicateRow(pred, chunk, r)) {
                    outIdx[out++] = r;
                }
            }
        }
        scratch.size = out;
        chunk.sel = scratch;
        return out;
    }

    private static int filterIntCmpSel(int[] d, int[] inIdx, int cnt, int val, int cmp, int[] outIdx) {
        int out = 0;
        switch (cmp) {
            case 0 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] == val) outIdx[out++] = r; } }
            case 1 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] != val) outIdx[out++] = r; } }
            case 2 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] < val) outIdx[out++] = r; } }
            case 3 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] <= val) outIdx[out++] = r; } }
            case 4 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] > val) outIdx[out++] = r; } }
            case 5 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] >= val) outIdx[out++] = r; } }
        }
        return out;
    }

    private static int filterDoubleCmpSel(double[] d, int[] inIdx, int cnt, double val, int cmp, int[] outIdx) {
        int out = 0;
        switch (cmp) {
            case 0 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] == val) outIdx[out++] = r; } }
            case 1 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] != val) outIdx[out++] = r; } }
            case 2 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] < val) outIdx[out++] = r; } }
            case 3 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] <= val) outIdx[out++] = r; } }
            case 4 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] > val) outIdx[out++] = r; } }
            case 5 -> { for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (d[r] >= val) outIdx[out++] = r; } }
        }
        return out;
    }

    private static int filterStringEqDense(StringColumnVector sv, int count, byte[] target, boolean isEq, int[] outIdx) {
        int out = 0;
        if (sv.isDictionaryEncoded) {
            int matchCode = -1;
            for (int d = 0; d < sv.dictSize; d++) {
                if (Arrays.equals(sv.dictValues[d], target)) {
                    matchCode = d;
                    break;
                }
            }
            int[] codes = sv.dictCodes;
            if (isEq) {
                if (matchCode >= 0) {
                    for (int i = 0; i < count; i++) if (codes[i] == matchCode) outIdx[out++] = i;
                }
            } else {
                if (matchCode < 0) return count;
                for (int i = 0; i < count; i++) if (codes[i] != matchCode) outIdx[out++] = i;
            }
        } else {
            for (int i = 0; i < count; i++) {
                if (sv.equalsRow(i, target) == isEq) outIdx[out++] = i;
            }
        }
        return out;
    }

    private static int filterStringEqSel(StringColumnVector sv, int[] inIdx, int cnt, byte[] target, boolean isEq, int[] outIdx) {
        int out = 0;
        if (sv.isDictionaryEncoded) {
            int matchCode = -1;
            for (int d = 0; d < sv.dictSize; d++) {
                if (Arrays.equals(sv.dictValues[d], target)) {
                    matchCode = d;
                    break;
                }
            }
            int[] codes = sv.dictCodes;
            if (isEq) {
                if (matchCode >= 0) {
                    for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (codes[r] == matchCode) outIdx[out++] = r; }
                }
            } else {
                if (matchCode < 0) { System.arraycopy(inIdx, 0, outIdx, 0, cnt); return cnt; }
                for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (codes[r] != matchCode) outIdx[out++] = r; }
            }
        } else {
            for (int i = 0; i < cnt; i++) {
                int r = inIdx[i];
                if (sv.equalsRow(r, target) == isEq) outIdx[out++] = r;
            }
        }
        return out;
    }

    public static boolean evalPredicateRow(BoundExpr expr, DataChunk chunk, int row) {
        return switch (expr) {
            case BoundExpr.Const c -> !c.isNull() && c.asBool();
            case BoundExpr.Unary u -> {
                if (u.op().equals("NOT")) yield !evalPredicateRow(u.operand(), chunk, row);
                throw new UnsupportedOperationException("Unary predicate op: " + u.op());
            }
            case BoundExpr.Binary b -> {
                String op = b.op();
                if (op.equals("AND")) yield evalPredicateRow(b.left(), chunk, row) && evalPredicateRow(b.right(), chunk, row);
                if (op.equals("OR")) yield evalPredicateRow(b.left(), chunk, row) || evalPredicateRow(b.right(), chunk, row);
                int cmp = cmpOpCode(op);
                if (cmp >= 0) yield evalCmpRow(b.left(), b.right(), cmp, chunk, row);
                throw new UnsupportedOperationException("Binary predicate op: " + op);
            }
            case BoundExpr.Between bt -> {
                boolean ok;
                DataType t = bt.expr().type();
                if (t == DataType.INTEGER || t == DataType.DATE) {
                    int v = evalIntRow(bt.expr(), chunk, row);
                    ok = v >= evalIntRow(bt.low(), chunk, row) && v <= evalIntRow(bt.high(), chunk, row);
                } else if (t == DataType.BIGINT) {
                    long v = evalLongRow(bt.expr(), chunk, row);
                    ok = v >= evalLongRow(bt.low(), chunk, row) && v <= evalLongRow(bt.high(), chunk, row);
                } else {
                    double v = evalDoubleRow(bt.expr(), chunk, row);
                    ok = v >= evalDoubleRow(bt.low(), chunk, row) && v <= evalDoubleRow(bt.high(), chunk, row);
                }
                yield bt.negated() != ok;
            }
            case BoundExpr.Like lk -> {
                if (lk.expr() instanceof BoundExpr.ColRef cr) {
                    StringColumnVector sv = (StringColumnVector) chunk.vectors[cr.index()];
                    yield sv.validity.isValid(row) && evalLike(sv, row, lk);
                }
                throw new UnsupportedOperationException("LIKE on non-column expression");
            }
            case BoundExpr.InList in -> {
                boolean found = false;
                for (BoundExpr v : in.values()) {
                    if (evalCmpRow(in.expr(), v, 0, chunk, row)) { found = true; break; }
                }
                yield in.negated() != found;
            }
            case BoundExpr.IsNull isn -> isn.negated() != isNullRow(isn.expr(), chunk, row);
            case BoundExpr.ColRef cr -> {
                BooleanColumnVector bv = (BooleanColumnVector) chunk.vectors[cr.index()];
                yield bv.validity.isValid(row) && bv.data[row] != 0;
            }
            default -> throw new UnsupportedOperationException("Unsupported predicate: " + expr);
        };
    }

    private static boolean isNullRow(BoundExpr expr, DataChunk chunk, int row) {
        if (expr instanceof BoundExpr.ColRef cr) return !chunk.vectors[cr.index()].validity.isValid(row);
        if (expr instanceof BoundExpr.Const c) return c.isNull();
        return false;
    }

    private static boolean evalCmpRow(BoundExpr left, BoundExpr right, int cmp, DataChunk chunk, int row) {
        if (isNullRow(left, chunk, row) || isNullRow(right, chunk, row)) return false;
        DataType lt = left.type();
        DataType rt = right.type();
        if (lt == DataType.VARCHAR || rt == DataType.VARCHAR) {
            byte[] lb, rb;
            int lo, ll, ro, rl;
            if (left instanceof BoundExpr.ColRef cr) {
                StringColumnVector sv = (StringColumnVector) chunk.vectors[cr.index()];
                lb = sv.getBytesRef(row); lo = sv.getOffset(row); ll = sv.getLength(row);
            } else {
                lb = ((BoundExpr.Const) left).stringBytes(); lo = 0; ll = lb.length;
            }
            if (right instanceof BoundExpr.ColRef cr) {
                StringColumnVector sv = (StringColumnVector) chunk.vectors[cr.index()];
                rb = sv.getBytesRef(row); ro = sv.getOffset(row); rl = sv.getLength(row);
            } else {
                rb = ((BoundExpr.Const) right).stringBytes(); ro = 0; rl = rb.length;
            }
            int c = StringColumnVector.compareBytes(lb, lo, ll, rb, ro, rl);
            return switch (cmp) {
                case 0 -> c == 0;
                case 1 -> c != 0;
                case 2 -> c < 0;
                case 3 -> c <= 0;
                case 4 -> c > 0;
                case 5 -> c >= 0;
                default -> false;
            };
        }
        if (lt == DataType.DOUBLE || rt == DataType.DOUBLE) {
            return SimdKernels.evalCmpDouble(evalDoubleRow(left, chunk, row), evalDoubleRow(right, chunk, row), cmp);
        }
        if (lt == DataType.BIGINT || rt == DataType.BIGINT) {
            long a = evalLongRow(left, chunk, row);
            long b = evalLongRow(right, chunk, row);
            return switch (cmp) {
                case 0 -> a == b;
                case 1 -> a != b;
                case 2 -> a < b;
                case 3 -> a <= b;
                case 4 -> a > b;
                case 5 -> a >= b;
                default -> false;
            };
        }
        return SimdKernels.evalCmpInt(evalIntRow(left, chunk, row), evalIntRow(right, chunk, row), cmp);
    }

    private static boolean evalLike(StringColumnVector sv, int row, BoundExpr.Like lk) {
        byte[] b = sv.getBytesRef(row);
        int off = sv.getOffset(row);
        int len = sv.getLength(row);
        byte[] needle = lk.needle();
        boolean matched = switch (lk.kind()) {
            case CONTAINS -> StringColumnVector.containsBytes(b, off, len, needle);
            case EXACT -> len == needle.length && Arrays.equals(b, off, off + len, needle, 0, needle.length);
            case PREFIX -> len >= needle.length && Arrays.equals(b, off, off + needle.length, needle, 0, needle.length);
            case SUFFIX -> len >= needle.length && Arrays.equals(b, off + len - needle.length, off + len, needle, 0, needle.length);
            case GENERAL -> matchGeneralLike(b, off, len, needle);
        };
        return lk.negated() != matched;
    }

    private static boolean matchGeneralLike(byte[] text, int tOff, int tLen, byte[] pat) {
        int ti = tOff, tEnd = tOff + tLen;
        int pi = 0, pLen = pat.length;
        int starIdx = -1, matchIdx = -1;
        while (ti < tEnd) {
            if (pi < pLen && (pat[pi] == '_' || pat[pi] == text[ti])) {
                pi++; ti++;
            } else if (pi < pLen && pat[pi] == '%') {
                starIdx = pi++; matchIdx = ti;
            } else if (starIdx != -1) {
                pi = starIdx + 1; ti = ++matchIdx;
            } else {
                return false;
            }
        }
        while (pi < pLen && pat[pi] == '%') pi++;
        return pi == pLen;
    }

    // =========================================================================
    // Vectorized dense expression evaluation
    // =========================================================================

    public static void evalExpression(BoundExpr expr, DataChunk input, ColumnVector out, boolean simd) {
        int count = input.size();
        SelectionVector sel = input.sel;
        out.reset();
        out.ensureCapacity(count);
        if (count == 0) return;

        if (expr instanceof BoundExpr.ColRef cr) {
            out.copyAllFrom(input.vectors[cr.index()], input.count, sel);
            return;
        }
        if (expr instanceof BoundExpr.AggRef ar) {
            out.copyAllFrom(input.vectors[ar.aggIndex()], input.count, sel);
            return;
        }

        // Vectorized DOUBLE arithmetic fast path (handles Q1, Q3, Q5, Q6, Q9, M2 with zero AST recursion!)
        if (out.type == DataType.DOUBLE && isVectorizableDoubleExpr(expr)) {
            double[] dst = ((DoubleColumnVector) out).data;
            int[] idx = sel != null ? sel.indices : null;
            if (evalDoubleVec(expr, input, idx, count, dst, 0, DOUBLE_SCRATCH.get(), simd)) {
                return;
            }
        }

        // Dense fast path for EXTRACT(YEAR FROM date_col)
        if (expr instanceof BoundExpr.Extract ex && ex.field().equals("YEAR") && ex.expr() instanceof BoundExpr.ColRef cr) {
            IntColumnVector src = (IntColumnVector) input.vectors[cr.index()];
            IntColumnVector dst = (IntColumnVector) out;
            if (sel == null) {
                for (int i = 0; i < count; i++) dst.data[i] = DateUtil.extractYear(src.data[i]);
            } else {
                int[] idx = sel.indices;
                for (int i = 0; i < count; i++) dst.data[i] = DateUtil.extractYear(src.data[idx[i]]);
            }
            return;
        }

        int[] idx = sel != null ? sel.indices : null;
        switch (out.type) {
            case INTEGER, DATE -> {
                int[] d = ((IntColumnVector) out).data;
                for (int i = 0; i < count; i++) d[i] = evalIntRow(expr, input, idx != null ? idx[i] : i);
            }
            case BIGINT -> {
                long[] d = ((LongColumnVector) out).data;
                for (int i = 0; i < count; i++) d[i] = evalLongRow(expr, input, idx != null ? idx[i] : i);
            }
            case DOUBLE -> {
                double[] d = ((DoubleColumnVector) out).data;
                for (int i = 0; i < count; i++) d[i] = evalDoubleRow(expr, input, idx != null ? idx[i] : i);
            }
            case BOOLEAN -> {
                byte[] d = ((BooleanColumnVector) out).data;
                for (int i = 0; i < count; i++) d[i] = (byte) (evalPredicateRow(expr, input, idx != null ? idx[i] : i) ? 1 : 0);
            }
            case VARCHAR -> {
                StringColumnVector sv = (StringColumnVector) out;
                if (expr instanceof BoundExpr.Const c) {
                    byte[] b = c.stringBytes();
                    for (int i = 0; i < count; i++) sv.setString(i, b, 0, b.length);
                } else {
                    throw new UnsupportedOperationException("Unsupported string expression: " + expr);
                }
            }
        }
    }

    private static boolean isVectorizableDoubleExpr(BoundExpr expr) {
        return switch (expr) {
            case BoundExpr.Const c -> !c.isNull() && c.type().isNumeric();
            case BoundExpr.ColRef cr -> cr.type().isNumeric();
            case BoundExpr.AggRef ar -> ar.type().isNumeric();
            case BoundExpr.Binary b -> (b.op().equals("+") || b.op().equals("-") || b.op().equals("*") || b.op().equals("/"))
                    && isVectorizableDoubleExpr(b.left()) && isVectorizableDoubleExpr(b.right());
            default -> false;
        };
    }

    private static boolean evalDoubleVec(BoundExpr expr, DataChunk input, int[] idx, int count,
                                         double[] dst, int depth, double[][] scratch, boolean simd) {
        if (depth >= scratch.length || count > VectorConstants.STANDARD_VECTOR_SIZE) return false;
        if (expr instanceof BoundExpr.Binary b) {
            String op = b.op();
            // Special fused fast path for colA * colB
            if (b.left() instanceof BoundExpr.ColRef lc && b.right() instanceof BoundExpr.ColRef rc
                    && lc.type() == DataType.DOUBLE && rc.type() == DataType.DOUBLE
                    && input.vectors[lc.index()].validity.allValid && input.vectors[rc.index()].validity.allValid) {
                double[] a = ((DoubleColumnVector) input.vectors[lc.index()]).data;
                double[] c = ((DoubleColumnVector) input.vectors[rc.index()]).data;
                if (idx == null) {
                    switch (op) {
                        case "*" -> { for (int i = 0; i < count; i++) dst[i] = a[i] * c[i]; }
                        case "+" -> { for (int i = 0; i < count; i++) dst[i] = a[i] + c[i]; }
                        case "-" -> { for (int i = 0; i < count; i++) dst[i] = a[i] - c[i]; }
                        case "/" -> { for (int i = 0; i < count; i++) dst[i] = a[i] / c[i]; }
                    }
                } else {
                    switch (op) {
                        case "*" -> { for (int i = 0; i < count; i++) { int r = idx[i]; dst[i] = a[r] * c[r]; } }
                        case "+" -> { for (int i = 0; i < count; i++) { int r = idx[i]; dst[i] = a[r] + c[r]; } }
                        case "-" -> { for (int i = 0; i < count; i++) { int r = idx[i]; dst[i] = a[r] - c[r]; } }
                        case "/" -> { for (int i = 0; i < count; i++) { int r = idx[i]; dst[i] = a[r] / c[r]; } }
                    }
                }
                return true;
            }
            // Special fused fast path for const op col (e.g. 1 - l_discount, 1 + l_tax)
            if (b.left() instanceof BoundExpr.Const lc && b.right() instanceof BoundExpr.ColRef rc
                    && rc.type() == DataType.DOUBLE && input.vectors[rc.index()].validity.allValid) {
                double lv = lc.asDouble();
                double[] c = ((DoubleColumnVector) input.vectors[rc.index()]).data;
                if (idx == null) {
                    switch (op) {
                        case "-" -> { for (int i = 0; i < count; i++) dst[i] = lv - c[i]; }
                        case "+" -> { for (int i = 0; i < count; i++) dst[i] = lv + c[i]; }
                        case "*" -> { for (int i = 0; i < count; i++) dst[i] = lv * c[i]; }
                        case "/" -> { for (int i = 0; i < count; i++) dst[i] = lv / c[i]; }
                    }
                } else {
                    switch (op) {
                        case "-" -> { for (int i = 0; i < count; i++) dst[i] = lv - c[idx[i]]; }
                        case "+" -> { for (int i = 0; i < count; i++) dst[i] = lv + c[idx[i]]; }
                        case "*" -> { for (int i = 0; i < count; i++) dst[i] = lv * c[idx[i]]; }
                        case "/" -> { for (int i = 0; i < count; i++) dst[i] = lv / c[idx[i]]; }
                    }
                }
                return true;
            }
            // General vectorized binary tree using scratch buffers
            double[] rightBuf = scratch[depth];
            if (!evalDoubleVec(b.left(), input, idx, count, dst, depth + 1, scratch, simd)) return false;
            if (!evalDoubleVec(b.right(), input, idx, count, rightBuf, depth + 1, scratch, simd)) return false;
            switch (op) {
                case "*" -> { for (int i = 0; i < count; i++) dst[i] *= rightBuf[i]; }
                case "+" -> { for (int i = 0; i < count; i++) dst[i] += rightBuf[i]; }
                case "-" -> { for (int i = 0; i < count; i++) dst[i] -= rightBuf[i]; }
                case "/" -> { for (int i = 0; i < count; i++) dst[i] /= rightBuf[i]; }
            }
            return true;
        }
        if (expr instanceof BoundExpr.Const c) {
            Arrays.fill(dst, 0, count, c.asDouble());
            return true;
        }
        if (expr instanceof BoundExpr.ColRef cr) {
            ColumnVector v = input.vectors[cr.index()];
            if (!v.validity.allValid) return false;
            if (v instanceof DoubleColumnVector dv) {
                double[] src = dv.data;
                if (idx == null) System.arraycopy(src, 0, dst, 0, count);
                else for (int i = 0; i < count; i++) dst[i] = src[idx[i]];
                return true;
            }
            if (v instanceof IntColumnVector iv) {
                int[] src = iv.data;
                if (idx == null) for (int i = 0; i < count; i++) dst[i] = src[i];
                else for (int i = 0; i < count; i++) dst[i] = src[idx[i]];
                return true;
            }
            if (v instanceof LongColumnVector lv) {
                long[] src = lv.data;
                if (idx == null) for (int i = 0; i < count; i++) dst[i] = src[i];
                else for (int i = 0; i < count; i++) dst[i] = src[idx[i]];
                return true;
            }
        }
        if (expr instanceof BoundExpr.AggRef ar) {
            ColumnVector v = input.vectors[ar.aggIndex()];
            if (!v.validity.allValid) return false;
            if (v instanceof DoubleColumnVector dv) {
                double[] src = dv.data;
                if (idx == null) System.arraycopy(src, 0, dst, 0, count);
                else for (int i = 0; i < count; i++) dst[i] = src[idx[i]];
                return true;
            }
        }
        return false;
    }

    public static int evalIntRow(BoundExpr expr, DataChunk chunk, int row) {
        return switch (expr) {
            case BoundExpr.Const c -> c.asInt();
            case BoundExpr.ColRef cr -> ((IntColumnVector) chunk.vectors[cr.index()]).data[row];
            case BoundExpr.AggRef ar -> ((IntColumnVector) chunk.vectors[ar.aggIndex()]).data[row];
            case BoundExpr.Unary u -> u.op().equals("-") ? -evalIntRow(u.operand(), chunk, row) : evalIntRow(u.operand(), chunk, row);
            case BoundExpr.Extract ex -> {
                int days = evalIntRow(ex.expr(), chunk, row);
                yield switch (ex.field()) {
                    case "YEAR" -> DateUtil.extractYear(days);
                    case "MONTH" -> DateUtil.extractMonth(days);
                    case "DAY" -> DateUtil.extractDay(days);
                    default -> throw new IllegalArgumentException("Unsupported EXTRACT field: " + ex.field());
                };
            }
            case BoundExpr.Cast ce -> (int) evalDoubleRow(ce.expr(), chunk, row);
            case BoundExpr.Binary b -> {
                int l = evalIntRow(b.left(), chunk, row);
                int r = evalIntRow(b.right(), chunk, row);
                yield switch (b.op()) {
                    case "+" -> l + r;
                    case "-" -> l - r;
                    case "*" -> l * r;
                    case "/" -> l / r;
                    default -> throw new UnsupportedOperationException("Int binary op: " + b.op());
                };
            }
            case BoundExpr.Case cs -> {
                for (BoundExpr.CaseBranch br : cs.branches()) {
                    if (evalPredicateRow(br.cond(), chunk, row)) yield evalIntRow(br.result(), chunk, row);
                }
                yield cs.elseExpr() != null ? evalIntRow(cs.elseExpr(), chunk, row) : 0;
            }
            default -> throw new UnsupportedOperationException("evalIntRow: " + expr);
        };
    }

    public static long evalLongRow(BoundExpr expr, DataChunk chunk, int row) {
        return switch (expr) {
            case BoundExpr.Const c -> c.asLong();
            case BoundExpr.ColRef cr -> {
                ColumnVector v = chunk.vectors[cr.index()];
                yield (v instanceof LongColumnVector lv) ? lv.data[row] : ((IntColumnVector) v).data[row];
            }
            case BoundExpr.AggRef ar -> {
                ColumnVector v = chunk.vectors[ar.aggIndex()];
                yield (v instanceof LongColumnVector lv) ? lv.data[row] : ((IntColumnVector) v).data[row];
            }
            case BoundExpr.Unary u -> u.op().equals("-") ? -evalLongRow(u.operand(), chunk, row) : evalLongRow(u.operand(), chunk, row);
            case BoundExpr.Extract ex -> evalIntRow(ex, chunk, row);
            case BoundExpr.Cast ce -> (long) evalDoubleRow(ce.expr(), chunk, row);
            case BoundExpr.Binary b -> {
                long l = evalLongRow(b.left(), chunk, row);
                long r = evalLongRow(b.right(), chunk, row);
                yield switch (b.op()) {
                    case "+" -> l + r;
                    case "-" -> l - r;
                    case "*" -> l * r;
                    case "/" -> l / r;
                    default -> throw new UnsupportedOperationException("Long binary op: " + b.op());
                };
            }
            default -> throw new UnsupportedOperationException("evalLongRow: " + expr);
        };
    }

    public static double evalDoubleRow(BoundExpr expr, DataChunk chunk, int row) {
        return switch (expr) {
            case BoundExpr.Const c -> c.asDouble();
            case BoundExpr.ColRef cr -> {
                ColumnVector v = chunk.vectors[cr.index()];
                if (v instanceof DoubleColumnVector dv) yield dv.data[row];
                if (v instanceof LongColumnVector lv) yield lv.data[row];
                yield ((IntColumnVector) v).data[row];
            }
            case BoundExpr.AggRef ar -> {
                ColumnVector v = chunk.vectors[ar.aggIndex()];
                if (v instanceof DoubleColumnVector dv) yield dv.data[row];
                if (v instanceof LongColumnVector lv) yield lv.data[row];
                yield ((IntColumnVector) v).data[row];
            }
            case BoundExpr.Unary u -> u.op().equals("-") ? -evalDoubleRow(u.operand(), chunk, row) : evalDoubleRow(u.operand(), chunk, row);
            case BoundExpr.Extract ex -> evalIntRow(ex, chunk, row);
            case BoundExpr.Cast ce -> evalDoubleRow(ce.expr(), chunk, row);
            case BoundExpr.Binary b -> {
                double l = evalDoubleRow(b.left(), chunk, row);
                double r = evalDoubleRow(b.right(), chunk, row);
                yield switch (b.op()) {
                    case "+" -> l + r;
                    case "-" -> l - r;
                    case "*" -> l * r;
                    case "/" -> l / r;
                    default -> throw new UnsupportedOperationException("Double binary op: " + b.op());
                };
            }
            case BoundExpr.Case cs -> {
                for (BoundExpr.CaseBranch br : cs.branches()) {
                    if (evalPredicateRow(br.cond(), chunk, row)) yield evalDoubleRow(br.result(), chunk, row);
                }
                yield cs.elseExpr() != null ? evalDoubleRow(cs.elseExpr(), chunk, row) : 0.0;
            }
            default -> throw new UnsupportedOperationException("evalDoubleRow: " + expr);
        };
    }
}
