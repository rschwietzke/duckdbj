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
 * Implements full SQL 3-valued logic (TRUE=1, FALSE=0, UNKNOWN=-1) and NULL propagation
 * while keeping zero-overhead SIMD/dense fast paths whenever allValid is true.
 */
public final class ExprEvaluator {
    private static final byte FALSE = 0;
    private static final byte TRUE = 1;
    private static final byte UNKNOWN = -1;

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

    public static int flipCmpOp(int cmp) {
        return switch (cmp) {
            case 2 -> 4; // < -> >
            case 3 -> 5; // <= -> >=
            case 4 -> 2; // > -> <
            case 5 -> 3; // >= -> <=
            default -> cmp; // =, <> symmetric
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
                    && bt.low() instanceof BoundExpr.Const lo && !lo.isNull()
                    && bt.high() instanceof BoundExpr.Const hi && !hi.isNull()) {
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
                BoundExpr.ColRef cr = null;
                BoundExpr.Const c = null;
                if (cmp >= 0 && b.left() instanceof BoundExpr.ColRef lcr && b.right() instanceof BoundExpr.Const rc && !rc.isNull()) {
                    cr = lcr; c = rc;
                } else if (cmp >= 0 && b.left() instanceof BoundExpr.Const lc && !lc.isNull() && b.right() instanceof BoundExpr.ColRef rcr) {
                    cr = rcr; c = lc; cmp = flipCmpOp(cmp);
                }
                if (cr != null) {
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
            // SelectionVector-aware tight primitive filter loops
            int[] inIdx = chunk.sel.indices;
            int cnt = chunk.sel.size;
            int[] outIdx = scratch.indices;
            int out = -1;

            if (pred instanceof BoundExpr.Between bt && !bt.negated()
                    && bt.expr() instanceof BoundExpr.ColRef cr
                    && bt.low() instanceof BoundExpr.Const lo && !lo.isNull()
                    && bt.high() instanceof BoundExpr.Const hi && !hi.isNull()) {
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
                BoundExpr.ColRef cr = null;
                BoundExpr.Const c = null;
                if (cmp >= 0 && b.left() instanceof BoundExpr.ColRef lcr && b.right() instanceof BoundExpr.Const rc && !rc.isNull()) {
                    cr = lcr; c = rc;
                } else if (cmp >= 0 && b.left() instanceof BoundExpr.Const lc && !lc.isNull() && b.right() instanceof BoundExpr.ColRef rcr) {
                    cr = rcr; c = lc; cmp = flipCmpOp(cmp);
                }
                if (cr != null) {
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

        // General 3-valued logic path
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

    // =========================================================================
    // SQL 3-Valued Logic (TRUE = 1, FALSE = 0, UNKNOWN = -1)
    // =========================================================================

    public static boolean evalPredicateRow(BoundExpr expr, DataChunk chunk, int row) {
        return evalTriStateRow(expr, chunk, row) == TRUE;
    }

    public static byte evalTriStateRow(BoundExpr expr, DataChunk chunk, int row) {
        return switch (expr) {
            case BoundExpr.Const c -> c.isNull() ? UNKNOWN : (c.asBool() ? TRUE : FALSE);
            case BoundExpr.Unary u -> {
                if (u.op().equals("NOT")) {
                    byte v = evalTriStateRow(u.operand(), chunk, row);
                    yield v == UNKNOWN ? UNKNOWN : (v == TRUE ? FALSE : TRUE);
                }
                throw new UnsupportedOperationException("Unary predicate op: " + u.op());
            }
            case BoundExpr.Binary b -> {
                String op = b.op();
                if (op.equals("AND")) {
                    byte l = evalTriStateRow(b.left(), chunk, row);
                    if (l == FALSE) yield FALSE;
                    byte r = evalTriStateRow(b.right(), chunk, row);
                    if (r == FALSE) yield FALSE;
                    yield (l == TRUE && r == TRUE) ? TRUE : UNKNOWN;
                }
                if (op.equals("OR")) {
                    byte l = evalTriStateRow(b.left(), chunk, row);
                    if (l == TRUE) yield TRUE;
                    byte r = evalTriStateRow(b.right(), chunk, row);
                    if (r == TRUE) yield TRUE;
                    yield (l == FALSE && r == FALSE) ? FALSE : UNKNOWN;
                }
                int cmp = cmpOpCode(op);
                if (cmp >= 0) yield evalCmpTri(b.left(), b.right(), cmp, chunk, row);
                throw new UnsupportedOperationException("Binary predicate op: " + op);
            }
            case BoundExpr.Between bt -> {
                if (isNullRow(bt.expr(), chunk, row)) yield UNKNOWN;
                byte ge = evalCmpTri(bt.expr(), bt.low(), 5, chunk, row); // expr >= low
                byte le = evalCmpTri(bt.expr(), bt.high(), 3, chunk, row); // expr <= high
                byte ok;
                if (ge == FALSE || le == FALSE) ok = FALSE;
                else if (ge == TRUE && le == TRUE) ok = TRUE;
                else ok = UNKNOWN;
                if (bt.negated()) {
                    yield ok == UNKNOWN ? UNKNOWN : (ok == TRUE ? FALSE : TRUE);
                }
                yield ok;
            }
            case BoundExpr.Like lk -> {
                if (isNullRow(lk.expr(), chunk, row)) yield UNKNOWN;
                if (lk.expr() instanceof BoundExpr.ColRef cr) {
                    StringColumnVector sv = (StringColumnVector) chunk.vectors[cr.index()];
                    yield evalLike(sv, row, lk) ? TRUE : FALSE;
                }
                if (lk.expr() instanceof BoundExpr.Const c) {
                    byte[] b = c.stringBytes();
                    boolean m = matchLikeBytes(b, 0, b.length, lk.needle(), lk.kind());
                    yield (lk.negated() != m) ? TRUE : FALSE;
                }
                throw new UnsupportedOperationException("LIKE on expression: " + lk.expr());
            }
            case BoundExpr.InList in -> {
                if (isNullRow(in.expr(), chunk, row)) yield UNKNOWN;
                boolean sawUnknown = false;
                boolean found = false;
                for (BoundExpr v : in.values()) {
                    byte cmp = evalCmpTri(in.expr(), v, 0, chunk, row);
                    if (cmp == TRUE) { found = true; break; }
                    if (cmp == UNKNOWN) sawUnknown = true;
                }
                byte res = found ? TRUE : (sawUnknown ? UNKNOWN : FALSE);
                if (in.negated()) {
                    yield res == UNKNOWN ? UNKNOWN : (res == TRUE ? FALSE : TRUE);
                }
                yield res;
            }
            case BoundExpr.IsNull isn -> {
                boolean isNull = isNullRow(isn.expr(), chunk, row);
                yield (isn.negated() != isNull) ? TRUE : FALSE;
            }
            case BoundExpr.ColRef cr -> {
                BooleanColumnVector bv = (BooleanColumnVector) chunk.vectors[cr.index()];
                if (!bv.validity.isValid(row)) yield UNKNOWN;
                yield bv.data[row] != 0 ? TRUE : FALSE;
            }
            case BoundExpr.Coalesce co -> {
                for (BoundExpr a : co.args()) {
                    if (!isNullRow(a, chunk, row)) yield evalTriStateRow(a, chunk, row);
                }
                yield UNKNOWN;
            }
            case BoundExpr.Case cs -> {
                for (BoundExpr.CaseBranch br : cs.branches()) {
                    if (evalTriStateRow(br.cond(), chunk, row) == TRUE) {
                        yield evalTriStateRow(br.result(), chunk, row);
                    }
                }
                yield cs.elseExpr() != null ? evalTriStateRow(cs.elseExpr(), chunk, row) : UNKNOWN;
            }
            default -> throw new UnsupportedOperationException("Unsupported predicate: " + expr);
        };
    }

    public static boolean isNullRow(BoundExpr expr, DataChunk chunk, int row) {
        return switch (expr) {
            case BoundExpr.Const c -> c.isNull();
            case BoundExpr.ColRef cr -> !chunk.vectors[cr.index()].validity.isValid(row);
            case BoundExpr.AggRef ar -> !chunk.vectors[ar.aggIndex()].validity.isValid(row);
            case BoundExpr.Unary u -> {
                if (u.op().equals("NOT")) yield evalTriStateRow(u, chunk, row) == UNKNOWN;
                yield isNullRow(u.operand(), chunk, row);
            }
            case BoundExpr.Binary b -> {
                String op = b.op();
                if (op.equals("AND") || op.equals("OR") || cmpOpCode(op) >= 0) {
                    yield evalTriStateRow(b, chunk, row) == UNKNOWN;
                }
                yield isNullRow(b.left(), chunk, row) || isNullRow(b.right(), chunk, row);
            }
            case BoundExpr.Between bt -> evalTriStateRow(bt, chunk, row) == UNKNOWN;
            case BoundExpr.Like lk -> evalTriStateRow(lk, chunk, row) == UNKNOWN;
            case BoundExpr.InList in -> evalTriStateRow(in, chunk, row) == UNKNOWN;
            case BoundExpr.IsNull isn -> false;
            case BoundExpr.Extract ex -> isNullRow(ex.expr(), chunk, row);
            case BoundExpr.Cast ce -> isNullRow(ce.expr(), chunk, row);
            case BoundExpr.Coalesce co -> {
                for (BoundExpr a : co.args()) {
                    if (!isNullRow(a, chunk, row)) yield false;
                }
                yield true;
            }
            case BoundExpr.Case cs -> {
                for (BoundExpr.CaseBranch br : cs.branches()) {
                    if (evalTriStateRow(br.cond(), chunk, row) == TRUE) {
                        yield isNullRow(br.result(), chunk, row);
                    }
                }
                yield cs.elseExpr() == null || isNullRow(cs.elseExpr(), chunk, row);
            }
        };
    }

    private static byte evalCmpTri(BoundExpr left, BoundExpr right, int cmp, DataChunk chunk, int row) {
        if (isNullRow(left, chunk, row) || isNullRow(right, chunk, row)) return UNKNOWN;
        DataType lt = left.type();
        DataType rt = right.type();
        if (lt == DataType.VARCHAR || rt == DataType.VARCHAR) {
            byte[][] refL = new byte[1][]; int[] ol = new int[2];
            byte[][] refR = new byte[1][]; int[] or = new int[2];
            evalStringRef(left, chunk, row, refL, ol);
            evalStringRef(right, chunk, row, refR, or);
            int c = StringColumnVector.compareBytes(refL[0], ol[0], ol[1], refR[0], or[0], or[1]);
            boolean res = switch (cmp) {
                case 0 -> c == 0;
                case 1 -> c != 0;
                case 2 -> c < 0;
                case 3 -> c <= 0;
                case 4 -> c > 0;
                case 5 -> c >= 0;
                default -> false;
            };
            return res ? TRUE : FALSE;
        }
        if (lt == DataType.BOOLEAN && rt == DataType.BOOLEAN) {
            byte a = evalTriStateRow(left, chunk, row);
            byte b = evalTriStateRow(right, chunk, row);
            if (a == UNKNOWN || b == UNKNOWN) return UNKNOWN;
            return SimdKernels.evalCmpInt(a, b, cmp) ? TRUE : FALSE;
        }
        if (lt == DataType.DOUBLE || rt == DataType.DOUBLE) {
            return SimdKernels.evalCmpDouble(evalDoubleRow(left, chunk, row), evalDoubleRow(right, chunk, row), cmp) ? TRUE : FALSE;
        }
        if (lt == DataType.BIGINT || rt == DataType.BIGINT) {
            long a = evalLongRow(left, chunk, row);
            long b = evalLongRow(right, chunk, row);
            boolean res = switch (cmp) {
                case 0 -> a == b;
                case 1 -> a != b;
                case 2 -> a < b;
                case 3 -> a <= b;
                case 4 -> a > b;
                case 5 -> a >= b;
                default -> false;
            };
            return res ? TRUE : FALSE;
        }
        return SimdKernels.evalCmpInt(evalIntRow(left, chunk, row), evalIntRow(right, chunk, row), cmp) ? TRUE : FALSE;
    }

    private static boolean evalLike(StringColumnVector sv, int row, BoundExpr.Like lk) {
        boolean matched = matchLikeBytes(sv.getBytesRef(row), sv.getOffset(row), sv.getLength(row), lk.needle(), lk.kind());
        return lk.negated() != matched;
    }

    private static boolean matchLikeBytes(byte[] b, int off, int len, byte[] needle, BoundExpr.Like.LikeKind kind) {
        return switch (kind) {
            case CONTAINS -> StringColumnVector.containsBytes(b, off, len, needle);
            case EXACT -> len == needle.length && Arrays.equals(b, off, off + len, needle, 0, needle.length);
            case PREFIX -> len >= needle.length && Arrays.equals(b, off, off + needle.length, needle, 0, needle.length);
            case SUFFIX -> len >= needle.length && Arrays.equals(b, off + len - needle.length, off + len, needle, 0, needle.length);
            case GENERAL -> matchGeneralLike(b, off, len, needle);
        };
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
    // Vectorized dense expression evaluation (with NULL propagation!)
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

        // Vectorized DOUBLE arithmetic fast path (only when all inputs are guaranteed non-null!)
        if (out.type == DataType.DOUBLE && isVectorizableDoubleExpr(expr, input)) {
            double[] dst = ((DoubleColumnVector) out).data;
            int[] idx = sel != null ? sel.indices : null;
            if (evalDoubleVec(expr, input, idx, count, dst, 0, DOUBLE_SCRATCH.get(), simd)) {
                return;
            }
        }

        // Dense fast path for EXTRACT(YEAR FROM date_col) when non-null
        if (expr instanceof BoundExpr.Extract ex && ex.field().equals("YEAR") && ex.expr() instanceof BoundExpr.ColRef cr) {
            IntColumnVector src = (IntColumnVector) input.vectors[cr.index()];
            if (src.validity.allValid) {
                IntColumnVector dst = (IntColumnVector) out;
                if (sel == null) {
                    for (int i = 0; i < count; i++) dst.data[i] = DateUtil.extractYear(src.data[i]);
                } else {
                    int[] idx = sel.indices;
                    for (int i = 0; i < count; i++) dst.data[i] = DateUtil.extractYear(src.data[idx[i]]);
                }
                return;
            }
        }

        int[] idx = sel != null ? sel.indices : null;
        switch (out.type) {
            case INTEGER, DATE -> {
                int[] d = ((IntColumnVector) out).data;
                for (int i = 0; i < count; i++) {
                    int r = idx != null ? idx[i] : i;
                    if (isNullRow(expr, input, r)) out.validity.setNull(i, out.capacity);
                    else d[i] = evalIntRow(expr, input, r);
                }
            }
            case BIGINT -> {
                long[] d = ((LongColumnVector) out).data;
                for (int i = 0; i < count; i++) {
                    int r = idx != null ? idx[i] : i;
                    if (isNullRow(expr, input, r)) out.validity.setNull(i, out.capacity);
                    else d[i] = evalLongRow(expr, input, r);
                }
            }
            case DOUBLE -> {
                double[] d = ((DoubleColumnVector) out).data;
                for (int i = 0; i < count; i++) {
                    int r = idx != null ? idx[i] : i;
                    if (isNullRow(expr, input, r)) out.validity.setNull(i, out.capacity);
                    else d[i] = evalDoubleRow(expr, input, r);
                }
            }
            case BOOLEAN -> {
                byte[] d = ((BooleanColumnVector) out).data;
                for (int i = 0; i < count; i++) {
                    int r = idx != null ? idx[i] : i;
                    byte tri = evalTriStateRow(expr, input, r);
                    if (tri == UNKNOWN) out.validity.setNull(i, out.capacity);
                    else d[i] = tri;
                }
            }
            case VARCHAR -> {
                StringColumnVector sv = (StringColumnVector) out;
                byte[][] ref = new byte[1][];
                int[] offLen = new int[2];
                for (int i = 0; i < count; i++) {
                    int r = idx != null ? idx[i] : i;
                    if (isNullRow(expr, input, r)) {
                        sv.validity.setNull(i, sv.capacity);
                        sv.offsets[i] = sv.bytesUsed;
                        sv.lengths[i] = 0;
                    } else {
                        evalStringRef(expr, input, r, ref, offLen);
                        sv.setString(i, ref[0], offLen[0], offLen[1]);
                    }
                }
            }
        }
    }

    private static boolean isVectorizableDoubleExpr(BoundExpr expr, DataChunk input) {
        return switch (expr) {
            case BoundExpr.Const c -> !c.isNull() && c.type().isNumeric();
            case BoundExpr.ColRef cr -> cr.type().isNumeric() && input.vectors[cr.index()].validity.allValid;
            case BoundExpr.AggRef ar -> ar.type().isNumeric() && input.vectors[ar.aggIndex()].validity.allValid;
            case BoundExpr.Binary b -> (b.op().equals("+") || b.op().equals("-") || b.op().equals("*") || b.op().equals("/"))
                    && isVectorizableDoubleExpr(b.left(), input) && isVectorizableDoubleExpr(b.right(), input);
            default -> false;
        };
    }

    private static boolean evalDoubleVec(BoundExpr expr, DataChunk input, int[] idx, int count,
                                         double[] dst, int depth, double[][] scratch, boolean simd) {
        if (depth >= scratch.length || count > VectorConstants.STANDARD_VECTOR_SIZE) return false;
        if (expr instanceof BoundExpr.Binary b) {
            String op = b.op();
            if (b.left() instanceof BoundExpr.ColRef lc && b.right() instanceof BoundExpr.ColRef rc
                    && lc.type() == DataType.DOUBLE && rc.type() == DataType.DOUBLE) {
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
            if (b.left() instanceof BoundExpr.Const lc && b.right() instanceof BoundExpr.ColRef rc
                    && rc.type() == DataType.DOUBLE) {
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
            if (v instanceof DoubleColumnVector dv) {
                double[] src = dv.data;
                if (idx == null) System.arraycopy(src, 0, dst, 0, count);
                else for (int i = 0; i < count; i++) dst[i] = src[idx[i]];
                return true;
            }
        }
        return false;
    }

    private static void evalStringRef(BoundExpr expr, DataChunk chunk, int row, byte[][] ref, int[] offLen) {
        switch (expr) {
            case BoundExpr.Const c -> {
                ref[0] = c.stringBytes(); offLen[0] = 0; offLen[1] = c.stringBytes().length;
            }
            case BoundExpr.ColRef cr -> {
                StringColumnVector sv = (StringColumnVector) chunk.vectors[cr.index()];
                ref[0] = sv.getBytesRef(row); offLen[0] = sv.getOffset(row); offLen[1] = sv.getLength(row);
            }
            case BoundExpr.AggRef ar -> {
                StringColumnVector sv = (StringColumnVector) chunk.vectors[ar.aggIndex()];
                ref[0] = sv.getBytesRef(row); offLen[0] = sv.getOffset(row); offLen[1] = sv.getLength(row);
            }
            case BoundExpr.Coalesce co -> {
                for (BoundExpr a : co.args()) {
                    if (!isNullRow(a, chunk, row)) {
                        evalStringRef(a, chunk, row, ref, offLen);
                        return;
                    }
                }
            }
            case BoundExpr.Case cs -> {
                for (BoundExpr.CaseBranch br : cs.branches()) {
                    if (evalTriStateRow(br.cond(), chunk, row) == TRUE) {
                        evalStringRef(br.result(), chunk, row, ref, offLen);
                        return;
                    }
                }
                if (cs.elseExpr() != null) evalStringRef(cs.elseExpr(), chunk, row, ref, offLen);
            }
            case BoundExpr.Cast ce -> {
                String s = switch (ce.expr().type()) {
                    case INTEGER -> String.valueOf(evalIntRow(ce.expr(), chunk, row));
                    case DATE -> DateUtil.formatDate(evalIntRow(ce.expr(), chunk, row));
                    case BIGINT -> String.valueOf(evalLongRow(ce.expr(), chunk, row));
                    case DOUBLE -> String.valueOf(evalDoubleRow(ce.expr(), chunk, row));
                    case BOOLEAN -> evalTriStateRow(ce.expr(), chunk, row) == TRUE ? "true" : "false";
                    case VARCHAR -> null;
                };
                if (s != null) {
                    byte[] b = s.getBytes(java.nio.charset.StandardCharsets.UTF_8);
                    ref[0] = b; offLen[0] = 0; offLen[1] = b.length;
                } else {
                    evalStringRef(ce.expr(), chunk, row, ref, offLen);
                }
            }
            default -> throw new UnsupportedOperationException("evalStringRef: " + expr);
        }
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
            case BoundExpr.Cast ce -> (int) Math.round(evalDoubleRow(ce.expr(), chunk, row));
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
            case BoundExpr.Coalesce co -> {
                for (BoundExpr a : co.args()) {
                    if (!isNullRow(a, chunk, row)) yield evalIntRow(a, chunk, row);
                }
                yield 0;
            }
            case BoundExpr.Case cs -> {
                for (BoundExpr.CaseBranch br : cs.branches()) {
                    if (evalTriStateRow(br.cond(), chunk, row) == TRUE) yield evalIntRow(br.result(), chunk, row);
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
            case BoundExpr.Cast ce -> Math.round(evalDoubleRow(ce.expr(), chunk, row));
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
            case BoundExpr.Coalesce co -> {
                for (BoundExpr a : co.args()) {
                    if (!isNullRow(a, chunk, row)) yield evalLongRow(a, chunk, row);
                }
                yield 0L;
            }
            case BoundExpr.Case cs -> {
                for (BoundExpr.CaseBranch br : cs.branches()) {
                    if (evalTriStateRow(br.cond(), chunk, row) == TRUE) yield evalLongRow(br.result(), chunk, row);
                }
                yield cs.elseExpr() != null ? evalLongRow(cs.elseExpr(), chunk, row) : 0L;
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
            case BoundExpr.Coalesce co -> {
                for (BoundExpr a : co.args()) {
                    if (!isNullRow(a, chunk, row)) yield evalDoubleRow(a, chunk, row);
                }
                yield 0.0;
            }
            case BoundExpr.Case cs -> {
                for (BoundExpr.CaseBranch br : cs.branches()) {
                    if (evalTriStateRow(br.cond(), chunk, row) == TRUE) yield evalDoubleRow(br.result(), chunk, row);
                }
                yield cs.elseExpr() != null ? evalDoubleRow(cs.elseExpr(), chunk, row) : 0.0;
            }
            default -> throw new UnsupportedOperationException("evalDoubleRow: " + expr);
        };
    }
}
