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
                    } else if (cr.type() == DataType.BIGINT) {
                        n = SimdKernels.filterLongRange(((LongColumnVector) v).data, chunk.count,
                                lo.asLong(), true, hi.asLong(), true, scratch.indices, simd);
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
                        } else if (cr.type() == DataType.BIGINT) {
                            n = SimdKernels.filterLongCmp(((LongColumnVector) v).data, chunk.count,
                                    c.asLong(), cmp, scratch.indices, simd);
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
                n = filterStringLikeDense(sv, chunk.count, lk, scratch.indices);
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
                    } else if (cr.type() == DataType.BIGINT) {
                        long[] d = ((LongColumnVector) v).data;
                        long lv = lo.asLong(), hv = hi.asLong();
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            long val = d[r];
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
                        } else if (cr.type() == DataType.BIGINT) {
                            out = filterLongCmpSel(((LongColumnVector) v).data, inIdx, cnt, c.asLong(), cmp, outIdx);
                        } else if (cr.type() == DataType.DOUBLE) {
                            out = filterDoubleCmpSel(((DoubleColumnVector) v).data, inIdx, cnt, c.asDouble(), cmp, outIdx);
                        } else if (cr.type() == DataType.VARCHAR && (cmp == 0 || cmp == 1)) {
                            out = filterStringEqSel((StringColumnVector) v, inIdx, cnt, c.stringBytes(), cmp == 0, outIdx);
                        }
                    }
                }
            } else if (pred instanceof BoundExpr.Like lk && lk.expr() instanceof BoundExpr.ColRef cr) {
                StringColumnVector sv = (StringColumnVector) chunk.vectors[cr.index()];
                out = filterStringLikeSel(sv, inIdx, cnt, lk, outIdx);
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

    private static int filterLongCmpSel(long[] d, int[] inIdx, int cnt, long val, int cmp, int[] outIdx) {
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

    public static boolean evalLikeBytes(byte[] b, BoundExpr.Like lk) {
        boolean matched = matchLikeBytes(b, 0, b.length, lk.needle(), lk.kind());
        return lk.negated() != matched;
    }

    private static int filterStringLikeDense(StringColumnVector sv, int count, BoundExpr.Like lk, int[] outIdx) {
        int out = 0;
        if (sv.isDictionaryEncoded) {
            int ds = sv.dictSize;
            boolean[] match = new boolean[ds];
            int matchCnt = 0;
            for (int d = 0; d < ds; d++) {
                if (evalLikeBytes(sv.dictValues[d], lk)) {
                    match[d] = true;
                    matchCnt++;
                }
            }
            if (matchCnt == 0) return 0;
            int[] codes = sv.dictCodes;
            if (sv.validity.allValid) {
                if (matchCnt == ds) return count;
                for (int i = 0; i < count; i++) {
                    if (match[codes[i]]) outIdx[out++] = i;
                }
            } else {
                for (int i = 0; i < count; i++) {
                    if (sv.validity.isValid(i) && match[codes[i]]) outIdx[out++] = i;
                }
            }
            return out;
        }
        if (sv.validity.allValid) {
            for (int i = 0; i < count; i++) {
                if (evalLike(sv, i, lk)) outIdx[out++] = i;
            }
        } else {
            for (int i = 0; i < count; i++) {
                if (sv.validity.isValid(i) && evalLike(sv, i, lk)) outIdx[out++] = i;
            }
        }
        return out;
    }

    private static int filterStringLikeSel(StringColumnVector sv, int[] inIdx, int cnt, BoundExpr.Like lk, int[] outIdx) {
        int out = 0;
        if (sv.isDictionaryEncoded) {
            int ds = sv.dictSize;
            boolean[] match = new boolean[ds];
            int matchCnt = 0;
            for (int d = 0; d < ds; d++) {
                if (evalLikeBytes(sv.dictValues[d], lk)) {
                    match[d] = true;
                    matchCnt++;
                }
            }
            if (matchCnt == 0) return 0;
            int[] codes = sv.dictCodes;
            if (sv.validity.allValid) {
                if (matchCnt == ds) { System.arraycopy(inIdx, 0, outIdx, 0, cnt); return cnt; }
                for (int i = 0; i < cnt; i++) {
                    int r = inIdx[i];
                    if (match[codes[r]]) outIdx[out++] = r;
                }
            } else {
                for (int i = 0; i < cnt; i++) {
                    int r = inIdx[i];
                    if (sv.validity.isValid(r) && match[codes[r]]) outIdx[out++] = r;
                }
            }
            return out;
        }
        for (int i = 0; i < cnt; i++) {
            int r = inIdx[i];
            if (sv.validity.isValid(r) && evalLike(sv, r, lk)) outIdx[out++] = r;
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

        // Dense fast path for CAST(col AS INTEGER/DOUBLE) when non-null (e.g. TAXI_Q4 CAST(trip_distance AS INTEGER))
        if (expr instanceof BoundExpr.Cast ce && ce.expr() instanceof BoundExpr.ColRef cr) {
            ColumnVector srcVec = input.vectors[cr.index()];
            if (srcVec.validity.allValid) {
                if (out.type == DataType.INTEGER && srcVec instanceof DoubleColumnVector dv) {
                    int[] dst = ((IntColumnVector) out).data;
                    double[] src = dv.data;
                    if (sel == null) {
                        for (int i = 0; i < count; i++) dst[i] = (int) Math.round(src[i]);
                    } else {
                        int[] idx = sel.indices;
                        for (int i = 0; i < count; i++) dst[i] = (int) Math.round(src[idx[i]]);
                    }
                    return;
                }
                if (out.type == DataType.DOUBLE && srcVec instanceof IntColumnVector iv) {
                    double[] dst = ((DoubleColumnVector) out).data;
                    int[] src = iv.data;
                    if (sel == null) {
                        for (int i = 0; i < count; i++) dst[i] = src[i];
                    } else {
                        int[] idx = sel.indices;
                        for (int i = 0; i < count; i++) dst[i] = src[idx[i]];
                    }
                    return;
                }
            }
        }

        // Fast path for non-null INTEGER binary expressions (e.g. lo_extendedprice * lo_discount, lo_revenue - lo_supplycost)
        if (out.type == DataType.INTEGER && expr instanceof BoundExpr.Binary b) {
            if (evalIntBinaryFast(b, input, sel, count, ((IntColumnVector) out).data)) {
                return;
            }
        }

        // Fast path for dictionary-emitting VARCHAR CASE WHEN (e.g. 1BRC_Q4 climate bands, CB_Q39 traffic flow)
        if (out.type == DataType.VARCHAR && expr instanceof BoundExpr.Case cs) {
            if (evalVarcharCaseDictFast(cs, input, sel, count, (StringColumnVector) out)) {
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

    private static final ThreadLocal<java.util.IdentityHashMap<BoundExpr.Case, byte[][]>> CONST_CASE_DICT_CACHE =
            ThreadLocal.withInitial(java.util.IdentityHashMap::new);

    private static boolean evalIntBinaryFast(BoundExpr.Binary b, DataChunk input, SelectionVector sel, int count, int[] dst) {
        String op = b.op();
        if (!op.equals("+") && !op.equals("-") && !op.equals("*")) return false;
        int[] idx = sel != null ? sel.indices : null;
        if (b.left() instanceof BoundExpr.ColRef lc && b.right() instanceof BoundExpr.ColRef rc
                && (lc.type() == DataType.INTEGER || lc.type() == DataType.DATE)
                && (rc.type() == DataType.INTEGER || rc.type() == DataType.DATE)) {
            IntColumnVector lv = (IntColumnVector) input.vectors[lc.index()];
            IntColumnVector rv = (IntColumnVector) input.vectors[rc.index()];
            if (!lv.validity.allValid || !rv.validity.allValid) return false;
            int[] a = lv.data, c = rv.data;
            if (idx == null) {
                switch (op) {
                    case "+" -> { for (int i = 0; i < count; i++) dst[i] = a[i] + c[i]; }
                    case "-" -> { for (int i = 0; i < count; i++) dst[i] = a[i] - c[i]; }
                    case "*" -> { for (int i = 0; i < count; i++) dst[i] = a[i] * c[i]; }
                }
            } else {
                switch (op) {
                    case "+" -> { for (int i = 0; i < count; i++) { int r = idx[i]; dst[i] = a[r] + c[r]; } }
                    case "-" -> { for (int i = 0; i < count; i++) { int r = idx[i]; dst[i] = a[r] - c[r]; } }
                    case "*" -> { for (int i = 0; i < count; i++) { int r = idx[i]; dst[i] = a[r] * c[r]; } }
                }
            }
            return true;
        }
        if (b.left() instanceof BoundExpr.ColRef lc && b.right() instanceof BoundExpr.Const rc && !rc.isNull()
                && (lc.type() == DataType.INTEGER || lc.type() == DataType.DATE)) {
            IntColumnVector lv = (IntColumnVector) input.vectors[lc.index()];
            if (!lv.validity.allValid) return false;
            int[] a = lv.data;
            int cv = rc.asInt();
            if (idx == null) {
                switch (op) {
                    case "+" -> { for (int i = 0; i < count; i++) dst[i] = a[i] + cv; }
                    case "-" -> { for (int i = 0; i < count; i++) dst[i] = a[i] - cv; }
                    case "*" -> { for (int i = 0; i < count; i++) dst[i] = a[i] * cv; }
                }
            } else {
                switch (op) {
                    case "+" -> { for (int i = 0; i < count; i++) dst[i] = a[idx[i]] + cv; }
                    case "-" -> { for (int i = 0; i < count; i++) dst[i] = a[idx[i]] - cv; }
                    case "*" -> { for (int i = 0; i < count; i++) dst[i] = a[idx[i]] * cv; }
                }
            }
            return true;
        }
        return false;
    }

    private static boolean evalVarcharCaseDictFast(BoundExpr.Case cs, DataChunk input, SelectionVector sel,
                                                   int count, StringColumnVector out) {
        int bCount = cs.branches().size();
        if (bCount == 0 || bCount > 64) return false;

        // Pattern 1: All branches (and optional ELSE) are non-null constant VARCHARs -> emit stable dictionary!
        boolean allConst = true;
        for (int b = 0; b < bCount; b++) {
            BoundExpr res = cs.branches().get(b).result();
            if (!(res instanceof BoundExpr.Const c) || c.isNull() || c.type() != DataType.VARCHAR) {
                allConst = false;
                break;
            }
        }
        boolean hasElse = cs.elseExpr() != null;
        if (allConst && hasElse) {
            if (!(cs.elseExpr() instanceof BoundExpr.Const ec) || ec.isNull() || ec.type() != DataType.VARCHAR) {
                allConst = false;
            }
        }

        int[] idx = sel != null ? sel.indices : null;
        if (allConst) {
            java.util.IdentityHashMap<BoundExpr.Case, byte[][]> cache = CONST_CASE_DICT_CACHE.get();
            byte[][] dict = cache.get(cs);
            if (dict == null) {
                if (cache.size() >= 64) cache.clear();
                int dictLen = hasElse ? bCount + 1 : bCount;
                dict = new byte[dictLen][];
                for (int b = 0; b < bCount; b++) {
                    dict[b] = ((BoundExpr.Const) cs.branches().get(b).result()).stringBytes();
                }
                if (hasElse) {
                    dict[bCount] = ((BoundExpr.Const) cs.elseExpr()).stringBytes();
                }
                cache.put(cs, dict);
            }
            out.isDictionaryEncoded = true;
            out.dictValues = dict;
            out.dictSize = dict.length;
            out.ensureDictCodes(count);
            int[] codes = out.dictCodes;

            // Ultra-fast specialization: all branch conditions compare the same non-null DOUBLE column against constants
            if (tryEvalDoubleThresholdCase(cs, input, idx, count, hasElse, bCount, codes, out)) {
                return true;
            }

            // General predicate evaluation into dictionary codes (zero string copying!)
            for (int i = 0; i < count; i++) {
                int r = idx != null ? idx[i] : i;
                int matched = -1;
                for (int b = 0; b < bCount; b++) {
                    if (evalTriStateRow(cs.branches().get(b).cond(), input, r) == TRUE) {
                        matched = b;
                        break;
                    }
                }
                if (matched >= 0) {
                    codes[i] = matched;
                } else if (hasElse) {
                    codes[i] = bCount;
                } else {
                    codes[i] = 0;
                    out.validity.setNull(i, out.capacity);
                }
            }
            return true;
        }

        // Pattern 2: CASE WHEN cond THEN dictCol ELSE constStr END (e.g. ClickBench Q39 traffic source)
        if (bCount == 1 && hasElse
                && cs.branches().get(0).result() instanceof BoundExpr.ColRef colRes
                && cs.elseExpr() instanceof BoundExpr.Const elseConst && !elseConst.isNull()
                && input.vectors[colRes.index()] instanceof StringColumnVector srcSv
                && srcSv.isDictionaryEncoded && srcSv.dictSize < 4096 && srcSv.validity.allValid) {
            byte[] elseBytes = elseConst.stringBytes();
            int elseCode = -1;
            for (int d = 0; d < srcSv.dictSize; d++) {
                if (Arrays.equals(srcSv.dictValues[d], elseBytes)) {
                    elseCode = d;
                    break;
                }
            }
            byte[][] dict;
            if (elseCode >= 0) {
                dict = srcSv.dictValues;
            } else {
                elseCode = srcSv.dictSize;
                dict = Arrays.copyOf(srcSv.dictValues, srcSv.dictSize + 1);
                dict[elseCode] = elseBytes;
            }
            out.isDictionaryEncoded = true;
            out.dictValues = dict;
            out.dictSize = dict.length;
            out.ensureDictCodes(count);
            int[] dstCodes = out.dictCodes;
            int[] srcCodes = srcSv.dictCodes;
            BoundExpr cond = cs.branches().get(0).cond();
            for (int i = 0; i < count; i++) {
                int r = idx != null ? idx[i] : i;
                dstCodes[i] = (evalTriStateRow(cond, input, r) == TRUE) ? srcCodes[r] : elseCode;
            }
            return true;
        }

        return false;
    }

    private static boolean tryEvalDoubleThresholdCase(BoundExpr.Case cs, DataChunk input, int[] idx, int count,
                                                      boolean hasElse, int bCount, int[] codes, StringColumnVector out) {
        int colIdx = -1;
        int[] cmpOps = new int[bCount];
        double[] thresholds = new double[bCount];
        for (int b = 0; b < bCount; b++) {
            BoundExpr cond = cs.branches().get(b).cond();
            if (!(cond instanceof BoundExpr.Binary bin)) return false;
            int op = cmpOpCode(bin.op());
            if (op < 0) return false;
            BoundExpr.ColRef cr;
            BoundExpr.Const c;
            if (bin.left() instanceof BoundExpr.ColRef lcr && bin.right() instanceof BoundExpr.Const rc && !rc.isNull()) {
                cr = lcr; c = rc;
            } else if (bin.left() instanceof BoundExpr.Const lc && !lc.isNull() && bin.right() instanceof BoundExpr.ColRef rcr) {
                cr = rcr; c = lc; op = flipCmpOp(op);
            } else {
                return false;
            }
            if (cr.type() != DataType.DOUBLE) return false;
            if (colIdx == -1) colIdx = cr.index();
            else if (colIdx != cr.index()) return false;
            cmpOps[b] = op;
            thresholds[b] = c.asDouble();
        }
        DoubleColumnVector dv = (DoubleColumnVector) input.vectors[colIdx];
        if (!dv.validity.allValid) return false;
        double[] data = dv.data;

        // Ultra-hot specialization: 3 consecutive '<' thresholds + ELSE (e.g. 1BRC_Q4 climate bands!)
        if (hasElse && bCount == 3 && cmpOps[0] == 2 && cmpOps[1] == 2 && cmpOps[2] == 2) {
            double t0 = thresholds[0], t1 = thresholds[1], t2 = thresholds[2];
            if (idx == null) {
                for (int i = 0; i < count; i++) {
                    double v = data[i];
                    codes[i] = v < t0 ? 0 : (v < t1 ? 1 : (v < t2 ? 2 : 3));
                }
            } else {
                for (int i = 0; i < count; i++) {
                    double v = data[idx[i]];
                    codes[i] = v < t0 ? 0 : (v < t1 ? 1 : (v < t2 ? 2 : 3));
                }
            }
            return true;
        }

        for (int i = 0; i < count; i++) {
            double v = data[idx != null ? idx[i] : i];
            int matched = -1;
            for (int b = 0; b < bCount; b++) {
                double th = thresholds[b];
                boolean ok = switch (cmpOps[b]) {
                    case 0 -> v == th;
                    case 1 -> v != th;
                    case 2 -> v < th;
                    case 3 -> v <= th;
                    case 4 -> v > th;
                    case 5 -> v >= th;
                    default -> false;
                };
                if (ok) {
                    matched = b;
                    break;
                }
            }
            if (matched >= 0) {
                codes[i] = matched;
            } else if (hasElse) {
                codes[i] = bCount;
            } else {
                codes[i] = 0;
                out.validity.setNull(i, out.capacity);
            }
        }
        return true;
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
