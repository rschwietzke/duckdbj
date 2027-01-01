package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.VectorConstants;
import java.util.List;

/**
 * Evaluates projection expressions and always emits dense chunks (sel == null)
 * so downstream probe and aggregate loops stay straight-line and auto-vectorizable.
 */
public final class ProjectOperator implements PhysicalOperator {
    private final List<BoundExpr> exprs;
    private final DataType[] outTypes;

    public ProjectOperator(List<BoundExpr> exprs, DataType[] outTypes) {
        this.exprs = exprs;
        this.outTypes = outTypes;
    }

    @Override
    public LocalState createLocalState(ExecutionContext ctx) {
        DataChunk out = DataChunk.allocate(outTypes, VectorConstants.STANDARD_VECTOR_SIZE);
        com.duckdbj.vector.ColumnVector[] owned = out.vectors.clone();
        int eCount = exprs.size();
        int[] directColRef = new int[eCount];
        boolean allDirect = true;
        boolean allSafeDenseDouble = true;
        java.util.BitSet compCols = new java.util.BitSet();
        for (int i = 0; i < eCount; i++) {
            BoundExpr e = exprs.get(i);
            int ref = (e instanceof BoundExpr.ColRef cr) ? cr.index()
                    : (e instanceof BoundExpr.AggRef ar ? ar.aggIndex() : -1);
            directColRef[i] = ref;
            if (ref < 0) {
                allDirect = false;
                if (isSafeDenseDoubleExpr(e)) {
                    e.collectColumns(compCols);
                } else {
                    allSafeDenseDouble = false;
                }
            }
        }
        int[] computedInputCols = new int[compCols.cardinality()];
        int k = 0;
        for (int c = compCols.nextSetBit(0); c >= 0; c = compCols.nextSetBit(c + 1)) {
            computedInputCols[k++] = c;
        }
        final boolean isAllDirect = allDirect;
        final boolean isSafeDouble = !allDirect && allSafeDenseDouble;
        final boolean simd = ctx.isSimdEnabled();
        final DataChunk[] denseViewHolder = new DataChunk[1];

        return (input, next) -> {
            int n = input.size();
            if (n == 0) return;
            if (input.sel == null) {
                out.count = n;
                out.sel = null;
                for (int i = 0; i < eCount; i++) {
                    int ref = directColRef[i];
                    if (ref >= 0) {
                        out.vectors[i] = input.vectors[ref];
                    } else {
                        com.duckdbj.vector.ColumnVector v = owned[i];
                        out.vectors[i] = v;
                        ExprEvaluator.evalExpression(exprs.get(i), input, v, simd);
                    }
                }
                next.accept(out);
                return;
            }
            if (isAllDirect) {
                out.count = input.count;
                out.sel = input.sel;
                for (int i = 0; i < eCount; i++) {
                    out.vectors[i] = input.vectors[directColRef[i]];
                }
                next.accept(out);
                return;
            }
            if (isSafeDouble && input.sel.size >= ((input.count * 3) >>> 2)) {
                boolean allInputsValid = true;
                for (int c : computedInputCols) {
                    if (!input.vectors[c].validity.allValid) {
                        allInputsValid = false;
                        break;
                    }
                }
                if (allInputsValid) {
                    DataChunk dv = denseViewHolder[0];
                    if (dv == null || dv.vectors.length != input.vectors.length) {
                        dv = new DataChunk(new com.duckdbj.vector.ColumnVector[input.vectors.length]);
                        denseViewHolder[0] = dv;
                    }
                    System.arraycopy(input.vectors, 0, dv.vectors, 0, input.vectors.length);
                    dv.count = input.count;
                    dv.sel = null;
                    for (int i = 0; i < eCount; i++) {
                        int ref = directColRef[i];
                        if (ref >= 0) {
                            out.vectors[i] = input.vectors[ref];
                        } else {
                            com.duckdbj.vector.ColumnVector v = owned[i];
                            out.vectors[i] = v;
                            ExprEvaluator.evalExpression(exprs.get(i), dv, v, simd);
                        }
                    }
                    out.count = input.count;
                    out.sel = input.sel;
                    next.accept(out);
                    return;
                }
            }
            out.count = n;
            out.sel = null;
            for (int i = 0; i < eCount; i++) {
                com.duckdbj.vector.ColumnVector v = owned[i];
                out.vectors[i] = v;
                ExprEvaluator.evalExpression(exprs.get(i), input, v, simd);
            }
            next.accept(out);
        };
    }

    private static boolean isSafeDenseDoubleExpr(BoundExpr e) {
        if (e.type() != DataType.DOUBLE) return false;
        return switch (e) {
            case BoundExpr.ColRef cr -> true;
            case BoundExpr.Const c -> !c.isNull();
            case BoundExpr.Unary u -> u.op().equals("-") && isSafeDenseDoubleExpr(u.operand());
            case BoundExpr.Binary b -> (b.op().equals("+") || b.op().equals("-") || b.op().equals("*"))
                    && isSafeDenseDoubleExpr(b.left()) && isSafeDenseDoubleExpr(b.right());
            default -> false;
        };
    }
}
