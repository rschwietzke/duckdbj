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
        for (int i = 0; i < eCount; i++) {
            BoundExpr e = exprs.get(i);
            directColRef[i] = (e instanceof BoundExpr.ColRef cr) ? cr.index()
                    : (e instanceof BoundExpr.AggRef ar ? ar.aggIndex() : -1);
        }
        boolean simd = ctx.isSimdEnabled();
        return (input, next) -> {
            int n = input.size();
            if (n == 0) return;
            out.count = n;
            out.sel = null;
            if (input.sel == null) {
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
            } else {
                for (int i = 0; i < eCount; i++) {
                    com.duckdbj.vector.ColumnVector v = owned[i];
                    out.vectors[i] = v;
                    ExprEvaluator.evalExpression(exprs.get(i), input, v, simd);
                }
            }
            next.accept(out);
        };
    }
}
