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
        boolean simd = ctx.isSimdEnabled();
        return (input, next) -> {
            int n = input.size();
            if (n == 0) return;
            out.reset();
            out.count = n;
            out.sel = null;
            for (int i = 0; i < exprs.size(); i++) {
                ExprEvaluator.evalExpression(exprs.get(i), input, out.vectors[i], simd);
            }
            next.accept(out);
        };
    }
}
