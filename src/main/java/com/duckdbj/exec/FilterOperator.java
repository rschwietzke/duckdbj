package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.VectorConstants;

public final class FilterOperator implements PhysicalOperator {
    private final BoundExpr predicate;

    public FilterOperator(BoundExpr predicate) {
        this.predicate = predicate;
    }

    @Override
    public LocalState createLocalState(ExecutionContext ctx) {
        SelectionVector sel = new SelectionVector(VectorConstants.STANDARD_VECTOR_SIZE);
        boolean simd = ctx.isSimdEnabled();
        return (input, next) -> {
            int rem = ExprEvaluator.applyFilter(predicate, input, sel, simd);
            if (rem > 0) {
                next.accept(input);
            }
        };
    }
}
