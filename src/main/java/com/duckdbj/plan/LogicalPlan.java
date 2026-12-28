package com.duckdbj.plan;

import com.duckdbj.storage.Table;
import com.duckdbj.types.DataType;
import java.util.List;

/**
 * Sealed logical plan operators representing the relational algebra tree.
 */
public sealed interface LogicalPlan permits
        LogicalPlan.SingleRow,
        LogicalPlan.Scan,
        LogicalPlan.Filter,
        LogicalPlan.Project,
        LogicalPlan.HashJoin,
        LogicalPlan.Aggregate,
        LogicalPlan.Sort,
        LogicalPlan.TopN,
        LogicalPlan.Limit {

    String[] outputNames();
    DataType[] outputTypes();
    double estimatedRows();

    record SingleRow() implements LogicalPlan {
        private static final String[] EMPTY_NAMES = new String[0];
        private static final DataType[] EMPTY_TYPES = new DataType[0];
        @Override public String[] outputNames() { return EMPTY_NAMES; }
        @Override public DataType[] outputTypes() { return EMPTY_TYPES; }
        @Override public double estimatedRows() { return 1.0; }
    }

    record Scan(
            Table table,
            String alias,
            int[] projectedCols,       // indices into table.schema
            List<BoundExpr> filters,   // pushed-down single-table predicates referencing projectedCols positions
            String[] outputNames,
            DataType[] outputTypes,
            double estimatedRows
    ) implements LogicalPlan {}

    record Filter(
            LogicalPlan input,
            BoundExpr predicate,
            double estimatedRows
    ) implements LogicalPlan {
        @Override public String[] outputNames() { return input.outputNames(); }
        @Override public DataType[] outputTypes() { return input.outputTypes(); }
    }

    record Project(
            LogicalPlan input,
            List<BoundExpr> exprs,
            String[] outputNames,
            DataType[] outputTypes,
            double estimatedRows
    ) implements LogicalPlan {}

    /**
     * Inner HashJoin where LEFT is the build side (smaller estimated cardinality)
     * and RIGHT is the probe side (larger estimated cardinality).
     */
    record HashJoin(
            LogicalPlan build,
            LogicalPlan probe,
            int[] buildKeyCols,
            int[] probeKeyCols,
            BoundExpr residualFilter,  // optional non-equality predicate on combined [build..., probe...] columns
            String[] outputNames,
            DataType[] outputTypes,
            double estimatedRows
    ) implements LogicalPlan {}

    record Aggregate(
            LogicalPlan input,
            int[] groupKeyCols,                // indices into input
            List<BoundExpr.AggSpec> aggs,      // aggregate specs referencing input
            String[] outputNames,              // [groupKeys..., aggs...]
            DataType[] outputTypes,
            double estimatedRows
    ) implements LogicalPlan {}

    record Sort(
            LogicalPlan input,
            List<BoundExpr.SortKey> keys
    ) implements LogicalPlan {
        @Override public String[] outputNames() { return input.outputNames(); }
        @Override public DataType[] outputTypes() { return input.outputTypes(); }
        @Override public double estimatedRows() { return input.estimatedRows(); }
    }

    record TopN(
            LogicalPlan input,
            List<BoundExpr.SortKey> keys,
            int limit,
            int offset
    ) implements LogicalPlan {
        public TopN(LogicalPlan input, List<BoundExpr.SortKey> keys, int limit) {
            this(input, keys, limit, 0);
        }
        @Override public String[] outputNames() { return input.outputNames(); }
        @Override public DataType[] outputTypes() { return input.outputTypes(); }
        @Override public double estimatedRows() { return Math.min(input.estimatedRows(), limit); }
    }

    record Limit(
            LogicalPlan input,
            int limit,
            int offset
    ) implements LogicalPlan {
        public Limit(LogicalPlan input, int limit) {
            this(input, limit, 0);
        }
        @Override public String[] outputNames() { return input.outputNames(); }
        @Override public DataType[] outputTypes() { return input.outputTypes(); }
        @Override public double estimatedRows() { return Math.min(input.estimatedRows(), limit); }
    }
}
