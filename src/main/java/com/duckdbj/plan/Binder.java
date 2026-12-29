package com.duckdbj.plan;

import com.duckdbj.sql.Ast;
import com.duckdbj.storage.Catalog;
import com.duckdbj.storage.Table;
import com.duckdbj.storage.TableSchema;
import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Binds parsed SQL AST against Catalog schemas into a typed LogicalPlan.
 * Supports base tables, aliases, derived subqueries, GROUP BY (including select aliases),
 * HAVING, ORDER BY (including select aliases), aggregates, and implicit numeric promotions.
 */
public final class Binder {
    private final Catalog catalog;

    public Binder(Catalog catalog) {
        this.catalog = catalog;
    }

    private record ScopeCol(String qualifier, String name, DataType type, int index) {}

    private static final class Scope {
        final List<ScopeCol> cols = new ArrayList<>();
        final Map<String, Ast.Expr> selectAliases = new HashMap<>();

        void add(String qualifier, String name, DataType type) {
            cols.add(new ScopeCol(qualifier.toLowerCase(Locale.ROOT), name.toLowerCase(Locale.ROOT), type, cols.size()));
        }

        void addAll(Scope other) {
            for (ScopeCol c : other.cols) {
                cols.add(new ScopeCol(c.qualifier, c.name, c.type, cols.size()));
            }
        }

        BoundExpr.ColRef resolve(String qualifier, String name) {
            String q = qualifier != null ? qualifier.toLowerCase(Locale.ROOT) : null;
            String n = name.toLowerCase(Locale.ROOT);
            BoundExpr.ColRef match = null;
            for (ScopeCol c : cols) {
                if (!c.name.equals(n)) continue;
                if (q != null && !c.qualifier.equals(q)) continue;
                if (match != null) {
                    throw new IllegalArgumentException("Ambiguous column reference: " + (qualifier != null ? qualifier + "." : "") + name);
                }
                match = new BoundExpr.ColRef(c.index, c.qualifier.isEmpty() ? c.name : c.qualifier + "." + c.name, c.type);
            }
            if (match == null) {
                throw new IllegalArgumentException("Column not found: " + (qualifier != null ? qualifier + "." : "") + name);
            }
            return match;
        }

        String[] names() {
            String[] out = new String[cols.size()];
            for (int i = 0; i < cols.size(); i++) {
                ScopeCol c = cols.get(i);
                out[i] = c.qualifier.isEmpty() ? c.name : c.qualifier + "." + c.name;
            }
            return out;
        }

        DataType[] types() {
            DataType[] out = new DataType[cols.size()];
            for (int i = 0; i < cols.size(); i++) {
                out[i] = cols.get(i).type;
            }
            return out;
        }
    }

    public LogicalPlan bind(Ast.SelectStmt stmt) {
        // 1. Bind FROM items into a left-deep join tree (optimizer will reorder!)
        Scope fromScope = new Scope();
        LogicalPlan plan = null;
        List<BoundExpr> joinFilters = new ArrayList<>();

        if (stmt.from().isEmpty()) {
            plan = new LogicalPlan.SingleRow();
        } else {
            for (Ast.TableRef ref : stmt.from()) {
                BoundFrom bf = bindTableRef(ref);
                int leftCount = fromScope.cols.size();
                if (plan == null) {
                    plan = bf.plan;
                    fromScope.addAll(bf.scope);
                } else {
                    fromScope.addAll(bf.scope);
                    String[] names = concat(plan.outputNames(), bf.plan.outputNames());
                    DataType[] types = concat(plan.outputTypes(), bf.plan.outputTypes());
                    plan = new LogicalPlan.HashJoin(plan, bf.plan, new int[0], new int[0], null,
                            names, types, plan.estimatedRows() * bf.plan.estimatedRows());
                }
                if (bf.extraFilters != null && !bf.extraFilters.isEmpty()) {
                    int[] shift = new int[bf.scope.cols.size()];
                    for (int i = 0; i < shift.length; i++) shift[i] = leftCount + i;
                    for (BoundExpr ef : bf.extraFilters) {
                        joinFilters.add(leftCount == 0 ? ef : ef.remap(shift));
                    }
                }
            }
        }

        // Record SELECT aliases so GROUP BY / ORDER BY can resolve them
        for (Ast.SelectItem item : stmt.selectItems()) {
            if (item.alias() != null) {
                fromScope.selectAliases.put(item.alias().toLowerCase(Locale.ROOT), item.expr());
            }
        }

        // 2. Bind WHERE predicate + any ON conditions
        BoundExpr whereExpr = null;
        if (stmt.where() != null) {
            whereExpr = bindExpr(stmt.where(), fromScope, null, false);
        }
        for (BoundExpr jf : joinFilters) {
            whereExpr = whereExpr == null ? jf : new BoundExpr.Binary("AND", whereExpr, jf, DataType.BOOLEAN);
        }
        if (whereExpr != null) {
            plan = new LogicalPlan.Filter(plan, whereExpr, Math.max(1.0, plan.estimatedRows() * 0.25));
        }

        // 3. Determine whether this query has aggregation
        boolean hasAgg = !stmt.groupBy().isEmpty() || stmt.having() != null;
        if (!hasAgg) {
            for (Ast.SelectItem item : stmt.selectItems()) {
                if (containsAgg(item.expr())) {
                    hasAgg = true;
                    break;
                }
            }
        }
        if (!hasAgg) {
            for (Ast.OrderItem oi : stmt.orderBy()) {
                if (containsAgg(oi.expr())) {
                    hasAgg = true;
                    break;
                }
            }
        }

        // Expand SELECT *
        List<Ast.SelectItem> expandedItems = new ArrayList<>();
        for (Ast.SelectItem item : stmt.selectItems()) {
            if (item.expr() instanceof Ast.StarRef star) {
                for (ScopeCol c : fromScope.cols) {
                    if (star.qualifier() == null || c.qualifier.equalsIgnoreCase(star.qualifier())) {
                        expandedItems.add(new Ast.SelectItem(new Ast.ColRef(c.qualifier, c.name), c.name));
                    }
                }
            } else {
                expandedItems.add(item);
            }
        }

        int visibleCount = expandedItems.size();
        List<BoundExpr> projExprs = new ArrayList<>();
        List<String> projNamesList = new ArrayList<>();
        List<DataType> projTypesList = new ArrayList<>();
        Scope outScope = new Scope();
        List<BoundExpr.SortKey> sortKeys = new ArrayList<>();

        if (!hasAgg) {
            for (int i = 0; i < visibleCount; i++) {
                Ast.SelectItem item = expandedItems.get(i);
                BoundExpr e = bindExpr(item.expr(), fromScope, null, false);
                String name = deriveOutputName(item, i);
                projExprs.add(e);
                projNamesList.add(name);
                projTypesList.add(e.type());
                outScope.add("", name, e.type());
            }
            if (!stmt.orderBy().isEmpty()) {
                String[] visNames = projNamesList.toArray(new String[0]);
                for (Ast.OrderItem oi : stmt.orderBy()) {
                    int colIdx = resolveSortKey(oi.expr(), visNames, expandedItems, fromScope);
                    if (colIdx < 0) {
                        if (stmt.distinct()) {
                            throw new IllegalArgumentException("ORDER BY expression not found in SELECT DISTINCT output: " + oi.expr());
                        }
                        BoundExpr hidden = bindExpr(oi.expr(), fromScope, null, false);
                        colIdx = projExprs.size();
                        String hName = "_ord_" + colIdx;
                        projExprs.add(hidden);
                        projNamesList.add(hName);
                        projTypesList.add(hidden.type());
                    }
                    sortKeys.add(new BoundExpr.SortKey(colIdx, oi.ascending(), Boolean.TRUE.equals(oi.nullsFirst())));
                }
            }
            plan = new LogicalPlan.Project(plan, projExprs,
                    projNamesList.toArray(new String[0]),
                    projTypesList.toArray(new DataType[0]),
                    plan.estimatedRows());
        } else {
            // Collect group-by expressions and pre-compute them in a Project below Aggregate if any aren't plain ColRefs
            List<BoundExpr> preProjExprs = new ArrayList<>();
            List<String> preProjNames = new ArrayList<>();
            List<DataType> preProjTypes = new ArrayList<>();
            Map<String, Integer> preProjByExpr = new LinkedHashMap<>();

            // Add all existing input columns first so aggregate args can reference them cleanly
            for (int i = 0; i < fromScope.cols.size(); i++) {
                ScopeCol c = fromScope.cols.get(i);
                String colLabel = c.qualifier.isEmpty() ? c.name : c.qualifier + "." + c.name;
                preProjExprs.add(new BoundExpr.ColRef(i, colLabel, c.type));
                preProjNames.add(colLabel);
                preProjTypes.add(c.type);
            }

            List<Integer> groupKeyColsList = new ArrayList<>();
            List<String> groupKeyNames = new ArrayList<>();
            List<DataType> groupKeyTypes = new ArrayList<>();
            Map<String, Integer> groupExprToOutIdx = new HashMap<>();

            for (Ast.Expr gbAst : stmt.groupBy()) {
                // Allow GROUP BY positional ordinal (1-based) or SELECT alias
                Ast.Expr resolvedAst = gbAst;
                String positionalAlias = null;
                if (gbAst instanceof Ast.IntLit il) {
                    int pos = il.value() - 1;
                    if (pos < 0 || pos >= expandedItems.size()) {
                        throw new IllegalArgumentException("GROUP BY position " + il.value() + " is out of range");
                    }
                    Ast.SelectItem selItem = expandedItems.get(pos);
                    if (containsAgg(selItem.expr())) {
                        throw new IllegalArgumentException("GROUP BY position " + il.value() + " cannot reference an aggregate");
                    }
                    resolvedAst = selItem.expr();
                    positionalAlias = selItem.alias();
                } else if (gbAst instanceof Ast.ColRef cr && cr.qualifier() == null && !hasScopeCol(fromScope, cr.column())) {
                    Ast.Expr aliased = fromScope.selectAliases.get(cr.column().toLowerCase(Locale.ROOT));
                    if (aliased != null && !containsAgg(aliased)) {
                        resolvedAst = aliased;
                    }
                }
                BoundExpr gb = bindExpr(resolvedAst, fromScope, null, false);
                int colIdx;
                String keyName = (gbAst instanceof Ast.ColRef cr) ? cr.column()
                        : (positionalAlias != null ? positionalAlias : gb.pretty());
                if (gb instanceof BoundExpr.ColRef cr) {
                    colIdx = cr.index();
                } else {
                    String sig = gb.pretty();
                    Integer existing = preProjByExpr.get(sig);
                    if (existing != null) {
                        colIdx = existing;
                    } else {
                        colIdx = preProjExprs.size();
                        preProjExprs.add(gb);
                        preProjNames.add(keyName);
                        preProjTypes.add(gb.type());
                        preProjByExpr.put(sig, colIdx);
                    }
                }
                int outIdx = groupKeyColsList.size();
                groupKeyColsList.add(colIdx);
                groupKeyNames.add(keyName);
                groupKeyTypes.add(gb.type());
                groupExprToOutIdx.put(gb.pretty().toLowerCase(Locale.ROOT), outIdx);
                if (gbAst instanceof Ast.ColRef cr) {
                    groupExprToOutIdx.put(cr.column().toLowerCase(Locale.ROOT), outIdx);
                }
                if (positionalAlias != null) {
                    groupExprToOutIdx.put(positionalAlias.toLowerCase(Locale.ROOT), outIdx);
                }
            }

            // Collect aggregates from SELECT, HAVING, and hidden ORDER BY
            List<BoundExpr.AggSpec> aggs = new ArrayList<>();
            Map<String, Integer> aggDedupe = new HashMap<>();
            AggCollector collector = new AggCollector(fromScope, preProjExprs, preProjNames, preProjTypes, preProjByExpr,
                    aggs, aggDedupe, groupExprToOutIdx, groupKeyTypes, groupKeyColsList.size());

            // Map select items through collector
            for (int i = 0; i < visibleCount; i++) {
                Ast.SelectItem item = expandedItems.get(i);
                BoundExpr e = bindPostAggExpr(item.expr(), collector);
                String name = deriveOutputName(item, i);
                projExprs.add(e);
                projNamesList.add(name);
                projTypesList.add(e.type());
                outScope.add("", name, e.type());
            }

            BoundExpr havingExpr = null;
            if (stmt.having() != null) {
                havingExpr = bindPostAggExpr(stmt.having(), collector);
            }

            if (!stmt.orderBy().isEmpty()) {
                String[] visNames = projNamesList.toArray(new String[0]);
                for (Ast.OrderItem oi : stmt.orderBy()) {
                    int colIdx = resolveSortKey(oi.expr(), visNames, expandedItems, fromScope);
                    if (colIdx < 0) {
                        if (stmt.distinct()) {
                            throw new IllegalArgumentException("ORDER BY expression not found in SELECT DISTINCT output: " + oi.expr());
                        }
                        BoundExpr hidden = bindPostAggExpr(oi.expr(), collector);
                        colIdx = projExprs.size();
                        String hName = "_ord_" + colIdx;
                        projExprs.add(hidden);
                        projNamesList.add(hName);
                        projTypesList.add(hidden.type());
                    }
                    sortKeys.add(new BoundExpr.SortKey(colIdx, oi.ascending(), Boolean.TRUE.equals(oi.nullsFirst())));
                }
            }

            // Emit pre-projection if we added computed group-by or agg-arg expressions
            if (preProjExprs.size() > fromScope.cols.size()) {
                plan = new LogicalPlan.Project(plan, preProjExprs,
                        preProjNames.toArray(new String[0]),
                        preProjTypes.toArray(new DataType[0]),
                        plan.estimatedRows());
            }

            // Emit Aggregate (single-stage standard or two-stage when DISTINCT aggregate is present)
            int gCount = groupKeyColsList.size();
            int aCount = aggs.size();
            int[] groupKeyCols = groupKeyColsList.stream().mapToInt(Integer::intValue).toArray();
            boolean anyDistinct = collector.aggDistinct.stream().anyMatch(Boolean::booleanValue);

            if (!anyDistinct) {
                String[] aggOutNames = new String[gCount + aCount];
                DataType[] aggOutTypes = new DataType[gCount + aCount];
                for (int i = 0; i < gCount; i++) {
                    aggOutNames[i] = groupKeyNames.get(i);
                    aggOutTypes[i] = groupKeyTypes.get(i);
                }
                for (int i = 0; i < aCount; i++) {
                    aggOutNames[gCount + i] = aggs.get(i).label();
                    aggOutTypes[gCount + i] = aggs.get(i).outputType();
                }
                double estGroups = gCount == 0 ? 1.0 : Math.min(plan.estimatedRows(), Math.max(10.0, plan.estimatedRows() * 0.1));
                plan = new LogicalPlan.Aggregate(plan, groupKeyCols, aggs, aggOutNames, aggOutTypes, estGroups);
            } else {
                DistinctPlanResult dpr = buildTwoStageDistinctAggregate(
                        plan, groupKeyCols, groupKeyNames, groupKeyTypes, aggs, collector.aggDistinct, projExprs, havingExpr);
                plan = dpr.plan();
                projExprs = dpr.projExprs();
                havingExpr = dpr.havingExpr();
            }

            if (havingExpr != null) {
                plan = new LogicalPlan.Filter(plan, havingExpr, Math.max(1.0, plan.estimatedRows() * 0.5));
            }

            plan = new LogicalPlan.Project(plan, projExprs,
                    projNamesList.toArray(new String[0]),
                    projTypesList.toArray(new DataType[0]),
                    plan.estimatedRows());
        }

        String[] allProjNames = projNamesList.toArray(new String[0]);
        DataType[] allProjTypes = projTypesList.toArray(new DataType[0]);

        // 3b. Deduplicate for SELECT DISTINCT
        if (stmt.distinct()) {
            int[] groupCols = new int[visibleCount];
            for (int i = 0; i < visibleCount; i++) groupCols[i] = i;
            double estDistinct = Math.max(1.0, plan.estimatedRows() * 0.5);
            plan = new LogicalPlan.Aggregate(plan, groupCols, List.of(), allProjNames, allProjTypes, estDistinct);
        }

        // 4. Bind ORDER BY
        if (!sortKeys.isEmpty()) {
            plan = new LogicalPlan.Sort(plan, sortKeys);
        }

        // 5. Bind LIMIT / OFFSET
        if (stmt.limit() != null || stmt.offset() != null) {
            int lim = stmt.limit() != null ? stmt.limit() : Integer.MAX_VALUE;
            int off = stmt.offset() != null ? stmt.offset() : 0;
            plan = new LogicalPlan.Limit(plan, lim, off);
        }

        // 6. Strip hidden ORDER BY columns after Sort/Limit (keeps TopN rewrite intact)
        if (projExprs.size() > visibleCount) {
            List<BoundExpr> stripExprs = new ArrayList<>(visibleCount);
            String[] stripNames = new String[visibleCount];
            DataType[] stripTypes = new DataType[visibleCount];
            for (int i = 0; i < visibleCount; i++) {
                stripNames[i] = projNamesList.get(i);
                stripTypes[i] = projTypesList.get(i);
                stripExprs.add(new BoundExpr.ColRef(i, stripNames[i], stripTypes[i]));
            }
            plan = new LogicalPlan.Project(plan, stripExprs, stripNames, stripTypes, plan.estimatedRows());
        }

        return plan;
    }

    private int resolveSortKey(Ast.Expr expr, String[] projNames, List<Ast.SelectItem> selectItems, Scope fromScope) {
        if (expr instanceof Ast.IntLit il) {
            int pos = il.value() - 1;
            if (pos >= 0 && pos < projNames.length) return pos;
        }
        if (expr instanceof Ast.ColRef cr) {
            String target = cr.column().toLowerCase(Locale.ROOT);
            for (int i = 0; i < projNames.length; i++) {
                if (projNames[i].equalsIgnoreCase(target)) {
                    return i;
                }
            }
            for (int i = 0; i < selectItems.size(); i++) {
                Ast.Expr se = selectItems.get(i).expr();
                if (se instanceof Ast.ColRef scr && scr.column().equalsIgnoreCase(target)) {
                    if (cr.qualifier() == null || scr.qualifier() == null || cr.qualifier().equalsIgnoreCase(scr.qualifier())) {
                        return i;
                    }
                }
            }
        }
        return -1;
    }

    private record BoundFrom(LogicalPlan plan, Scope scope, List<BoundExpr> extraFilters) {}

    private BoundFrom bindTableRef(Ast.TableRef ref) {
        return switch (ref) {
            case Ast.BaseTableRef bt -> {
                Table t = catalog.require(bt.tableName());
                TableSchema ts = t.schema;
                int n = ts.columnCount();
                int[] projCols = new int[n];
                String[] outNames = new String[n];
                DataType[] outTypes = new DataType[n];
                Scope s = new Scope();
                String alias = bt.alias() != null ? bt.alias() : bt.tableName();
                for (int i = 0; i < n; i++) {
                    projCols[i] = i;
                    outNames[i] = alias + "." + ts.name(i);
                    outTypes[i] = ts.type(i);
                    s.add(alias, ts.name(i), ts.type(i));
                }
                LogicalPlan scan = new LogicalPlan.Scan(t, alias, projCols, List.of(), outNames, outTypes, t.rowCount());
                yield new BoundFrom(scan, s, List.of());
            }
            case Ast.DerivedTableRef dt -> {
                LogicalPlan sub = bind(dt.subquery());
                Scope s = new Scope();
                String alias = dt.alias() != null ? dt.alias() : "_sub";
                String[] oldNames = sub.outputNames();
                DataType[] types = sub.outputTypes();
                String[] newNames = new String[oldNames.length];
                for (int i = 0; i < oldNames.length; i++) {
                    s.add(alias, oldNames[i], types[i]);
                    newNames[i] = alias + "." + oldNames[i];
                }
                // Wrap with a renaming project so column names carry the derived table alias
                List<BoundExpr> pass = new ArrayList<>();
                for (int i = 0; i < oldNames.length; i++) {
                    pass.add(new BoundExpr.ColRef(i, newNames[i], types[i]));
                }
                LogicalPlan wrapped = new LogicalPlan.Project(sub, pass, newNames, types, sub.estimatedRows());
                yield new BoundFrom(wrapped, s, List.of());
            }
            case Ast.JoinRef jr -> {
                BoundFrom left = bindTableRef(jr.left());
                BoundFrom right = bindTableRef(jr.right());
                Scope combined = new Scope();
                combined.addAll(left.scope);
                combined.addAll(right.scope);
                List<BoundExpr> filters = new ArrayList<>();
                filters.addAll(left.extraFilters);
                filters.addAll(right.extraFilters);
                if (jr.onCondition() != null) {
                    filters.add(bindExpr(jr.onCondition(), combined, null, false));
                }
                String[] names = concat(left.plan.outputNames(), right.plan.outputNames());
                DataType[] types = concat(left.plan.outputTypes(), right.plan.outputTypes());
                LogicalPlan j = new LogicalPlan.HashJoin(left.plan, right.plan, new int[0], new int[0], null,
                        names, types, left.plan.estimatedRows() * right.plan.estimatedRows());
                yield new BoundFrom(j, combined, filters);
            }
        };
    }

    private static boolean hasScopeCol(Scope scope, String colName) {
        for (ScopeCol c : scope.cols) {
            if (c.name.equalsIgnoreCase(colName)) return true;
        }
        return false;
    }

    private record DistinctPlanResult(LogicalPlan plan, List<BoundExpr> projExprs, BoundExpr havingExpr) {}

    private DistinctPlanResult buildTwoStageDistinctAggregate(
            LogicalPlan inputPlan,
            int[] groupKeyCols,
            List<String> groupKeyNames,
            List<DataType> groupKeyTypes,
            List<BoundExpr.AggSpec> aggs,
            List<Boolean> aggDistinct,
            List<BoundExpr> projExprs,
            BoundExpr havingExpr) {
        int gCount = groupKeyCols.length;
        int aCount = aggs.size();

        int distinctCol = -1;
        DataType distinctType = null;
        for (int i = 0; i < aCount; i++) {
            if (!aggDistinct.get(i)) continue;
            BoundExpr arg = aggs.get(i).arg();
            if (!(arg instanceof BoundExpr.ColRef cr)) {
                throw new IllegalArgumentException("DISTINCT aggregate requires a value expression");
            }
            if (distinctCol >= 0 && distinctCol != cr.index()) {
                throw new IllegalArgumentException("Multiple different DISTINCT aggregate arguments in one query block are not supported");
            }
            distinctCol = cr.index();
            distinctType = cr.type();
        }

        // Stage 1: Group by (groupKeys..., distinctCol) and pre-aggregate any non-distinct aggregates
        int s1GCount = gCount + 1;
        int[] s1Groups = new int[s1GCount];
        System.arraycopy(groupKeyCols, 0, s1Groups, 0, gCount);
        s1Groups[gCount] = distinctCol;

        List<BoundExpr.AggSpec> s1Aggs = new ArrayList<>();
        int[] s1PrimaryCol = new int[aCount];
        int[] s1SecondaryCol = new int[aCount];

        for (int i = 0; i < aCount; i++) {
            if (aggDistinct.get(i)) continue;
            BoundExpr.AggSpec spec = aggs.get(i);
            switch (spec.func()) {
                case COUNT_STAR -> {
                    s1PrimaryCol[i] = s1GCount + s1Aggs.size();
                    s1Aggs.add(new BoundExpr.AggSpec(BoundExpr.AggSpec.AggFunc.COUNT_STAR, null, DataType.BIGINT, "_s1_cnt_" + i));
                }
                case COUNT -> {
                    s1PrimaryCol[i] = s1GCount + s1Aggs.size();
                    s1Aggs.add(new BoundExpr.AggSpec(BoundExpr.AggSpec.AggFunc.COUNT, spec.arg(), DataType.BIGINT, "_s1_cnt_" + i));
                }
                case SUM, MIN, MAX -> {
                    s1PrimaryCol[i] = s1GCount + s1Aggs.size();
                    s1Aggs.add(new BoundExpr.AggSpec(spec.func(), spec.arg(), spec.outputType(), "_s1_agg_" + i));
                }
                case AVG -> {
                    DataType sumType = spec.arg().type() == DataType.DOUBLE ? DataType.DOUBLE : DataType.BIGINT;
                    s1PrimaryCol[i] = s1GCount + s1Aggs.size();
                    s1Aggs.add(new BoundExpr.AggSpec(BoundExpr.AggSpec.AggFunc.SUM, spec.arg(), sumType, "_s1_sum_" + i));
                    s1SecondaryCol[i] = s1GCount + s1Aggs.size();
                    s1Aggs.add(new BoundExpr.AggSpec(BoundExpr.AggSpec.AggFunc.COUNT, spec.arg(), DataType.BIGINT, "_s1_cnt_" + i));
                }
            }
        }

        String[] s1OutNames = new String[s1GCount + s1Aggs.size()];
        DataType[] s1OutTypes = new DataType[s1GCount + s1Aggs.size()];
        for (int i = 0; i < gCount; i++) {
            s1OutNames[i] = groupKeyNames.get(i);
            s1OutTypes[i] = groupKeyTypes.get(i);
        }
        s1OutNames[gCount] = "_dist_key";
        s1OutTypes[gCount] = distinctType;
        for (int i = 0; i < s1Aggs.size(); i++) {
            s1OutNames[s1GCount + i] = s1Aggs.get(i).label();
            s1OutTypes[s1GCount + i] = s1Aggs.get(i).outputType();
        }
        double estS1 = Math.min(inputPlan.estimatedRows(), Math.max(16.0, inputPlan.estimatedRows() * 0.25));
        LogicalPlan stage1 = new LogicalPlan.Aggregate(inputPlan, s1Groups, s1Aggs, s1OutNames, s1OutTypes, estS1);

        // Stage 2: Group by (0..gCount-1), aggregate distinct key at col gCount, roll up pre-aggregated columns
        int[] s2Groups = new int[gCount];
        for (int i = 0; i < gCount; i++) s2Groups[i] = i;

        List<BoundExpr.AggSpec> s2Primary = new ArrayList<>(aCount);
        List<BoundExpr.AggSpec> s2Extra = new ArrayList<>();
        Map<Integer, BoundExpr> rewriteMap = new HashMap<>();
        BoundExpr.ColRef distRef = new BoundExpr.ColRef(gCount, "_dist_key", distinctType);

        for (int i = 0; i < aCount; i++) {
            BoundExpr.AggSpec spec = aggs.get(i);
            if (aggDistinct.get(i)) {
                s2Primary.add(new BoundExpr.AggSpec(spec.func(), distRef, spec.outputType(), spec.label()));
            } else {
                int pCol = s1PrimaryCol[i];
                BoundExpr.ColRef pRef = new BoundExpr.ColRef(pCol, s1OutNames[pCol], s1OutTypes[pCol]);
                switch (spec.func()) {
                    case COUNT_STAR, COUNT -> {
                        s2Primary.add(new BoundExpr.AggSpec(BoundExpr.AggSpec.AggFunc.SUM, pRef, DataType.BIGINT, spec.label()));
                        if (gCount == 0) {
                            BoundExpr rawRef = new BoundExpr.AggRef(gCount + i, spec.label(), DataType.BIGINT);
                            rewriteMap.put(gCount + i, new BoundExpr.Coalesce(
                                    List.of(rawRef, BoundExpr.Const.ofLong(0L)), DataType.BIGINT));
                        }
                    }
                    case SUM, MIN, MAX -> s2Primary.add(new BoundExpr.AggSpec(spec.func(), pRef, spec.outputType(), spec.label()));
                    case AVG -> {
                        DataType sumType = s1OutTypes[pCol];
                        s2Primary.add(new BoundExpr.AggSpec(BoundExpr.AggSpec.AggFunc.SUM, pRef, sumType, "_s2_sum_" + i));
                        int cCol = s1SecondaryCol[i];
                        BoundExpr.ColRef cRef = new BoundExpr.ColRef(cCol, s1OutNames[cCol], DataType.BIGINT);
                        int cntOutIdx = gCount + aCount + s2Extra.size();
                        s2Extra.add(new BoundExpr.AggSpec(BoundExpr.AggSpec.AggFunc.SUM, cRef, DataType.BIGINT, "_s2_cnt_" + i));

                        BoundExpr sumAggRef = new BoundExpr.AggRef(gCount + i, "_s2_sum_" + i, sumType);
                        BoundExpr cntAggRef = new BoundExpr.AggRef(cntOutIdx, "_s2_cnt_" + i, DataType.BIGINT);
                        BoundExpr zeroCond = new BoundExpr.Binary("OR",
                                new BoundExpr.IsNull(cntAggRef, false),
                                new BoundExpr.Binary("=", cntAggRef, BoundExpr.Const.ofLong(0L), DataType.BOOLEAN),
                                DataType.BOOLEAN);
                        BoundExpr divExpr = makeBinary("/", sumAggRef, cntAggRef);
                        rewriteMap.put(gCount + i, new BoundExpr.Case(
                                List.of(new BoundExpr.CaseBranch(zeroCond, BoundExpr.Const.ofNull(DataType.DOUBLE))),
                                divExpr, DataType.DOUBLE));
                    }
                }
            }
        }

        List<BoundExpr.AggSpec> s2AllAggs = new ArrayList<>(s2Primary.size() + s2Extra.size());
        s2AllAggs.addAll(s2Primary);
        s2AllAggs.addAll(s2Extra);

        String[] s2OutNames = new String[gCount + s2AllAggs.size()];
        DataType[] s2OutTypes = new DataType[gCount + s2AllAggs.size()];
        for (int i = 0; i < gCount; i++) {
            s2OutNames[i] = groupKeyNames.get(i);
            s2OutTypes[i] = groupKeyTypes.get(i);
        }
        for (int i = 0; i < s2AllAggs.size(); i++) {
            s2OutNames[gCount + i] = s2AllAggs.get(i).label();
            s2OutTypes[gCount + i] = s2AllAggs.get(i).outputType();
        }
        double estS2 = gCount == 0 ? 1.0 : Math.min(stage1.estimatedRows(), Math.max(10.0, stage1.estimatedRows() * 0.1));
        LogicalPlan stage2 = new LogicalPlan.Aggregate(stage1, s2Groups, s2AllAggs, s2OutNames, s2OutTypes, estS2);

        if (!rewriteMap.isEmpty()) {
            List<BoundExpr> rewrittenProj = new ArrayList<>(projExprs.size());
            for (BoundExpr pe : projExprs) {
                rewrittenProj.add(rewriteAggRefs(pe, rewriteMap));
            }
            BoundExpr rewrittenHaving = havingExpr != null ? rewriteAggRefs(havingExpr, rewriteMap) : null;
            return new DistinctPlanResult(stage2, rewrittenProj, rewrittenHaving);
        }
        return new DistinctPlanResult(stage2, projExprs, havingExpr);
    }

    private BoundExpr rewriteAggRefs(BoundExpr expr, Map<Integer, BoundExpr> map) {
        return switch (expr) {
            case BoundExpr.AggRef ar -> map.getOrDefault(ar.aggIndex(), ar);
            case BoundExpr.Unary u -> new BoundExpr.Unary(u.op(), rewriteAggRefs(u.operand(), map), u.type());
            case BoundExpr.Binary b -> new BoundExpr.Binary(b.op(), rewriteAggRefs(b.left(), map), rewriteAggRefs(b.right(), map), b.type());
            case BoundExpr.Between bt -> new BoundExpr.Between(
                    rewriteAggRefs(bt.expr(), map), rewriteAggRefs(bt.low(), map), rewriteAggRefs(bt.high(), map), bt.negated());
            case BoundExpr.InList in -> new BoundExpr.InList(
                    rewriteAggRefs(in.expr(), map), in.values().stream().map(v -> rewriteAggRefs(v, map)).toList(), in.negated());
            case BoundExpr.IsNull isn -> new BoundExpr.IsNull(rewriteAggRefs(isn.expr(), map), isn.negated());
            case BoundExpr.Like lk -> new BoundExpr.Like(rewriteAggRefs(lk.expr(), map), lk.pattern(), lk.needle(), lk.kind(), lk.negated());
            case BoundExpr.Extract ex -> new BoundExpr.Extract(ex.field(), rewriteAggRefs(ex.expr(), map));
            case BoundExpr.Cast ce -> new BoundExpr.Cast(rewriteAggRefs(ce.expr(), map), ce.targetType());
            case BoundExpr.Coalesce co -> new BoundExpr.Coalesce(co.args().stream().map(a -> rewriteAggRefs(a, map)).toList(), co.type());
            case BoundExpr.Case ce -> new BoundExpr.Case(
                    ce.branches().stream().map(b -> new BoundExpr.CaseBranch(rewriteAggRefs(b.cond(), map), rewriteAggRefs(b.result(), map))).toList(),
                    ce.elseExpr() != null ? rewriteAggRefs(ce.elseExpr(), map) : null,
                    ce.type());
            default -> expr;
        };
    }

    private final class AggCollector {
        final Scope fromScope;
        final List<BoundExpr> preProjExprs;
        final List<String> preProjNames;
        final List<DataType> preProjTypes;
        final Map<String, Integer> preProjByExpr;
        final List<BoundExpr.AggSpec> aggs;
        final List<Boolean> aggDistinct = new ArrayList<>();
        final Map<String, Integer> aggDedupe;
        final Map<String, Integer> groupExprToOutIdx;
        final List<DataType> groupKeyTypes;
        final int groupCount;

        AggCollector(Scope fromScope, List<BoundExpr> preProjExprs, List<String> preProjNames,
                     List<DataType> preProjTypes, Map<String, Integer> preProjByExpr,
                     List<BoundExpr.AggSpec> aggs, Map<String, Integer> aggDedupe,
                     Map<String, Integer> groupExprToOutIdx, List<DataType> groupKeyTypes, int groupCount) {
            this.fromScope = fromScope;
            this.preProjExprs = preProjExprs;
            this.preProjNames = preProjNames;
            this.preProjTypes = preProjTypes;
            this.preProjByExpr = preProjByExpr;
            this.aggs = aggs;
            this.aggDedupe = aggDedupe;
            this.groupExprToOutIdx = groupExprToOutIdx;
            this.groupKeyTypes = groupKeyTypes;
            this.groupCount = groupCount;
        }

        int addOrGetAgg(BoundExpr.AggSpec.AggFunc func, BoundExpr arg, DataType outType, String label, boolean distinct) {
            String key = func + "(" + (distinct ? "DISTINCT " : "") + (arg == null ? "*" : arg.pretty()) + ")";
            Integer existing = aggDedupe.get(key);
            if (existing != null) {
                return groupCount + existing;
            }
            BoundExpr argRef = arg;
            boolean needsProj = arg != null && (distinct
                    ? !(arg instanceof BoundExpr.ColRef)
                    : (!(arg instanceof BoundExpr.ColRef) && !(arg instanceof BoundExpr.Const)));
            if (needsProj) {
                String sig = arg.pretty();
                Integer pIdx = preProjByExpr.get(sig);
                if (pIdx == null) {
                    pIdx = preProjExprs.size();
                    preProjExprs.add(arg);
                    preProjNames.add("_agg_arg_" + pIdx);
                    preProjTypes.add(arg.type());
                    preProjByExpr.put(sig, pIdx);
                }
                argRef = new BoundExpr.ColRef(pIdx, preProjNames.get(pIdx), arg.type());
            }
            int idx = aggs.size();
            aggs.add(new BoundExpr.AggSpec(func, argRef, outType, label));
            aggDistinct.add(distinct);
            aggDedupe.put(key, idx);
            return groupCount + idx;
        }
    }

    private BoundExpr bindPostAggExpr(Ast.Expr expr, AggCollector c) {
        if (expr instanceof Ast.FuncCall fc && isAggFunc(fc.name())) {
            String fn = fc.name();
            if (fn.equals("COUNT") && fc.isStar()) {
                int outIdx = c.addOrGetAgg(BoundExpr.AggSpec.AggFunc.COUNT_STAR, null, DataType.BIGINT, "count_star()", false);
                return new BoundExpr.AggRef(outIdx, "count_star()", DataType.BIGINT);
            }
            if (fc.args().size() != 1) {
                throw new IllegalArgumentException(fn + " expects 1 argument");
            }
            boolean dist = fc.distinct();
            String distPrefix = dist ? "distinct " : "";
            BoundExpr arg = bindExpr(fc.args().get(0), c.fromScope, null, false);
            return switch (fn) {
                case "SUM" -> {
                    DataType outType = arg.type() == DataType.DOUBLE ? DataType.DOUBLE : DataType.BIGINT;
                    String lbl = "sum(" + distPrefix + arg.pretty() + ")";
                    int outIdx = c.addOrGetAgg(BoundExpr.AggSpec.AggFunc.SUM, arg, outType, lbl, dist);
                    yield new BoundExpr.AggRef(outIdx, lbl, outType);
                }
                case "AVG" -> {
                    String lbl = "avg(" + distPrefix + arg.pretty() + ")";
                    int outIdx = c.addOrGetAgg(BoundExpr.AggSpec.AggFunc.AVG, arg, DataType.DOUBLE, lbl, dist);
                    yield new BoundExpr.AggRef(outIdx, lbl, DataType.DOUBLE);
                }
                case "COUNT" -> {
                    String lbl = "count(" + distPrefix + arg.pretty() + ")";
                    int outIdx = c.addOrGetAgg(BoundExpr.AggSpec.AggFunc.COUNT, arg, DataType.BIGINT, lbl, dist);
                    yield new BoundExpr.AggRef(outIdx, lbl, DataType.BIGINT);
                }
                case "MIN" -> {
                    String lbl = "min(" + distPrefix + arg.pretty() + ")";
                    int outIdx = c.addOrGetAgg(BoundExpr.AggSpec.AggFunc.MIN, arg, arg.type(), lbl, dist);
                    yield new BoundExpr.AggRef(outIdx, lbl, arg.type());
                }
                case "MAX" -> {
                    String lbl = "max(" + distPrefix + arg.pretty() + ")";
                    int outIdx = c.addOrGetAgg(BoundExpr.AggSpec.AggFunc.MAX, arg, arg.type(), lbl, dist);
                    yield new BoundExpr.AggRef(outIdx, lbl, arg.type());
                }
                default -> throw new IllegalArgumentException("Unsupported aggregate: " + fn);
            };
        }

        // Check unqualified GROUP BY alias before falling back to base scope (supports HAVING k > 2)
        if (expr instanceof Ast.ColRef cr && cr.qualifier() == null) {
            Integer gIdx = c.groupExprToOutIdx.get(cr.column().toLowerCase(Locale.ROOT));
            if (gIdx != null) {
                return new BoundExpr.ColRef(gIdx, cr.column(), c.groupKeyTypes.get(gIdx));
            }
        }

        // Check if non-aggregate expression is constant or matches a whole group-by key!
        if (!containsAgg(expr)) {
            if (expr instanceof Ast.ColRef cr) {
                BoundExpr bound = bindExpr(cr, c.fromScope, null, false);
                Integer gIdx = c.groupExprToOutIdx.get(bound.pretty().toLowerCase(Locale.ROOT));
                if (gIdx != null) {
                    return new BoundExpr.ColRef(gIdx, bound.pretty(), bound.type());
                }
                throw new IllegalArgumentException("Expression must appear in GROUP BY or be aggregated: " + bound.pretty());
            }
            if (isLiteralExpr(expr)) {
                return bindExpr(expr, c.fromScope, null, false);
            }
            try {
                BoundExpr bound = bindExpr(expr, c.fromScope, null, false);
                BitSet cols = new BitSet();
                bound.collectColumns(cols);
                if (cols.isEmpty()) {
                    return bound;
                }
                Integer gIdx = c.groupExprToOutIdx.get(bound.pretty().toLowerCase(Locale.ROOT));
                if (gIdx != null) {
                    return new BoundExpr.ColRef(gIdx, bound.pretty(), bound.type());
                }
            } catch (IllegalArgumentException ignored) {
                // Fall through to recursive binding so GROUP BY aliases inside expressions resolve cleanly
            }
        }

        return switch (expr) {
            case Ast.UnaryExpr u -> {
                BoundExpr op = bindPostAggExpr(u.operand(), c);
                yield new BoundExpr.Unary(u.op(), op, u.op().equals("NOT") ? DataType.BOOLEAN : op.type());
            }
            case Ast.BinaryExpr b -> {
                BoundExpr l = bindPostAggExpr(b.left(), c);
                BoundExpr r = bindPostAggExpr(b.right(), c);
                yield makeBinary(b.op(), l, r);
            }
            case Ast.CastExpr ce -> new BoundExpr.Cast(bindPostAggExpr(ce.expr(), c), ce.targetType());
            case Ast.CoalesceExpr co -> {
                List<BoundExpr> args = co.args().stream().map(a -> bindPostAggExpr(a, c)).toList();
                DataType t = inferCommonType(args, null);
                yield new BoundExpr.Coalesce(args, t);
            }
            case Ast.CaseExpr ce -> {
                List<BoundExpr.CaseBranch> branches = new ArrayList<>();
                List<BoundExpr> results = new ArrayList<>();
                for (Ast.CaseWhen cw : ce.branches()) {
                    BoundExpr cond = bindPostAggExpr(cw.condition(), c);
                    BoundExpr res = bindPostAggExpr(cw.result(), c);
                    results.add(res);
                    branches.add(new BoundExpr.CaseBranch(cond, res));
                }
                BoundExpr el = ce.elseExpr() != null ? bindPostAggExpr(ce.elseExpr(), c) : null;
                yield new BoundExpr.Case(branches, el, inferCommonType(results, el));
            }
            case Ast.BetweenExpr bt -> {
                BoundExpr e = bindPostAggExpr(bt.expr(), c);
                BoundExpr lo = coerceDateConst(bindPostAggExpr(bt.low(), c), e.type());
                BoundExpr hi = coerceDateConst(bindPostAggExpr(bt.high(), c), e.type());
                yield new BoundExpr.Between(e, lo, hi, bt.negated());
            }
            case Ast.InListExpr in -> {
                BoundExpr e = bindPostAggExpr(in.expr(), c);
                List<BoundExpr> vals = in.values().stream()
                        .map(v -> coerceDateConst(bindPostAggExpr(v, c), e.type()))
                        .toList();
                yield new BoundExpr.InList(e, vals, in.negated());
            }
            case Ast.IsNullExpr isn -> new BoundExpr.IsNull(bindPostAggExpr(isn.expr(), c), isn.negated());
            case Ast.LikeExpr lk -> BoundExpr.Like.create(bindPostAggExpr(lk.expr(), c), lk.pattern(), lk.negated());
            case Ast.ExtractExpr ex -> new BoundExpr.Extract(ex.field(), bindPostAggExpr(ex.expr(), c));
            default -> throw new IllegalArgumentException("Unsupported post-aggregate expression: " + expr);
        };
    }

    private static boolean isLiteralExpr(Ast.Expr expr) {
        return expr instanceof Ast.IntLit
                || expr instanceof Ast.LongLit
                || expr instanceof Ast.DoubleLit
                || expr instanceof Ast.StringLit
                || expr instanceof Ast.BoolLit
                || expr instanceof Ast.DateLit
                || expr instanceof Ast.IntervalLit
                || expr instanceof Ast.NullLit;
    }

    private BoundExpr bindExpr(Ast.Expr expr, Scope scope, AggCollector ignored, boolean allowAgg) {
        return switch (expr) {
            case Ast.IntLit i -> BoundExpr.Const.ofInt(i.value());
            case Ast.LongLit l -> BoundExpr.Const.ofLong(l.value());
            case Ast.DoubleLit d -> BoundExpr.Const.ofDouble(d.value());
            case Ast.StringLit s -> BoundExpr.Const.ofString(s.value());
            case Ast.BoolLit b -> BoundExpr.Const.ofBool(b.value());
            case Ast.DateLit d -> BoundExpr.Const.ofDate(d.epochDays());
            case Ast.IntervalLit iv -> BoundExpr.Const.ofInterval(iv.amount(), iv.unit());
            case Ast.NullLit n -> BoundExpr.Const.ofNull(DataType.DOUBLE);
            case Ast.ColRef cr -> scope.resolve(cr.qualifier(), cr.column());
            case Ast.UnaryExpr u -> {
                BoundExpr op = bindExpr(u.operand(), scope, ignored, allowAgg);
                DataType t = u.op().equals("NOT") ? DataType.BOOLEAN : op.type();
                yield new BoundExpr.Unary(u.op(), op, t);
            }
            case Ast.BinaryExpr b -> {
                // Special case: DATE +/- INTERVAL constant folding directly in Binder
                if ((b.op().equals("+") || b.op().equals("-")) && b.left() instanceof Ast.DateLit dl && b.right() instanceof Ast.IntervalLit iv) {
                    int sign = b.op().equals("+") ? 1 : -1;
                    int amt = sign * iv.amount();
                    int res = switch (iv.unit()) {
                        case "DAY" -> DateUtil.addDays(dl.epochDays(), amt);
                        case "MONTH" -> DateUtil.addMonths(dl.epochDays(), amt);
                        case "YEAR" -> DateUtil.addYears(dl.epochDays(), amt);
                        default -> throw new IllegalArgumentException("Unsupported interval unit: " + iv.unit());
                    };
                    yield BoundExpr.Const.ofDate(res);
                }
                BoundExpr l = bindExpr(b.left(), scope, ignored, allowAgg);
                BoundExpr r = bindExpr(b.right(), scope, ignored, allowAgg);
                yield makeBinary(b.op(), l, r);
            }
            case Ast.BetweenExpr bt -> {
                BoundExpr e = bindExpr(bt.expr(), scope, ignored, allowAgg);
                BoundExpr lo = coerceDateConst(bindExpr(bt.low(), scope, ignored, allowAgg), e.type());
                BoundExpr hi = coerceDateConst(bindExpr(bt.high(), scope, ignored, allowAgg), e.type());
                yield new BoundExpr.Between(e, lo, hi, bt.negated());
            }
            case Ast.LikeExpr lk -> {
                BoundExpr e = bindExpr(lk.expr(), scope, ignored, allowAgg);
                yield BoundExpr.Like.create(e, lk.pattern(), lk.negated());
            }
            case Ast.InListExpr in -> {
                BoundExpr e = bindExpr(in.expr(), scope, ignored, allowAgg);
                List<BoundExpr> vals = new ArrayList<>();
                for (Ast.Expr v : in.values()) {
                    vals.add(coerceDateConst(bindExpr(v, scope, ignored, allowAgg), e.type()));
                }
                yield new BoundExpr.InList(e, vals, in.negated());
            }
            case Ast.IsNullExpr isn -> new BoundExpr.IsNull(bindExpr(isn.expr(), scope, ignored, allowAgg), isn.negated());
            case Ast.ExtractExpr ex -> new BoundExpr.Extract(ex.field(), bindExpr(ex.expr(), scope, ignored, allowAgg));
            case Ast.CastExpr ce -> new BoundExpr.Cast(bindExpr(ce.expr(), scope, ignored, allowAgg), ce.targetType());
            case Ast.CoalesceExpr co -> {
                List<BoundExpr> args = co.args().stream().map(a -> bindExpr(a, scope, ignored, allowAgg)).toList();
                DataType t = inferCommonType(args, null);
                yield new BoundExpr.Coalesce(args, t);
            }
            case Ast.CaseExpr ce -> {
                List<BoundExpr.CaseBranch> branches = new ArrayList<>();
                List<BoundExpr> results = new ArrayList<>();
                for (Ast.CaseWhen cw : ce.branches()) {
                    BoundExpr cond = bindExpr(cw.condition(), scope, ignored, allowAgg);
                    BoundExpr res = bindExpr(cw.result(), scope, ignored, allowAgg);
                    results.add(res);
                    branches.add(new BoundExpr.CaseBranch(cond, res));
                }
                BoundExpr el = ce.elseExpr() != null ? bindExpr(ce.elseExpr(), scope, ignored, allowAgg) : null;
                DataType resType = inferCommonType(results, el);
                yield new BoundExpr.Case(branches, el, resType);
            }
            default -> throw new IllegalArgumentException("Unsupported expression in Binder: " + expr);
        };
    }

    private DataType inferCommonType(List<BoundExpr> exprs, BoundExpr extra) {
        DataType res = null;
        for (BoundExpr e : exprs) {
            if (e instanceof BoundExpr.Const c && c.isNull()) continue;
            res = res == null ? e.type() : mergeType(res, e.type());
        }
        if (extra != null && !(extra instanceof BoundExpr.Const c && c.isNull())) {
            res = res == null ? extra.type() : mergeType(res, extra.type());
        }
        return res != null ? res : DataType.DOUBLE;
    }

    private DataType mergeType(DataType a, DataType b) {
        if (a == b) return a;
        if (a.isNumeric() && b.isNumeric()) return DataType.commonNumericType(a, b);
        return a;
    }

    private BoundExpr coerceDateConst(BoundExpr candidate, DataType targetType) {
        if (targetType == DataType.DATE && candidate instanceof BoundExpr.Const c && !c.isNull() && c.type() == DataType.VARCHAR) {
            return BoundExpr.Const.ofDate(DateUtil.parseDate(c.asString()));
        }
        return candidate;
    }

    private BoundExpr makeBinary(String op, BoundExpr l, BoundExpr r) {
        return switch (op) {
            case "AND", "OR" -> new BoundExpr.Binary(op, l, r, DataType.BOOLEAN);
            case "=", "<>", "<", "<=", ">", ">=" -> {
                l = coerceDateConst(l, r.type());
                r = coerceDateConst(r, l.type());
                // Promote numeric constants if needed for exact comparisons
                if (l.type().isNumeric() && r.type().isNumeric() && l.type() != r.type()) {
                    DataType common = DataType.commonNumericType(l.type(), r.type());
                    l = castIfConst(l, common);
                    r = castIfConst(r, common);
                }
                yield new BoundExpr.Binary(op, l, r, DataType.BOOLEAN);
            }
            case "+", "-", "*", "/" -> {
                if (l.type() == DataType.VARCHAR || r.type() == DataType.VARCHAR) {
                    throw new IllegalArgumentException("Cannot apply " + op + " to VARCHAR");
                }
                DataType outType = DataType.commonNumericType(l.type(), r.type());
                if (op.equals("/") && outType != DataType.DOUBLE) {
                    outType = DataType.DOUBLE;
                }
                l = castIfConst(l, outType);
                r = castIfConst(r, outType);
                yield new BoundExpr.Binary(op, l, r, outType);
            }
            default -> throw new IllegalArgumentException("Unknown binary op: " + op);
        };
    }

    private BoundExpr castIfConst(BoundExpr e, DataType target) {
        if (e.type() == target) return e;
        if (e instanceof BoundExpr.Const c && !c.isNull() && c.type().isNumeric() && target.isNumeric()) {
            return switch (target) {
                case DOUBLE -> BoundExpr.Const.ofDouble(c.asDouble());
                case BIGINT -> BoundExpr.Const.ofLong(c.asLong());
                case INTEGER -> BoundExpr.Const.ofInt(c.asInt());
                default -> e;
            };
        }
        return new BoundExpr.Cast(e, target);
    }

    private boolean isAggFunc(String name) {
        return switch (name) {
            case "SUM", "AVG", "COUNT", "MIN", "MAX" -> true;
            default -> false;
        };
    }

    private boolean containsAgg(Ast.Expr expr) {
        return switch (expr) {
            case Ast.FuncCall fc -> isAggFunc(fc.name()) || fc.args().stream().anyMatch(this::containsAgg);
            case Ast.UnaryExpr u -> containsAgg(u.operand());
            case Ast.BinaryExpr b -> containsAgg(b.left()) || containsAgg(b.right());
            case Ast.BetweenExpr bt -> containsAgg(bt.expr()) || containsAgg(bt.low()) || containsAgg(bt.high());
            case Ast.CastExpr ce -> containsAgg(ce.expr());
            case Ast.ExtractExpr ex -> containsAgg(ex.expr());
            case Ast.CaseExpr ce -> ce.branches().stream().anyMatch(b -> containsAgg(b.condition()) || containsAgg(b.result()))
                    || (ce.elseExpr() != null && containsAgg(ce.elseExpr()));
            case Ast.CoalesceExpr co -> co.args().stream().anyMatch(this::containsAgg);
            case Ast.IsNullExpr isn -> containsAgg(isn.expr());
            case Ast.InListExpr in -> containsAgg(in.expr()) || in.values().stream().anyMatch(this::containsAgg);
            case Ast.LikeExpr lk -> containsAgg(lk.expr());
            default -> false;
        };
    }

    private String deriveOutputName(Ast.SelectItem item, int idx) {
        if (item.alias() != null) return item.alias();
        if (item.expr() instanceof Ast.ColRef cr) return cr.column();
        if (item.expr() instanceof Ast.FuncCall fc) return fc.name().toLowerCase(Locale.ROOT) + "_" + idx;
        return "col_" + idx;
    }

    private static String[] concat(String[] a, String[] b) {
        String[] out = new String[a.length + b.length];
        System.arraycopy(a, 0, out, 0, a.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    private static DataType[] concat(DataType[] a, DataType[] b) {
        DataType[] out = new DataType[a.length + b.length];
        System.arraycopy(a, 0, out, 0, a.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }
}
