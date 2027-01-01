package com.duckdbj.plan;

import com.duckdbj.types.DataType;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Cost-based optimizer applying:
 *  1. Constant folding
 *  2. Conjunctive predicate splitting & pushdown to Scan (and through derived tables)
 *  3. Equivalence class propagation (transitive equalities — critical for TPC-H Q5!)
 *  4. Cardinality-driven connected join ordering (smaller side always on Build!)
 *  5. Projection pruning (strips unused columns from Scans and intermediate joins)
 *  6. Limit(Sort) -> TopN rewrite
 */
public final class Optimizer {
    private Optimizer() {}

    public static LogicalPlan optimize(LogicalPlan plan) {
        LogicalPlan p = rewriteTopN(plan);
        p = pushDownAndReorderJoins(p);
        p = pruneProjections(p, null);
        return p;
    }

    private static LogicalPlan rewriteTopN(LogicalPlan plan) {
        return switch (plan) {
            case LogicalPlan.Limit lim -> {
                LogicalPlan child = rewriteTopN(lim.input());
                if (child instanceof LogicalPlan.Sort sort) {
                    yield new LogicalPlan.TopN(sort.input(), sort.keys(), lim.limit(), lim.offset());
                }
                yield new LogicalPlan.Limit(child, lim.limit(), lim.offset());
            }
            case LogicalPlan.Sort s -> new LogicalPlan.Sort(rewriteTopN(s.input()), s.keys());
            case LogicalPlan.Filter f -> new LogicalPlan.Filter(rewriteTopN(f.input()), f.predicate(), f.estimatedRows());
            case LogicalPlan.Project p -> new LogicalPlan.Project(rewriteTopN(p.input()), p.exprs(), p.outputNames(), p.outputTypes(), p.estimatedRows());
            case LogicalPlan.Aggregate a -> new LogicalPlan.Aggregate(rewriteTopN(a.input()), a.groupKeyCols(), a.aggs(), a.outputNames(), a.outputTypes(), a.estimatedRows());
            case LogicalPlan.HashJoin j -> new LogicalPlan.HashJoin(rewriteTopN(j.build()), rewriteTopN(j.probe()),
                    j.buildKeyCols(), j.probeKeyCols(), j.residualFilter(), j.outputNames(), j.outputTypes(), j.estimatedRows());
            case LogicalPlan.TopN t -> new LogicalPlan.TopN(rewriteTopN(t.input()), t.keys(), t.limit(), t.offset());
            case LogicalPlan.Scan s -> s;
            case LogicalPlan.SingleRow sr -> sr;
        };
    }

    // =========================================================================
    // Predicate splitting, equivalence classes, pushdown, and join reordering
    // =========================================================================

    private static final class JoinInput {
        LogicalPlan plan;
        int baseCol;      // starting offset in flattened schema
        int colCount;
        List<BoundExpr> localFilters = new ArrayList<>(); // column indices relative to plan's output
        double estRows;
        double baseRows;

        JoinInput(LogicalPlan plan, int baseCol) {
            this.plan = plan;
            this.baseCol = baseCol;
            this.colCount = plan.outputTypes().length;
            this.estRows = plan.estimatedRows();
            this.baseRows = (plan instanceof LogicalPlan.Scan s)
                    ? Math.max(1.0, s.table().rowCount())
                    : Math.max(1.0, plan.estimatedRows());
        }
    }

    private static LogicalPlan pushDownAndReorderJoins(LogicalPlan plan) {
        return switch (plan) {
            case LogicalPlan.SingleRow sr -> sr;
            case LogicalPlan.Scan s -> s;
            case LogicalPlan.Sort s -> new LogicalPlan.Sort(pushDownAndReorderJoins(s.input()), s.keys());
            case LogicalPlan.TopN t -> new LogicalPlan.TopN(pushDownAndReorderJoins(t.input()), t.keys(), t.limit(), t.offset());
            case LogicalPlan.Limit l -> new LogicalPlan.Limit(pushDownAndReorderJoins(l.input()), l.limit(), l.offset());
            case LogicalPlan.Aggregate a -> {
                LogicalPlan optChild = pushDownAndReorderJoins(a.input());
                double childRows = Math.max(1.0, optChild.estimatedRows());
                double estGroups = a.groupKeyCols().length == 0
                        ? 1.0
                        : Math.min(childRows, Math.max(10.0, childRows * 0.1));
                yield new LogicalPlan.Aggregate(optChild, a.groupKeyCols(), a.aggs(), a.outputNames(), a.outputTypes(), estGroups);
            }
            case LogicalPlan.Project p -> {
                LogicalPlan optChild = pushDownAndReorderJoins(p.input());
                yield new LogicalPlan.Project(optChild, p.exprs(), p.outputNames(), p.outputTypes(), optChild.estimatedRows());
            }
            case LogicalPlan.Filter f -> {
                // Collect contiguous Filter/HashJoin block and optimize as a multi-join graph
                List<BoundExpr> conjuncts = new ArrayList<>();
                splitConjuncts(foldConstants(f.predicate()), conjuncts);
                LogicalPlan cur = f.input();
                while (cur instanceof LogicalPlan.Filter f2) {
                    splitConjuncts(foldConstants(f2.predicate()), conjuncts);
                    cur = f2.input();
                }
                yield optimizeJoinBlock(cur, conjuncts);
            }
            case LogicalPlan.HashJoin j -> optimizeJoinBlock(j, new ArrayList<>());
        };
    }

    private static LogicalPlan optimizeJoinBlock(LogicalPlan root, List<BoundExpr> topConjuncts) {
        List<JoinInput> inputs = new ArrayList<>();
        List<BoundExpr> allPreds = new ArrayList<>(topConjuncts);
        flattenJoinTree(root, inputs, allPreds);

        // Optimize each leaf input recursively first
        for (JoinInput ji : inputs) {
            ji.plan = pushDownAndReorderJoins(ji.plan);
        }

        // Single-input fast path: just push predicates directly into Scan / Filter
        if (inputs.size() == 1) {
            JoinInput ji = inputs.get(0);
            LogicalPlan p = applyLocalFilters(ji.plan, allPreds);
            return p;
        }

        // Build global column -> JoinInput index mapping
        int totalCols = 0;
        for (JoinInput ji : inputs) {
            ji.baseCol = totalCols;
            totalCols += ji.colCount;
        }
        int[] colToInput = new int[totalCols];
        int[] colToLocal = new int[totalCols];
        for (int i = 0; i < inputs.size(); i++) {
            JoinInput ji = inputs.get(i);
            for (int c = 0; c < ji.colCount; c++) {
                colToInput[ji.baseCol + c] = i;
                colToLocal[ji.baseCol + c] = c;
            }
        }

        // Equivalence classes via Union-Find for column = column equalities
        int[] uf = new int[totalCols];
        for (int i = 0; i < totalCols; i++) uf[i] = i;

        List<BoundExpr> crossPreds = new ArrayList<>();
        BitSet bs = new BitSet();

        for (BoundExpr pred : allPreds) {
            bs.clear();
            pred.collectColumns(bs);
            if (bs.isEmpty()) {
                crossPreds.add(pred);
                continue;
            }
            int firstInput = colToInput[bs.nextSetBit(0)];
            boolean singleInput = true;
            for (int c = bs.nextSetBit(0); c >= 0; c = bs.nextSetBit(c + 1)) {
                if (colToInput[c] != firstInput) {
                    singleInput = false;
                    break;
                }
            }
            if (singleInput) {
                JoinInput ji = inputs.get(firstInput);
                int[] remap = new int[totalCols];
                Arrays.fill(remap, -1);
                for (int c = 0; c < ji.colCount; c++) remap[ji.baseCol + c] = c;
                ji.localFilters.add(pred.remap(remap));
            } else {
                crossPreds.add(pred);
                if (pred instanceof BoundExpr.Binary b && b.op().equals("=")
                        && b.left() instanceof BoundExpr.ColRef lc && b.right() instanceof BoundExpr.ColRef rc) {
                    union(uf, lc.index(), rc.index());
                }
            }
        }

        // Propagate transitive column equalities across equivalence classes (e.g., Q5 c_nationkey = n_nationkey)
        Map<Integer, List<Integer>> equivClasses = new HashMap<>();
        for (int c = 0; c < totalCols; c++) {
            int r = find(uf, c);
            equivClasses.computeIfAbsent(r, k -> new ArrayList<>()).add(c);
        }
        Set<Long> existingPairs = new HashSet<>();
        for (BoundExpr pred : crossPreds) {
            if (pred instanceof BoundExpr.Binary b && b.op().equals("=")
                    && b.left() instanceof BoundExpr.ColRef lc && b.right() instanceof BoundExpr.ColRef rc) {
                long a = Math.min(lc.index(), rc.index());
                long z = Math.max(lc.index(), rc.index());
                existingPairs.add((a << 32) | z);
            }
        }
        for (List<Integer> members : equivClasses.values()) {
            if (members.size() < 3) continue;
            for (int i = 0; i < members.size(); i++) {
                for (int j = i + 1; j < members.size(); j++) {
                    int ca = members.get(i);
                    int cb = members.get(j);
                    if (colToInput[ca] == colToInput[cb]) continue;
                    long key = (((long) Math.min(ca, cb)) << 32) | Math.max(ca, cb);
                    if (existingPairs.add(key)) {
                        String na = inputs.get(colToInput[ca]).plan.outputNames()[colToLocal[ca]];
                        String nb = inputs.get(colToInput[cb]).plan.outputNames()[colToLocal[cb]];
                        DataType ta = inputs.get(colToInput[ca]).plan.outputTypes()[colToLocal[ca]];
                        DataType tb = inputs.get(colToInput[cb]).plan.outputTypes()[colToLocal[cb]];
                        crossPreds.add(new BoundExpr.Binary("=",
                                new BoundExpr.ColRef(ca, na, ta),
                                new BoundExpr.ColRef(cb, nb, tb),
                                DataType.BOOLEAN));
                    }
                }
            }
        }

        // Derive sound single-input implied filters from cross-table OR predicates (e.g., TPC-H Q7)
        deriveImpliedSingleInputOrFilters(crossPreds, inputs, colToInput, totalCols);

        // Push local filters into each JoinInput and update estimated row counts
        for (JoinInput ji : inputs) {
            if (!ji.localFilters.isEmpty()) {
                ji.plan = applyLocalFilters(ji.plan, ji.localFilters);
                ji.estRows = ji.plan.estimatedRows();
            }
        }

        // Precompute approximate key NDV per input column from underlying Scan ZoneMaps
        double[] colNdv = new double[totalCols];
        for (JoinInput ji : inputs) {
            for (int c = 0; c < ji.colCount; c++) {
                colNdv[ji.baseCol + c] = estimateColNdv(ji.plan, c, ji.estRows);
            }
        }

        int n = inputs.size();
        // Map each equivalence class root -> compact id 0..numEq-1
        Map<Integer, Integer> rootToEq = new HashMap<>();
        int[] colToEq = new int[totalCols];
        for (int c = 0; c < totalCols; c++) {
            int r = find(uf, c);
            colToEq[c] = rootToEq.computeIfAbsent(r, k -> rootToEq.size());
        }
        int numEq = rootToEq.size();

        // Cap each equivalence class's maximum domain NDV by the smallest unfiltered base table in that class
        // (e.g., YYYYMMDD date keys span 61k integers on a fact table, but the date dimension has only 2,557 rows!)
        double[] eqDomainNdv = new double[numEq];
        Arrays.fill(eqDomainNdv, Double.POSITIVE_INFINITY);
        for (JoinInput ji : inputs) {
            for (int c = 0; c < ji.colCount; c++) {
                int g = ji.baseCol + c;
                int eq = colToEq[g];
                double unfiltNdv = estimateColNdv(ji.plan, c, ji.baseRows);
                eqDomainNdv[eq] = Math.min(eqDomainNdv[eq], Math.min(ji.baseRows, unfiltNdv));
            }
        }
        for (int g = 0; g < totalCols; g++) {
            double dom = eqDomainNdv[colToEq[g]];
            if (dom < colNdv[g]) {
                colNdv[g] = dom;
            }
        }

        // Build optimal join tree via subset-DP (exact for n <= 10) or greedy fallback
        JoinBuildState finalState;
        if (n <= 10) {
            finalState = solveJoinDP(inputs, crossPreds, colNdv, colToEq, numEq, totalCols, uf);
        } else {
            finalState = solveJoinGreedy(inputs, crossPreds, colNdv, colToEq, numEq, totalCols, uf);
        }

        LogicalPlan currentPlan = finalState.plan;
        int[] globalToCur = finalState.globalToCur;

        // Check if original global order differs from reordered output order; if so, insert a Project to restore original column order!
        boolean needsReorder = false;
        for (int g = 0; g < totalCols; g++) {
            if (globalToCur[g] != g) {
                needsReorder = true;
                break;
            }
        }
        if (needsReorder) {
            List<BoundExpr> exprs = new ArrayList<>(totalCols);
            String[] names = new String[totalCols];
            DataType[] types = new DataType[totalCols];
            String[] curNames = currentPlan.outputNames();
            DataType[] curTypes = currentPlan.outputTypes();
            for (int g = 0; g < totalCols; g++) {
                int src = globalToCur[g];
                exprs.add(new BoundExpr.ColRef(src, curNames[src], curTypes[src]));
                names[g] = curNames[src];
                types[g] = curTypes[src];
            }
            currentPlan = new LogicalPlan.Project(currentPlan, exprs, names, types, currentPlan.estimatedRows());
        }
        return currentPlan;
    }

    private record JoinBuildState(LogicalPlan plan, int[] globalToCur) {}

    private static final class DpEntry {
        double cost;
        double estRows;
        int leftMask;
        int rightMask;
        double[] eqNdv; // effective NDV per equivalence class in this subset

        DpEntry(double cost, double estRows, int leftMask, int rightMask, double[] eqNdv) {
            this.cost = cost;
            this.estRows = estRows;
            this.leftMask = leftMask;
            this.rightMask = rightMask;
            this.eqNdv = eqNdv;
        }
    }

    private static double estimateJoinCardinality(double r1, double r2, double[] ndv1, double[] ndv2,
                                                  int s1, int s2, List<int[]> eqEdges, int[] colToEq, int numEq) {
        // Deduplicate connecting equality predicates by equivalence class root
        boolean[] seenEq = new boolean[numEq];
        int eqCount = 0;
        double denom = 1.0;
        for (int[] edge : eqEdges) {
            int eq = edge[2];
            if (seenEq[eq]) continue;
            int in1 = edge[0];
            int in2 = edge[1];
            boolean c1 = ((s1 & (1 << in1)) != 0 && (s2 & (1 << in2)) != 0)
                    || ((s1 & (1 << in2)) != 0 && (s2 & (1 << in1)) != 0);
            if (!c1) continue;
            seenEq[eq] = true;
            double lNdv = Math.max(1.0, Math.min(r1, ndv1[eq]));
            double rNdv = Math.max(1.0, Math.min(r2, ndv2[eq]));
            double factor = Math.max(lNdv, rNdv);
            eqCount++;
            if (eqCount == 1) {
                denom *= factor;
            } else {
                // Correlated secondary join key: attenuate so we don't underestimate composite FK joins
                denom *= Math.min(factor, Math.pow(factor, 0.5));
            }
        }
        if (eqCount == 0) {
            return r1 * r2; // cross join penalty
        }
        return Math.max(1.0, (r1 * r2) / denom);
    }

    private static JoinBuildState solveJoinDP(List<JoinInput> inputs, List<BoundExpr> crossPreds,
                                              double[] colNdv, int[] colToEq, int numEq, int totalCols, int[] uf) {
        int n = inputs.size();
        int[] colToInput = new int[totalCols];
        for (int i = 0; i < n; i++) {
            JoinInput ji = inputs.get(i);
            for (int c = 0; c < ji.colCount; c++) {
                colToInput[ji.baseCol + c] = i;
            }
        }

        // Pre-extract equality edges as {inputA, inputB, eqClassId}
        List<int[]> eqEdges = new ArrayList<>();
        for (BoundExpr pred : crossPreds) {
            if (pred instanceof BoundExpr.Binary b && b.op().equals("=")
                    && b.left() instanceof BoundExpr.ColRef lc && b.right() instanceof BoundExpr.ColRef rc) {
                int ia = colToInput[lc.index()];
                int ib = colToInput[rc.index()];
                if (ia != ib) {
                    eqEdges.add(new int[]{ia, ib, colToEq[lc.index()]});
                }
            }
        }

        int fullMask = (1 << n) - 1;
        DpEntry[] dp = new DpEntry[1 << n];

        // Base cases: single relations
        for (int i = 0; i < n; i++) {
            JoinInput ji = inputs.get(i);
            double[] eqNdv = new double[numEq];
            Arrays.fill(eqNdv, Double.POSITIVE_INFINITY);
            for (int c = 0; c < ji.colCount; c++) {
                int g = ji.baseCol + c;
                int eq = colToEq[g];
                eqNdv[eq] = Math.min(eqNdv[eq], Math.min(ji.estRows, colNdv[g]));
            }
            for (int e = 0; e < numEq; e++) {
                if (eqNdv[e] == Double.POSITIVE_INFINITY) eqNdv[e] = 0.0;
            }
            dp[1 << i] = new DpEntry(0.0, Math.max(1.0, ji.estRows), -1, -1, eqNdv);
        }

        // Fill DP table bottom-up by subset size
        for (int mask = 1; mask <= fullMask; mask++) {
            if (Integer.bitCount(mask) < 2) continue;
            DpEntry best = null;
            // Iterate proper non-empty submasks
            for (int s1 = (mask - 1) & mask; s1 > 0; s1 = (s1 - 1) & mask) {
                int s2 = mask ^ s1;
                if (s1 > s2) continue; // symmetric pair
                DpEntry e1 = dp[s1];
                DpEntry e2 = dp[s2];
                if (e1 == null || e2 == null) continue;

                // Ensure connected join (prefer connected over cross join via massive penalty)
                boolean connected = false;
                for (int[] edge : eqEdges) {
                    if (((s1 & (1 << edge[0])) != 0 && (s2 & (1 << edge[1])) != 0)
                            || ((s1 & (1 << edge[1])) != 0 && (s2 & (1 << edge[0])) != 0)) {
                        connected = true;
                        break;
                    }
                }

                double outRows = estimateJoinCardinality(e1.estRows, e2.estRows, e1.eqNdv, e2.eqNdv, s1, s2, eqEdges, colToEq, numEq);
                double minR = Math.min(e1.estRows, e2.estRows);
                double maxR = Math.max(e1.estRows, e2.estRows);
                // Cost model: hash table build (2x) + probe (1x) + output materialization (1x)
                double joinCost = 2.0 * minR + 1.0 * maxR + outRows;
                if (!connected) {
                    joinCost += 1e18; // strictly avoid cross joins if connected plan exists
                }
                double totalCost = e1.cost + e2.cost + joinCost;

                if (best == null || totalCost < best.cost) {
                    int buildMask = e1.estRows <= e2.estRows ? s1 : s2;
                    int probeMask = e1.estRows <= e2.estRows ? s2 : s1;
                    double[] mergedNdv = new double[numEq];
                    for (int e = 0; e < numEq; e++) {
                        double n1 = e1.eqNdv[e];
                        double n2 = e2.eqNdv[e];
                        double m;
                        if (n1 > 0 && n2 > 0) m = Math.min(n1, n2);
                        else m = Math.max(n1, n2);
                        mergedNdv[e] = Math.min(m, outRows);
                    }
                    best = new DpEntry(totalCost, outRows, buildMask, probeMask, mergedNdv);
                }
            }
            dp[mask] = best;
        }

        Set<BoundExpr> usedPreds = new HashSet<>();
        return materializeDpTree(fullMask, dp, inputs, crossPreds, usedPreds, totalCols, uf);
    }

    private static JoinBuildState materializeDpTree(int mask, DpEntry[] dp, List<JoinInput> inputs,
                                                    List<BoundExpr> crossPreds, Set<BoundExpr> usedPreds,
                                                    int totalCols, int[] uf) {
        if (Integer.bitCount(mask) == 1) {
            int idx = Integer.numberOfTrailingZeros(mask);
            JoinInput ji = inputs.get(idx);
            int[] g2c = new int[totalCols];
            Arrays.fill(g2c, -1);
            for (int c = 0; c < ji.colCount; c++) {
                g2c[ji.baseCol + c] = c;
            }
            return new JoinBuildState(ji.plan, g2c);
        }

        DpEntry entry = dp[mask];
        JoinBuildState build = materializeDpTree(entry.leftMask, dp, inputs, crossPreds, usedPreds, totalCols, uf);
        JoinBuildState probe = materializeDpTree(entry.rightMask, dp, inputs, crossPreds, usedPreds, totalCols, uf);
        return combineJoinStates(build, probe, crossPreds, usedPreds, totalCols, uf, entry.estRows);
    }

    private static JoinBuildState combineJoinStates(JoinBuildState build, JoinBuildState probe,
                                                    List<BoundExpr> crossPreds, Set<BoundExpr> usedPreds,
                                                    int totalCols, int[] uf, double estRows) {
        List<Integer> bKeys = new ArrayList<>();
        List<Integer> pKeys = new ArrayList<>();
        Set<Long> usedEquivKeyPairs = new HashSet<>();

        for (BoundExpr pred : crossPreds) {
            if (usedPreds.contains(pred)) continue;
            if (!(pred instanceof BoundExpr.Binary b) || !b.op().equals("=")) continue;
            if (!(b.left() instanceof BoundExpr.ColRef lc) || !(b.right() instanceof BoundExpr.ColRef rc)) continue;
            int li = lc.index(), ri = rc.index();
            boolean lInB = build.globalToCur[li] >= 0;
            boolean rInP = probe.globalToCur[ri] >= 0;
            boolean lInP = probe.globalToCur[li] >= 0;
            boolean rInB = build.globalToCur[ri] >= 0;
            if ((lInB && rInP) || (rInB && lInP)) {
                int bg = lInB ? li : ri;
                int pg = lInB ? ri : li;
                int bk = build.globalToCur[bg];
                int pk = probe.globalToCur[pg];
                // One join key per equivalence class between build and probe
                // (collapses Q5's redundant nationkey equalities and Q9's redundant partkey/suppkey equalities!)
                long eqClassKey = find(uf, bg);
                if (usedEquivKeyPairs.add(eqClassKey)) {
                    bKeys.add(bk);
                    pKeys.add(pk);
                }
                usedPreds.add(pred);
            }
        }

        int bColCount = build.plan.outputTypes().length;
        int[] combinedG2C = new int[totalCols];
        Arrays.fill(combinedG2C, -1);
        for (int g = 0; g < totalCols; g++) {
            if (build.globalToCur[g] >= 0) combinedG2C[g] = build.globalToCur[g];
            else if (probe.globalToCur[g] >= 0) combinedG2C[g] = bColCount + probe.globalToCur[g];
        }

        List<BoundExpr> residualList = new ArrayList<>();
        BitSet bs = new BitSet();
        for (BoundExpr pred : crossPreds) {
            if (usedPreds.contains(pred)) continue;
            bs.clear();
            pred.collectColumns(bs);
            boolean covered = true;
            for (int c = bs.nextSetBit(0); c >= 0; c = bs.nextSetBit(c + 1)) {
                if (combinedG2C[c] < 0) {
                    covered = false;
                    break;
                }
            }
            if (covered) {
                residualList.add(pred.remap(combinedG2C));
                usedPreds.add(pred);
            }
        }

        BoundExpr residual = null;
        for (BoundExpr r : residualList) {
            residual = residual == null ? r : new BoundExpr.Binary("AND", residual, r, DataType.BOOLEAN);
        }
        if (residual != null) {
            estRows = Math.max(1.0, estRows * 0.3);
        }

        String[] outNames = concat(build.plan.outputNames(), probe.plan.outputNames());
        DataType[] outTypes = concat(build.plan.outputTypes(), probe.plan.outputTypes());
        LogicalPlan join = new LogicalPlan.HashJoin(
                build.plan, probe.plan,
                bKeys.stream().mapToInt(Integer::intValue).toArray(),
                pKeys.stream().mapToInt(Integer::intValue).toArray(),
                residual, outNames, outTypes, estRows);
        return new JoinBuildState(join, combinedG2C);
    }

    private static JoinBuildState solveJoinGreedy(List<JoinInput> inputs, List<BoundExpr> crossPreds,
                                                  double[] colNdv, int[] colToEq, int numEq, int totalCols, int[] uf) {
        int n = inputs.size();
        boolean[] used = new boolean[n];
        int first = 0;
        for (int i = 1; i < n; i++) {
            if (inputs.get(i).estRows < inputs.get(first).estRows) first = i;
        }
        used[first] = true;
        int[] g2c = new int[totalCols];
        Arrays.fill(g2c, -1);
        JoinInput f = inputs.get(first);
        for (int c = 0; c < f.colCount; c++) g2c[f.baseCol + c] = c;
        JoinBuildState cur = new JoinBuildState(f.plan, g2c);
        Set<BoundExpr> usedPreds = new HashSet<>();

        for (int step = 1; step < n; step++) {
            int best = -1;
            double bestRows = Double.POSITIVE_INFINITY;
            for (int i = 0; i < n; i++) {
                if (used[i]) continue;
                JoinInput cand = inputs.get(i);
                boolean conn = false;
                for (BoundExpr pred : crossPreds) {
                    if (!usedPreds.contains(pred) && isEqBetweenCurAndInput(pred, cur.globalToCur, cand.baseCol, cand.colCount)) {
                        conn = true;
                        break;
                    }
                }
                if (conn && cand.estRows < bestRows) {
                    bestRows = cand.estRows;
                    best = i;
                }
            }
            if (best == -1) {
                for (int i = 0; i < n; i++) {
                    if (!used[i] && inputs.get(i).estRows < bestRows) {
                        bestRows = inputs.get(i).estRows;
                        best = i;
                    }
                }
            }
            used[best] = true;
            JoinInput next = inputs.get(best);
            int[] ng2c = new int[totalCols];
            Arrays.fill(ng2c, -1);
            for (int c = 0; c < next.colCount; c++) ng2c[next.baseCol + c] = c;
            JoinBuildState nextState = new JoinBuildState(next.plan, ng2c);
            double est = estimateJoinRows(cur.plan.estimatedRows(), next.estRows, 1);
            if (cur.plan.estimatedRows() <= next.estRows) {
                cur = combineJoinStates(cur, nextState, crossPreds, usedPreds, totalCols, uf, est);
            } else {
                cur = combineJoinStates(nextState, cur, crossPreds, usedPreds, totalCols, uf, est);
            }
        }
        return cur;
    }

    private static double estimateColNdv(LogicalPlan plan, int colIdx, double estRows) {
        if (plan instanceof LogicalPlan.Scan s) {
            int schemaCol = s.projectedCols()[colIdx];
            DataType type = s.table().schema.type(schemaCol);
            if (type == DataType.INTEGER || type == DataType.DATE) {
                int min = Integer.MAX_VALUE;
                int max = Integer.MIN_VALUE;
                for (com.duckdbj.storage.RowGroup rg : s.table().rowGroups()) {
                    com.duckdbj.storage.ZoneMap zm = rg.zoneMaps[schemaCol];
                    if (zm.validCount > 0) {
                        if (zm.minInt < min) min = zm.minInt;
                        if (zm.maxInt > max) max = zm.maxInt;
                    }
                }
                if (min <= max) {
                    double domain = (double) max - (double) min + 1.0;
                    return Math.max(1.0, Math.min(estRows, domain));
                }
            }
        }
        return Math.max(1.0, estRows);
    }

    private static double estimateJoinRows(double buildRows, double probeRows, int numKeys) {
        if (numKeys == 0) return buildRows * probeRows;
        // Heuristic: PK-FK join yields ~max(build, probe) modulated by build selectivity
        double base = Math.max(buildRows, probeRows);
        if (buildRows < 10) return Math.max(1.0, probeRows * 0.25);
        if (buildRows < probeRows * 0.1) return Math.max(1.0, probeRows * 0.2);
        return Math.max(1.0, base * (numKeys >= 2 ? 0.5 : 0.8));
    }

    private static boolean isEqBetweenCurAndInput(BoundExpr pred, int[] globalToCur, int inputBase, int inputCount) {
        if (!(pred instanceof BoundExpr.Binary b) || !b.op().equals("=")) return false;
        if (!(b.left() instanceof BoundExpr.ColRef lc) || !(b.right() instanceof BoundExpr.ColRef rc)) return false;
        int li = lc.index();
        int ri = rc.index();
        boolean lInCur = globalToCur[li] >= 0;
        boolean rInCur = globalToCur[ri] >= 0;
        boolean lInNext = li >= inputBase && li < inputBase + inputCount;
        boolean rInNext = ri >= inputBase && ri < inputBase + inputCount;
        return (lInCur && rInNext) || (rInCur && lInNext);
    }

    private static void flattenJoinTree(LogicalPlan node, List<JoinInput> inputs, List<BoundExpr> preds) {
        if (node instanceof LogicalPlan.HashJoin j && j.buildKeyCols().length == 0 && j.probeKeyCols().length == 0) {
            flattenJoinTree(j.build(), inputs, preds);
            flattenJoinTree(j.probe(), inputs, preds);
            if (j.residualFilter() != null) {
                splitConjuncts(foldConstants(j.residualFilter()), preds);
            }
        } else {
            inputs.add(new JoinInput(node, 0));
        }
    }

    private static LogicalPlan applyLocalFilters(LogicalPlan plan, List<BoundExpr> filters) {
        if (filters.isEmpty()) return plan;
        double sel = 1.0;
        if (plan instanceof LogicalPlan.Scan s) {
            sel = estimateScanFilterSelectivity(s, filters);
        } else {
            for (BoundExpr f : filters) {
                sel *= estimateSelectivity(f);
            }
        }
        double estRows = Math.max(1.0, plan.estimatedRows() * sel);
        if (plan instanceof LogicalPlan.Scan s) {
            List<BoundExpr> combined = new ArrayList<>(s.filters());
            combined.addAll(filters);
            return new LogicalPlan.Scan(s.table(), s.alias(), s.projectedCols(), combined,
                    s.outputNames(), s.outputTypes(), estRows);
        }
        // Push down through Project if it's a pure renaming / column-passing project (e.g., derived table)
        if (plan instanceof LogicalPlan.Project p) {
            boolean allSimpleColRefs = true;
            int[] map = new int[p.exprs().size()];
            for (int i = 0; i < p.exprs().size(); i++) {
                if (p.exprs().get(i) instanceof BoundExpr.ColRef cr) {
                    map[i] = cr.index();
                } else {
                    allSimpleColRefs = false;
                    break;
                }
            }
            if (allSimpleColRefs) {
                List<BoundExpr> remapped = new ArrayList<>(filters.size());
                for (BoundExpr f : filters) remapped.add(f.remap(map));
                LogicalPlan pushed = applyLocalFilters(p.input(), remapped);
                return new LogicalPlan.Project(pushed, p.exprs(), p.outputNames(), p.outputTypes(), pushed.estimatedRows());
            }
        }
        BoundExpr conj = null;
        for (BoundExpr f : filters) {
            conj = conj == null ? f : new BoundExpr.Binary("AND", conj, f, DataType.BOOLEAN);
        }
        return new LogicalPlan.Filter(plan, conj, estRows);
    }

    private static double estimateScanFilterSelectivity(LogicalPlan.Scan s, List<BoundExpr> filters) {
        int colCount = s.projectedCols().length;
        int[] colLo = new int[colCount];
        int[] colHi = new int[colCount];
        boolean[] hasBounds = new boolean[colCount];
        Arrays.fill(colLo, Integer.MIN_VALUE);
        Arrays.fill(colHi, Integer.MAX_VALUE);

        double sel = 1.0;
        for (BoundExpr f : filters) {
            if (f instanceof BoundExpr.Binary b && b.left() instanceof BoundExpr.ColRef cr
                    && b.right() instanceof BoundExpr.Const cv && !cv.isNull()
                    && (cr.type() == DataType.INTEGER || cr.type() == DataType.DATE)) {
                String op = b.op();
                if (op.equals(">=") || op.equals(">") || op.equals("<=") || op.equals("<")) {
                    int v = cv.asInt();
                    int c = cr.index();
                    if (op.equals(">=")) colLo[c] = Math.max(colLo[c], v);
                    else if (op.equals(">") && v < Integer.MAX_VALUE) colLo[c] = Math.max(colLo[c], v + 1);
                    else if (op.equals("<=")) colHi[c] = Math.min(colHi[c], v);
                    else if (op.equals("<") && v > Integer.MIN_VALUE) colHi[c] = Math.min(colHi[c], v - 1);
                    hasBounds[c] = true;
                    continue;
                }
                if (op.equals("=")) {
                    int[] mm = scanIntMinMax(s, cr.index());
                    if (mm != null) {
                        double span = Math.max(1.0, (double) mm[1] - (double) mm[0] + 1.0);
                        sel *= Math.min(1.0, Math.max(0.001, 1.0 / span));
                        continue;
                    }
                }
            } else if (f instanceof BoundExpr.Between bt && !bt.negated()
                    && bt.expr() instanceof BoundExpr.ColRef cr
                    && bt.low() instanceof BoundExpr.Const lo && !lo.isNull()
                    && bt.high() instanceof BoundExpr.Const hi && !hi.isNull()
                    && (cr.type() == DataType.INTEGER || cr.type() == DataType.DATE)) {
                int c = cr.index();
                colLo[c] = Math.max(colLo[c], lo.asInt());
                colHi[c] = Math.min(colHi[c], hi.asInt());
                hasBounds[c] = true;
                continue;
            }
            sel *= estimateSelectivity(f);
        }
        for (int c = 0; c < colCount; c++) {
            if (!hasBounds[c]) continue;
            int[] mm = scanIntMinMax(s, c);
            if (mm == null) {
                sel *= 0.25;
                continue;
            }
            int lo = Math.max(mm[0], colLo[c]);
            int hi = Math.min(mm[1], colHi[c]);
            if (lo > hi) {
                sel *= 0.001;
            } else {
                double full = Math.max(1.0, (double) mm[1] - (double) mm[0] + 1.0);
                double kept = (double) hi - (double) lo + 1.0;
                sel *= Math.min(1.0, Math.max(0.001, kept / full));
            }
        }
        return sel;
    }

    private static int[] scanIntMinMax(LogicalPlan.Scan s, int projIdx) {
        int schemaCol = s.projectedCols()[projIdx];
        int min = Integer.MAX_VALUE;
        int max = Integer.MIN_VALUE;
        for (com.duckdbj.storage.RowGroup rg : s.table().rowGroups()) {
            com.duckdbj.storage.ZoneMap zm = rg.zoneMaps[schemaCol];
            if (zm.validCount > 0) {
                if (zm.minInt < min) min = zm.minInt;
                if (zm.maxInt > max) max = zm.maxInt;
            }
        }
        return min <= max ? new int[]{min, max} : null;
    }

    private static double estimateSelectivity(BoundExpr pred) {
        return switch (pred) {
            case BoundExpr.Binary b -> switch (b.op()) {
                case "=" -> 0.1;
                case "<", "<=", ">", ">=" -> 0.3;
                case "<>" -> 0.9;
                case "AND" -> estimateSelectivity(b.left()) * estimateSelectivity(b.right());
                case "OR" -> Math.min(1.0, estimateSelectivity(b.left()) + estimateSelectivity(b.right()));
                default -> 0.5;
            };
            case BoundExpr.Between bt -> 0.25;
            case BoundExpr.Like lk -> 0.055; // TPC-H p_name LIKE '%green%' is ~5.5%
            case BoundExpr.InList il -> Math.min(0.5, il.values().size() * 0.1);
            default -> 0.5;
        };
    }

    private static void splitConjuncts(BoundExpr expr, List<BoundExpr> out) {
        if (expr instanceof BoundExpr.Binary b && b.op().equals("AND")) {
            splitConjuncts(b.left(), out);
            splitConjuncts(b.right(), out);
            return;
        }
        if (expr instanceof BoundExpr.Binary b && b.op().equals("OR")) {
            List<BoundExpr> branches = new ArrayList<>();
            splitDisjuncts(b, branches);
            if (branches.size() >= 2) {
                List<List<BoundExpr>> branchConj = new ArrayList<>(branches.size());
                List<Set<String>> branchKeys = new ArrayList<>(branches.size());
                for (BoundExpr br : branches) {
                    List<BoundExpr> cl = new ArrayList<>();
                    splitConjuncts(br, cl);
                    branchConj.add(cl);
                    Set<String> ks = new HashSet<>();
                    for (BoundExpr c : cl) ks.add(normPredKey(c));
                    branchKeys.add(ks);
                }
                List<BoundExpr> common = new ArrayList<>();
                Set<String> commonKeys = new HashSet<>();
                for (BoundExpr c : branchConj.get(0)) {
                    String k = normPredKey(c);
                    if (commonKeys.contains(k)) continue;
                    boolean inAll = true;
                    for (int i = 1; i < branchKeys.size(); i++) {
                        if (!branchKeys.get(i).contains(k)) {
                            inAll = false;
                            break;
                        }
                    }
                    if (inAll) {
                        common.add(c);
                        commonKeys.add(k);
                    }
                }
                if (!common.isEmpty()) {
                    for (BoundExpr c : common) {
                        splitConjuncts(c, out);
                    }
                    List<BoundExpr> remBranches = new ArrayList<>(branches.size());
                    boolean anyEmpty = false;
                    for (List<BoundExpr> cl : branchConj) {
                        List<BoundExpr> rem = new ArrayList<>();
                        for (BoundExpr c : cl) {
                            if (!commonKeys.contains(normPredKey(c))) {
                                rem.add(c);
                            }
                        }
                        if (rem.isEmpty()) {
                            anyEmpty = true;
                            break;
                        }
                        remBranches.add(combineWithOp(rem, "AND"));
                    }
                    // If any branch became empty (TRUE), TRUE OR anything is TRUE in WHERE 3-valued logic
                    if (!anyEmpty && !remBranches.isEmpty()) {
                        out.add(combineWithOp(remBranches, "OR"));
                    }
                    return;
                }
            }
        }
        out.add(expr);
    }

    private static void splitDisjuncts(BoundExpr expr, List<BoundExpr> out) {
        if (expr instanceof BoundExpr.Binary b && b.op().equals("OR")) {
            splitDisjuncts(b.left(), out);
            splitDisjuncts(b.right(), out);
        } else {
            out.add(expr);
        }
    }

    private static String normPredKey(BoundExpr expr) {
        if (expr instanceof BoundExpr.Binary b && b.op().equals("=")) {
            String lk = b.left().canonicalKey();
            String rk = b.right().canonicalKey();
            return lk.compareTo(rk) <= 0 ? "(" + lk + " = " + rk + ")" : "(" + rk + " = " + lk + ")";
        }
        return expr.canonicalKey();
    }

    private static BoundExpr combineWithOp(List<BoundExpr> items, String op) {
        BoundExpr acc = items.get(0);
        for (int i = 1; i < items.size(); i++) {
            acc = new BoundExpr.Binary(op, acc, items.get(i), DataType.BOOLEAN);
        }
        return acc;
    }

    private static void deriveImpliedSingleInputOrFilters(
            List<BoundExpr> crossPreds, List<JoinInput> inputs, int[] colToInput, int totalCols) {
        BitSet bs = new BitSet();
        for (BoundExpr pred : crossPreds) {
            if (!(pred instanceof BoundExpr.Binary b) || !b.op().equals("OR")) continue;
            List<BoundExpr> branches = new ArrayList<>();
            splitDisjuncts(b, branches);
            if (branches.size() < 2 || branches.size() > 16) continue;

            List<List<BoundExpr>> branchConj = new ArrayList<>(branches.size());
            for (BoundExpr br : branches) {
                List<BoundExpr> cl = new ArrayList<>();
                splitConjuncts(br, cl);
                branchConj.add(cl);
            }

            for (int t = 0; t < inputs.size(); t++) {
                List<BoundExpr> branchLocals = new ArrayList<>(branches.size());
                Set<String> seen = new HashSet<>();
                boolean allBranchesConstrained = true;
                for (List<BoundExpr> cl : branchConj) {
                    List<BoundExpr> tConj = new ArrayList<>();
                    for (BoundExpr c : cl) {
                        bs.clear();
                        c.collectColumns(bs);
                        if (bs.isEmpty()) continue;
                        boolean onlyT = true;
                        for (int col = bs.nextSetBit(0); col >= 0; col = bs.nextSetBit(col + 1)) {
                            if (colToInput[col] != t) {
                                onlyT = false;
                                break;
                            }
                        }
                        if (onlyT) {
                            tConj.add(c);
                        }
                    }
                    if (tConj.isEmpty()) {
                        allBranchesConstrained = false;
                        break;
                    }
                    BoundExpr localBr = combineWithOp(tConj, "AND");
                    if (seen.add(normPredKey(localBr))) {
                        branchLocals.add(localBr);
                    }
                }
                if (!allBranchesConstrained || branchLocals.isEmpty()) continue;

                // Collapse (col = c1) OR (col = c2) ... into InList(col, [c1, c2, ...])
                BoundExpr implied = tryCollapseOrEqToInList(branchLocals);
                if (implied == null) {
                    implied = combineWithOp(branchLocals, "OR");
                }
                JoinInput ji = inputs.get(t);
                int[] remap = new int[totalCols];
                Arrays.fill(remap, -1);
                for (int c = 0; c < ji.colCount; c++) remap[ji.baseCol + c] = c;
                ji.localFilters.add(implied.remap(remap));
            }
        }
    }

    private static BoundExpr tryCollapseOrEqToInList(List<BoundExpr> branchLocals) {
        if (branchLocals.size() < 2) return null;
        int colIdx = -1;
        BoundExpr.ColRef ref = null;
        List<BoundExpr> consts = new ArrayList<>(branchLocals.size());
        for (BoundExpr br : branchLocals) {
            if (!(br instanceof BoundExpr.Binary b) || !b.op().equals("=")) return null;
            BoundExpr.ColRef cr = null;
            BoundExpr.Const cv = null;
            if (b.left() instanceof BoundExpr.ColRef lcr && b.right() instanceof BoundExpr.Const rc && !rc.isNull()) {
                cr = lcr; cv = rc;
            } else if (b.right() instanceof BoundExpr.ColRef rcr && b.left() instanceof BoundExpr.Const lc && !lc.isNull()) {
                cr = rcr; cv = lc;
            } else {
                return null;
            }
            if (colIdx == -1) {
                colIdx = cr.index();
                ref = cr;
            } else if (colIdx != cr.index()) {
                return null;
            }
            consts.add(cv);
        }
        return new BoundExpr.InList(ref, consts, false);
    }

    private static BoundExpr foldConstants(BoundExpr expr) {
        if (expr instanceof BoundExpr.Binary b) {
            BoundExpr l = foldConstants(b.left());
            BoundExpr r = foldConstants(b.right());
            if (l instanceof BoundExpr.Const lc && r instanceof BoundExpr.Const rc && !lc.isNull() && !rc.isNull()) {
                if (b.type() == DataType.DOUBLE && lc.type().isNumeric() && rc.type().isNumeric()) {
                    double lv = lc.asDouble();
                    double rv = rc.asDouble();
                    return switch (b.op()) {
                        case "+" -> BoundExpr.Const.ofDouble(lv + rv);
                        case "-" -> BoundExpr.Const.ofDouble(lv - rv);
                        case "*" -> BoundExpr.Const.ofDouble(lv * rv);
                        case "/" -> BoundExpr.Const.ofDouble(lv / rv);
                        default -> new BoundExpr.Binary(b.op(), l, r, b.type());
                    };
                }
            }
            return new BoundExpr.Binary(b.op(), l, r, b.type());
        }
        if (expr instanceof BoundExpr.Between bt) {
            return new BoundExpr.Between(foldConstants(bt.expr()), foldConstants(bt.low()), foldConstants(bt.high()), bt.negated());
        }
        return expr;
    }

    private static int find(int[] uf, int x) {
        while (uf[x] != x) {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        return x;
    }

    private static void union(int[] uf, int a, int b) {
        int ra = find(uf, a);
        int rb = find(uf, b);
        if (ra != rb) {
            uf[rb] = ra;
        }
    }

    // =========================================================================
    // Projection pruning (top-down live column elimination)
    // =========================================================================

    private record PruneResult(LogicalPlan plan, int[] oldToNew) {}

    private static LogicalPlan pruneProjections(LogicalPlan plan, BitSet needed) {
        return pruneProjectionsInternal(plan, needed).plan;
    }

    private static PruneResult pruneProjectionsInternal(LogicalPlan plan, BitSet needed) {
        int outCount = plan.outputTypes().length;
        if (needed == null) {
            needed = new BitSet(outCount);
            needed.set(0, outCount);
        }

        return switch (plan) {
            case LogicalPlan.SingleRow sr -> new PruneResult(sr, new int[0]);
            case LogicalPlan.Scan s -> {
                // Keep columns needed by parent OR referenced by pushed-down filters
                BitSet keep = (BitSet) needed.clone();
                for (BoundExpr f : s.filters()) {
                    f.collectColumns(keep);
                }
                if (keep.isEmpty()) {
                    keep.set(0);
                }
                int[] map = new int[s.projectedCols().length];
                Arrays.fill(map, -1);
                if (keep.cardinality() == s.projectedCols().length) {
                    for (int i = 0; i < map.length; i++) map[i] = i;
                    yield new PruneResult(s, map);
                }
                int newLen = keep.cardinality();
                int[] newProjCols = new int[newLen];
                String[] newNames = new String[newLen];
                DataType[] newTypes = new DataType[newLen];
                int idx = 0;
                for (int c = keep.nextSetBit(0); c >= 0; c = keep.nextSetBit(c + 1)) {
                    newProjCols[idx] = s.projectedCols()[c];
                    newNames[idx] = s.outputNames()[c];
                    newTypes[idx] = s.outputTypes()[c];
                    map[c] = idx++;
                }
                List<BoundExpr> newFilters = new ArrayList<>(s.filters().size());
                for (BoundExpr f : s.filters()) {
                    newFilters.add(f.remap(map));
                }
                LogicalPlan newScan = new LogicalPlan.Scan(s.table(), s.alias(), newProjCols, newFilters, newNames, newTypes, s.estimatedRows());
                yield new PruneResult(newScan, map);
            }
            case LogicalPlan.Filter f -> {
                BitSet childNeed = (BitSet) needed.clone();
                f.predicate().collectColumns(childNeed);
                PruneResult child = pruneProjectionsInternal(f.input(), childNeed);
                yield new PruneResult(
                        new LogicalPlan.Filter(child.plan, f.predicate().remap(child.oldToNew), f.estimatedRows()),
                        child.oldToNew);
            }
            case LogicalPlan.Project p -> {
                BitSet childNeed = new BitSet();
                List<BoundExpr> keptExprs = new ArrayList<>();
                List<String> keptNames = new ArrayList<>();
                List<DataType> keptTypes = new ArrayList<>();
                int[] map = new int[outCount];
                Arrays.fill(map, -1);
                int idx = 0;
                for (int i = needed.nextSetBit(0); i >= 0; i = needed.nextSetBit(i + 1)) {
                    BoundExpr e = p.exprs().get(i);
                    e.collectColumns(childNeed);
                    keptExprs.add(e);
                    keptNames.add(p.outputNames()[i]);
                    keptTypes.add(p.outputTypes()[i]);
                    map[i] = idx++;
                }
                if (childNeed.isEmpty() && p.input().outputTypes().length > 0) {
                    childNeed.set(0);
                }
                PruneResult child = pruneProjectionsInternal(p.input(), childNeed);
                List<BoundExpr> remapped = keptExprs.stream().map(e -> e.remap(child.oldToNew)).toList();
                LogicalPlan newProj = new LogicalPlan.Project(child.plan, remapped,
                        keptNames.toArray(new String[0]),
                        keptTypes.toArray(new DataType[0]),
                        p.estimatedRows());
                yield new PruneResult(newProj, map);
            }
            case LogicalPlan.HashJoin j -> {
                int bCount = j.build().outputTypes().length;
                int pCount = j.probe().outputTypes().length;
                BitSet bNeed = new BitSet(bCount);
                BitSet pNeed = new BitSet(pCount);

                for (int c = needed.nextSetBit(0); c >= 0; c = needed.nextSetBit(c + 1)) {
                    if (c < bCount) bNeed.set(c);
                    else pNeed.set(c - bCount);
                }
                for (int k : j.buildKeyCols()) bNeed.set(k);
                for (int k : j.probeKeyCols()) pNeed.set(k);
                if (j.residualFilter() != null) {
                    BitSet rf = new BitSet();
                    j.residualFilter().collectColumns(rf);
                    for (int c = rf.nextSetBit(0); c >= 0; c = rf.nextSetBit(c + 1)) {
                        if (c < bCount) bNeed.set(c);
                        else pNeed.set(c - bCount);
                    }
                }
                if (bNeed.isEmpty() && bCount > 0) bNeed.set(0);
                if (pNeed.isEmpty() && pCount > 0) pNeed.set(0);

                PruneResult newBuild = pruneProjectionsInternal(j.build(), bNeed);
                PruneResult newProbe = pruneProjectionsInternal(j.probe(), pNeed);

                int[] newBKeys = new int[j.buildKeyCols().length];
                for (int i = 0; i < newBKeys.length; i++) newBKeys[i] = newBuild.oldToNew[j.buildKeyCols()[i]];
                int[] newPKeys = new int[j.probeKeyCols().length];
                for (int i = 0; i < newPKeys.length; i++) newPKeys[i] = newProbe.oldToNew[j.probeKeyCols()[i]];

                int newBCount = newBuild.plan.outputTypes().length;
                int[] combinedMap = new int[bCount + pCount];
                Arrays.fill(combinedMap, -1);
                for (int i = 0; i < bCount; i++) combinedMap[i] = newBuild.oldToNew[i];
                for (int i = 0; i < pCount; i++) {
                    if (newProbe.oldToNew[i] >= 0) combinedMap[bCount + i] = newBCount + newProbe.oldToNew[i];
                }

                BoundExpr newRes = j.residualFilter() != null ? j.residualFilter().remap(combinedMap) : null;
                String[] outNames = concat(newBuild.plan.outputNames(), newProbe.plan.outputNames());
                DataType[] outTypes = concat(newBuild.plan.outputTypes(), newProbe.plan.outputTypes());
                yield new PruneResult(
                        new LogicalPlan.HashJoin(newBuild.plan, newProbe.plan, newBKeys, newPKeys, newRes,
                                outNames, outTypes, j.estimatedRows()),
                        combinedMap);
            }
            case LogicalPlan.Aggregate a -> {
                BitSet childNeed = new BitSet();
                for (int g : a.groupKeyCols()) childNeed.set(g);
                for (BoundExpr.AggSpec ag : a.aggs()) ag.collectColumns(childNeed);
                if (childNeed.isEmpty() && a.input().outputTypes().length > 0) childNeed.set(0);

                PruneResult child = pruneProjectionsInternal(a.input(), childNeed);
                int[] newGroupCols = new int[a.groupKeyCols().length];
                for (int i = 0; i < newGroupCols.length; i++) newGroupCols[i] = child.oldToNew[a.groupKeyCols()[i]];
                List<BoundExpr.AggSpec> newAggs = a.aggs().stream().map(ag -> ag.remap(child.oldToNew)).toList();
                int[] identity = new int[outCount];
                for (int i = 0; i < outCount; i++) identity[i] = i;
                yield new PruneResult(
                        new LogicalPlan.Aggregate(child.plan, newGroupCols, newAggs, a.outputNames(), a.outputTypes(), a.estimatedRows()),
                        identity);
            }
            case LogicalPlan.Sort s -> {
                BitSet childNeed = (BitSet) needed.clone();
                for (BoundExpr.SortKey k : s.keys()) childNeed.set(k.colIndex());
                PruneResult child = pruneProjectionsInternal(s.input(), childNeed);
                List<BoundExpr.SortKey> newKeys = s.keys().stream()
                        .map(k -> new BoundExpr.SortKey(child.oldToNew[k.colIndex()], k.ascending(), k.nullsFirst()))
                        .toList();
                yield new PruneResult(new LogicalPlan.Sort(child.plan, newKeys), child.oldToNew);
            }
            case LogicalPlan.TopN t -> {
                BitSet childNeed = (BitSet) needed.clone();
                for (BoundExpr.SortKey k : t.keys()) childNeed.set(k.colIndex());
                PruneResult child = pruneProjectionsInternal(t.input(), childNeed);
                List<BoundExpr.SortKey> newKeys = t.keys().stream()
                        .map(k -> new BoundExpr.SortKey(child.oldToNew[k.colIndex()], k.ascending(), k.nullsFirst()))
                        .toList();
                yield new PruneResult(new LogicalPlan.TopN(child.plan, newKeys, t.limit(), t.offset()), child.oldToNew);
            }
            case LogicalPlan.Limit l -> {
                PruneResult child = pruneProjectionsInternal(l.input(), needed);
                yield new PruneResult(new LogicalPlan.Limit(child.plan, l.limit(), l.offset()), child.oldToNew);
            }
        };
    }

    private static int[] buildCompactMap(BitSet needed, int origLen) {
        int[] map = new int[origLen];
        Arrays.fill(map, -1);
        int idx = 0;
        for (int c = needed.nextSetBit(0); c >= 0; c = needed.nextSetBit(c + 1)) {
            map[c] = idx++;
        }
        return map;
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
