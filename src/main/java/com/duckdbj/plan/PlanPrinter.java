package com.duckdbj.plan;

import java.util.Arrays;
import java.util.stream.Collectors;

public final class PlanPrinter {
    private PlanPrinter() {}

    public static String format(LogicalPlan plan) {
        StringBuilder sb = new StringBuilder();
        print(plan, sb, 0);
        return sb.toString();
    }

    private static void print(LogicalPlan plan, StringBuilder sb, int indent) {
        String pad = "  ".repeat(indent);
        switch (plan) {
            case LogicalPlan.SingleRow sr -> sb.append(pad).append("SingleRow()\n");
            case LogicalPlan.Scan s -> {
                sb.append(pad).append("Scan(").append(s.table().name).append(" AS ").append(s.alias())
                        .append(", rows=").append(s.table().rowCount())
                        .append(", est=").append((long) s.estimatedRows())
                        .append(", cols=").append(Arrays.toString(s.outputNames())).append(")");
                if (!s.filters().isEmpty()) {
                    sb.append("\n").append(pad).append("  Filters: ")
                            .append(s.filters().stream().map(BoundExpr::pretty).collect(Collectors.joining(" AND ")));
                }
                sb.append("\n");
            }
            case LogicalPlan.Filter f -> {
                sb.append(pad).append("Filter(").append(f.predicate().pretty())
                        .append(", est=").append((long) f.estimatedRows()).append(")\n");
                print(f.input(), sb, indent + 1);
            }
            case LogicalPlan.Project p -> {
                sb.append(pad).append("Project(")
                        .append(String.join(", ", p.outputNames())).append(")\n");
                print(p.input(), sb, indent + 1);
            }
            case LogicalPlan.HashJoin j -> {
                String[] bNames = j.build().outputNames();
                String[] pNames = j.probe().outputNames();
                StringBuilder keys = new StringBuilder();
                for (int i = 0; i < j.buildKeyCols().length; i++) {
                    if (i > 0) keys.append(" AND ");
                    keys.append(bNames[j.buildKeyCols()[i]]).append(" = ").append(pNames[j.probeKeyCols()[i]]);
                }
                sb.append(pad).append("HashJoin(keys=[").append(keys).append("]")
                        .append(", est=").append((long) j.estimatedRows());
                if (j.residualFilter() != null) {
                    sb.append(", residual=").append(j.residualFilter().pretty());
                }
                sb.append(")\n");
                sb.append(pad).append("  [BUILD]\n");
                print(j.build(), sb, indent + 2);
                sb.append(pad).append("  [PROBE]\n");
                print(j.probe(), sb, indent + 2);
            }
            case LogicalPlan.Aggregate a -> {
                String[] inNames = a.input().outputNames();
                String gKeys = Arrays.stream(a.groupKeyCols()).mapToObj(i -> inNames[i]).collect(Collectors.joining(", "));
                String aggs = a.aggs().stream().map(BoundExpr.AggSpec::pretty).collect(Collectors.joining(", "));
                sb.append(pad).append("Aggregate(groups=[").append(gKeys).append("], aggs=[").append(aggs)
                        .append("], est=").append((long) a.estimatedRows()).append(")\n");
                print(a.input(), sb, indent + 1);
            }
            case LogicalPlan.Sort s -> {
                sb.append(pad).append("Sort(")
                        .append(s.keys().stream().map(k -> s.outputNames()[k.colIndex()]
                                + (k.ascending() ? " ASC" : " DESC")
                                + (k.nullsFirst() ? " NULLS FIRST" : "")).collect(Collectors.joining(", ")))
                        .append(")\n");
                print(s.input(), sb, indent + 1);
            }
            case LogicalPlan.TopN t -> {
                sb.append(pad).append("TopN(limit=").append(t.limit());
                if (t.offset() > 0) sb.append(", offset=").append(t.offset());
                sb.append(", keys=[")
                        .append(t.keys().stream().map(k -> t.outputNames()[k.colIndex()]
                                + (k.ascending() ? " ASC" : " DESC")
                                + (k.nullsFirst() ? " NULLS FIRST" : "")).collect(Collectors.joining(", ")))
                        .append("])\n");
                print(t.input(), sb, indent + 1);
            }
            case LogicalPlan.Limit l -> {
                sb.append(pad).append("Limit(").append(l.limit());
                if (l.offset() > 0) sb.append(", offset=").append(l.offset());
                sb.append(")\n");
                print(l.input(), sb, indent + 1);
            }
        }
    }
}
