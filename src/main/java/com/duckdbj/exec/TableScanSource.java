package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.storage.ColumnSegment;
import com.duckdbj.storage.RowGroup;
import com.duckdbj.storage.Table;
import com.duckdbj.storage.ZoneMap;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.SimdKernels;
import com.duckdbj.vector.VectorConstants;
import java.util.List;

/**
 * Morsel-driven columnar table scan with RowGroup ZoneMap pruning,
 * all-match filter bypassing, late materialization, lazy disk-block decoding,
 * and dictionary-code predicate pushdown.
 */
public final class TableScanSource implements PhysicalSource {
    private final Table table;
    private final int[] projectedCols;
    private final DataType[] outputTypes;
    private final List<BoundExpr> filters;
    private final int[] filterColIndices;

    public TableScanSource(Table table, int[] projectedCols, DataType[] outputTypes, List<BoundExpr> filters) {
        this.table = table;
        this.projectedCols = projectedCols;
        this.outputTypes = outputTypes;
        this.filters = optimizeFilters(filters);
        java.util.BitSet bs = new java.util.BitSet();
        for (BoundExpr f : this.filters) f.collectColumns(bs);
        this.filterColIndices = new int[bs.cardinality()];
        int k = 0;
        for (int c = bs.nextSetBit(0); c >= 0; c = bs.nextSetBit(c + 1)) {
            this.filterColIndices[k++] = c;
        }
    }

    private static List<BoundExpr> optimizeFilters(List<BoundExpr> raw) {
        if (raw.size() <= 1) return raw;
        List<BoundExpr> out = new java.util.ArrayList<>(raw);
        for (int i = 0; i < out.size(); i++) {
            BoundExpr a = out.get(i);
            if (!(a instanceof BoundExpr.Binary ba) || !(ba.left() instanceof BoundExpr.ColRef ca)
                    || !(ba.right() instanceof BoundExpr.Const cva) || cva.isNull()) continue;
            if (ca.type() != DataType.INTEGER && ca.type() != DataType.DATE) continue;
            if (!ba.op().equals(">=") && !ba.op().equals(">")) continue;
            int lo = ba.op().equals(">=") ? cva.asInt() : cva.asInt() + 1;
            for (int j = 0; j < out.size(); j++) {
                if (i == j) continue;
                BoundExpr b = out.get(j);
                if (!(b instanceof BoundExpr.Binary bb) || !(bb.left() instanceof BoundExpr.ColRef cb)
                        || !(bb.right() instanceof BoundExpr.Const cvb) || cvb.isNull()) continue;
                if (cb.index() != ca.index()) continue;
                if (!bb.op().equals("<=") && !bb.op().equals("<")) continue;
                int hi = bb.op().equals("<=") ? cvb.asInt() : cvb.asInt() - 1;
                BoundExpr.Const loC = ca.type() == DataType.DATE ? BoundExpr.Const.ofDate(lo) : BoundExpr.Const.ofInt(lo);
                BoundExpr.Const hiC = ca.type() == DataType.DATE ? BoundExpr.Const.ofDate(hi) : BoundExpr.Const.ofInt(hi);
                out.set(i, new BoundExpr.Between(ca, loC, hiC, false));
                out.remove(j);
                if (j < i) i--;
                break;
            }
        }
        out.sort(java.util.Comparator.comparingDouble(TableScanSource::estFilterCost));
        return out;
    }

    private static double estFilterCost(BoundExpr e) {
        return switch (e) {
            case BoundExpr.Like lk -> 0.05;
            case BoundExpr.Binary b -> switch (b.op()) {
                case "=" -> 0.1;
                case "<", "<=", ">", ">=" -> 0.3;
                default -> 0.5;
            };
            case BoundExpr.Between bt -> 0.15;
            default -> 0.5;
        };
    }

    @Override
    public int morselCount() {
        return table.rowGroupCount();
    }

    private static final class ScanState {
        final DataChunk chunk;
        final SelectionVector sel = new SelectionVector(VectorConstants.STANDARD_VECTOR_SIZE);

        ScanState(DataType[] types) {
            this.chunk = DataChunk.allocate(types, VectorConstants.STANDARD_VECTOR_SIZE);
        }
    }

    @Override
    public Object createLocalState(ExecutionContext ctx) {
        return new ScanState(outputTypes);
    }

    @Override
    public void scanMorsel(int morselId, Object localState, ExecutionContext ctx, PhysicalOperator.Consumer next) {
        RowGroup rg = table.rowGroups().get(morselId);
        int rgRows = rg.rowCount;
        if (rgRows == 0) return;

        // 1. RowGroup-level ZoneMap pruning (footer-resident — zero disk I/O if pruned!)
        boolean allFiltersGuaranteed = true;
        for (BoundExpr f : filters) {
            int zm = checkRowGroupZoneMap(f, rg);
            if (zm == -1) {
                return;
            }
            if (zm == 0) {
                allFiltersGuaranteed = false;
            }
        }

        // Lazy segment array: only decode filter columns first; decode payload columns ONLY if rows survive!
        ColumnSegment[] segs = new ColumnSegment[projectedCols.length];

        if (allFiltersGuaranteed || filters.isEmpty()) {
            for (int c = 0; c < projectedCols.length; c++) {
                segs[c] = rg.getColumn(projectedCols[c]);
            }
        } else {
            for (int fc : filterColIndices) {
                segs[fc] = rg.getColumn(projectedCols[fc]);
            }
        }

        // Pre-resolve dictionary codes for string equality filters on this RowGroup!
        int[] resolvedDictCodes = null;
        if (!allFiltersGuaranteed && !filters.isEmpty()) {
            resolvedDictCodes = new int[filters.size()];
            java.util.Arrays.fill(resolvedDictCodes, -2);
            for (int fi = 0; fi < filters.size(); fi++) {
                BoundExpr f = filters.get(fi);
                if (f instanceof BoundExpr.Binary b && (b.op().equals("=") || b.op().equals("<>"))
                        && b.left() instanceof BoundExpr.ColRef cr && b.right() instanceof BoundExpr.Const c
                        && cr.type() == DataType.VARCHAR && !c.isNull()) {
                    ColumnSegment seg = segs[cr.index()];
                    if (seg.isDictionaryEncoded) {
                        int code = seg.findDictCode(c.stringBytes());
                        if (code == -1 && b.op().equals("=")) {
                            return; // Value doesn't exist in this RowGroup! (payload columns never decoded!)
                        }
                        resolvedDictCodes[fi] = code;
                    }
                }
            }
        }

        ScanState st = (ScanState) localState;
        DataChunk chunk = st.chunk;
        boolean simd = ctx.isSimdEnabled();
        boolean payloadLoaded = allFiltersGuaranteed || filters.isEmpty();

        // 2. Scan RowGroup in 2048-row chunks
        for (int offset = 0; offset < rgRows; offset += VectorConstants.STANDARD_VECTOR_SIZE) {
            int len = Math.min(VectorConstants.STANDARD_VECTOR_SIZE, rgRows - offset);
            chunk.reset();
            chunk.count = len;

            if (allFiltersGuaranteed || filters.isEmpty()) {
                for (int c = 0; c < projectedCols.length; c++) {
                    segs[c].readSlice(offset, len, chunk.vectors[c]);
                }
                next.accept(chunk);
            } else {
                SelectionVector sel = st.sel;
                sel.reset();
                for (int fc : filterColIndices) {
                    segs[fc].readSlice(offset, len, chunk.vectors[fc]);
                }

                int remaining = len;
                for (int fi = 0; fi < filters.size(); fi++) {
                    BoundExpr f = filters.get(fi);
                    int dictCode = resolvedDictCodes[fi];
                    if (dictCode >= -1 && chunk.sel == null && f instanceof BoundExpr.Binary b
                            && b.left() instanceof BoundExpr.ColRef cr) {
                        ColumnSegment seg = segs[cr.index()];
                        if (seg.nullBits == null) {
                            int cmpOp = b.op().equals("=") ? 0 : 1;
                            if (dictCode == -1 && cmpOp == 1) {
                                continue;
                            }
                            int out = SimdKernels.filterIntCmp(
                                    ((com.duckdbj.vector.StringColumnVector) chunk.vectors[cr.index()]).dictCodes,
                                    len, dictCode, cmpOp, sel.indices, simd);
                            remaining = out;
                            if (remaining == 0) break;
                            if (out < len) {
                                sel.size = out;
                                chunk.sel = sel;
                            }
                            continue;
                        }
                    }
                    remaining = ExprEvaluator.applyFilter(f, chunk, sel, simd);
                    if (remaining == 0) break;
                }
                if (remaining == 0) {
                    continue;
                }

                // Lazily decode non-filter payload columns once at least 1 chunk matches
                if (!payloadLoaded) {
                    for (int c = 0; c < projectedCols.length; c++) {
                        if (segs[c] == null) {
                            segs[c] = rg.getColumn(projectedCols[c]);
                        }
                    }
                    payloadLoaded = true;
                }

                for (int c = 0; c < projectedCols.length; c++) {
                    if (!isFilterCol(c)) {
                        segs[c].readSlice(offset, len, chunk.vectors[c]);
                    }
                }
                next.accept(chunk);
            }
        }
    }

    private boolean isFilterCol(int col) {
        for (int fc : filterColIndices) {
            if (fc == col) return true;
        }
        return false;
    }

    private int checkRowGroupZoneMap(BoundExpr expr, RowGroup rg) {
        if (expr instanceof BoundExpr.Between bt && !bt.negated()
                && bt.expr() instanceof BoundExpr.ColRef cr
                && bt.low() instanceof BoundExpr.Const lo && bt.high() instanceof BoundExpr.Const hi) {
            ZoneMap zm = rg.zoneMaps[projectedCols[cr.index()]];
            if (cr.type() == DataType.INTEGER || cr.type() == DataType.DATE) {
                if (zm.canSkipIntRange(lo.asInt(), true, hi.asInt(), true)) return -1;
                if (zm.allMatchIntRange(lo.asInt(), true, hi.asInt(), true)) return 1;
            } else if (cr.type() == DataType.DOUBLE) {
                if (zm.canSkipDoubleRange(lo.asDouble(), true, hi.asDouble(), true)) return -1;
                if (zm.allMatchDoubleRange(lo.asDouble(), true, hi.asDouble(), true)) return 1;
            }
            return 0;
        }
        if (expr instanceof BoundExpr.Binary b) {
            int cmp = ExprEvaluator.cmpOpCode(b.op());
            if (cmp < 0) return 0;
            BoundExpr.ColRef cr = null;
            BoundExpr.Const c = null;
            if (b.left() instanceof BoundExpr.ColRef lcr && b.right() instanceof BoundExpr.Const rc && !rc.isNull()) {
                cr = lcr; c = rc;
            } else if (b.left() instanceof BoundExpr.Const lc && !lc.isNull() && b.right() instanceof BoundExpr.ColRef rcr) {
                cr = rcr; c = lc; cmp = ExprEvaluator.flipCmpOp(cmp);
            }
            if (cr != null) {
                ZoneMap zm = rg.zoneMaps[projectedCols[cr.index()]];
                if (cr.type() == DataType.INTEGER || cr.type() == DataType.DATE) {
                    if (zm.canSkipIntCmp(c.asInt(), cmp)) return -1;
                    if (zm.allMatchIntCmp(c.asInt(), cmp)) return 1;
                } else if (cr.type() == DataType.DOUBLE) {
                    if (zm.canSkipDoubleCmp(c.asDouble(), cmp)) return -1;
                    if (zm.allMatchDoubleCmp(c.asDouble(), cmp)) return 1;
                }
            }
        }
        return 0;
    }
}
