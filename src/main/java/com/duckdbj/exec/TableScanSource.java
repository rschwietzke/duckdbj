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
    private List<BoundExpr> filters;
    private int[] filterColIndices;
    private boolean[] bypassPool; // non-null when disk-backed; true -> stream via DecodeScratch on pool miss

    public TableScanSource(Table table, int[] projectedCols, DataType[] outputTypes, List<BoundExpr> filters) {
        this.table = table;
        this.projectedCols = projectedCols;
        this.outputTypes = outputTypes;
        rebuildFilters(filters);
    }

    public DataType[] outputTypes() {
        return outputTypes;
    }

    public boolean shouldPushDynamicIntRange(int projCol, int lo, int hi) {
        int tableCol = projectedCols[projCol];
        int gMin = Integer.MAX_VALUE;
        int gMax = Integer.MIN_VALUE;
        int skipped = 0;
        for (RowGroup rg : table.rowGroups()) {
            com.duckdbj.storage.ZoneMap zm = rg.zoneMaps[tableCol];
            if (zm.validCount == 0) continue;
            if (zm.minInt < gMin) gMin = zm.minInt;
            if (zm.maxInt > gMax) gMax = zm.maxInt;
            if (zm.canSkipIntRange(lo, true, hi, true)) skipped++;
        }
        if (skipped > 0) return true;
        if (gMin > gMax) return false;
        double fullSpan = (double) gMax - (double) gMin + 1.0;
        double clippedLo = Math.max((double) gMin, (double) lo);
        double clippedHi = Math.min((double) gMax, (double) hi);
        if (clippedLo > clippedHi) return true;
        double keptSpan = clippedHi - clippedLo + 1.0;
        return keptSpan <= fullSpan * 0.90;
    }

    public boolean shouldPushDynamicLongRange(int projCol, long lo, long hi) {
        int tableCol = projectedCols[projCol];
        long gMin = Long.MAX_VALUE;
        long gMax = Long.MIN_VALUE;
        int skipped = 0;
        for (RowGroup rg : table.rowGroups()) {
            com.duckdbj.storage.ZoneMap zm = rg.zoneMaps[tableCol];
            if (zm.validCount == 0) continue;
            if (zm.minLong < gMin) gMin = zm.minLong;
            if (zm.maxLong > gMax) gMax = zm.maxLong;
            if (zm.canSkipLongRange(lo, true, hi, true)) skipped++;
        }
        if (skipped > 0) return true;
        if (gMin > gMax) return false;
        double fullSpan = (double) gMax - (double) gMin + 1.0;
        double clippedLo = Math.max((double) gMin, (double) lo);
        double clippedHi = Math.min((double) gMax, (double) hi);
        if (clippedLo > clippedHi) return true;
        double keptSpan = clippedHi - clippedLo + 1.0;
        return keptSpan <= fullSpan * 0.90;
    }

    public void addDynamicFilter(BoundExpr dynamicFilter) {
        List<BoundExpr> merged = new java.util.ArrayList<>(this.filters.size() + 1);
        merged.addAll(this.filters);
        merged.add(dynamicFilter);
        rebuildFilters(merged);
    }

    private void rebuildFilters(List<BoundExpr> rawFilters) {
        this.filters = optimizeFilters(rawFilters);
        java.util.BitSet bs = new java.util.BitSet();
        for (BoundExpr f : this.filters) f.collectColumns(bs);
        this.filterColIndices = new int[bs.cardinality()];
        int k = 0;
        for (int c = bs.nextSetBit(0); c >= 0; c = bs.nextSetBit(c + 1)) {
            this.filterColIndices[k++] = c;
        }
        this.bypassPool = computePoolBypass(bs);
    }

    public static final long FLAT_VARCHAR_EST_BYTES_PER_ROW = 44L;

    /**
     * Scan-resistant column-wise buffer pool admission:
     *  - If all projected columns across unpruned RowGroups fit within 95% of maxBytes, cache all columns.
     *  - If the scan exceeds 95% of maxBytes (e.g. a 1.2 GB fact scan against a 512 MB pool), admit
     *    filter columns first and then narrower payload columns up to 70% of maxBytes (leaving 30%
     *    headroom for joined dimension tables), streaming remaining wide columns via zero-alloc DecodeScratch.
     */
    private boolean[] computePoolBypass(java.util.BitSet filterCols) {
        if (table.rowGroupCount() == 0 || projectedCols.length == 0) {
            return null;
        }
        RowGroup rg0 = table.rowGroups().get(0);
        if (!rg0.isDiskBacked()) {
            return null;
        }
        var pool = rg0.bufferPool();
        boolean[] bypass = new boolean[projectedCols.length];
        if (pool == null) {
            java.util.Arrays.fill(bypass, true);
            return bypass;
        }
        long maxBytes = pool.maxBytes();
        if (maxBytes == Long.MAX_VALUE) {
            return bypass; // unbounded cache -> admit everything
        }

        long activeRows = 0;
        int activeRgs = 0;
        for (RowGroup rg : table.rowGroups()) {
            boolean pruned = false;
            for (BoundExpr f : filters) {
                if (checkRowGroupZoneMap(f, rg) == -1) {
                    pruned = true;
                    break;
                }
            }
            if (!pruned) {
                activeRows += rg.rowCount;
                activeRgs++;
            }
        }
        if (activeRows == 0) {
            return bypass;
        }

        long[] colEst = new long[projectedCols.length];
        long totalEst = 0;
        for (int p = 0; p < projectedCols.length; p++) {
            long est = switch (outputTypes[p]) {
                case INTEGER, DATE -> activeRows * 4L + activeRgs * 128L;
                case BIGINT, DOUBLE -> activeRows * 8L + activeRgs * 128L;
                case BOOLEAN -> activeRows + activeRgs * 128L;
                case VARCHAR -> {
                    var meta = rg0.blockMeta(projectedCols[p]);
                    boolean dict = meta != null && meta.encodingTag() == com.duckdbj.storage.disk.ColumnCodec.TAG_DICT_BITPACK;
                    yield dict ? (activeRows * 4L + activeRgs * 2048L) : (activeRows * FLAT_VARCHAR_EST_BYTES_PER_ROW);
                }
            };
            colEst[p] = est;
            totalEst += est;
        }

        long fullScanLimit = maxBytes - (maxBytes / 20); // 95%
        if (totalEst <= fullScanLimit) {
            return bypass; // whole scan fits in pool!
        }

        // Oversized scan: prioritize filter columns, then narrower columns, up to 60% of pool
        long partialBudget = (maxBytes * 3) / 5;
        Integer[] order = new Integer[projectedCols.length];
        for (int p = 0; p < projectedCols.length; p++) order[p] = p;
        java.util.Arrays.sort(order, (a, b) -> {
            boolean fa = filterCols.get(a);
            boolean fb = filterCols.get(b);
            if (fa != fb) return fa ? -1 : 1;
            return Long.compare(colEst[a], colEst[b]);
        });

        long admitted = 0;
        for (int p : order) {
            if (admitted + colEst[p] <= partialBudget) {
                admitted += colEst[p];
                bypass[p] = false;
            } else {
                bypass[p] = true;
            }
        }
        return bypass;
    }

    private static List<BoundExpr> optimizeFilters(List<BoundExpr> raw) {
        if (raw.size() <= 1) return raw;
        List<BoundExpr> out = new java.util.ArrayList<>(raw);
        for (int i = 0; i < out.size(); i++) {
            BoundExpr a = out.get(i);
            if (!(a instanceof BoundExpr.Binary ba) || !(ba.left() instanceof BoundExpr.ColRef ca)
                    || !(ba.right() instanceof BoundExpr.Const cva) || cva.isNull()) continue;
            if (ca.type() != DataType.INTEGER && ca.type() != DataType.DATE && ca.type() != DataType.BIGINT) continue;
            if (!ba.op().equals(">=") && !ba.op().equals(">")) continue;
            if (ca.type() == DataType.BIGINT) {
                long loVal = cva.asLong();
                if (ba.op().equals(">") && loVal == Long.MAX_VALUE) continue;
                long lo = ba.op().equals(">=") ? loVal : loVal + 1L;
                for (int j = 0; j < out.size(); j++) {
                    if (i == j) continue;
                    BoundExpr b = out.get(j);
                    if (!(b instanceof BoundExpr.Binary bb) || !(bb.left() instanceof BoundExpr.ColRef cb)
                            || !(bb.right() instanceof BoundExpr.Const cvb) || cvb.isNull()) continue;
                    if (cb.index() != ca.index()) continue;
                    if (!bb.op().equals("<=") && !bb.op().equals("<")) continue;
                    long hiVal = cvb.asLong();
                    if (bb.op().equals("<") && hiVal == Long.MIN_VALUE) continue;
                    long hi = bb.op().equals("<=") ? hiVal : hiVal - 1L;
                    out.set(i, new BoundExpr.Between(ca, BoundExpr.Const.ofLong(lo), BoundExpr.Const.ofLong(hi), false));
                    out.remove(j);
                    if (j < i) i--;
                    break;
                }
                continue;
            }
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
            case BoundExpr.InList il -> 0.12;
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
        final ColumnSegment.DecodeScratch[] decodeScratch;
        final boolean[] bypassPool;

        ScanState(DataType[] types, boolean[] bypassPool) {
            this.chunk = DataChunk.allocate(types, VectorConstants.STANDARD_VECTOR_SIZE);
            this.decodeScratch = new ColumnSegment.DecodeScratch[types.length];
            this.bypassPool = bypassPool;
        }

        ColumnSegment.DecodeScratch scratchFor(int projIdx) {
            if (bypassPool == null || !bypassPool[projIdx]) {
                return null;
            }
            ColumnSegment.DecodeScratch s = decodeScratch[projIdx];
            if (s == null) {
                s = new ColumnSegment.DecodeScratch();
                decodeScratch[projIdx] = s;
            }
            return s;
        }
    }

    @Override
    public Object createLocalState(ExecutionContext ctx) {
        return new ScanState(outputTypes, bypassPool);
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

        ScanState st = (ScanState) localState;
        DataChunk chunk = st.chunk;
        boolean simd = ctx.isSimdEnabled();

        // Lazy segment array: only decode filter columns first; decode payload columns ONLY if rows survive!
        ColumnSegment[] segs = new ColumnSegment[projectedCols.length];

        if (allFiltersGuaranteed || filters.isEmpty()) {
            for (int c = 0; c < projectedCols.length; c++) {
                segs[c] = rg.getColumn(projectedCols[c], st.scratchFor(c), simd);
            }
        } else {
            for (int fc : filterColIndices) {
                segs[fc] = rg.getColumn(projectedCols[fc], st.scratchFor(fc), simd);
            }
        }

        // Pre-resolve dictionary codes for string equality and LIKE filters on this RowGroup!
        int[] resolvedDictCodes = null;
        boolean[][] resolvedLikeDict = null;
        boolean[] filterAllMatched = null;
        if (!allFiltersGuaranteed && !filters.isEmpty()) {
            int fCount = filters.size();
            resolvedDictCodes = new int[fCount];
            java.util.Arrays.fill(resolvedDictCodes, -2);
            for (int fi = 0; fi < fCount; fi++) {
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
                        if (code == -1 && b.op().equals("<>") && seg.nullBits == null) {
                            if (filterAllMatched == null) filterAllMatched = new boolean[fCount];
                            filterAllMatched[fi] = true;
                        }
                        resolvedDictCodes[fi] = code;
                    }
                } else if (f instanceof BoundExpr.Like lk && lk.expr() instanceof BoundExpr.ColRef cr) {
                    ColumnSegment seg = segs[cr.index()];
                    if (seg.isDictionaryEncoded) {
                        byte[][] dict = seg.dictBytes;
                        int ds = dict.length;
                        boolean[] match = new boolean[ds];
                        int matchCnt = 0;
                        for (int d = 0; d < ds; d++) {
                            if (ExprEvaluator.evalLikeBytes(dict[d], lk)) {
                                match[d] = true;
                                matchCnt++;
                            }
                        }
                        if (matchCnt == 0) {
                            return; // Zero dictionary entries match LIKE in this RowGroup!
                        }
                        if (matchCnt == ds && seg.nullBits == null) {
                            if (filterAllMatched == null) filterAllMatched = new boolean[fCount];
                            filterAllMatched[fi] = true;
                        } else {
                            if (resolvedLikeDict == null) resolvedLikeDict = new boolean[fCount][];
                            resolvedLikeDict[fi] = match;
                        }
                    }
                } else if (f instanceof BoundExpr.InList il && il.expr() instanceof BoundExpr.ColRef cr
                        && cr.type() == DataType.VARCHAR && !il.values().isEmpty()) {
                    ColumnSegment seg = segs[cr.index()];
                    if (seg.isDictionaryEncoded) {
                        boolean allNonNullConsts = true;
                        for (BoundExpr v : il.values()) {
                            if (!(v instanceof BoundExpr.Const c) || c.isNull()) {
                                allNonNullConsts = false;
                                break;
                            }
                        }
                        if (allNonNullConsts) {
                            byte[][] dict = seg.dictBytes;
                            int ds = dict.length;
                            boolean[] match = new boolean[ds];
                            if (il.negated()) {
                                java.util.Arrays.fill(match, true);
                            }
                            for (BoundExpr v : il.values()) {
                                BoundExpr.Const c = (BoundExpr.Const) v;
                                int code = seg.findDictCode(c.stringBytes());
                                if (code >= 0) {
                                    match[code] = !il.negated();
                                }
                            }
                            int matchCnt = 0;
                            for (int d = 0; d < ds; d++) {
                                if (match[d]) matchCnt++;
                            }
                            if (matchCnt == 0) {
                                return; // Zero dictionary entries match IN/NOT IN in this RowGroup!
                            }
                            if (matchCnt == ds && seg.nullBits == null) {
                                if (filterAllMatched == null) filterAllMatched = new boolean[fCount];
                                filterAllMatched[fi] = true;
                            } else {
                                if (resolvedLikeDict == null) resolvedLikeDict = new boolean[fCount][];
                                resolvedLikeDict[fi] = match;
                            }
                        }
                    }
                }
            }
            if (filterAllMatched != null) {
                boolean allOk = true;
                for (int fi = 0; fi < fCount; fi++) {
                    if (!filterAllMatched[fi] && checkRowGroupZoneMap(filters.get(fi), rg) != 1) {
                        allOk = false;
                        break;
                    }
                }
                if (allOk) {
                    allFiltersGuaranteed = true;
                    for (int c = 0; c < projectedCols.length; c++) {
                        if (segs[c] == null) {
                            segs[c] = rg.getColumn(projectedCols[c], st.scratchFor(c), simd);
                        }
                    }
                }
            }
        }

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
                    if (filterAllMatched != null && filterAllMatched[fi]) {
                        continue;
                    }
                    BoundExpr f = filters.get(fi);
                    int dictCode = resolvedDictCodes[fi];
                    if (dictCode >= -1 && f instanceof BoundExpr.Binary b
                            && b.left() instanceof BoundExpr.ColRef cr) {
                        ColumnSegment seg = segs[cr.index()];
                        int cmpOp = b.op().equals("=") ? 0 : 1;
                        com.duckdbj.vector.StringColumnVector sv =
                                (com.duckdbj.vector.StringColumnVector) chunk.vectors[cr.index()];
                        int[] codes = sv.dictCodes;
                        if (seg.nullBits == null) {
                            if (dictCode == -1 && cmpOp == 1) {
                                continue;
                            }
                            int out;
                            if (chunk.sel == null) {
                                out = SimdKernels.filterIntCmp(codes, len, dictCode, cmpOp, sel.indices, simd);
                                remaining = out;
                                if (remaining == 0) break;
                                if (out < len) {
                                    sel.size = out;
                                    chunk.sel = sel;
                                }
                            } else {
                                int[] inIdx = chunk.sel.indices;
                                int cnt = chunk.sel.size;
                                int[] outIdx = sel.indices;
                                out = 0;
                                if (cmpOp == 0) {
                                    for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (codes[r] == dictCode) outIdx[out++] = r; }
                                } else {
                                    for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (codes[r] != dictCode) outIdx[out++] = r; }
                                }
                                remaining = out;
                                if (remaining == 0) break;
                                sel.size = out;
                                chunk.sel = sel;
                            }
                            continue;
                        } else {
                            // Nullable dictionary column: NULL never satisfies '=' or '<>'
                            int[] outIdx = sel.indices;
                            int out = 0;
                            if (chunk.sel == null) {
                                if (sv.validity.allValid) {
                                    if (dictCode == -1 && cmpOp == 1) continue;
                                    out = SimdKernels.filterIntCmp(codes, len, dictCode, cmpOp, outIdx, simd);
                                } else if (dictCode == -1 && cmpOp == 1) {
                                    for (int i = 0; i < len; i++) { if (sv.validity.isValid(i)) outIdx[out++] = i; }
                                } else if (cmpOp == 0) {
                                    for (int i = 0; i < len; i++) { if (sv.validity.isValid(i) && codes[i] == dictCode) outIdx[out++] = i; }
                                } else {
                                    for (int i = 0; i < len; i++) { if (sv.validity.isValid(i) && codes[i] != dictCode) outIdx[out++] = i; }
                                }
                                remaining = out;
                                if (remaining == 0) break;
                                if (out < len) {
                                    sel.size = out;
                                    chunk.sel = sel;
                                }
                            } else {
                                int[] inIdx = chunk.sel.indices;
                                int cnt = chunk.sel.size;
                                if (sv.validity.allValid) {
                                    if (dictCode == -1 && cmpOp == 1) continue;
                                    if (cmpOp == 0) {
                                        for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (codes[r] == dictCode) outIdx[out++] = r; }
                                    } else {
                                        for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (codes[r] != dictCode) outIdx[out++] = r; }
                                    }
                                } else if (dictCode == -1 && cmpOp == 1) {
                                    for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (sv.validity.isValid(r)) outIdx[out++] = r; }
                                } else if (cmpOp == 0) {
                                    for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (sv.validity.isValid(r) && codes[r] == dictCode) outIdx[out++] = r; }
                                } else {
                                    for (int i = 0; i < cnt; i++) { int r = inIdx[i]; if (sv.validity.isValid(r) && codes[r] != dictCode) outIdx[out++] = r; }
                                }
                                remaining = out;
                                if (remaining == 0) break;
                                sel.size = out;
                                chunk.sel = sel;
                            }
                            continue;
                        }
                    }
                    if (resolvedLikeDict != null && resolvedLikeDict[fi] != null) {
                        BoundExpr.ColRef cr = null;
                        if (f instanceof BoundExpr.Like lk && lk.expr() instanceof BoundExpr.ColRef lcr) cr = lcr;
                        else if (f instanceof BoundExpr.InList il && il.expr() instanceof BoundExpr.ColRef icr) cr = icr;
                        if (cr != null) {
                        boolean[] match = resolvedLikeDict[fi];
                        com.duckdbj.vector.StringColumnVector sv =
                                (com.duckdbj.vector.StringColumnVector) chunk.vectors[cr.index()];
                        int[] codes = sv.dictCodes;
                        int[] outIdx = sel.indices;
                        int out = 0;
                        if (chunk.sel == null) {
                            if (sv.validity.allValid) {
                                for (int i = 0; i < len; i++) {
                                    if (match[codes[i]]) outIdx[out++] = i;
                                }
                            } else {
                                for (int i = 0; i < len; i++) {
                                    if (sv.validity.isValid(i) && match[codes[i]]) outIdx[out++] = i;
                                }
                            }
                            remaining = out;
                            if (remaining == 0) break;
                            if (out < len) {
                                sel.size = out;
                                chunk.sel = sel;
                            }
                        } else {
                            int[] inIdx = chunk.sel.indices;
                            int cnt = chunk.sel.size;
                            if (sv.validity.allValid) {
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
                            remaining = out;
                            if (remaining == 0) break;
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
                            segs[c] = rg.getColumn(projectedCols[c], st.scratchFor(c), simd);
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
            } else if (cr.type() == DataType.BIGINT) {
                if (zm.canSkipLongRange(lo.asLong(), true, hi.asLong(), true)) return -1;
                if (zm.allMatchLongRange(lo.asLong(), true, hi.asLong(), true)) return 1;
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
                } else if (cr.type() == DataType.BIGINT) {
                    if (zm.canSkipLongCmp(c.asLong(), cmp)) return -1;
                    if (zm.allMatchLongCmp(c.asLong(), cmp)) return 1;
                } else if (cr.type() == DataType.DOUBLE) {
                    if (zm.canSkipDoubleCmp(c.asDouble(), cmp)) return -1;
                    if (zm.allMatchDoubleCmp(c.asDouble(), cmp)) return 1;
                }
            }
        }
        return 0;
    }
}
