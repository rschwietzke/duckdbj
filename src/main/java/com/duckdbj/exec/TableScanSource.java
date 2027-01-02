package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.storage.ColumnSegment;
import com.duckdbj.storage.RowGroup;
import com.duckdbj.storage.Table;
import com.duckdbj.storage.ZoneMap;
import com.duckdbj.storage.disk.SegmentBufferPool;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.SimdKernels;
import com.duckdbj.vector.VectorConstants;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Morsel-driven columnar table scan with RowGroup ZoneMap pruning,
 * all-match filter bypassing, late materialization, lazy disk-block decoding,
 * dynamic semi-join bitset/Bloom filter pushdown, and dictionary-code predicate pushdown.
 */
public final class TableScanSource implements PhysicalSource {
    public static final class DynamicJoinFilter {
        public enum Kind { DIRECT_BITSET, INT_BLOOM, LONG_BLOOM, PACKED_TWO_INT_BLOOM }

        final int projCol;
        final int projCol2;
        final Kind kind;
        final int minInt;
        final int maxInt;
        final long minLong;
        final long maxLong;
        final long[] bits;
        final int bloomMask;
        final double estSelectivity;

        private DynamicJoinFilter(int projCol, int projCol2, Kind kind, int minInt, int maxInt,
                                  long minLong, long maxLong, long[] bits, int bloomMask,
                                  double estSelectivity) {
            this.projCol = projCol;
            this.projCol2 = projCol2;
            this.kind = kind;
            this.minInt = minInt;
            this.maxInt = maxInt;
            this.minLong = minLong;
            this.maxLong = maxLong;
            this.bits = bits;
            this.bloomMask = bloomMask;
            this.estSelectivity = estSelectivity;
        }

        public static DynamicJoinFilter forDirectBitset(int projCol, int minInt, int maxInt,
                                                        long[] bits, double estSelectivity) {
            return new DynamicJoinFilter(projCol, -1, Kind.DIRECT_BITSET, minInt, maxInt, 0L, 0L, bits, 0, estSelectivity);
        }

        public static DynamicJoinFilter forIntBloom(int projCol, int minInt, int maxInt,
                                                    long[] bloom, int bloomMask, double estSelectivity) {
            return new DynamicJoinFilter(projCol, -1, Kind.INT_BLOOM, minInt, maxInt, 0L, 0L, bloom, bloomMask, estSelectivity);
        }

        public static DynamicJoinFilter forLongBloom(int projCol, long minLong, long maxLong,
                                                     long[] bloom, int bloomMask, double estSelectivity) {
            return new DynamicJoinFilter(projCol, -1, Kind.LONG_BLOOM, 0, 0, minLong, maxLong, bloom, bloomMask, estSelectivity);
        }

        public static DynamicJoinFilter forPackedTwoIntBloom(int projCol0, int projCol1,
                                                             long[] bloom, int bloomMask, double estSelectivity) {
            return new DynamicJoinFilter(projCol0, projCol1, Kind.PACKED_TWO_INT_BLOOM, 0, 0, 0L, 0L, bloom, bloomMask, estSelectivity);
        }
    }

    private final Table table;
    private final int[] projectedCols;
    private final DataType[] outputTypes;
    private List<BoundExpr> filters;
    private final List<DynamicJoinFilter> dynamicFilters = new ArrayList<>();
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

    public boolean isDiskBacked() {
        return table.rowGroupCount() > 0 && table.rowGroups().get(0).isDiskBacked();
    }

    public int dynamicJoinFilterCount() {
        return dynamicFilters.size();
    }

    public long unfilteredRowCount() {
        return (!filters.isEmpty() || !dynamicFilters.isEmpty()) ? -1L : table.rowCount();
    }

    public long estimateUnfilteredBuildBytes() {
        if (!filters.isEmpty() || !dynamicFilters.isEmpty()) {
            return -1L;
        }
        long rows = table.rowCount();
        if (rows <= 0) {
            return 0L;
        }
        long total = rows * 16L; // hash index overhead matching HashJoinBuildSink
        for (int p = 0; p < projectedCols.length; p++) {
            int tc = projectedCols[p];
            total += switch (outputTypes[p]) {
                case INTEGER, DATE -> rows * 4L;
                case BIGINT, DOUBLE -> rows * 8L;
                case BOOLEAN -> rows;
                case VARCHAR -> {
                    long strBytes = 0L;
                    for (RowGroup rg : table.rowGroups()) {
                        if (rg.isDiskBacked()) {
                            var meta = rg.blockMeta(tc);
                            if (meta != null) {
                                byte tag = meta.encodingTag();
                                if (tag == com.duckdbj.storage.disk.ColumnCodec.TAG_DICT_BITPACK) {
                                    strBytes += Math.max(meta.compressedLen(), rg.rowCount * 12L);
                                } else if (tag == com.duckdbj.storage.disk.ColumnCodec.TAG_FSST_STRING) {
                                    strBytes += meta.compressedLen() * 2L;
                                } else {
                                    strBytes += meta.compressedLen();
                                }
                            }
                        } else if (rg.columns != null) {
                            ColumnSegment seg = rg.columns[tc];
                            if (seg != null) {
                                strBytes += (seg.stringBytes != null) ? seg.stringBytes.length : (rg.rowCount * 12L);
                            }
                        }
                    }
                    yield rows * 8L + strBytes;
                }
            };
        }
        return total;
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

    public double estimateDynamicIntSelectivity(int projCol, int lo, int hi, int validKeys) {
        int tableCol = projectedCols[projCol];
        int gMin = Integer.MAX_VALUE;
        int gMax = Integer.MIN_VALUE;
        for (RowGroup rg : table.rowGroups()) {
            ZoneMap zm = rg.zoneMaps[tableCol];
            if (zm.validCount == 0) continue;
            if (zm.minInt < gMin) gMin = zm.minInt;
            if (zm.maxInt > gMax) gMax = zm.maxInt;
        }
        if (gMin > gMax || lo > gMax || hi < gMin) {
            return 0.0;
        }
        double fullSpan = (double) gMax - (double) gMin + 1.0;
        if (fullSpan <= 0.0) {
            return 1.0;
        }
        return Math.min(1.0, (double) validKeys / fullSpan);
    }

    public double estimateDynamicLongSelectivity(int projCol, long lo, long hi, int validKeys) {
        int tableCol = projectedCols[projCol];
        long gMin = Long.MAX_VALUE;
        long gMax = Long.MIN_VALUE;
        for (RowGroup rg : table.rowGroups()) {
            ZoneMap zm = rg.zoneMaps[tableCol];
            if (zm.validCount == 0) continue;
            if (zm.minLong < gMin) gMin = zm.minLong;
            if (zm.maxLong > gMax) gMax = zm.maxLong;
        }
        if (gMin > gMax || lo > gMax || hi < gMin) {
            return 0.0;
        }
        double fullSpan = (double) gMax - (double) gMin + 1.0;
        if (fullSpan <= 0.0) {
            return 1.0;
        }
        return Math.min(1.0, (double) validKeys / fullSpan);
    }

    public double estimateDynamicTwoIntSelectivity(int projCol0, int projCol1, int validKeys) {
        int tc0 = projectedCols[projCol0];
        int tc1 = projectedCols[projCol1];
        int min0 = Integer.MAX_VALUE, max0 = Integer.MIN_VALUE;
        int min1 = Integer.MAX_VALUE, max1 = Integer.MIN_VALUE;
        for (RowGroup rg : table.rowGroups()) {
            ZoneMap zm0 = rg.zoneMaps[tc0];
            if (zm0.validCount > 0) {
                if (zm0.minInt < min0) min0 = zm0.minInt;
                if (zm0.maxInt > max0) max0 = zm0.maxInt;
            }
            ZoneMap zm1 = rg.zoneMaps[tc1];
            if (zm1.validCount > 0) {
                if (zm1.minInt < min1) min1 = zm1.minInt;
                if (zm1.maxInt > max1) max1 = zm1.maxInt;
            }
        }
        if (min0 > max0 || min1 > max1) {
            return 0.0;
        }
        double span0 = (double) max0 - (double) min0 + 1.0;
        double span1 = (double) max1 - (double) min1 + 1.0;
        return Math.min(1.0, (double) validKeys / Math.max(1.0, span0 * span1));
    }

    public void addDynamicFilter(BoundExpr dynamicFilter) {
        List<BoundExpr> merged = new ArrayList<>(this.filters.size() + 1);
        merged.addAll(this.filters);
        merged.add(dynamicFilter);
        rebuildFilters(merged);
    }

    public void addDynamicJoinFilter(DynamicJoinFilter df) {
        dynamicFilters.add(df);
        dynamicFilters.sort(Comparator.comparingDouble(f -> f.estSelectivity));
        rebuildFilters(this.filters);
    }

    private void rebuildFilters(List<BoundExpr> rawFilters) {
        this.filters = optimizeFilters(rawFilters);
        java.util.BitSet bs = new java.util.BitSet();
        for (BoundExpr f : this.filters) f.collectColumns(bs);
        for (DynamicJoinFilter df : this.dynamicFilters) {
            bs.set(df.projCol);
            if (df.projCol2 >= 0) bs.set(df.projCol2);
        }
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
                for (DynamicJoinFilter df : dynamicFilters) {
                    if (checkDynamicFilterZoneMap(df, rg) == -1) {
                        pruned = true;
                        break;
                    }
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
        final SegmentBufferPool.Entry[] pinned;

        ScanState(DataType[] types, boolean[] bypassPool) {
            this.chunk = DataChunk.allocate(types, VectorConstants.STANDARD_VECTOR_SIZE);
            this.decodeScratch = new ColumnSegment.DecodeScratch[types.length];
            this.bypassPool = bypassPool;
            this.pinned = new SegmentBufferPool.Entry[types.length];
        }

        boolean isBypass(int projIdx) {
            return bypassPool != null && bypassPool[projIdx];
        }

        ColumnSegment.DecodeScratch alwaysScratchFor(int projIdx) {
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
        for (DynamicJoinFilter df : dynamicFilters) {
            if (checkDynamicFilterZoneMap(df, rg) == -1) {
                return;
            }
        }

        ScanState st = (ScanState) localState;
        DataChunk chunk = st.chunk;
        boolean simd = ctx.isSimdEnabled();
        SegmentBufferPool pool = rg.bufferPool();
        SegmentBufferPool.Entry[] pinned = st.pinned;

        // Lazy segment array: only decode filter columns first; decode payload columns ONLY if rows survive!
        ColumnSegment[] segs = new ColumnSegment[projectedCols.length];
        boolean noRowFilters = (allFiltersGuaranteed || filters.isEmpty()) && dynamicFilters.isEmpty();

        try {
            if (noRowFilters) {
                for (int c = 0; c < projectedCols.length; c++) {
                    segs[c] = rg.pinColumn(projectedCols[c], st.isBypass(c) ? st.alwaysScratchFor(c) : null, st.isBypass(c), simd, pinned, c);
                }
            } else {
                for (int fc : filterColIndices) {
                    segs[fc] = rg.pinColumn(projectedCols[fc], st.isBypass(fc) ? st.alwaysScratchFor(fc) : null, st.isBypass(fc), simd, pinned, fc);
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
                            if (code == -1 && b.op().equals("<>") && !seg.hasNulls()) {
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
                            if (matchCnt == ds && !seg.hasNulls()) {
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
                                if (matchCnt == ds && !seg.hasNulls()) {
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
                        noRowFilters = dynamicFilters.isEmpty();
                        if (noRowFilters) {
                            for (int c = 0; c < projectedCols.length; c++) {
                                if (segs[c] == null) {
                                    segs[c] = rg.pinColumn(projectedCols[c], st.isBypass(c) ? st.alwaysScratchFor(c) : null, st.isBypass(c), simd, pinned, c);
                                }
                            }
                        }
                    }
                }
            }

            boolean payloadLoaded = noRowFilters;

            // 2. Scan RowGroup in 2048-row chunks
            for (int offset = 0; offset < rgRows; offset += VectorConstants.STANDARD_VECTOR_SIZE) {
                int len = Math.min(VectorConstants.STANDARD_VECTOR_SIZE, rgRows - offset);
                chunk.reset();
                chunk.count = len;

                if (noRowFilters) {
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
                    if (!allFiltersGuaranteed && !filters.isEmpty()) {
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
                                if (!seg.hasNulls()) {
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
                    }

                    if (remaining > 0 && !dynamicFilters.isEmpty()) {
                        for (int di = 0; di < dynamicFilters.size(); di++) {
                            remaining = applyDynamicJoinFilter(dynamicFilters.get(di), chunk, len, sel);
                            if (remaining == 0) break;
                        }
                    }
                    if (remaining == 0) {
                        continue;
                    }

                    // Lazily decode non-filter payload columns once at least 1 chunk matches
                    if (!payloadLoaded) {
                        for (int c = 0; c < projectedCols.length; c++) {
                            if (segs[c] == null) {
                                segs[c] = rg.pinColumn(projectedCols[c], st.isBypass(c) ? st.alwaysScratchFor(c) : null, st.isBypass(c), simd, pinned, c);
                            }
                        }
                        payloadLoaded = true;
                    }

                    SelectionVector activeSel = chunk.sel;
                    boolean sparseGather = activeSel != null && activeSel.size <= 128;
                    for (int c = 0; c < projectedCols.length; c++) {
                        if (!isFilterCol(c)) {
                            if (!sparseGather || !segs[c].readSelected(offset, activeSel, chunk.vectors[c])) {
                                segs[c].readSlice(offset, len, chunk.vectors[c]);
                            }
                        }
                    }
                    next.accept(chunk);
                }
            }
        } finally {
            if (pool != null) {
                for (int c = 0; c < pinned.length; c++) {
                    SegmentBufferPool.Entry e = pinned[c];
                    if (e != null) {
                        pool.unpin(e);
                        pinned[c] = null;
                    }
                }
            }
        }
    }

    private static int applyDynamicJoinFilter(DynamicJoinFilter df, DataChunk chunk, int len, SelectionVector sel) {
        int[] outIdx = sel.indices;
        int out = 0;
        long[] bits = df.bits;
        switch (df.kind) {
            case DIRECT_BITSET -> {
                IntColumnVector v = (IntColumnVector) chunk.vectors[df.projCol];
                int[] data = v.data;
                int min = df.minInt;
                int max = df.maxInt;
                if (chunk.sel == null) {
                    if (v.validity.allValid) {
                        for (int i = 0; i < len; i++) {
                            int k = data[i];
                            if (k >= min && k <= max) {
                                int off = k - min;
                                if ((bits[off >>> 6] & (1L << (off & 63))) != 0L) outIdx[out++] = i;
                            }
                        }
                    } else {
                        for (int i = 0; i < len; i++) {
                            if (v.validity.isValid(i)) {
                                int k = data[i];
                                if (k >= min && k <= max) {
                                    int off = k - min;
                                    if ((bits[off >>> 6] & (1L << (off & 63))) != 0L) outIdx[out++] = i;
                                }
                            }
                        }
                    }
                    if (out == 0) return 0;
                    if (out < len) {
                        sel.size = out;
                        chunk.sel = sel;
                        return out;
                    }
                    return len;
                } else {
                    int[] inIdx = chunk.sel.indices;
                    int cnt = chunk.sel.size;
                    if (v.validity.allValid) {
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            int k = data[r];
                            if (k >= min && k <= max) {
                                int off = k - min;
                                if ((bits[off >>> 6] & (1L << (off & 63))) != 0L) outIdx[out++] = r;
                            }
                        }
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            if (v.validity.isValid(r)) {
                                int k = data[r];
                                if (k >= min && k <= max) {
                                    int off = k - min;
                                    if ((bits[off >>> 6] & (1L << (off & 63))) != 0L) outIdx[out++] = r;
                                }
                            }
                        }
                    }
                    if (out == 0) return 0;
                    sel.size = out;
                    chunk.sel = sel;
                    return out;
                }
            }
            case INT_BLOOM -> {
                IntColumnVector v = (IntColumnVector) chunk.vectors[df.projCol];
                int[] data = v.data;
                int min = df.minInt;
                int max = df.maxInt;
                int bm = df.bloomMask;
                if (chunk.sel == null) {
                    if (v.validity.allValid) {
                        for (int i = 0; i < len; i++) {
                            int k = data[i];
                            if (k >= min && k <= max) {
                                int h = HashJoinTable.mix32(k);
                                long maskBits = (1L << (h >>> 26)) | (1L << ((h >>> 20) & 63));
                                if ((bits[h & bm] & maskBits) == maskBits) outIdx[out++] = i;
                            }
                        }
                    } else {
                        for (int i = 0; i < len; i++) {
                            if (v.validity.isValid(i)) {
                                int k = data[i];
                                if (k >= min && k <= max) {
                                    int h = HashJoinTable.mix32(k);
                                    long maskBits = (1L << (h >>> 26)) | (1L << ((h >>> 20) & 63));
                                    if ((bits[h & bm] & maskBits) == maskBits) outIdx[out++] = i;
                                }
                            }
                        }
                    }
                    if (out == 0) return 0;
                    if (out < len) {
                        sel.size = out;
                        chunk.sel = sel;
                        return out;
                    }
                    return len;
                } else {
                    int[] inIdx = chunk.sel.indices;
                    int cnt = chunk.sel.size;
                    if (v.validity.allValid) {
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            int k = data[r];
                            if (k >= min && k <= max) {
                                int h = HashJoinTable.mix32(k);
                                long maskBits = (1L << (h >>> 26)) | (1L << ((h >>> 20) & 63));
                                if ((bits[h & bm] & maskBits) == maskBits) outIdx[out++] = r;
                            }
                        }
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            if (v.validity.isValid(r)) {
                                int k = data[r];
                                if (k >= min && k <= max) {
                                    int h = HashJoinTable.mix32(k);
                                    long maskBits = (1L << (h >>> 26)) | (1L << ((h >>> 20) & 63));
                                    if ((bits[h & bm] & maskBits) == maskBits) outIdx[out++] = r;
                                }
                            }
                        }
                    }
                    if (out == 0) return 0;
                    sel.size = out;
                    chunk.sel = sel;
                    return out;
                }
            }
            case LONG_BLOOM -> {
                LongColumnVector v = (LongColumnVector) chunk.vectors[df.projCol];
                long[] data = v.data;
                long min = df.minLong;
                long max = df.maxLong;
                int bm = df.bloomMask;
                if (chunk.sel == null) {
                    if (v.validity.allValid) {
                        for (int i = 0; i < len; i++) {
                            long k = data[i];
                            if (k >= min && k <= max) {
                                long h = HashJoinTable.mix64(k);
                                long maskBits = (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                                if ((bits[((int) h) & bm] & maskBits) == maskBits) outIdx[out++] = i;
                            }
                        }
                    } else {
                        for (int i = 0; i < len; i++) {
                            if (v.validity.isValid(i)) {
                                long k = data[i];
                                if (k >= min && k <= max) {
                                    long h = HashJoinTable.mix64(k);
                                    long maskBits = (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                                    if ((bits[((int) h) & bm] & maskBits) == maskBits) outIdx[out++] = i;
                                }
                            }
                        }
                    }
                    if (out == 0) return 0;
                    if (out < len) {
                        sel.size = out;
                        chunk.sel = sel;
                        return out;
                    }
                    return len;
                } else {
                    int[] inIdx = chunk.sel.indices;
                    int cnt = chunk.sel.size;
                    if (v.validity.allValid) {
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            long k = data[r];
                            if (k >= min && k <= max) {
                                long h = HashJoinTable.mix64(k);
                                long maskBits = (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                                if ((bits[((int) h) & bm] & maskBits) == maskBits) outIdx[out++] = r;
                            }
                        }
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            if (v.validity.isValid(r)) {
                                long k = data[r];
                                if (k >= min && k <= max) {
                                    long h = HashJoinTable.mix64(k);
                                    long maskBits = (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                                    if ((bits[((int) h) & bm] & maskBits) == maskBits) outIdx[out++] = r;
                                }
                            }
                        }
                    }
                    if (out == 0) return 0;
                    sel.size = out;
                    chunk.sel = sel;
                    return out;
                }
            }
            case PACKED_TWO_INT_BLOOM -> {
                IntColumnVector v0 = (IntColumnVector) chunk.vectors[df.projCol];
                IntColumnVector v1 = (IntColumnVector) chunk.vectors[df.projCol2];
                int[] d0 = v0.data;
                int[] d1 = v1.data;
                int bm = df.bloomMask;
                boolean allValid = v0.validity.allValid && v1.validity.allValid;
                if (chunk.sel == null) {
                    if (allValid) {
                        for (int i = 0; i < len; i++) {
                            long h = HashJoinTable.mix64(HashJoinTable.packTwoInts(d0[i], d1[i]));
                            long maskBits = (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                            if ((bits[((int) h) & bm] & maskBits) == maskBits) outIdx[out++] = i;
                        }
                    } else {
                        for (int i = 0; i < len; i++) {
                            if (v0.validity.isValid(i) && v1.validity.isValid(i)) {
                                long h = HashJoinTable.mix64(HashJoinTable.packTwoInts(d0[i], d1[i]));
                                long maskBits = (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                                if ((bits[((int) h) & bm] & maskBits) == maskBits) outIdx[out++] = i;
                            }
                        }
                    }
                    if (out == 0) return 0;
                    if (out < len) {
                        sel.size = out;
                        chunk.sel = sel;
                        return out;
                    }
                    return len;
                } else {
                    int[] inIdx = chunk.sel.indices;
                    int cnt = chunk.sel.size;
                    if (allValid) {
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            long h = HashJoinTable.mix64(HashJoinTable.packTwoInts(d0[r], d1[r]));
                            long maskBits = (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                            if ((bits[((int) h) & bm] & maskBits) == maskBits) outIdx[out++] = r;
                        }
                    } else {
                        for (int i = 0; i < cnt; i++) {
                            int r = inIdx[i];
                            if (v0.validity.isValid(r) && v1.validity.isValid(r)) {
                                long h = HashJoinTable.mix64(HashJoinTable.packTwoInts(d0[r], d1[r]));
                                long maskBits = (1L << (int) (h >>> 58)) | (1L << (int) ((h >>> 52) & 63));
                                if ((bits[((int) h) & bm] & maskBits) == maskBits) outIdx[out++] = r;
                            }
                        }
                    }
                    if (out == 0) return 0;
                    sel.size = out;
                    chunk.sel = sel;
                    return out;
                }
            }
        }
        return chunk.size();
    }

    private int checkDynamicFilterZoneMap(DynamicJoinFilter df, RowGroup rg) {
        return switch (df.kind) {
            case DIRECT_BITSET, INT_BLOOM ->
                    rg.zoneMaps[projectedCols[df.projCol]].canSkipIntRange(df.minInt, true, df.maxInt, true) ? -1 : 0;
            case LONG_BLOOM ->
                    rg.zoneMaps[projectedCols[df.projCol]].canSkipLongRange(df.minLong, true, df.maxLong, true) ? -1 : 0;
            case PACKED_TWO_INT_BLOOM -> 0;
        };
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
