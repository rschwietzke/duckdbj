package com.duckdbj.exec;

import com.duckdbj.plan.BoundExpr;
import com.duckdbj.types.DataType;
import com.duckdbj.vector.BooleanColumnVector;
import com.duckdbj.vector.ColumnVector;
import com.duckdbj.vector.DataChunk;
import com.duckdbj.vector.DoubleColumnVector;
import com.duckdbj.vector.IntColumnVector;
import com.duckdbj.vector.LongColumnVector;
import com.duckdbj.vector.SelectionVector;
import com.duckdbj.vector.StringColumnVector;
import com.duckdbj.vector.VectorConstants;

/**
 * Vectorized HashJoin probe operator with batched match gathering.
 * Probe loops record (buildRow, probeRow) pairs into primitive int[] arrays, then
 * flushBatch gathers each column in a single tight typed loop (zero per-row dispatch!).
 */
public final class HashJoinProbeOperator implements PhysicalOperator {
    private final HashJoinBuildSink buildSink;
    private final int[] probeKeyCols;
    private final DataType[] outputTypes;
    private final BoundExpr residualFilter;
    private final int buildColCount;

    public HashJoinProbeOperator(HashJoinBuildSink buildSink, int[] probeKeyCols,
                                 DataType[] outputTypes, BoundExpr residualFilter, int buildColCount) {
        this.buildSink = buildSink;
        this.probeKeyCols = probeKeyCols;
        this.outputTypes = outputTypes;
        this.residualFilter = residualFilter;
        this.buildColCount = buildColCount;
    }

    @Override
    public LocalState createLocalState(ExecutionContext ctx) {
        HashJoinTable ht = buildSink.hashTable();
        DataChunk out = DataChunk.allocate(outputTypes, VectorConstants.STANDARD_VECTOR_SIZE);
        SelectionVector selScratch = residualFilter != null ? new SelectionVector(VectorConstants.STANDARD_VECTOR_SIZE) : null;
        return new ProbeState(ht, out, selScratch, ctx.isSimdEnabled());
    }

    private final class ProbeState implements LocalState {
        final HashJoinTable ht;
        final DataChunk out;
        final SelectionVector selScratch;
        final boolean simd;
        final int[] matchBuild = new int[VectorConstants.STANDARD_VECTOR_SIZE];
        final int[] matchProbe = new int[VectorConstants.STANDARD_VECTOR_SIZE];
        int matchCount = 0;

        ProbeState(HashJoinTable ht, DataChunk out, SelectionVector selScratch, boolean simd) {
            this.ht = ht;
            this.out = out;
            this.selScratch = selScratch;
            this.simd = simd;
        }

        private void flushBatch(DataChunk probe, Consumer next) {
            int m = matchCount;
            if (m == 0) return;
            matchCount = 0;
            out.reset();
            out.count = m;
            out.sel = null;

            ColumnarBuffer payload = ht.payload;
            int[] mb = matchBuild;
            int[] mp = matchProbe;

            // Gather build-side columns in tight typed loops
            for (int c = 0; c < buildColCount; c++) {
                ColumnVector dst = out.vectors[c];
                boolean hasNulls = payload.nullBits[c] != null;
                switch (outputTypes[c]) {
                    case INTEGER, DATE -> {
                        int[] src = payload.intCols[c];
                        int[] d = ((IntColumnVector) dst).data;
                        if (!hasNulls) {
                            for (int i = 0; i < m; i++) d[i] = src[mb[i]];
                        } else {
                            for (int i = 0; i < m; i++) {
                                int br = mb[i];
                                if (payload.isValid(c, br)) d[i] = src[br];
                                else dst.validity.setNull(i, dst.capacity);
                            }
                        }
                    }
                    case BIGINT -> {
                        long[] src = payload.longCols[c];
                        long[] d = ((LongColumnVector) dst).data;
                        if (!hasNulls) {
                            for (int i = 0; i < m; i++) d[i] = src[mb[i]];
                        } else {
                            for (int i = 0; i < m; i++) {
                                int br = mb[i];
                                if (payload.isValid(c, br)) d[i] = src[br];
                                else dst.validity.setNull(i, dst.capacity);
                            }
                        }
                    }
                    case DOUBLE -> {
                        double[] src = payload.doubleCols[c];
                        double[] d = ((DoubleColumnVector) dst).data;
                        if (!hasNulls) {
                            for (int i = 0; i < m; i++) d[i] = src[mb[i]];
                        } else {
                            for (int i = 0; i < m; i++) {
                                int br = mb[i];
                                if (payload.isValid(c, br)) d[i] = src[br];
                                else dst.validity.setNull(i, dst.capacity);
                            }
                        }
                    }
                    case BOOLEAN -> {
                        byte[] src = payload.boolCols[c];
                        byte[] d = ((BooleanColumnVector) dst).data;
                        if (!hasNulls) {
                            for (int i = 0; i < m; i++) d[i] = src[mb[i]];
                        } else {
                            for (int i = 0; i < m; i++) {
                                int br = mb[i];
                                if (payload.isValid(c, br)) d[i] = src[br];
                                else dst.validity.setNull(i, dst.capacity);
                            }
                        }
                    }
                    case VARCHAR -> {
                        StringColumnVector sv = (StringColumnVector) dst;
                        byte[] sb = payload.strBytes[c];
                        int[] so = payload.strOffsets[c];
                        int[] sl = payload.strLengths[c];
                        for (int i = 0; i < m; i++) {
                            int br = mb[i];
                            if (hasNulls && !payload.isValid(c, br)) {
                                sv.validity.setNull(i, sv.capacity);
                            } else {
                                sv.setString(i, sb, so[br], sl[br]);
                            }
                        }
                    }
                }
            }

            // Gather probe-side columns in tight typed loops
            int pCols = probe.vectors.length;
            for (int c = 0; c < pCols; c++) {
                ColumnVector src = probe.vectors[c];
                ColumnVector dst = out.vectors[buildColCount + c];
                boolean allValid = src.validity.allValid;
                switch (src.type) {
                    case INTEGER, DATE -> {
                        int[] s = ((IntColumnVector) src).data;
                        int[] d = ((IntColumnVector) dst).data;
                        if (allValid) {
                            for (int i = 0; i < m; i++) d[i] = s[mp[i]];
                        } else {
                            for (int i = 0; i < m; i++) {
                                int pr = mp[i];
                                if (src.validity.isValid(pr)) d[i] = s[pr];
                                else dst.validity.setNull(i, dst.capacity);
                            }
                        }
                    }
                    case BIGINT -> {
                        long[] s = ((LongColumnVector) src).data;
                        long[] d = ((LongColumnVector) dst).data;
                        if (allValid) {
                            for (int i = 0; i < m; i++) d[i] = s[mp[i]];
                        } else {
                            for (int i = 0; i < m; i++) {
                                int pr = mp[i];
                                if (src.validity.isValid(pr)) d[i] = s[pr];
                                else dst.validity.setNull(i, dst.capacity);
                            }
                        }
                    }
                    case DOUBLE -> {
                        double[] s = ((DoubleColumnVector) src).data;
                        double[] d = ((DoubleColumnVector) dst).data;
                        if (allValid) {
                            for (int i = 0; i < m; i++) d[i] = s[mp[i]];
                        } else {
                            for (int i = 0; i < m; i++) {
                                int pr = mp[i];
                                if (src.validity.isValid(pr)) d[i] = s[pr];
                                else dst.validity.setNull(i, dst.capacity);
                            }
                        }
                    }
                    case BOOLEAN -> {
                        byte[] s = ((BooleanColumnVector) src).data;
                        byte[] d = ((BooleanColumnVector) dst).data;
                        if (allValid) {
                            for (int i = 0; i < m; i++) d[i] = s[mp[i]];
                        } else {
                            for (int i = 0; i < m; i++) {
                                int pr = mp[i];
                                if (src.validity.isValid(pr)) d[i] = s[pr];
                                else dst.validity.setNull(i, dst.capacity);
                            }
                        }
                    }
                    case VARCHAR -> {
                        StringColumnVector ssv = (StringColumnVector) src;
                        StringColumnVector dsv = (StringColumnVector) dst;
                        for (int i = 0; i < m; i++) {
                            int pr = mp[i];
                            if (!allValid && !ssv.validity.isValid(pr)) {
                                dsv.validity.setNull(i, dsv.capacity);
                            } else {
                                dsv.setString(i, ssv.getBytesRef(pr), ssv.getOffset(pr), ssv.getLength(pr));
                            }
                        }
                    }
                }
            }

            if (residualFilter != null) {
                int rem = ExprEvaluator.applyFilter(residualFilter, out, selScratch, simd);
                if (rem > 0) next.accept(out);
            } else {
                next.accept(out);
            }
        }

        @Override
        public void execute(DataChunk probe, Consumer next) {
            if (ht.payload.rowCount == 0) return;
            int n = probe.size();
            if (n == 0) return;
            SelectionVector sel = probe.sel;
            int[] idx = sel != null ? sel.indices : null;
            int[] mb = matchBuild;
            int[] mp = matchProbe;

            switch (ht.mode) {
                case DIRECT_INT -> {
                    int[] pk = ((IntColumnVector) probe.vectors[probeKeyCols[0]]).data;
                    boolean probeAllValid = probe.vectors[probeKeyCols[0]].validity.allValid;
                    int[] direct = ht.directRow;
                    int min = ht.minInt;
                    int max = ht.maxInt;
                    if (idx == null && probeAllValid) {
                        for (int i = 0; i < n; i++) {
                            int k = pk[i];
                            if (k >= min && k <= max) {
                                int br = direct[k - min];
                                if (br >= 0) {
                                    mb[matchCount] = br;
                                    mp[matchCount] = i;
                                    if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                        flushBatch(probe, next);
                                    }
                                }
                            }
                        }
                    } else if (probeAllValid) {
                        for (int i = 0; i < n; i++) {
                            int pr = idx[i];
                            int k = pk[pr];
                            if (k >= min && k <= max) {
                                int br = direct[k - min];
                                if (br >= 0) {
                                    mb[matchCount] = br;
                                    mp[matchCount] = pr;
                                    if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                        flushBatch(probe, next);
                                    }
                                }
                            }
                        }
                    } else {
                        for (int i = 0; i < n; i++) {
                            int pr = idx != null ? idx[i] : i;
                            if (!probe.vectors[probeKeyCols[0]].validity.isValid(pr)) continue;
                            int k = pk[pr];
                            if (k >= min && k <= max) {
                                int br = direct[k - min];
                                if (br >= 0) {
                                    mb[matchCount] = br;
                                    mp[matchCount] = pr;
                                    if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                        flushBatch(probe, next);
                                    }
                                }
                            }
                        }
                    }
                }
                case INT_KEY -> {
                    int[] pk = ((IntColumnVector) probe.vectors[probeKeyCols[0]]).data;
                    boolean probeAllValid = probe.vectors[probeKeyCols[0]].validity.allValid;
                    int[] head = ht.head;
                    int[] nextArr = ht.next;
                    int[] bKeys = ht.intKeys;
                    int mask = ht.mask;
                    int min = ht.minInt;
                    int max = ht.maxInt;
                    boolean bloom = ht.useBloom;
                    for (int i = 0; i < n; i++) {
                        int pr = idx != null ? idx[i] : i;
                        if (!probeAllValid && !probe.vectors[probeKeyCols[0]].validity.isValid(pr)) continue;
                        int k = pk[pr];
                        if (k < min || k > max) continue;
                        int h = HashJoinTable.mix32(k);
                        if (bloom && !ht.probeBloomInt(h)) continue;
                        int br = head[h & mask];
                        while (br != -1) {
                            if (bKeys[br] == k) {
                                mb[matchCount] = br;
                                mp[matchCount] = pr;
                                if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                    flushBatch(probe, next);
                                }
                            }
                            br = nextArr[br];
                        }
                    }
                }
                case LONG_KEY -> {
                    int[] head = ht.head;
                    int[] nextArr = ht.next;
                    long[] bKeys = ht.longKeys;
                    int mask = ht.mask;
                    long min = ht.minLong;
                    long max = ht.maxLong;
                    boolean bloom = ht.useBloom;
                    if (probeKeyCols.length == 1) {
                        long[] pk = ((LongColumnVector) probe.vectors[probeKeyCols[0]]).data;
                        boolean probeAllValid = probe.vectors[probeKeyCols[0]].validity.allValid;
                        for (int i = 0; i < n; i++) {
                            int pr = idx != null ? idx[i] : i;
                            if (!probeAllValid && !probe.vectors[probeKeyCols[0]].validity.isValid(pr)) continue;
                            long k = pk[pr];
                            if (k < min || k > max) continue;
                            long h = HashJoinTable.mix64(k);
                            if (bloom && !ht.probeBloomLong(h)) continue;
                            int br = head[((int) h) & mask];
                            while (br != -1) {
                                if (bKeys[br] == k) {
                                    mb[matchCount] = br;
                                    mp[matchCount] = pr;
                                    if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                        flushBatch(probe, next);
                                    }
                                }
                                br = nextArr[br];
                            }
                        }
                    } else {
                        int[] pk0 = ((IntColumnVector) probe.vectors[probeKeyCols[0]]).data;
                        int[] pk1 = ((IntColumnVector) probe.vectors[probeKeyCols[1]]).data;
                        boolean av0 = probe.vectors[probeKeyCols[0]].validity.allValid;
                        boolean av1 = probe.vectors[probeKeyCols[1]].validity.allValid;
                        for (int i = 0; i < n; i++) {
                            int pr = idx != null ? idx[i] : i;
                            if (!av0 && !probe.vectors[probeKeyCols[0]].validity.isValid(pr)) continue;
                            if (!av1 && !probe.vectors[probeKeyCols[1]].validity.isValid(pr)) continue;
                            long k = HashJoinTable.packTwoInts(pk0[pr], pk1[pr]);
                            if (k < min || k > max) continue;
                            long h = HashJoinTable.mix64(k);
                            if (bloom && !ht.probeBloomLong(h)) continue;
                            int br = head[((int) h) & mask];
                            while (br != -1) {
                                if (bKeys[br] == k) {
                                    mb[matchCount] = br;
                                    mp[matchCount] = pr;
                                    if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                        flushBatch(probe, next);
                                    }
                                }
                                br = nextArr[br];
                            }
                        }
                    }
                }
                case GENERAL -> {
                    int[] head = ht.head;
                    int[] nextArr = ht.next;
                    int mask = ht.mask;
                    for (int i = 0; i < n; i++) {
                        int pr = idx != null ? idx[i] : i;
                        boolean anyNull = false;
                        for (int pc : probeKeyCols) {
                            if (!probe.vectors[pc].validity.isValid(pr)) { anyNull = true; break; }
                        }
                        if (anyNull) continue;
                        long h = ht.hashProbeRow(probe, probeKeyCols, pr);
                        int br = head[((int) h) & mask];
                        while (br != -1) {
                            if (ht.keysEqual(br, probe, probeKeyCols, pr)) {
                                mb[matchCount] = br;
                                mp[matchCount] = pr;
                                if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                    flushBatch(probe, next);
                                }
                            }
                            br = nextArr[br];
                        }
                    }
                }
            }
            // Flush remaining matches from this probe chunk before probe chunk is reused
            flushBatch(probe, next);
        }
    }
}
