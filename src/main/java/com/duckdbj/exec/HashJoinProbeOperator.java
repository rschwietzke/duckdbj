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
    private final HashJoinTable fixedTable;
    private final int[] probeKeyCols;
    private final DataType[] outputTypes;
    private final BoundExpr residualFilter;
    private final int buildColCount;

    public HashJoinProbeOperator(HashJoinBuildSink buildSink, int[] probeKeyCols,
                                 DataType[] outputTypes, BoundExpr residualFilter, int buildColCount) {
        this.buildSink = buildSink;
        this.fixedTable = null;
        this.probeKeyCols = probeKeyCols;
        this.outputTypes = outputTypes;
        this.residualFilter = residualFilter;
        this.buildColCount = buildColCount;
    }

    public HashJoinProbeOperator(HashJoinTable fixedTable, int[] probeKeyCols,
                                 DataType[] outputTypes, BoundExpr residualFilter, int buildColCount) {
        this.buildSink = null;
        this.fixedTable = fixedTable;
        this.probeKeyCols = probeKeyCols;
        this.outputTypes = outputTypes;
        this.residualFilter = residualFilter;
        this.buildColCount = buildColCount;
    }

    public int buildColCount() {
        return buildColCount;
    }

    @Override
    public LocalState createLocalState(ExecutionContext ctx) {
        HashJoinTable ht = fixedTable != null ? fixedTable : buildSink.hashTable();
        DataChunk out = DataChunk.allocate(outputTypes, VectorConstants.STANDARD_VECTOR_SIZE);
        SelectionVector selScratch = residualFilter != null ? new SelectionVector(VectorConstants.STANDARD_VECTOR_SIZE) : null;
        return new ProbeState(ht, out, selScratch, ctx.isSimdEnabled());
    }

    ProbeState createReusableProbeState(ExecutionContext ctx) {
        DataChunk out = DataChunk.allocate(outputTypes, VectorConstants.STANDARD_VECTOR_SIZE);
        SelectionVector selScratch = residualFilter != null ? new SelectionVector(VectorConstants.STANDARD_VECTOR_SIZE) : null;
        return new ProbeState(null, out, selScratch, ctx.isSimdEnabled());
    }

    final class ProbeState implements LocalState {
        HashJoinTable ht;
        final DataChunk out;
        final SelectionVector selScratch;
        final boolean simd;
        final int[] matchBuild = new int[VectorConstants.STANDARD_VECTOR_SIZE];
        final int[] matchProbe = new int[VectorConstants.STANDARD_VECTOR_SIZE];
        int matchCount = 0;
        boolean probeIdentity = false;

        // Per-dictionary probe cache for STR_KEY joins (-2=unresolved, -1=no match, >=0=unique build row, -3=multi-match)
        byte[][] lastProbeDict;
        int lastProbeDictSize;
        long[] probeDictHashes;
        int[] probeDictMatch;

        ProbeState(HashJoinTable ht, DataChunk out, SelectionVector selScratch, boolean simd) {
            this.ht = ht;
            this.out = out;
            this.selScratch = selScratch;
            this.simd = simd;
        }

        void resetTable(HashJoinTable nextHt) {
            this.ht = nextHt;
            this.matchCount = 0;
            this.probeIdentity = false;
            this.lastProbeDict = null;
        }

        private void flushBatch(DataChunk probe, Consumer next) {
            int m = matchCount;
            boolean isProbeId = probeIdentity;
            probeIdentity = false;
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
                        byte[][] bDict = ht.buildDictValues != null ? ht.buildDictValues[c] : null;
                        if (bDict != null) {
                            int[] bCodes = ht.buildDictCodes[c];
                            sv.isDictionaryEncoded = true;
                            sv.dictValues = bDict;
                            sv.dictSize = bDict.length;
                            sv.ensureDictCodes(m);
                            int[] dc = sv.dictCodes;
                            if (!hasNulls) {
                                for (int i = 0; i < m; i++) dc[i] = bCodes[mb[i]];
                            } else {
                                for (int i = 0; i < m; i++) {
                                    int code = bCodes[mb[i]];
                                    if (code < 0) {
                                        dc[i] = 0;
                                        sv.validity.setNull(i, sv.capacity);
                                    } else {
                                        dc[i] = code;
                                    }
                                }
                            }
                        } else {
                            byte[] sb = payload.strBytes[c];
                            int[] so = payload.strOffsets[c];
                            int[] sl = payload.strLengths[c];
                            sv.setExternalBuffer(sb);
                            sv.ensureCapacity(m);
                            int[] dOff = sv.offsets;
                            int[] dLen = sv.lengths;
                            if (!hasNulls) {
                                for (int i = 0; i < m; i++) {
                                    int br = mb[i];
                                    dOff[i] = so[br];
                                    dLen[i] = sl[br];
                                }
                            } else {
                                for (int i = 0; i < m; i++) {
                                    int br = mb[i];
                                    if (!payload.isValid(c, br)) {
                                        dOff[i] = 0;
                                        dLen[i] = 0;
                                        sv.validity.setNull(i, sv.capacity);
                                    } else {
                                        dOff[i] = so[br];
                                        dLen[i] = sl[br];
                                    }
                                }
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
                            if (isProbeId) {
                                System.arraycopy(s, 0, d, 0, m);
                            } else {
                                for (int i = 0; i < m; i++) d[i] = s[mp[i]];
                            }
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
                            if (isProbeId) {
                                System.arraycopy(s, 0, d, 0, m);
                            } else {
                                for (int i = 0; i < m; i++) d[i] = s[mp[i]];
                            }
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
                            if (isProbeId) {
                                System.arraycopy(s, 0, d, 0, m);
                            } else {
                                for (int i = 0; i < m; i++) d[i] = s[mp[i]];
                            }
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
                            if (isProbeId) {
                                System.arraycopy(s, 0, d, 0, m);
                            } else {
                                for (int i = 0; i < m; i++) d[i] = s[mp[i]];
                            }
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
                        if (ssv.isDictionaryEncoded) {
                            dsv.isDictionaryEncoded = true;
                            dsv.dictValues = ssv.dictValues;
                            dsv.dictSize = ssv.dictSize;
                            dsv.ensureDictCodes(m);
                            int[] sc = ssv.dictCodes;
                            int[] dc = dsv.dictCodes;
                            if (allValid) {
                                for (int i = 0; i < m; i++) dc[i] = sc[mp[i]];
                            } else {
                                for (int i = 0; i < m; i++) {
                                    int pr = mp[i];
                                    if (!ssv.validity.isValid(pr)) {
                                        dc[i] = 0;
                                        dsv.validity.setNull(i, dsv.capacity);
                                    } else {
                                        dc[i] = sc[pr];
                                    }
                                }
                            }
                        } else {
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
            probeIdentity = false;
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
                        boolean id = (matchCount == 0);
                        int prevK = 0;
                        int prevBr = -1;
                        boolean hasPrev = false;
                        for (int i = 0; i < n; i++) {
                            int k = pk[i];
                            int br;
                            if (hasPrev && k == prevK) {
                                br = prevBr;
                            } else {
                                br = (k >= min && k <= max) ? direct[k - min] : -1;
                                prevK = k;
                                prevBr = br;
                                hasPrev = true;
                            }
                            if (br >= 0) {
                                mb[matchCount] = br;
                                mp[matchCount] = i;
                                if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                    probeIdentity = id;
                                    flushBatch(probe, next);
                                    id = false;
                                }
                            } else {
                                id = false;
                            }
                        }
                        probeIdentity = id;
                    } else if (probeAllValid) {
                        int prevK = 0;
                        int prevBr = -1;
                        boolean hasPrev = false;
                        for (int i = 0; i < n; i++) {
                            int pr = idx[i];
                            int k = pk[pr];
                            int br;
                            if (hasPrev && k == prevK) {
                                br = prevBr;
                            } else {
                                br = (k >= min && k <= max) ? direct[k - min] : -1;
                                prevK = k;
                                prevBr = br;
                                hasPrev = true;
                            }
                            if (br >= 0) {
                                mb[matchCount] = br;
                                mp[matchCount] = pr;
                                if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                    flushBatch(probe, next);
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
                    int mask = ht.mask;
                    int min = ht.minInt;
                    int max = ht.maxInt;
                    boolean bloom = ht.useBloom;
                    long[] open = ht.openIntTable;
                    if (open != null) {
                        if (ht.uniqueIntKeys && idx == null && probeAllValid && !bloom) {
                            boolean id = (matchCount == 0);
                            int prevK = 0;
                            int prevBr = -1;
                            boolean hasPrev = false;
                            for (int i = 0; i < n; i++) {
                                int k = pk[i];
                                int br;
                                if (hasPrev && k == prevK) {
                                    br = prevBr;
                                } else {
                                    if (k < min || k > max) {
                                        br = -1;
                                    } else {
                                        br = -1;
                                        int slot = HashJoinTable.mix32(k) & mask;
                                        while (true) {
                                            long entry = open[slot];
                                            if (entry == -1L) break;
                                            if ((int) (entry >>> 32) == k) {
                                                br = (int) entry;
                                                break;
                                            }
                                            slot = (slot + 1) & mask;
                                        }
                                    }
                                    prevK = k;
                                    prevBr = br;
                                    hasPrev = true;
                                }
                                if (br >= 0) {
                                    mb[matchCount] = br;
                                    mp[matchCount] = i;
                                    if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                        probeIdentity = id;
                                        flushBatch(probe, next);
                                        id = false;
                                    }
                                } else {
                                    id = false;
                                }
                            }
                            probeIdentity = id;
                        } else if (ht.uniqueIntKeys) {
                            int prevK = 0;
                            int prevBr = -1;
                            boolean hasPrev = false;
                            for (int i = 0; i < n; i++) {
                                int pr = idx != null ? idx[i] : i;
                                if (!probeAllValid && !probe.vectors[probeKeyCols[0]].validity.isValid(pr)) continue;
                                int k = pk[pr];
                                int br;
                                if (hasPrev && k == prevK) {
                                    br = prevBr;
                                } else {
                                    if (k < min || k > max) {
                                        br = -1;
                                    } else {
                                        int h = HashJoinTable.mix32(k);
                                        if (bloom && !ht.probeBloomInt(h)) {
                                            br = -1;
                                        } else {
                                            br = -1;
                                            int slot = h & mask;
                                            while (true) {
                                                long entry = open[slot];
                                                if (entry == -1L) break;
                                                if ((int) (entry >>> 32) == k) {
                                                    br = (int) entry;
                                                    break;
                                                }
                                                slot = (slot + 1) & mask;
                                            }
                                        }
                                    }
                                    prevK = k;
                                    prevBr = br;
                                    hasPrev = true;
                                }
                                if (br >= 0) {
                                    mb[matchCount] = br;
                                    mp[matchCount] = pr;
                                    if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                        flushBatch(probe, next);
                                    }
                                }
                            }
                        } else {
                            for (int i = 0; i < n; i++) {
                                int pr = idx != null ? idx[i] : i;
                                if (!probeAllValid && !probe.vectors[probeKeyCols[0]].validity.isValid(pr)) continue;
                                int k = pk[pr];
                                if (k < min || k > max) continue;
                                int h = HashJoinTable.mix32(k);
                                if (bloom && !ht.probeBloomInt(h)) continue;
                                int slot = h & mask;
                                while (true) {
                                    long entry = open[slot];
                                    if (entry == -1L) break;
                                    if ((int) (entry >>> 32) == k) {
                                        mb[matchCount] = (int) entry;
                                        mp[matchCount] = pr;
                                        if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                            flushBatch(probe, next);
                                        }
                                    }
                                    slot = (slot + 1) & mask;
                                }
                            }
                        }
                    } else {
                        int[] head = ht.head;
                        int[] nextArr = ht.next;
                        int[] bKeys = ht.intKeys;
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
                case STR_KEY -> {
                    int[] head = ht.head;
                    int[] nextArr = ht.next;
                    int mask = ht.mask;
                    int bkc = ht.buildKeyCols[0];
                    byte[] bBytes = ht.payload.strBytes[bkc];
                    int[] bOff = ht.payload.strOffsets[bkc];
                    int[] bLen = ht.payload.strLengths[bkc];
                    long[] bHashes = ht.strHashes;
                    boolean bloom = ht.useBloom;

                    StringColumnVector sv = (StringColumnVector) probe.vectors[probeKeyCols[0]];
                    boolean probeAllValid = sv.validity.allValid;
                    if (sv.isDictionaryEncoded) {
                        byte[][] pd = sv.dictValues;
                        int ds = sv.dictSize;
                        if (lastProbeDict != pd || lastProbeDictSize != ds
                                || probeDictMatch == null || probeDictMatch.length < ds) {
                            if (probeDictMatch == null || probeDictMatch.length < ds) {
                                probeDictMatch = new int[ds];
                                probeDictHashes = new long[ds];
                            }
                            java.util.Arrays.fill(probeDictMatch, 0, ds, -2);
                            lastProbeDict = pd;
                            lastProbeDictSize = ds;
                        }
                        int[] codes = sv.dictCodes;
                        long[] dh = probeDictHashes;
                        int[] dm = probeDictMatch;
                        for (int i = 0; i < n; i++) {
                            int pr = idx != null ? idx[i] : i;
                            if (!probeAllValid && !sv.validity.isValid(pr)) continue;
                            int code = codes[pr];
                            int cached = dm[code];
                            if (cached >= 0) {
                                mb[matchCount] = cached;
                                mp[matchCount] = pr;
                                if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                    flushBatch(probe, next);
                                }
                                continue;
                            }
                            if (cached == -1) continue;
                            if (cached == -2) {
                                byte[] pb = pd[code];
                                int plen = pb.length;
                                long h = StringColumnVector.hashBytes(pb, 0, plen);
                                dh[code] = h;
                                if (bloom && !ht.probeBloomLong(h)) {
                                    dm[code] = -1;
                                    continue;
                                }
                                int firstMatch = -1;
                                int cnt = 0;
                                int br = head[((int) h) & mask];
                                while (br != -1) {
                                    if (bHashes[br] == h && bLen[br] == plen
                                            && java.util.Arrays.equals(bBytes, bOff[br], bOff[br] + plen, pb, 0, plen)) {
                                        if (cnt == 0) firstMatch = br;
                                        cnt++;
                                        mb[matchCount] = br;
                                        mp[matchCount] = pr;
                                        if (++matchCount == VectorConstants.STANDARD_VECTOR_SIZE) {
                                            flushBatch(probe, next);
                                        }
                                    }
                                    br = nextArr[br];
                                }
                                dm[code] = (cnt == 0) ? -1 : (cnt == 1 ? firstMatch : -3);
                                continue;
                            }
                            // cached == -3: multiple build rows match this probe dictionary entry
                            long h = dh[code];
                            byte[] pb = pd[code];
                            int plen = pb.length;
                            int br = head[((int) h) & mask];
                            while (br != -1) {
                                if (bHashes[br] == h && bLen[br] == plen
                                        && java.util.Arrays.equals(bBytes, bOff[br], bOff[br] + plen, pb, 0, plen)) {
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
                        byte[] pBytes = sv.bytes;
                        int[] pOff = sv.offsets;
                        int[] pLen = sv.lengths;
                        for (int i = 0; i < n; i++) {
                            int pr = idx != null ? idx[i] : i;
                            if (!probeAllValid && !sv.validity.isValid(pr)) continue;
                            int off = pOff[pr];
                            int len = pLen[pr];
                            long h = StringColumnVector.hashBytes(pBytes, off, len);
                            if (bloom && !ht.probeBloomLong(h)) continue;
                            int br = head[((int) h) & mask];
                            while (br != -1) {
                                if (bHashes[br] == h && bLen[br] == len
                                        && java.util.Arrays.equals(bBytes, bOff[br], bOff[br] + len, pBytes, off, off + len)) {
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
