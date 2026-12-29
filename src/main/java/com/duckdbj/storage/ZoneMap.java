package com.duckdbj.storage;

/**
 * Per-column, per-RowGroup min/max statistics for zone-map pruning and all-match bypassing.
 */
public final class ZoneMap {
    public int minInt = Integer.MAX_VALUE;
    public int maxInt = Integer.MIN_VALUE;
    public long minLong = Long.MAX_VALUE;
    public long maxLong = Long.MIN_VALUE;
    public double minDouble = Double.POSITIVE_INFINITY;
    public double maxDouble = Double.NEGATIVE_INFINITY;
    public boolean hasNulls = false;
    public int rowCount = 0;
    public int validCount = 0;

    public void updateInt(int v) {
        if (v < minInt) minInt = v;
        if (v > maxInt) maxInt = v;
        validCount++;
    }

    public void updateLong(long v) {
        if (v < minLong) minLong = v;
        if (v > maxLong) maxLong = v;
        validCount++;
    }

    public void updateDouble(double v) {
        if (v < minDouble) minDouble = v;
        if (v > maxDouble) maxDouble = v;
        validCount++;
    }

    public boolean canSkipIntCmp(int val, int cmpOp) {
        if (validCount == 0) return true;
        // cmpOp: 0=EQ, 1=NEQ, 2=LT, 3=LE, 4=GT, 5=GE
        return switch (cmpOp) {
            case 0 -> val < minInt || val > maxInt;
            case 1 -> minInt == maxInt && minInt == val && !hasNulls;
            case 2 -> minInt >= val;
            case 3 -> minInt > val;
            case 4 -> maxInt <= val;
            case 5 -> maxInt < val;
            default -> false;
        };
    }

    public boolean allMatchIntCmp(int val, int cmpOp) {
        if (hasNulls || validCount == 0) return false;
        return switch (cmpOp) {
            case 0 -> minInt == maxInt && minInt == val;
            case 1 -> val < minInt || val > maxInt;
            case 2 -> maxInt < val;
            case 3 -> maxInt <= val;
            case 4 -> minInt > val;
            case 5 -> minInt >= val;
            default -> false;
        };
    }

    public boolean canSkipIntRange(int low, boolean lowIncl, int high, boolean highIncl) {
        if (validCount == 0) return true;
        boolean skipLow = lowIncl ? maxInt < low : maxInt <= low;
        boolean skipHigh = highIncl ? minInt > high : minInt >= high;
        return skipLow || skipHigh;
    }

    public boolean allMatchIntRange(int low, boolean lowIncl, int high, boolean highIncl) {
        if (hasNulls || validCount == 0) return false;
        boolean okLow = lowIncl ? minInt >= low : minInt > low;
        boolean okHigh = highIncl ? maxInt <= high : maxInt < high;
        return okLow && okHigh;
    }

    public boolean canSkipDoubleCmp(double val, int cmpOp) {
        if (validCount == 0) return true;
        return switch (cmpOp) {
            case 0 -> val < minDouble || val > maxDouble;
            case 1 -> minDouble == maxDouble && minDouble == val && !hasNulls;
            case 2 -> minDouble >= val;
            case 3 -> minDouble > val;
            case 4 -> maxDouble <= val;
            case 5 -> maxDouble < val;
            default -> false;
        };
    }

    public boolean allMatchDoubleCmp(double val, int cmpOp) {
        if (hasNulls || validCount == 0) return false;
        return switch (cmpOp) {
            case 0 -> minDouble == maxDouble && minDouble == val;
            case 1 -> val < minDouble || val > maxDouble;
            case 2 -> maxDouble < val;
            case 3 -> maxDouble <= val;
            case 4 -> minDouble > val;
            case 5 -> minDouble >= val;
            default -> false;
        };
    }

    public boolean canSkipDoubleRange(double low, boolean lowIncl, double high, boolean highIncl) {
        if (validCount == 0) return true;
        boolean skipLow = lowIncl ? maxDouble < low : maxDouble <= low;
        boolean skipHigh = highIncl ? minDouble > high : minDouble >= high;
        return skipLow || skipHigh;
    }

    public boolean allMatchDoubleRange(double low, boolean lowIncl, double high, boolean highIncl) {
        if (hasNulls || validCount == 0) return false;
        boolean okLow = lowIncl ? minDouble >= low : minDouble > low;
        boolean okHigh = highIncl ? maxDouble <= high : maxDouble < high;
        return okLow && okHigh;
    }

    public boolean canSkipLongCmp(long val, int cmpOp) {
        if (validCount == 0) return true;
        return switch (cmpOp) {
            case 0 -> val < minLong || val > maxLong;
            case 1 -> minLong == maxLong && minLong == val && !hasNulls;
            case 2 -> minLong >= val;
            case 3 -> minLong > val;
            case 4 -> maxLong <= val;
            case 5 -> maxLong < val;
            default -> false;
        };
    }

    public boolean allMatchLongCmp(long val, int cmpOp) {
        if (hasNulls || validCount == 0) return false;
        return switch (cmpOp) {
            case 0 -> minLong == maxLong && minLong == val;
            case 1 -> val < minLong || val > maxLong;
            case 2 -> maxLong < val;
            case 3 -> maxLong <= val;
            case 4 -> minLong > val;
            case 5 -> minLong >= val;
            default -> false;
        };
    }

    public boolean canSkipLongRange(long low, boolean lowIncl, long high, boolean highIncl) {
        if (validCount == 0) return true;
        boolean skipLow = lowIncl ? maxLong < low : maxLong <= low;
        boolean skipHigh = highIncl ? minLong > high : minLong >= high;
        return skipLow || skipHigh;
    }

    public boolean allMatchLongRange(long low, boolean lowIncl, long high, boolean highIncl) {
        if (hasNulls || validCount == 0) return false;
        boolean okLow = lowIncl ? minLong >= low : minLong > low;
        boolean okHigh = highIncl ? maxLong <= high : maxLong < high;
        return okLow && okHigh;
    }
}

