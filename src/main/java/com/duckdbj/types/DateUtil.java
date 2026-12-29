package com.duckdbj.types;

/**
 * Zero-allocation date utilities representing SQL DATE as int days since 1970-01-01.
 * Algorithms adapted from Howard Hinnant's civil-from-days / days-from-civil.
 */
public final class DateUtil {
    private static final int LUT_SIZE = 47847; // 1970-01-01 .. 2100-12-31
    private static final short[] YEAR_LUT = new short[LUT_SIZE];

    static {
        for (int d = 0; d < LUT_SIZE; d++) {
            YEAR_LUT[d] = (short) extractYearSlow(d);
        }
    }

    private DateUtil() {}

    public static int daysFromCivil(int y, int m, int d) {
        y -= (m <= 2) ? 1 : 0;
        int era = (y >= 0 ? y : y - 399) / 400;
        int yoe = y - era * 400;
        int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
        int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        return era * 146097 + doe - 719468;
    }

    public static int extractYear(int epochDays) {
        if ((epochDays & 0xFFFFFFFFL) < LUT_SIZE) {
            return YEAR_LUT[epochDays];
        }
        return extractYearSlow(epochDays);
    }

    private static int extractYearSlow(int epochDays) {
        int z = epochDays + 719468;
        int era = (z >= 0 ? z : z - 146096) / 146097;
        int doe = z - era * 146097;
        int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        int y = yoe + era * 400;
        int doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        int mp = (5 * doy + 2) / 153;
        int m = mp + (mp < 10 ? 3 : -9);
        return y + (m <= 2 ? 1 : 0);
    }

    public static int extractMonth(int epochDays) {
        int z = epochDays + 719468;
        int era = (z >= 0 ? z : z - 146096) / 146097;
        int doe = z - era * 146097;
        int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        int doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        int mp = (5 * doy + 2) / 153;
        return mp + (mp < 10 ? 3 : -9);
    }

    public static int extractDay(int epochDays) {
        int z = epochDays + 719468;
        int era = (z >= 0 ? z : z - 146096) / 146097;
        int doe = z - era * 146097;
        int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        int doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        int mp = (5 * doy + 2) / 153;
        return doy - (153 * mp + 2) / 5 + 1;
    }

    public static int parseDate(String s) {
        byte[] b = s.trim().getBytes(java.nio.charset.StandardCharsets.US_ASCII);
        return parseDate(b, 0, b.length);
    }

    /**
     * Parses YYYY-MM-DD directly from ASCII bytes without allocation.
     */
    public static int parseDate(byte[] buf, int off, int len) {
        if (len != 10 || buf[off + 4] != '-' || buf[off + 7] != '-') {
            throw new IllegalArgumentException("Invalid date format: " + new String(buf, off, len, java.nio.charset.StandardCharsets.UTF_8));
        }
        int y = (buf[off] - '0') * 1000
                + (buf[off + 1] - '0') * 100
                + (buf[off + 2] - '0') * 10
                + (buf[off + 3] - '0');
        int m = (buf[off + 5] - '0') * 10 + (buf[off + 6] - '0');
        int d = (buf[off + 8] - '0') * 10 + (buf[off + 9] - '0');
        return daysFromCivil(y, m, d);
    }

    public static String formatDate(int epochDays) {
        int z = epochDays + 719468;
        int era = (z >= 0 ? z : z - 146096) / 146097;
        int doe = z - era * 146097;
        int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        int y = yoe + era * 400;
        int doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        int mp = (5 * doy + 2) / 153;
        int d = doy - (153 * mp + 2) / 5 + 1;
        int m = mp + (mp < 10 ? 3 : -9);
        y += (m <= 2 ? 1 : 0);

        char[] out = new char[10];
        out[0] = (char) ('0' + (y / 1000) % 10);
        out[1] = (char) ('0' + (y / 100) % 10);
        out[2] = (char) ('0' + (y / 10) % 10);
        out[3] = (char) ('0' + y % 10);
        out[4] = '-';
        out[5] = (char) ('0' + (m / 10) % 10);
        out[6] = (char) ('0' + m % 10);
        out[7] = '-';
        out[8] = (char) ('0' + (d / 10) % 10);
        out[9] = (char) ('0' + d % 10);
        return new String(out);
    }

    public static int addDays(int epochDays, int days) {
        return epochDays + days;
    }

    public static int addMonths(int epochDays, int months) {
        int z = epochDays + 719468;
        int era = (z >= 0 ? z : z - 146096) / 146097;
        int doe = z - era * 146097;
        int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        int y = yoe + era * 400;
        int doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        int mp = (5 * doy + 2) / 153;
        int d = doy - (153 * mp + 2) / 5 + 1;
        int m = mp + (mp < 10 ? 3 : -9);
        y += (m <= 2 ? 1 : 0);

        int totalMonths = y * 12 + (m - 1) + months;
        int ny = Math.floorDiv(totalMonths, 12);
        int nm = Math.floorMod(totalMonths, 12) + 1;
        int maxDay = daysInMonth(ny, nm);
        int nd = Math.min(d, maxDay);
        return daysFromCivil(ny, nm, nd);
    }

    public static int addYears(int epochDays, int years) {
        return addMonths(epochDays, years * 12);
    }

    public static int daysInMonth(int y, int m) {
        return switch (m) {
            case 2 -> isLeapYear(y) ? 29 : 28;
            case 4, 6, 9, 11 -> 30;
            default -> 31;
        };
    }

    public static boolean isLeapYear(int y) {
        return (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
    }
}
