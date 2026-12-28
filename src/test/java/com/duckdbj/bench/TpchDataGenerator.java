package com.duckdbj.bench;

import com.duckdbj.types.DateUtil;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

/**
 * Deterministic TPC-H data generator producing standard '|'-delimited .tbl files
 * with TPC-H schema and cardinalities for any scale factor (e.g., 0.05, 1.0).
 */
public final class TpchDataGenerator {
    public static final String[] REGIONS = {"AFRICA", "AMERICA", "ASIA", "EUROPE", "MIDDLE EAST"};
    public static final String[] NATIONS = {
            "ALGERIA", "ARGENTINA", "BRAZIL", "CANADA", "EGYPT",
            "ETHIOPIA", "FRANCE", "GERMANY", "INDIA", "INDONESIA",
            "IRAN", "IRAQ", "JAPAN", "JORDAN", "KENYA",
            "MOROCCO", "MOZAMBIQUE", "PERU", "CHINA", "ROMANIA",
            "SAUDI ARABIA", "VIETNAM", "RUSSIA", "UNITED KINGDOM", "UNITED STATES"
    };
    private static final int[] NATION_REGIONS = {
            0, 1, 1, 1, 4,
            0, 3, 3, 2, 2,
            4, 4, 2, 4, 0,
            0, 0, 1, 2, 3,
            4, 2, 3, 3, 1
    };
    public static final String[] MKT_SEGMENTS = {"AUTOMOBILE", "BUILDING", "FURNITURE", "MACHINERY", "HOUSEHOLD"};
    private static final String[] PRIORITIES = {"1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"};
    private static final String[] SHIP_MODES = {"REG AIR", "AIR", "RAIL", "SHIP", "TRUCK", "MAIL", "FOB"};
    private static final String[] SHIP_INSTRUCT = {"DELIVER IN PERSON", "COLLECT COD", "NONE", "TAKE BACK RETURN"};
    private static final String[] COLOR_WORDS = {
            "almond", "antique", "aquamarine", "azure", "beige", "bisque", "black", "blanched", "blue", "blush",
            "brown", "burlywood", "burnished", "chartreuse", "chiffon", "chocolate", "coral", "cornflower", "cornsilk", "cream",
            "cyan", "dark", "deep", "dim", "dodger", "drab", "firebrick", "floral", "forest", "frosted",
            "gainsboro", "ghost", "goldenrod", "green", "grey", "honeydew", "hot", "indian", "ivory", "khaki",
            "lace", "lavender", "lawn", "lemon", "light", "lime", "linen", "magenta", "maroon", "medium",
            "metallic", "midnight", "mint", "misty", "moccasin", "navajo", "navy", "olive", "orange", "orchid",
            "pale", "papaya", "peach", "peru", "pink", "plum", "powder", "puff", "purple", "red",
            "rose", "rosy", "royal", "saddle", "salmon", "sandy", "seashell", "sienna", "sky", "slate",
            "smoke", "snow", "spring", "steel", "tan", "thistle", "tomato", "turquoise", "violet", "wheat", "white", "yellow"
    };
    private static final String[] CONTAINERS = {"SM CASE", "SM BOX", "SM PACK", "SM PKG", "MED BAG", "MED BOX", "LG CASE", "JUMBO DRUM"};
    private static final String[] PART_TYPES = {"STANDARD ANODIZED TIN", "SMALL BRUSHED COPPER", "MEDIUM POLISHED BRASS", "LARGE PLATED STEEL", "ECONOMY BURNISHED NICKEL"};

    public record TableSpec(String name, String ddl, String fileName) {}

    public static final List<TableSpec> TABLES = List.of(
            new TableSpec("region", """
                    CREATE TABLE region (
                        r_regionkey INTEGER,
                        r_name VARCHAR,
                        r_comment VARCHAR
                    )""", "region.tbl"),
            new TableSpec("nation", """
                    CREATE TABLE nation (
                        n_nationkey INTEGER,
                        n_name VARCHAR,
                        n_regionkey INTEGER,
                        n_comment VARCHAR
                    )""", "nation.tbl"),
            new TableSpec("part", """
                    CREATE TABLE part (
                        p_partkey INTEGER,
                        p_name VARCHAR,
                        p_mfgr VARCHAR,
                        p_brand VARCHAR,
                        p_type VARCHAR,
                        p_size INTEGER,
                        p_container VARCHAR,
                        p_retailprice DOUBLE,
                        p_comment VARCHAR
                    )""", "part.tbl"),
            new TableSpec("supplier", """
                    CREATE TABLE supplier (
                        s_suppkey INTEGER,
                        s_name VARCHAR,
                        s_address VARCHAR,
                        s_nationkey INTEGER,
                        s_phone VARCHAR,
                        s_acctbal DOUBLE,
                        s_comment VARCHAR
                    )""", "supplier.tbl"),
            new TableSpec("partsupp", """
                    CREATE TABLE partsupp (
                        ps_partkey INTEGER,
                        ps_suppkey INTEGER,
                        ps_availqty INTEGER,
                        ps_supplycost DOUBLE,
                        ps_comment VARCHAR
                    )""", "partsupp.tbl"),
            new TableSpec("customer", """
                    CREATE TABLE customer (
                        c_custkey INTEGER,
                        c_name VARCHAR,
                        c_address VARCHAR,
                        c_nationkey INTEGER,
                        c_phone VARCHAR,
                        c_acctbal DOUBLE,
                        c_mktsegment VARCHAR,
                        c_comment VARCHAR
                    )""", "customer.tbl"),
            new TableSpec("orders", """
                    CREATE TABLE orders (
                        o_orderkey INTEGER,
                        o_custkey INTEGER,
                        o_orderstatus VARCHAR,
                        o_totalprice DOUBLE,
                        o_orderdate DATE,
                        o_orderpriority VARCHAR,
                        o_clerk VARCHAR,
                        o_shippriority INTEGER,
                        o_comment VARCHAR
                    )""", "orders.tbl"),
            new TableSpec("lineitem", """
                    CREATE TABLE lineitem (
                        l_orderkey INTEGER,
                        l_partkey INTEGER,
                        l_suppkey INTEGER,
                        l_linenumber INTEGER,
                        l_quantity DOUBLE,
                        l_extendedprice DOUBLE,
                        l_discount DOUBLE,
                        l_tax DOUBLE,
                        l_returnflag VARCHAR,
                        l_linestatus VARCHAR,
                        l_shipdate DATE,
                        l_commitdate DATE,
                        l_receiptdate DATE,
                        l_shipinstruct VARCHAR,
                        l_shipmode VARCHAR,
                        l_comment VARCHAR
                    )""", "lineitem.tbl")
    );

    private TpchDataGenerator() {}

    public static void generate(Path dir, double sf) throws IOException {
        Files.createDirectories(dir);
        Random rng = new Random(42L);

        int numParts = Math.max(100, (int) Math.round(200_000 * sf));
        int numSuppliers = Math.max(20, (int) Math.round(10_000 * sf));
        int numCustomers = Math.max(100, (int) Math.round(150_000 * sf));
        int numOrders = Math.max(500, (int) Math.round(1_500_000 * sf));

        // 1. region
        try (BufferedWriter w = writer(dir.resolve("region.tbl"))) {
            for (int i = 0; i < REGIONS.length; i++) {
                w.write(i + "|" + REGIONS[i] + "|region comment " + i + "|\n");
            }
        }

        // 2. nation
        try (BufferedWriter w = writer(dir.resolve("nation.tbl"))) {
            for (int i = 0; i < NATIONS.length; i++) {
                w.write(i + "|" + NATIONS[i] + "|" + NATION_REGIONS[i] + "|nation comment " + i + "|\n");
            }
        }

        // 3. part
        double[] partPrices = new double[numParts + 1];
        try (BufferedWriter w = writer(dir.resolve("part.tbl"))) {
            StringBuilder sb = new StringBuilder(128);
            int nc = COLOR_WORDS.length;
            for (int p = 1; p <= numParts; p++) {
                double price = (90000 + ((p / 10) % 20001) + 100 * (p % 1000)) / 100.0;
                partPrices[p] = price;
                sb.setLength(0);
                sb.append(p).append('|');
                sb.append(COLOR_WORDS[rng.nextInt(nc)]).append(' ')
                  .append(COLOR_WORDS[rng.nextInt(nc)]).append(' ')
                  .append(COLOR_WORDS[rng.nextInt(nc)]).append(' ')
                  .append(COLOR_WORDS[rng.nextInt(nc)]).append(' ')
                  .append(COLOR_WORDS[rng.nextInt(nc)]).append('|');
                sb.append("Manufacturer#").append(1 + rng.nextInt(5)).append('|');
                sb.append("Brand#").append(1 + rng.nextInt(5)).append(1 + rng.nextInt(5)).append('|');
                sb.append(PART_TYPES[rng.nextInt(PART_TYPES.length)]).append('|');
                sb.append(1 + rng.nextInt(50)).append('|');
                sb.append(CONTAINERS[rng.nextInt(CONTAINERS.length)]).append('|');
                appendMoney(sb, price);
                sb.append("|part comment|\n");
                w.write(sb.toString());
            }
        }

        // 4. supplier
        try (BufferedWriter w = writer(dir.resolve("supplier.tbl"))) {
            StringBuilder sb = new StringBuilder(128);
            for (int s = 1; s <= numSuppliers; s++) {
                sb.setLength(0);
                sb.append(s).append("|Supplier#").append(s).append("|addr").append(s).append('|');
                sb.append(rng.nextInt(25)).append("|10-100-100-").append(1000 + (s % 9000)).append('|');
                appendMoney(sb, (rng.nextInt(1_100_000) - 100_000) / 100.0);
                sb.append("|supp comment|\n");
                w.write(sb.toString());
            }
        }

        // 5. partsupp
        try (BufferedWriter w = writer(dir.resolve("partsupp.tbl"))) {
            StringBuilder sb = new StringBuilder(128);
            for (int p = 1; p <= numParts; p++) {
                for (int j = 0; j < 4; j++) {
                    int suppKey = suppKeyForPart(p, j, numSuppliers);
                    double supplyCost = (100 + rng.nextInt(99900)) / 100.0;
                    sb.setLength(0);
                    sb.append(p).append('|').append(suppKey).append('|').append(1 + rng.nextInt(9999)).append('|');
                    appendMoney(sb, supplyCost);
                    sb.append("|ps comment|\n");
                    w.write(sb.toString());
                }
            }
        }

        // 6. customer
        try (BufferedWriter w = writer(dir.resolve("customer.tbl"))) {
            StringBuilder sb = new StringBuilder(128);
            for (int c = 1; c <= numCustomers; c++) {
                sb.setLength(0);
                sb.append(c).append("|Customer#").append(c).append("|caddr").append(c).append('|');
                sb.append(rng.nextInt(25)).append("|11-200-200-").append(1000 + (c % 9000)).append('|');
                appendMoney(sb, (rng.nextInt(1_100_000) - 100_000) / 100.0);
                sb.append('|').append(MKT_SEGMENTS[rng.nextInt(MKT_SEGMENTS.length)]).append("|cust comment|\n");
                w.write(sb.toString());
            }
        }

        // 7 & 8. orders & lineitem (standard date range 1992-01-01 to 1998-08-02)
        int startDate = DateUtil.daysFromCivil(1992, 1, 1);
        int endOrderDate = DateUtil.daysFromCivil(1998, 8, 2);
        int orderDateSpan = endOrderDate - startDate;
        int currentDate = DateUtil.daysFromCivil(1995, 6, 17);

        // Pre-format dates 1992-01-01 .. 1999-06-01 to make SF 1.0 generation blazing fast!
        int maxDays = 3000;
        String[] dateCache = new String[maxDays];
        for (int i = 0; i < maxDays; i++) {
            dateCache[i] = DateUtil.formatDate(startDate + i);
        }

        try (BufferedWriter wo = writer(dir.resolve("orders.tbl"));
             BufferedWriter wl = writer(dir.resolve("lineitem.tbl"))) {
            StringBuilder sbo = new StringBuilder(128);
            StringBuilder sbl = new StringBuilder(192);
            for (int o = 1; o <= numOrders; o++) {
                int custKey = 1 + rng.nextInt(numCustomers);
                // Avoid every 3rd customer having no orders, keep standard TPC-H spirit
                if (custKey % 3 == 0) custKey = (custKey % numCustomers) + 1;
                int orderDateOff = rng.nextInt(orderDateSpan);
                int orderDate = startDate + orderDateOff;
                int lineCount = 1 + rng.nextInt(7); // average 4.0 lines per order -> ~6M at SF 1.0

                double totalPrice = 0;
                int shippedCount = 0;
                int openCount = 0;
                for (int ln = 1; ln <= lineCount; ln++) {
                    int partKey = 1 + rng.nextInt(numParts);
                    int suppKey = suppKeyForPart(partKey, rng.nextInt(4), numSuppliers);
                    int qty = 1 + rng.nextInt(50);
                    double extPrice = qty * partPrices[partKey];
                    int discCents = rng.nextInt(11); // 0.00 .. 0.10
                    double discount = discCents / 100.0;
                    int taxCents = rng.nextInt(9); // 0.00 .. 0.08
                    double tax = taxCents / 100.0;

                    int shipOff = orderDateOff + 1 + rng.nextInt(121);
                    int commitOff = orderDateOff + 30 + rng.nextInt(61);
                    int receiptOff = shipOff + 1 + rng.nextInt(30);
                    int shipDate = startDate + shipOff;
                    int receiptDate = startDate + receiptOff;

                    char returnFlag;
                    if (receiptDate <= currentDate) {
                        returnFlag = rng.nextBoolean() ? 'R' : 'A';
                    } else {
                        returnFlag = 'N';
                    }
                    char lineStatus;
                    if (shipDate > currentDate) {
                        lineStatus = 'O';
                        openCount++;
                    } else {
                        lineStatus = 'F';
                        shippedCount++;
                    }
                    totalPrice += extPrice * (1.0 - discount) * (1.0 + tax);

                    sbl.setLength(0);
                    sbl.append(o).append('|')
                       .append(partKey).append('|')
                       .append(suppKey).append('|')
                       .append(ln).append('|')
                       .append(qty).append(".00|");
                    appendMoney(sbl, extPrice);
                    sbl.append('|');
                    appendRate(sbl, discCents);
                    sbl.append('|');
                    appendRate(sbl, taxCents);
                    sbl.append('|').append(returnFlag).append('|').append(lineStatus).append('|')
                       .append(dateCache[shipOff]).append('|')
                       .append(dateCache[commitOff]).append('|')
                       .append(dateCache[receiptOff]).append('|')
                       .append(SHIP_INSTRUCT[rng.nextInt(SHIP_INSTRUCT.length)]).append('|')
                       .append(SHIP_MODES[rng.nextInt(SHIP_MODES.length)]).append("|li comment|\n");
                    wl.write(sbl.toString());
                }

                char orderStatus = (openCount == lineCount) ? 'O' : (shippedCount == lineCount ? 'F' : 'P');
                sbo.setLength(0);
                sbo.append(o).append('|').append(custKey).append('|').append(orderStatus).append('|');
                appendMoney(sbo, totalPrice);
                sbo.append('|').append(dateCache[orderDateOff]).append('|')
                   .append(PRIORITIES[rng.nextInt(PRIORITIES.length)]).append("|Clerk#")
                   .append(1 + rng.nextInt(1000)).append("|0|ord comment|\n");
                wo.write(sbo.toString());
            }
        }
    }

    private static int suppKeyForPart(int partKey, int i, int numSuppliers) {
        int step = Math.max(1, numSuppliers / 4);
        return ((partKey + i * (step + (partKey - 1) / Math.max(1, numSuppliers))) % numSuppliers) + 1;
    }

    private static BufferedWriter writer(Path p) throws IOException {
        return Files.newBufferedWriter(p, StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE,
                java.nio.file.StandardOpenOption.TRUNCATE_EXISTING);
    }

    private static void appendMoney(StringBuilder sb, double v) {
        long cents = Math.round(v * 100.0);
        if (cents < 0) {
            sb.append('-');
            cents = -cents;
        }
        sb.append(cents / 100).append('.');
        long c = cents % 100;
        if (c < 10) sb.append('0');
        sb.append(c);
    }

    private static void appendRate(StringBuilder sb, int cents) {
        sb.append("0.");
        if (cents < 10) sb.append('0');
        sb.append(cents);
    }
}
