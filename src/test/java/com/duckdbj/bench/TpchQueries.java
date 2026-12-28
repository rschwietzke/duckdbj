package com.duckdbj.bench;

import java.util.List;

public final class TpchQueries {
    public record NamedQuery(String name, String sql) {}

    public static final String Q1 = """
            SELECT
                l_returnflag,
                l_linestatus,
                SUM(l_quantity) AS sum_qty,
                SUM(l_extendedprice) AS sum_base_price,
                SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
                SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
                AVG(l_quantity) AS avg_qty,
                AVG(l_extendedprice) AS avg_price,
                AVG(l_discount) AS avg_disc,
                COUNT(*) AS count_order
            FROM lineitem
            WHERE l_shipdate <= DATE '1998-12-01' - INTERVAL '90' DAY
            GROUP BY l_returnflag, l_linestatus
            ORDER BY l_returnflag, l_linestatus
            """;

    public static final String Q6 = """
            SELECT
                SUM(l_extendedprice * l_discount) AS revenue
            FROM lineitem
            WHERE l_shipdate >= DATE '1994-01-01'
              AND l_shipdate < DATE '1994-01-01' + INTERVAL '1' YEAR
              AND l_discount BETWEEN 0.05 AND 0.07
              AND l_quantity < 24
            """;

    public static final String Q3 = """
            SELECT
                l_orderkey,
                SUM(l_extendedprice * (1 - l_discount)) AS revenue,
                o_orderdate,
                o_shippriority
            FROM customer, orders, lineitem
            WHERE c_mktsegment = 'BUILDING'
              AND c_custkey = o_custkey
              AND l_orderkey = o_orderkey
              AND o_orderdate < DATE '1995-03-15'
              AND l_shipdate > DATE '1995-03-15'
            GROUP BY l_orderkey, o_orderdate, o_shippriority
            ORDER BY revenue DESC, o_orderdate
            LIMIT 10
            """;

    public static final String Q5 = """
            SELECT
                n_name,
                SUM(l_extendedprice * (1 - l_discount)) AS revenue
            FROM customer, orders, lineitem, supplier, nation, region
            WHERE c_custkey = o_custkey
              AND l_orderkey = o_orderkey
              AND l_suppkey = s_suppkey
              AND c_nationkey = s_nationkey
              AND s_nationkey = n_nationkey
              AND n_regionkey = r_regionkey
              AND r_name = 'ASIA'
              AND o_orderdate >= DATE '1994-01-01'
              AND o_orderdate < DATE '1994-01-01' + INTERVAL '1' YEAR
            GROUP BY n_name
            ORDER BY revenue DESC
            """;

    public static final String Q9 = """
            SELECT
                nation,
                o_year,
                SUM(amount) AS sum_profit
            FROM (
                SELECT
                    n_name AS nation,
                    EXTRACT(YEAR FROM o_orderdate) AS o_year,
                    l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount
                FROM part, supplier, lineitem, partsupp, orders, nation
                WHERE s_suppkey = l_suppkey
                  AND ps_suppkey = l_suppkey
                  AND ps_partkey = l_partkey
                  AND p_partkey = l_partkey
                  AND o_orderkey = l_orderkey
                  AND s_nationkey = n_nationkey
                  AND p_name LIKE '%green%'
            ) AS profit
            GROUP BY nation, o_year
            ORDER BY nation, o_year DESC
            """;

    public static final List<NamedQuery> ALL_BENCHMARKS = List.of(
            new NamedQuery("M1_scan_sum", "SELECT SUM(l_extendedprice) AS total FROM lineitem"),
            new NamedQuery("M2_filter_sum", """
                    SELECT SUM(l_extendedprice * l_discount) AS rev
                    FROM lineitem
                    WHERE l_shipdate >= DATE '1994-01-01'
                      AND l_shipdate < DATE '1995-01-01'
                      AND l_quantity < 24
                    """),
            new NamedQuery("M3_group_lowcard", """
                    SELECT l_returnflag, l_linestatus, SUM(l_extendedprice) AS s, COUNT(*) AS c
                    FROM lineitem
                    GROUP BY l_returnflag, l_linestatus
                    ORDER BY l_returnflag, l_linestatus
                    """),
            new NamedQuery("M4_group_highcard", """
                    SELECT l_partkey, SUM(l_quantity) AS qty
                    FROM lineitem
                    GROUP BY l_partkey
                    ORDER BY qty DESC, l_partkey ASC
                    LIMIT 10
                    """),
            new NamedQuery("M5_hash_join", """
                    SELECT SUM(l_extendedprice) AS total, COUNT(*) AS cnt
                    FROM orders, lineitem
                    WHERE o_orderkey = l_orderkey
                      AND o_orderdate < DATE '1995-03-15'
                    """),
            new NamedQuery("M6_like_filter", """
                    SELECT COUNT(*) AS cnt
                    FROM part
                    WHERE p_name LIKE '%green%'
                    """),
            new NamedQuery("TPCH_Q1", Q1),
            new NamedQuery("TPCH_Q6", Q6),
            new NamedQuery("TPCH_Q3", Q3),
            new NamedQuery("TPCH_Q5", Q5),
            new NamedQuery("TPCH_Q9", Q9)
    );

    private TpchQueries() {}
}
