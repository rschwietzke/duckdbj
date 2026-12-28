package com.duckdbj.sql;

public record Token(Kind kind, String text, int pos) {
    public enum Kind {
        // Literals & Identifiers
        IDENT,
        INT_LIT,
        FLOAT_LIT,
        STRING_LIT,

        // Punctuation & Operators
        LPAREN, RPAREN, COMMA, DOT, SEMICOLON,
        STAR, PLUS, MINUS, SLASH,
        EQ, NEQ, LT, LE, GT, GE,

        // Keywords
        SELECT, DISTINCT, FROM, WHERE, GROUP, BY, HAVING, ORDER, ASC, DESC,
        NULLS, FIRST, LAST, LIMIT, OFFSET,
        AS, AND, OR, NOT, JOIN, INNER, ON,
        BETWEEN, LIKE, IN, IS, NULL,
        TRUE, FALSE,
        DATE, INTERVAL, DAY, MONTH, YEAR, EXTRACT,
        CAST, COALESCE, CASE, WHEN, THEN, ELSE, END,
        CREATE, TABLE, DROP, IF, EXISTS, INSERT, INTO, VALUES, EXPLAIN,

        EOF
    }
}
