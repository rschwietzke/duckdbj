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
        SELECT, FROM, WHERE, GROUP, BY, HAVING, ORDER, ASC, DESC, LIMIT,
        AS, AND, OR, NOT, JOIN, INNER, ON,
        BETWEEN, LIKE, IN, IS, NULL,
        TRUE, FALSE,
        DATE, INTERVAL, DAY, MONTH, YEAR, EXTRACT,
        CAST, CASE, WHEN, THEN, ELSE, END,
        CREATE, TABLE, DROP, IF, EXISTS, EXPLAIN,

        EOF
    }
}
