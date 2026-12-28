package com.duckdbj.sql;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public final class Lexer {
    private static final Map<String, Token.Kind> KEYWORDS = Map.ofEntries(
            Map.entry("SELECT", Token.Kind.SELECT),
            Map.entry("DISTINCT", Token.Kind.DISTINCT),
            Map.entry("FROM", Token.Kind.FROM),
            Map.entry("WHERE", Token.Kind.WHERE),
            Map.entry("GROUP", Token.Kind.GROUP),
            Map.entry("BY", Token.Kind.BY),
            Map.entry("HAVING", Token.Kind.HAVING),
            Map.entry("ORDER", Token.Kind.ORDER),
            Map.entry("ASC", Token.Kind.ASC),
            Map.entry("DESC", Token.Kind.DESC),
            Map.entry("NULLS", Token.Kind.NULLS),
            Map.entry("FIRST", Token.Kind.FIRST),
            Map.entry("LAST", Token.Kind.LAST),
            Map.entry("LIMIT", Token.Kind.LIMIT),
            Map.entry("OFFSET", Token.Kind.OFFSET),
            Map.entry("AS", Token.Kind.AS),
            Map.entry("AND", Token.Kind.AND),
            Map.entry("OR", Token.Kind.OR),
            Map.entry("NOT", Token.Kind.NOT),
            Map.entry("JOIN", Token.Kind.JOIN),
            Map.entry("INNER", Token.Kind.INNER),
            Map.entry("ON", Token.Kind.ON),
            Map.entry("BETWEEN", Token.Kind.BETWEEN),
            Map.entry("LIKE", Token.Kind.LIKE),
            Map.entry("IN", Token.Kind.IN),
            Map.entry("IS", Token.Kind.IS),
            Map.entry("NULL", Token.Kind.NULL),
            Map.entry("TRUE", Token.Kind.TRUE),
            Map.entry("FALSE", Token.Kind.FALSE),
            Map.entry("DATE", Token.Kind.DATE),
            Map.entry("INTERVAL", Token.Kind.INTERVAL),
            Map.entry("DAY", Token.Kind.DAY),
            Map.entry("DAYS", Token.Kind.DAY),
            Map.entry("MONTH", Token.Kind.MONTH),
            Map.entry("MONTHS", Token.Kind.MONTH),
            Map.entry("YEAR", Token.Kind.YEAR),
            Map.entry("YEARS", Token.Kind.YEAR),
            Map.entry("EXTRACT", Token.Kind.EXTRACT),
            Map.entry("CAST", Token.Kind.CAST),
            Map.entry("COALESCE", Token.Kind.COALESCE),
            Map.entry("CASE", Token.Kind.CASE),
            Map.entry("WHEN", Token.Kind.WHEN),
            Map.entry("THEN", Token.Kind.THEN),
            Map.entry("ELSE", Token.Kind.ELSE),
            Map.entry("END", Token.Kind.END),
            Map.entry("CREATE", Token.Kind.CREATE),
            Map.entry("TABLE", Token.Kind.TABLE),
            Map.entry("DROP", Token.Kind.DROP),
            Map.entry("IF", Token.Kind.IF),
            Map.entry("EXISTS", Token.Kind.EXISTS),
            Map.entry("INSERT", Token.Kind.INSERT),
            Map.entry("INTO", Token.Kind.INTO),
            Map.entry("VALUES", Token.Kind.VALUES),
            Map.entry("EXPLAIN", Token.Kind.EXPLAIN)
    );

    private final String sql;
    private int pos;

    public Lexer(String sql) {
        this.sql = sql;
        this.pos = 0;
    }

    public List<Token> tokenize() {
        List<Token> tokens = new ArrayList<>();
        int len = sql.length();
        while (pos < len) {
            char c = sql.charAt(pos);
            if (Character.isWhitespace(c)) {
                pos++;
                continue;
            }
            // SQL line comment --
            if (c == '-' && pos + 1 < len && sql.charAt(pos + 1) == '-') {
                pos += 2;
                while (pos < len && sql.charAt(pos) != '\n') pos++;
                continue;
            }
            int start = pos;
            switch (c) {
                case '(' -> { tokens.add(new Token(Token.Kind.LPAREN, "(", start)); pos++; }
                case ')' -> { tokens.add(new Token(Token.Kind.RPAREN, ")", start)); pos++; }
                case ',' -> { tokens.add(new Token(Token.Kind.COMMA, ",", start)); pos++; }
                case '.' -> { tokens.add(new Token(Token.Kind.DOT, ".", start)); pos++; }
                case ';' -> { tokens.add(new Token(Token.Kind.SEMICOLON, ";", start)); pos++; }
                case '*' -> { tokens.add(new Token(Token.Kind.STAR, "*", start)); pos++; }
                case '+' -> { tokens.add(new Token(Token.Kind.PLUS, "+", start)); pos++; }
                case '-' -> { tokens.add(new Token(Token.Kind.MINUS, "-", start)); pos++; }
                case '/' -> { tokens.add(new Token(Token.Kind.SLASH, "/", start)); pos++; }
                case '=' -> { tokens.add(new Token(Token.Kind.EQ, "=", start)); pos++; }
                case '<' -> {
                    if (pos + 1 < len && sql.charAt(pos + 1) == '=') {
                        tokens.add(new Token(Token.Kind.LE, "<=", start)); pos += 2;
                    } else if (pos + 1 < len && sql.charAt(pos + 1) == '>') {
                        tokens.add(new Token(Token.Kind.NEQ, "<>", start)); pos += 2;
                    } else {
                        tokens.add(new Token(Token.Kind.LT, "<", start)); pos++;
                    }
                }
                case '>' -> {
                    if (pos + 1 < len && sql.charAt(pos + 1) == '=') {
                        tokens.add(new Token(Token.Kind.GE, ">=", start)); pos += 2;
                    } else {
                        tokens.add(new Token(Token.Kind.GT, ">", start)); pos++;
                    }
                }
                case '!' -> {
                    if (pos + 1 < len && sql.charAt(pos + 1) == '=') {
                        tokens.add(new Token(Token.Kind.NEQ, "!=", start)); pos += 2;
                    } else {
                        throw new IllegalArgumentException("Unexpected '!' at position " + start);
                    }
                }
                case '\'' -> {
                    pos++;
                    StringBuilder sb = new StringBuilder();
                    while (pos < len) {
                        char ch = sql.charAt(pos++);
                        if (ch == '\'') {
                            if (pos < len && sql.charAt(pos) == '\'') {
                                sb.append('\'');
                                pos++;
                            } else {
                                break;
                            }
                        } else {
                            sb.append(ch);
                        }
                    }
                    tokens.add(new Token(Token.Kind.STRING_LIT, sb.toString(), start));
                }
                case '"' -> {
                    pos++;
                    StringBuilder sb = new StringBuilder();
                    while (pos < len && sql.charAt(pos) != '"') {
                        sb.append(sql.charAt(pos++));
                    }
                    if (pos < len) pos++;
                    tokens.add(new Token(Token.Kind.IDENT, sb.toString(), start));
                }
                default -> {
                    if (Character.isDigit(c)) {
                        boolean isFloat = false;
                        while (pos < len && Character.isDigit(sql.charAt(pos))) pos++;
                        if (pos < len && sql.charAt(pos) == '.') {
                            isFloat = true;
                            pos++;
                            while (pos < len && Character.isDigit(sql.charAt(pos))) pos++;
                        }
                        if (pos < len && (sql.charAt(pos) == 'e' || sql.charAt(pos) == 'E')) {
                            isFloat = true;
                            pos++;
                            if (pos < len && (sql.charAt(pos) == '+' || sql.charAt(pos) == '-')) pos++;
                            while (pos < len && Character.isDigit(sql.charAt(pos))) pos++;
                        }
                        String text = sql.substring(start, pos);
                        tokens.add(new Token(isFloat ? Token.Kind.FLOAT_LIT : Token.Kind.INT_LIT, text, start));
                    } else if (Character.isLetter(c) || c == '_') {
                        while (pos < len && (Character.isLetterOrDigit(sql.charAt(pos)) || sql.charAt(pos) == '_')) {
                            pos++;
                        }
                        String text = sql.substring(start, pos);
                        Token.Kind kw = KEYWORDS.get(text.toUpperCase(Locale.ROOT));
                        tokens.add(new Token(kw != null ? kw : Token.Kind.IDENT, text, start));
                    } else {
                        throw new IllegalArgumentException("Unexpected character '" + c + "' at position " + start);
                    }
                }
            }
        }
        tokens.add(new Token(Token.Kind.EOF, "", pos));
        return tokens;
    }
}
