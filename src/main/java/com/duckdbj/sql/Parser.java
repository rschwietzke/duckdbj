package com.duckdbj.sql;

import com.duckdbj.types.DataType;
import com.duckdbj.types.DateUtil;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Recursive-descent SQL parser with Pratt-style precedence for expressions.
 */
public final class Parser {
    private final List<Token> tokens;
    private int pos;

    public Parser(List<Token> tokens) {
        this.tokens = tokens;
        this.pos = 0;
    }

    public static Ast.Statement parse(String sql) {
        Lexer lexer = new Lexer(sql);
        Parser parser = new Parser(lexer.tokenize());
        Ast.Statement stmt = parser.parseStatement();
        parser.match(Token.Kind.SEMICOLON);
        if (parser.peek().kind() != Token.Kind.EOF) {
            throw new IllegalArgumentException("Unexpected trailing token: " + parser.peek());
        }
        return stmt;
    }

    public static Ast.SelectStmt parseSelect(String sql) {
        Ast.Statement s = parse(sql);
        if (s instanceof Ast.SelectStmt sel) return sel;
        throw new IllegalArgumentException("Expected SELECT statement, got: " + s.getClass().getSimpleName());
    }

    private Token peek() {
        return tokens.get(pos);
    }

    private Token peek(int offset) {
        int idx = pos + offset;
        return idx < tokens.size() ? tokens.get(idx) : tokens.get(tokens.size() - 1);
    }

    private Token advance() {
        return tokens.get(pos++);
    }

    private boolean match(Token.Kind kind) {
        if (peek().kind() == kind) {
            pos++;
            return true;
        }
        return false;
    }

    private Token expect(Token.Kind kind) {
        Token t = peek();
        if (t.kind() != kind) {
            throw new IllegalArgumentException("Expected " + kind + " but got " + t.kind() + " ('" + t.text() + "') at pos " + t.pos());
        }
        return advance();
    }

    private Ast.Statement parseStatement() {
        return switch (peek().kind()) {
            case SELECT -> parseSelectStmt();
            case EXPLAIN -> {
                advance();
                yield new Ast.ExplainStmt(parseSelectStmt());
            }
            case CREATE -> parseCreateTable();
            case DROP -> parseDropTable();
            case INSERT -> parseInsertStmt();
            default -> throw new IllegalArgumentException("Unexpected statement start: " + peek());
        };
    }

    private Ast.InsertStmt parseInsertStmt() {
        expect(Token.Kind.INSERT);
        expect(Token.Kind.INTO);
        String tableName = expectIdentOrKeyword();
        List<String> columns = new ArrayList<>();
        if (match(Token.Kind.LPAREN)) {
            do {
                columns.add(expectIdentOrKeyword());
            } while (match(Token.Kind.COMMA));
            expect(Token.Kind.RPAREN);
        }
        expect(Token.Kind.VALUES);
        List<List<Ast.Expr>> rows = new ArrayList<>();
        do {
            expect(Token.Kind.LPAREN);
            List<Ast.Expr> vals = new ArrayList<>();
            do {
                vals.add(parseOr());
            } while (match(Token.Kind.COMMA));
            expect(Token.Kind.RPAREN);
            rows.add(vals);
        } while (match(Token.Kind.COMMA));
        return new Ast.InsertStmt(tableName, columns, rows);
    }

    private Ast.DropTableStmt parseDropTable() {
        expect(Token.Kind.DROP);
        expect(Token.Kind.TABLE);
        boolean ifExists = false;
        if (match(Token.Kind.IF)) {
            expect(Token.Kind.EXISTS);
            ifExists = true;
        }
        String name = expectIdentOrKeyword();
        return new Ast.DropTableStmt(name, ifExists);
    }

    private Ast.CreateTableStmt parseCreateTable() {
        expect(Token.Kind.CREATE);
        expect(Token.Kind.TABLE);
        boolean ifNotExists = false;
        if (match(Token.Kind.IF)) {
            expect(Token.Kind.NOT);
            expect(Token.Kind.EXISTS);
            ifNotExists = true;
        }
        String tableName = expectIdentOrKeyword();
        expect(Token.Kind.LPAREN);
        List<Ast.ColumnDef> cols = new ArrayList<>();
        do {
            String colName = expectIdentOrKeyword();
            String typeName = expectIdentOrKeyword();
            // Skip optional length/precision e.g. VARCHAR(25) or DECIMAL(15, 2)
            if (match(Token.Kind.LPAREN)) {
                while (!match(Token.Kind.RPAREN)) {
                    advance();
                }
            }
            // Skip optional constraints like NOT NULL, PRIMARY KEY
            while (peek().kind() != Token.Kind.COMMA && peek().kind() != Token.Kind.RPAREN && peek().kind() != Token.Kind.EOF) {
                advance();
            }
            cols.add(new Ast.ColumnDef(colName, DataType.parse(typeName)));
        } while (match(Token.Kind.COMMA));
        expect(Token.Kind.RPAREN);
        return new Ast.CreateTableStmt(tableName, ifNotExists, cols);
    }

    private Ast.SelectStmt parseSelectStmt() {
        expect(Token.Kind.SELECT);
        boolean distinct = match(Token.Kind.DISTINCT);
        List<Ast.SelectItem> items = new ArrayList<>();
        do {
            if (peek().kind() == Token.Kind.STAR) {
                advance();
                items.add(new Ast.SelectItem(new Ast.StarRef(null), null));
            } else {
                Ast.Expr expr = parseOr();
                String alias = null;
                if (match(Token.Kind.AS)) {
                    alias = expectIdentOrKeyword();
                } else if (peek().kind() == Token.Kind.IDENT) {
                    alias = advance().text();
                }
                items.add(new Ast.SelectItem(expr, alias));
            }
        } while (match(Token.Kind.COMMA));

        List<Ast.TableRef> from = new ArrayList<>();
        if (match(Token.Kind.FROM)) {
            do {
                from.add(parseTableRef());
            } while (match(Token.Kind.COMMA));
        }

        Ast.Expr where = null;
        if (match(Token.Kind.WHERE)) {
            where = parseOr();
        }

        List<Ast.Expr> groupBy = new ArrayList<>();
        if (match(Token.Kind.GROUP)) {
            expect(Token.Kind.BY);
            do {
                groupBy.add(parseOr());
            } while (match(Token.Kind.COMMA));
        }

        Ast.Expr having = null;
        if (match(Token.Kind.HAVING)) {
            having = parseOr();
        }

        List<Ast.OrderItem> orderBy = new ArrayList<>();
        if (match(Token.Kind.ORDER)) {
            expect(Token.Kind.BY);
            do {
                Ast.Expr expr = parseOr();
                boolean asc = true;
                if (match(Token.Kind.ASC)) {
                    asc = true;
                } else if (match(Token.Kind.DESC)) {
                    asc = false;
                }
                Boolean nullsFirst = null;
                if (match(Token.Kind.NULLS)) {
                    if (match(Token.Kind.FIRST)) {
                        nullsFirst = Boolean.TRUE;
                    } else {
                        expect(Token.Kind.LAST);
                        nullsFirst = Boolean.FALSE;
                    }
                }
                orderBy.add(new Ast.OrderItem(expr, asc, nullsFirst));
            } while (match(Token.Kind.COMMA));
        }

        Integer limit = null;
        Integer offset = null;
        if (match(Token.Kind.LIMIT)) {
            limit = Integer.parseInt(expect(Token.Kind.INT_LIT).text());
            if (match(Token.Kind.OFFSET)) {
                offset = Integer.parseInt(expect(Token.Kind.INT_LIT).text());
            }
        } else if (match(Token.Kind.OFFSET)) {
            offset = Integer.parseInt(expect(Token.Kind.INT_LIT).text());
            if (match(Token.Kind.LIMIT)) {
                limit = Integer.parseInt(expect(Token.Kind.INT_LIT).text());
            }
        }

        return new Ast.SelectStmt(distinct, items, from, where, groupBy, having, orderBy, limit, offset);
    }

    private Ast.TableRef parseTableRef() {
        Ast.TableRef left = parseTableFactor();
        while (peek().kind() == Token.Kind.JOIN || peek().kind() == Token.Kind.INNER) {
            if (match(Token.Kind.INNER)) {
                expect(Token.Kind.JOIN);
            } else {
                expect(Token.Kind.JOIN);
            }
            Ast.TableRef right = parseTableFactor();
            expect(Token.Kind.ON);
            Ast.Expr on = parseOr();
            left = new Ast.JoinRef(left, right, on);
        }
        return left;
    }

    private Ast.TableRef parseTableFactor() {
        if (match(Token.Kind.LPAREN)) {
            Ast.SelectStmt sub = parseSelectStmt();
            expect(Token.Kind.RPAREN);
            String alias = null;
            if (match(Token.Kind.AS)) {
                alias = expectIdentOrKeyword();
            } else if (peek().kind() == Token.Kind.IDENT) {
                alias = advance().text();
            }
            return new Ast.DerivedTableRef(sub, alias);
        }
        String tableName = expectIdentOrKeyword();
        String alias = null;
        if (match(Token.Kind.AS)) {
            alias = expectIdentOrKeyword();
        } else if (isTableAliasStart(peek().kind())) {
            alias = advance().text();
        }
        return new Ast.BaseTableRef(tableName, alias != null ? alias : tableName);
    }

    private boolean isTableAliasStart(Token.Kind kind) {
        return kind == Token.Kind.IDENT;
    }

    private String expectIdentOrKeyword() {
        Token t = peek();
        if (t.kind() == Token.Kind.IDENT || isAllowedKeywordAsIdent(t.kind())) {
            return advance().text();
        }
        throw new IllegalArgumentException("Expected identifier but got " + t);
    }

    private boolean isAllowedKeywordAsIdent(Token.Kind k) {
        return switch (k) {
            case DAY, MONTH, YEAR, DATE, EXTRACT, TABLE -> true;
            default -> false;
        };
    }

    private Ast.Expr parseOr() {
        Ast.Expr left = parseAnd();
        while (match(Token.Kind.OR)) {
            left = new Ast.BinaryExpr("OR", left, parseAnd());
        }
        return left;
    }

    private Ast.Expr parseAnd() {
        Ast.Expr left = parseNot();
        while (match(Token.Kind.AND)) {
            left = new Ast.BinaryExpr("AND", left, parseNot());
        }
        return left;
    }

    private Ast.Expr parseNot() {
        if (match(Token.Kind.NOT)) {
            return new Ast.UnaryExpr("NOT", parseNot());
        }
        return parseComparison();
    }

    private Ast.Expr parseComparison() {
        Ast.Expr left = parseAdd();

        // IS [NOT] NULL
        if (match(Token.Kind.IS)) {
            boolean neg = match(Token.Kind.NOT);
            expect(Token.Kind.NULL);
            return new Ast.IsNullExpr(left, neg);
        }

        // [NOT] BETWEEN / LIKE / IN
        boolean negated = false;
        if (peek().kind() == Token.Kind.NOT &&
                (peek(1).kind() == Token.Kind.BETWEEN || peek(1).kind() == Token.Kind.LIKE || peek(1).kind() == Token.Kind.IN)) {
            advance();
            negated = true;
        }
        if (match(Token.Kind.BETWEEN)) {
            Ast.Expr low = parseAdd();
            expect(Token.Kind.AND);
            Ast.Expr high = parseAdd();
            return new Ast.BetweenExpr(left, low, high, negated);
        }
        if (match(Token.Kind.LIKE)) {
            String pat = expect(Token.Kind.STRING_LIT).text();
            return new Ast.LikeExpr(left, pat, negated);
        }
        if (match(Token.Kind.IN)) {
            expect(Token.Kind.LPAREN);
            List<Ast.Expr> vals = new ArrayList<>();
            do {
                vals.add(parseOr());
            } while (match(Token.Kind.COMMA));
            expect(Token.Kind.RPAREN);
            return new Ast.InListExpr(left, vals, negated);
        }

        Token.Kind k = peek().kind();
        if (k == Token.Kind.EQ || k == Token.Kind.NEQ || k == Token.Kind.LT || k == Token.Kind.LE || k == Token.Kind.GT || k == Token.Kind.GE) {
            String op = switch (advance().kind()) {
                case EQ -> "=";
                case NEQ -> "<>";
                case LT -> "<";
                case LE -> "<=";
                case GT -> ">";
                case GE -> ">=";
                default -> throw new IllegalStateException();
            };
            Ast.Expr right = parseAdd();
            return new Ast.BinaryExpr(op, left, right);
        }
        return left;
    }

    private Ast.Expr parseAdd() {
        Ast.Expr left = parseMul();
        while (true) {
            if (match(Token.Kind.PLUS)) {
                left = new Ast.BinaryExpr("+", left, parseMul());
            } else if (match(Token.Kind.MINUS)) {
                left = new Ast.BinaryExpr("-", left, parseMul());
            } else {
                break;
            }
        }
        return left;
    }

    private Ast.Expr parseMul() {
        Ast.Expr left = parseUnary();
        while (true) {
            if (match(Token.Kind.STAR)) {
                left = new Ast.BinaryExpr("*", left, parseUnary());
            } else if (match(Token.Kind.SLASH)) {
                left = new Ast.BinaryExpr("/", left, parseUnary());
            } else {
                break;
            }
        }
        return left;
    }

    private Ast.Expr parseUnary() {
        if (match(Token.Kind.MINUS)) {
            Ast.Expr op = parseUnary();
            if (op instanceof Ast.IntLit i) return new Ast.IntLit(-i.value());
            if (op instanceof Ast.LongLit l) return new Ast.LongLit(-l.value());
            if (op instanceof Ast.DoubleLit d) return new Ast.DoubleLit(-d.value());
            return new Ast.UnaryExpr("-", op);
        }
        if (match(Token.Kind.PLUS)) {
            return parseUnary();
        }
        return parsePrimary();
    }

    private Ast.Expr parsePrimary() {
        Token t = peek();
        return switch (t.kind()) {
            case LPAREN -> {
                advance();
                Ast.Expr e = parseOr();
                expect(Token.Kind.RPAREN);
                yield e;
            }
            case INT_LIT -> {
                advance();
                String s = t.text();
                try {
                    yield new Ast.IntLit(Integer.parseInt(s));
                } catch (NumberFormatException ex) {
                    yield new Ast.LongLit(Long.parseLong(s));
                }
            }
            case FLOAT_LIT -> {
                advance();
                yield new Ast.DoubleLit(Double.parseDouble(t.text()));
            }
            case STRING_LIT -> {
                advance();
                yield new Ast.StringLit(t.text());
            }
            case TRUE -> {
                advance();
                yield new Ast.BoolLit(true);
            }
            case FALSE -> {
                advance();
                yield new Ast.BoolLit(false);
            }
            case NULL -> {
                advance();
                yield new Ast.NullLit();
            }
            case DATE -> {
                if (peek(1).kind() == Token.Kind.STRING_LIT) {
                    advance();
                    String s = advance().text();
                    yield new Ast.DateLit(DateUtil.parseDate(s), s);
                }
                yield parseIdentOrFunc();
            }
            case INTERVAL -> {
                advance();
                String numStr = expect(Token.Kind.STRING_LIT).text().trim();
                int amt = Integer.parseInt(numStr);
                Token unitTok = advance();
                String unit = switch (unitTok.kind()) {
                    case DAY -> "DAY";
                    case MONTH -> "MONTH";
                    case YEAR -> "YEAR";
                    default -> throw new IllegalArgumentException("Unsupported interval unit: " + unitTok);
                };
                yield new Ast.IntervalLit(amt, unit);
            }
            case EXTRACT -> {
                advance();
                expect(Token.Kind.LPAREN);
                String field = advance().text().toUpperCase(Locale.ROOT);
                expect(Token.Kind.FROM);
                Ast.Expr expr = parseOr();
                expect(Token.Kind.RPAREN);
                yield new Ast.ExtractExpr(field, expr);
            }
            case CAST -> {
                advance();
                expect(Token.Kind.LPAREN);
                Ast.Expr expr = parseOr();
                expect(Token.Kind.AS);
                DataType type = DataType.parse(expectIdentOrKeyword());
                if (match(Token.Kind.LPAREN)) {
                    while (!match(Token.Kind.RPAREN)) advance();
                }
                expect(Token.Kind.RPAREN);
                yield new Ast.CastExpr(expr, type);
            }
            case COALESCE -> {
                advance();
                expect(Token.Kind.LPAREN);
                List<Ast.Expr> args = new ArrayList<>();
                do {
                    args.add(parseOr());
                } while (match(Token.Kind.COMMA));
                expect(Token.Kind.RPAREN);
                yield new Ast.CoalesceExpr(args);
            }
            case CASE -> {
                advance();
                List<Ast.CaseWhen> branches = new ArrayList<>();
                while (match(Token.Kind.WHEN)) {
                    Ast.Expr cond = parseOr();
                    expect(Token.Kind.THEN);
                    Ast.Expr res = parseOr();
                    branches.add(new Ast.CaseWhen(cond, res));
                }
                Ast.Expr elseExpr = null;
                if (match(Token.Kind.ELSE)) {
                    elseExpr = parseOr();
                }
                expect(Token.Kind.END);
                yield new Ast.CaseExpr(branches, elseExpr);
            }
            case IDENT, DAY, MONTH, YEAR -> parseIdentOrFunc();
            default -> throw new IllegalArgumentException("Unexpected token in expression: " + t);
        };
    }

    private Ast.Expr parseIdentOrFunc() {
        String name = advance().text();
        if (match(Token.Kind.LPAREN)) {
            if (match(Token.Kind.STAR)) {
                expect(Token.Kind.RPAREN);
                return new Ast.FuncCall(name.toUpperCase(Locale.ROOT), List.of(), true, false);
            }
            boolean distinct = match(Token.Kind.DISTINCT);
            List<Ast.Expr> args = new ArrayList<>();
            if (peek().kind() != Token.Kind.RPAREN) {
                do {
                    args.add(parseOr());
                } while (match(Token.Kind.COMMA));
            }
            expect(Token.Kind.RPAREN);
            return new Ast.FuncCall(name.toUpperCase(Locale.ROOT), args, false, distinct);
        }
        if (match(Token.Kind.DOT)) {
            if (match(Token.Kind.STAR)) {
                return new Ast.StarRef(name);
            }
            String col = expectIdentOrKeyword();
            return new Ast.ColRef(name, col);
        }
        return new Ast.ColRef(null, name);
    }
}
