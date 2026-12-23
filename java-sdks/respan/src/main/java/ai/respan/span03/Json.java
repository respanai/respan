package ai.respan.span03;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Minimal, strict, zero-dependency JSON parser and serializer using only the JDK standard library.
 *
 * <p>Parsed JSON values map to:
 * <ul>
 *   <li>Object -&gt; {@link LinkedHashMap}{@code <String, Object>}</li>
 *   <li>Array -&gt; {@link ArrayList}{@code <Object>}</li>
 *   <li>String -&gt; {@link String}</li>
 *   <li>Number -&gt; {@link Long} (when integral and fits in 64 bits) or {@link Double}</li>
 *   <li>Boolean -&gt; {@link Boolean}</li>
 *   <li>Null -&gt; {@code null}</li>
 * </ul>
 */
final class Json {
    private static final int MAX_DEPTH = 256;

    private Json() {}

    /**
     * Parse any JSON value from a string.
     */
    public static Object parse(String text) {
        if (text == null) {
            throw new SpanException(SpanException.ErrorCode.PROTOCOL, "JSON input is null");
        }
        Parser p = new Parser(text);
        Object value = p.parseValue(0);
        p.skipWhitespace();
        if (p.pos != p.len) {
            throw p.error("unexpected trailing character '" + p.src.charAt(p.pos) + "'");
        }
        return value;
    }

    /**
     * Parse a JSON object from a string.
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> parseObject(String text) {
        Object val = parse(text);
        if (!(val instanceof Map<?, ?>)) {
            throw new SpanException(SpanException.ErrorCode.PROTOCOL, "expected JSON object");
        }
        return (Map<String, Object>) val;
    }

    /**
     * Parse a JSON array from a string.
     */
    @SuppressWarnings("unchecked")
    public static List<Object> parseArray(String text) {
        Object val = parse(text);
        if (!(val instanceof List<?>)) {
            throw new SpanException(SpanException.ErrorCode.PROTOCOL, "expected JSON array");
        }
        return (List<Object>) val;
    }

    /**
     * Serialize a Java object graph into compact JSON.
     */
    public static String stringify(Object value) {
        StringBuilder sb = new StringBuilder(128);
        writeValue(sb, value);
        return sb.toString();
    }

    private static void writeValue(StringBuilder sb, Object value) {
        if (value == null) {
            sb.append("null");
        } else if (value instanceof Boolean b) {
            sb.append(b ? "true" : "false");
        } else if (value instanceof Integer || value instanceof Long || value instanceof Short || value instanceof Byte) {
            sb.append(((Number) value).longValue());
        } else if (value instanceof Double d) {
            if (!Double.isFinite(d)) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "non-finite double in JSON: " + d);
            }
            double normalized = (d == 0.0) ? 0.0 : d;
            sb.append(normalized);
        } else if (value instanceof Float f) {
            if (!Float.isFinite(f)) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "non-finite float in JSON: " + f);
            }
            double normalized = (f == 0.0f) ? 0.0 : (double) f;
            sb.append(normalized);
        } else if (value instanceof Number n) {
            double d = n.doubleValue();
            if (!Double.isFinite(d)) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "non-finite number in JSON");
            }
            sb.append(d == 0.0 ? 0.0 : d);
        } else if (value instanceof String s) {
            writeString(sb, s);
        } else if (value instanceof Map<?, ?> map) {
            sb.append('{');
            boolean first = true;
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                if (!first) sb.append(',');
                first = false;
                writeString(sb, String.valueOf(entry.getKey()));
                sb.append(':');
                writeValue(sb, entry.getValue());
            }
            sb.append('}');
        } else if (value instanceof List<?> list) {
            sb.append('[');
            for (int i = 0; i < list.size(); i++) {
                if (i > 0) sb.append(',');
                writeValue(sb, list.get(i));
            }
            sb.append(']');
        } else if (value instanceof double[] arr) {
            sb.append('[');
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(',');
                writeValue(sb, arr[i]);
            }
            sb.append(']');
        } else if (value instanceof int[] arr) {
            sb.append('[');
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(arr[i]);
            }
            sb.append(']');
        } else if (value instanceof Object[] arr) {
            sb.append('[');
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(',');
                writeValue(sb, arr[i]);
            }
            sb.append(']');
        } else {
            throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                    "unsupported JSON value type: " + value.getClass().getName());
        }
    }

    private static void writeString(StringBuilder sb, String s) {
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
    }

    // Typed accessor helpers

    @SuppressWarnings("unchecked")
    public static Map<String, Object> asMap(Object v) {
        return (v instanceof Map<?, ?> m) ? (Map<String, Object>) m : null;
    }

    @SuppressWarnings("unchecked")
    public static List<Object> asList(Object v) {
        return (v instanceof List<?> l) ? (List<Object>) l : null;
    }

    public static String asString(Object v) {
        return (v instanceof String s) ? s : null;
    }

    public static Boolean asBoolean(Object v) {
        return (v instanceof Boolean b) ? b : null;
    }

    public static Double asDouble(Object v) {
        if (v instanceof Number n) {
            double d = n.doubleValue();
            return Double.isFinite(d) ? d : null;
        }
        return null;
    }

    public static Long asLong(Object v) {
        if (v instanceof Long l) return l;
        if (v instanceof Integer i) return i.longValue();
        if (v instanceof Short s) return s.longValue();
        if (v instanceof Byte b) return b.longValue();
        if (v instanceof Double d) {
            double dv = d;
            if (!Double.isFinite(dv) || dv != Math.rint(dv)) {
                return null;
            }
            // Note: (double) Long.MAX_VALUE rounds up to 2^63 (9223372036854775808.0).
            if (dv < (double) Long.MIN_VALUE || dv >= 9223372036854775808.0) {
                return null;
            }
            return (long) dv;
        }
        if (v instanceof Float f) {
            double d = f.doubleValue();
            if (!Double.isFinite(d) || d != Math.rint(d)) {
                return null;
            }
            if (d < (double) Long.MIN_VALUE || d >= 9223372036854775808.0) {
                return null;
            }
            return (long) d;
        }
        return null;
    }

    public static Integer asInt(Object v) {
        Long l = asLong(v);
        if (l == null || l < Integer.MIN_VALUE || l > Integer.MAX_VALUE) {
            return null;
        }
        return l.intValue();
    }

    private static final class Parser {
        final String src;
        final int len;
        int pos;

        Parser(String src) {
            this.src = src;
            this.len = src.length();
            this.pos = 0;
        }

        SpanException error(String msg) {
            return new SpanException(SpanException.ErrorCode.PROTOCOL,
                    "invalid JSON at index " + pos + ": " + msg);
        }

        void skipWhitespace() {
            while (pos < len) {
                char c = src.charAt(pos);
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    pos++;
                } else {
                    break;
                }
            }
        }

        Object parseValue(int depth) {
            if (depth > MAX_DEPTH) {
                throw error("maximum nesting depth exceeded");
            }
            skipWhitespace();
            if (pos >= len) {
                throw error("unexpected end of input");
            }
            char c = src.charAt(pos);
            return switch (c) {
                case '{' -> parseObject(depth + 1);
                case '[' -> parseArray(depth + 1);
                case '"' -> parseString();
                case 't' -> parseLiteral("true", Boolean.TRUE);
                case 'f' -> parseLiteral("false", Boolean.FALSE);
                case 'n' -> parseLiteral("null", null);
                default -> {
                    if (c == '-' || (c >= '0' && c <= '9')) {
                        yield parseNumber();
                    }
                    throw error("unexpected character '" + c + "'");
                }
            };
        }

        private Object parseLiteral(String literal, Object result) {
            if (src.startsWith(literal, pos)) {
                pos += literal.length();
                return result;
            }
            throw error("expected '" + literal + "'");
        }

        private Map<String, Object> parseObject(int depth) {
            pos++; // '{'
            Map<String, Object> map = new LinkedHashMap<>();
            skipWhitespace();
            if (pos < len && src.charAt(pos) == '}') {
                pos++;
                return map;
            }
            while (true) {
                skipWhitespace();
                if (pos >= len || src.charAt(pos) != '"') {
                    throw error("expected string key in object");
                }
                String key = parseString();
                skipWhitespace();
                if (pos >= len || src.charAt(pos) != ':') {
                    throw error("expected ':' after object key");
                }
                pos++;
                Object val = parseValue(depth);
                map.put(key, val);
                skipWhitespace();
                if (pos >= len) {
                    throw error("unterminated object");
                }
                char sep = src.charAt(pos);
                if (sep == '}') {
                    pos++;
                    return map;
                }
                if (sep != ',') {
                    throw error("expected ',' or '}' in object");
                }
                pos++;
            }
        }

        private List<Object> parseArray(int depth) {
            pos++; // '['
            List<Object> list = new ArrayList<>();
            skipWhitespace();
            if (pos < len && src.charAt(pos) == ']') {
                pos++;
                return list;
            }
            while (true) {
                list.add(parseValue(depth));
                skipWhitespace();
                if (pos >= len) {
                    throw error("unterminated array");
                }
                char sep = src.charAt(pos);
                if (sep == ']') {
                    pos++;
                    return list;
                }
                if (sep != ',') {
                    throw error("expected ',' or ']' in array");
                }
                pos++;
            }
        }

        private String parseString() {
            pos++; // '"'
            StringBuilder sb = new StringBuilder();
            while (pos < len) {
                char c = src.charAt(pos++);
                if (c == '"') {
                    return sb.toString();
                }
                if (c < 0x20) {
                    throw error("unescaped control character in string");
                }
                if (c == '\\') {
                    if (pos >= len) {
                        throw error("unterminated escape sequence");
                    }
                    char esc = src.charAt(pos++);
                    switch (esc) {
                        case '"' -> sb.append('"');
                        case '\\' -> sb.append('\\');
                        case '/' -> sb.append('/');
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'n' -> sb.append('\n');
                        case 'r' -> sb.append('\r');
                        case 't' -> sb.append('\t');
                        case 'u' -> {
                            char ch = parseHexEscape();
                            if (Character.isHighSurrogate(ch)) {
                                if (pos + 6 > len || src.charAt(pos) != '\\' || src.charAt(pos + 1) != 'u') {
                                    throw error("lone high surrogate in unicode escape");
                                }
                                pos += 2;
                                char low = parseHexEscape();
                                if (!Character.isLowSurrogate(low)) {
                                    throw error("expected low surrogate after high surrogate");
                                }
                                sb.append(ch).append(low);
                            } else if (Character.isLowSurrogate(ch)) {
                                throw error("lone low surrogate in unicode escape");
                            } else {
                                sb.append(ch);
                            }
                        }
                        default -> throw error("invalid escape '\\" + esc + "'");
                    }
                } else {
                    if (Character.isHighSurrogate(c)) {
                        if (pos >= len || !Character.isLowSurrogate(src.charAt(pos))) {
                            throw error("lone high surrogate in string");
                        }
                        sb.append(c).append(src.charAt(pos++));
                    } else if (Character.isLowSurrogate(c)) {
                        throw error("lone low surrogate in string");
                    } else {
                        sb.append(c);
                    }
                }
            }
            throw error("unterminated string");
        }

        private char parseHexEscape() {
            if (pos + 4 > len) {
                throw error("incomplete unicode escape");
            }
            int cp = 0;
            for (int i = 0; i < 4; i++) {
                int d = asciiHexDigit(src.charAt(pos++));
                if (d < 0) {
                    throw error("invalid hex digit in unicode escape");
                }
                cp = (cp << 4) | d;
            }
            return (char) cp;
        }

        private static int asciiHexDigit(char c) {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        }

        private Number parseNumber() {
            int start = pos;
            if (src.charAt(pos) == '-') {
                pos++;
                if (pos >= len) {
                    throw error("incomplete negative number");
                }
            }
            char first = src.charAt(pos);
            if (first == '0') {
                pos++;
                if (pos < len && src.charAt(pos) >= '0' && src.charAt(pos) <= '9') {
                    throw error("leading zero in number");
                }
            } else if (first >= '1' && first <= '9') {
                while (pos < len && src.charAt(pos) >= '0' && src.charAt(pos) <= '9') {
                    pos++;
                }
            } else {
                throw error("expected digit in number");
            }

            boolean isFloat = false;
            if (pos < len && src.charAt(pos) == '.') {
                isFloat = true;
                pos++;
                if (pos >= len || src.charAt(pos) < '0' || src.charAt(pos) > '9') {
                    throw error("expected digit after decimal point");
                }
                while (pos < len && src.charAt(pos) >= '0' && src.charAt(pos) <= '9') {
                    pos++;
                }
            }
            if (pos < len && (src.charAt(pos) == 'e' || src.charAt(pos) == 'E')) {
                isFloat = true;
                pos++;
                if (pos < len && (src.charAt(pos) == '+' || src.charAt(pos) == '-')) {
                    pos++;
                }
                if (pos >= len || src.charAt(pos) < '0' || src.charAt(pos) > '9') {
                    throw error("expected digit in exponent");
                }
                while (pos < len && src.charAt(pos) >= '0' && src.charAt(pos) <= '9') {
                    pos++;
                }
            }
            String numStr = src.substring(start, pos);
            if (!isFloat) {
                try {
                    return Long.parseLong(numStr);
                } catch (NumberFormatException ignored) {
                    // Fall through to double for out-of-range integers.
                }
            }
            double d = Double.parseDouble(numStr);
            if (!Double.isFinite(d)) {
                throw error("number out of range: " + numStr);
            }
            return d;
        }
    }
}
