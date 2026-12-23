package ai.respan.span03;

import java.util.Map;

/**
 * Typed unchecked exception thrown by Span SDK operations.
 */
public class SpanException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    public enum ErrorCode {
        INVALID_CONFIG("invalid_config"),
        INVALID_REQUEST("invalid_request"),
        INVALID_VP9("invalid_vp9"),
        AUTH("auth"),
        NOT_FOUND("not_found"),
        CONFLICT("conflict"),
        PROTOCOL("protocol_error"),
        OUT_OF_CREDITS("out_of_credits"),
        RATE_LIMITED("rate_limited"),
        SERVER_ERROR("server_error"),
        TIMEOUT("timeout"),
        TRANSPORT("transport"),
        RESULT_OVERFLOW("result_overflow"),
        CLOSED("closed");

        private final String wireName;

        ErrorCode(String wireName) {
            this.wireName = wireName;
        }

        public String wireName() {
            return wireName;
        }
    }

    private final ErrorCode code;
    private final Integer httpStatus;
    private final Integer wsCloseCode;
    private final boolean retryable;

    public SpanException(ErrorCode code, String message) {
        this(code, null, null, defaultRetryable(code), message, null);
    }

    public SpanException(ErrorCode code, String message, Throwable cause) {
        this(code, null, null, defaultRetryable(code), message, cause);
    }

    public SpanException(ErrorCode code, Integer httpStatus, Integer wsCloseCode, String message, Throwable cause) {
        this(code, httpStatus, wsCloseCode, defaultRetryable(code), message, cause);
    }

    public SpanException(
            ErrorCode code,
            Integer httpStatus,
            Integer wsCloseCode,
            boolean retryable,
            String message,
            Throwable cause
    ) {
        super(message, cause);
        this.code = code != null ? code : ErrorCode.PROTOCOL;
        this.httpStatus = httpStatus;
        this.wsCloseCode = wsCloseCode;
        this.retryable = retryable;
    }

    public ErrorCode code() {
        return code;
    }

    public Integer httpStatus() {
        return httpStatus;
    }

    public Integer wsCloseCode() {
        return wsCloseCode;
    }

    public boolean isRetryable() {
        return retryable;
    }

    public static boolean isRetryableHttpStatus(int status) {
        return status == 429 || status == 500 || status == 502 || status == 503 || status == 504;
    }

    private static boolean defaultRetryable(ErrorCode code) {
        return code == ErrorCode.TIMEOUT || code == ErrorCode.TRANSPORT
                || code == ErrorCode.RATE_LIMITED
                || code == ErrorCode.SERVER_ERROR;
    }

    /**
     * Build a typed exception from an HTTP error response (supports both v2 flat error bodies
     * {@code {"error":"no_room","message":"..."}} and legacy nested envelopes).
     */
    public static SpanException fromHttp(int status, String body) {
        String apiCode = "";
        String message = null;
        if (body != null && !body.isBlank()) {
            try {
                Object parsed = Json.parse(body);
                if (parsed instanceof Map<?, ?> map) {
                    Object errObj = map.get("error");
                    if (errObj instanceof String s) {
                        apiCode = s;
                        Object msgObj = map.get("message");
                        message = (msgObj instanceof String m && !m.isEmpty()) ? m : s;
                    } else if (errObj instanceof Map<?, ?> nested) {
                        Object c = nested.get("code");
                        if (c instanceof String cs) {
                            apiCode = cs;
                        }
                        Object m = nested.get("message");
                        if (m instanceof String ms && !ms.isEmpty()) {
                            message = ms;
                        }
                    }
                }
            } catch (RuntimeException ignored) {
                // Non-JSON body; fall through to raw snippet.
            }
        }
        if (message == null || message.isEmpty()) {
            String trimmed = body == null ? "" : body.trim();
            message = trimmed.isEmpty()
                    ? "HTTP " + status
                    : trimmed.substring(0, Math.min(300, trimmed.length()));
        }
        ErrorCode mapped = mapApiCode(apiCode, status);
        boolean retryable = isRetryableHttpStatus(status);
        return new SpanException(mapped, status, null, retryable, "[" + status + " " + mapped + "] " + message, null);
    }

    /**
     * Build a typed exception from a WebSocket close code and reason.
     */
    public static SpanException fromWsClose(int closeCode, String reason) {
        CloseCodes.CloseAction action = CloseCodes.classify(closeCode);
        ErrorCode mapped = switch (action) {
            case FATAL_AUTH -> ErrorCode.AUTH;
            case FATAL_NOT_FOUND -> ErrorCode.NOT_FOUND;
            case FATAL_CONFLICT -> ErrorCode.CONFLICT;
            case FATAL_CREDITS -> ErrorCode.OUT_OF_CREDITS;
            case RECONNECT -> ErrorCode.TRANSPORT;
            case CLEAN_END -> ErrorCode.CLOSED;
            case FATAL_PROTOCOL -> ErrorCode.PROTOCOL;
        };
        String detail = (reason == null || reason.isBlank())
                ? "WebSocket closed with code " + closeCode
                : "WebSocket closed with code " + closeCode + ": " + reason;
        return new SpanException(mapped, null, closeCode, action.isRetryable(), detail, null);
    }

    static SpanException fromServer(String code, String detail) {
        ErrorCode kind = code == null || code.equals("protocol_error") ? ErrorCode.PROTOCOL : mapApiCode(code, 0);
        return new SpanException(kind, null, null, false, detail, null);
    }

    private static ErrorCode mapApiCode(String apiCode, int status) {
        if (apiCode != null && !apiCode.isEmpty()) {
            switch (apiCode) {
                case "unauthorized":
                case "forbidden":
                    return ErrorCode.AUTH;
                case "not_found":
                case "no_such_stream":
                case "unknown_stream":
                    return ErrorCode.NOT_FOUND;
                case "conflict":
                case "already_attached":
                    return ErrorCode.CONFLICT;
                case "out_of_credits":
                    return ErrorCode.OUT_OF_CREDITS;
                case "bad_frame":
                case "seq_gap":
                    return ErrorCode.PROTOCOL;
                case "invalid_request":
                case "validation_error":
                case "bad_request":
                case "unknown_model":
                    return ErrorCode.INVALID_REQUEST;
                case "capacity_exceeded":
                case "rate_limited":
                case "no_room":
                case "too_many_streams":
                    return ErrorCode.RATE_LIMITED;
                case "server_error":
                case "internal_error":
                case "bad_gateway":
                case "service_unavailable":
                case "gateway_timeout":
                    return ErrorCode.SERVER_ERROR;
                default:
                    break;
            }
        }
        if (status == 401 || status == 403) return ErrorCode.AUTH;
        if (status == 402) return ErrorCode.OUT_OF_CREDITS;
        if (status == 404) return ErrorCode.NOT_FOUND;
        if (status == 409) return ErrorCode.CONFLICT;
        if (status == 400 || status == 422) return ErrorCode.INVALID_REQUEST;
        if (status == 429) return ErrorCode.RATE_LIMITED;
        if (status >= 500) return ErrorCode.SERVER_ERROR;
        return ErrorCode.PROTOCOL;
    }
}
