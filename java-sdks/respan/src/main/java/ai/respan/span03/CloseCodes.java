package ai.respan.span03;

/**
 * Canonical Span-03 v2 WebSocket close code classification policy.
 */
final class CloseCodes {
    private CloseCodes() {}

    /**
     * Action to take upon receiving a WebSocket close code.
     */
    public enum CloseAction {
        CLEAN_END("clean_end", false),
        RECONNECT("reconnect", true),
        FATAL_AUTH("fatal_auth", false),
        FATAL_NOT_FOUND("fatal_not_found", false),
        FATAL_CONFLICT("fatal_conflict", false),
        FATAL_PROTOCOL("fatal_protocol", false),
        FATAL_CREDITS("fatal_credits", false);

        private final String wireName;
        private final boolean retryable;

        CloseAction(String wireName, boolean retryable) {
            this.wireName = wireName;
            this.retryable = retryable;
        }

        public String wireName() {
            return wireName;
        }

        public boolean isRetryable() {
            return retryable;
        }
    }

    /**
     * Classify a WebSocket close status code per the Span-03 v2 protocol spec.
     */
    public static CloseAction classify(int code) {
        return switch (code) {
            case 1000 -> CloseAction.CLEAN_END;
            case 4001 -> CloseAction.FATAL_AUTH;
            case 4004 -> CloseAction.FATAL_NOT_FOUND;
            case 4009 -> CloseAction.FATAL_CONFLICT;
            case 4029, 4400, 4408, 4413, 4503 -> CloseAction.FATAL_PROTOCOL;
            case 4402 -> CloseAction.FATAL_CREDITS;
            default -> CloseAction.RECONNECT;
        };
    }

    /**
     * Returns {@code true} if the WebSocket close code permits automatic reconnection.
     */
    public static boolean isRetryable(int code) {
        return classify(code).isRetryable();
    }
}
