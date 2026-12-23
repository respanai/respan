package ai.respan.span03;

import java.util.ArrayDeque;
import java.util.Map;

/** Compressed inputs only. The relay serializes send and cumulative ACK updates. */
final class InputWindow {
    private final int slots;
    private final int maxBytes;
    private final ArrayDeque<Integer> lengths = new ArrayDeque<>();
    private int bytes;
    private long sent;

    private InputWindow(int slots, int maxBytes) {
        this.slots = slots;
        this.maxBytes = maxBytes;
    }

    static InputWindow negotiate(Map<String, Object> hello) {
        if (!hello.containsKey("input_window") && !hello.containsKey("input_window_bytes"))
            return new InputWindow(1, Watch.LIMIT);
        if (!(hello.get("input_window") instanceof Long count) || count < 1 || count > 32 ||
            !(hello.get("input_window_bytes") instanceof Long limit) || limit < Watch.LIMIT || limit > 2 * Watch.LIMIT)
            throw new SpanException(SpanException.ErrorCode.PROTOCOL, "invalid relay input window");
        return new InputWindow(count.intValue(), limit.intValue());
    }

    int pending() { return lengths.size(); }
    boolean empty() { return lengths.isEmpty(); }

    boolean fits(int size) {
        return lengths.size() < slots && size <= maxBytes - bytes;
    }

    long reserve(int size) {
        if (!fits(size)) throw new IllegalStateException("relay input window full");
        lengths.addLast(size);
        bytes += size;
        return sent++;
    }

    void acknowledge(Object value) {
        long acknowledged = sent - lengths.size();
        if (!(value instanceof Long next) || next <= acknowledged || next > sent)
            throw new SpanException(SpanException.ErrorCode.PROTOCOL, "unexpected input ack");
        while (acknowledged++ < next) bytes -= lengths.removeFirst();
    }
}
