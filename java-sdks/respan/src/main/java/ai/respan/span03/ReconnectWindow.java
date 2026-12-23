package ai.respan.span03;

import java.util.concurrent.TimeUnit;

final class ReconnectWindow {
    private final long hold;
    private Long attached = System.nanoTime();
    private Long deadline;
    private long server;
    private long client;
    private long delayMs;

    ReconnectWindow(double seconds) {
        hold = (long) ((seconds == 0 ? 1 : seconds) * TimeUnit.SECONDS.toNanos(1));
    }

    long begin(ReplayBuffer replay) {
        long now = System.nanoTime();
        if (deadline == null || (attached != null && now - attached >= hold)) {
            deadline = now + hold;
            delayMs = 200;
            server = replay.serverAck();
            client = replay.clientAck();
        }
        attached = null;
        return deadline;
    }

    // A new socket without any progress is still part of the same outage.
    long nextDelayNanos() {
        long delay = TimeUnit.MILLISECONDS.toNanos(delayMs);
        delayMs = Math.min(3_000L, delayMs * 2);
        return delay;
    }

    void attached(long ack) {
        attached = System.nanoTime();
        progress(0, ack);
    }

    void progress(long clientAck, long serverAck) {
        if (clientAck > client || serverAck > server) deadline = null;
    }
}
