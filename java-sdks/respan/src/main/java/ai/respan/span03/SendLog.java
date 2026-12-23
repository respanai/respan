package ai.respan.span03;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/** One input sequence and clock per attachment history. Guarded by the stream lock. */
final class SendLog {
    final ReplayBuffer replay = new ReplayBuffer();
    final ImageResend images = new ImageResend();
    private final long started = System.nanoTime();
    private final Map<Long, Long> times = new HashMap<>();
    private long lastMs = -1;
    private long nextImage;

    long elapsedMs() {
        return TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started);
    }

    long nextTimestamp() {
        return Math.max(lastMs + 1, elapsedMs());
    }

    ReplayBuffer.BufferedFrame vp9(byte[] bytes, long tMs) {
        if (nextImage != 0) throw mixedInput();
        if (tMs <= lastMs) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "t_ms must strictly increase");
        }
        var frame = replay.reserve(bytes, tMs);
        record(frame.seq(), tMs);
        return frame;
    }

    boolean hasPending(long attemptedImages) {
        return nextImage > attemptedImages || replay.hasPending();
    }

    long image() {
        if (replay.nextSeq() != 0) throw mixedInput();
        return record(nextImage++, elapsedMs());
    }

    private long record(long seq, long tMs) {
        lastMs = tMs;
        times.put(seq, tMs);
        times.remove(seq - ReplayBuffer.DEFAULT_MAX_BUFFER_FRAMES);
        return seq;
    }

    void finish() {
        replay.clearFrames();
        times.clear();
    }

    double resultTime(long input) {
        return times.getOrDefault(input, elapsedMs()) / 1000.0;
    }

    private static SpanException mixedInput() {
        return new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                "cannot mix images and VP9 on one stream");
    }
}
