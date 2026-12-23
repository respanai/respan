package ai.respan.span03;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Keyframe-aligned VP9 replay buffer for Span-03 v2 reconnect and GPU failover recovery.
 *
 * <p>Guarantees:
 * <ul>
 *   <li>The first frame in a stream ({@code seq == 0}) MUST be a VP9 keyframe.</li>
 *   <li>Server ack trimming snaps back to the preceding keyframe when ack falls mid-GOP.</li>
 *   <li>Reconnect replay snaps back to the preceding keyframe so every replayed delta is decodable.</li>
 *   <li>Capacity eviction drops the oldest whole GOP whenever possible.</li>
 * </ul>
 */
final class ReplayBuffer {
    /** Default maximum buffered bytes (~40 MiB). */
    public static final int DEFAULT_MAX_BUFFER_BYTES = 40 * 1024 * 1024;

    /** Default maximum buffered frames (3,600 frames = 6 minutes @ 10fps). */
    public static final int DEFAULT_MAX_BUFFER_FRAMES = 3_600;

    private static final int MIN_MAX_BYTES = 64 * 1024;

    public record BufferedFrame(long seq, boolean isKeyframe, byte[] vp9, long tMs) {}

    private final ArrayDeque<BufferedFrame> frames = new ArrayDeque<>();
    private final int maxBytes;
    private final int maxFrames;
    private int totalBytes;
    private long nextSeq;
    private long attempted;
    private long serverAck;
    private long clientAck;
    private boolean awaitingKeyframeAfterEviction;

    public ReplayBuffer() {
        this(DEFAULT_MAX_BUFFER_BYTES, DEFAULT_MAX_BUFFER_FRAMES);
    }

    public ReplayBuffer(int maxBytes, int maxFrames) {
        this.maxBytes = Math.max(maxBytes, MIN_MAX_BYTES);
        this.maxFrames = Math.max(maxFrames, 1);
    }

    List<BufferedFrame> resume(long ack) {
        applyServerAck(ack);
        long first = frames.isEmpty() ? attempted : frames.getFirst().seq();
        if (first > ack) {
            throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                    null, null, false, "VP9 replay history exhausted", null);
        }
        return framesFrom(ack);
    }

    boolean hasPending() {
        return nextSeq > Math.max(serverAck, clientAck);
    }

    public long nextSeq() {
        return nextSeq;
    }

    public long serverAck() {
        return serverAck;
    }

    public long clientAck() {
        return clientAck;
    }

    public int size() {
        return frames.size();
    }

    public boolean isEmpty() {
        return frames.isEmpty();
    }

    public int totalBytes() {
        return totalBytes;
    }

    /**
     * Record a new VP9 frame, validating its header and ensuring frame 0 is a keyframe.
     */
    public long push(byte[] vp9) {
        BufferedFrame frame = reserve(vp9, 0);
        retain(frame);
        return frame.seq();
    }

    BufferedFrame reserve(byte[] vp9, long tMs) {
        Vp9.Vp9FrameInfo info = Vp9.parseHeader(vp9);
        if (nextSeq == 0L && !info.isKeyframe()) {
            throw new SpanException(SpanException.ErrorCode.INVALID_VP9,
                    "the first VP9 frame (seq=0) must be a keyframe");
        }
        byte[] copy = Arrays.copyOf(vp9, vp9.length);
        return new BufferedFrame(nextSeq++, info.isKeyframe(), copy, tMs);
    }

    // Only attempted writes belong in replay. Frames in the send queue must
    // not cause eviction of earlier frames while a reconnect is in progress.
    void retain(BufferedFrame frame) {
        attempted = frame.seq() + 1;
        if (frame.isKeyframe()) {
            awaitingKeyframeAfterEviction = false;
        } else if (awaitingKeyframeAfterEviction) {
            return;
        }
        totalBytes += frame.vp9().length;
        frames.addLast(frame);
        enforceCaps();
    }

    /**
     * Record that the client received result {@code seq} (monotonic: {@code max(clientAck, seq + 1)}).
     */
    public void recordResultReceived(long seq) {
        long candidate = seq == Long.MAX_VALUE ? Long.MAX_VALUE : seq + 1L;
        if (candidate > clientAck) {
            clientAck = candidate;
        }
    }

    /**
     * Apply a server {@code {"type":"ack","seq"}}: delete frames strictly below {@code ackSeq},
     * snapping the trim boundary back to the preceding keyframe if {@code ackSeq} falls mid-GOP.
     */
    public void applyServerAck(long ackSeq) {
        if (ackSeq > serverAck) {
            serverAck = ackSeq;
        }
        long trimBefore = serverAck;
        List<BufferedFrame> snapshot = new ArrayList<>(frames);
        int pos = -1;
        for (int i = 0; i < snapshot.size(); i++) {
            if (snapshot.get(i).seq() >= serverAck) {
                pos = i;
                break;
            }
        }
        if (pos >= 0 && !snapshot.get(pos).isKeyframe()) {
            for (int i = pos - 1; i >= 0; i--) {
                if (snapshot.get(i).isKeyframe()) {
                    trimBefore = snapshot.get(i).seq();
                    break;
                }
            }
        }
        while (!frames.isEmpty() && frames.peekFirst().seq() < trimBefore) {
            BufferedFrame removed = frames.removeFirst();
            totalBytes = Math.max(0, totalBytes - removed.vp9().length);
        }
    }

    /**
     * Return all buffered frames starting at the keyframe at or before {@code fromSeq}.
     */
    public List<BufferedFrame> framesFrom(long fromSeq) {
        if (frames.isEmpty()) {
            return List.of();
        }
        List<BufferedFrame> snapshot = new ArrayList<>(frames);
        int idx = -1;
        for (int i = 0; i < snapshot.size(); i++) {
            if (snapshot.get(i).seq() >= fromSeq) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            return List.of();
        }
        int startIdx = idx;
        if (!snapshot.get(idx).isKeyframe()) {
            for (int i = idx - 1; i >= 0; i--) {
                if (snapshot.get(i).isKeyframe()) {
                    startIdx = i;
                    break;
                }
            }
        }
        return new ArrayList<>(snapshot.subList(startIdx, snapshot.size()));
    }

    /**
     * Return the sequence numbers currently retained in the buffer.
     */
    public List<Long> bufferedSeqs() {
        List<Long> out = new ArrayList<>(frames.size());
        for (BufferedFrame f : frames) {
            out.add(f.seq());
        }
        return out;
    }

    void clearFrames() {
        frames.clear();
        totalBytes = 0;
    }

    private void enforceCaps() {
        while ((totalBytes > maxBytes || frames.size() > maxFrames) && !frames.isEmpty()) {
            // Find the next keyframe after the front frame to drop the oldest whole GOP.
            int nextKfIdx = -1;
            int idx = 0;
            for (BufferedFrame f : frames) {
                if (idx > 0 && f.isKeyframe()) {
                    nextKfIdx = idx;
                    break;
                }
                idx++;
            }
            if (nextKfIdx > 0) {
                for (int i = 0; i < nextKfIdx; i++) {
                    BufferedFrame removed = frames.removeFirst();
                    totalBytes = Math.max(0, totalBytes - removed.vp9().length);
                }
            } else {
                // Single GOP (or lone oversized keyframe) exceeds cap with no later keyframe:
                // drop it rather than exceeding maxBytes or leaving an undecodable delta at head.
                clearFrames();
                awaitingKeyframeAfterEviction = true;
                break;
            }
        }
    }
}
