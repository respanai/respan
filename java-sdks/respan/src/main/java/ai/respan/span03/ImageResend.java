package ai.respan.span03;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;

/**
 * The images a stream sent and has no answer for yet, kept to resend after a reconnect.
 *
 * <p>Results come in input order, so a result naming {@code client_seq} k answers every image
 * up to k: an earlier image with no result of its own was dropped. A reattach names the oldest
 * image kept as {@code image_base} and resends the kept images in order; the gateway skips the
 * ones it already received and encodes the ones lost with the old socket. Shared cases:
 * {@code spec/protocol/image_resend.json}. Guarded by the stream lock.
 */
final class ImageResend {
    static final int MAX_RESEND_IMAGES = 256;
    static final long MAX_RESEND_BYTES = 32L * 1024 * 1024;

    private record Kept(long index, byte[] image) { }

    private final int maxImages;
    private final long maxBytes;
    private final ArrayDeque<Kept> kept = new ArrayDeque<>();
    private long keptBytes;
    private long sent;
    private long answered;

    ImageResend() {
        this(MAX_RESEND_IMAGES, MAX_RESEND_BYTES);
    }

    ImageResend(int maxImages, long maxBytes) {
        this.maxImages = maxImages;
        this.maxBytes = maxBytes;
    }

    /** Images written to a socket at least once (each one's index is its order). */
    long sent() {
        return sent;
    }

    /** Keeps an image about to be written; past the limits the oldest go, never the newest. */
    void recordSent(byte[] image) {
        kept.addLast(new Kept(sent, image));
        keptBytes += image.length;
        sent++;
        while (kept.size() > 1 && (kept.size() > maxImages || keptBytes > maxBytes)) {
            keptBytes -= kept.removeFirst().image().length;
        }
    }

    /** Records a result for image {@code clientSeq}. False for a duplicate of one answered. */
    boolean answered(long clientSeq) {
        if (clientSeq < answered) return false;
        answered = clientSeq + 1;
        while (!kept.isEmpty() && kept.getFirst().index() <= clientSeq) {
            keptBytes -= kept.removeFirst().image().length;
        }
        return true;
    }

    /** The index the next socket's first image has: null on a stream that sent none. */
    Long imageBase() {
        if (sent == 0) return null;
        return kept.isEmpty() ? sent : kept.getFirst().index();
    }

    /** The kept images, oldest first: resent on a new socket before any new image. */
    List<byte[]> unanswered() {
        List<byte[]> images = new ArrayList<>(kept.size());
        for (Kept k : kept) images.add(k.image());
        return images;
    }
}
