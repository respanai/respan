package ai.respan.span03;

/**
 * Pure-Java VP9 uncompressed header inspection and Span-03 protocol v2 binary framing ({@code seq:u64 | t_ms:u64 | data}).
 */
final class Vp9 {
    /** Size of the Span-03 protocol v2 binary WebSocket frame header (two big-endian uint64 fields). */
    public static final int FRAME_HEADER_BYTES = 16;

    /** Maximum single VP9 frame payload size (1 MiB). */
    public static final int MAX_VP9_FRAME_BYTES = 1024 * 1024;

    private Vp9() {}

    /**
     * Parsed metadata from a raw VP9 frame's uncompressed header.
     */
    public record Vp9FrameInfo(
            int profile,
            boolean isKeyframe,
            boolean showFrame,
            Integer width,
            Integer height
    ) {}

    private static final class BitReader {
        private final byte[] data;
        private int bitPos;

        BitReader(byte[] data) {
            this.data = data;
            this.bitPos = 0;
        }

        Integer readBits(int count) {
            if (count == 0) {
                return 0;
            }
            if (bitPos + count > data.length * 8) {
                return null;
            }
            int out = 0;
            for (int i = 0; i < count; i++) {
                int b = data[bitPos >>> 3] & 0xFF;
                int shift = 7 - (bitPos & 7);
                out = (out << 1) | ((b >>> shift) & 1);
                bitPos++;
            }
            return out;
        }

        int requireBits(int count, String errMsg) {
            Integer v = readBits(count);
            if (v == null) {
                throw new SpanException(SpanException.ErrorCode.INVALID_VP9, errMsg);
            }
            return v;
        }

        int requireBit(String errMsg) {
            return requireBits(1, errMsg);
        }
    }

    /**
     * Inspect a raw VP9 frame (no WebM/IVF container) and extract keyframe, profile, and size metadata.
     */
    public static Vp9FrameInfo parseHeader(byte[] bytes) {
        if (bytes == null || bytes.length == 0) {
            throw new SpanException(SpanException.ErrorCode.INVALID_VP9, "empty VP9 frame");
        }
        if (bytes.length > MAX_VP9_FRAME_BYTES) {
            throw new SpanException(SpanException.ErrorCode.INVALID_VP9,
                    "VP9 frame exceeds " + MAX_VP9_FRAME_BYTES + " bytes (got " + bytes.length + ")");
        }

        BitReader r = new BitReader(bytes);
        int frameMarker = r.requireBits(2, "truncated frame_marker");
        if (frameMarker != 2) {
            throw new SpanException(SpanException.ErrorCode.INVALID_VP9,
                    "invalid VP9 frame_marker " + frameMarker + " (expected 2)");
        }
        int profileLow = r.requireBit("truncated profile");
        int profileHigh = r.requireBit("truncated profile");
        int profile = (profileHigh << 1) | profileLow;
        if (profile == 3) {
            int reserved = r.requireBit("truncated profile reserved bit");
            if (reserved != 0) {
                throw new SpanException(SpanException.ErrorCode.INVALID_VP9,
                        "invalid VP9 profile 3 reserved bit");
            }
        }

        int showExistingFrame = r.requireBit("truncated show_existing_frame");
        if (showExistingFrame == 1) {
            return new Vp9FrameInfo(profile, false, true, null, null);
        }

        int frameType = r.requireBit("truncated frame_type");
        boolean showFrame = r.requireBit("truncated show_frame") == 1;
        r.requireBit("truncated error_resilient");

        boolean isKeyframe = (frameType == 0);
        if (!isKeyframe) {
            return new Vp9FrameInfo(profile, false, showFrame, null, null);
        }

        int sync0 = r.requireBits(8, "truncated keyframe sync code");
        int sync1 = r.requireBits(8, "truncated keyframe sync code");
        int sync2 = r.requireBits(8, "truncated keyframe sync code");
        if (sync0 != 0x49 || sync1 != 0x83 || sync2 != 0x42) {
            throw new SpanException(SpanException.ErrorCode.INVALID_VP9,
                    String.format("invalid VP9 keyframe sync code: 0x%02x 0x%02x 0x%02x", sync0, sync1, sync2));
        }

        // Color config (VP9 spec section 6.2.2) before frame_size.
        if (profile >= 2) {
            r.requireBit("truncated bit_depth");
        }
        int colorSpace = r.requireBits(3, "truncated color_space");
        if (colorSpace != 7) {
            r.requireBit("truncated color_range");
            if (profile == 1 || profile == 3) {
                r.requireBit("truncated subsampling_x");
                r.requireBit("truncated subsampling_y");
                r.requireBit("truncated reserved_zero");
            }
        } else if (profile == 1 || profile == 3) {
            r.requireBit("truncated reserved_zero");
        }

        int rawW = r.requireBits(16, "truncated frame width");
        int rawH = r.requireBits(16, "truncated frame height");
        Integer width = rawW + 1;
        Integer height = rawH + 1;

        return new Vp9FrameInfo(profile, true, showFrame, width, height);
    }

    /**
     * Convenience helper returning {@code true} iff {@code vp9} is a valid VP9 keyframe.
     */
    public static boolean isKeyframe(byte[] vp9) {
        return parseHeader(vp9).isKeyframe();
    }

    static byte[] packFrame(long seq, byte[] vp9, long tMs) {
        return java.nio.ByteBuffer.allocate(FRAME_HEADER_BYTES + vp9.length)
                .putLong(seq).putLong(tMs).put(vp9).array();
    }
}
