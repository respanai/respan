package ai.respan.span03;

import java.util.Arrays;

final class Vp9Fixtures {
    private Vp9Fixtures() {}

    /**
     * Build a minimal valid VP9 profile 0 keyframe for tests and synthetic streams.
     */
    public static byte[] syntheticKeyframe(int width, int height, byte[] extra) {
        int wMinus1 = Math.max(0, width - 1) & 0xFFFF;
        int hMinus1 = Math.max(0, height - 1) & 0xFFFF;

        int[] bits = new int[68];
        int p = 0;
        p = putBits(bits, p, 0b10, 2);      // frame_marker = 2
        p = putBits(bits, p, 0, 2);         // profile = 0
        p = putBits(bits, p, 0, 1);         // show_existing_frame = 0
        p = putBits(bits, p, 0, 1);         // frame_type = 0 (keyframe)
        p = putBits(bits, p, 1, 1);         // show_frame = 1
        p = putBits(bits, p, 0, 1);         // error_resilient = 0
        p = putBits(bits, p, 0x49, 8);      // sync 0
        p = putBits(bits, p, 0x83, 8);      // sync 1
        p = putBits(bits, p, 0x42, 8);      // sync 2
        p = putBits(bits, p, 0, 3);         // color_space = 0
        p = putBits(bits, p, 0, 1);         // color_range = 0
        p = putBits(bits, p, wMinus1, 16);  // width - 1
        p = putBits(bits, p, hMinus1, 16);  // height - 1

        int headerBytes = (p + 7) / 8; // 9 bytes
        int extraLen = extra == null ? 0 : extra.length;
        byte[] out = new byte[headerBytes + extraLen];
        for (int i = 0; i < p; i++) {
            if (bits[i] != 0) {
                out[i >>> 3] |= (byte) (1 << (7 - (i & 7)));
            }
        }
        if (extraLen > 0) {
            System.arraycopy(extra, 0, out, headerBytes, extraLen);
        }
        return out;
    }

    public static byte[] syntheticKeyframe(int width, int height) {
        return syntheticKeyframe(width, height, null);
    }

    /**
     * Build a minimal valid VP9 profile 0 inter (delta) frame for tests.
     */
    public static byte[] syntheticDelta(byte[] extra) {
        int extraLen = extra == null ? 0 : extra.length;
        byte[] out = new byte[3 + extraLen];
        out[0] = (byte) 0x86;
        out[1] = 0x00;
        out[2] = 0x00;
        if (extraLen > 0) {
            System.arraycopy(extra, 0, out, 3, extraLen);
        }
        return out;
    }

    public static byte[] syntheticDelta() {
        return syntheticDelta(null);
    }

    private static int putBits(int[] buf, int pos, int val, int count) {
        for (int i = count - 1; i >= 0; i--) {
            buf[pos++] = (val >>> i) & 1;
        }
        return pos;
    }

    record V2Frame(long seq, long tMs, byte[] vp9) {}

    /** Decode the sequence, elapsed milliseconds and VP9 payload. */
    public static V2Frame decodeV2Frame(byte[] payload) {
        if (payload == null || payload.length <= Vp9.FRAME_HEADER_BYTES) {
            throw new SpanException(SpanException.ErrorCode.INVALID_VP9, "binary frame too short");
        }
        java.nio.ByteBuffer header = java.nio.ByteBuffer.wrap(payload);
        byte[] vp9 = Arrays.copyOfRange(payload, Vp9.FRAME_HEADER_BYTES, payload.length);
        Vp9.parseHeader(vp9);
        return new V2Frame(header.getLong(), header.getLong(), vp9);
    }

}
