package ai.respan.span03;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

/**
 * Local VP9 frames from a file or RTSP. Use try-with-resources to stop capture on early exit.
 * AUTO switches to FFmpeg only if GStreamer cannot produce the first keyframe.
 */
public final class Vp9Source implements AutoCloseable {
    public enum Backend { AUTO, GSTREAMER, FFMPEG }

    private static final ScheduledThreadPoolExecutor WATCHDOG = new ScheduledThreadPoolExecutor(1, task -> {
        Thread thread = new Thread(task, "respan-capture-timeout");
        thread.setDaemon(true);
        return thread;
    });

    static {
        WATCHDOG.setRemoveOnCancelPolicy(true);
    }

    private static void stop(Process proc) throws IOException {
        if (proc.isAlive()) proc.destroyForcibly();
        try {
            if (!proc.waitFor(2, TimeUnit.SECONDS)) throw new IOException("Encoder did not exit");
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new InterruptedIOException("Interrupted while stopping capture");
        }
    }

    private final Process process;
    private final DataInputStream input;
    private final Backend backend;
    private final String codec;
    private Packet first;
    private volatile boolean closed;

    public Vp9Source(String source) throws IOException {
        this(source, Backend.AUTO, 5, 640, 10);
    }

    public Vp9Source(String source, Backend mode, int fps, int res, int keyint) throws IOException {
        this(open(source, mode, fps, res, keyint));
    }

    private Vp9Source(Capture capture) {
        backend = capture.backend();
        process = capture.process();
        input = capture.input();
        first = capture.first();
        codec = capture.codec();
    }

    static Vp9Source copy(String source) throws IOException {
        return new Vp9Source(start(Backend.GSTREAMER,
                List.of(MediaRuntime.executable(), "copy", "0", "0", source), true));
    }

    String codec() { return codec; }

    private static Capture open(String source, Backend mode, int fps, int res, int keyint) throws IOException {
        if (source == null || source.isEmpty() || source.indexOf(0) >= 0 || mode == null ||
                fps < 1 || fps > 240 || res < 64 || res > 8192 || keyint < 1 || keyint > 65535) {
            throw new IllegalArgumentException("Invalid VP9 source or capture settings");
        }
        Capture capture;
        if (mode == Backend.FFMPEG) {
            capture = ffmpeg(source, fps, res, keyint);
        } else {
            try {
                String worker = MediaRuntime.executable();
                capture = start(Backend.GSTREAMER, List.of(worker,
                        Integer.toString(fps), Integer.toString(res), Integer.toString(keyint), source), false);
            } catch (IOException error) {
                if (mode == Backend.GSTREAMER || Thread.currentThread().isInterrupted()) {
                    throw error;
                }
                try {
                    capture = ffmpeg(source, fps, res, keyint);
                } catch (IOException fallback) {
                    fallback.addSuppressed(error);
                    throw fallback;
                }
            }
        }
        return capture;
    }

    record Packet(byte[] bytes, long pts) {}
    private record Capture(Backend backend, Process process, DataInputStream input, Packet first, String codec) {}

    private static Capture ffmpeg(String source, int fps, int res, int keyint) throws IOException {
        var args = new ArrayList<>(List.of("ffmpeg", "-nostdin", "-v", "error"));
        if (source.startsWith("rtsp://") || source.startsWith("rtsps://")) {
            args.addAll(List.of("-rtsp_transport", "tcp", "-timeout", "15000000", "-i", source));
        } else {
            args.addAll(List.of("-i", "file:" + source));
        }
        String scale = "fps=" + fps + ",scale='min(" + res + ",iw)':'min(" + res + ",ih)'"
                + ":force_original_aspect_ratio=decrease:force_divisible_by=2";
        args.addAll(List.of("-an", "-vf", scale, "-pix_fmt", "yuv420p", "-c:v", "libvpx-vp9",
                "-g", Integer.toString(keyint), "-deadline", "realtime", "-cpu-used", "8",
                "-lag-in-frames", "0", "-auto-alt-ref", "0", "-flush_packets", "1", "-f", "ivf", "pipe:1"));
        return start(Backend.FFMPEG, args, false);
    }

    private static Capture start(Backend backend, List<String> args, boolean copy) throws IOException {
        Process proc = new ProcessBuilder(args).redirectError(ProcessBuilder.Redirect.DISCARD).start();
        DataInputStream data = new DataInputStream(proc.getInputStream());
        var timeout = WATCHDOG.schedule(() -> proc.destroyForcibly(), 20, TimeUnit.SECONDS);
        try {
            proc.getOutputStream().close();
            byte[] header = new byte[32];
            data.readFully(header);
            String codec = new String(header, 8, 4, StandardCharsets.US_ASCII);
            if (!new String(header, 0, 8, StandardCharsets.US_ASCII).equals("DKIF\0\0 \0")
                    || (copy ? !List.of("H264","H265","MJPG").contains(codec) : !codec.equals("VP90"))) {
                throw new IOException("Invalid media worker header");
            }
            return new Capture(backend, proc, data, readFrame(data, true, copy), codec);
        } catch (IOException | RuntimeException error) {
            try { stop(proc); } finally { data.close(); }
            throw new IOException(backend + " failed to produce an initial media frame", error);
        } finally {
            timeout.cancel(false);
        }
    }

    private static Packet readFrame(DataInputStream input, boolean first, boolean copy) throws IOException {
        int low = input.read();
        if (low < 0 && !first) {
            return null;
        }
        int size = low | (input.readUnsignedByte() << 8) | (input.readUnsignedByte() << 16)
                | (input.readUnsignedByte() << 24);
        if (size <= 0 || size > (copy ? Watch.LIMIT : Vp9.MAX_VP9_FRAME_BYTES)) {
            throw new IOException("Invalid IVF frame size");
        }
        long pts = Long.reverseBytes(input.readLong());
        byte[] frame = new byte[size];
        input.readFully(frame);
        if (first && !copy && !Vp9.parseHeader(frame).isKeyframe()) {
            throw new IOException("Expected initial VP9 keyframe");
        }
        return new Packet(frame, pts);
    }

    public Backend backend() {
        return backend;
    }

    /** Returns null at clean end of file. Encoder errors are never treated as EOF. */
    public byte[] nextFrame() throws IOException {
        var packet = nextPacket();
        return packet == null ? null : packet.bytes();
    }

    Packet nextPacket() throws IOException {
        if (closed) {
            return null;
        }
        if (first != null) {
            Packet frame = first;
            first = null;
            return frame;
        }
        var timeout = WATCHDOG.schedule(() -> process.destroyForcibly(), 20, TimeUnit.SECONDS);
        try {
            Packet frame = readFrame(input, false, !codec.equals("VP90"));
            if (frame == null) {
                if (process.waitFor() != 0) {
                    throw new IOException(backend + " capture failed");
                }
                close();
            }
            return frame;
        } catch (InterruptedException error) {
            close();
            Thread.currentThread().interrupt();
            throw new InterruptedIOException("Interrupted while finishing capture");
        } catch (IOException | RuntimeException error) {
            close();
            throw error;
        } finally {
            timeout.cancel(false);
        }
    }

    @Override
    public synchronized void close() throws IOException {
        if (!closed) {
            closed = true;
            try { stop(process); } finally { input.close(); }
        }
    }
}
