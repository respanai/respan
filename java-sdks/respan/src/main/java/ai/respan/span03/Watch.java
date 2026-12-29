package ai.respan.span03;

import java.io.*;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.*;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.*;
import java.util.function.Predicate;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.net.http.HttpRequest.BodyPublishers.*;

final class Watch {
    static final int LIMIT = 16 << 20;
    private final SpanClient client;
    private final HttpClient http;
    private final Protocol.StreamConfig config;
    private final Predicate<Protocol.FrameResult> handler;

    Watch(SpanClient client, HttpClient http, Protocol.StreamConfig config,
          Predicate<Protocol.FrameResult> handler) {
        config.validate();
        this.client = client;
        this.http = http;
        this.config = config;
        this.handler = Objects.requireNonNull(handler);
    }

    void run(String source, boolean encodeLocally) throws IOException {
        try {
            if (source.startsWith("rtsp://") || source.startsWith("rtsps://")) {
                if (encodeLocally) encode(source, true);
                else camera(source);
            } else if (source.startsWith("http://") || source.startsWith("https://")) {
                URI uri = URI.create(source);
                var response = fetch(uri);
                try (var in = new BufferedInputStream(response.body())) {
                    String mime = response.headers().firstValue("Content-Type").orElse("").toLowerCase(Locale.ROOT);
                    if (mime.startsWith("video/mp2t") && response.headers().firstValue("Content-Length").isEmpty()) {
                        transportStream(in);
                    } else if (mime.startsWith("multipart/x-mixed-replace") || mime.startsWith("video/x-motion-jpeg")) {
                        mjpeg(in);
                    } else if (mime.contains("mpegurl") || uri.getPath().endsWith(".m3u8")) {
                        hls(uri, bounded(in, 1 << 20));
                    } else {
                        Path temp = Files.createTempFile("respan-", ".video");
                        try {
                            try (var out = Files.newOutputStream(temp)) {
                                byte[] buf = new byte[65536];
                                long size = 0;
                                for (int n; (n = in.read(buf)) != -1;) {
                                    if ((size += n) > 10000L * LIMIT) throw new IOException("video too large");
                                    out.write(buf, 0, n);
                                }
                            }
                            file(temp, encodeLocally);
                        } finally {
                            Files.deleteIfExists(temp);
                        }
                    }
                }
            } else file(Path.of(source), encodeLocally);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("watch interrupted", e);
        }
    }

    private HttpResponse<InputStream> request(HttpRequest req) throws IOException, InterruptedException {
        var res = http.send(req, HttpResponse.BodyHandlers.ofInputStream());
        if (res.statusCode() / 100 == 2) return res;
        try (var body = res.body()) {
            throw SpanException.fromHttp(res.statusCode(), new String(body.readNBytes(8192), UTF_8));
        }
    }

    private HttpResponse<InputStream> fetch(URI uri) throws IOException, InterruptedException {
        if (uri.getUserInfo() != null || !Set.of("http", "https").contains(uri.getScheme()))
            throw new IOException("invalid HTTP source");
        return request(HttpRequest.newBuilder(uri).timeout(Duration.ofSeconds(60)).GET().build());
    }

    static byte[] bounded(InputStream in, int limit) throws IOException {
        byte[] bytes = in.readNBytes(limit + 1);
        if (bytes.length == 0 || bytes.length > limit) throw new IOException("invalid media size");
        return bytes;
    }

    static boolean image(byte[] prefix) {
        String p = new String(prefix, java.nio.charset.StandardCharsets.ISO_8859_1);
        return p.startsWith("\377\330\377") || p.startsWith("\211PNG\r\n\032\n")
                || (p.startsWith("RIFF") && p.startsWith("WEBP", 8))
                || p.startsWith("BM") || p.startsWith("II*\0") || p.startsWith("MM\0*")
                || p.startsWith("GIF87a") || p.startsWith("GIF89a")
                || (p.length() >= 12 && p.startsWith("ftyp", 4) && Set.of(
                    "avif","avis","heic","heix","hevc","hevx","mif1","msf1").contains(p.substring(8,12)));
    }

    void images(Iterable<byte[]> images) throws IOException {
        var it = images.iterator();
        if (!it.hasNext()) return;
        pump(null, frames -> {
            do {
                if (!frames.sendImage(it.next())) return;
            } while (!frames.stopped && it.hasNext());
        });
    }

    @FunctionalInterface
    private interface Producer {
        void run(Frames frames) throws IOException;
    }

    // A decision need not follow every input. Only the outbound writer can
    // apply backpressure; the receiver stays alive through the final drain.
    private void pump(Closeable source, Producer producer) throws IOException {
        try (var frames = new Frames(source)) {
            try {
                producer.run(frames);
            } catch (IOException failure) {
                // A receiver stopping a blocked camera can cause a read error.
                if (source == null || !frames.stopped) throw failure;
            }
        }
    }

    private final class Frames implements Closeable {
        private final SpanStream stream = client.connect(config);
        private final Thread receiver;
        private volatile boolean stopped;
        private Throwable failure;

        Frames(Closeable source) {
            receiver = new Thread(() -> {
                try {
                    for (;;) {
                        var result = stream.receiveResult(-1);
                        if (result.isEmpty() || !handler.test(result.get())) return;
                    }
                } catch (Throwable cause) {
                    failure = cause;
                } finally {
                    stopped = true;
                    if (source != null) {
                        try { source.close(); }
                        catch (IOException ignored) { /* Stop a pending camera read. */ }
                    }
                }
            }, "respan-watch-results");
            receiver.setDaemon(true);
            receiver.start();
        }

        boolean sendImage(byte[] bytes) throws IOException {
            if (bytes.length > LIMIT || !image(bytes.length <= 12 ? bytes : Arrays.copyOf(bytes, 12)))
                throw new IOException("invalid image");
            if (!ready()) return false;
            if (stream.sendImage(bytes).isEmpty()) throw new IOException("image not accepted");
            return true;
        }

        boolean ready() throws IOException {
            if (stopped) return false;
            stream.awaitWatchCapacity(() -> stopped);
            if (!stream.droppedFrames().isEmpty()) throw new IOException("image dropped");
            return !stopped;
        }

        @Override public void close() throws IOException {
            stream.close();
            boolean interrupted = false;
            while (receiver.isAlive()) {
                try { receiver.join(); }
                catch (InterruptedException e) { interrupted = true; }
            }
            if (interrupted) Thread.currentThread().interrupt();
            if (failure instanceof RuntimeException e) throw e;
            if (failure instanceof Error e) throw e;
            if (failure != null) throw new IOException("watch receiver failed", failure);
            if (interrupted) throw new InterruptedIOException("watch interrupted");
            if (!stream.droppedFrames().isEmpty()) throw new IOException("image dropped");
        }
    }

    private void transportStream(InputStream in) throws IOException, InterruptedException {
        try (var relay = new Relay("mpegts", in)) {
            boolean sent = false;
            for (;;) {
                byte[] packets;
                try {
                    packets = in.readNBytes(188 * 64);
                } catch (IOException e) {
                    if (!relay.check()) return;
                    throw e;
                }
                if (!relay.check()) return;
                if (packets.length == 0) break;
                if (packets.length % 188 != 0) throw new EOFException("truncated MPEG-TS packet");
                for (int i = 0; i < packets.length; i += 188)
                    if (packets[i] != 0x47) throw new IOException("invalid MPEG-TS sync byte");
                if (!relay.send(packets, 0, 0)) return;
                sent = true;
            }
            if (!sent) throw new EOFException("empty MPEG-TS stream");
            relay.finish();
        }
    }

    private void mjpeg(InputStream input) throws IOException {
        pump(input, frames -> {
            ByteArrayOutputStream frame = new ByteArrayOutputStream();
            int previous = 0, count = 0;
            for (int b; (b = input.read()) != -1; previous = b) {
                if (frame.size() == 0) {
                    if (previous != 255 || b != 216) continue;
                    frame.write(255);
                }
                frame.write(b);
                if (frame.size() > LIMIT) throw new IOException("oversized MJPEG image");
                if (previous == 255 && b == 217) {
                    if (!frames.sendImage(frame.toByteArray())) return;
                    frame.reset();
                    ++count;
                }
            }
            if (count == 0 || frame.size() != 0) throw new EOFException("truncated MJPEG");
        });
    }

    private void file(Path path, boolean encodeLocally) throws IOException, InterruptedException {
        if (!Files.isRegularFile(path) || Files.size(path) == 0) throw new IOException("expected nonempty file");
        try (var in = new BufferedInputStream(Files.newInputStream(path))) {
            in.mark(16);
            boolean still = image(in.readNBytes(12));
            in.reset();
            if (still) {
                images(List.of(bounded(in, LIMIT)));
                return;
            }
        }
        if (encodeLocally) {
            encode(path.toString(), false);
            return;
        }
        var query = new StringBuilder("?fps=5");
        config.toMap().forEach((key, value) -> {
            if (!key.equals("metadata")) query.append('&').append(key).append('=')
                    .append(URLEncoder.encode(value instanceof String s ? s : Json.stringify(value), UTF_8));
        });
        if (Files.size(path) <= 500_000_000L) {
            var req = client.request("/v1/streams/videos" + query, Duration.ofMinutes(15))
                    .header("Content-Type","application/octet-stream").POST(ofFile(path)).build();
            HttpResponse<InputStream> res;
            try {
                res = request(req);
            } catch (SpanException failure) {
                if (!Integer.valueOf(413).equals(failure.httpStatus())) throw failure;
                multipart(path, query);
                return;
            }
            try (var in = new BufferedInputStream(res.body())) {
                var line = new ByteArrayOutputStream();
                for (int b;;) {
                    b = in.read();
                    if (b != -1 && b != '\n') {
                        if (line.size() >= LIMIT) throw new IOException("oversized video result");
                        line.write(b);
                        continue;
                    }
                    String raw = line.toString(UTF_8).strip();
                    line.reset();
                    if (!raw.isEmpty()) {
                        var message = ServerMessage.parse(raw);
                        if (message.type().equals("ended") || !deliver(message)) return;
                    }
                    if (b == -1) throw new EOFException("video response missing ended");
                }
            }
        }
        multipart(path, query);
    }

    private boolean deliver(ServerMessage message) throws IOException {
        if (!message.type().equals("result")) return true;
        var row = message.fields();
        if (row.containsKey("video_ms")) {
            Double ms = Json.asDouble(row.get("video_ms"));
            if (ms == null || ms < 0) throw new IOException("invalid video_ms");
            row.put("t", ms / 1000);
        }
        return handler.test(Protocol.FrameResult.fromMap(row));
    }

    private Map<String,Object> json(String path, boolean post) {
        var builder = client.request("/v1/streams/videos" + path, Duration.ofMinutes(2));
        return Json.parseObject(client.sendWithRetry((post ? builder.POST(noBody()) : builder.GET()).build()));
    }

    private void multipart(Path path, StringBuilder query) throws IOException, InterruptedException {
        if (Files.size(path) > 10000L * LIMIT) throw new IOException("video too large");
        String id = Json.asString(json("/uploads" + query, true).get("id"));
        if (id == null || !id.matches("[A-Za-z0-9_-]+")) throw new IOException("invalid upload id");
        String upload = "/uploads/" + id;
        try (var in = Files.newInputStream(path)) {
            byte[] buffer = new byte[LIMIT];
            for (int part = 1, n; (n = in.readNBytes(buffer, 0, LIMIT)) > 0; part++) {
                client.sendWithRetry(client.request("/v1/streams/videos" + upload + "/parts/" + part, Duration.ofMinutes(3))
                        .header("Content-Type", "application/octet-stream").PUT(ofByteArray(buffer,0,n)).build());
            }
        }
        json(upload + ":complete", true);
        long deadline = System.nanoTime() + Duration.ofHours(24).toNanos();
        while (true) {
            var status = json("/" + id, false);
            if ("done".equals(status.get("status"))) break;
            if (!"processing".equals(status.get("status")) || System.nanoTime() >= deadline)
                throw new IOException("video job failed or expired: " + status.get("error"));
            Thread.sleep(1000);
        }
        long after = 0;
        while (true) {
            var page = json("/" + id + "/results?after=" + after + "&limit=500", false);
            var rows = Json.asList(page.get("data"));
            if (rows == null) throw new IOException("missing result data");
            for (var row : rows) if (!deliver(ServerMessage.parse(Json.stringify(row)))) return;
            if (Boolean.FALSE.equals(page.get("has_more"))) return;
            Long next = Json.asLong(page.get("next_after"));
            if (next == null || next <= after) throw new IOException("invalid result cursor");
            after = next;
        }
    }

    private void camera(String source) throws IOException, InterruptedException {
        try (var worker = Vp9Source.copy(source)) {
            if (worker.codec().equals("MJPG")) {
                pump(worker::close, frames -> {
                    for (byte[] bytes; !frames.stopped && (bytes = worker.nextFrame()) != null;)
                        if (!frames.sendImage(bytes)) return;
                });
            } else {
                try (var relay = new Relay(worker.codec().toLowerCase(Locale.ROOT))) {
                    int flags = 1;
                    for (Vp9Source.Packet packet; (packet = worker.nextPacket()) != null;) {
                        if (!relay.send(packet.bytes(), packet.pts(), flags)) return;
                        flags = 0;
                    }
                    relay.finish();
                }
            }
        }
    }

    private void encode(String source, boolean live) throws IOException {
        try (var worker = new Vp9Source(source, Vp9Source.Backend.AUTO, 5, config.res(), 10)) {
            pump(worker::close, frames -> {
                long ms = 0;
                long nextSend = System.nanoTime();
                for (byte[] bytes; !frames.stopped && (bytes = worker.nextFrame()) != null;) {
                    if (!frames.ready()) return;
                    if (live) frames.stream.sendVp9(bytes);
                    else {
                        try {
                            java.util.concurrent.TimeUnit.NANOSECONDS.sleep(nextSend - System.nanoTime());
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                            throw new java.io.InterruptedIOException("VP9 playback interrupted");
                        }
                        if (frames.stopped) return;
                        nextSend = System.nanoTime() + 200_000_000L;
                        frames.stream.sendVp9(bytes, ms);
                    }
                    ms += 200;
                }
            });
        }
    }

    final class Relay implements AutoCloseable {
        private final String id;
        private final WebSocketTransport.Attachment link;
        private final WebSocketTransport.Writer writer = new WebSocketTransport.Writer();
        private final Thread receiver;
        private final Thread acknowledger;
        private long pendingAck;
        private final InputWindow window;
        private boolean ending, stopped;
        private Throwable failure;

        private final Closeable source;

        Relay(String encoding) {
            this(encoding, null);
        }

        Relay(String encoding, Closeable source) {
            this.source = source;
            var created = client.createStream(config);
            id = created.id();
            try {
                String url = WebSocketTransport.buildWsAttachUrl(created.wsUrl(), created.token(), 0, null, 0);
                link = WebSocketTransport.connectAndAwaitAck(http, url + "&encoding=" + encoding + "&fps=5&res="
                        + config.res(), System.nanoTime() + SpanClient.WS_CONNECT_TIMEOUT.toNanos(), false, encoding);
            } catch (RuntimeException failure) {
                client.deleteStreamBestEffort(id);
                throw failure;
            }
            window = link.window();
            receiver = new Thread(this::receive, "respan-relay");
            receiver.setDaemon(true);
            acknowledger = new Thread(this::sendAcks, "respan-relay-acks");
            acknowledger.setDaemon(true);
            receiver.start();
            acknowledger.start();
        }

        boolean send(byte[] bytes, long pts, int flags) throws IOException, InterruptedException {
            if (bytes.length == 0 || bytes.length > LIMIT) throw new IOException("invalid segment size");
            long sequence;
            synchronized (this) {
                if (!awaitCapacity(() -> window.fits(bytes.length))) return false;
                sequence = window.reserve(bytes.length);
            }
            var packet = ByteBuffer.allocate(17 + bytes.length).putLong(sequence)
                    .putLong(pts).put((byte)flags).put(bytes);
            // The JDK allows only one pending data write. Serialize writes separately
            // so a blocked socket never prevents input ACKs or cancellation.
            boolean sent;
            synchronized (writer) {
                sent = writer.binary(link.socket(), packet.array());
            }
            return checkWrite(sent);
        }

        void finish() throws IOException, InterruptedException {
            synchronized (this) {
                if (!awaitCapacity(window::empty)) return;
                ending = true;
            }
            boolean sent;
            synchronized (writer) {
                sent = writer.text(link.socket(), Protocol.encodeClientEnd());
            }
            synchronized (this) {
                if (!checkWrite(sent)) return;
                // The receiver enforces an idle deadline even during long final drains.
                while (!stopped) wait();
                check();
            }
        }

        private synchronized boolean checkWrite(boolean sent) throws IOException, InterruptedException {
            if (!sent) {
                long deadline = System.nanoTime() + Duration.ofMillis(100).toNanos();
                while (!stopped && deadline > System.nanoTime())
                    java.util.concurrent.TimeUnit.NANOSECONDS.timedWait(this, deadline - System.nanoTime());
                if (check()) throw new IOException("relay write failed");
                return false;
            }
            return check();
        }

        // Only the newest cumulative ACK matters. Keep the receiver free to read
        // credits, errors and cancellation while a binary write owns the socket.
        private void sendAcks() {
            try {
                for (;;) {
                    long seq;
                    synchronized (this) {
                        while (pendingAck == 0 && !stopped) wait();
                        if (stopped) return;
                        seq = pendingAck;
                        pendingAck = 0;
                    }
                    synchronized (writer) {
                        if (!writer.text(link.socket(), Protocol.encodeClientAck(seq))) {
                            link.listener().onError(link.socket(), new IOException("result ack failed"));
                            return;
                        }
                    }
                }
            } catch (InterruptedException close) {
                Thread.currentThread().interrupt();
            }
        }

        private synchronized boolean check() throws IOException {
            if (failure instanceof RuntimeException e) throw e;
            if (failure instanceof Error e) throw e;
            if (failure instanceof IOException e) throw e;
            if (failure != null) throw new IOException("relay interrupted", failure);
            return !stopped;
        }

        // Reset the idle deadline only when an input ACK has actually freed credit.
        private boolean awaitCapacity(java.util.function.BooleanSupplier available)
                throws IOException, InterruptedException {
            while (!stopped && !available.getAsBoolean()) {
                int pending = window.pending();
                long deadline = System.nanoTime() + Duration.ofSeconds(60).toNanos();
                while (!stopped && window.pending() == pending) {
                    long remaining = deadline - System.nanoTime();
                    if (remaining <= 0) throw new IOException("relay input ack timed out");
                    java.util.concurrent.TimeUnit.NANOSECONDS.timedWait(this, remaining);
                }
            }
            return check();
        }

        // A result can arrive long after input_ack, even while the source is idle.
        private void receive() {
            Throwable error = null;
            try {
                for (;;) {
                    var event = link.listener().poll(Duration.ofSeconds(60).toNanos());
                    if (!(event instanceof WebSocketTransport.WsText text)) throw new IOException("relay interrupted");
                    var message = ServerMessage.parse(text.text());
                    switch (message.type()) {
                        case "input_ack" -> {
                            synchronized (this) {
                                window.acknowledge(message.fields().get("next"));
                                notifyAll();
                            }
                        }
                        case "result", "dropped" -> {
                            if (!deliver(message)) return;
                            Long seq = Json.asLong(message.fields().get("seq"));
                            if (seq != null) synchronized (this) {
                                pendingAck = Math.max(pendingAck, seq + 1);
                                notifyAll();
                            }
                        }
                        case "ended" -> {
                            synchronized (this) {
                                if (!ending) throw new EOFException("relay ended early");
                            }
                            return;
                        }
                        default -> { }
                    }
                }
            } catch (Throwable cause) {
                error = cause;
            } finally {
                synchronized (this) {
                    failure = error;
                    stopped = true;
                    writer.beginDrain(System.nanoTime());
                    notifyAll();
                }
                if (source != null) {
                    try { source.close(); }
                    catch (IOException ignored) { /* The consumer or relay already stopped. */ }
                }
            }
        }

        public void close() {
            receiver.interrupt();
            acknowledger.interrupt();
            link.close();
            boolean interrupted = false;
            for (Thread thread : new Thread[]{receiver, acknowledger}) {
                while (thread.isAlive()) {
                    try { thread.join(); }
                    catch (InterruptedException e) { interrupted = true; }
                }
            }
            if (interrupted) Thread.currentThread().interrupt();
            client.deleteStreamBestEffort(id);
        }
    }

    private byte[] get(URI uri, int limit) throws IOException, InterruptedException {
        try (var in = fetch(uri).body()) { return bounded(in, limit); }
    }

    private void hls(URI uri, byte[] manifest) throws IOException, InterruptedException {
        Relay relay = null;
        URI init = null;
        long next = -1;
        int depth = 0;
        try {
            playlist: while (true) {
                String text = new String(manifest, UTF_8);
                if (!text.startsWith("#EXTM3U")) throw new IOException("invalid HLS playlist");
                long seq = 0;
                boolean variant = false, done = false;
                int flags = 0;
                for (String raw : text.split("\n")) {
                    String line = raw.strip();
                    if (line.startsWith("#EXT-X-STREAM-INF:")) variant = true;
                    else if (line.equals("#EXT-X-ENDLIST")) done = true;
                    else if (line.equals("#EXT-X-DISCONTINUITY")) flags = 4;
                    else if (line.startsWith("#EXT-X-MEDIA-SEQUENCE:")) seq = Long.parseLong(line.substring(22));
                    else if (line.startsWith("#EXT-X-KEY:") || line.contains("BYTERANGE"))
                        throw new IOException("encrypted or byte-range HLS not supported");
                    else if (line.startsWith("#EXT-X-MAP:")) {
                        var m = java.util.regex.Pattern.compile("URI=\"([^\"]+)\"").matcher(line);
                        if (!m.find()) throw new IOException("invalid HLS init");
                        URI map = uri.resolve(m.group(1));
                        if (!map.equals(init)) {
                            if (relay == null) relay = new Relay("fmp4");
                            if (!relay.send(get(map, LIMIT), 0, flags | 2)) return;
                            init = map;
                            flags = 0;
                        }
                    } else if (!line.isEmpty() && !line.startsWith("#")) {
                        URI part = uri.resolve(line);
                        if (variant) {
                            if (++depth > 4 || relay != null) throw new IOException("invalid HLS variant nesting");
                            uri = part;
                            manifest = get(uri, 1 << 20);
                            continue playlist;
                        }
                        if (seq >= next) {
                            if (relay == null) relay = new Relay("mpegts");
                            if (next >= 0 && seq != next) flags |= 4;
                            if (!relay.send(get(part, LIMIT), 0, flags)) return;
                            next = seq + 1;
                        }
                        seq++;
                        flags = 0;
                    }
                }
                if (relay != null && !relay.check()) return;
                if (done) {
                    if (relay == null) throw new IOException("empty HLS playlist");
                    relay.finish();
                    return;
                }
                Thread.sleep(1000);
                manifest = get(uri, 1 << 20);
            }
        } finally {
            if (relay != null) relay.close();
        }
    }
}
