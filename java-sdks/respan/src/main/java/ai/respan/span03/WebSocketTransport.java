package ai.respan.span03;

import java.net.URI;
import java.net.URLDecoder;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.WebSocket;
import java.net.http.WebSocketHandshakeException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionStage;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.ArrayList;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Predicate;

final class WebSocketTransport {
    private WebSocketTransport() {}

    sealed interface LoopEvent permits SendFrame, SendEnd, StreamListener {}
    sealed interface Inbound permits WsText, WsClosed, WsError {}
    sealed interface SendFrame extends LoopEvent permits SendVp9, SendImage {}
    record SendVp9(ReplayBuffer.BufferedFrame frame) implements SendFrame {}
    record SendImage(byte[] bytes) implements SendFrame {}
    record SendEnd(CountDownLatch done) implements LoopEvent {}
    record WsText(String text) implements Inbound {}
    record WsClosed(int code, String reason) implements Inbound {}
    record WsError(Throwable error) implements Inbound {}

    /** One write budget per live stream, including an in-flight write when close begins. */
    static final class Writer {
        private final CompletableFuture<Long> drainDeadline = new CompletableFuture<>();

        void beginDrain(long deadlineNanos) {
            drainDeadline.complete(deadlineNanos);
        }

        private boolean send(java.util.function.Supplier<CompletableFuture<WebSocket>> action) {
            return send(action, System.nanoTime() + TimeUnit.SECONDS.toNanos(10));
        }

        private boolean send(java.util.function.Supplier<CompletableFuture<WebSocket>> action, long limit) {
            long start = System.nanoTime();
            long timeout = Math.min(TimeUnit.SECONDS.toNanos(10), limit - start);
            if (timeout <= 0) return false;
            Long deadline = drainDeadline.getNow(null);
            if (deadline != null && deadline - start <= 0) return false;
            try {
                var sent = action.get();
                if (!sent.isDone() && deadline == null) {
                    CompletableFuture.anyOf(sent, drainDeadline).get(timeout, TimeUnit.NANOSECONDS);
                }
                long now = System.nanoTime();
                long remaining = Math.min(timeout - (now - start), drainDeadline.getNow(start + timeout) - now);
                sent.get(remaining, TimeUnit.NANOSECONDS);
                return true;
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                return false;
            } catch (Exception failed) {
                return false;
            }
        }

        boolean binary(WebSocket ws, byte[] data) {
            return send(() -> ws.sendBinary(ByteBuffer.wrap(data), true));
        }

        boolean binary(WebSocket ws, byte[] data, long replayDeadline) {
            return send(() -> ws.sendBinary(ByteBuffer.wrap(data), true), replayDeadline);
        }

        boolean text(WebSocket ws, String text) {
            return send(() -> ws.sendText(text, true));
        }
    }

    private static void closeQuietly(WebSocket ws) {
        try {
            if (!ws.isOutputClosed()) {
                ws.sendClose(WebSocket.NORMAL_CLOSURE, "").get(1, TimeUnit.SECONDS);
            }
            if (ws.isInputClosed()) return;
        } catch (Exception ignored) {
            if (ignored instanceof InterruptedException) Thread.currentThread().interrupt();
        }
        // Flushing a close frame only closes output. Do not leave a peer that
        // ignores it holding the socket and callback graph indefinitely.
        abortQuietly(ws);
    }

    private static void abortQuietly(WebSocket ws) {
        try {
            ws.abort();
        } catch (RuntimeException ignored) {
            // Best effort, including late completion of an abandoned upgrade.
        }
    }

    static WebSocket awaitWebSocketFuture(CompletableFuture<WebSocket> future, long timeoutNanos) {
        try {
            return future.get(timeoutNanos, TimeUnit.NANOSECONDS);
        } catch (InterruptedException | TimeoutException e) {
            // thenAccept also covers a successful completion racing the timeout.
            future.thenAccept(WebSocketTransport::abortQuietly);
            boolean interrupted = e instanceof InterruptedException;
            if (interrupted) Thread.currentThread().interrupt();
            throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                    interrupted ? "WebSocket connect interrupted" : "WebSocket connect timed out", e);
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof WebSocketHandshakeException whe && whe.getResponse() != null) {
                int status = whe.getResponse().statusCode();
                throw SpanException.fromHttp(status, "WebSocket handshake failed with HTTP " + status);
            }
            throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                    "WebSocket connect failed: " + (cause != null ? cause.getMessage() : e.getMessage()),
                    cause != null ? cause : e);
        }
    }

    static String buildWsAttachUrl(String wsUrl, String token, int res, long ack, Long imageBase, long elapsedMs) {
        if (wsUrl == null || (!wsUrl.startsWith("ws://") && !wsUrl.startsWith("wss://"))) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                    "invalid ws_url: expected ws:// or wss://");
        }
        // A fragment may otherwise be swallowed when stripping a stale token.
        if (wsUrl.indexOf('#') >= 0) throw new IllegalArgumentException("invalid ws_url");
        int start = wsUrl.indexOf('?');
        StringBuilder url = new StringBuilder(start < 0 ? wsUrl : wsUrl.substring(0, start)).append('?');
        if (start >= 0) {
            for (String part : wsUrl.substring(start + 1).split("&")) {
                if (part.isEmpty()) continue;
                int equals = part.indexOf('=');
                String key;
                try {
                    key = URLDecoder.decode(equals < 0 ? part : part.substring(0, equals), StandardCharsets.UTF_8);
                } catch (IllegalArgumentException invalid) {
                    throw new IllegalArgumentException("invalid ws_url");
                }
                switch (key) {
                    case "res", "token", "ack", "image_base", "image_elapsed_ms" -> { }
                    default -> url.append(part).append('&');
                }
            }
        }
        url.append("token=").append(URLEncoder.encode(token != null ? token : "", StandardCharsets.UTF_8)
                .replace("+", "%20")).append("&ack=").append(ack).append("&res=").append(res);
        // An image stream always names its base, 0 included: the gateway then knows the images
        // that follow may be ones it already received.
        if (imageBase != null) {
            url.append("&image_base=").append(imageBase).append("&image_elapsed_ms=").append(elapsedMs);
        }
        return url.toString();
    }

    record Attachment(WebSocket socket, long ack, StreamListener listener, InputWindow window) implements AutoCloseable {
        Attachment(WebSocket socket, long ack, StreamListener listener) {
            this(socket, ack, listener, null);
        }

        // A failed transport must not spend the reconnect budget flushing a close frame.
        void discard() {
            listener.dispose();
            abortQuietly(socket);
        }

        @Override
        public void close() {
            listener.dispose();
            closeQuietly(socket);
        }
    }

    // Stage subsequent events until the worker has accepted the socket. An ack and
    // the first result may both arrive before the upgrade future completes.
    static Attachment connectAndAwaitAck(HttpClient http, String url, long deadline, boolean resume) {
        return connectAndAwaitAck(http, url, deadline, resume, null);
    }

    static Attachment connectAndAwaitAck(HttpClient http, String url, long deadline, boolean resume, String encoding) {
        StreamListener listener = new StreamListener(encoding != null);
        long now = System.nanoTime();
        long budget = Math.min(SpanClient.WS_CONNECT_TIMEOUT.toNanos(), deadline - now);
        if (budget <= 0) throw new SpanException(SpanException.ErrorCode.TRANSPORT, "attach timeout");
        long attachDeadline = now + budget;
        CompletableFuture<WebSocket> future;
        try {
            future = http.newWebSocketBuilder()
                    .connectTimeout(Duration.ofNanos(budget))
                    .buildAsync(URI.create(url), listener);
        } catch (IllegalArgumentException invalid) {
            // URI exceptions include the entire signed URL, even in the cause.
            throw new IllegalArgumentException("invalid ws_url");
        }
        WebSocket ws = null;
        boolean accepted = false;
        try {
            ws = awaitWebSocketFuture(future, attachDeadline - System.nanoTime());
            while (true) {
                long remaining = attachDeadline - System.nanoTime();
                Inbound first = remaining <= 0 ? null : listener.poll(remaining);
                if (first == null) {
                    throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                            "timed out waiting for initial server ack");
                }
                if (first instanceof WsClosed close) {
                    throw SpanException.fromWsClose(close.code(), close.reason());
                }
                if (first instanceof WsError failure) {
                    throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                            "WebSocket error before initial ack", failure.error());
                }
                if (first instanceof WsText text) {
                    ServerMessage message = ServerMessage.parse(text.text());
                    switch (message.type()) {
                        case "ack" -> {
                            if (encoding != null && (message.requireAck() != 0 || !encoding.equals(message.fields().get("encoding"))
                                    || !Long.valueOf(0).equals(Json.asLong(message.fields().get("input_next"))))) {
                                throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                                        "gateway did not accept " + encoding);
                            }
                            Attachment attachment = new Attachment(ws, message.requireAck(), listener,
                                    encoding == null ? null : InputWindow.negotiate(message.fields()));
                            accepted = true;
                            return attachment;
                        }
                        case "ended" -> {
                            if (resume) return null;
                            throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                                    "stream ended before initial ack");
                        }
                        case "result" -> throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                                "unexpected message before initial ack: " + message.type());
                        default -> { /* Ignore extensions during attach. */ }
                    }
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                    "interrupted waiting for initial server ack", e);
        } finally {
            if (!accepted) {
                listener.dispose();
                if (ws != null) abortQuietly(ws);
            }
        }
    }

    static final class StreamListener implements WebSocket.Listener, LoopEvent {
        // Listener callbacks update read activity even when the delivery queue is busy.
        private volatile long lastRead = System.nanoTime();
        private long lastPing = lastRead;

        boolean heartbeat(WebSocket socket, long now, Writer writer) {
            if (now - lastRead >= TimeUnit.SECONDS.toNanos(30)) return false;
            if (now - lastPing < TimeUnit.SECONDS.toNanos(15)) return true;
            lastPing = now;
            return writer.send(() -> socket.sendPing(ByteBuffer.allocate(0)));
        }

        // The compressed relay consumes messages directly. Limit read-ahead to one
        // complete message while its caller processes the current result.
        private final boolean pull;
        private volatile WebSocket source;

        StreamListener() { this(false); }

        private StreamListener(boolean pull) { this.pull = pull; }

        private StringBuilder textBuf = new StringBuilder();
        private volatile boolean disposed;
        // Each attachment owns its input. One wake-up in the command queue is
        // enough regardless of how many messages are waiting for this socket.
        private final LinkedBlockingQueue<Inbound> inbox = new LinkedBlockingQueue<>();
        private BlockingQueue<LoopEvent> target;

        synchronized void dispose() {
            disposed = true;
            source = null;
            target = null;
            inbox.clear();
            textBuf = null;
        }

        synchronized void bindTarget(BlockingQueue<LoopEvent> target) {
            if (disposed) return;
            this.target = target;
            if (!inbox.isEmpty()) target.offer(this);
        }

        private synchronized void emit(Inbound event) {
            if (disposed) return;
            boolean wake = inbox.isEmpty();
            inbox.offer(event);
            if (wake && target != null) target.offer(this);
        }

        synchronized Inbound next() {
            Inbound event = inbox.poll();
            if (!inbox.isEmpty()) target.offer(this);
            return event;
        }

        // A failed write may race the last result and close callback. At the deadline
        // consume a finite snapshot so a busy peer cannot extend the wait.
        void drainAfterFailure(long deadline, Predicate<Inbound> dispatch) throws InterruptedException {
            while (true) {
                long remaining = deadline - System.nanoTime();
                if (remaining <= 0) break;
                Inbound event = poll(remaining);
                if (event == null) break;
                if (!dispatch.test(event)) return;
            }
            var pending = new ArrayList<Inbound>();
            inbox.drainTo(pending);
            for (Inbound event : pending) {
                if (!dispatch.test(event)) return;
            }
        }

        Inbound poll(long timeoutNanos) throws InterruptedException {
            Inbound message = inbox.poll(timeoutNanos, TimeUnit.NANOSECONDS);
            WebSocket socket = source;
            if (socket != null && message instanceof WsText) requestNext(socket);
            return message;
        }

        @Override
        public void onOpen(WebSocket webSocket) {
            requestNext(webSocket);
        }

        @Override
        public CompletionStage<?> onText(WebSocket webSocket, CharSequence data, boolean last) {
            synchronized (this) {
                if (disposed) return null;
                if (pull && data.length() > Watch.LIMIT - textBuf.length()) {
                    emit(new WsError(new IllegalArgumentException("oversized relay message")));
                    webSocket.abort();
                    return null;
                }
                textBuf.append(data);
                if (last) {
                    if (pull) source = webSocket;
                    emit(new WsText(textBuf.toString()));
                    textBuf.setLength(0);
                    if (pull) return null;
                }
            }
            requestNext(webSocket);
            return null;
        }

        private void requestNext(WebSocket socket) {
            lastRead = System.nanoTime();
            if (!disposed) socket.request(1);
        }

        @Override
        public CompletionStage<?> onBinary(WebSocket webSocket, ByteBuffer data, boolean last) {
            requestNext(webSocket);
            return null;
        }

        @Override
        public CompletionStage<?> onPing(WebSocket webSocket, ByteBuffer message) {
            requestNext(webSocket);
            return null;
        }

        @Override
        public CompletionStage<?> onPong(WebSocket webSocket, ByteBuffer message) {
            requestNext(webSocket);
            return null;
        }

        @Override
        public CompletionStage<?> onClose(WebSocket webSocket, int statusCode, String reason) {
            emit(new WsClosed(statusCode, reason));
            return null;
        }

        @Override
        public void onError(WebSocket webSocket, Throwable error) {
            emit(new WsError(error));
        }
    }
}
