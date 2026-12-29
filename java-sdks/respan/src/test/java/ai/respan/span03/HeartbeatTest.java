package ai.respan.span03;

import java.lang.reflect.Proxy;
import java.net.http.WebSocket;
import java.nio.ByteBuffer;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class HeartbeatTest {
    @Test
    void invalidHttpArgumentsDoNotDiscloseCredentials() {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"));
        for (var client : new SpanClient[] {
                new SpanClient("test", "https://marker-base@bad host"),
                new SpanClient("marker-key\ninvalid", "http://127.0.0.1:1")
        }) {
            try (client) {
                Throwable error = assertThrows(IllegalArgumentException.class, () -> client.createStream(config));
                for (; error != null; error = error.getCause()) {
                    assertFalse(error.toString().contains("marker-"));
                }
            }
        }
    }

    @Test
    void imageReattachPreservesRawRoutingParameters() {
        String url = "wss://example.invalid/ws?tag=%2f&ack&to%6Ben=old&tag=x+y&image_base=7&image_elapsed%5fms=50";
        assertEquals("wss://example.invalid/ws?tag=%2f&tag=x+y&token=a%2Bb%20%26&ack=4&res=854&image_base=5&image_elapsed_ms=100",
                WebSocketTransport.buildWsAttachUrl(url, "a+b &", 854, 4, 5L, 100));
    }

    @Test
    void imageReattachNamesBaseZeroAndOmitsItWithoutImages() {
        assertEquals("wss://example.invalid/ws?token=t&ack=2&res=854&image_base=0&image_elapsed_ms=9",
                WebSocketTransport.buildWsAttachUrl("wss://example.invalid/ws", "t", 854, 2, 0L, 9));
        assertEquals("wss://example.invalid/ws?token=t&ack=2&res=854",
                WebSocketTransport.buildWsAttachUrl("wss://example.invalid/ws", "t", 854, 2, null, 9));
    }

    @Test
    void urlErrorsOmitCredentials() {
        var base = assertThrows(SpanException.class, () -> new SpanClient("", "bad://marker-base"));
        var scheme = assertThrows(SpanException.class, () ->
                WebSocketTransport.buildWsAttachUrl("https://example.invalid/?token=marker-query", "marker-token", 854, 0, null, 0));
        var syntax = assertThrows(IllegalArgumentException.class, () ->
                WebSocketTransport.connectAndAwaitAck(java.net.http.HttpClient.newHttpClient(),
                        "ws://[bad?token=marker-token", System.nanoTime() + TimeUnit.SECONDS.toNanos(1), false));
        for (String query : new String[]{"token=old#marker-fragment", "marker-%zz=bad"}) {
            var invalid = assertThrows(IllegalArgumentException.class, () -> WebSocketTransport.buildWsAttachUrl(
                    "wss://example.invalid/ws?" + query, "marker-token", 854, 0, null, 0));
            assertFalse(invalid.toString().contains("marker-"));
            assertNull(invalid.getCause());
        }
        for (Throwable error : new Throwable[]{base, scheme, syntax}) {
            for (Throwable cause = error; cause != null; cause = cause.getCause()) {
                assertFalse(cause.toString().contains("marker-"));
            }
        }
    }

    @Test
    void closingShortensAnInFlightWriteAndRejectsLaterWrites() throws Exception {
        var writer = new WebSocketTransport.Writer();
        var started = new CompletableFuture<Void>();
        var writes = new AtomicInteger();
        WebSocket ws = (WebSocket) Proxy.newProxyInstance(getClass().getClassLoader(),
                new Class<?>[] { WebSocket.class }, (socket, method, args) -> {
                    writes.incrementAndGet();
                    started.complete(null);
                    return new CompletableFuture<WebSocket>();
                });
        var sent = CompletableFuture.supplyAsync(() -> writer.text(ws, "test"));
        started.get(2, TimeUnit.SECONDS);
        writer.beginDrain(System.nanoTime());
        assertFalse(sent.get(2, TimeUnit.SECONDS));
        assertFalse(writer.text(ws, "end"));
        assertEquals(1, writes.get());
    }

    @Test
    void replayWriteRespectsHoldDeadline() {
        var writer = new WebSocketTransport.Writer();
        var writes = new AtomicInteger();
        WebSocket ws = (WebSocket) Proxy.newProxyInstance(getClass().getClassLoader(),
                new Class<?>[] { WebSocket.class }, (socket, method, args) -> {
                    writes.incrementAndGet();
                    return new CompletableFuture<WebSocket>();
                });
        assertTimeoutPreemptively(java.time.Duration.ofSeconds(2), () -> {
            assertFalse(writer.binary(ws, new byte[1], System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(50)));
            assertFalse(writer.binary(ws, new byte[1], System.nanoTime()));
        });
        assertEquals(1, writes.get());
    }

    @Test
    void retiringSocketStopsInputEvenWhenPeerIgnoresClose() {
        var requests = new AtomicInteger();
        var aborts = new AtomicInteger();
        var listener = new WebSocketTransport.StreamListener();
        WebSocket ws = (WebSocket) Proxy.newProxyInstance(getClass().getClassLoader(),
                new Class<?>[] { WebSocket.class }, (socket, method, args) -> switch (method.getName()) {
                    case "isInputClosed", "isOutputClosed" -> false;
                    case "sendClose" -> CompletableFuture.completedFuture(socket);
                    case "abort" -> aborts.incrementAndGet();
                    case "request" -> requests.incrementAndGet();
                    default -> null;
                });
        var events = new java.util.concurrent.LinkedBlockingQueue<WebSocketTransport.LoopEvent>();
        listener.bindTarget(events);
        listener.onText(ws, "pending", true);
        listener.onText(ws, "partial", false);
        new WebSocketTransport.Attachment(ws, 0, listener).close();
        events.clear();
        listener.onText(ws, "late", true);
        listener.onClose(ws, 1000, "late");
        listener.onError(ws, new IllegalStateException("late"));
        assertAll(
                () -> assertEquals(1, aborts.get()),
                () -> assertEquals(2, requests.get()),
                () -> assertNull(listener.next()),
                () -> assertTrue(events.isEmpty()));
    }

    @Test
    void expiredWriteKeepsBothBufferedResultAndClose() throws InterruptedException {
        var listener = new WebSocketTransport.StreamListener();
        WebSocket ws = (WebSocket) Proxy.newProxyInstance(getClass().getClassLoader(),
                new Class<?>[] { WebSocket.class }, (socket, method, args) -> null);
        listener.onText(ws, "result", true);
        listener.onClose(ws, 4402, "empty");
        var received = new java.util.ArrayList<WebSocketTransport.Inbound>();
        listener.drainAfterFailure(System.nanoTime(), received::add);
        assertEquals(java.util.List.of(new WebSocketTransport.WsText("result"),
                new WebSocketTransport.WsClosed(4402, "empty")), received);
    }

    @Test
    void terminalMessageStopsDrainBeforeALaterClose() throws InterruptedException {
        WebSocket ws = (WebSocket) Proxy.newProxyInstance(getClass().getClassLoader(),
                new Class<?>[] { WebSocket.class }, (socket, method, args) -> null);
        var ended = new WebSocketTransport.WsText("{\"type\":\"ended\"}");
        for (long budget : new long[] {0, TimeUnit.SECONDS.toNanos(1)}) {
            var listener = new WebSocketTransport.StreamListener();
            listener.onText(ws, ended.text(), true);
            listener.onClose(ws, 1000, "normal");
            var received = new java.util.ArrayList<WebSocketTransport.Inbound>();
            listener.drainAfterFailure(System.nanoTime() + budget, event -> {
                received.add(event);
                return false;
            });
            assertEquals(java.util.List.of(ended), received);
        }
    }

    @Test
    void silentSocketsExpireAndPongsRefreshTheDeadline() {
        var writer = new WebSocketTransport.Writer();
        var pings = new AtomicInteger();
        WebSocket ws = (WebSocket) Proxy.newProxyInstance(getClass().getClassLoader(),
                new Class<?>[] { WebSocket.class }, (socket, method, args) -> {
                    if (method.getName().equals("sendPing")) {
                        pings.incrementAndGet();
                        return CompletableFuture.completedFuture(socket);
                    }
                    return null;
                });
        var listener = new WebSocketTransport.StreamListener();
        long start = System.nanoTime();
        assertTrue(listener.heartbeat(ws, start, writer));
        assertTrue(listener.heartbeat(ws, start + TimeUnit.SECONDS.toNanos(16), writer));
        assertEquals(1, pings.get());
        assertFalse(listener.heartbeat(ws, start + TimeUnit.SECONDS.toNanos(31), writer));
        listener.onPong(ws, ByteBuffer.allocate(0));
        assertTrue(listener.heartbeat(ws, System.nanoTime(), writer));
    }
}
