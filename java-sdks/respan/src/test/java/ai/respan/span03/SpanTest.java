package ai.respan.span03;

import com.sun.net.httpserver.HttpServer;
import ai.respan.span03.Protocol.Question;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.http.HttpClient;
import java.net.http.WebSocket;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for JSON edge cases, strict protocol answer validation,
 * and ReplayBuffer oversized-GOP eviction.
 */
@Timeout(value = 30, unit = TimeUnit.SECONDS)
class SpanTest {

    @Test
    void watchAssignsIdsWithoutChangingQuestions() {
        var points = Question.points("Where?");
        var config = Protocol.StreamConfig.of(points, Question.boxes("q1", "Cars"),
                Question.points("Hands", true), Question.boxes("People", true),
                Question.moment("q3", "Arrival"), points);
        config.validate();
        assertNull(points.id());
        assertEquals(List.of("q2", "q1", "q4", "q5", "q3", "q6"),
                config.questions().stream().map(Question::id).toList());
        var wire = Protocol.StreamConfig.fromJson(config.toJson());
        assertEquals(List.of(false, false, true, true, false, false),
                wire.questions().stream().map(Question::heatmap).toList());
        assertEquals("q1", Protocol.StreamConfig.of(points).questions().get(0).id());
    }

    @Test
    void watchRejectsInvalidShorthandAndMissingWireIds() {
        try (var client = new SpanClient("test-key", "http://localhost")) {
            var duplicate = Question.count("people", "How many?");
            for (var invalid : List.of(List.<Question>of(), List.of(duplicate, duplicate),
                    List.of(Question.yesNo(" ")), List.of(Question.choice("Which?", List.of("one"))),
                    List.of(Question.choice("Which?", List.of("one", "one"))),
                    List.of(Question.choice("Which?", List.of("one", " "))))) {
                var error = assertThrows(SpanException.class, () ->
                        client.watch("absent.mp4", invalid, row -> true));
                assertEquals(SpanException.ErrorCode.INVALID_CONFIG, error.code());
            }
            assertThrows(SpanException.class, () -> client.watch("absent.mp4", " ", row -> true));
            var missingId = Protocol.StreamConfig.fromJson("""
                    {"questions":[{"text":"Here?","type":"yes_no"}]}
                    """);
            assertThrows(SpanException.class, missingId::validate);
        }
    }

    @Test
    void reconnectKeepsDeadlineAcrossImmediateReattachWithoutProgress() {
        for (long seconds : new long[]{0, 60, Long.MAX_VALUE}) {
            var window = new ReconnectWindow(seconds);
            var replay = new ReplayBuffer();
            long before = System.nanoTime();
            long deadline = window.begin(replay);
            assertTrue(deadline - System.nanoTime() > 0);
            if (seconds == 0) assertTrue(deadline - before >= TimeUnit.SECONDS.toNanos(1));
            window.attached(0);
            assertEquals(deadline, window.begin(replay));
        }
    }

    @Test
    void baseUrlPrecedence() throws Exception {
        // ProcessBuilder provides a real environment without mutating the test runner.
        ProcessBuilder probe = new ProcessBuilder(
                Path.of(System.getProperty("java.home"), "bin", "java").toString(),
                "-cp", System.getProperty("java.class.path"), GatewayProbe.class.getName());
        probe.environment().put("SPAN03_BASE_URL", "https://legacy.example");
        probe.environment().remove("RESPAN_GATEWAY_URL");
        checkGateway(probe, "https://gateway.respan.ai");
        probe.environment().put("RESPAN_GATEWAY_URL", "  ");
        checkGateway(probe, "https://gateway.respan.ai");
        probe.environment().put("RESPAN_GATEWAY_URL", " https://proxy.example/base/// ");
        checkGateway(probe, "https://proxy.example/base");
    }

    private static void checkGateway(ProcessBuilder probe, String expected) throws Exception {
        Process process = probe.redirectError(ProcessBuilder.Redirect.INHERIT).start();
        String output = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        assertEquals(0, process.waitFor());
        assertEquals(expected + "|" + expected + "|https://custom.example", output);
    }

    static class GatewayProbe {
        public static void main(String[] args) {
            try (var implicit = new SpanClient("test-key");
                 var blank = new SpanClient("test-key", " ");
                 var explicit = new SpanClient("test-key", " https://custom.example/ ")) {
                System.out.print(implicit.baseUrl() + "|" + blank.baseUrl() + "|" + explicit.baseUrl());
            }
        }
    }

    @Test
    void jsonRoundTripAndStrictEdgeCasesJv3() {
        String complex = "{\"str\":\"hello\\n\\\"world\\\"\\t\\u0041\\\\\",\"num\":42,\"neg\":-3.14e-2,\"arr\":[true,false,null,1,2.5],\"obj\":{\"k\":\"v\"}}";
        Map<String, Object> parsed = Json.parseObject(complex);
        assertEquals("hello\n\"world\"\tA\\", parsed.get("str"));
        assertEquals(42L, parsed.get("num"));
        assertEquals(-0.0314, ((Number) parsed.get("neg")).doubleValue(), 1e-12);
        String reEncoded = Json.stringify(parsed);
        assertTrue(TestSupport.sameJson(parsed, Json.parseObject(reEncoded)));

        // Valid surrogate pair (U+1F600 grinning face) must be accepted.
        assertEquals("\uD83D\uDE00", Json.parse("\"\\uD83D\\uDE00\""));

        // Basic malformed JSON inputs.
        String[] badInputs = {
                "", "{", "[1,]", "{\"a\":1,}", "01", "\"unterminated", "true false", "nul",
                // non-ASCII hex digit (Arabic-Indic digit zero U+0660) in unicode escape
                "\"\\u\u0660041\"",
                // lone high surrogate
                "\"\\uD800\"",
                "\"\\uD800a\"",
                "\"\\uD800\\u0041\"",
                // lone low surrogate
                "\"\\uDC00\"",
                "\"a\\uDFFF\"",
                // raw unescaped lone surrogates
                "\"\uD800\"",
                "\"\uDC00\""
        };
        for (String bad : badInputs) {
            assertThrows(SpanException.class, () -> Json.parse(bad),
                    "expected Json.parse to reject: " + bad);
        }

        // asInt must reject 32-bit overflow and fractional numbers.
        assertEquals(42, Json.asInt(42L));
        assertEquals(Integer.MAX_VALUE, Json.asInt((long) Integer.MAX_VALUE));
        assertEquals(Integer.MIN_VALUE, Json.asInt((long) Integer.MIN_VALUE));
        assertNull(Json.asInt((long) Integer.MAX_VALUE + 1L), "asInt must reject positive overflow");
        assertNull(Json.asInt((long) Integer.MIN_VALUE - 1L), "asInt must reject negative overflow");
        assertNull(Json.asInt(1.5), "asInt must reject fractional double");

        // asLong must reject fractional values and out-of-range doubles.
        assertEquals(100L, Json.asLong(100L));
        assertEquals(100L, Json.asLong(100.0));
        assertNull(Json.asLong(1.5), "asLong must reject fractional double");
        assertNull(Json.asLong(-0.25), "asLong must reject negative fractional double");
        assertNull(Json.asLong(1e30), "asLong must reject out-of-range double");
    }

    @Test
    void protocolStrictlyRejectsWronglyTypedAnswersJv1() {
        // Stringified count "3" must NOT be coerced to 0.0.
        SpanException e1 = assertThrows(SpanException.class, () ->
                Protocol.Answer.fromMap(Json.parseObject(
                        "{\"question\":\"people\",\"value\":{\"count\":\"3\"},\"confidence\":0.9}")));
        assertEquals(SpanException.ErrorCode.PROTOCOL, e1.code());

        // Non-boolean yes_no must NOT be coerced to false.
        SpanException e2 = assertThrows(SpanException.class, () ->
                Protocol.Answer.fromMap(Json.parseObject(
                        "{\"question\":\"door\",\"value\":{\"yes_no\":\"yes\"},\"confidence\":0.9}")));
        assertEquals(SpanException.ErrorCode.PROTOCOL, e2.code());

        // String confidence must NOT be coerced to 0.0.
        SpanException e3 = assertThrows(SpanException.class, () ->
                Protocol.Answer.fromMap(Json.parseObject(
                        "{\"question\":\"door\",\"value\":{\"yes_no\":true},\"confidence\":\"high\"}")));
        assertEquals(SpanException.ErrorCode.PROTOCOL, e3.code());

        // Non-boolean moment must be rejected.
        SpanException e4 = assertThrows(SpanException.class, () ->
                Protocol.Answer.fromMap(Json.parseObject(
                        "{\"question\":\"fall\",\"value\":{\"moment\":1},\"confidence\":0.9}")));
        assertEquals(SpanException.ErrorCode.PROTOCOL, e4.code());

        // Non-string choice must be rejected.
        SpanException e5 = assertThrows(SpanException.class, () ->
                Protocol.Answer.fromMap(Json.parseObject(
                        "{\"question\":\"light\",\"value\":{\"choice\":42},\"confidence\":0.9}")));
        assertEquals(SpanException.ErrorCode.PROTOCOL, e5.code());

        // Null value must be rejected.
        SpanException e6 = assertThrows(SpanException.class, () ->
                Protocol.Answer.fromMap(Json.parseObject(
                        "{\"question\":\"q\",\"value\":null,\"confidence\":0.9}")));
        assertEquals(SpanException.ErrorCode.PROTOCOL, e6.code());
    }

    @Test
    void replayBufferOversizedGopNeverLeavesDeltaAtHeadP7() {
        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{0x11});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{0x22});

        ReplayBuffer buf = new ReplayBuffer(1024 * 1024, 3);
        assertEquals(0L, buf.push(kf));
        assertEquals(1L, buf.push(delta));
        assertEquals(2L, buf.push(delta));
        assertEquals(List.of(0L, 1L, 2L), buf.bufferedSeqs());

        // Pushing delta seq=3 makes the single GOP exceed max_frames=3 with no later keyframe.
        // Buffer MUST NOT evict keyframe 0 and leave delta 1 at head.
        assertEquals(3L, buf.push(delta));
        List<ReplayBuffer.BufferedFrame> afterOverflow = buf.framesFrom(0L);
        assertTrue(afterOverflow.isEmpty() || afterOverflow.get(0).isKeyframe(),
                "replay buffer head must never be a delta frame after GOP overflow");
        assertTrue(buf.isEmpty(), "oversized single GOP should be cleared to stay within cap");

        // Subsequent delta before next keyframe still gets monotonic seq and does not put a delta at head.
        assertEquals(4L, buf.push(delta));
        assertTrue(buf.isEmpty());

        // Next keyframe cleanly starts a new decodable GOP.
        assertEquals(5L, buf.push(kf));
        assertEquals(6L, buf.push(delta));
        List<ReplayBuffer.BufferedFrame> recovered = buf.framesFrom(0L);
        assertEquals(2, recovered.size());
        assertTrue(recovered.get(0).isKeyframe());
        assertEquals(5L, recovered.get(0).seq());
        assertEquals(6L, recovered.get(1).seq());
    }

    @Test
    void replayBufferCaughtUpAckAndOversizedLoneKeyframe() {
        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{0x11});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{0x22});

        // Caught-up server ack empties buffer without setting awaitingKeyframeAfterEviction:
        // subsequent delta is still buffered normally.
        ReplayBuffer buf = new ReplayBuffer(1024 * 1024, 10);
        assertEquals(0L, buf.push(kf));
        assertEquals(1L, buf.push(delta));
        buf.applyServerAck(2L);
        assertTrue(buf.isEmpty());
        assertEquals(2L, buf.push(delta));
        assertEquals(List.of(2L), buf.bufferedSeqs());

        // Oversized lone keyframe exceeding maxBytes (min clamp is 64 KiB) is evicted immediately.
        ReplayBuffer smallBuf = new ReplayBuffer(64 * 1024, 10);
        byte[] oversizedKf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[70 * 1024]);
        assertEquals(0L, smallBuf.push(oversizedKf));
        assertTrue(smallBuf.isEmpty(), "oversized lone keyframe exceeding maxBytes must be evicted");
        assertEquals(0, smallBuf.totalBytes());

        // Delta following oversized-keyframe eviction is skipped until next keyframe.
        assertEquals(1L, smallBuf.push(delta));
        assertTrue(smallBuf.isEmpty());

        // Normal-sized keyframe recovers cleanly.
        assertEquals(2L, smallBuf.push(kf));
        assertEquals(List.of(2L), smallBuf.bufferedSeqs());
        assertTrue(smallBuf.totalBytes() <= 64 * 1024);
    }

    @Test
    void createStreamAttachesIdempotencyKeyAndOnlyRetries429And503N3() throws Exception {
        Protocol.StreamConfig cfg = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640);

        List<String> seenKeys = Collections.synchronizedList(new ArrayList<>());
        AtomicInteger attempts = new AtomicInteger();
        int[] statuses = {429, 503, 200};

        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/v1/streams", ex -> {
            int idx = attempts.getAndIncrement();
            String idemKey = ex.getRequestHeaders().getFirst("Idempotency-Key");
            if (idemKey != null) {
                seenKeys.add(idemKey);
            }
            int code = idx < statuses.length ? statuses[idx] : 200;
            byte[] body;
            if (code == 200) {
                body = ("{\"id\":\"str_n3\",\"ws_url\":\"ws://127.0.0.1:" + server.getAddress().getPort()
                        + "/ws\",\"token\":\"tok\",\"hold_seconds\":5}").getBytes(StandardCharsets.UTF_8);
            } else {
                ex.getResponseHeaders().add("Retry-After", "0");
                body = "{\"error\":\"rate_limited\",\"message\":\"retry\"}".getBytes(StandardCharsets.UTF_8);
            }
            ex.sendResponseHeaders(code, body.length);
            try (OutputStream os = ex.getResponseBody()) {
                os.write(body);
            }
        });
        server.start();
        try (SpanClient client = new SpanClient("test-key", "http://127.0.0.1:" + server.getAddress().getPort())) {
            Protocol.CreateStreamResponse resp = client.createStream(cfg);
            assertEquals("str_n3", resp.id());
            assertEquals(3, attempts.get(), "429 and 503 should be retried until 200");
            assertEquals(3, seenKeys.size(), "Idempotency-Key must be sent on every attempt");
            assertDoesNotThrow(() -> UUID.fromString(seenKeys.get(0)), "Idempotency-Key must be a valid UUID");
            assertEquals(seenKeys.get(0), seenKeys.get(1), "Idempotency-Key must stay identical across retries");
            assertEquals(seenKeys.get(0), seenKeys.get(2), "Idempotency-Key must stay identical across retries");
        } finally {
            server.stop(0);
        }

        // 500, 502, 504 must NEVER be retried on POST /v1/streams.
        for (int fatalStatus : new int[]{500, 502, 504}) {
            AtomicInteger count = new AtomicInteger();
            HttpServer errServer = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
            errServer.createContext("/v1/streams", ex -> {
                count.incrementAndGet();
                byte[] body = "{\"error\":\"internal_error\",\"message\":\"boom\"}".getBytes(StandardCharsets.UTF_8);
                ex.sendResponseHeaders(fatalStatus, body.length);
                try (OutputStream os = ex.getResponseBody()) {
                    os.write(body);
                }
            });
            errServer.start();
            try (SpanClient client = new SpanClient("test-key",
                    "http://127.0.0.1:" + errServer.getAddress().getPort())) {
                SpanException err = assertThrows(SpanException.class, () -> client.createStream(cfg));
                assertEquals(SpanException.ErrorCode.SERVER_ERROR, err.code());
                assertEquals(fatalStatus, err.httpStatus());
                assertEquals(1, count.get(), "POST /v1/streams must never retry HTTP " + fatalStatus);
            } finally {
                errServer.stop(0);
            }
        }

        // Transport errors (abrupt socket close) must NEVER be retried on POST /v1/streams.
        AtomicInteger tcpCount = new AtomicInteger();
        try (ServerSocket ss = new ServerSocket(0)) {
            Thread acceptor = new Thread(() -> {
                while (!ss.isClosed()) {
                    try {
                        Socket s = ss.accept();
                        tcpCount.incrementAndGet();
                        // Close immediately without writing a response to trigger IOException.
                        s.close();
                    } catch (IOException ignored) {
                        break;
                    }
                }
            }, "test-tcp-drop");
            acceptor.setDaemon(true);
            acceptor.start();
            try (SpanClient client = new SpanClient("test-key",
                    "http://127.0.0.1:" + ss.getLocalPort())) {
                SpanException err = assertThrows(SpanException.class, () -> client.createStream(cfg));
                assertEquals(SpanException.ErrorCode.TRANSPORT, err.code());
                assertEquals(1, tcpCount.get(), "POST /v1/streams must never retry transport errors");
            }
        }
    }

    @Test
    void deleteStreamBestEffortDoesNotRetryAndUsesShortTimeoutN12() throws Exception {
        assertTrue(SpanClient.CLOSE_DELETE_TIMEOUT.toSeconds() <= 5L,
                "CLOSE_DELETE_TIMEOUT must be <= 5s");

        AtomicInteger deleteCount = new AtomicInteger();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/v1/streams/", ex -> {
            deleteCount.incrementAndGet();
            byte[] body = "{\"error\":\"internal_error\"}".getBytes(StandardCharsets.UTF_8);
            ex.sendResponseHeaders(500, body.length);
            try (OutputStream os = ex.getResponseBody()) {
                os.write(body);
            }
        });
        server.start();
        try (SpanClient client = new SpanClient("test-key",
                "http://127.0.0.1:" + server.getAddress().getPort())) {
            client.deleteStreamBestEffort("str_fast_close");
            assertEquals(1, deleteCount.get(), "best-effort DELETE on close must never retry");
        } finally {
            server.stop(0);
        }
    }

    @Test
    void stalledHandshakeCompletionCannotExtendTheHoldDeadline() throws Exception {
        // A busy HttpClient executor may not complete the upgrade future on time.
        var http = HttpClient.newBuilder().executor(task -> {}).build();
        try (var server = new ServerSocket(0, 1, java.net.InetAddress.getByName("127.0.0.1"))) {
            String url = "ws://127.0.0.1:" + server.getLocalPort() + "/";
            long start = System.nanoTime();
            long deadline = start + TimeUnit.MILLISECONDS.toNanos(150);
            var err = assertThrows(SpanException.class,
                    () -> WebSocketTransport.connectAndAwaitAck(http, url, deadline, true));
            assertEquals(SpanException.ErrorCode.TRANSPORT, err.code());
            long elapsed = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start);
            assertTrue(elapsed < 1500, "150 ms budget stretched to " + elapsed + " ms");
        }
    }

    @Test
    void awaitWebSocketFutureAbortsLateSocketAfterTimeout() {
        CompletableFuture<WebSocket> future = new CompletableFuture<>();
        SpanException err = assertThrows(SpanException.class,
                () -> WebSocketTransport.awaitWebSocketFuture(future, TimeUnit.MILLISECONDS.toNanos(25)));
        assertEquals(SpanException.ErrorCode.TRANSPORT, err.code());

        StubWebSocket lateSocket = new StubWebSocket();
        future.complete(lateSocket);
        assertTrue(lateSocket.aborted.get(), "abandoned upgrade must release its socket");
    }

    @Test
    void idleStreamSecondDropAfterHoldSecondsReconnectsCleanlyN4() throws Exception {
        AtomicInteger attachCount = new AtomicInteger();
        CountDownLatch thirdAttach = new CountDownLatch(1);
        try (MiniWsServer srv = new MiniWsServer(1, (attachIdx, in, out) -> {
            attachCount.incrementAndGet();
            MiniWsServer.sendWsText(out, "{\"type\":\"ack\",\"seq\":0}");
            if (attachIdx == 1) {
                // First drop quickly while stream is completely idle.
                Thread.sleep(50);
                MiniWsServer.sendWsClose(out, 1011, "drop1");
            } else if (attachIdx == 2) {
                // Stay healthy and idle for >= hold_seconds (1s), then drop a second time.
                Thread.sleep(1_150);
                MiniWsServer.sendWsClose(out, 1011, "drop2");
            } else {
                thirdAttach.countDown();
                MiniWsServer.serveEchoResults(in, out);
            }
        })) {
            Protocol.StreamConfig cfg = Protocol.StreamConfig.of(
                    Protocol.Question.yesNo("door", "is the door open?")
            ).withRes(640);
            try (SpanClient client = new SpanClient("test-key", srv.baseUrl());
                 SpanStream stream = client.connect(cfg)) {
                assertTrue(thirdAttach.await(8, TimeUnit.SECONDS),
                        "idle stream should survive second drop after hold_seconds and reach 3rd attach");

                stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
                Optional<Protocol.FrameResult> r0 = stream.receiveResult(5_000);
                assertTrue(r0.isPresent() && r0.get().seq() == 0L);
                assertEquals(SpanStream.State.OPEN, stream.state());
                assertTrue(stream.lastError().isEmpty());
                assertTrue(attachCount.get() >= 3);
            }
        }
    }

    @Test
    void unknownServerMessageTypeIsIgnoredWhileInvalidJsonStillFailsN7() throws Exception {
        try (MiniWsServer srv = new MiniWsServer(5, (attachIdx, in, out) -> {
            MiniWsServer.sendWsText(out, "{\"type\":\"ack\",\"seq\":0}");
            // Forward-compatible unknown message types must be ignored cleanly.
            MiniWsServer.sendWsText(out, "{\"type\":\"stats\",\"fps\":10,\"gpu_util\":0.42}");
            MiniWsServer.sendWsText(out, "{\"type\":\"status\",\"phase\":\"warm\"}");
            MiniWsServer.serveEchoResults(in, out);
        })) {
            Protocol.StreamConfig cfg = Protocol.StreamConfig.of(
                    Protocol.Question.yesNo("door", "is the door open?")
            ).withRes(640);
            try (SpanClient client = new SpanClient("test-key", srv.baseUrl());
                 SpanStream stream = client.connect(cfg)) {
                stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
                Optional<Protocol.FrameResult> r0 = stream.receiveResult(5_000);
                assertTrue(r0.isPresent() && r0.get().seq() == 0L,
                        "stream must remain healthy after unknown server message types");
                assertEquals(SpanStream.State.OPEN, stream.state());
                assertTrue(stream.lastError().isEmpty());
            }
        }

        // Invalid JSON must STILL fail the stream with ErrorCode.PROTOCOL.
        try (MiniWsServer srv = new MiniWsServer(5, (attachIdx, in, out) -> {
            MiniWsServer.sendWsText(out, "{\"type\":\"ack\",\"seq\":0}");
            MiniWsServer.sendWsText(out, "not-valid-json{{{");
            Thread.sleep(500);
        })) {
            Protocol.StreamConfig cfg = Protocol.StreamConfig.of(
                    Protocol.Question.yesNo("door", "is the door open?")
            ).withRes(640);
            try (SpanClient client = new SpanClient("test-key", srv.baseUrl());
                 SpanStream stream = client.connect(cfg)) {
                SpanException err = assertThrows(SpanException.class, () -> stream.receiveResult(5_000));
                assertEquals(SpanException.ErrorCode.PROTOCOL, err.code());
                assertEquals(SpanStream.State.FAILED, stream.state());
            }
        }
    }

    private static SpanStream startWithStalledSocket(SpanClient client, StubWebSocket socket,
                                                         WebSocketTransport.StreamListener listener) {
        socket.stallClose = true;
        var attachment = new WebSocketTransport.Attachment(socket, 0, listener);
        var ws = client.baseUrl().replace("http://", "ws://") + "/v1/streams/str_mini/ws";
        var created = new Protocol.CreateStreamResponse("str_mini", ws, "tok", 1);
        var questions = java.util.List.of(Protocol.Question.yesNo("door", "is it open?"));
        var engine = new FilterEngine(questions, java.util.Map.of());
        return SpanStream.start(client, java.net.http.HttpClient.newHttpClient(), created, Protocol.StreamConfig.of(questions), engine, attachment);
    }

    @Test
    void failedSocketCleanupLeavesTimeToReconnect() throws Exception {
        var socket = new StubWebSocket();
        var listener = new WebSocketTransport.StreamListener();
        listener.onClose(socket, 1011, "retry");
        try (var server = new MiniWsServer(1, (index, in, out) -> {
            MiniWsServer.sendWsText(out, "{\"type\":\"ack\",\"seq\":0}");
            MiniWsServer.serveEchoResults(in, out);
        }); var client = new SpanClient("test-key", server.baseUrl());
             var stream = startWithStalledSocket(client, socket, listener)) {
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            assertEquals(0, stream.receiveResult(3000).orElseThrow().seq());
            assertTrue(socket.aborted.get());
        }
    }

    @Test
    void endedCompletesReadersBeforeCloseFrameFlush() throws Exception {
        var socket = new StubWebSocket();
        var listener = new WebSocketTransport.StreamListener();
        listener.onText(socket, "{\"type\":\"ended\"}", true);
        try (var server = new MiniWsServer(1, (index, in, out) -> {});
             var client = new SpanClient("test-key", server.baseUrl());
             var stream = startWithStalledSocket(client, socket, listener)) {
            assertTrue(stream.receiveResult(500).isEmpty());
            assertTrue(stream.receiveEvent(500).isEmpty());
            assertEquals(SpanStream.State.CLOSED, stream.state());
        }
        assertTrue(socket.closeSent.get());
    }

    @Test
    void stalledSocketDoesNotMaskProtocolFailure() throws Exception {
        var socket = new StubWebSocket();
        var listener = new WebSocketTransport.StreamListener();
        listener.onText(socket, "{bad json", true);
        try (var server = new MiniWsServer(1, (index, in, out) -> {});
             var client = new SpanClient("test-key", server.baseUrl());
             var stream = startWithStalledSocket(client, socket, listener)) {
            var error = assertThrows(SpanException.class, () -> stream.receiveResult(500));
            assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
            assertEquals(SpanStream.State.FAILED, stream.state());
            assertTrue(socket.aborted.get());
        }
    }

    @Test
    void validatesDropMessagesOnBothSidesOfAttachAck() throws Exception {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "is the door open?"));
        String drop = "{\"type\":\"dropped\",\"reason\":\"overload\",\"count\":";
        try (var server = new MiniWsServer(60, (index, in, out) -> {
            MiniWsServer.sendWsText(out, drop + "0}");
            MiniWsServer.sendWsText(out, "{\"type\":\"ack\",\"seq\":0}");
        }); var client = new SpanClient("test-key", server.baseUrl())) {
            var error = assertThrows(SpanException.class, () -> client.connect(config));
            assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
        }
        try (var server = new MiniWsServer(60, (index, in, out) -> {
            MiniWsServer.sendWsText(out, drop.replace("overload", "early") + "1}");
            MiniWsServer.sendWsText(out, "{\"type\":\"ack\",\"seq\":0}");
            MiniWsServer.sendWsText(out, drop + Long.MAX_VALUE + "}");
            MiniWsServer.sendWsText(out, drop + "1}");
            MiniWsServer.serveEchoResults(in, out);
        }); var client = new SpanClient("test-key", server.baseUrl());
             var stream = client.connect(config)) {
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            assertTrue(stream.receiveResult(5000).isPresent());
            assertEquals(java.util.Map.of("overload", Long.MAX_VALUE), stream.droppedFrames());
        }
    }

    private static final class StubWebSocket implements WebSocket {
        boolean stallClose;
        final AtomicBoolean aborted = new AtomicBoolean(false);
        final AtomicBoolean closeSent = new AtomicBoolean(false);
        final AtomicBoolean outputClosed = new AtomicBoolean(false);

        @Override
        public CompletableFuture<WebSocket> sendText(CharSequence data, boolean last) {
            return CompletableFuture.completedFuture(this);
        }

        @Override
        public CompletableFuture<WebSocket> sendBinary(ByteBuffer data, boolean last) {
            return CompletableFuture.completedFuture(this);
        }

        @Override
        public CompletableFuture<WebSocket> sendPing(ByteBuffer message) {
            return CompletableFuture.completedFuture(this);
        }

        @Override
        public CompletableFuture<WebSocket> sendPong(ByteBuffer message) {
            return CompletableFuture.completedFuture(this);
        }

        @Override
        public CompletableFuture<WebSocket> sendClose(int statusCode, String reason) {
            closeSent.set(true);
            if (stallClose) return new CompletableFuture<>();
            outputClosed.set(true);
            return CompletableFuture.completedFuture(this);
        }

        @Override
        public void request(long n) {}

        @Override
        public String getSubprotocol() {
            return "";
        }

        @Override
        public boolean isOutputClosed() {
            return outputClosed.get();
        }

        @Override
        public boolean isInputClosed() {
            return false;
        }

        @Override
        public void abort() {
            aborted.set(true);
            outputClosed.set(true);
        }
    }

    @FunctionalInterface
    private interface WsHandler {
        void handle(int attachIndex, InputStream in, OutputStream out) throws Exception;
    }

    /**
     * Minimal pure-Java HTTP + RFC 6455 WebSocket server for targeted protocol edge-case tests.
     */
    private static final class MiniWsServer implements AutoCloseable {
        private final ServerSocket ss;
        private final int holdSeconds;
        private final WsHandler wsHandler;
        private final AtomicInteger wsAttachCount = new AtomicInteger();
        private final Thread acceptThread;

        MiniWsServer(int holdSeconds, WsHandler wsHandler) throws IOException {
            this.ss = new ServerSocket(0);
            this.holdSeconds = holdSeconds;
            this.wsHandler = wsHandler;
            this.acceptThread = new Thread(this::acceptLoop, "mini-ws-accept");
            this.acceptThread.setDaemon(true);
            this.acceptThread.start();
        }

        String baseUrl() {
            return "http://127.0.0.1:" + ss.getLocalPort();
        }

        private void acceptLoop() {
            while (!ss.isClosed()) {
                try {
                    Socket s = ss.accept();
                    Thread t = new Thread(() -> handleConnection(s), "mini-ws-conn");
                    t.setDaemon(true);
                    t.start();
                } catch (IOException e) {
                    break;
                }
            }
        }

        private void handleConnection(Socket s) {
            try (Socket sock = s) {
                BufferedInputStream in = new BufferedInputStream(sock.getInputStream());
                OutputStream out = sock.getOutputStream();
                String reqLine = readLine(in);
                if (reqLine == null || reqLine.isEmpty()) return;
                String[] parts = reqLine.split(" ");
                String method = parts[0];
                String path = parts.length > 1 ? parts[1] : "/";

                int contentLength = 0;
                String wsKey = null;
                String line;
                while ((line = readLine(in)) != null && !line.isEmpty()) {
                    int colon = line.indexOf(':');
                    if (colon > 0) {
                        String k = line.substring(0, colon).trim().toLowerCase();
                        String v = line.substring(colon + 1).trim();
                        if ("content-length".equals(k)) {
                            contentLength = Integer.parseInt(v);
                        } else if ("sec-websocket-key".equals(k)) {
                            wsKey = v;
                        }
                    }
                }
                if (contentLength > 0) {
                    in.readNBytes(contentLength);
                }

                if (wsKey != null) {
                    String accept = Base64.getEncoder().encodeToString(
                            MessageDigest.getInstance("SHA-1").digest(
                                    (wsKey + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").getBytes(StandardCharsets.UTF_8)));
                    String handshake = "HTTP/1.1 101 Switching Protocols\r\n"
                            + "Upgrade: websocket\r\n"
                            + "Connection: Upgrade\r\n"
                            + "Sec-WebSocket-Accept: " + accept + "\r\n\r\n";
                    out.write(handshake.getBytes(StandardCharsets.US_ASCII));
                    out.flush();
                    wsHandler.handle(wsAttachCount.incrementAndGet(), in, out);
                    return;
                }

                if ("POST".equals(method) && path.startsWith("/v1/streams")) {
                    String body = "{\"id\":\"str_mini\",\"ws_url\":\"ws://127.0.0.1:" + ss.getLocalPort()
                            + "/v1/streams/str_mini/ws\",\"token\":\"tok\",\"hold_seconds\":" + holdSeconds + "}";
                    writeHttp(out, 200, body);
                } else if ("DELETE".equals(method) && path.startsWith("/v1/streams/")) {
                    writeHttp(out, 200, "{\"ended\":true}");
                } else {
                    writeHttp(out, 404, "{\"error\":\"not_found\"}");
                }
            } catch (Exception ignored) {
                // Connection ended.
            }
        }

        private static void writeHttp(OutputStream out, int code, String json) throws IOException {
            byte[] b = json.getBytes(StandardCharsets.UTF_8);
            String hdr = "HTTP/1.1 " + code + " OK\r\n"
                    + "Content-Type: application/json\r\n"
                    + "Content-Length: " + b.length + "\r\n"
                    + "Connection: close\r\n\r\n";
            out.write(hdr.getBytes(StandardCharsets.US_ASCII));
            out.write(b);
            out.flush();
        }

        private static String readLine(InputStream in) throws IOException {
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            int prev = -1;
            int cur;
            while ((cur = in.read()) != -1) {
                if (cur == '\n') {
                    byte[] raw = baos.toByteArray();
                    int len = (prev == '\r' && raw.length > 0) ? raw.length - 1 : raw.length;
                    return new String(raw, 0, len, StandardCharsets.US_ASCII);
                }
                baos.write(cur);
                prev = cur;
            }
            return baos.size() == 0 ? null : baos.toString(StandardCharsets.US_ASCII);
        }

        static synchronized void sendWsText(OutputStream out, String text) throws IOException {
            writeWsFrame(out, 0x1, text.getBytes(StandardCharsets.UTF_8));
        }

        static synchronized void sendWsClose(OutputStream out, int code, String reason) throws IOException {
            byte[] rb = reason.getBytes(StandardCharsets.UTF_8);
            byte[] payload = new byte[2 + rb.length];
            payload[0] = (byte) ((code >> 8) & 0xFF);
            payload[1] = (byte) (code & 0xFF);
            System.arraycopy(rb, 0, payload, 2, rb.length);
            writeWsFrame(out, 0x8, payload);
        }

        private static void writeWsFrame(OutputStream out, int opcode, byte[] payload) throws IOException {
            out.write(0x80 | (opcode & 0x0F));
            if (payload.length < 126) {
                out.write(payload.length);
            } else {
                out.write(126);
                out.write((payload.length >> 8) & 0xFF);
                out.write(payload.length & 0xFF);
            }
            out.write(payload);
            out.flush();
        }

        static void serveEchoResults(InputStream in, OutputStream out) throws IOException {
            while (true) {
                int b0 = in.read();
                if (b0 < 0) return;
                int b1 = in.read();
                if (b1 < 0) return;
                int opcode = b0 & 0x0F;
                boolean masked = (b1 & 0x80) != 0;
                long len = b1 & 0x7F;
                if (len == 126) {
                    int h = in.read();
                    int l = in.read();
                    len = ((h & 0xFF) << 8) | (l & 0xFF);
                } else if (len == 127) {
                    byte[] lb = in.readNBytes(8);
                    len = ByteBuffer.wrap(lb).getLong();
                }
                byte[] mask = masked ? in.readNBytes(4) : null;
                byte[] payload = in.readNBytes((int) len);
                if (mask != null) {
                    for (int i = 0; i < payload.length; i++) {
                        payload[i] ^= mask[i & 3];
                    }
                }
                if (opcode == 0x8) {
                    sendWsClose(out, 1000, "");
                    return;
                } else if (opcode == 0x1) {
                    String txt = new String(payload, StandardCharsets.UTF_8);
                    if (txt.contains("\"end\"")) {
                        sendWsText(out, "{\"type\":\"ended\"}");
                        sendWsClose(out, 1000, "ended");
                        return;
                    }
                } else if (opcode == 0x2 && payload.length >= 8) {
                    long seq = ByteBuffer.wrap(payload, 0, 8).getLong();
                    sendWsText(out, "{\"type\":\"ack\",\"seq\":" + (seq + 1) + "}");
                    sendWsText(out, "{\"type\":\"result\",\"seq\":" + seq
                            + ",\"answers\":[{\"question\":\"door\",\"value\":{\"yes_no\":true},\"confidence\":0.95,\"heatmap\":null}]"
                            + ",\"error\":null,\"latency_ms\":1.0}");
                }
            }
        }

        @Override
        public void close() throws IOException {
            ss.close();
        }
    }
}
