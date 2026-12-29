package ai.respan.span03;

import ai.respan.span03.Protocol.Question;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end integration tests spawning the shared Node.js mock server
 * ({@code node ../spec/mock-server/server.mjs --port 0}) covering all canonical scenarios
 * and cross-SDK invariants.
 */
@Timeout(value = 30, unit = TimeUnit.SECONDS)
class MockServerIntegrationTest {
    private static Process serverProcess;
    private static String baseUrl;
    private static HttpClient controlHttp;

    @BeforeAll
    static void startSharedMockServer() throws Exception {
        Path serverScript = TestSupport.resolveSpecRoot().resolve("mock-server/server.mjs");
        ProcessBuilder pb = new ProcessBuilder("node", serverScript.toString(), "--port", "0");
        pb.redirectErrorStream(false);
        serverProcess = pb.start();

        BufferedReader reader = new BufferedReader(
                new InputStreamReader(serverProcess.getInputStream(), StandardCharsets.UTF_8)
        );
        String readyLine = null;
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
        while (System.nanoTime() < deadline) {
            String line = reader.readLine();
            if (line == null) {
                break;
            }
            if (line.startsWith("READY ")) {
                readyLine = line.substring("READY ".length()).trim();
                break;
            }
        }
        assertNotNull(readyLine, "shared mock server did not print READY line");
        Map<String, Object> ready = Json.parseObject(readyLine);
        baseUrl = Json.asString(ready.get("url"));
        assertNotNull(baseUrl, "READY payload missing url");

        controlHttp = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(5))
                .build();
    }

    @AfterAll
    static void stopSharedMockServer() {
        if (serverProcess != null) {
            serverProcess.destroy();
            try {
                if (!serverProcess.waitFor(3, TimeUnit.SECONDS)) {
                    serverProcess.destroyForcibly();
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                serverProcess.destroyForcibly();
            }
        }
    }

    @BeforeEach
    void resetServerState() throws Exception {
        HttpRequest req = HttpRequest.newBuilder()
                .uri(URI.create(baseUrl + "/_reset"))
                .POST(HttpRequest.BodyPublishers.noBody())
                .timeout(Duration.ofSeconds(5))
                .build();
        HttpResponse<String> resp = controlHttp.send(req, HttpResponse.BodyHandlers.ofString());
        assertEquals(204, resp.statusCode(), "failed to reset mock server");
    }

    private static Map<String, Object> inspectStream(String streamId) throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder()
                .uri(URI.create(baseUrl + "/_inspect/" + streamId))
                .GET()
                .timeout(Duration.ofSeconds(5))
                .build();
        HttpResponse<String> resp = controlHttp.send(req, HttpResponse.BodyHandlers.ofString());
        assertEquals(200, resp.statusCode(), "inspect failed for " + streamId);
        return Json.parseObject(resp.body());
    }

    private static Protocol.StreamConfig configFor(String scenario, Map<String, Object> extraMeta) {
        Map<String, Object> meta = new java.util.LinkedHashMap<>();
        meta.put("scenario", scenario);
        if (extraMeta != null) {
            meta.putAll(extraMeta);
        }
        return Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?"),
                Protocol.Question.count("people", "how many people?"),
                Protocol.Question.choice("light", "traffic light", "red", "green"),
                Protocol.Question.moment("spill", "did a spill happen?"),
                Protocol.Question.points("hands", "where are the hands?", false),
                Protocol.Question.boxes("cars", "where are the cars?", false)
        ).withRes(640).withMetadata(meta);
    }

    @Test
    @Timeout(8)
    void watchStopsOnHandlerReturnOrFailure() throws IOException {
        try (var client = new SpanClient("test-key", baseUrl)) {
            var images = java.util.Collections.nCopies(32, new byte[]{-1, -40, -1});
            var rows = new ArrayList<Protocol.FrameResult>();
            client.watch(images, "Here?", row -> { rows.add(row); return false; });
            assertEquals(1, rows.size());
            var failure = new IllegalStateException("handler failed");
            assertEquals(failure, assertThrows(IllegalStateException.class, () ->
                    client.watch(images, "Here?", row -> { throw failure; })));
        }
    }

    @Test
    @Timeout(8)
    void imageWatchSendsAllFramesBeforeSparseOrSilentDrain() throws IOException {
        try (var client = new SpanClient("test-key", baseUrl)) {
            var images = java.util.Collections.nCopies(3, new byte[]{-1, -40, -1});
            var rows = new ArrayList<Protocol.FrameResult>();
            client.watch(images, "sparse-watch", rows::add);
            assertEquals(1, rows.size());
            assertEquals(2L, rows.get(0).clientSeq());
            client.watch(images, "silent-watch", rows::add);
            assertEquals(1, rows.size());
        }
    }

    @Test
    @org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable(named = "RESPAN_WATCH_VIDEO", matches = ".+")
    void watchVideo() throws Exception {
        try (var client = new SpanClient("test-key", baseUrl)) {
            for (boolean stopEarly : new boolean[]{false, true}) {
                var times = new java.util.ArrayList<Double>();
                client.watch(System.getenv("RESPAN_WATCH_VIDEO"), configFor("normal", null), result -> {
                    assertEquals(times.size(), result.seq());
                    assertFalse(result.answers().isEmpty());
                    times.add(result.t());
                    return !stopEarly;
                });
                assertEquals(stopEarly ? List.of(0.0) : List.of(0.0, 0.2, 0.4, 0.6, 0.8), times);
            }
        }
    }

    @Test
    @org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable(named = "RESPAN_RTSP_TEST", matches = "1")
    void watchCameras() throws Exception {
        try (var client = new SpanClient("test-key", baseUrl)) {
            var url = java.net.URI.create(baseUrl + "/source/rtsp").toURL();
            String camera;
            try (var in = url.openStream()) {
                camera = new String(in.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
            }
            for (var codec : List.of("h264", "h265", "mjpeg")) {
                var results = new java.util.ArrayList<Protocol.FrameResult>();
                client.watch(camera.replace("h264", codec), configFor("normal", null), results::add);
                assertEquals(2, results.size(), codec);
            }
        }
    }

    @Test
    @org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable(named = "RESPAN_WATCH_VIDEO", matches = ".+")
    void watchLocalEncoding() throws Exception {
        try (var client = new SpanClient("test-key", baseUrl)) {
            var times = new java.util.ArrayList<Double>();
            client.watch(System.getenv("RESPAN_WATCH_VIDEO"), configFor("normal", null), true, r -> times.add(r.t()));
            assertEquals(List.of(0.0, 0.2, 0.4, 0.6, 0.8), times);
        }
    }

    @Test
    void negotiatedRelayWindow() throws Exception {
        try (var client = new SpanClient("test-key", baseUrl)) {
            var cfg = configFor("normal", null);
            String url = baseUrl + "/source/live.m3u8";
            // The windowed peer waits for segment two before acknowledging both.
            for (String model : List.of("mock:window", "mock:single")) {
                var results = new java.util.ArrayList<Protocol.FrameResult>();
                client.watch(url, cfg.withModel(model), results::add);
                assertEquals(List.of(0L, 1L), results.stream().map(Protocol.FrameResult::seq).toList());
            }
            var error = assertThrows(SpanException.class, () ->
                    client.watch(url, cfg.withModel("mock:bad-window"), result -> true));
            assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
        }
    }

    @Test
    void watchShorthand() throws Exception {
        try (var client = new SpanClient("test-key", baseUrl)) {
            var clip = baseUrl + "/source/clip.mp4";
            var frames = new ArrayList<Protocol.FrameResult>();
            client.watch(clip, "Is anyone here?", frame -> {
                frames.add(frame);
                return false;
            });
            assertEquals(1, frames.size());
            var first = frames.get(0);
            assertEquals(0, first.seq());
            assertEquals(0.0, first.t());
            assertEquals(3.5, first.latencyMs());
            assertEquals(List.of(new Protocol.Answer.YesNo("q1", false, 0.95, null)), first.answers());

            frames.clear();
            client.watch(clip, Question.count("How many?"), false, frames::add);
            assertEquals(0.2, frames.get(1).t());
            assertEquals(2.0, frames.get(1).answers().get(0).value());

            frames.clear();
            client.watch(clip, List.of(Question.choice("Door?", List.of("open", "closed")),
                    Question.moment("q1", "Arrival")), frames::add);
            assertEquals(List.of(new Protocol.Answer.Choice("q2", "open", 0.9, null),
                    new Protocol.Answer.Moment("q1", false, 0.92, null)), frames.get(0).answers());

            frames.clear();
            client.watch(List.of(new byte[]{-1, -40, -1}), Question.yesNo("Here?"), frames::add);
            assertEquals("q1", frames.get(0).answers().get(0).question());
        }
    }

    @Test
    void watchSources() throws Exception {
        try (var client = new SpanClient("test-key", baseUrl)) {
            var cfg = configFor("normal", null);
            for (String src : List.of("clip.mp4", "photo.jpg", "camera.mjpg", "master.m3u8", "init.m3u8")) {
                var results = new java.util.ArrayList<Protocol.FrameResult>();
                client.watch(baseUrl + "/source/" + src, cfg, results::add);
                assertEquals(src.equals("clip.mp4") ? 5 : src.equals("photo.jpg") ? 1 : 2, results.size(), src);
            }
            var times = new java.util.ArrayList<Double>();
            client.watch(baseUrl + "/source/live.ts", cfg, row -> times.add(row.t()));
            assertFalse(times.isEmpty());
            times.clear();
            long start = System.nanoTime();
            client.watch(baseUrl + "/source/stalled.ts", cfg.withModel("mock:delayed"), row -> {
                times.add(row.t());
                return false;
            });
            assertEquals(List.of(0.0), times);
            assertTrue(System.nanoTime() - start < java.time.Duration.ofSeconds(6).toNanos());
            times.clear();
            assertThrows(SpanException.class, () ->
                    client.watch(baseUrl + "/source/live.m3u8", cfg.withModel("mock:legacy"), row -> true));
            var images = List.of("\377\330\377", "\211PNG\r\n\032\n", "RIFF0000WEBP", "GIF89a",
                    "BM", "II*\0", "0000ftypavif", "0000ftypheic", "0000ftypmif1").stream()
                    .map(value -> value.getBytes(java.nio.charset.StandardCharsets.ISO_8859_1)).toList();
            var answers = new java.util.ArrayList<Protocol.FrameResult>();
            client.watch(images, cfg, answers::add);
            assertEquals(images.size(), answers.size());
            String clip = baseUrl + "/source/clip.mp4";
            client.watch(clip, cfg.withModel("mock:large"), row -> times.add(row.t()));
            assertEquals(List.of(0.0, 0.2, 0.4, 0.6, 0.8), times);
            // A numbered drop stands for frame 2: skip it and read on to ended.
            for (String model : List.of("mock:dropped", "mock:large-dropped")) {
                times.clear();
                client.watch(clip, cfg.withModel(model), row -> times.add(row.t()));
                assertEquals(List.of(0.0, 0.2, 0.6, 0.8), times, model);
            }
            assertThrows(java.io.EOFException.class, () -> client.watch(clip, cfg.withModel("mock:truncated"), r -> true));
            assertThrows(SpanException.class, () -> client.watch(clip, cfg.withModel("mock:error"), r -> true));
        }
    }

    @Test
    void rejectsPositionalHeatmap() {
        var error = assertThrows(SpanException.class, () -> Protocol.Answer.fromMap(Map.of(
                "question", "door", "value", Map.of("yes_no", true), "heatmap", List.of(1, 1, "AA=="))));
        assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
    }

    @Test
    void rejectsMalformedDropFields() {
        for (String json : List.of("{\"type\":\"dropped\",\"count\":1}",
                "{\"type\":\"dropped\",\"count\":1,\"reason\":false}")) {
            var error = assertThrows(SpanException.class, () -> ServerMessage.parse(json));
            assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
        }
        for (String invalid : List.of("0", "-1", "1.5", "null")) {
            String text = "{\"type\":\"dropped\",\"reason\":\"overload\",\"count\":" + invalid + "}";
            var error = assertThrows(SpanException.class, () -> ServerMessage.parse(text));
            assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
        }
    }

    @Test
    void rejectsMalformedEndFields() {
        for (String text : List.of("{\"type\":\"ended\",\"reason\":42}",
                "{\"type\":\"ended\",\"duration_s\":\"1.5\"}")) {
            var error = assertThrows(SpanException.class, () -> ServerMessage.parse(text));
            assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
        }
        assertEquals("ended", ServerMessage.parse("{\"type\":\"ended\"}").type());
    }

    @Test
    void scenarioNormalAllKindsFiltersAndCleanClose() throws Exception {
        Protocol.StreamConfig config = configFor("normal", null);
        Map<String, FilterEngine.FilterOptions> filters = Map.of(
                "door", FilterEngine.FilterOptions.defaults().debounce(0.0),
                "spill", FilterEngine.FilterOptions.defaults()
        );
        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1, 2});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{3, 4});

        String streamId;
        try (SpanClient client = new SpanClient("test-key", baseUrl)) {
            SpanStream stream = client.connect(config, filters);
            streamId = stream.streamId();
            assertEquals(SpanStream.State.OPEN, stream.state());
            assertTrue(stream.lastError().isEmpty());

            assertEquals(0L, stream.sendVp9(kf, 0L));
            assertThrows(SpanException.class, () -> stream.sendVp9(delta, 0L));
            assertEquals(1L, stream.sendVp9(delta));
            assertEquals(2L, stream.sendVp9(delta));

            for (long expectedSeq = 0; expectedSeq < 3; expectedSeq++) {
                Optional<Protocol.FrameResult> r = stream.receiveResult(5_000);
                assertTrue(r.isPresent(), "expected result " + expectedSeq);
                assertEquals(expectedSeq, r.get().seq());
                assertEquals(6, r.get().answers().size());
            }

            Protocol.StreamStatus status = client.getStream(streamId);
            assertEquals(2L, status.lastSeqIn());
            assertEquals(2L, status.lastResultOut());
            assertTrue(stream.valuesJson().contains("\"door\":true"));
            assertTrue(stream.timelineText().contains("FIRED  spill"));
            assertEquals(2, stream.values().size());

            stream.close();
            assertEquals(SpanStream.State.CLOSED, stream.state());
            assertTrue(stream.lastError().isEmpty());

            // Sending after close must fail immediately.
            SpanException sendErr = assertThrows(SpanException.class, () -> stream.sendVp9(delta));
            assertEquals(SpanException.ErrorCode.CLOSED, sendErr.code());

            // receiveEvent(0) and receiveResult(0) must terminate cleanly without hanging.
            while (stream.receiveEvent(0).isPresent()) {
                // drain buffered events until END sentinel
            }
            assertTrue(stream.receiveEvent(0).isEmpty());
            assertTrue(stream.receiveResult(0).isEmpty());
        }

        Map<String, Object> inspected = inspectStream(streamId);
        assertEquals(Boolean.TRUE, inspected.get("deleted"));
        assertEquals(3L, Json.asLong(inspected.get("client_ack")));
        assertEquals(List.of(), inspected.get("out_of_order_seqs"));
        assertEquals(List.of(), inspected.get("vp9_errors"));
    }

    @Test
    void malformedCreatePreservesProtocolErrorOnCleanupFailure() throws Exception {
        try (SpanClient client = new SpanClient("test-key", baseUrl)) {
            var error = assertThrows(SpanException.class,
                    () -> client.createStream(configFor("malformed_create", null)));
            assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
            assertEquals(1L, Json.asLong(inspectStream("str_malformed").get("delete_attempts")));

            var blank = configFor("malformed_create", null)
                    .withMetadata(Map.of("scenario", "malformed_create", "blank_url", true));
            var invalid = assertThrows(SpanException.class, () -> client.createStream(blank));
            assertEquals(SpanException.ErrorCode.INVALID_CONFIG, invalid.code());
            assertEquals(1L, Json.asLong(inspectStream("str_malformed").get("delete_attempts")));
        }
    }

    @Test
    void acknowledgesBatchesBeforeEnd() throws Exception {
        String id;
        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(configFor("ack_burst", null))) {
            id = stream.streamId();
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{2});
            for (int i = 1; i < 100; i++) stream.sendVp9(delta);
            for (int i = 0; i < 100; i++) assertEquals(i, stream.receiveResult(5000).orElseThrow().seq());
        }
        assertEquals(List.of(
                Map.of("type", "ack", "seq", 32L),
                Map.of("type", "ack", "seq", 64L),
                Map.of("type", "ack", "seq", 96L),
                Map.of("type", "ack", "seq", 100L),
                Map.of("type", "end")), inspectStream(id).get("client_messages"));
    }

    @Test
    void ackTimeoutKeepsReasonAndNeverReattaches() throws Exception {
        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(configFor("close_4408", null))) {
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            assertTrue(stream.receiveResult(5000).isPresent());
            stream.sendVp9(Vp9Fixtures.syntheticDelta(new byte[]{2}));
            var err = assertThrows(SpanException.class, () -> stream.receiveResult(5000));
            assertEquals(4408, err.wsCloseCode());
            assertFalse(err.isRetryable());
            assertTrue(err.getMessage().contains("no ack for 60 s"));
            assertEquals(1L, Json.asLong(inspectStream(stream.streamId()).get("attach_count")));
        }
    }

    @Test
    void retryableClosesReplayWithoutDuplicates() throws Exception {
        checkReplay("drop_1011_once");
        checkReplay("unknown_close_once");
    }

    private void checkReplay(String scenario) throws Exception {
        Protocol.StreamConfig config = configFor(scenario, null);
        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{2});

        String streamId;
        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            streamId = stream.streamId();
            stream.sendVp9(kf);    // seq 0
            Optional<Protocol.FrameResult> r0 = stream.receiveResult(5_000);
            assertTrue(r0.isPresent() && r0.get().seq() == 0L);

            stream.sendVp9(delta); // seq 1 triggers a disconnect
            Thread.sleep(50);
            stream.sendVp9(delta); // seq 2 during reconnect
            stream.sendVp9(delta); // seq 3 during reconnect

            List<Long> got = new ArrayList<>();
            for (int i = 0; i < 3; i++) {
                Optional<Protocol.FrameResult> r = stream.receiveResult(8_000);
                assertTrue(r.isPresent(), "expected result after reconnect at index " + i);
                got.add(r.get().seq());
            }
            assertEquals(List.of(1L, 2L, 3L), got);
        }

        Map<String, Object> inspected = inspectStream(streamId);
        assertEquals(List.of(0L, 1L), inspected.get("attach_acks"));
        assertEquals(List.of(), inspected.get("post_reconnect_duplicate_seqs"));
        assertEquals(List.of(), inspected.get("out_of_order_seqs"));
        assertEquals(List.of(), inspected.get("vp9_errors"));
    }

    @Test
    void scenarioReplayDuplicateResultDropsSeqBelowClientAckP4() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.count("people", "how many people?")
        ).withRes(640).withMetadata(Map.of("scenario", "replay_duplicate_result"));

        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{2});

        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            stream.sendVp9(kf);    // seq 0 -> answered before drop
            Optional<Protocol.FrameResult> r0 = stream.receiveResult(5_000);
            assertTrue(r0.isPresent() && r0.get().seq() == 0L);

            stream.sendVp9(delta); // seq 1 -> triggers 1011 drop; on reconnect server re-sends result seq=0!
            Thread.sleep(50);
            stream.sendVp9(delta); // seq 2

            List<Long> afterReconnect = new ArrayList<>();
            for (int i = 0; i < 2; i++) {
                Optional<Protocol.FrameResult> r = stream.receiveResult(8_000);
                assertTrue(r.isPresent(), "expected result " + i);
                afterReconnect.add(r.get().seq());
            }
            // duplicate seq=0 MUST have been dropped before delivery and filter evaluation!
            assertEquals(List.of(1L, 2L), afterReconnect);
            assertEquals(new HashSet<>(afterReconnect).size(), afterReconnect.size());
        }
    }

    @Test
    void scenarioAckThenDropLoopTerminatesAtHoldDeadlineP3() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of(
                "scenario", "ack_then_drop_loop",
                "hold_seconds", 1
        ));

        long t0 = System.nanoTime();
        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            SpanException err = assertThrows(SpanException.class, () -> stream.receiveResult(8_000));
            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t0);

            assertEquals(SpanException.ErrorCode.TRANSPORT, err.code());
            assertEquals(SpanStream.State.FAILED, stream.state());
            assertTrue(stream.lastError().isPresent());
            assertTrue(elapsedMs >= 800L && elapsedMs < 6_000L,
                    "expected persistent hold_seconds=1 deadline expiry, took " + elapsedMs + "ms");
            assertRetryCause(err, "repeated drop after ack");
            long attempts = Json.asLong(inspectStream(stream.streamId()).get("attach_count"));
            // Within 1s only the initial connection and retries after 200 and 400 ms fit.
            assertTrue(attempts <= 3, "reattach without progress reset backoff, attempts=" + attempts);
        }
    }

    @Test
    void scenarioFatalOnConnect4001FailsConnectAndDeletesStreamP5() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of("scenario", "fatal_on_connect_4001"));

        try (SpanClient client = new SpanClient("test-key", baseUrl)) {
            SpanException err = assertThrows(SpanException.class, () -> client.connect(config));
            assertEquals(SpanException.ErrorCode.AUTH, err.code());
            assertEquals(4001, err.wsCloseCode());
        }

        var inspected = findCreatedStream();
        assertNotNull(inspected, "expected to find created stream record in mock server");
        assertEquals("fatal_on_connect_4001", inspected.get("scenario"));
        assertEquals(Boolean.TRUE, inspected.get("deleted"),
                "connect() must DELETE created stream when initial WS attach fails");
    }

    @Test
    void rejectsNonObjectStreamStatus() {
        try (var client = new SpanClient("test-key", baseUrl)) {
            for (String id : new String[]{"bad_null", "bad_array", "bad_string", "bad_json"}) {
                var error = assertThrows(SpanException.class, () -> client.getStream(id));
                assertEquals(SpanException.ErrorCode.PROTOCOL, error.code());
                assertFalse(error.getMessage().contains("marker-"));
            }
        }
    }

    @Test
    void rejectsInvalidStreamIdsBeforeSending() {
        try (var client = new SpanClient("test-key", baseUrl)) {
            for (String id : new String[]{"", " ", ".", ".."}) {
                var delete = assertThrows(SpanException.class, () -> client.deleteStream(id));
                var get = assertThrows(SpanException.class, () -> client.getStream(id));
                assertEquals(SpanException.ErrorCode.INVALID_CONFIG, delete.code());
                assertEquals(SpanException.ErrorCode.INVALID_CONFIG, get.code());
            }
        }
    }

    @Test
    void redirectDoesNotConfirmDeletion() throws Exception {
        try (var client = new SpanClient("test-key", baseUrl)) {
            for (var test : Map.of("redirect_delete", 307, "redirect_get", 303).entrySet()) {
                var created = client.createStream(configFor(test.getKey(), Map.of()));
                var error = assertThrows(SpanException.class, () -> client.deleteStream(created.id()));
                assertEquals(test.getValue(), error.httpStatus());
                assertEquals(1L, Json.asLong(inspectStream(created.id()).get("delete_attempts")));
            }
        }
    }

    @Test
    void deleteIgnoresStalledSuccessBody() throws Exception {
        try (var client = new SpanClient("test-key", baseUrl)) {
            var created = client.createStream(configFor("stall_delete_body", Map.of()));
            assertTimeoutPreemptively(Duration.ofSeconds(2), () -> client.deleteStream(created.id()));
            assertEquals(1L, Json.asLong(inspectStream(created.id()).get("delete_attempts")));
        }
    }

    @Test
    void cleanupDoesNotWaitForUnusedDeleteBody() throws Exception {
        try (var client = new SpanClient("test-key", baseUrl)) {
            var stream = client.connect(configFor("stall_delete_body", Map.of()));
            assertTimeoutPreemptively(Duration.ofSeconds(3), stream::close);
            assertEquals(1L, Json.asLong(inspectStream(stream.streamId()).get("delete_attempts")));
        }
    }

    @Test
    void interruptedInitialAttachDeletesCreatedStream() throws Exception {
        var config = configFor("stall_initial_ack", Map.of());
        try (var client = new SpanClient("test-key", baseUrl)) {
            var attempt = new java.util.concurrent.FutureTask<Boolean>(() -> {
                assertThrows(SpanException.class, () -> client.connect(config));
                return Thread.currentThread().isInterrupted();
            });
            Thread caller = new Thread(attempt);
            caller.start();
            try {
                long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
                Map<String, Object> info;
                do {
                    Thread.sleep(20);
                    info = findCreatedStream();
                    assertTrue(System.nanoTime() < deadline, "no initial attach");
                } while (info == null || Json.asLong(info.get("attach_count")) == 0);
                caller.interrupt();
                assertTrue(attempt.get(7, TimeUnit.SECONDS));
                assertEquals(1L, Json.asLong(findCreatedStream().get("delete_attempts")));
            } finally {
                caller.interrupt();
            }
        }
    }

    private static Map<String, Object> findCreatedStream() throws Exception {
        // /_reset clears streams but keeps nextId monotonic; find the single stream created in this test.
        Map<String, Object> inspected = null;
        for (int i = 1; i <= 100; i++) {
            HttpRequest req = HttpRequest.newBuilder()
                    .uri(URI.create(baseUrl + "/_inspect/str_mock_" + i))
                    .GET()
                    .timeout(Duration.ofSeconds(5))
                    .build();
            HttpResponse<String> resp = controlHttp.send(req, HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() == 200) {
                inspected = Json.parseObject(resp.body());
                break;
            }
        }
        return inspected;
    }

    @Test
    void scenarioCleanClose1000TransitionsClosedAndRejectsSendsP1P13P14() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of("scenario", "clean_close_1000"));

        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{2});

        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            assertEquals(SpanException.ErrorCode.TIMEOUT,
                    assertThrows(SpanException.class, () -> stream.receiveResult(0)).code());
            assertEquals(SpanException.ErrorCode.TIMEOUT,
                    assertThrows(SpanException.class, () -> stream.receiveEvent(2)).code());
            stream.sendVp9(kf);
            stream.sendVp9(delta);

            assertTrue(stream.receiveResult(5_000).isPresent());
            assertTrue(stream.receiveResult(5_000).isPresent());
            assertTrue(stream.receiveResult(5_000).isEmpty());

            assertEquals(SpanStream.State.CLOSED, stream.state());
            assertTrue(stream.lastError().isEmpty());

            // Subsequent sendVp9 must fail immediately!
            SpanException sendErr = assertThrows(SpanException.class, () -> stream.sendVp9(delta));
            assertEquals(SpanException.ErrorCode.CLOSED, sendErr.code());

            assertTrue(stream.values().isEmpty());
            assertTrue(stream.receiveEvent(0).isEmpty());
            // receiveEvent(0) must not hang after clean end.
            while (stream.receiveEvent(0).isPresent()) {
                // drain
            }
            assertTrue(stream.receiveEvent(0).isEmpty());
        }
    }

    @Test
    void scenarioBadAnswerFailsStreamWithProtocolErrorP2Jv1() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.count("people", "how many people?"),
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of("scenario", "bad_answer"));

        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{2});

        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            stream.sendVp9(kf);

            SpanException err = assertThrows(SpanException.class, () -> stream.receiveResult(5_000));
            assertEquals(SpanException.ErrorCode.PROTOCOL, err.code());
            assertEquals(SpanStream.State.FAILED, stream.state());
            assertTrue(stream.lastError().isPresent());
            assertEquals(SpanException.ErrorCode.PROTOCOL, stream.lastError().get().code());

            assertEquals(err, assertThrows(SpanException.class, () -> stream.receiveResult(5_000)));
            // Sending after failure must fail immediately.
            assertThrows(SpanException.class, () -> stream.sendVp9(delta));
            assertEquals(err, assertThrows(SpanException.class, () -> stream.receiveEvent(0)));
        }
    }

    @Test
    void fullLiveQueuePreservesEndings() {
        var queue = new DeliveryQueue<Integer>(2, item -> item < 0);
        // Negative items stand for state endings.
        for (int item : List.of(-1, 1, 2)) queue.push(item);
        assertEquals(-1, queue.receive(0).orElseThrow());
        assertEquals(2, queue.receive(0).orElseThrow());
        for (int item : List.of(-1, -2, 3, -3)) queue.push(item);
        assertEquals(-2, queue.receive(0).orElseThrow());
        assertEquals(-3, queue.receive(0).orElseThrow());
    }

    @Test
    void fullQueueDrainsAllFinalItemsBeforeFailure() {
        var queue = new DeliveryQueue<Integer>(1);
        var failure = new SpanException(SpanException.ErrorCode.PROTOCOL, "failed");
        queue.push(-1);
        queue.push(0);
        queue.push(1);
        queue.close(failure, List.of(2, 3));
        queue.close(null, List.of());
        assertEquals(SpanException.ErrorCode.RESULT_OVERFLOW,
                assertThrows(SpanException.class, () -> queue.receive(0)).code());
        for (int n = 1; n <= 3; n++) assertEquals(n, queue.receive(0).orElseThrow());
        assertEquals(failure, assertThrows(SpanException.class, () -> queue.receive(0)));
    }

    @Test
    void serverErrorBeforeAckRetainsCode() {
        try (var client = new SpanClient("test-key", baseUrl)) {
            for (String scenario : List.of("error_before_ack", "error_on_resume")) {
                var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                        .withMetadata(Map.of("scenario", scenario));
                var error = assertThrows(SpanException.class, () -> {
                    try (var stream = client.connect(config)) {
                        assertEquals("error_on_resume", scenario);
                        stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
                        stream.receiveResult(4000);
                    }
                });
                assertEquals(SpanException.ErrorCode.OUT_OF_CREDITS, error.code());
            }
        }
    }

    @Test
    void interruptedCloserStillDrainsAndRestoresInterrupt() {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                .withMetadata(Map.of("scenario", "credits_during_drain"));
        try (var client = new SpanClient("test-key", baseUrl)) {
            var stream = client.connect(config);
            Thread.currentThread().interrupt();
            try {
                stream.close();
            } finally {
                assertTrue(Thread.interrupted());
            }
            assertEquals(SpanException.ErrorCode.OUT_OF_CREDITS, stream.lastError().orElseThrow().code());
        }
    }

    @Test
    @SuppressWarnings("try") // The explicit close is the operation being timed.
    void closeInterruptsStalledReattach() throws Exception {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                .withMetadata(Map.of("scenario", "stall_reattach"));
        try (var client = new SpanClient("test-key", baseUrl);
             var stream = client.connect(config)) {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(4);
            while (Json.asLong(inspectStream(stream.streamId()).get("attach_count")) < 2) {
                assertTrue(deadline - System.nanoTime() > 0, "no second attach");
                Thread.sleep(20);
            }
            long start = System.nanoTime();
            stream.close();
            assertTrue(System.nanoTime() - start < TimeUnit.SECONDS.toNanos(3));
            assertEquals(SpanStream.State.CLOSED, stream.state());
            assertTrue(stream.lastError().isEmpty());
        }
    }

    @Test
    void closeDuringReconnectReportsPendingFrames() throws Exception {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                .withMetadata(Map.of("scenario", "close_with_pending"));
        try (var client = new SpanClient("test-key", baseUrl)) {
            var stream = client.connect(config);
            for (int n = 0; n < 2000 && stream.state() != SpanStream.State.RECONNECTING; n++) {
                Thread.sleep(1);
            }
            assertEquals(SpanStream.State.RECONNECTING, stream.state());
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            stream.close();
            assertEquals(SpanStream.State.FAILED, stream.state());
            assertEquals(SpanException.ErrorCode.TRANSPORT, stream.lastError().orElseThrow().code());
        }
    }

    @Test
    void creditFailureWithBacklogDoesNotDiscardFirstResult() {
        checkCreditFailure("credits_with_backlog");
        checkCreditFailure("credits_during_replay");
    }

    private void checkCreditFailure(String scenario) {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                .withMetadata(Map.of("scenario", scenario));
        try (var client = new SpanClient("test-key", baseUrl)) {
            var stream = client.connect(config);
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            var delta = Vp9Fixtures.syntheticDelta(new byte[65536]);
            for (int n = 0; n < 64; n++) {
                try {
                    stream.sendVp9(delta);
                } catch (SpanException e) {
                    assertEquals(SpanException.ErrorCode.OUT_OF_CREDITS, e.code());
                    break;
                }
            }
            if ("credits_with_backlog".equals(scenario)) stream.close();
            assertEquals(0L, stream.receiveResult(5000).orElseThrow().seq());
            var error = assertThrows(SpanException.class, () -> stream.receiveResult(5000));
            stream.close();
            assertEquals(SpanException.ErrorCode.OUT_OF_CREDITS, error.code());
        }
    }

    private static void assertRetryCause(SpanException error, String reason) {
        assertEquals(SpanException.ErrorCode.TRANSPORT, error.code());
        assertTrue(error.getCause() instanceof SpanException, "missing last reconnect failure");
        var cause = (SpanException) error.getCause();
        assertEquals(1011, cause.wsCloseCode());
        assertTrue(cause.getMessage().contains(reason), cause.getMessage());
    }

    private static void sendReplayBatch(SpanStream stream) {
        stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360));
        var delta = Vp9Fixtures.syntheticDelta(new byte[65536]);
        for (int i = 0; i < 64; i++) stream.sendVp9(delta);
    }

    @Test
    void replayExhaustionPreservesLatestCloseReason() {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                .withMetadata(Map.of("scenario", "drop_every_replay", "hold_seconds", 1));
        try (var client = new SpanClient("test-key", baseUrl);
             var stream = client.connect(config)) {
            sendReplayBatch(stream);
            var error = assertThrows(SpanException.class, () -> stream.receiveResult(5000));
            assertRetryCause(error, "drop mid-replay");
        }
    }

    @Test
    void retryableDropDuringReplayRestartsAtKeyframe() throws Exception {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                .withMetadata(Map.of("scenario", "retry_during_replay", "hold_seconds", 5));
        try (var client = new SpanClient("test-key", baseUrl);
             var stream = client.connect(config)) {
            sendReplayBatch(stream);
            for (int seq = 0; seq <= 64; seq++) {
                assertEquals(seq, stream.receiveResult(6000).orElseThrow().seq());
            }
            assertEquals(65L, stream.clientAck());
            assertEquals(3L, Json.asLong(inspectStream(stream.streamId()).get("attach_count")));
        }
    }

    @Test
    void unackedReattachCannotCloseCleanly() {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                .withMetadata(Map.of("scenario", "unacked_reattach"));
        try (var client = new SpanClient("test-key", baseUrl);
             var stream = client.connect(config)) {
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            var error = assertThrows(SpanException.class, () -> stream.receiveResult(5000));
            assertEquals(SpanException.ErrorCode.TRANSPORT, error.code());
        }
    }

    @Test
    void fatalCloseCodeSurvivesDrain() {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                .withMetadata(Map.of("scenario", "credits_during_drain"));
        try (var client = new SpanClient("test-key", baseUrl)) {
            var stream = client.connect(config);
            stream.close();
            assertEquals(SpanException.ErrorCode.OUT_OF_CREDITS, stream.lastError().orElseThrow().code());
            var failure = stream.lastError().orElseThrow();
            assertEquals(failure, assertThrows(SpanException.class, () -> stream.receiveResult(0)));
            assertEquals(failure, assertThrows(SpanException.class, () -> stream.receiveEvent(0)));
            assertEquals(failure, assertThrows(SpanException.class, () -> stream.receiveResult(0)));
        }
    }

    @Test
    void keepsBothBoxesInStreamValues() {
        var config = Protocol.StreamConfig.of(Protocol.Question.boxes("objects", "where?"))
                .withMetadata(Map.of("scenario", "two_boxes"));
        try (var client = new SpanClient("test-key", baseUrl);
             var stream = client.connect(config, Map.of("objects", FilterEngine.FilterOptions.defaults()))) {
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            assertTrue(stream.receiveResult(5000).isPresent());
            assertThrows(SpanException.class, () -> stream.sendImage(new byte[]{1}));
            assertEquals(2, ((List<?>) stream.values().get("objects")).size());
        }
    }

    @Test
    void rejectsMalformedConfigObjects() {
        var metadataError = assertThrows(SpanException.class,
                () -> Protocol.StreamConfig.fromMap(Map.of("metadata", "text")));
        assertEquals(SpanException.ErrorCode.INVALID_CONFIG, metadataError.code());
        for (var type : List.of(Map.of("points", Map.of("heatmap", "true")),
                Map.of("boxes", false), Map.of("points", Map.of(), "boxes", Map.of()))) {
            var ex = assertThrows(SpanException.class, () -> Protocol.Question.fromMap(
                    Map.of("id", "q", "text", "where?", "type", type)));
            assertEquals(SpanException.ErrorCode.INVALID_CONFIG, ex.code());
        }
    }

    @Test
    void finiteCountMedian() {
        var engine = new FilterEngine(List.of(Protocol.Question.count("n", "people?")), Map.of());
        engine.processAnswer(0, Protocol.Answer.count("n", 1e308, 1));
        engine.processAnswer(1, Protocol.Answer.count("n", 1.5e308, 1));
        assertEquals(1.25e308, engine.values().get("n"));
    }

    @Test
    void rejectsInvalidResolutionInsteadOfUsingDefault() {
        for (String value : List.of("1280.5", "2147483648", "null", "true", "65536")) {
            var error = assertThrows(SpanException.class, () -> Protocol.StreamConfig.fromJson(
                    "{\"res\":" + value + ",\"questions\":[{\"id\":\"door\",\"type\":\"yes_no\",\"text\":\"open?\"}]}").validate());
            assertEquals(SpanException.ErrorCode.INVALID_CONFIG, error.code());
        }
        assertEquals(Protocol.DEFAULT_RES, Protocol.StreamConfig.fromJson("{}").res());
    }

    @Test
    void rejectsDuplicateQuestionsAndInvalidFilters() {
        var door = Protocol.Question.yesNo("door", "open?");
        assertThrows(SpanException.class, () -> new FilterEngine(List.of(door, door), Map.of()));
        for (var opts : List.of(new FilterEngine.FilterOptions().throttle(5),
                new FilterEngine.FilterOptions().integer(false))) {
            var error = assertThrows(SpanException.class,
                    () -> new FilterEngine(List.of(door), Map.of("door", opts)));
            assertEquals(SpanException.ErrorCode.INVALID_CONFIG, error.code());
        }
        assertThrows(SpanException.class,
                () -> FilterEngine.FilterOptions.fromMap(Map.of("min_conf", 0.2, "minConf", 0.9)));
        var entry = Protocol.Question.moment("entry", "entered?");
        assertThrows(SpanException.class, () -> new FilterEngine(List.of(entry),
                Map.of("entry", new FilterEngine.FilterOptions().debounce(0))));
        assertThrows(SpanException.class, () -> FilterEngine.FilterOptions.fromMap(Map.of("throtle", 5)));
        for (double timeout : new double[]{-1, Double.NaN, Double.POSITIVE_INFINITY}) {
            var opts = new FilterEngine.FilterOptions().timeout(timeout);
            assertThrows(SpanException.class, () -> new FilterEngine(List.of(door), Map.of("door", opts)));
        }
    }

    @Test
    void sequencedDropAndTerminalFailure() {
        var config = Protocol.StreamConfig.of(Protocol.Question.yesNo("door", "open?"))
                .withMetadata(Map.of("scenario", "drop_then_failure"));
        try (var client = new SpanClient("test-key", baseUrl);
             var stream = client.connect(config)) {
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            var failure = assertThrows(SpanException.class, () -> stream.receiveResult(3000));
            assertEquals(SpanException.ErrorCode.OUT_OF_CREDITS, failure.code());
            assertEquals(1L, stream.clientAck());
            assertEquals(Map.of("overloaded", 1L), stream.droppedFrames());
        }
    }

    @Test
    void scenarioMalformedMessageFailsStreamWithProtocolErrorP2() throws Exception {
        for (String scenario : List.of("malformed_message", "wrong_answer_kind", "ambiguous_answer", "server_error", "missing_payload", "missing_confidence")) {
            Protocol.StreamConfig config = Protocol.StreamConfig.of(
                    Protocol.Question.moment("entry", "someone enters"),
                    Protocol.Question.yesNo("door", "is the door open?")
            ).withRes(640).withMetadata(Map.of("scenario", scenario));

            byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});

            try (SpanClient client = new SpanClient("test-key", baseUrl);
                 SpanStream stream = client.connect(config)) {
                stream.sendVp9(kf);

                SpanException err = assertThrows(SpanException.class, () -> stream.receiveResult(5_000));
                assertEquals(SpanException.ErrorCode.PROTOCOL, err.code());
                assertEquals(SpanStream.State.FAILED, stream.state());
                assertTrue(stream.lastError().isPresent());
                assertEquals(0L, stream.clientAck());
                assertEquals(err, assertThrows(SpanException.class, () -> stream.receiveEvent(0)));
            }
        }
    }

    @Test
    void scenarioColdStart429RetriesAndSucceedsP9() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of(
                "scenario", "cold_start_429",
                "cold_start_key", "java-p9-test"
        ));

        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});

        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            assertEquals(SpanStream.State.OPEN, stream.state());
            stream.sendVp9(kf);
            Optional<Protocol.FrameResult> r0 = stream.receiveResult(5_000);
            assertTrue(r0.isPresent() && r0.get().seq() == 0L);
        }
    }

    @Test
    void scenarioPermanent4001OnReconnectFailsFastP16() throws Exception {
        checkPermanentCloseOnReconnect(60);
        checkPermanentCloseOnReconnect(10_000_000_000L);
    }

    private void checkPermanentCloseOnReconnect(long holdSeconds) throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of(
                "scenario", "permanent_4001_on_reconnect",
                "hold_seconds", holdSeconds
        ));

        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});

        long t0 = System.nanoTime();
        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            stream.sendVp9(kf);
            SpanException err = assertThrows(SpanException.class, () -> stream.receiveResult(6_000));
            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t0);

            assertEquals(SpanException.ErrorCode.AUTH, err.code());
            assertEquals(4001, err.wsCloseCode());
            assertEquals(SpanStream.State.FAILED, stream.state());
            assertTrue(stream.lastError().isPresent());
            assertTrue(elapsedMs < 4_000L, "4001 on reconnect must fail fast, took " + elapsedMs + "ms");
        }
    }

    @Test
    void imageDropOnce() throws Exception {
        String id;
        try (var client = new SpanClient("test-key", baseUrl);
             var stream = client.connect(configFor("image_drop_once", Map.of()).withRes(854))) {
            id = stream.streamId();
            for (int seq = 0; seq < 2; seq++) {
                byte[] image = {(byte) 0xff, (byte) 0xd8, (byte) seq, (byte) 0xff, (byte) 0xd9};
                assertEquals(OptionalLong.of(seq), stream.sendImage(image));
                assertEquals(seq, stream.receiveResult(3_000).orElseThrow().seq());
            }
        }
        var info = inspectStream(id);
        assertEquals(true, info.get("deleted"));
        assertEquals(2L, Json.asLong(info.get("attach_count")));
        assertEquals(List.of(0L, 1L), info.get("received_seqs"));
    }

    @Test
    void imageLostInTransit() throws Exception {
        // Images written after the gateway's last one are resent from the oldest unanswered.
        String id;
        try (var client = new SpanClient("test-key", baseUrl);
             var stream = client.connect(configFor("image_lost_in_transit", Map.of()))) {
            id = stream.streamId();
            assertEquals(OptionalLong.of(0), stream.sendImage(new byte[]{(byte) 0xff, (byte) 0xd8, 0, (byte) 0xff, (byte) 0xd9}));
            assertEquals(0L, stream.receiveResult(3_000).orElseThrow().clientSeq());
            for (int index = 1; index < 4; index++) {
                byte[] image = {(byte) 0xff, (byte) 0xd8, (byte) index, (byte) 0xff, (byte) 0xd9};
                assertEquals(OptionalLong.of(index), stream.sendImage(image));
            }
            List<Long> clientSeqs = new java.util.ArrayList<>();
            for (int i = 0; i < 3; i++) clientSeqs.add(stream.receiveResult(3_000).orElseThrow().clientSeq());
            assertEquals(List.of(1L, 2L, 3L), clientSeqs);
        }
        var info = inspectStream(id);
        assertEquals(2L, Json.asLong(info.get("attach_count")));
        assertEquals(List.of(0L, 1L, 2L, 3L), info.get("received_seqs"));
    }

    @Test
    void scenarioSendImageRawJpegPayload() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of("scenario", "send_image"));

        byte[] fakeJpeg = new byte[]{(byte) 0xFF, (byte) 0xD8, (byte) 0xFF, (byte) 0xE0, 0x01, 0x02, (byte) 0xFF, (byte) 0xD9};
        String streamId;
        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            streamId = stream.streamId();
            assertEquals(OptionalLong.of(0L), stream.sendImage(fakeJpeg));
            Optional<Protocol.FrameResult> r0 = stream.receiveResult(5_000);
            assertTrue(r0.isPresent() && r0.get().seq() == 0L);
        }
        Map<String, Object> inspected = inspectStream(streamId);
        assertEquals(1L, Json.asLong(inspected.get("image_count")));
    }

    @Test
    void sendVp9NeverDropsEncodedFramesDueToMaxFpsP6() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of("scenario", "normal"));

        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{2});

        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            stream.setMaxFps(0.1); // Very slow pacing: 10s per frame
            assertEquals(0L, stream.sendVp9(kf));
            assertFalse(stream.shouldSend(), "shouldSend() should advise callers to wait before encoding");
            // Already-encoded VP9 frames passed to sendVp9 MUST still be sent (never silently dropped).
            assertEquals(1L, stream.sendVp9(delta));
            assertEquals(2L, stream.sendVp9(delta));

            for (long seq = 0; seq < 3; seq++) {
                Optional<Protocol.FrameResult> r = stream.receiveResult(5_000);
                assertTrue(r.isPresent() && r.get().seq() == seq);
            }
        }
    }

    @Test
    void concurrentSendVp9PreservesStrictWireOrderP10() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of("scenario", "normal"));

        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{2});

        String streamId;
        int threads = 4;
        int perThread = 25;
        int totalFrames = 1 + threads * perThread;

        try (SpanClient client = new SpanClient("test-key", baseUrl);
             SpanStream stream = client.connect(config)) {
            streamId = stream.streamId();
            assertEquals(0L, stream.sendVp9(kf));

            ExecutorService pool = Executors.newFixedThreadPool(threads);
            CountDownLatch start = new CountDownLatch(1);
            List<Future<?>> futures = new ArrayList<>();
            for (int t = 0; t < threads; t++) {
                futures.add(pool.submit(() -> {
                    try {
                        start.await();
                        for (int i = 0; i < perThread; i++) {
                            stream.sendVp9(delta);
                        }
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                }));
            }
            start.countDown();
            for (Future<?> f : futures) {
                f.get(10, TimeUnit.SECONDS);
            }
            pool.shutdown();

            for (int i = 0; i < totalFrames; i++) {
                Optional<Protocol.FrameResult> r = stream.receiveResult(8_000);
                assertTrue(r.isPresent(), "expected result " + i);
                assertEquals((long) i, r.get().seq());
            }
        }

        Map<String, Object> inspected = inspectStream(streamId);
        assertEquals(List.of(), inspected.get("out_of_order_seqs"),
                "concurrent sendVp9 must never send frames out of order on the wire");
        assertEquals(List.of(), inspected.get("vp9_errors"));
    }

    @Test
    void concurrentCloseWaitsForDeleteJv2() throws Exception {
        Protocol.StreamConfig config = Protocol.StreamConfig.of(
                Protocol.Question.yesNo("door", "is the door open?")
        ).withRes(640).withMetadata(Map.of("scenario", "normal"));

        String streamId;
        try (SpanClient client = new SpanClient("test-key", baseUrl)) {
            SpanStream stream = client.connect(config);
            streamId = stream.streamId();
            stream.sendVp9(Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1}));
            assertTrue(stream.receiveResult(5_000).isPresent());

            ExecutorService pool = Executors.newFixedThreadPool(2);
            CountDownLatch start = new CountDownLatch(1);
            Future<?> c1 = pool.submit(() -> {
                try {
                    start.await();
                    stream.close();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            });
            Future<?> c2 = pool.submit(() -> {
                try {
                    start.await();
                    stream.close();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            });
            start.countDown();
            c1.get(10, TimeUnit.SECONDS);
            c2.get(10, TimeUnit.SECONDS);
            pool.shutdown();

            // By the time BOTH close() calls return, DELETE must already have completed.
            Map<String, Object> inspected = inspectStream(streamId);
            assertEquals(Boolean.TRUE, inspected.get("deleted"));
        }
    }
}
