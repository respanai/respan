package ai.respan.span03;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Auto-discovers and verifies ALL {@code spec/protocol/*.json} conformance files.
 */
@Timeout(value = 30, unit = TimeUnit.SECONDS)
class ProtocolSpecConformanceTest {

    @Test
    void streamResponseOmitsCredentialsFromDiagnostics() {
        var response = new Protocol.CreateStreamResponse("s", "wss://example.invalid/?token=marker-query", "marker-token", 60);
        assertFalse(response.toString().contains("marker-"));
        assertEquals("marker-token", response.token());
        assertTrue(response.wsUrl().contains("marker-query"));
    }

    @Test
    void allProtocolSpecFilesAreDiscoveredAndVerified() throws IOException {
        Path protocolDir = TestSupport.resolveSpecRoot().resolve("protocol");
        List<Path> files;
        try (Stream<Path> s = Files.list(protocolDir)) {
            files = s.filter(p -> p.toString().endsWith(".json"))
                    .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                    .toList();
        }
        assertFalse(files.isEmpty(), "no spec/protocol/*.json files found in " + protocolDir);

        Set<String> verified = new HashSet<>();
        for (Path file : files) {
            String name = file.getFileName().toString();
            Map<String, Object> root = Json.parseObject(Files.readString(file, StandardCharsets.UTF_8));
            switch (name) {
                case "vp9.json" -> verifyVp9Spec(root);
                case "replay_buffer.json" -> verifyReplayBufferSpec(root);
                case "close_codes.json" -> verifyCloseCodesSpec(root);
                case "http_errors.json" -> verifyHttpErrorsSpec(root);
                case "image_resend.json" -> verifyImageResendSpec(root);
                case "questions.json" -> verifyQuestionsSpec(root);
                case "state_machine.json" -> verifyStateMachineSpec(root);
                default -> fail("Unhandled spec/protocol file discovered: " + name);
            }
            verified.add(name);
        }

        assertEquals(
                Set.of("vp9.json", "replay_buffer.json", "close_codes.json", "http_errors.json",
                        "image_resend.json", "questions.json", "state_machine.json"),
                verified,
                "Expected all 7 canonical spec/protocol/*.json files to be verified"
        );
    }

    private void verifyImageResendSpec(Map<String, Object> root) {
        Map<String, Object> limits = Json.asMap(root.get("limits"));
        assertEquals(ImageResend.MAX_RESEND_IMAGES, Json.asLong(limits.get("max_images")).longValue());
        assertEquals(ImageResend.MAX_RESEND_BYTES, Json.asLong(limits.get("max_bytes")).longValue());
        for (Object item : Json.asList(root.get("cases"))) {
            Map<String, Object> c = Json.asMap(item);
            String desc = Json.asString(c.get("description"));
            long maxImages = c.containsKey("max_images") ? Json.asLong(c.get("max_images")) : ImageResend.MAX_RESEND_IMAGES;
            long maxBytes = c.containsKey("max_bytes") ? Json.asLong(c.get("max_bytes")) : ImageResend.MAX_RESEND_BYTES;
            ImageResend images = new ImageResend((int) maxImages, maxBytes);
            for (Object s : Json.asList(c.get("steps"))) {
                Map<String, Object> step = Json.asMap(s);
                switch (Json.asString(step.get("op"))) {
                    case "send" -> {
                        // Each image's first byte is its index, so a resend names what it carries.
                        byte[] image = new byte[Json.asInt(step.get("size"))];
                        Arrays.fill(image, (byte) images.sent());
                        images.recordSent(image);
                    }
                    case "result" -> assertEquals(Json.asBoolean(step.get("expect_delivered")),
                            images.answered(Json.asLong(step.get("client_seq"))), desc);
                    case "reattach" -> {
                        Object base = step.get("expect_image_base");
                        assertEquals(base == null ? null : Json.asLong(base), images.imageBase(), desc);
                        List<Long> resent = images.unanswered().stream().map(i -> (long) i[0]).toList();
                        List<Long> expected = Json.asList(step.get("expect_resend")).stream().map(Json::asLong).toList();
                        assertEquals(expected, resent, desc);
                    }
                    default -> fail("unknown op in " + desc);
                }
            }
        }
    }

    private void verifyVp9Spec(Map<String, Object> root) {
        for (Object item : Json.asList(root.get("parse_cases"))) {
            Map<String, Object> c = Json.asMap(item);
            String desc = Json.asString(c.get("description"));
            byte[] bytes = TestSupport.fromHex(Json.asString(c.get("hex")));
            boolean expectOk = Boolean.TRUE.equals(Json.asBoolean(c.get("ok")));
            if (expectOk) {
                Vp9.Vp9FrameInfo info = Vp9.parseHeader(bytes);
                assertEquals(Json.asInt(c.get("profile")), info.profile(), desc + ": profile");
                assertEquals(Boolean.TRUE.equals(Json.asBoolean(c.get("is_keyframe"))), info.isKeyframe(), desc + ": is_keyframe");
                assertEquals(Boolean.TRUE.equals(Json.asBoolean(c.get("show_frame"))), info.showFrame(), desc + ": show_frame");
                assertEquals(Json.asInt(c.get("width")), info.width(), desc + ": width");
                assertEquals(Json.asInt(c.get("height")), info.height(), desc + ": height");
                assertEquals(info.isKeyframe(), Vp9.isKeyframe(bytes), desc + ": isKeyframe helper");
            } else {
                SpanException ex = assertThrows(SpanException.class, () -> Vp9.parseHeader(bytes),
                        desc + ": expected INVALID_VP9");
                assertEquals(SpanException.ErrorCode.INVALID_VP9, ex.code(), desc);
            }
        }

        for (Object item : Json.asList(root.get("framing_cases"))) {
            Map<String, Object> c = Json.asMap(item);
            String desc = Json.asString(c.get("description"));
            long seq = Json.asLong(c.get("seq"));
            byte[] vp9 = TestSupport.fromHex(Json.asString(c.get("vp9_hex")));
            String expWire = Json.asString(c.get("wire_hex"));

            byte[] encoded = Vp9.packFrame(seq, vp9, Json.asLong(c.get("t_ms")));
            assertEquals(expWire, TestSupport.toHex(encoded), desc + ": wire_hex");

            Vp9Fixtures.V2Frame decoded = Vp9Fixtures.decodeV2Frame(encoded);
            assertEquals(Json.asLong(c.get("t_ms")).longValue(), decoded.tMs());
            assertEquals(seq, decoded.seq(), desc + ": decoded seq");
            assertArrayEquals(vp9, decoded.vp9(), desc + ": decoded vp9");
        }

        for (Object item : Json.asList(root.get("invalid_wire_cases"))) {
            Map<String, Object> c = Json.asMap(item);
            String desc = Json.asString(c.get("description"));
            byte[] wire = TestSupport.fromHex(Json.asString(c.get("wire_hex")));
            SpanException ex = assertThrows(SpanException.class, () -> Vp9Fixtures.decodeV2Frame(wire),
                    desc + ": expected INVALID_VP9");
            assertEquals(SpanException.ErrorCode.INVALID_VP9, ex.code(), desc);
        }

        byte[] kf = Vp9Fixtures.syntheticKeyframe(1280, 720, new byte[]{1, 2, 3});
        Vp9.Vp9FrameInfo kfInfo = Vp9.parseHeader(kf);
        assertTrue(kfInfo.isKeyframe());
        assertEquals(1280, kfInfo.width());
        assertEquals(720, kfInfo.height());
        assertFalse(Vp9.isKeyframe(Vp9Fixtures.syntheticDelta(new byte[]{4, 5})));
    }

    @Test
    void reservedFrameDoesNotCreateReplayGap() {
        var replay = new ReplayBuffer(1048576, 1);
        byte[] key = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{1});
        replay.push(key);
        replay.applyServerAck(1);
        var queued = replay.reserve(key, 100);
        assertTrue(replay.resume(1).isEmpty());
        replay.retain(queued);
        assertEquals(100L, replay.resume(1).get(0).tMs());
    }

    private void verifyReplayBufferSpec(Map<String, Object> root) {
        List<Object> cases = Json.asList(root.get("cases"));
        byte[] kf = Vp9Fixtures.syntheticKeyframe(640, 360, new byte[]{0x11});
        byte[] delta = Vp9Fixtures.syntheticDelta(new byte[]{0x22});

        for (Object item : cases) {
            Map<String, Object> c = Json.asMap(item);
            String desc = Json.asString(c.get("description"));
            int maxBytes = Json.asInt(c.get("max_bytes"));
            int maxFrames = Json.asInt(c.get("max_frames"));
            ReplayBuffer buf = new ReplayBuffer(maxBytes, maxFrames);

            for (Object stepObj : Json.asList(c.get("steps"))) {
                Map<String, Object> step = Json.asMap(stepObj);
                String op = Json.asString(step.get("op"));
                switch (op) {
                    case "push_keyframe" -> assertEquals(Json.asLong(step.get("expect_seq")), buf.push(kf), desc);
                    case "push_delta" -> {
                        if (Boolean.TRUE.equals(Json.asBoolean(step.get("expect_error")))) {
                            SpanException ex = assertThrows(SpanException.class, () -> buf.push(delta), desc);
                            assertEquals(SpanException.ErrorCode.INVALID_VP9, ex.code(), desc);
                        } else {
                            assertEquals(Json.asLong(step.get("expect_seq")), buf.push(delta), desc);
                        }
                    }
                    case "apply_server_ack" -> {
                        buf.applyServerAck(Json.asLong(step.get("seq")));
                        assertEquals(TestSupport.toLongList(Json.asList(step.get("expect_seqs"))),
                                buf.bufferedSeqs(), desc);
                    }
                    case "resume", "frames_from" -> {
                        long seq = Json.asLong(step.get("seq"));
                        if (Boolean.TRUE.equals(Json.asBoolean(step.get("expect_error")))) {
                            var gap = assertThrows(SpanException.class, () -> buf.resume(seq));
                            assertEquals(SpanException.ErrorCode.TRANSPORT, gap.code());
                            continue;
                        }
                        var frames = op.equals("resume") ? buf.resume(seq) : buf.framesFrom(seq);
                        List<Long> got = frames.stream().map(ReplayBuffer.BufferedFrame::seq).toList();
                        assertEquals(TestSupport.toLongList(Json.asList(step.get("expect_seqs"))), got, desc);
                    }
                    case "record_result" -> {
                        buf.recordResultReceived(Json.asLong(step.get("seq")));
                        assertEquals(Json.asLong(step.get("expect_client_ack")), buf.clientAck(), desc);
                    }
                    default -> fail("Unknown replay_buffer op: " + op);
                }
            }
        }
    }

    private void verifyCloseCodesSpec(Map<String, Object> root) {
        List<Object> cases = Json.asList(root.get("cases"));
        assertFalse(cases.isEmpty(), "missing close code cases");

        for (Object item : cases) {
            Map<String, Object> c = Json.asMap(item);
            int code = Json.asInt(c.get("code"));
            String expAction = Json.asString(c.get("action"));
            boolean expRetryable = Boolean.TRUE.equals(Json.asBoolean(c.get("retryable")));

            CloseCodes.CloseAction actual = CloseCodes.classify(code);
            assertEquals(expAction, actual.wireName(), "close code " + code);
            assertEquals(expRetryable, actual.isRetryable(), "close code " + code + " retryable");
            assertEquals(expRetryable, CloseCodes.isRetryable(code), "isRetryable(" + code + ")");
        }
    }

    private void verifyHttpErrorsSpec(Map<String, Object> root) {
        List<Object> cases = Json.asList(root.get("cases"));
        assertFalse(cases.isEmpty(), "empty HTTP error spec");

        for (Object item : cases) {
            Map<String, Object> c = Json.asMap(item);
            int status = Json.asInt(c.get("status"));
            String bodyCode = Json.asString(c.get("body_code"));
            String expectedType = Json.asString(c.get("error_type"));
            boolean expectedRetryable = Boolean.TRUE.equals(Json.asBoolean(c.get("retryable")));

            String body = Json.stringify(Map.of("error", bodyCode, "message", "test " + bodyCode));
            SpanException ex = SpanException.fromHttp(status, body);
            assertEquals(status, ex.httpStatus(), "status for " + bodyCode);
            assertEquals(expectedType, ex.code().wireName(), "error_type for HTTP " + status + " / " + bodyCode);
            assertEquals(expectedRetryable, ex.isRetryable(), "retryable for HTTP " + status + " / " + bodyCode);

            // Also verify status-only mapping with non-JSON body.
            SpanException statusOnly = SpanException.fromHttp(status, "plain text error");
            assertEquals(expectedType, statusOnly.code().wireName(), "status-only error_type for HTTP " + status);
            assertEquals(expectedRetryable, statusOnly.isRetryable(), "status-only retryable for HTTP " + status);
        }
    }

    private void verifyQuestionsSpec(Map<String, Object> root) {
        List<Object> validCases = Json.asList(root.get("valid_cases"));
        assertFalse(validCases.isEmpty());
        for (Object item : validCases) {
            Map<String, Object> c = Json.asMap(item);
            String desc = Json.asString(c.get("description"));
            Map<String, Object> qMap = Json.asMap(c.get("question"));
            Protocol.Question q = Protocol.Question.fromMap(qMap);
            q.validate();
            // Round-trip serialization must match canonical JSON structure.
            assertTrue(TestSupport.sameJson(q.toMap(), qMap),
                    desc + ": round-trip mismatch: " + Json.stringify(q.toMap()) + " vs " + Json.stringify(qMap));
        }

        List<Object> invalidCases = Json.asList(root.get("invalid_cases"));
        assertFalse(invalidCases.isEmpty());
        for (Object item : invalidCases) {
            Map<String, Object> c = Json.asMap(item);
            String desc = Json.asString(c.get("description"));
            Map<String, Object> qMap = Json.asMap(c.get("question"));
            SpanException ex = assertThrows(SpanException.class, () -> {
                Protocol.Question q = Protocol.Question.fromMap(qMap);
                q.validate();
            }, desc + ": expected INVALID_CONFIG");
            assertEquals(SpanException.ErrorCode.INVALID_CONFIG, ex.code(), desc);
        }
    }

    private void verifyStateMachineSpec(Map<String, Object> root) {
        List<Object> specStates = Json.asList(root.get("states"));
        List<String> actualStates = Arrays.stream(SpanStream.State.values())
                .map(SpanStream.State::wireName)
                .toList();
        assertEquals(specStates, actualStates, "SpanStream.State must match state_machine.json states");

        Map<String, Object> timeouts = Json.asMap(root.get("timeouts_s"));
        assertEquals(Json.asLong(timeouts.get("http_request")), SpanClient.HTTP_REQUEST_TIMEOUT.toSeconds(), "http_request timeout");
        assertEquals(Json.asLong(timeouts.get("ws_connect")), SpanClient.WS_CONNECT_TIMEOUT.toSeconds(), "ws_connect timeout");
        assertEquals(Json.asLong(timeouts.get("end_drain")), SpanStream.END_DRAIN_TIMEOUT_SECONDS, "end_drain timeout");
        assertEquals(Json.asLong(timeouts.get("ack_interval")), SpanStream.ACK_INTERVAL_SECONDS, "ack_interval timeout");
        assertEquals(Json.asLong(timeouts.get("default_hold_seconds")), Protocol.DEFAULT_HOLD_SECONDS, "default_hold_seconds");

        Map<String, Object> limits = Json.asMap(root.get("limits"));
        assertEquals(Json.asInt(limits.get("max_result_queue")), SpanStream.MAX_RESULT_QUEUE, "max_result_queue");
        assertEquals(Json.asInt(limits.get("max_event_queue")), SpanStream.MAX_EVENT_QUEUE, "max_event_queue");
        assertEquals(Json.asInt(limits.get("ack_every_results")), SpanStream.ACK_EVERY_RESULTS);
        assertEquals(Json.asInt(limits.get("max_outbound_queue")), SpanStream.MAX_OUTBOUND_QUEUE, "max_outbound_queue");

        List<Long> retryStatuses = TestSupport.toLongList(Json.asList(root.get("http_retry_statuses")));
        List<Long> actualRetryStatuses = new ArrayList<>();
        for (int status = 400; status <= 599; status++) {
            if (SpanException.isRetryableHttpStatus(status)) {
                actualRetryStatuses.add((long) status);
            }
        }
        assertEquals(retryStatuses, actualRetryStatuses, "http_retry_statuses must match spec");
    }
}
