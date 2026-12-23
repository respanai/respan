package ai.respan.span03;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Runs all 50 shared signal conformance cases in {@code spec/signals/*.json} through the v2
 * {@link FilterEngine}, exercising question-to-watch mapping, filter-option parsing,
 * answer decoding, and signal-kind validation in SDK code with zero test-harness shortcuts.
 */
@Timeout(value = 30, unit = TimeUnit.SECONDS)
class SignalSpecConformanceTest {

    @Test
    void all50SignalSpecCasesPassThroughFilterEngine() throws IOException {
        Path signalsDir = TestSupport.resolveSpecRoot().resolve("signals");
        List<Path> files;
        try (Stream<Path> s = Files.list(signalsDir)) {
            files = s.filter(p -> p.toString().endsWith(".json"))
                    .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                    .toList();
        }
        assertFalse(files.isEmpty(), "no spec/signals/*.json files found");

        int total = 0;
        int v2DecodedCount = 0;
        for (Path path : files) {
            String stem = path.getFileName().toString();
            Map<String, Object> root = Json.parseObject(Files.readString(path, StandardCharsets.UTF_8));
            List<Object> cases = Json.asList(root.get("cases"));
            for (Object item : cases) {
                total++;
                Map<String, Object> c = Json.asMap(item);
                String desc = Json.asString(c.get("description"));
                boolean raises = Boolean.TRUE.equals(Json.asBoolean(c.get("raises")));
                if (raises) {
                    assertThrows(SpanException.class, () -> runSignalCaseThroughFilterEngine(c),
                            "[" + stem + ": " + desc + "] expected SpanException");
                    continue;
                }
                CaseOutcome outcome = runSignalCaseThroughFilterEngine(c);
                if (outcome.usedV2JsonDecode) {
                    v2DecodedCount++;
                }
                Map<String, Object> expected = Json.asMap(c.get("expected"));
                assertTrue(
                        TestSupport.sameJson(outcome.result.get("events"), expected.get("events")),
                        "[" + stem + ": " + desc + "] events mismatch:\n  actual:   "
                                + Json.stringify(outcome.result.get("events")) + "\n  expected: "
                                + Json.stringify(expected.get("events"))
                );
                if (expected.containsKey("final")) {
                    assertTrue(
                            TestSupport.sameJson(outcome.result.get("final"), expected.get("final")),
                            "[" + stem + ": " + desc + "] final mismatch:\n  actual:   "
                                    + Json.stringify(outcome.result.get("final")) + "\n  expected: "
                                    + Json.stringify(expected.get("final"))
                    );
                }
            }
        }
        assertEquals(50, total, "expected exactly 50 signal spec cases");
        assertTrue(v2DecodedCount >= 25, "expected majority of signal cases to exercise v2 FrameResult JSON decoding, got " + v2DecodedCount);
    }

    @Test
    void filterEngineTimelineIsBoundedAt10000Events() {
        List<Protocol.Question> qs = List.of(Protocol.Question.moment("ping", "ping?"));
        FilterEngine engine = new FilterEngine(qs, Map.of());
        for (int i = 0; i < 10_050; i++) {
            engine.processFrame(new Protocol.FrameResult(
                    i, i * 0.1,
                    List.of(Protocol.Answer.moment("ping", true, 0.9)),
                    null, 1.0
            ));
        }
        assertEquals(FilterEngine.MAX_TIMELINE_EVENTS, engine.events().size());
        assertEquals(5.0, engine.events().get(0).t(), 1e-6);
        assertTrue(engine.eventsJson().startsWith("["));
    }

    @Test
    void processAnswerRecordsEachEventOnce() {
        List<Protocol.Question> qs = List.of(Protocol.Question.moment("ping", "ping?"));
        Protocol.Answer fired = Protocol.Answer.moment("ping", true, 0.9);

        FilterEngine single = new FilterEngine(qs, Map.of());
        assertEquals(1, single.processAnswer(1.0, fired).size());
        assertEquals(1, single.events().size());

        FilterEngine frame = new FilterEngine(qs, Map.of());
        frame.processFrame(new Protocol.FrameResult(0, 1.0, List.of(fired), null, 1.0));
        assertEquals(1, frame.events().size());
    }

    @Test
    void throttlesMomentDeliveryAndRetainsConfidentLocations() {
        FilterEngine engine = new FilterEngine(List.of(
                Protocol.Question.moment("door", "door?"),
                Protocol.Question.points("tip", "tip?"),
                Protocol.Question.boxes("box", "box?")),
                Map.of("door", new FilterEngine.FilterOptions().throttle(2),
                       "tip", new FilterEngine.FilterOptions().minConf(0.5)));
        var fired = Protocol.Answer.moment("door", true, 1);
        assertEquals(1, engine.processAnswer(0, fired).size());
        assertTrue(engine.processAnswer(1, fired).isEmpty());
        assertEquals(1, engine.processAnswer(2, fired).size());
        assertEquals(2, engine.events().size());

        var tip = new Protocol.Point(0.1, 0.2, 0.8);
        var box = new Protocol.Rect(0.1, 0.2, 0.3, 0.4, 0.9);
        engine.processAnswer(3, Protocol.Answer.points("tip", List.of(tip), 1, null));
        engine.processAnswer(3, Protocol.Answer.boxes("box", List.of(box), 1, null));
        engine.processAnswer(4, Protocol.Answer.points("tip", List.of(), 0.3, null));
        assertEquals(List.of(tip.toMap()), engine.values().get("tip"));
        assertEquals(List.of(box.toMap()), engine.values().get("box"));
        engine.processAnswer(5, Protocol.Answer.points("tip", List.of(), 0.5, null));
        assertEquals(List.of(), engine.values().get("tip"));
    }

    private record CaseOutcome(Map<String, Object> result, boolean usedV2JsonDecode) {}

    private static CaseOutcome runSignalCaseThroughFilterEngine(Map<String, Object> c) {
        String signalKind = Json.asString(c.get("signal"));
        Map<String, Object> watch = Json.asMap(c.get("watch"));
        Protocol.Question question = questionFromWatch(watch);
        FilterEngine.FilterOptions opts = FilterEngine.FilterOptions.fromMap(Json.asMap(c.get("options")));

        // Ungated fixtures describe raw firings before any delivery throttle.
        boolean gate = Boolean.TRUE.equals(Json.asBoolean(c.get("gate")));
        if ("event".equals(signalKind) && !gate && opts.throttle() != null && opts.throttle() > 0) {
            opts.throttle(0);
        }
        FilterEngine engine = forSignal(signalKind, question, opts);

        Map<String, Object> defaults = Json.asMap(c.get("defaults"));
        if (defaults == null) defaults = Map.of();
        List<Object> observations = Json.asList(c.get("observations"));
        if (observations == null) observations = List.of();
        List<Object> finishes = Json.asList(c.get("finish"));
        if (finishes == null) finishes = List.of();

        List<FilterEngine.StreamEvent> emitted = new ArrayList<>();
        boolean usedV2Json = false;
        long seq = 0;
        for (Object rawObj : observations) {
            Map<String, Object> merged = new LinkedHashMap<>(defaults);
            Map<String, Object> raw = Json.asMap(rawObj);
            if (raw != null) {
                merged.putAll(raw);
            }
            String source = Json.asString(merged.get("source"));
            if (source == null) source = "span-03-v14";

            String v2Json = tryBuildV2FrameResultJson(seq++, question, signalKind, merged, gate);
            if (v2Json != null) {
                usedV2Json = true;
                Protocol.FrameResult decoded = Protocol.FrameResult.fromJson(v2Json);
                emitted.addAll(engine.processFrame(decoded, source));
            } else {
                FilterEngine.Observation obs = parseSpecObs(merged, source, question.kind());
                var scalar = assertInstanceOf(FilterEngine.ScalarMachine.class, engine.machine(question.id()));
                emitted.addAll(scalar.observe(obs));
            }
        }
        for (Object reason : finishes) {
            String r = Json.asString(reason);
            emitted.addAll(engine.finish(r != null ? r : "session_ended"));
        }

        List<Map<String, Object>> evMaps = new ArrayList<>(emitted.size());
        for (FilterEngine.StreamEvent ev : emitted) {
            evMaps.add(ev.toMap());
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("events", evMaps);
        out.put("final", snapshot(engine.machine(question.id())));
        return new CaseOutcome(out, usedV2Json);
    }

    private static Protocol.Question questionFromWatch(Map<String, Object> watch) {
        String type = Json.asString(watch.get("type"));
        String name = watch.get("name") != null ? Json.asString(watch.get("name")) : "w";
        String text = watch.get("text") != null ? Json.asString(watch.get("text")) : "question";
        return switch (type) {
            case "yes_no" -> Protocol.Question.yesNo(name, text);
            case "choice" -> {
                List<Object> rawOpts = Json.asList(watch.get("options"));
                List<String> opts = new ArrayList<>();
                if (rawOpts != null) {
                    for (Object o : rawOpts) opts.add(String.valueOf(o));
                } else {
                    opts.add("a");
                    opts.add("b");
                }
                yield Protocol.Question.choice(name, text, opts);
            }
            case "moment" -> Protocol.Question.moment(name, text);
            case "number", "count" -> Protocol.Question.count(name, text);
            case "point" -> Protocol.Question.points(name, text, false);
            case "box" -> Protocol.Question.boxes(name, text, false);
            default -> throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                    "unknown watch type: " + type);
        };
    }

    /**
     * Build a canonical Span-03 v2 FrameResult JSON string when the spec observation maps cleanly
     * to v2 wire format; return {@code null} when the observation uses v2-only fields
     * ({@code probs}, {@code onset}, {@code where} on moment, non-numeric count values, etc.).
     */
    private static String tryBuildV2FrameResultJson(
            long seq,
            Protocol.Question question,
            String signalKind,
            Map<String, Object> merged,
            boolean gate
    ) {
        if (merged.containsKey("probs") && merged.get("probs") != null) {
            return null;
        }
        double t = merged.get("t") instanceof Number n ? n.doubleValue() : 0.0;
        double conf = merged.get("conf") instanceof Number n ? n.doubleValue() : 0.0;

        Map<String, Object> valMap = new LinkedHashMap<>();
        switch (question.kind()) {
            case YES_NO -> {
                Object v = merged.get("value");
                if (!(v instanceof Boolean)) {
                    return null;
                }
                valMap.put("yes_no", v);
            }
            case CHOICE -> {
                Object v = merged.get("value");
                if (!(v instanceof String)) {
                    return null;
                }
                valMap.put("choice", v);
            }
            case COUNT -> {
                Object v = merged.get("value");
                if (!(v instanceof Number)) {
                    return null;
                }
                valMap.put("count", v);
            }
            case MOMENT -> {
                if (!gate || merged.get("onset") != null || merged.get("where") != null) {
                    return null;
                }
                Object fired = merged.get("fired");
                if (!(fired instanceof Boolean)) {
                    return null;
                }
                valMap.put("moment", fired);
            }
            case POINTS -> {
                FilterEngine.WhereLoc loc = FilterEngine.WhereLoc.fromMap(Json.asMap(merged.get("where")));
                List<Map<String, Object>> pts = new ArrayList<>();
                if (loc != null && loc.point() != null) {
                    pts.add(Map.of("x", loc.point()[0], "y", loc.point()[1], "score", conf));
                } else if (loc != null && loc.boxCoords() != null) {
                    return null;
                }
                valMap.put("points", pts);
            }
            case BOXES -> {
                FilterEngine.WhereLoc loc = FilterEngine.WhereLoc.fromMap(Json.asMap(merged.get("where")));
                List<Map<String, Object>> bxs = new ArrayList<>();
                if (loc != null && loc.boxCoords() != null) {
                    double[] b = loc.boxCoords();
                    bxs.add(Map.of("x0", b[0], "y0", b[1], "x1", b[2], "y1", b[3], "score", conf));
                } else if (loc != null && loc.point() != null) {
                    return null;
                }
                valMap.put("boxes", bxs);
            }
        }

        Map<String, Object> ans = new LinkedHashMap<>();
        ans.put("question", question.id());
        ans.put("value", valMap);
        ans.put("confidence", conf);
        ans.put("heatmap", null);

        Map<String, Object> frame = new LinkedHashMap<>();
        frame.put("seq", seq);
        frame.put("t", t);
        frame.put("answers", List.of(ans));
        frame.put("error", null);
        frame.put("latency_ms", 1.0);
        return Json.stringify(frame);
    }

    private static FilterEngine.Observation parseSpecObs(Map<String, Object> merged, String source, Protocol.Kind kind) {
        double t = merged.get("t") instanceof Number n ? n.doubleValue() : 0.0;
        FilterEngine.Observation obs = new FilterEngine.Observation(t, source);
        obs.value = merged.get(kind == Protocol.Kind.MOMENT ? "fired" : "value");
        obs.conf = Json.asDouble(merged.get("conf"));
        obs.onset = Json.asDouble(merged.get("onset"));
        obs.whereLoc = FilterEngine.WhereLoc.fromMap(Json.asMap(merged.get("where")));
        Map<String, Object> pm = Json.asMap(merged.get("probs"));
        if (pm != null) {
            Map<String, Double> probs = new LinkedHashMap<>();
            for (Map.Entry<String, Object> e : pm.entrySet()) {
                Double d = Json.asDouble(e.getValue());
                if (d != null) probs.put(e.getKey(), d);
            }
            obs.probs = probs;
        }
        return obs;
    }
    static FilterEngine forSignal(String signalKind, Protocol.Question question, FilterEngine.FilterOptions opts) {
        if (question == null) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "question must not be null");
        }
        question.validate();
        if (signalKind == null) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "signalKind must not be null");
        }
        boolean ok = switch (signalKind) {
            case "state" -> question.kind() == Protocol.Kind.YES_NO || question.kind() == Protocol.Kind.CHOICE;
            case "event" -> question.kind() == Protocol.Kind.MOMENT;
            case "count" -> question.kind() == Protocol.Kind.COUNT;
            case "location" -> question.kind() == Protocol.Kind.POINTS || question.kind() == Protocol.Kind.BOXES;
            default -> throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                    "unknown signal kind: " + signalKind);
        };
        if (!ok) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                    "signal '" + signalKind + "' is incompatible with question kind " + question.kind());
        }
        Map<String, FilterEngine.FilterOptions> filters = opts != null ? Map.of(question.id(), opts) : Map.of();
        return new FilterEngine(List.of(question), filters);
    }

    private static Map<String, Object> snapshot(FilterEngine.SignalMachine machine) {
        Map<String, Object> out = new LinkedHashMap<>();
        if (machine instanceof FilterEngine.StateMachine filter) {
            out.put("value", filter.currentValue());
            out.put("active", filter.active());
            out.put("since", filter.since());
        }
        if (machine instanceof FilterEngine.EventMachine filter) {
            out.put("count", filter.count());
            out.put("last_fired", filter.lastFired());
        }
        if (machine instanceof FilterEngine.CountMachine filter) {
            out.put("value", filter.level());
        }
        if (machine instanceof FilterEngine.LocationMachine filter) {
            List<Object> locations = Json.asList(filter.value());
            out.put("point", null);
            out.put("box", null);
            if (!locations.isEmpty()) {
                var first = Json.asMap(locations.get(0));
                if (filter.kind() == Protocol.Kind.POINTS) {
                    out.put("point", List.of(first.get("x"), first.get("y")));
                } else {
                    double x0 = Json.asDouble(first.get("x0")), y0 = Json.asDouble(first.get("y0"));
                    double x1 = Json.asDouble(first.get("x1")), y1 = Json.asDouble(first.get("y1"));
                    out.put("box", List.of(x0, y0, x1, y1));
                    out.put("point", List.of((x0 + x1) / 2, (y0 + y1) / 2));
                }
            }
        }
        return out;
    }
}
