package ai.respan.span03;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Span-03 v2 HTTP and WebSocket wire protocol models.
 */
public final class Protocol {
    public static final String DEFAULT_BASE_URL = "https://gateway.respan.ai";
    public static final String DEFAULT_MODEL = "span-03";
    public static final int DEFAULT_RES = 640;
    public static final long DEFAULT_HOLD_SECONDS = 60L;
    public static final int MIN_CHOICE_OPTIONS = 2;
    public static final int MAX_CHOICE_OPTIONS = 32;

    private Protocol() {}

    /**
     * Supported Span-03 v2 question and answer kinds.
     */
    public enum Kind {
        YES_NO,
        COUNT,
        CHOICE,
        POINTS,
        BOXES,
        MOMENT
    }

    /**
     * Normalized {@code [0..1]} 2D point with confidence score.
     */
    public record Point(double x, double y, double score) {
        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("x", x);
            m.put("y", y);
            m.put("score", score);
            return m;
        }

        public static Point fromMap(Map<String, Object> map) {
            double x = requireDouble(map, "x");
            double y = requireDouble(map, "y");
            double score = optionalDouble(map, "score", 0.0);
            return new Point(x, y, score);
        }
    }

    /**
     * Normalized {@code [0..1]} bounding box with confidence score.
     */
    public record Rect(double x0, double y0, double x1, double y1, double score) {
        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("x0", x0);
            m.put("y0", y0);
            m.put("x1", x1);
            m.put("y1", y1);
            m.put("score", score);
            return m;
        }

        public static Rect fromMap(Map<String, Object> map) {
            double x0 = requireDouble(map, "x0");
            double y0 = requireDouble(map, "y0");
            double x1 = requireDouble(map, "x1");
            double y1 = requireDouble(map, "y1");
            double score = optionalDouble(map, "score", 0.0);
            return new Rect(x0, y0, x1, y1, score);
        }
    }

    /**
     * Patch heatmap grid ({@code w * h} bytes, row-major, base64-encoded on the JSON wire).
     */
    public record Heatmap(int w, int h, byte[] cells) {
        public Heatmap {
            cells = cells != null ? cells.clone() : new byte[0];
        }

        @Override
        public byte[] cells() {
            return cells.clone();
        }

        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("w", w);
            m.put("h", h);
            m.put("cells", Base64.getEncoder().encodeToString(cells));
            return m;
        }

        public static Heatmap fromMap(Map<String, Object> map) {
            Integer w = Json.asInt(map.get("w"));
            Integer h = Json.asInt(map.get("h"));
            String b64 = Json.asString(map.get("cells"));
            if (w == null || h == null || b64 == null) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                        "invalid heatmap object");
            }
            try {
                byte[] decoded = Base64.getDecoder().decode(b64);
                return new Heatmap(w, h, decoded);
            } catch (IllegalArgumentException e) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                        "invalid base64 in heatmap cells", e);
            }
        }
    }

    /**
     * One question declared in {@code POST /v1/streams}.
     */
    public static final class Question {
        private final String id;
        private final String text;
        private final Kind kind;
        private final List<String> options;
        private final boolean heatmap;
        private final boolean anonymous;

        private Question(String id, String text, Kind kind, List<String> options, boolean heatmap) {
            this(id, text, kind, options, heatmap, false);
        }

        private Question(String id, String text, Kind kind, List<String> options, boolean heatmap, boolean anonymous) {
            this.id = id;
            this.anonymous = anonymous;
            this.text = text;
            this.kind = kind;
            this.options = options == null ? List.of() : Collections.unmodifiableList(new ArrayList<>(options));
            this.heatmap = heatmap;
        }

        // Only the shorthand factories opt in to generated IDs. A missing wire ID stays invalid.
        private static Question anonymous(String text, Kind kind, List<String> options, boolean heatmap) {
            return new Question(null, text, kind, options, heatmap, true);
        }

        public static Question yesNo(String text) {
            return anonymous(text, Kind.YES_NO, null, false);
        }

        public static Question yesNo(String id, String text) {
            return new Question(id, text, Kind.YES_NO, null, false);
        }

        public static Question count(String text) {
            return anonymous(text, Kind.COUNT, null, false);
        }

        public static Question count(String id, String text) {
            return new Question(id, text, Kind.COUNT, null, false);
        }

        public static Question choice(String text, List<String> options) {
            return anonymous(text, Kind.CHOICE, options, false);
        }

        public static Question choice(String id, String text, List<String> options) {
            return new Question(id, text, Kind.CHOICE, options, false);
        }

        public static Question choice(String id, String text, String... options) {
            return choice(id, text, options == null ? List.of() : Arrays.asList(options));
        }

        public static Question points(String text) {
            return points(text, false);
        }

        public static Question points(String text, boolean heatmap) {
            return anonymous(text, Kind.POINTS, null, heatmap);
        }

        public static Question points(String id, String text) {
            return points(id, text, false);
        }

        public static Question points(String id, String text, boolean heatmap) {
            return new Question(id, text, Kind.POINTS, null, heatmap);
        }

        public static Question boxes(String text) {
            return boxes(text, false);
        }

        public static Question boxes(String text, boolean heatmap) {
            return anonymous(text, Kind.BOXES, null, heatmap);
        }

        public static Question boxes(String id, String text) {
            return boxes(id, text, false);
        }

        public static Question boxes(String id, String text, boolean heatmap) {
            return new Question(id, text, Kind.BOXES, null, heatmap);
        }

        public static Question moment(String text) {
            return anonymous(text, Kind.MOMENT, null, false);
        }

        public static Question moment(String id, String text) {
            return new Question(id, text, Kind.MOMENT, null, false);
        }

        /** Null for an anonymous question until a StreamConfig assigns it an ID. */
        public String id() {
            return id;
        }

        public String text() {
            return text;
        }

        public Kind kind() {
            return kind;
        }

        public List<String> options() {
            return options;
        }

        public boolean heatmap() {
            return heatmap;
        }

        public void validate() {
            if (id == null || id.trim().isEmpty()) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "question id must not be empty");
            }
            if (text == null || text.trim().isBlank()) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "question '" + id + "' text must not be empty");
            }
            if (kind == null) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "question '" + id + "' kind must not be null");
            }
            if (kind == Kind.CHOICE) {
                if (options.size() < MIN_CHOICE_OPTIONS || options.size() > MAX_CHOICE_OPTIONS) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "choice question '" + id + "' requires " + MIN_CHOICE_OPTIONS + ".."
                                    + MAX_CHOICE_OPTIONS + " non-empty options");
                }
                Set<String> seenOpts = new HashSet<>();
                for (String opt : options) {
                    if (opt == null || opt.trim().isBlank()) {
                        throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                                "choice question '" + id + "' contains an empty option");
                    }
                    if (!seenOpts.add(opt)) {
                        throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                                "choice question '" + id + "' contains duplicate option '" + opt + "'");
                    }
                }
            }
        }

        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("id", id);
            m.put("text", text);
            switch (kind) {
                case YES_NO -> m.put("type", "yes_no");
                case COUNT -> m.put("type", "count");
                case MOMENT -> m.put("type", "moment");
                case CHOICE -> {
                    Map<String, Object> t = new LinkedHashMap<>();
                    t.put("choice", options);
                    m.put("type", t);
                }
                case POINTS -> {
                    Map<String, Object> inner = new LinkedHashMap<>();
                    inner.put("heatmap", heatmap);
                    Map<String, Object> t = new LinkedHashMap<>();
                    t.put("points", inner);
                    m.put("type", t);
                }
                case BOXES -> {
                    Map<String, Object> inner = new LinkedHashMap<>();
                    inner.put("heatmap", heatmap);
                    Map<String, Object> t = new LinkedHashMap<>();
                    t.put("boxes", inner);
                    m.put("type", t);
                }
            }
            return m;
        }

        public static Question fromMap(Map<String, Object> map) {
            String id = Json.asString(map.get("id"));
            String text = Json.asString(map.get("text"));
            Object typeObj = map.get("type");
            if (typeObj instanceof String s) {
                return switch (s) {
                    case "yes_no" -> yesNo(id, text);
                    case "count" -> count(id, text);
                    case "moment" -> moment(id, text);
                    case "points" -> points(id, text, false);
                    case "boxes" -> boxes(id, text, false);
                    default -> throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "unknown question type: " + s);
                };
            }
            if (typeObj instanceof Map<?, ?> rawMap) {
                Map<String, Object> tmap = Json.asMap(rawMap);
                if (tmap.size() != 1) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "question type must contain exactly one kind");
                }
                if (tmap.containsKey("choice")) {
                    List<Object> arr = Json.asList(tmap.get("choice"));
                    if (arr == null) {
                        throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                                "choice type requires an array of options");
                    }
                    List<String> opts = new ArrayList<>(arr.size());
                    for (Object o : arr) {
                        String s = Json.asString(o);
                        if (s == null) {
                            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                                    "choice option must be a string");
                        }
                        opts.add(s);
                    }
                    return choice(id, text, opts);
                }
                if (tmap.containsKey("points") || tmap.containsKey("boxes")) {
                    boolean isPoint = tmap.containsKey("points");
                    Map<String, Object> inner = Json.asMap(tmap.get(isPoint ? "points" : "boxes"));
                    if (inner == null || !(inner.get("heatmap") instanceof Boolean heatmap)) {
                        throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                                "location question requires a boolean heatmap flag");
                    }
                    return isPoint ? points(id, text, heatmap) : boxes(id, text, heatmap);
                }
            }
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                    "invalid question type for '" + id + "'");
        }

        public static List<Question> listFromJson(String questionsJson) {
            List<Object> arr = Json.parseArray(questionsJson);
            List<Question> out = new ArrayList<>(arr.size());
            for (Object item : arr) {
                Map<String, Object> m = Json.asMap(item);
                if (m == null) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "question entry must be a JSON object");
                }
                out.add(fromMap(m));
            }
            return out;
        }
    }

    /**
     * {@code POST /v1/streams} request payload.
     */
    public static final class StreamConfig {
        private final String model;
        private final int res;
        private final List<Question> questions;
        private final Map<String, Integer> answersPerS;
        private final Map<String, Object> metadata;

        public StreamConfig(
                String model,
                int res,
                List<Question> questions,
                Map<String, Integer> answersPerS,
                Map<String, Object> metadata
        ) {
            this.model = model != null ? model : DEFAULT_MODEL;
            this.res = res;
            this.questions = assignIds(questions);
            this.answersPerS = answersPerS == null ? Map.of() : Map.copyOf(answersPerS);
            this.metadata = metadata == null ? Map.of() : Collections.unmodifiableMap(new LinkedHashMap<>(metadata));
        }

        private static List<Question> assignIds(List<Question> questions) {
            if (questions == null) return List.of();
            var result = new ArrayList<>(questions);
            // Reserve later explicit IDs before assigning any anonymous ones.
            Set<String> reserved = new HashSet<>();
            for (Question q : result) {
                if (q == null) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "question must not be null");
                }
                if (!q.anonymous) reserved.add(q.id);
            }
            int next = 1;
            for (int i = 0; i < result.size(); i++) {
                Question q = result.get(i);
                if (!q.anonymous) continue;
                String id;
                do {
                    id = "q" + next++;
                } while (reserved.contains(id));
                result.set(i, new Question(id, q.text, q.kind, q.options, q.heatmap));
            }
            return Collections.unmodifiableList(result);
        }

        public static StreamConfig of(List<Question> questions) {
            return new StreamConfig(DEFAULT_MODEL, DEFAULT_RES, questions, Map.of(), Map.of());
        }

        public static StreamConfig of(Question... questions) {
            return of(questions == null ? List.of() : Arrays.asList(questions));
        }

        public StreamConfig withModel(String model) {
            return new StreamConfig(model, res, questions, answersPerS, metadata);
        }

        public StreamConfig withRes(int res) {
            return new StreamConfig(model, res, questions, answersPerS, metadata);
        }

        /** @hidden */
        public StreamConfig withAnswersPerS(Map<String, Integer> answersPerS) {
            return new StreamConfig(model, res, questions, answersPerS, metadata);
        }

        public StreamConfig withMetadata(Map<String, Object> metadata) {
            return new StreamConfig(model, res, questions, answersPerS, metadata);
        }

        public String model() {
            return model;
        }

        public int res() {
            return res;
        }

        public List<Question> questions() {
            return questions;
        }

        /** @hidden */
        public Map<String, Integer> answersPerS() {
            return answersPerS;
        }

        public Map<String, Object> metadata() {
            return metadata;
        }

        public void validate() {
            if (model == null || model.trim().isEmpty()) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "model must not be empty");
            }
            for (var entry : answersPerS.entrySet()) {
                if (!Set.of("yes_no", "count", "choice", "points", "boxes", "moment").contains(entry.getKey())
                        || entry.getValue() < 0 || entry.getValue() > 255) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "invalid per-kind rates");
                }
            }
            if (res <= 0 || res > 65535) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "res must be in 1..65535");
            }
            if (questions.isEmpty()) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "at least one question is required");
            }
            Set<String> seen = new HashSet<>();
            for (Question q : questions) {
                q.validate();
                if (!seen.add(q.id())) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "duplicate question id '" + q.id() + "'");
                }
            }
        }

        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("model", model);
            m.put("res", res);
            List<Map<String, Object>> qs = new ArrayList<>(questions.size());
            for (Question q : questions) {
                qs.add(q.toMap());
            }
            m.put("questions", qs);
            if (!answersPerS.isEmpty()) m.put("answers_per_s", answersPerS);
            if (!metadata.isEmpty()) {
                m.put("metadata", metadata);
            }
            return m;
        }

        public String toJson() {
            return Json.stringify(toMap());
        }

        public static StreamConfig fromJson(String json) {
            return fromMap(Json.parseObject(json));
        }

        public static StreamConfig fromMap(Map<String, Object> map) {
            Integer res = Json.asInt(map.getOrDefault("res", DEFAULT_RES));
            if ((map.containsKey("model") && !(map.get("model") instanceof String)) || res == null) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "invalid model or res");
            }
            String model = Json.asString(map.get("model"));
            if (model == null) model = DEFAULT_MODEL;
            Map<String, Integer> aps = new LinkedHashMap<>();
            if (map.containsKey("answers_per_s")) {
                Map<String, Object> rates = Json.asMap(map.get("answers_per_s"));
                if (rates == null) throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "invalid rates");
                for (var entry : rates.entrySet()) {
                    Integer n = Json.asInt(entry.getValue());
                    if (!(entry.getValue() instanceof Number number) || n == null || n != number.doubleValue()) {
                        throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "invalid rate");
                    }
                    aps.put(entry.getKey(), n);
                }
            }
            List<Object> qArr = Json.asList(map.get("questions"));
            List<Question> qs = new ArrayList<>();
            if (qArr != null) {
                for (Object item : qArr) {
                    Map<String, Object> qm = Json.asMap(item);
                    if (qm == null) {
                        throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                                "question must be a JSON object");
                    }
                    qs.add(Question.fromMap(qm));
                }
            }
            Map<String, Object> meta = Json.asMap(map.getOrDefault("metadata", Map.of()));
            if (meta == null) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "metadata must be an object");
            }
            return new StreamConfig(
                    model,
                    res,
                    qs,
                    aps,
                    meta
            );
        }
    }

    /**
     * {@code POST /v1/streams} HTTP 201 response.
     */
    public record CreateStreamResponse(String id, String wsUrl, String token, double holdSeconds) {
        @Override
        public String toString() {
            return "CreateStreamResponse[id=" + id + ", holdSeconds=" + holdSeconds + "]";
        }

        public static CreateStreamResponse fromJson(String json) {
            return fromMap(Json.parseObject(json));
        }

        static boolean validId(String id) {
            return id != null && !id.isBlank() && !id.equals(".") && !id.equals("..");
        }

        public static CreateStreamResponse fromMap(Map<String, Object> map) {
            String id = Json.asString(map.get("id"));
            String wsUrl = Json.asString(map.get("ws_url"));
            String token = Json.asString(map.get("token"));
            Double hold = Json.asDouble(map.get("hold_seconds"));
            if (map.containsKey("hold_seconds") && (hold == null || hold < 0)) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "invalid hold_seconds");
            }
            if (!validId(id) || wsUrl == null || token == null || token.isBlank()) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                        "invalid create_stream response: missing id, ws_url, or token");
            }
            if (wsUrl.isBlank()) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "invalid ws_url");
            }
            return new CreateStreamResponse(id, wsUrl, token, hold != null ? hold : DEFAULT_HOLD_SECONDS);
        }
    }

    /**
     * {@code GET /v1/streams/{id}} response.
     */
    public record StreamStatus(
            String id,
            String status,
            Long lastSeqIn,
            Long lastResultOut,
            Double delayMs,
            Double elapsedS
    ) {
        public static StreamStatus fromJson(String json) {
            return fromMap(Json.parseObject(json));
        }

        public static StreamStatus fromMap(Map<String, Object> map) {
            String id = Json.asString(map.get("id"));
            if (id == null) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                        "invalid get_stream response: missing id");
            }
            return new StreamStatus(
                    id,
                    Json.asString(map.get("status")),
                    Json.asLong(map.get("last_seq_in")),
                    Json.asLong(map.get("last_result_out")),
                    Json.asDouble(map.get("delay_ms")),
                    Json.asDouble(map.get("elapsed_s"))
            );
        }
    }

    /**
     * One question's answer on a single frame.
     */
    public sealed interface Answer {
        String question();
        Kind kind();
        Object value();
        double confidence();
        Heatmap heatmap();

        record YesNo(String question, Boolean value, double confidence, Heatmap heatmap) implements Answer {
            public YesNo {
                Objects.requireNonNull(question, "question");
                Objects.requireNonNull(value, "value");
            }

            @Override public Kind kind() { return Kind.YES_NO; }
        }

        record Choice(String question, String value, double confidence, Heatmap heatmap) implements Answer {
            public Choice {
                Objects.requireNonNull(question, "question");
                Objects.requireNonNull(value, "value");
            }

            @Override public Kind kind() { return Kind.CHOICE; }
        }

        record Count(String question, Double value, double confidence, Heatmap heatmap) implements Answer {
            public Count {
                Objects.requireNonNull(question, "question");
                Objects.requireNonNull(value, "value");
            }

            @Override public Kind kind() { return Kind.COUNT; }
        }

        record Moment(String question, Boolean value, double confidence, Heatmap heatmap) implements Answer {
            public Moment {
                Objects.requireNonNull(question, "question");
                Objects.requireNonNull(value, "value");
            }

            @Override public Kind kind() { return Kind.MOMENT; }
        }

        record Points(String question, List<Point> value, double confidence, Heatmap heatmap) implements Answer {
            public Points {
                Objects.requireNonNull(question, "question");
                value = List.copyOf(value);
            }

            @Override public Kind kind() { return Kind.POINTS; }
        }

        record Boxes(String question, List<Rect> value, double confidence, Heatmap heatmap) implements Answer {
            public Boxes {
                Objects.requireNonNull(question, "question");
                value = List.copyOf(value);
            }

            @Override public Kind kind() { return Kind.BOXES; }
        }

        public static Answer yesNo(String question, boolean value, double confidence) {
            return new YesNo(question, value, confidence, null);
        }

        public static Answer count(String question, double value, double confidence) {
            return new Count(question, value, confidence, null);
        }

        public static Answer choice(String question, String value, double confidence) {
            return new Choice(question, value, confidence, null);
        }

        public static Answer points(String question, List<Point> points, double confidence, Heatmap heatmap) {
            return new Points(question, points == null ? List.of() : points, confidence, heatmap);
        }

        public static Answer boxes(String question, List<Rect> boxes, double confidence, Heatmap heatmap) {
            return new Boxes(question, boxes == null ? List.of() : boxes, confidence, heatmap);
        }

        public static Answer moment(String question, boolean fired, double confidence) {
            return new Moment(question, fired, confidence, null);
        }

        default Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("question", question());
            Object wireValue = switch (kind()) {
                case POINTS -> ((Points) this).value().stream().map(Point::toMap).toList();
                case BOXES -> ((Boxes) this).value().stream().map(Rect::toMap).toList();
                default -> value();
            };
            m.put("value", Map.of(kind().name().toLowerCase(java.util.Locale.ROOT), wireValue));
            m.put("confidence", confidence());
            m.put("heatmap", heatmap() != null ? heatmap().toMap() : null);
            return m;
        }

        public static Answer fromMap(Map<String, Object> map) {
            String q = Json.asString(map.get("question"));
            if (q == null || q.isEmpty()) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "answer missing question");
            }
            Double conf = Json.asDouble(map.get("confidence"));
            if (conf == null) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "missing or invalid confidence");
            }
            Heatmap hm = null;
            if (map.containsKey("heatmap") && map.get("heatmap") != null) {
                Map<String, Object> hmMap = Json.asMap(map.get("heatmap"));
                if (hmMap == null) {
                    throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                            "answer '" + q + "' heatmap must be an object or null");
                }
                hm = Heatmap.fromMap(hmMap);
            }

            Map<String, Object> valMap = Json.asMap(map.get("value"));
            if (valMap == null || valMap.size() != 1) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                        "answer '" + q + "' missing tagged value object");
            }
            if (valMap.containsKey("yes_no")) {
                Boolean b = Json.asBoolean(valMap.get("yes_no"));
                if (b == null) {
                    throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                            "answer '" + q + "' yes_no value must be a boolean");
                }
                return new YesNo(q, b, conf, hm);
            }
            if (valMap.containsKey("count")) {
                Double v = Json.asDouble(valMap.get("count"));
                if (v == null) {
                    throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                            "answer '" + q + "' count value must be a number");
                }
                return new Count(q, v, conf, hm);
            }
            if (valMap.containsKey("choice")) {
                String s = Json.asString(valMap.get("choice"));
                if (s == null) {
                    throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                            "answer '" + q + "' choice value must be a string");
                }
                return new Choice(q, s, conf, hm);
            }
            if (valMap.containsKey("moment")) {
                Boolean b = Json.asBoolean(valMap.get("moment"));
                if (b == null) {
                    throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                            "answer '" + q + "' moment value must be a boolean");
                }
                return new Moment(q, b, conf, hm);
            }
            if (valMap.containsKey("points")) {
                List<Object> arr = Json.asList(valMap.get("points"));
                if (arr == null) {
                    throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                            "answer '" + q + "' points value must be an array");
                }
                List<Point> pts = new ArrayList<>(arr.size());
                for (Object o : arr) {
                    Map<String, Object> pm = Json.asMap(o);
                    if (pm == null) {
                        throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                                "answer '" + q + "' point entry must be an object");
                    }
                    pts.add(Point.fromMap(pm));
                }
                return new Points(q, pts, conf, hm);
            }
            if (valMap.containsKey("boxes")) {
                List<Object> arr = Json.asList(valMap.get("boxes"));
                if (arr == null) {
                    throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                            "answer '" + q + "' boxes value must be an array");
                }
                List<Rect> rects = new ArrayList<>(arr.size());
                for (Object o : arr) {
                    Map<String, Object> rm = Json.asMap(o);
                    if (rm == null) {
                        throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                                "answer '" + q + "' box entry must be an object");
                    }
                    rects.add(Rect.fromMap(rm));
                }
                return new Boxes(q, rects, conf, hm);
            }
            throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                    "unknown answer value variant for '" + q + "': " + valMap.keySet());
        }
    }

    /**
     * One received frame result exposed to callers.
     */
    public record FrameResult(
            long seq,
            double t,
            List<Answer> answers,
            String error,
            double latencyMs,
            Long clientSeq
    ) {
        public FrameResult(long seq, double t, List<Answer> answers, String error, double latencyMs) {
            this(seq, t, answers, error, latencyMs, null);
        }

        public FrameResult {
            answers = answers == null ? List.of() : List.copyOf(answers);
        }

        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("seq", seq);
            m.put("t", t);
            List<Map<String, Object>> list = new ArrayList<>(answers.size());
            for (Answer a : answers) list.add(a.toMap());
            m.put("answers", list);
            m.put("error", error);
            m.put("latency_ms", latencyMs);
            if (clientSeq != null) m.put("client_seq", clientSeq);
            return m;
        }

        public String toJson() {
            return Json.stringify(toMap());
        }

        public static FrameResult fromJson(String json) {
            return fromMap(Json.parseObject(json));
        }

        public static FrameResult fromMap(Map<String, Object> map) {
            Long seq = Json.asLong(map.get("seq"));
            if (seq == null || seq < 0L) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "FrameResult missing or invalid seq");
            }
            double t = optionalDouble(map, "t", 0.0);
            double latency = optionalDouble(map, "latency_ms", 0.0);
            Object errObj = map.get("error");
            String err = errObj == null ? null : (errObj instanceof String s ? s : Json.stringify(errObj));
            List<Answer> answers = new ArrayList<>();
            if (map.get("answers") == null && err == null) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "result requires answers or error");
            }
            if (map.get("answers") != null) {
                List<Object> rawAnswers = Json.asList(map.get("answers"));
                if (rawAnswers == null) {
                    throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                            "FrameResult answers must be an array");
                }
                for (Object item : rawAnswers) {
                    Map<String, Object> am = Json.asMap(item);
                    if (am == null) {
                        throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                                "FrameResult answer entry must be an object");
                    }
                    answers.add(Answer.fromMap(am));
                }
            }
            Long input = Json.asLong(map.get("client_seq"));
            if (map.containsKey("client_seq") && (input == null || input < 0)) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL, "invalid client_seq");
            }
            return new FrameResult(seq, t, answers, err, latency, input);
        }
    }

    static String encodeClientAck(long seq) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("type", "ack");
        m.put("seq", seq);
        return Json.stringify(m);
    }

    static String encodeClientEnd() {
        return "{\"type\":\"end\"}";
    }

    private static double requireDouble(Map<String, Object> map, String key) {
        Double d = Json.asDouble(map.get(key));
        if (d == null) {
            throw new SpanException(SpanException.ErrorCode.PROTOCOL, "missing numeric field '" + key + "'");
        }
        return d;
    }

    private static double optionalDouble(Map<String, Object> map, String key, double defaultVal) {
        if (!map.containsKey(key) || map.get(key) == null) {
            return defaultVal;
        }
        Double d = Json.asDouble(map.get(key));
        if (d == null) {
            throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                    "field '" + key + "' must be a number");
        }
        return d;
    }
}
