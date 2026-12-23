package ai.respan.span03;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Complete client-side 8-Filter perception engine (Filters + Events + Values + Timeline).
 *
 * <p>Implements the shared Span conformance specification ({@code spec/signals/*.json})
 * across all 8 canonical filter parameters ({@code debounce}, {@code hysteresis},
 * {@code throttle}, {@code timeout}, {@code window}, {@code deadband}, {@code integer},
 * {@code min_conf}) and all Span-03 v2 question kinds.
 */
public final class FilterEngine {
    public static final int MAX_TIMELINE_EVENTS = 10_000;
    private static final double EPSILON = 1e-6;

    /**
     * Per-question client-side filter configuration covering all 8 canonical parameters.
     */
    public static final class FilterOptions {
        private Double debounceOn;
        private Double debounceOff;
        private Double hysteresisUpper;
        private Double hysteresisLower;
        private Double throttle;
        private Double timeout;
        private Double window;
        private Double deadband;
        private Boolean integer;
        private Double minConf;

        public FilterOptions() {}

        private static final Set<String> KEYS = Set.of("debounce", "hysteresis", "throttle",
                "timeout", "window", "deadband", "integer", "min_conf", "minConf");

        private void validate(Protocol.Kind kind) {
            boolean state = kind == Protocol.Kind.YES_NO || kind == Protocol.Kind.CHOICE;
            if ((!state && (debounceOn != null || hasHysteresis() || timeout != null))
                    || (kind != Protocol.Kind.MOMENT && throttle != null)
                    || (kind != Protocol.Kind.COUNT && (window != null || deadband != null || integer != null))) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "incompatible filter for " + kind);
            }
            for (Double value : new Double[] {debounceOn, debounceOff, throttle, timeout, window, deadband, minConf}) {
                if (value != null && (!Double.isFinite(value) || value < 0)) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "filter values must be finite and >= 0");
                }
            }
            if (minConf != null && minConf > 1) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "min_conf must be <= 1");
            }
        }

        public static FilterOptions defaults() {
            return new FilterOptions();
        }

        public FilterOptions debounce(double scalar) {
            this.debounceOn = scalar;
            this.debounceOff = scalar;
            return this;
        }

        public FilterOptions debounce(double on, double off) {
            this.debounceOn = on;
            this.debounceOff = off;
            return this;
        }

        public FilterOptions hysteresis(double upper, double lower) {
            this.hysteresisUpper = upper;
            this.hysteresisLower = lower;
            return this;
        }

        public FilterOptions throttle(double throttle) {
            this.throttle = throttle;
            return this;
        }

        public FilterOptions timeout(double timeout) {
            this.timeout = timeout;
            return this;
        }

        public FilterOptions window(double window) {
            this.window = window;
            return this;
        }

        public FilterOptions deadband(double deadband) {
            this.deadband = deadband;
            return this;
        }

        public FilterOptions integer(boolean integer) {
            this.integer = integer;
            return this;
        }

        public FilterOptions minConf(double minConf) {
            this.minConf = minConf;
            return this;
        }

        public Double debounceOn() { return debounceOn; }
        public Double debounceOff() { return debounceOff; }
        public boolean hasHysteresis() { return hysteresisUpper != null && hysteresisLower != null; }
        public Double hysteresisUpper() { return hysteresisUpper; }
        public Double hysteresisLower() { return hysteresisLower; }
        public Double throttle() { return throttle; }
        public Double timeout() { return timeout; }
        public Double window() { return window; }
        public Double deadband() { return deadband; }
        public Boolean integer() { return integer; }
        public Double minConf() { return minConf; }

        private static void setNumber(Map<String, Object> map, String key, java.util.function.DoubleConsumer setter) {
            Object raw = map.get(key);
            if (raw == null) return;
            Double value = Json.asDouble(raw);
            if (value == null) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, key + " must be a number");
            }
            setter.accept(value);
        }

        public static FilterOptions fromMap(Map<String, Object> map) {
            FilterOptions opts = new FilterOptions();
            if (map == null) {
                return opts;
            }
            if (map.containsKey("min_conf") && map.containsKey("minConf")) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "duplicate min_conf");
            }
            for (String key : map.keySet()) {
                if (key == null || !KEYS.contains(key)) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "unknown filter option " + key);
                }
            }
            if (map.containsKey("debounce") && map.get("debounce") != null) {
                Object dv = map.get("debounce");
                if (dv instanceof Number n) {
                    opts.debounce(n.doubleValue());
                } else if (dv instanceof List<?> arr) {
                    if (arr.size() != 2) {
                        throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                                "debounce takes one or two values");
                    }
                    Double a = Json.asDouble(arr.get(0));
                    Double b = Json.asDouble(arr.get(1));
                    if (a == null || b == null) {
                        throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                                "debounce pair entries must be numbers");
                    }
                    opts.debounce(a, b);
                } else {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "invalid debounce option");
                }
            }
            if (map.containsKey("hysteresis") && map.get("hysteresis") != null) {
                Object hv = map.get("hysteresis");
                if (!(hv instanceof List<?> arr) || arr.size() != 2) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "hysteresis needs two values");
                }
                Double upper = Json.asDouble(arr.get(0));
                Double lower = Json.asDouble(arr.get(1));
                if (upper == null || lower == null) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "hysteresis entries must be numbers");
                }
                opts.hysteresis(upper, lower);
            }
            setNumber(map, "throttle", opts::throttle);
            setNumber(map, "timeout", opts::timeout);
            setNumber(map, "window", opts::window);
            setNumber(map, "deadband", opts::deadband);
            setNumber(map, map.containsKey("min_conf") ? "min_conf" : "minConf", opts::minConf);
            if (map.containsKey("integer") && map.get("integer") != null) {
                Boolean b = Json.asBoolean(map.get("integer"));
                if (b == null) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "integer must be a boolean");
                }
                opts.integer(b);
            }
            return opts;
        }

        public static Map<String, FilterOptions> parseFilterMapJson(String filtersJson) {
            if (filtersJson == null || filtersJson.isBlank()) {
                return Map.of();
            }
            Map<String, Object> raw = Json.parseObject(filtersJson);
            Map<String, FilterOptions> out = new LinkedHashMap<>();
            for (Map.Entry<String, Object> e : raw.entrySet()) {
                Map<String, Object> fm = Json.asMap(e.getValue());
                if (fm == null) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "filter options for '" + e.getKey() + "' must be a JSON object");
                }
                out.put(e.getKey(), fromMap(fm));
            }
            return out;
        }
    }

    /**
     * Spatial location attached to a spec/event observation.
     */
    public record WhereLoc(double[] point, double[] boxCoords) {
        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("point", point);
            m.put("box", boxCoords);
            return m;
        }

        public static WhereLoc fromMap(Map<String, Object> map) {
            if (map == null) return null;
            double[] pt = parseDoubleArray(Json.asList(map.get("point")), 2);
            double[] bx = parseDoubleArray(Json.asList(map.get("box")), 4);
            return new WhereLoc(pt, bx);
        }

        private static double[] parseDoubleArray(List<Object> list, int expectedLen) {
            if (list == null || list.size() != expectedLen) return null;
            double[] out = new double[expectedLen];
            for (int i = 0; i < expectedLen; i++) {
                Double d = Json.asDouble(list.get(i));
                if (d == null) return null;
                out[i] = d;
            }
            return out;
        }
    }

    /**
     * Normalized observation input matching {@code spec/signals/*.json}.
     */
    static final class Observation {
        public double t;
        public String source = Protocol.DEFAULT_MODEL;
        public Object value;
        public Double conf;
        public Map<String, Double> probs = Collections.emptyMap();
        public Double onset;
        public WhereLoc whereLoc;

        public Observation(double t, String source) {
            this.t = t;
            this.source = source != null ? source : Protocol.DEFAULT_MODEL;
        }
    }

    /**
     * Semantic event type emitted by {@link FilterEngine}.
     */
    public enum EventType {
        STATE_STARTED("state_started"),
        STATE_ENDED("state_ended"),
        EVENT_FIRED("event_fired"),
        COUNT_CHANGED("count_changed");

        private final String wireName;

        EventType(String wireName) {
            this.wireName = wireName;
        }

        public String wireName() {
            return wireName;
        }
    }

    /**
     * Typed semantic event emitted by {@link FilterEngine}.
     */
    public sealed interface StreamEvent {
        EventType type();
        String name();
        String source();
        double t();

        record StateStarted(
                String id, String name, String source, double t, Double confirmedT,
                Object value, Object previous, Double conf
        ) implements StreamEvent {
            public StateStarted {
                source = source != null ? source : "";
            }

            @Override public EventType type() { return EventType.STATE_STARTED; }

            @Override public Map<String, Object> toMap() {
                var m = fields(this);
                m.put("id", id());
                m.put("value", value());
                m.put("previous", previous());
                m.put("confirmed_t", confirmedT());
                m.put("conf", conf());
                return m;
            }
        }

        record StateEnded(
                String id, String name, String source, double t, Double startT, Double duration,
                Object value, Double peakConf, String reason
        ) implements StreamEvent {
            public StateEnded {
                source = source != null ? source : "";
            }

            @Override public EventType type() { return EventType.STATE_ENDED; }

            @Override public Map<String, Object> toMap() {
                var m = fields(this);
                m.put("id", id());
                m.put("value", value());
                m.put("start_t", startT());
                m.put("peak_conf", peakConf());
                m.put("reason", reason());
                m.put("duration", duration());
                return m;
            }
        }

        record EventFired(
                String name, String source, double t, Double conf, WhereLoc whereLoc
        ) implements StreamEvent {
            public EventFired {
                source = source != null ? source : "";
            }

            @Override public EventType type() { return EventType.EVENT_FIRED; }

            @Override public Map<String, Object> toMap() {
                var m = fields(this);
                m.put("conf", conf());
                m.put("where", whereLoc() != null ? whereLoc().toMap() : null);
                return m;
            }
        }

        record CountChanged(
                String name, String source, double t, Double value, Double previous
        ) implements StreamEvent {
            public CountChanged {
                source = source != null ? source : "";
            }

            @Override public EventType type() { return EventType.COUNT_CHANGED; }

            @Override public Map<String, Object> toMap() {
                var m = fields(this);
                m.put("value", value());
                m.put("previous", previous());
                return m;
            }
        }

        Map<String, Object> toMap();

        private static Map<String, Object> fields(StreamEvent event) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("type", event.type().wireName());
            m.put("t", event.t());
            m.put("name", event.name());
            m.put("source", event.source());
            return m;
        }

        default String toJson() {
            return Json.stringify(toMap());
        }
    }

    /**
     * IEEE 754 round-half-to-even (matching Python's {@code round()} pinned by {@code spec/signals/}).
     */
    static double roundHalfToEven(double x) {
        double r = Math.rint(x);
        return r == 0.0 ? 0.0 : r;
    }


    sealed interface SignalMachine permits ScalarMachine, LocationMachine {
        Protocol.Kind kind();
        List<StreamEvent> answer(double t, Protocol.Answer answer, String source);
        Object value();
        default List<StreamEvent> finish(String reason) { return List.of(); }
    }

    sealed interface ScalarMachine extends SignalMachine permits StateMachine, EventMachine, CountMachine {
        List<StreamEvent> observe(Observation observation);

        @Override
        default List<StreamEvent> answer(double t, Protocol.Answer answer, String source) {
            Observation obs = new Observation(t, source);
            obs.value = answer.value();
            obs.conf = answer.confidence();
            return observe(obs);
        }
    }

    /**
     * State machine for {@code yes_no} and {@code choice} watches with debounce, hysteresis,
     * timeout, and min_conf filtering.
     */
    static final class StateMachine implements ScalarMachine {
        @Override public Protocol.Kind kind() { return isYesNo ? Protocol.Kind.YES_NO : Protocol.Kind.CHOICE; }

        @Override
        public Object value() { return currentValue(); }


        private final String name;
        private final boolean isYesNo;
        private final double debounceOn;
        private final double debounceOff;
        private final boolean hasHysteresis;
        private final double hysteresisUpper;
        private final double hysteresisLower;
        private final double timeout;
        private final Double minConf;

        private Object current;
        private String stateId;
        private double startT;
        private double peakConf;
        private Object candidate;
        private double candidateSince;
        private double candidateConf;
        private Double lastT;
        private String lastSource = "";
        private long count;

        public StateMachine(String name, boolean isYesNo, FilterOptions opts) {
            FilterOptions o = opts != null ? opts : FilterOptions.defaults();
            double dOn = o.debounceOn() != null ? o.debounceOn() : 0.6;
            double dOff = o.debounceOff() != null ? o.debounceOff() : 1.0;
            if (dOn < 0.0 || dOff < 0.0) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "debounce times must be >= 0");
            }
            if (o.hasHysteresis()) {
                if (!isYesNo) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "hysteresis applies to yes_no watches only");
                }
                double upper = o.hysteresisUpper();
                double lower = o.hysteresisLower();
                if (!(0.0 <= lower && lower <= upper && upper <= 1.0)) {
                    throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                            "hysteresis needs (upper, lower) with 0 <= lower <= upper <= 1");
                }
                this.hasHysteresis = true;
                this.hysteresisUpper = upper;
                this.hysteresisLower = lower;
            } else {
                this.hasHysteresis = false;
                this.hysteresisUpper = 0.0;
                this.hysteresisLower = 0.0;
            }
            this.name = name;
            this.isYesNo = isYesNo;
            this.debounceOn = dOn;
            this.debounceOff = dOff;
            this.timeout = o.timeout() != null ? o.timeout() : 3.0;
            this.minConf = o.minConf();
        }

        private boolean tracked(Object val) {
            if (val == null) return false;
            if (isYesNo) return Boolean.TRUE.equals(val);
            return true;
        }

        public boolean active() {
            return tracked(current);
        }

        public Double since() {
            return active() ? startT : null;
        }

        public Object currentValue() {
            return current;
        }

        private double delayFor(Object val) {
            if (tracked(val)) {
                return debounceOn;
            } else if (active()) {
                return debounceOff;
            } else {
                return 0.0;
            }
        }

        private Object classify(Observation obs) {
            double conf = obs.conf != null ? obs.conf : 0.0;
            if (minConf != null && conf < minConf) {
                return null;
            }
            if (!isYesNo) {
                return obs.value;
            }
            boolean rawTruthy;
            if (obs.value == null) {
                rawTruthy = false;
            } else if (obs.value instanceof Boolean b) {
                rawTruthy = b;
            } else if (obs.value instanceof Number n) {
                rawTruthy = n.doubleValue() != 0.0;
            } else if (obs.value instanceof String s) {
                rawTruthy = !s.isEmpty();
            } else {
                rawTruthy = true;
            }
            if (!hasHysteresis) {
                return rawTruthy;
            }
            double pYes;
            if (obs.probs != null && obs.probs.containsKey("yes")) {
                pYes = obs.probs.get("yes");
            } else {
                if (obs.conf == null || obs.value == null) return null;
                pYes = rawTruthy ? conf : (1.0 - conf);
            }
            if (Boolean.TRUE.equals(current)) {
                return !(pYes <= hysteresisLower);
            } else {
                return pYes >= hysteresisUpper;
            }
        }

        private List<StreamEvent> endState(double t, String reason, String source) {
            if (!active() || stateId == null) {
                return List.of();
            }
            String id = stateId;
            stateId = null;
            double dur = Math.max(0.0, t - startT);
            return List.of(new StreamEvent.StateEnded(
                    id, name, source, t, startT, dur, current, peakConf, reason
            ));
        }

        @Override
        public List<StreamEvent> observe(Observation obs) {
            List<StreamEvent> events = new ArrayList<>();
            double t = obs.t;
            if (lastT != null && (t - lastT > timeout)) {
                events.addAll(endState(lastT, "stale", obs.source));
                current = null;
                candidate = null;
            }
            lastT = t;
            lastSource = obs.source;

            Object value = classify(obs);
            if (value == null) {
                return events;
            }
            double conf = obs.conf != null ? obs.conf : 0.0;
            if (Objects.equals(value, current)) {
                candidate = null;
                if (active() && conf > peakConf) {
                    peakConf = conf;
                }
                return events;
            }
            if (!Objects.equals(value, candidate)) {
                candidate = value;
                candidateSince = t;
                candidateConf = conf;
            } else if (conf > candidateConf) {
                candidateConf = conf;
            }
            if (t - candidateSince < delayFor(value) - EPSILON) {
                return events;
            }

            double begin = candidateSince;
            events.addAll(endState(begin, "changed", obs.source));
            Object previous = current;
            current = value;
            candidate = null;

            if (tracked(value)) {
                count++;
                String id = name + "-" + count;
                stateId = id;
                startT = begin;
                peakConf = candidateConf;
                events.add(new StreamEvent.StateStarted(
                        id, name, obs.source, begin, t, value, previous, candidateConf
                ));
            }
            return events;
        }

        public List<StreamEvent> finish(String reason) {
            double endT = lastT != null ? lastT : startT;
            var events = endState(endT, reason, lastSource);
            current = null;
            candidate = null;
            lastT = null;
            return events;
        }
    }

    /**
     * Event machine for {@code moment} watches with throttle and min_conf filtering.
     */
    static final class EventMachine implements ScalarMachine {
        @Override public Protocol.Kind kind() { return Protocol.Kind.MOMENT; }

        @Override
        public Object value() { return lastFired(); }


        private final String name;
        private final double throttle;
        private final Double minConf;
        private Double lastFired;
        private long count;
        private Double lastDelivered;

        public EventMachine(String name, FilterOptions opts) {
            FilterOptions o = opts != null ? opts : FilterOptions.defaults();
            double th = o.throttle() != null ? o.throttle() : 0.0;
            if (th < 0.0) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "throttle must be >= 0");
            }
            this.name = name;
            this.throttle = th;
            this.minConf = o.minConf();
        }

        public Double lastFired() {
            return lastFired;
        }

        public long count() {
            return count;
        }

        @Override
        public List<StreamEvent> observe(Observation obs) {
            if (!Boolean.TRUE.equals(obs.value)) {
                return List.of();
            }
            double conf = obs.conf != null ? obs.conf : 0.0;
            if (minConf != null && conf < minConf) {
                return List.of();
            }
            double onset = obs.onset != null ? obs.onset : obs.t;
            lastFired = onset;
            count++;
            if (!admit(onset)) {
                return List.of();
            }
            return List.of(new StreamEvent.EventFired(name, obs.source, onset, conf, obs.whereLoc));
        }

        private boolean admit(double t) {
            if (throttle <= 0.0) {
                return true;
            }
            if (lastDelivered != null && (t - lastDelivered < throttle)) {
                return false;
            }
            lastDelivered = t;
            return true;
        }
    }

    /**
     * Count machine for {@code count} watches with sliding median window, deadband,
     * round-half-to-even integer snapping, and min_conf filtering.
     */
    static final class CountMachine implements ScalarMachine {
        @Override public Protocol.Kind kind() { return Protocol.Kind.COUNT; }

        @Override
        public Object value() { return level(); }


        private record Sample(double t, double v) {}

        private final String name;
        private final double window;
        private final double deadband;
        private final boolean integer;
        private final Double minConf;
        private final ArrayDeque<Sample> samples = new ArrayDeque<>();
        private Double level;

        public CountMachine(String name, FilterOptions opts) {
            FilterOptions o = opts != null ? opts : FilterOptions.defaults();
            double win = o.window() != null ? o.window() : 1.0;
            double db = o.deadband() != null ? o.deadband() : 0.6;
            if (win < 0.0 || db < 0.0) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "window and deadband must be >= 0");
            }
            this.name = name;
            this.window = win;
            this.deadband = db;
            this.integer = o.integer() != null ? o.integer() : true;
            this.minConf = o.minConf();
        }

        public Double level() {
            return level;
        }

        @Override
        public List<StreamEvent> observe(Observation obs) {
            double conf = obs.conf != null ? obs.conf : 0.0;
            if (minConf != null && conf < minConf) {
                return List.of();
            }
            Double val = parseNumeric(obs.value);
            if (val == null) {
                return List.of();
            }

            samples.addLast(new Sample(obs.t, val));
            while (!samples.isEmpty() && (obs.t - samples.peekFirst().t() > window)) {
                samples.removeFirst();
            }

            List<Double> vals = new ArrayList<>(samples.size());
            for (Sample s : samples) {
                vals.add(s.v());
            }
            Collections.sort(vals);
            int mid = vals.size() / 2;
            double smoothed = vals.get(mid);
            if (vals.size() % 2 == 0) {
                double a = vals.get(mid - 1), b = vals.get(mid);
                double sum = a + b;
                smoothed = Double.isFinite(sum) ? sum / 2 : a / 2 + b / 2;
            }

            if (level != null && Math.abs(smoothed - level) < deadband) {
                return List.of();
            }
            double nextLevel = integer ? roundHalfToEven(smoothed) : smoothed;
            if (level != null && Double.compare(level, nextLevel) == 0) {
                return List.of();
            }
            Double previous = level;
            level = nextLevel;
            return List.of(new StreamEvent.CountChanged(name, obs.source, obs.t, nextLevel, previous));
        }

        private static Double parseNumeric(Object raw) {
            if (raw == null) return null;
            if (raw instanceof Number n) {
                double d = n.doubleValue();
                return Double.isFinite(d) ? d : null;
            }
            if (raw instanceof Boolean b) {
                return b ? 1.0 : 0.0;
            }
            if (raw instanceof String s) {
                if (s.trim().isEmpty()) return null;
                try {
                    double d = Double.parseDouble(s.trim());
                    return Double.isFinite(d) ? d : null;
                } catch (NumberFormatException e) {
                    return null;
                }
            }
            return null;
        }
    }

    /**
     * Location machine for {@code points} and {@code boxes} watches with min_conf filtering.
     */
    static final class LocationMachine implements SignalMachine {
        private final Protocol.Kind kind;
        private final Double minConf;
        private List<Protocol.Point> points = List.of();
        private List<Protocol.Rect> boxes = List.of();

        LocationMachine(Protocol.Kind kind, FilterOptions opts) {
            this.kind = kind;
            this.minConf = opts.minConf();
        }

        @Override public Protocol.Kind kind() { return kind; }

        @Override
        public List<StreamEvent> answer(double t, Protocol.Answer answer, String source) {
            if (minConf != null && answer.confidence() < minConf) return List.of();
            if (answer instanceof Protocol.Answer.Points p) points = p.value();
            if (answer instanceof Protocol.Answer.Boxes b) boxes = b.value();
            return List.of();
        }

        @Override
        public Object value() {
            if (kind == Protocol.Kind.POINTS) {
                List<Map<String, Object>> out = new ArrayList<>(points.size());
                for (Protocol.Point p : points) out.add(p.toMap());
                return out;
            }
            List<Map<String, Object>> out = new ArrayList<>(boxes.size());
            for (Protocol.Rect r : boxes) out.add(r.toMap());
            return out;
        }
    }

    private final List<String> order = new ArrayList<>();
    SignalMachine machine(String id) { return machines.get(id); }

    private final Map<String, SignalMachine> machines = new LinkedHashMap<>();
    private final ArrayDeque<StreamEvent> events = new ArrayDeque<>();

    public FilterEngine(List<Protocol.Question> questions, Map<String, FilterOptions> filters) {
        if (questions == null) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "questions must not be null");
        }
        Map<String, FilterOptions> filterMap = filters != null ? filters : Map.of();
        Set<String> known = new HashSet<>();
        for (Protocol.Question q : questions) {
            q.validate();
            if (!known.add(q.id())) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "duplicate question id " + q.id());
            }
        }
        for (String key : filterMap.keySet()) {
            if (!known.contains(key)) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "filter references unknown question id '" + key + "'");
            }
        }
        for (Protocol.Question q : questions) {
            FilterOptions opts = filterMap.getOrDefault(q.id(), FilterOptions.defaults());
            if (opts == null) {
                throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                        "missing filter options for " + q.id());
            }
            opts.validate(q.kind());
            SignalMachine machine = switch (q.kind()) {
                case YES_NO -> new StateMachine(q.id(), true, opts);
                case CHOICE -> new StateMachine(q.id(), false, opts);
                case MOMENT -> new EventMachine(q.id(), opts);
                case COUNT -> new CountMachine(q.id(), opts);
                case POINTS, BOXES -> new LocationMachine(q.kind(), opts);
            };
            order.add(q.id());
            machines.put(q.id(), machine);
        }
    }

    public FilterEngine(String questionsJson, String filtersJson) {
        this(Protocol.Question.listFromJson(questionsJson), FilterOptions.parseFilterMapJson(filtersJson));
    }

    private void recordEvents(List<StreamEvent> emitted) {
        for (StreamEvent ev : emitted) {
            events.addLast(ev);
            while (events.size() > MAX_TIMELINE_EVENTS) {
                events.removeFirst();
            }
        }
    }

    /**
     * Process one {@link Protocol.FrameResult} and return any newly emitted semantic events.
     */
    public List<StreamEvent> processFrame(Protocol.FrameResult frame) {
        return processFrame(frame, Protocol.DEFAULT_MODEL);
    }

    /**
     * Process one {@link Protocol.FrameResult} with an explicit source tag and return newly emitted events.
     */
    public List<StreamEvent> processFrame(Protocol.FrameResult frame, String source) {
        if (machines.isEmpty()) return List.of();
        String src = source != null ? source : Protocol.DEFAULT_MODEL;
        List<StreamEvent> emitted = new ArrayList<>();
        for (Protocol.Answer ans : frame.answers()) {
            emitted.addAll(evaluateAnswer(frame.t(), ans, src));
        }
        recordEvents(emitted);
        return emitted;
    }

    /**
     * Process a single {@link Protocol.Answer} at video timestamp {@code t}.
     */
    public List<StreamEvent> processAnswer(double t, Protocol.Answer ans) {
        return processAnswer(t, ans, Protocol.DEFAULT_MODEL);
    }

    /**
     * Process a single {@link Protocol.Answer} at video timestamp {@code t} with an explicit source tag.
     */
    public List<StreamEvent> processAnswer(double t, Protocol.Answer ans, String source) {
        List<StreamEvent> events = evaluateAnswer(t, ans, source);
        recordEvents(events);
        return events;
    }

    private List<StreamEvent> evaluateAnswer(double t, Protocol.Answer ans, String source) {
        SignalMachine machine = machines.get(ans.question());
        if (machine == null || machine.kind() != ans.kind()) {
            return List.of();
        }
        String src = source != null ? source : Protocol.DEFAULT_MODEL;
        return machine.answer(t, ans, src);
    }

    /**
     * Close all active states when a stream finishes.
     */
    public List<StreamEvent> finish(String reason) {
        List<StreamEvent> emitted = new ArrayList<>();
        for (String name : order) {
            emitted.addAll(machines.get(name).finish(reason));
        }
        recordEvents(emitted);
        return emitted;
    }

    /**
     * Current filtered value per question ({@code stream.values}).
     */
    public Map<String, Object> values() {
        Map<String, Object> out = new LinkedHashMap<>();
        for (String name : order) {
            out.put(name, machines.get(name).value());
        }
        return out;
    }

    /**
     * Current filtered values serialized as JSON.
     */
    public String valuesJson() {
        return Json.stringify(values());
    }

    /**
     * Snapshot of all recorded events in timeline order (bounded at {@value #MAX_TIMELINE_EVENTS}).
     */
    public List<StreamEvent> events() {
        return new ArrayList<>(events);
    }

    /**
     * All recorded events serialized as a JSON array.
     */
    public String eventsJson() {
        return Json.stringify(events.stream().map(StreamEvent::toMap).toList());
    }

    /**
     * Render a human- and LLM-readable timeline summary ({@code stream.timeline.to_text()}).
     */
    public String timelineText() {
        var lines = new java.util.StringJoiner("\n");
        for (StreamEvent event : events) {
            if (event instanceof StreamEvent.StateStarted e) {
                lines.add(String.format(Locale.US, "%6.1fs  START  %s=%s (conf=%.2f)",
                        e.t(), e.name(), Json.stringify(e.value()), e.conf()));
            } else if (event instanceof StreamEvent.StateEnded e) {
                lines.add(String.format(Locale.US, "%6.1fs  END    %s (%.1fs, %s)",
                        e.t(), e.name(), e.duration(), e.reason()));
            } else if (event instanceof StreamEvent.EventFired e) {
                lines.add(String.format(Locale.US, "%6.1fs  FIRED  %s (conf=%.2f)",
                        e.t(), e.name(), e.conf()));
            } else if (event instanceof StreamEvent.CountChanged e) {
                String prev = e.previous() == null ? "none" : formatCount(e.previous());
                lines.add(String.format(Locale.US, "%6.1fs  COUNT  %s: %s -> %s",
                        e.t(), e.name(), prev, formatCount(e.value())));
            }
        }
        return lines.toString();
    }

    private static String formatCount(double value) {
        if (value == Math.rint(value) && Math.abs(value) < 1e15) {
            return Long.toString((long) value);
        }
        return Double.toString(value);
    }
}
