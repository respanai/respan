#include "filter_core.hpp"
#include "protocol.hpp"
#include "respan/span03/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <type_traits>

namespace respan::span03 {

namespace {

constexpr double EPSILON = 1e-6;

[[noreturn]] void throw_invalid_config(const std::string& msg) {
    throw SpanError(ErrorCode::InvalidConfig, "invalid configuration: " + msg);
}

std::optional<double> parse_strict_double(const std::string& s) {
    if (s.empty()) {
        return std::nullopt;
    }
    try {
        size_t idx = 0;
        double val = std::stod(s, &idx);
        if (idx != s.size() || !std::isfinite(val)) {
            return std::nullopt;
        }
        return val;
    } catch (...) {
        return std::nullopt;
    }
}

std::string format_number(double v) {
    auto text = nlohmann::json(v).dump();
    if (text.size() >= 2 && text.compare(text.size() - 2, 2, ".0") == 0) {
        text.resize(text.size() - 2);
    }
    return text;
}

} // namespace

double round_half_to_even(double x) noexcept {
    // Only exact ties use parity. Avoid integer conversion and ambient rounding modes.
    const double lower = std::floor(x);
    const double rounded = x - lower != 0.5 ? std::round(x)
        : std::fmod(lower, 2.0) == 0.0      ? lower
                                            : lower + 1.0;
    return rounded == 0.0 ? 0.0 : rounded; // never -0, which would print as "-0"
}

FilterOptions FilterOptions::from_json(const nlohmann::json& j) {
    FilterOptions out;
    if (j.contains("min_conf") && j.contains("minConf")) {
        throw_invalid_config("duplicate min_conf");
    }
    if (!j.is_object()) {
        throw_invalid_config("filter options must be a JSON object");
    }

    static const std::set<std::string> keys{
        "debounce", "hysteresis", "throttle", "timeout", "window", "deadband",
        "integer", "min_conf", "minConf", "signal"
    };
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (!keys.count(it.key())) throw_invalid_config("unknown filter option " + it.key());
    }
    if (j.contains("debounce") && !j["debounce"].is_null()) {
        const auto& v = j["debounce"];
        if (v.is_number()) {
            double d = v.get<double>();
            out.debounce = DebounceSpec::scalar(d);
        } else if (v.is_array()) {
            if (v.size() != 2 || !v[0].is_number() || !v[1].is_number()) {
                throw_invalid_config("debounce needs 1 or 2 numeric values");
            }
            out.debounce = DebounceSpec::pair(v[0].get<double>(), v[1].get<double>());
        } else {
            throw_invalid_config("invalid debounce specification");
        }
    }

    if (j.contains("hysteresis") && !j["hysteresis"].is_null()) {
        const auto& v = j["hysteresis"];
        if (!v.is_array() || v.size() != 2 || !v[0].is_number() || !v[1].is_number()) {
            throw_invalid_config("hysteresis needs 2 numeric values [upper, lower]");
        }
        out.hysteresis = std::make_pair(v[0].get<double>(), v[1].get<double>());
    }

    const auto read = [&](const char* key, auto& target, auto accepts, const char* expected) {
        const auto it = j.find(key);
        if (it == j.end() || it->is_null()) return;
        if (!accepts(*it)) throw_invalid_config(std::string(key) + " must be a " + expected);
        using T = typename std::decay_t<decltype(target)>::value_type;
        target = it->get<T>();
    };
    const auto number = [](const auto& value) { return value.is_number(); };
    const auto boolean = [](const auto& value) { return value.is_boolean(); };
    read("throttle", out.throttle, number, "number");
    read("timeout", out.timeout, number, "number");
    read("window", out.window, number, "number");
    read("deadband", out.deadband, number, "number");
    read("min_conf", out.min_conf, number, "number");
    if (!out.min_conf) read("minConf", out.min_conf, number, "number");
    if (out.timeout && (!std::isfinite(*out.timeout) || *out.timeout < 0)) {
        throw_invalid_config("timeout must be finite and >= 0");
    }
    if (out.min_conf && !(*out.min_conf >= 0 && *out.min_conf <= 1)) {
        throw_invalid_config("min_conf must be between 0 and 1");
    }
    read("integer", out.integer, boolean, "boolean");
    read("signal", out.signal, [](const auto& value) { return value.is_string(); }, "string");

    return out;
}

static nlohmann::json location_json(const WhereLoc& loc) {
    const auto& point = loc.point;
    const auto& box_coords = loc.box_coords;
    nlohmann::json obj = nlohmann::json::object();
    if (point) {
        obj["point"] = nlohmann::json::array({(*point)[0], (*point)[1]});
    } else {
        obj["point"] = nullptr;
    }
    if (box_coords) {
        obj["box"] = nlohmann::json::array({
            (*box_coords)[0], (*box_coords)[1], (*box_coords)[2], (*box_coords)[3]
        });
    } else {
        obj["box"] = nullptr;
    }
    return obj;
}

std::optional<WhereLoc> parse_where(const nlohmann::json& j) {
    if (!j.is_object()) {
        return std::nullopt;
    }
    WhereLoc out;
    if (j.contains("point") && j["point"].is_array() && j["point"].size() == 2
        && j["point"][0].is_number() && j["point"][1].is_number()) {
        out.point = std::array<double, 2>{
            j["point"][0].get<double>(),
            j["point"][1].get<double>()
        };
    }
    if (j.contains("box") && j["box"].is_array() && j["box"].size() == 4
        && j["box"][0].is_number() && j["box"][1].is_number()
        && j["box"][2].is_number() && j["box"][3].is_number()) {
        out.box_coords = std::array<double, 4>{
            j["box"][0].get<double>(),
            j["box"][1].get<double>(),
            j["box"][2].get<double>(),
            j["box"][3].get<double>()
        };
    }
    return out;
}

static nlohmann::json state_json(const StateValue& value) {
    return std::visit([](const auto& v) -> nlohmann::json { return v; }, value);
}

static nlohmann::json event_json(const StreamEvent& event) {
    return std::visit([](const auto& ev) -> nlohmann::json {
        using T = std::decay_t<decltype(ev)>;
        if constexpr (std::is_same_v<T, StateStarted>) {
            return nlohmann::json{
                {"type", "state_started"},
                {"id", ev.id},
                {"name", ev.name},
                {"source", ev.source},
                {"t", ev.t},
                {"confirmed_t", ev.confirmed_t},
                {"value", state_json(ev.value)},
                {"previous", state_json(ev.previous)},
                {"conf", ev.conf},
            };
        } else if constexpr (std::is_same_v<T, StateEnded>) {
            return nlohmann::json{
                {"type", "state_ended"},
                {"id", ev.id},
                {"name", ev.name},
                {"source", ev.source},
                {"t", ev.t},
                {"start_t", ev.start_t},
                {"duration", ev.duration},
                {"value", state_json(ev.value)},
                {"peak_conf", ev.peak_conf},
                {"reason", ev.reason},
            };
        } else if constexpr (std::is_same_v<T, EventFired>) {
            nlohmann::json where_val = ev.where_loc ? location_json(*ev.where_loc) : nlohmann::json(nullptr);
            return nlohmann::json{
                {"type", "event_fired"},
                {"name", ev.name},
                {"source", ev.source},
                {"t", ev.t},
                {"conf", ev.conf},
                {"where", where_val},
            };
        } else if constexpr (std::is_same_v<T, CountChanged>) {
            nlohmann::json prev_val = ev.count_previous ? nlohmann::json(*ev.count_previous) : nlohmann::json(nullptr);
            return nlohmann::json{
                {"type", "count_changed"},
                {"name", ev.name},
                {"source", ev.source},
                {"t", ev.t},
                {"value", ev.count_value},
                {"previous", prev_val},
            };
        }
    }, event);
}

// ============================================================================
// StateMachine
// ============================================================================

StateMachine::StateMachine(std::string name, bool is_yes_no, const FilterOptions& opts)
    : name_(std::move(name)),
      is_yes_no_(is_yes_no),
      debounce_on_(opts.debounce ? opts.debounce->on : 0.6),
      debounce_off_(opts.debounce ? opts.debounce->off : 1.0),
      hysteresis_(opts.hysteresis),
      timeout_(opts.timeout.value_or(3.0)),
      min_conf_(opts.min_conf) {
    if (debounce_on_ < 0.0 || debounce_off_ < 0.0) {
        throw_invalid_config("debounce times must be >= 0");
    }
    if (hysteresis_.has_value()) {
        if (!is_yes_no_) {
            throw_invalid_config("hysteresis applies to yes_no watches only");
        }
        double upper = hysteresis_->first;
        double lower = hysteresis_->second;
        if (!(0.0 <= lower && lower <= upper && upper <= 1.0)) {
            throw_invalid_config("hysteresis needs (upper, lower) with 0 <= lower <= upper <= 1");
        }
    }
}

bool StateMachine::tracked(const std::optional<StateValue>& val) const noexcept {
    if (!val.has_value() || std::holds_alternative<std::nullptr_t>(*val)) {
        return false;
    }
    if (is_yes_no_) {
        return std::holds_alternative<bool>(*val) && std::get<bool>(*val);
    }
    return true;
}

bool StateMachine::active() const noexcept {
    return tracked(current_);
}

std::optional<double> StateMachine::since() const noexcept {
    if (active()) {
        return start_t_;
    }
    return std::nullopt;
}

Value StateMachine::typed_value() const {
    return std::visit([](const auto& v) -> Value { return v; }, current_.value_or(nullptr));
}

nlohmann::json StateMachine::current_value() const {
    return state_json(current_.value_or(nullptr));
}

double StateMachine::delay_for(const std::optional<StateValue>& val) const noexcept {
    if (tracked(val)) {
        return debounce_on_;
    }
    if (active()) {
        return debounce_off_;
    }
    return 0.0;
}

std::optional<StateValue> StateMachine::classify(const Observation& obs) const {
    double conf = obs.conf.value_or(0.0);
    if (min_conf_.has_value() && conf < *min_conf_) {
        return std::nullopt;
    }
    if (!is_yes_no_) {
        if (!obs.value || !obs.value->is_string()) return std::nullopt;
        return obs.value->get<std::string>();
    }
    const bool raw_truthy = obs.value && obs.value->is_boolean() && obs.value->get<bool>();
    if (!hysteresis_.has_value()) {
        return raw_truthy;
    }
    double upper = hysteresis_->first;
    double lower = hysteresis_->second;
    double p_yes = raw_truthy ? conf : (1.0 - conf);
    auto it = obs.probs.find("yes");
    if (it != obs.probs.end()) {
        p_yes = it->second;
    } else if (!obs.conf || !obs.value || obs.value->is_null()) {
        return std::nullopt;
    }
    if (active()) {
        return p_yes > lower;
    }
    return p_yes >= upper;
}

std::vector<StreamEvent> StateMachine::end_state(
    double t,
    const std::string& reason,
    const std::string& source
) {
    if (!active() || !state_id_.has_value()) {
        return {};
    }
    StateEnded ev;
    ev.id = std::move(*state_id_);
    state_id_.reset();
    ev.name = name_;
    ev.source = source;
    ev.t = t;
    ev.start_t = start_t_;
    ev.duration = std::max(0.0, t - start_t_);
    ev.value = current_.value_or(nullptr);
    ev.peak_conf = peak_conf_;
    ev.reason = reason;
    return {std::move(ev)};
}

std::vector<StreamEvent> StateMachine::answer(Observation obs, const nlohmann::json& value) {
    auto it = value.find(is_yes_no_ ? "yes_no" : "choice");
    if (it == value.end()) return {};
    if (!it->is_null() && !(is_yes_no_ ? it->is_boolean() : it->is_string())) return {};
    obs.value = *it;
    return update_obs(obs);
}

std::vector<StreamEvent> StateMachine::update_obs(const Observation& obs) {
    std::vector<StreamEvent> events;
    double t = obs.t;
    if (last_t_.has_value() && (t - *last_t_ > timeout_)) {
        auto ended = end_state(*last_t_, "stale", obs.source);
        events.insert(events.end(), ended.begin(), ended.end());
        current_.reset();
        candidate_.reset();
    }
    last_t_ = t;
    last_source_ = obs.source;

    auto value = classify(obs);
    if (!value.has_value()) {
        return events;
    }
    double conf = obs.conf.value_or(0.0);
    if (value == current_) {
        candidate_.reset();
        if (active() && conf > peak_conf_) {
            peak_conf_ = conf;
        }
        return events;
    }
    if (value != candidate_) {
        candidate_ = value;
        candidate_since_ = t;
        candidate_conf_ = conf;
    } else if (conf > candidate_conf_) {
        candidate_conf_ = conf;
    }

    if (t - candidate_since_ < delay_for(value) - EPSILON) {
        return events;
    }

    double begin = candidate_since_;
    auto ended = end_state(begin, "changed", obs.source);
    events.insert(events.end(), ended.begin(), ended.end());
    StateValue previous = current_.value_or(nullptr);
    current_ = value;
    candidate_.reset();

    if (tracked(value)) {
        ++count_;
        std::string id = name_ + "-" + std::to_string(count_);
        state_id_ = id;
        start_t_ = begin;
        peak_conf_ = candidate_conf_;

        StateStarted ev;
        ev.id = std::move(id);
        ev.name = name_;
        ev.source = obs.source;
        ev.t = begin;
        ev.confirmed_t = t;
        ev.value = *value;
        ev.previous = previous;
        ev.conf = candidate_conf_;
        events.push_back(std::move(ev));
    }

    return events;
}

std::vector<StreamEvent> StateMachine::finish(const std::string& reason) {
    double end_t = last_t_.value_or(start_t_);
    auto events = end_state(end_t, reason, last_source_);
    current_.reset();
    candidate_.reset();
    last_t_.reset();
    return events;
}

// ============================================================================
// EventMachine
// ============================================================================

EventMachine::EventMachine(std::string name, const FilterOptions& opts)
    : name_(std::move(name)),
      throttle_(opts.throttle.value_or(0.0)),
      min_conf_(opts.min_conf) {
    if (throttle_ < 0.0) {
        throw_invalid_config("throttle must be >= 0");
    }
}

Value EventMachine::typed_value() const {
    return last_fired_ ? Value(*last_fired_) : Value(nullptr);
}

nlohmann::json EventMachine::current_value() const {
    return last_fired_ ? nlohmann::json(*last_fired_) : nlohmann::json(nullptr);
}

std::vector<StreamEvent> EventMachine::answer(Observation obs, const nlohmann::json& value) {
    auto it = value.find("moment");
    if (it == value.end() || !it->is_boolean() || !it->get<bool>()) return {};
    double conf = obs.conf.value_or(0.0);
    if (min_conf_.has_value() && conf < *min_conf_) {
        return {};
    }
    double onset = obs.onset.value_or(obs.t);
    last_fired_ = onset;
    ++count_;
    if (!admit(onset)) {
        return {};
    }
    EventFired ev;
    ev.name = name_;
    ev.source = obs.source;
    ev.t = onset;
    ev.conf = conf;
    ev.where_loc = obs.where_loc;
    return {std::move(ev)};
}

bool EventMachine::admit(double t) noexcept {
    if (throttle_ <= 0.0) {
        return true;
    }
    if (last_delivered_.has_value() && (t - *last_delivered_ < throttle_)) {
        return false;
    }
    last_delivered_ = t;
    return true;
}

// ============================================================================
// CountMachine
// ============================================================================

CountMachine::CountMachine(std::string name, const FilterOptions& opts)
    : name_(std::move(name)),
      window_(opts.window.value_or(1.0)),
      deadband_(opts.deadband.value_or(0.6)),
      integer_(opts.integer.value_or(true)),
      min_conf_(opts.min_conf) {
    if (window_ < 0.0 || deadband_ < 0.0) {
        throw_invalid_config("window and deadband must be >= 0");
    }
}

Value CountMachine::typed_value() const {
    return level_ ? Value(*level_) : Value(nullptr);
}

nlohmann::json CountMachine::current_value() const {
    return level_ ? nlohmann::json(*level_) : nlohmann::json(nullptr);
}

std::vector<StreamEvent> CountMachine::answer(Observation obs, const nlohmann::json& value) {
    auto it = value.find("count");
    if (it == value.end()) return {};
    obs.value = *it;
    return update_obs(obs);
}

std::vector<StreamEvent> CountMachine::update_obs(const Observation& obs) {
    double conf = obs.conf.value_or(0.0);
    if (min_conf_.has_value() && conf < *min_conf_) {
        return {};
    }
    if (!obs.value.has_value()) {
        return {};
    }

    double val = 0.0;
    const auto& v = *obs.value;
    if (v.is_boolean()) {
        val = v.get<bool>() ? 1.0 : 0.0;
    } else if (v.is_number()) {
        val = v.get<double>();
        if (!std::isfinite(val)) {
            return {};
        }
    } else if (v.is_string()) {
        auto parsed = parse_strict_double(v.get<std::string>());
        if (!parsed.has_value()) {
            return {};
        }
        val = *parsed;
    } else {
        return {};
    }

    samples_.emplace_back(obs.t, val);
    while (!samples_.empty() && (obs.t - samples_.front().first > window_)) {
        samples_.pop_front();
    }

    std::vector<double> vals;
    vals.reserve(samples_.size());
    for (const auto& s : samples_) {
        vals.push_back(s.second);
    }
    std::sort(vals.begin(), vals.end());

    size_t mid = vals.size() / 2;
    double smoothed = vals[mid];
    if (vals.size() % 2 == 0) {
        const double a = vals[mid - 1], b = vals[mid];
        const double sum = a + b;
        smoothed = std::isfinite(sum) ? sum / 2 : a / 2 + b / 2;
    }

    if (level_.has_value() && std::abs(smoothed - *level_) < deadband_) {
        return {};
    }

    double new_level = integer_ ? round_half_to_even(smoothed) : smoothed;
    if (level_.has_value() && *level_ == new_level) {
        return {};
    }

    std::optional<double> previous = level_;
    level_ = new_level;

    CountChanged ev;
    ev.name = name_;
    ev.source = obs.source;
    ev.t = obs.t;
    ev.count_value = new_level;
    ev.count_previous = previous;
    return {std::move(ev)};
}

// ============================================================================
// LocationMachine
// ============================================================================

LocationMachine::LocationMachine(bool is_points, const FilterOptions& opts)
    : is_points_(is_points),
      min_conf_(opts.min_conf) {}

std::vector<StreamEvent> LocationMachine::answer(Observation obs, const nlohmann::json& value) {
    if (min_conf_.has_value() && obs.conf.value_or(0.0) < *min_conf_) {
        return {};
    }
    // Explicit null clears an offline observation. A malformed tuple does not.
    if (value.is_null()) {
        locations_.clear();
        return {};
    }
    const auto items = value.find(kind());
    if (items == value.end() || !items->is_array()) return {};
    for (const auto& item : *items) {
        if (!detail::valid_location(item, is_points_)) return {};
    }
    locations_ = *items;
    return {};
}

Value LocationMachine::typed_value() const {
    std::vector<Location> locations;
    locations.reserve(locations_.size());
    for (const auto& item : locations_) locations.push_back(detail::read_location(item, is_points_));
    return locations;
}

nlohmann::json LocationMachine::current_value() const {
    return locations_;
}

// ============================================================================
// FilterCore
// ============================================================================

FilterCore::FilterCore(const nlohmann::json& questions, const nlohmann::json& filters) {
    init_from_json(questions, filters);
}

FilterCore::FilterCore(const std::string& questions_json, const std::string& filters_json) {
    nlohmann::json q;
    try {
        q = nlohmann::json::parse(questions_json);
    } catch (const std::exception& e) {
        throw_invalid_config(std::string("invalid questions JSON: ") + e.what());
    }
    nlohmann::json f = nlohmann::json::object();
    if (!filters_json.empty()) {
        try {
            f = nlohmann::json::parse(filters_json);
        } catch (const std::exception& e) {
            throw_invalid_config(std::string("invalid filters JSON: ") + e.what());
        }
    }
    init_from_json(q, f);
}

void FilterCore::init_from_json(const nlohmann::json& questions, const nlohmann::json& filters) {
    const auto known = detail::validate_questions(questions);
    if (!filters.is_null() && !filters.is_object()) {
        throw_invalid_config("filters must be a JSON object");
    }

    if (filters.is_object()) {
        for (auto it = filters.begin(); it != filters.end(); ++it) {
            if (known.find(it.key()) == known.end()) {
                throw_invalid_config("filter references unknown question id '" + it.key() + "'");
            }
        }
    }

    order_.reserve(questions.size());
    for (const auto& q : questions) {
        std::string id = q["id"].get<std::string>();
        FilterOptions opts;
        if (filters.is_object() && filters.contains(id)) {
            opts = FilterOptions::from_json(filters[id]);
        }

        const auto& kind = q["type"];
        const auto type = kind.is_string() ? kind.get<std::string>() : kind.begin().key();
        if ((type != "yes_no" && type != "choice" && (opts.debounce || opts.hysteresis || opts.timeout)) ||
            (type != "count" && (opts.window || opts.deadband || opts.integer)) ||
            (type != "moment" && opts.throttle)) {
            throw_invalid_config("incompatible filter for question '" + id + "'");
        }
        auto require_signal = [&](const char* signal) {
            if (opts.signal && *opts.signal != signal) {
                throw_invalid_config("signal '" + *opts.signal + "' incompatible with question type '" + type + "'");
            }
        };
        if (type == "yes_no" || type == "choice") {
            require_signal("state");
            machines_.emplace(id, StateMachine(id, type == "yes_no", opts));
        } else if (type == "points" || type == "boxes") {
            require_signal("location");
            machines_.emplace(id, LocationMachine(type == "points", opts));
        } else if (type == "count") {
            require_signal("count");
            machines_.emplace(id, CountMachine(id, opts));
        } else if (type == "moment") {
            require_signal("event");
            machines_.emplace(id, EventMachine(id, opts));
        } else {
            throw_invalid_config("invalid question type for '" + id + "'");
        }
        order_.push_back(std::move(id));
    }
}

void FilterCore::record_events(const std::vector<StreamEvent>& emitted) {
    for (const auto& ev : emitted) {
        events_.push_back(ev);
    }
    while (events_.size() > MAX_TIMELINE_EVENTS) {
        events_.pop_front();
    }
}

std::vector<StreamEvent> FilterCore::process_answer(
    double t,
    const std::string& source,
    const nlohmann::json& ans
) {
    if (!ans.is_object() || !ans.contains("question") || !ans["question"].is_string()) {
        return {};
    }
    std::string qid = ans["question"].get<std::string>();
    auto it = machines_.find(qid);
    if (it == machines_.end() || !ans.contains("value")) {
        return {};
    }
    std::optional<double> conf;
    if (ans.contains("confidence") && ans["confidence"].is_number()) {
        conf = ans["confidence"].get<double>();
    } else if (ans.contains("conf") && ans["conf"].is_number()) {
        conf = ans["conf"].get<double>();
    }
    const auto& val = ans["value"];

    Observation base_obs;
    base_obs.t = t;
    base_obs.source = (ans.contains("source") && ans["source"].is_string())
        ? ans["source"].get<std::string>()
        : source;
    base_obs.conf = conf;
    if (ans.contains("probs") && ans["probs"].is_object()) {
        for (auto pit = ans["probs"].begin(); pit != ans["probs"].end(); ++pit) {
            if (pit.value().is_number()) {
                base_obs.probs[pit.key()] = pit.value().get<double>();
            }
        }
    }
    if (ans.contains("onset") && ans["onset"].is_number()) {
        base_obs.onset = ans["onset"].get<double>();
    }
    if (ans.contains("where") && !ans["where"].is_null()) {
        base_obs.where_loc = parse_where(ans["where"]);
    }

    return std::visit([&](auto& machine) {
        return machine.answer(std::move(base_obs), val);
    }, it->second);
}

std::vector<StreamEvent> FilterCore::process_frame(const nlohmann::json& frame_result) {
    std::vector<StreamEvent> emitted;
    if (!frame_result.is_object() || !frame_result.contains("t") || !detail::is_finite_number(frame_result["t"])) {
        throw SpanError(ErrorCode::InvalidInput, "frame_result needs a numeric t");
    }
    if (machines_.empty()) return {};
    const double t = frame_result["t"].get<double>();
    std::string source = (frame_result.contains("source") && frame_result["source"].is_string())
        ? frame_result["source"].get<std::string>()
        : "span-03";
    if (frame_result.contains("answers") && frame_result["answers"].is_array()) {
        for (const auto& ans : frame_result["answers"]) {
            auto evs = process_answer(t, source, ans);
            emitted.insert(emitted.end(), evs.begin(), evs.end());
        }
    }
    record_events(emitted);
    return emitted;
}

std::string FilterCore::process_result_json(const std::string& frame_result_json) {
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(frame_result_json);
    } catch (const std::exception& e) {
        throw SpanError(
            ErrorCode::InvalidInput,
            std::string("invalid frame_result JSON: ") + e.what()
        );
    }
    auto emitted = process_frame(j);
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& ev : emitted) {
        arr.push_back(event_json(ev));
    }
    return arr.dump();
}

std::vector<StreamEvent> FilterCore::finish(const std::string& reason) {
    std::vector<StreamEvent> emitted;
    for (const auto& name : order_) {
        auto it = machines_.find(name);
        if (it != machines_.end()) {
            if (auto* sm = std::get_if<StateMachine>(&it->second)) {
                auto evs = sm->finish(reason);
                emitted.insert(emitted.end(), evs.begin(), evs.end());
            }
        }
    }
    record_events(emitted);
    return emitted;
}

std::string FilterCore::finish_json(const std::string& reason) {
    auto emitted = finish(reason);
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& ev : emitted) {
        arr.push_back(event_json(ev));
    }
    return arr.dump();
}

Values FilterCore::values() const {
    Values out;
    for (const auto& [name, machine] : machines_) {
        out.emplace(name, std::visit([](const auto& m) { return m.typed_value(); }, machine));
    }
    return out;
}

std::string FilterCore::values_json() const {
    nlohmann::json out = nlohmann::json::object();
    for (const auto& [name, machine] : machines_) {
        out[name] = std::visit([](const auto& m) { return m.current_value(); }, machine);
    }
    return out.dump();
}

std::string FilterCore::events_json() const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& ev : events_) {
        arr.push_back(event_json(ev));
    }
    return arr.dump();
}

std::string FilterCore::timeline_text() const {
    std::string out;
    char buf[256];
    for (size_t i = 0; i < events_.size(); ++i) {
        if (i > 0) {
            out.push_back('\n');
        }
        std::visit([&](const auto& ev) {
            using T = std::decay_t<decltype(ev)>;
            if constexpr (std::is_same_v<T, StateStarted>) {
                std::string val_str = state_json(ev.value).dump();
                std::snprintf(buf, sizeof(buf), "%6.1fs  START  ", ev.t);
                out += buf;
                out += ev.name + "=" + val_str;
                std::snprintf(buf, sizeof(buf), " (conf=%.2f)", ev.conf);
                out += buf;
            }
            if constexpr (std::is_same_v<T, StateEnded>) {
                std::snprintf(buf, sizeof(buf), "%6.1fs  END    ", ev.t);
                out += buf;
                out += ev.name;
                std::snprintf(buf, sizeof(buf), " (%.1fs, ", ev.duration);
                out += buf;
                out += ev.reason + ")";
            }
            if constexpr (std::is_same_v<T, EventFired>) {
                std::snprintf(buf, sizeof(buf), "%6.1fs  FIRED  ", ev.t);
                out += buf;
                out += ev.name;
                std::snprintf(buf, sizeof(buf), " (conf=%.2f)", ev.conf);
                out += buf;
            }
            if constexpr (std::is_same_v<T, CountChanged>) {
                std::string prev_str = ev.count_previous
                    ? format_number(*ev.count_previous)
                    : "none";
                std::snprintf(buf, sizeof(buf), "%6.1fs  COUNT  ", ev.t);
                out += buf;
                out += ev.name + ": " + prev_str + " -> " + format_number(ev.count_value);
            }
        }, events_[i]);
    }
    return out;
}


std::string event_to_json(const StreamEvent& event) { return event_json(event).dump(); }

FilterEngine::FilterEngine(const std::string& questions, const std::string& filters)
    : core_(std::make_unique<FilterCore>(questions, filters)) {}
FilterCore& FilterEngine::core() const {
    if (!core_) throw SpanError(ErrorCode::InvalidInput, "filter engine has been moved");
    return *core_;
}

FilterEngine::~FilterEngine() = default;
FilterEngine::FilterEngine(FilterEngine&&) noexcept = default;
FilterEngine& FilterEngine::operator=(FilterEngine&&) noexcept = default;

std::vector<StreamEvent> FilterEngine::process_frame(const std::string& raw) {
    try {
        return core().process_frame(nlohmann::json::parse(raw));
    } catch (const nlohmann::json::exception& e) {
        throw SpanError(ErrorCode::InvalidInput, e.what());
    }
}

std::string FilterEngine::process_result_json(const std::string& raw) {
    return core().process_result_json(raw);
}

std::vector<StreamEvent> FilterEngine::finish(const std::string& reason) { return core().finish(reason); }
std::string FilterEngine::finish_json(const std::string& reason) { return core().finish_json(reason); }
Values FilterEngine::values() const { return core().values(); }
std::string FilterEngine::values_json() const { return core().values_json(); }
const std::deque<StreamEvent>& FilterEngine::events() const noexcept {
    static const std::deque<StreamEvent> empty;
    return core_ ? core_->events() : empty;
}
std::string FilterEngine::events_json() const { return core().events_json(); }
std::string FilterEngine::timeline_text() const { return core().timeline_text(); }

} // namespace respan::span03
