#pragma once

#include "respan/span03/engine.hpp"
#include <nlohmann/json.hpp>

namespace respan::span03 {

struct FrameResult;

/// Round half to even (Python `round()` / IEEE-754 banker's rounding pinned by `spec/signals/`).
double round_half_to_even(double x) noexcept;

/// Scalar or asymmetric (on, off) debounce duration in video seconds.
struct DebounceSpec {
    double on = 0.6;
    double off = 1.0;

    static DebounceSpec scalar(double v) noexcept { return DebounceSpec{v, v}; }
    static DebounceSpec pair(double on_s, double off_s) noexcept { return DebounceSpec{on_s, off_s}; }
};

/// Per-question signal selection and client-side filter parameters.
struct FilterOptions {
    std::optional<DebounceSpec> debounce;
    std::optional<std::pair<double, double>> hysteresis; // (upper, lower)
    std::optional<double> throttle;
    std::optional<double> timeout;
    std::optional<double> window;
    std::optional<double> deadband;
    std::optional<bool> integer;
    std::optional<double> min_conf;
    std::optional<std::string> signal;

    static FilterOptions from_json(const nlohmann::json& j);
};

/// Normalized input to the filter machines.
struct Observation {
    double t = 0.0;
    std::string source;
    std::optional<nlohmann::json> value;
    std::optional<double> conf;
    std::map<std::string, double> probs;
    std::optional<double> onset;
    std::optional<WhereLoc> where_loc;
};

class StateMachine {
public:
    const char* kind() const noexcept { return is_yes_no_ ? "yes_no" : "choice"; }
    StateMachine(std::string name, bool is_yes_no, const FilterOptions& opts);

    std::vector<StreamEvent> answer(Observation obs, const nlohmann::json& value);
    bool active() const noexcept;
    std::optional<double> since() const noexcept;
    Value typed_value() const;
    nlohmann::json current_value() const;

    std::vector<StreamEvent> finish(const std::string& reason = "stream_ended");

private:
    std::vector<StreamEvent> update_obs(const Observation& obs);
    bool tracked(const std::optional<StateValue>& val) const noexcept;
    double delay_for(const std::optional<StateValue>& val) const noexcept;
    std::optional<StateValue> classify(const Observation& obs) const;
    std::vector<StreamEvent> end_state(double t, const std::string& reason, const std::string& source);

    std::string name_;
    bool is_yes_no_ = true;
    double debounce_on_ = 0.6;
    double debounce_off_ = 1.0;
    std::optional<std::pair<double, double>> hysteresis_;
    double timeout_ = 3.0;
    std::optional<double> min_conf_;

    std::optional<StateValue> current_;
    std::optional<std::string> state_id_;
    double start_t_ = 0.0;
    double peak_conf_ = 0.0;
    std::optional<StateValue> candidate_;
    double candidate_since_ = 0.0;
    double candidate_conf_ = 0.0;
    std::optional<double> last_t_;
    std::string last_source_;
    uint64_t count_ = 0;
};

class EventMachine {
public:
    const char* kind() const noexcept { return "moment"; }
    EventMachine(std::string name, const FilterOptions& opts);

    std::optional<double> last_fired() const noexcept { return last_fired_; }
    uint64_t count() const noexcept { return count_; }
    std::vector<StreamEvent> answer(Observation obs, const nlohmann::json& value);
    Value typed_value() const;
    nlohmann::json current_value() const;

private:
    bool admit(double t) noexcept;
    std::string name_;
    double throttle_ = 0.0;
    std::optional<double> min_conf_;
    std::optional<double> last_fired_;
    uint64_t count_ = 0;
    std::optional<double> last_delivered_;
};

class CountMachine {
public:
    const char* kind() const noexcept { return "count"; }
    CountMachine(std::string name, const FilterOptions& opts);

    std::optional<double> level() const noexcept { return level_; }
    std::vector<StreamEvent> answer(Observation obs, const nlohmann::json& value);
    Value typed_value() const;
    nlohmann::json current_value() const;

private:
    std::vector<StreamEvent> update_obs(const Observation& obs);
    std::string name_;
    double window_ = 1.0;
    double deadband_ = 0.6;
    bool integer_ = true;
    std::optional<double> min_conf_;
    std::deque<std::pair<double, double>> samples_;
    std::optional<double> level_;
};

class LocationMachine {
public:
    const char* kind() const noexcept { return is_points_ ? "points" : "boxes"; }
    LocationMachine(bool is_points, const FilterOptions& opts);

    std::vector<StreamEvent> answer(Observation obs, const nlohmann::json& value);
    Value typed_value() const;
    nlohmann::json current_value() const;

private:
    bool is_points_ = true;
    std::optional<double> min_conf_;
    nlohmann::json locations_ = nlohmann::json::array();
};

/// Complete client-side 8-Filter perception engine (Filters + Events + Values + Timeline).
class FilterCore {
public:
    FilterCore(
        const nlohmann::json& questions,
        const nlohmann::json& filters = nlohmann::json::object()
    );
    FilterCore(
        const std::string& questions_json,
        const std::string& filters_json = ""
    );
    /// Process one FrameResult JSON object and return newly emitted semantic events.
    std::vector<StreamEvent> process_frame(const nlohmann::json& frame_result);

    /// Process one FrameResult JSON string and return emitted events as a JSON array string.
    std::string process_result_json(const std::string& frame_result_json);

    /// Close all active states when a stream ends.
    std::vector<StreamEvent> finish(const std::string& reason = "stream_ended");
    std::string finish_json(const std::string& reason = "stream_ended");

    /// Current filtered value per question (`stream.values`).
    Values values() const;
    std::string values_json() const;

    /// All emitted events recorded in timeline order (bounded at MAX_TIMELINE_EVENTS = 10,000).
    const std::deque<StreamEvent>& events() const noexcept { return events_; }
    std::string events_json() const;

    /// Render a human- and LLM-readable timeline summary.
    std::string timeline_text() const;

private:
    friend struct FilterInspector;
    using Machine = std::variant<StateMachine, EventMachine, CountMachine, LocationMachine>;

    void init_from_json(const nlohmann::json& questions, const nlohmann::json& filters);
    std::vector<StreamEvent> process_answer(double t, const std::string& source, const nlohmann::json& ans);
    void record_events(const std::vector<StreamEvent>& emitted);

    std::vector<std::string> order_;
    std::map<std::string, Machine> machines_;
    std::deque<StreamEvent> events_;
};

} // namespace respan::span03
