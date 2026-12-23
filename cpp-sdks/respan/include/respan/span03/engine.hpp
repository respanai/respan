#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace respan::span03 {

constexpr size_t MAX_TIMELINE_EVENTS = 10000;

/// Spatial location attached to an observation or fired event.
struct WhereLoc {
    std::optional<std::array<double, 2>> point;
    std::optional<std::array<double, 4>> box_coords;
};

struct Point { double x, y; };
struct Box { double x0, y0, x1, y1; };
using Location = std::variant<Point, Box>;
using Value = std::variant<std::nullptr_t, bool, double, std::string, std::vector<Location>>;
using Values = std::map<std::string, Value>;
using StateValue = std::variant<std::nullptr_t, bool, std::string>;

struct StateStarted {
    std::string id, name, source;
    double t = 0, confirmed_t = 0;
    StateValue value = nullptr, previous = nullptr;
    double conf = 0;
};

struct StateEnded {
    std::string id, name, source;
    double t = 0, start_t = 0, duration = 0;
    StateValue value = nullptr;
    double peak_conf = 0;
    std::string reason;
};

struct EventFired {
    std::string name, source;
    double t = 0, conf = 0;
    std::optional<WhereLoc> where_loc;
};

struct CountChanged {
    std::string name, source;
    double t = 0, count_value = 0;
    std::optional<double> count_previous;
};

using StreamEvent = std::variant<StateStarted, StateEnded, EventFired, CountChanged>;
std::string event_to_json(const StreamEvent& event);

class FilterCore;

/// Standalone filters for offline processing of v2 frame results.
class FilterEngine {
public:
    explicit FilterEngine(const std::string& questions_json, const std::string& filters_json = "");
    ~FilterEngine();
    FilterEngine(FilterEngine&&) noexcept;
    FilterEngine& operator=(FilterEngine&&) noexcept;

    std::vector<StreamEvent> process_frame(const std::string& frame_result_json);
    std::string process_result_json(const std::string& frame_result_json);
    std::vector<StreamEvent> finish(const std::string& reason = "stream_ended");
    std::string finish_json(const std::string& reason = "stream_ended");
    Values values() const;
    std::string values_json() const;
    const std::deque<StreamEvent>& events() const noexcept;
    std::string events_json() const;
    std::string timeline_text() const;

private:
    FilterCore& core() const;
    std::unique_ptr<FilterCore> core_;
};

} // namespace respan::span03
