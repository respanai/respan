#pragma once

#include "respan/span03/error.hpp"
#include <nlohmann/json.hpp>
#include <cstdint>
#include <deque>

namespace respan::span03::detail {

// The relay serializes reservations and cumulative acknowledgements. Only the
// lengths of unacknowledged payloads are needed to enforce both limits.
class InputWindow {
    static constexpr size_t min_bytes = 16u << 20;
    size_t slots = 1;
    size_t max_bytes = min_bytes;
    size_t bytes = 0;
    uint64_t sent = 0;
    std::deque<size_t> lengths;

public:
    InputWindow() = default;
    explicit InputWindow(const nlohmann::json& hello) {
        if (!hello.contains("input_window") && !hello.contains("input_window_bytes")) return;
        auto count = hello.find("input_window");
        auto cap = hello.find("input_window_bytes");
        if (count == hello.end() || !count->is_number_unsigned() || *count < 1 || *count > 32 ||
            cap == hello.end() || !cap->is_number_unsigned() || *cap < min_bytes || *cap > 2 * min_bytes)
            throw SpanError(ErrorCode::Protocol, "invalid relay input window");
        slots = count->get<size_t>();
        max_bytes = cap->get<size_t>();
    }
    size_t pending() const noexcept { return lengths.size(); }
    bool empty() const noexcept { return lengths.empty(); }
    bool fits(size_t size) const noexcept {
        return lengths.size() < slots && size <= max_bytes - bytes;
    }
    uint64_t reserve(size_t size) {
        if (!fits(size)) throw SpanError(ErrorCode::Protocol, "relay input window full");
        lengths.push_back(size);
        bytes += size;
        return sent++;
    }
    void acknowledge(const nlohmann::json& next) {
        auto acknowledged = sent - lengths.size();
        if (!next.is_number_unsigned() || next <= acknowledged || next > sent)
            throw SpanError(ErrorCode::Protocol, "unexpected input ack");
        for (auto end = next.get<uint64_t>(); acknowledged < end; ++acknowledged) {
            bytes -= lengths.front();
            lengths.pop_front();
        }
    }
};

} // namespace respan::span03::detail
