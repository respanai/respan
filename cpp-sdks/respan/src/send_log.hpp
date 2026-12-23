#pragma once

#include "respan/span03/client.hpp"
#include "image_resend.hpp"
#include "replay_buffer.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <utility>
#include <variant>

namespace respan::span03 {

class SendLog {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point started_ = Clock::now();
    std::map<uint64_t, uint64_t> times_;
    uint64_t next_image_ = 0;

    void record(uint64_t seq, uint64_t ms) {
        times_[seq] = ms;
        if (times_.size() > DEFAULT_MAX_BUFFER_FRAMES) times_.erase(times_.begin());
    }

    [[noreturn]] static void mixed_input() {
        throw SpanError(ErrorCode::InvalidConfig, "cannot mix images and VP9 on one stream");
    }

public:
    ReplayBuffer replay;
    ImageResend images;

    uint64_t elapsed_ms() const {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - started_).count());
    }

    BufferedFrame vp9(const std::vector<uint8_t>& bytes, std::optional<uint64_t> timestamp) {
        if (next_image_) mixed_input();
        const auto last = times_.empty() ? 0 : times_.rbegin()->second;
        const auto ms = timestamp.value_or(times_.empty() ? elapsed_ms() : std::max(elapsed_ms(), last + 1));
        if (!times_.empty() && ms <= last) {
            throw SpanError(ErrorCode::InvalidConfig, "t_ms must strictly increase");
        }
        auto frame = replay.reserve(bytes, ms);
        record(frame.seq, ms);
        return frame;
    }

    bool has_pending(bool image_write_failed) const {
        return image_write_failed || next_image_ > images.sent() || replay.has_pending();
    }

    uint64_t image() {
        if (replay.next_seq()) mixed_input();
        record(next_image_, elapsed_ms());
        return next_image_++;
    }

    void finish() noexcept {
        replay.clear_frames();
        times_.clear();
    }

    double result_time(uint64_t input) const {
        const auto it = times_.find(input);
        return static_cast<double>(it == times_.end() ? elapsed_ms() : it->second) / 1000.0;
    }
};

namespace detail {

// The stream holds loop_mu for each operation. Only its worker drains the queue.
class OutboundQueue {
public:
    using Frame = std::variant<BufferedFrame, std::vector<uint8_t>>;

    uint64_t push_image(SendLog& log, const uint8_t* data, size_t len) {
        require_capacity();
        std::vector<uint8_t> bytes(data, data + len);
        const auto seq = log.image();
        frames_.emplace_back(std::move(bytes));
        return seq;
    }

    uint64_t push_vp9(SendLog& log, const std::vector<uint8_t>& bytes, std::optional<uint64_t> timestamp) {
        require_capacity();
        auto frame = log.vp9(bytes, timestamp);
        const auto seq = frame.seq;
        frames_.emplace_back(std::move(frame));
        return seq;
    }

    bool empty() const noexcept { return frames_.empty(); }
    void clear() noexcept { frames_.clear(); }
    size_t write_budget() const noexcept { return frames_.size(); }

    // A single consumer owns the front slot until the socket write returns.
    // A thrown write terminates the worker, which clears all queued frames.
    template<class Writer>
    bool write_one(std::unique_lock<std::mutex> lock, Writer write) {
        Frame frame = std::move(frames_.at(0));
        lock.unlock();
        const bool sent = write(std::move(frame));
        lock.lock();
        frames_.pop_front();
        return sent;
    }

private:
    void require_capacity() const {
        if (frames_.size() >= MAX_OUTBOUND_QUEUE) {
            throw SpanError(ErrorCode::Transport, "outbound frame queue full (max " + std::to_string(MAX_OUTBOUND_QUEUE) + ")");
        }
    }

    std::deque<Frame> frames_;
};

} // namespace detail
} // namespace respan::span03
