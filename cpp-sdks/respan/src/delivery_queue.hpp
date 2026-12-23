#pragma once

#include "respan/span03/error.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace respan::span03::detail {

template <class T>
class DeliveryQueue {
public:
    using Preserve = bool (*)(const T&);
    explicit DeliveryQueue(std::size_t capacity, Preserve preserve = nullptr)
        : capacity_(capacity), preserve_(preserve) {}

    void push(T value) {
        {
            std::lock_guard lock(mu_);
            if (closed_) return;
            if (items_.size() == capacity_) {
                auto victim = items_.begin();
                if (preserve_) {
                    victim = std::find_if_not(victim, items_.end(), preserve_);
                    if (victim == items_.end()) {
                        if (!preserve_(value)) return;
                        victim = items_.begin();
                    }
                }
                if (!preserve_) overflow_ = true;
                items_.erase(victim);
            }
            items_.push_back(std::move(value));
        }
        ready_.notify_one();
    }

    void close(std::optional<SpanError> failure = {}, std::vector<T> final_items = {}) {
        {
            std::lock_guard lock(mu_);
            if (closed_) return;
            // Each active signal contributes at most one final event beyond the live limit.
            for (auto& item : final_items) items_.push_back(std::move(item));
            failure_ = std::move(failure);
            closed_ = true;
        }
        ready_.notify_all();
    }

    std::optional<T> receive(int64_t timeout_ms) {
        std::unique_lock lock(mu_);
        auto available = [&] { return closed_ || !items_.empty(); };
        if (timeout_ms < 0) {
            ready_.wait(lock, available);
        } else if (!available() &&
                   (timeout_ms == 0 || !ready_.wait_for(lock, std::chrono::milliseconds(timeout_ms), available))) {
            throw SpanError(ErrorCode::Timeout, "receive timed out");
        }
        if (std::exchange(overflow_, false)) {
            ready_.notify_one();
            throw SpanError(ErrorCode::ResultOverflow, "unread results were evicted");
        }
        if (items_.empty()) {
            if (failure_) throw *failure_;
            return std::nullopt;
        }
        T item = std::move(items_.front());
        items_.pop_front();
        return item;
    }

private:
    const std::size_t capacity_;
    const Preserve preserve_;
    std::mutex mu_;
    std::condition_variable ready_;
    std::deque<T> items_;
    std::optional<SpanError> failure_;
    bool closed_ = false;
    bool overflow_ = false;
};

} // namespace respan::span03::detail
