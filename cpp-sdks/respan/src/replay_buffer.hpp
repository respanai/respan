#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace respan::span03 {

constexpr size_t DEFAULT_MAX_BUFFER_BYTES = 40 * 1024 * 1024;
constexpr size_t DEFAULT_MAX_BUFFER_FRAMES = 3600;

struct BufferedFrame {
    uint64_t seq = 0;
    bool is_keyframe = false;
    std::vector<uint8_t> vp9;
    uint64_t t_ms = 0;
};

/// Client-side keyframe-aligned VP9 replay buffer for Span-03 v2 reconnect recovery.
class ReplayBuffer {
public:
    explicit ReplayBuffer(
        size_t max_bytes = DEFAULT_MAX_BUFFER_BYTES,
        size_t max_frames = DEFAULT_MAX_BUFFER_FRAMES
    );

    std::vector<BufferedFrame> resume(uint64_t ack);
    bool has_pending() const noexcept { return next_seq_ > server_ack_ && next_seq_ > client_ack_; }
    uint64_t next_seq() const noexcept { return next_seq_; }
    uint64_t server_ack() const noexcept { return server_ack_; }
    uint64_t client_ack() const noexcept { return client_ack_; }
    size_t size() const noexcept { return frames_.size(); }
    bool empty() const noexcept { return frames_.empty(); }
    size_t total_bytes() const noexcept { return total_bytes_; }

    /// Record a new VP9 frame, validating its header and ensuring frame 0 is a keyframe.
    uint64_t push(std::vector<uint8_t> vp9, uint64_t t_ms = 0);

    // Assign in producer order. Only attempted writes consume replay capacity.
    BufferedFrame reserve(std::vector<uint8_t> vp9, uint64_t t_ms);
    void retain(BufferedFrame frame);
    void clear_frames() noexcept {
        frames_.clear();
        total_bytes_ = 0;
    }

    /// Record that the client received result `seq` (monotonic).
    void record_result_received(uint64_t seq) noexcept;

    /// Apply a server `{"type":"ack","seq"}`, preserving keyframe alignment when mid-GOP.
    void apply_server_ack(uint64_t ack_seq) noexcept;

    /// Return all buffered frames starting at the keyframe at or before `from_seq`.
    std::vector<BufferedFrame> frames_from(uint64_t from_seq) const;

    /// Convenience helper returning sequence numbers currently retained in the buffer.
    std::vector<uint64_t> buffered_seqs() const;

private:
    void enforce_caps() noexcept;

    std::deque<BufferedFrame> frames_;
    size_t total_bytes_ = 0;
    size_t max_bytes_;
    size_t max_frames_;
    uint64_t next_seq_ = 0;
    uint64_t attempted_ = 0;
    uint64_t server_ack_ = 0;
    uint64_t client_ack_ = 0;
    bool awaiting_keyframe_ = false;
};

} // namespace respan::span03
