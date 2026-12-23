#include "replay_buffer.hpp"
#include "respan/span03/error.hpp"
#include "respan/span03/vp9.hpp"

#include <algorithm>
#include <limits>

namespace respan::span03 {

ReplayBuffer::ReplayBuffer(size_t max_bytes, size_t max_frames)
    : max_bytes_(std::max<size_t>(max_bytes, 64 * 1024)),
      max_frames_(std::max<size_t>(max_frames, 1)) {}

uint64_t ReplayBuffer::push(std::vector<uint8_t> vp9, uint64_t t_ms) {
    auto frame = reserve(std::move(vp9), t_ms);
    const auto seq = frame.seq;
    retain(std::move(frame));
    return seq;
}

BufferedFrame ReplayBuffer::reserve(std::vector<uint8_t> vp9, uint64_t t_ms) {
    Vp9FrameInfo info = parse_vp9_header(vp9);
    if (next_seq_ == 0 && !info.is_keyframe) {
        throw SpanError(
            ErrorCode::InvalidVp9,
            "the first VP9 frame (seq=0) must be a keyframe"
        );
    }
    return {next_seq_++, info.is_keyframe, std::move(vp9), t_ms};
}

void ReplayBuffer::retain(BufferedFrame frame) {
    attempted_ = frame.seq + 1;
    if (frame.is_keyframe) awaiting_keyframe_ = false;
    if (awaiting_keyframe_) return;
    total_bytes_ += frame.vp9.size();
    frames_.push_back(std::move(frame));
    enforce_caps();
}

void ReplayBuffer::record_result_received(uint64_t seq) noexcept {
    uint64_t candidate = (seq == std::numeric_limits<uint64_t>::max()) ? seq : (seq + 1);
    if (candidate > client_ack_) {
        client_ack_ = candidate;
    }
}

void ReplayBuffer::apply_server_ack(uint64_t ack_seq) noexcept {
    if (ack_seq > server_ack_) {
        server_ack_ = ack_seq;
    }

    uint64_t trim_before = server_ack_;
    for (size_t pos = 0; pos < frames_.size(); ++pos) {
        if (frames_[pos].seq >= server_ack_) {
            if (!frames_[pos].is_keyframe) {
                for (size_t i = pos; i > 0; --i) {
                    if (frames_[i - 1].is_keyframe) {
                        trim_before = frames_[i - 1].seq;
                        break;
                    }
                }
            }
            break;
        }
    }

    while (!frames_.empty() && frames_.front().seq < trim_before) {
        size_t sz = frames_.front().vp9.size();
        total_bytes_ = (sz <= total_bytes_) ? (total_bytes_ - sz) : 0;
        frames_.pop_front();
    }
}

std::vector<BufferedFrame> ReplayBuffer::resume(uint64_t ack) {
    apply_server_ack(ack);
    const auto first = frames_.empty() ? attempted_ : frames_.front().seq;
    if (first > ack) {
        throw SpanError(ErrorCode::Transport, "VP9 replay history exhausted", std::nullopt, std::nullopt, {}, false);
    }
    return frames_from(ack);
}

std::vector<BufferedFrame> ReplayBuffer::frames_from(uint64_t from_seq) const {
    if (frames_.empty()) {
        return {};
    }
    size_t idx = frames_.size();
    for (size_t i = 0; i < frames_.size(); ++i) {
        if (frames_[i].seq >= from_seq) {
            idx = i;
            break;
        }
    }
    if (idx == frames_.size()) {
        return {};
    }

    size_t start_idx = idx;
    if (!frames_[idx].is_keyframe) {
        for (size_t i = idx; i > 0; --i) {
            if (frames_[i - 1].is_keyframe) {
                start_idx = i - 1;
                break;
            }
        }
    }

    std::vector<BufferedFrame> out;
    out.reserve(frames_.size() - start_idx);
    for (size_t i = start_idx; i < frames_.size(); ++i) {
        out.push_back(frames_[i]);
    }
    return out;
}

std::vector<uint64_t> ReplayBuffer::buffered_seqs() const {
    std::vector<uint64_t> seqs;
    seqs.reserve(frames_.size());
    for (const auto& f : frames_) {
        seqs.push_back(f.seq);
    }
    return seqs;
}

void ReplayBuffer::enforce_caps() noexcept {
    while ((total_bytes_ > max_bytes_ || frames_.size() > max_frames_) && !frames_.empty()) {
        size_t next_kf = frames_.size();
        for (size_t i = 1; i < frames_.size(); ++i) {
            if (frames_[i].is_keyframe) {
                next_kf = i;
                break;
            }
        }
        if (next_kf < frames_.size()) {
            // Evict the oldest whole GOP so the new head is always a keyframe.
            for (size_t i = 0; i < next_kf && !frames_.empty(); ++i) {
                size_t sz = frames_.front().vp9.size();
                total_bytes_ = (sz <= total_bytes_) ? (total_bytes_ - sz) : 0;
                frames_.pop_front();
            }
        } else {
            // Single GOP (including an oversized lone keyframe) exceeds cap and no later
            // keyframe exists: evict the whole GOP and await the next keyframe.
            clear_frames();
            awaiting_keyframe_ = true;
            break;
        }
    }
}

} // namespace respan::span03
