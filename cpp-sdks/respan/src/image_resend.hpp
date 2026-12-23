#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>
#include <vector>

namespace respan::span03 {

inline constexpr size_t MAX_RESEND_IMAGES = 256;
inline constexpr size_t MAX_RESEND_BYTES = 32 * 1024 * 1024;

// The images a stream sent and has no answer for yet, kept to resend after a reconnect.
// Results come in input order, so a result naming client_seq k answers every image up to k:
// an earlier image with no result of its own was dropped. A reattach names the oldest image
// kept as image_base and resends the kept images in order; the gateway skips the ones it
// already received and encodes the ones lost with the old socket.
// Shared cases: spec/protocol/image_resend.json.
class ImageResend {
public:
    explicit ImageResend(size_t max_images = MAX_RESEND_IMAGES, size_t max_bytes = MAX_RESEND_BYTES)
        : max_images_(max_images), max_bytes_(max_bytes) {}

    // Images written to a socket at least once (each one's index is its order).
    uint64_t sent() const noexcept { return sent_; }

    // Keeps an image about to be written; past the limits the oldest go, never the newest.
    void record_sent(std::vector<uint8_t> image) {
        kept_bytes_ += image.size();
        kept_.emplace_back(sent_++, std::move(image));
        while (kept_.size() > 1 && (kept_.size() > max_images_ || kept_bytes_ > max_bytes_)) {
            pop_oldest();
        }
    }

    // Records a result for image client_seq. False for a duplicate of one answered.
    bool answered(uint64_t client_seq) {
        if (client_seq < answered_) return false;
        answered_ = client_seq + 1;
        while (!kept_.empty() && kept_.front().first <= client_seq) pop_oldest();
        return true;
    }

    // The index the next socket's first image has: none on a stream that sent no image.
    std::optional<uint64_t> image_base() const noexcept {
        if (!sent_) return std::nullopt;
        return kept_.empty() ? sent_ : kept_.front().first;
    }

    // The kept images, oldest first: resent on a new socket before any new image.
    std::vector<std::vector<uint8_t>> unanswered() const {
        std::vector<std::vector<uint8_t>> images;
        images.reserve(kept_.size());
        for (const auto& kept : kept_) images.push_back(kept.second);
        return images;
    }

private:
    void pop_oldest() {
        kept_bytes_ -= kept_.front().second.size();
        kept_.pop_front();
    }

    size_t max_images_;
    size_t max_bytes_;
    std::deque<std::pair<uint64_t, std::vector<uint8_t>>> kept_;
    size_t kept_bytes_ = 0;
    uint64_t sent_ = 0;
    uint64_t answered_ = 0;
};

} // namespace respan::span03
