#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace respan::span03 {

constexpr size_t MAX_VP9_FRAME_BYTES = 1024 * 1024;

struct Vp9FrameInfo {
    uint8_t profile = 0;
    bool is_keyframe = false;
    bool show_frame = false;
    std::optional<uint32_t> width;
    std::optional<uint32_t> height;

    bool operator==(const Vp9FrameInfo& other) const noexcept {
        return profile == other.profile
            && is_keyframe == other.is_keyframe
            && show_frame == other.show_frame
            && width == other.width
            && height == other.height;
    }
};

/// Inspect a raw VP9 frame (no WebM/IVF container) and extract keyframe/profile/size metadata.
Vp9FrameInfo parse_vp9_header(const uint8_t* data, size_t len);
Vp9FrameInfo parse_vp9_header(const std::vector<uint8_t>& bytes);

/// Convenience helper: returns true iff the buffer is a valid VP9 keyframe.
bool is_vp9_keyframe(const uint8_t* data, size_t len);
bool is_vp9_keyframe(const std::vector<uint8_t>& bytes);

} // namespace respan::span03
