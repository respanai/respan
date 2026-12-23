#pragma once

#include "respan/span03/vp9.hpp"
#include "respan/span03/error.hpp"
#include <cstdint>
#include <vector>

namespace fixtures {
struct V2Frame {
    uint64_t seq;
    uint64_t t_ms;
    std::vector<uint8_t> vp9;
};

inline V2Frame decode_v2_frame(const uint8_t* payload, size_t len) {
    constexpr size_t FRAME_HEADER_BYTES = 16;
    if (!payload || len <= FRAME_HEADER_BYTES) {
        throw respan::span03::SpanError(respan::span03::ErrorCode::InvalidVp9,
            "binary frame too short (" + std::to_string(len) + " bytes; expected > 16)"
        );
    }
    uint64_t seq = 0, t_ms = 0;
    for (size_t i = 0; i < sizeof(seq); ++i) {
        t_ms = (t_ms << 8) | static_cast<uint64_t>(payload[i + 8]);
        seq = (seq << 8) | static_cast<uint64_t>(payload[i]);
    }
    const uint8_t* vp9_ptr = payload + FRAME_HEADER_BYTES;
    size_t vp9_len = len - FRAME_HEADER_BYTES;
    (void)respan::span03::parse_vp9_header(vp9_ptr, vp9_len);
    std::vector<uint8_t> vp9(vp9_ptr, vp9_ptr + vp9_len);
    return {seq, t_ms, std::move(vp9)};
}

inline V2Frame decode_v2_frame(const std::vector<uint8_t>& payload) {
    return decode_v2_frame(payload.data(), payload.size());
}

inline std::vector<uint8_t> synthetic_vp9_keyframe(
    uint16_t width,
    uint16_t height,
    const std::vector<uint8_t>& extra = {}
) {
    std::vector<uint8_t> bits;
    auto push_bits = [&](uint32_t val, size_t count) {
        for (size_t i = count; i > 0; --i) {
            bits.push_back(static_cast<uint8_t>((val >> (i - 1)) & 1u));
        }
    };

    push_bits(0b10u, 2); // frame_marker = 2
    push_bits(0u, 2);    // profile 0
    push_bits(0u, 1);    // show_existing_frame = 0
    push_bits(0u, 1);    // frame_type = 0 (keyframe)
    push_bits(1u, 1);    // show_frame = 1
    push_bits(0u, 1);    // error_resilient = 0
    push_bits(0x49u, 8);
    push_bits(0x83u, 8);
    push_bits(0x42u, 8);
    push_bits(0u, 3);    // color_space = 0
    push_bits(0u, 1);    // color_range = 0
    uint32_t w_minus_1 = width > 0 ? static_cast<uint32_t>(width - 1) : 0u;
    uint32_t h_minus_1 = height > 0 ? static_cast<uint32_t>(height - 1) : 0u;
    push_bits(w_minus_1, 16);
    push_bits(h_minus_1, 16);

    size_t num_bytes = (bits.size() + 7) / 8;
    std::vector<uint8_t> bytes;
    bytes.reserve(num_bytes + extra.size());
    for (size_t i = 0; i < bits.size(); i += 8) {
        uint8_t b = 0;
        for (size_t j = 0; j < 8 && (i + j) < bits.size(); ++j) {
            b |= static_cast<uint8_t>(bits[i + j] << (7 - j));
        }
        bytes.push_back(b);
    }
    bytes.insert(bytes.end(), extra.begin(), extra.end());
    return bytes;
}

inline std::vector<uint8_t> synthetic_vp9_delta(const std::vector<uint8_t>& extra = {}) {
    std::vector<uint8_t> out = {0x86, 0x00, 0x00};
    out.insert(out.end(), extra.begin(), extra.end());
    return out;
}

} // namespace fixtures
