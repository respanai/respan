#include "respan/span03/vp9.hpp"
#include "protocol.hpp"
#include "respan/span03/error.hpp"

#include <cstdio>
#include <string>

namespace respan::span03 {

namespace {

class BitReader {
public:
    BitReader(const uint8_t* data, size_t len) : data_(data), len_(len), bit_pos_(0) {}

    std::optional<uint32_t> read_bits(size_t count) {
        if (count == 0) {
            return 0u;
        }
        if (bit_pos_ + count > len_ * 8) {
            return std::nullopt;
        }
        uint32_t out = 0;
        for (size_t i = 0; i < count; ++i) {
            uint8_t byte = data_[bit_pos_ / 8];
            unsigned shift = 7u - static_cast<unsigned>(bit_pos_ % 8);
            out = (out << 1) | static_cast<uint32_t>((byte >> shift) & 1u);
            ++bit_pos_;
        }
        return out;
    }

    std::optional<uint8_t> read_bit() {
        auto v = read_bits(1);
        if (!v) return std::nullopt;
        return static_cast<uint8_t>(*v);
    }
private:
    const uint8_t* data_;
    size_t len_;
    size_t bit_pos_;
};

[[noreturn]] void throw_invalid_vp9(const std::string& msg) {
    throw SpanError(ErrorCode::InvalidVp9, "invalid VP9 frame: " + msg);
}

} // namespace

Vp9FrameInfo parse_vp9_header(const uint8_t* data, size_t len) {
    if (!data || len == 0) {
        throw_invalid_vp9("empty VP9 frame");
    }
    if (len > MAX_VP9_FRAME_BYTES) {
        throw_invalid_vp9(
            "VP9 frame exceeds " + std::to_string(MAX_VP9_FRAME_BYTES)
            + " bytes (got " + std::to_string(len) + ")"
        );
    }

    BitReader r(data, len);
    auto frame_marker = r.read_bits(2);
    if (!frame_marker) {
        throw_invalid_vp9("truncated frame_marker");
    }
    if (*frame_marker != 2) {
        throw_invalid_vp9(
            "invalid VP9 frame_marker " + std::to_string(*frame_marker) + " (expected 2)"
        );
    }

    auto profile_low = r.read_bit();
    auto profile_high = r.read_bit();
    if (!profile_low || !profile_high) {
        throw_invalid_vp9("truncated profile");
    }
    uint8_t profile = static_cast<uint8_t>((*profile_high << 1) | *profile_low);
    if (profile == 3) {
        auto reserved = r.read_bit();
        if (!reserved) {
            throw_invalid_vp9("truncated profile reserved bit");
        }
        if (*reserved != 0) {
            throw_invalid_vp9("invalid VP9 profile 3 reserved bit");
        }
    }

    auto show_existing_frame = r.read_bit();
    if (!show_existing_frame) {
        throw_invalid_vp9("truncated show_existing_frame");
    }
    if (*show_existing_frame == 1) {
        return Vp9FrameInfo{profile, false, true, std::nullopt, std::nullopt};
    }

    auto frame_type = r.read_bit();
    auto show_frame_bit = r.read_bit();
    auto error_resilient = r.read_bit();
    if (!frame_type || !show_frame_bit || !error_resilient) {
        throw_invalid_vp9("truncated frame header");
    }

    bool show_frame = (*show_frame_bit == 1);
    bool is_keyframe = (*frame_type == 0);
    if (!is_keyframe) {
        return Vp9FrameInfo{profile, false, show_frame, std::nullopt, std::nullopt};
    }

    // Keyframes carry sync code 0x49 0x83 0x42 immediately after error_resilient_mode.
    auto sync0 = r.read_bits(8);
    auto sync1 = r.read_bits(8);
    auto sync2 = r.read_bits(8);
    if (!sync0 || !sync1 || !sync2) {
        throw_invalid_vp9("truncated keyframe sync code");
    }
    if (*sync0 != 0x49 || *sync1 != 0x83 || *sync2 != 0x42) {
        char buf[64];
        std::snprintf(
            buf,
            sizeof(buf),
            "invalid VP9 keyframe sync code: 0x%02x 0x%02x 0x%02x",
            *sync0,
            *sync1,
            *sync2
        );
        throw_invalid_vp9(buf);
    }

    // Color config (VP9 spec section 6.2.2) before frame_size.
    if (profile >= 2) {
        if (!r.read_bit()) {
            throw_invalid_vp9("truncated bit_depth");
        }
    }
    auto color_space = r.read_bits(3);
    if (!color_space) {
        throw_invalid_vp9("truncated color_space");
    }
    if (*color_space != 7) {
        if (!r.read_bit()) { // color_range
            throw_invalid_vp9("truncated color_range");
        }
        if (profile == 1 || profile == 3) {
            if (!r.read_bit() || !r.read_bit() || !r.read_bit()) {
                throw_invalid_vp9("truncated color subsampling");
            }
        }
    } else if (profile == 1 || profile == 3) {
        if (!r.read_bit()) { // reserved_zero
            throw_invalid_vp9("truncated color reserved bit");
        }
    }

    // frame_size(): 16-bit (width - 1), 16-bit (height - 1).
    auto w = r.read_bits(16);
    auto h = r.read_bits(16);
    if (!w || !h) {
        throw_invalid_vp9("truncated keyframe frame_size");
    }
    std::optional<uint32_t> width = static_cast<uint32_t>(*w + 1);
    std::optional<uint32_t> height = static_cast<uint32_t>(*h + 1);

    return Vp9FrameInfo{profile, true, show_frame, width, height};
}

Vp9FrameInfo parse_vp9_header(const std::vector<uint8_t>& bytes) {
    return parse_vp9_header(bytes.data(), bytes.size());
}

bool is_vp9_keyframe(const uint8_t* data, size_t len) {
    return parse_vp9_header(data, len).is_keyframe;
}

bool is_vp9_keyframe(const std::vector<uint8_t>& bytes) {
    return is_vp9_keyframe(bytes.data(), bytes.size());
}

std::vector<uint8_t> detail::pack_frame(uint64_t seq, const uint8_t* vp9_data, size_t vp9_len, uint64_t t_ms) {
    std::vector<uint8_t> out;
    out.reserve(sizeof(seq) + sizeof(t_ms) + vp9_len);
    for (int shift = 56; shift >= 0; shift -= 8) {
        out.push_back(static_cast<uint8_t>((seq >> shift) & 0xffu));
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        out.push_back(static_cast<uint8_t>((t_ms >> shift) & 0xffu));
    }
    out.insert(out.end(), vp9_data, vp9_data + vp9_len);
    return out;
}

} // namespace respan::span03
