#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace respan::span03 {

enum class Vp9Backend { Auto, GStreamer, FFmpeg };

struct Vp9SourceOptions {
    Vp9Backend backend = Vp9Backend::Auto;
    int fps = 5;
    int res = 640;
    int keyint = 0; // two seconds
};

/// Local file or RTSP capture on macOS, Windows and Linux. Destruction stops the worker.
class Vp9Source {
public:
    explicit Vp9Source(const std::string& source, Vp9SourceOptions options = {});
    ~Vp9Source();
    Vp9Source(Vp9Source&&) noexcept;
    Vp9Source& operator=(Vp9Source&&) noexcept;
    Vp9Source(const Vp9Source&) = delete;
    Vp9Source& operator=(const Vp9Source&) = delete;
    Vp9Backend backend() const noexcept;
    /// Returns nullopt on clean EOF. Throws on a broken stream.
    std::optional<std::vector<uint8_t>> next_frame();

private:
    friend class SpanClient;
    static Vp9Source copy(const std::string& source);
    const std::string& codec() const;
    uint64_t pts() const;
    Vp9Source() = default;
    struct Capture;
    std::unique_ptr<Capture> capture_;
};

} // namespace respan::span03
