#pragma once

#include "respan/span03/engine.hpp"
#include "respan/span03/error.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace respan::span03 {

constexpr const char* DEFAULT_BASE_URL = "https://gateway.respan.ai";
constexpr const char* DEFAULT_MODEL = "span-03";
constexpr size_t MIN_CHOICE_OPTIONS = 2;
constexpr size_t MAX_CHOICE_OPTIONS = 32;

// Canonical Span-03 v2 timeout & queue limit constants (spec/protocol/state_machine.json)
constexpr int HTTP_REQUEST_TIMEOUT_S = 30;
constexpr int WS_CONNECT_TIMEOUT_S = 15;
constexpr int END_DRAIN_TIMEOUT_S = 5;
constexpr int ACK_INTERVAL_S = 1;
constexpr uint64_t DEFAULT_HOLD_SECONDS = 60;
constexpr size_t MAX_RESULT_QUEUE = 1024;
constexpr size_t MAX_EVENT_QUEUE = 1024;
constexpr size_t MAX_OUTBOUND_QUEUE = 1024;
constexpr size_t MAX_WS_TX_BUFFER_BYTES = 16 * 1024 * 1024;

enum class StreamState {
    Connecting,
    Open,
    Reconnecting,
    Closing,
    Closed,
    Failed,
};

inline std::string stream_state_to_string(StreamState state) {
    switch (state) {
        case StreamState::Connecting:   return "connecting";
        case StreamState::Open:         return "open";
        case StreamState::Reconnecting: return "reconnecting";
        case StreamState::Closing:      return "closing";
        case StreamState::Closed:       return "closed";
        case StreamState::Failed:       return "failed";
    }
    return "closed";
}

struct CreateStreamResponse {
    std::string id;
    std::string ws_url;
    std::string token;
    double hold_seconds = DEFAULT_HOLD_SECONDS;

    std::string to_json() const;
};

struct StreamStatus {
    std::string id;
    std::optional<std::string> status;
    std::optional<uint64_t> last_seq_in;
    std::optional<uint64_t> last_result_out;
    std::optional<double> delay_ms;
    std::optional<double> elapsed_s;

    std::string to_json() const;
};

/// A watch question. Omit the ID to let watch assign q1, q2, ... in request order.
struct Question {
    enum class Kind { YesNo, Count, Choice, Points, Boxes, Moment };
    Kind kind;
    std::string text;
    std::optional<std::string> id;
    std::vector<std::string> options;
    bool heatmap = false;

    static Question yes_no(std::string text) { return {Kind::YesNo, std::move(text)}; }
    static Question count(std::string text) { return {Kind::Count, std::move(text)}; }
    static Question moment(std::string text) { return {Kind::Moment, std::move(text)}; }
    static Question choice(std::string text, std::vector<std::string> options) {
        return {Kind::Choice, std::move(text), std::move(options)};
    }
    static Question points(std::string text, bool heatmap = false) {
        return {Kind::Points, std::move(text), {}, heatmap};
    }
    static Question boxes(std::string text, bool heatmap = false) {
        return {Kind::Boxes, std::move(text), {}, heatmap};
    }

    Question with_id(std::string name) const {
        auto copy = *this;
        copy.id = std::move(name);
        return copy;
    }

private:
    Question(Kind kind, std::string text, std::vector<std::string> options = {}, bool heatmap = false)
        : kind(kind), text(std::move(text)), options(std::move(options)), heatmap(heatmap) {}
};

struct Answer {
    std::string question;
    std::string kind;
    Value value;
    std::optional<double> confidence;
};

struct FrameResult {
    uint64_t seq;
    std::optional<uint64_t> client_seq;
    double t;
    double latency_ms;
    std::optional<std::string> error;
    std::vector<Answer> answers;
};

class SpanClient;

/// An open Span-03 v2 live stream (RAII, move-only, thread-safe).
///
/// Manages background WebSocket I/O, bidirectional acks, keyframe-aligned VP9 replay on
/// transient disconnects (1001/1006/1011), zero-duplicate sequencing across reconnects,
/// fail-fast on permanent close codes (4001/4004/4009/4400/4402), and client-side 8-Filter
/// state/event/timeline tracking.
class LiveStream {
public:
    LiveStream(LiveStream&& other) noexcept;
    LiveStream& operator=(LiveStream&& other) noexcept;
    ~LiveStream();

    LiveStream(const LiveStream&) = delete;
    LiveStream& operator=(const LiveStream&) = delete;

    std::string stream_id() const;

    void set_max_fps(std::optional<double> max_fps);
    bool should_send() const;

    /// Push one raw VP9 frame (seq=0 must be a keyframe).
    /// Returns assigned sequence number. Never drops already-encoded VP9 frames.
    uint64_t send_vp9(const uint8_t* data, size_t len, std::optional<uint64_t> t_ms = std::nullopt);
    uint64_t send_vp9(const std::vector<uint8_t>& vp9_bytes, std::optional<uint64_t> t_ms = std::nullopt);

    /// Push one raw JPEG/PNG/WebP image frame to an ingress edge transcoder (e.g. `span-ingress`).
    /// Skips local VP9 header validation and forwards raw image bytes.
    std::optional<uint64_t> send_image(const uint8_t* data, size_t len);
    std::optional<uint64_t> send_image(const std::vector<uint8_t>& image_bytes);

    /// After ErrorCode::ResultOverflow, read again for retained results.
    /// Wait for the next typed FrameResult, or std::nullopt at clean end.
    /// Zero polls, negative waits indefinitely. A deadline raises ErrorCode::Timeout.
    /// Throws SpanError if the stream failed fatally (e.g. 4001/4004 or reconnect timeout).
    std::optional<FrameResult> receive_result(int64_t timeout_ms = 5000);
    std::optional<std::string> receive_result_json(int64_t timeout_ms = 5000);

    /// Wait for the next filtered StreamEvent, with the same timeout and end semantics as receive_result.
    std::optional<StreamEvent> receive_event(int64_t timeout_ms = 5000);
    std::optional<std::string> receive_event_json(int64_t timeout_ms = 5000);

    /// Snapshot of current filtered watch values.
    Values values() const;
    std::string values_json() const;

    /// Snapshot of all emitted timeline events as a JSON array string.
    std::string events_json() const;

    /// Formatted human- and LLM-readable timeline summary.
    std::string timeline_text() const;

    /// Latest server ack (frames below this seq have been durably committed and trimmed).
    uint64_t server_ack() const;

    /// Latest client ack (results below this seq have been received).
    uint64_t client_ack() const;
    /// Cumulative ingress image drops by reason.
    std::map<std::string, uint64_t> dropped_frames() const;

    /// Current connection lifecycle state (connecting/open/reconnecting/closing/closed/failed).
    StreamState state() const;

    /// Fatal error that caused the stream to transition to Failed, or std::nullopt on clean end/open.
    std::optional<SpanError> last_error() const;

    /// Gracefully flush outbound frames, send `{"type":"end"}`, drain up to 5s, and delete stream.
    void close();

private:
    friend class SpanClient;
    class WatchFrames;
    bool await_watch_capacity(const std::function<bool()>& stopped);
    struct Impl;
    explicit LiveStream(std::unique_ptr<Impl> impl);

    Impl& require_impl() const;
    std::unique_ptr<Impl> impl_;
};

/// HTTP + WebSocket client for the Span Span-03 v2 API (`/v1/streams`).
class SpanClient {
public:
    /// A blank or omitted base URL uses RESPAN_GATEWAY_URL, then the public gateway.
    explicit SpanClient(
        const std::string& api_key,
        const std::string& base_url = ""
    );

    const std::string& base_url() const noexcept { return base_url_; }

    /// Validate a StreamConfig JSON object before creating a stream.
    static void validate_config(const std::string& config_json);

    /// `POST /v1/streams` — create a v2 stream and obtain its WebSocket URL and token.
    CreateStreamResponse create_stream(const std::string& config_json) const;
    CreateStreamResponse create_stream(const char* config_json) const {
        return create_stream(std::string(config_json ? config_json : ""));
    }

    /// `GET /v1/streams/{id}` — inspect stream status, last seq in/out, and delay.
    StreamStatus get_stream(const std::string& stream_id) const;

    /// `DELETE /v1/streams/{id}` — terminate and clean up a stream.
    void delete_stream(const std::string& stream_id) const;

    using ResultHandler = std::function<bool(const FrameResult&)>;
    using ImageSource = std::function<std::optional<std::vector<uint8_t>>()>;

    /// Forward a file, HTTP(S) source or RTSP camera. Plain text asks a yes/no
    /// question. JSON config strings retain full stream configuration support.
    /// Return false to stop early. Live streams serialize callbacks on a receiver thread.
    void watch(const std::string& input, const std::string& question_or_config,
               const ResultHandler& on_result, bool encode_locally = false) const;
    void watch(const std::string& input, const Question& question,
               const ResultHandler& on_result, bool encode_locally = false) const;
    void watch(const std::string& input, const std::vector<Question>& questions,
               const ResultHandler& on_result, bool encode_locally = false) const;
    void watch(const std::string& input, std::initializer_list<Question> questions,
               const ResultHandler& on_result, bool encode_locally = false) const {
        watch(input, std::vector<Question>(questions), on_result, encode_locally);
    }

    /// Pull images until next returns an empty optional. The result handler runs
    /// serially on a separate thread and may overlap calls to next.
    void watch_images(const ImageSource& next, const std::string& question_or_config,
                      const ResultHandler& on_result) const;
    void watch_images(const ImageSource& next, const Question& question, const ResultHandler& on_result) const;
    void watch_images(const ImageSource& next, const std::vector<Question>& questions,
                      const ResultHandler& on_result) const;
    void watch_images(const ImageSource& next, std::initializer_list<Question> questions,
                      const ResultHandler& on_result) const {
        watch_images(next, std::vector<Question>(questions), on_result);
    }

    /// Create a stream via `POST /v1/streams` and attach to its v2 WebSocket.
    LiveStream connect(
        const std::string& config_json,
        const std::string& filters_json = ""
    ) const;
    LiveStream connect(
        const char* config_json,
        const char* filters_json = ""
    ) const {
        return connect(
            std::string(config_json ? config_json : ""),
            std::string(filters_json ? filters_json : "")
        );
    }

private:
    friend class LiveStream;
    CreateStreamResponse post_stream(const std::string& validated_payload) const;
    void delete_stream_with_timeout(const std::string& stream_id, int timeout_secs, bool retry = false) const;

    std::string api_key_;
    std::string base_url_;
};


} // namespace respan::span03
