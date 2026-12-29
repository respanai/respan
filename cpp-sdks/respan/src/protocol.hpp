#pragma once

#include "respan/span03/client.hpp"
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>

namespace respan::span03 {

constexpr uint64_t ACK_EVERY_RESULTS = 32;

SpanError error_from_http(int status, const std::string& body);

inline ErrorCode error_code_from_api(const std::string& code, std::optional<int> status = std::nullopt) {
    if (code == "unauthorized" || code == "forbidden") return ErrorCode::Unauthorized;
    if (code == "not_found" || code == "no_such_stream" || code == "unknown_stream") return ErrorCode::NotFound;
    if (code == "no_room" || code == "too_many_streams" || code == "capacity_exceeded" || code == "rate_limited") {
        return ErrorCode::NoRoom;
    }
    if (code == "unknown_model") return ErrorCode::UnknownModel;
    if (code == "out_of_credits") return ErrorCode::OutOfCredits;
    if (code == "already_attached" || code == "conflict") return ErrorCode::AlreadyAttached;
    if (code == "protocol_error") return ErrorCode::Protocol;
    if (code == "bad_frame" || code == "seq_gap") return ErrorCode::BadFrame;
    if (code == "bad_request" || code == "invalid_request" || code == "validation_error") {
        return ErrorCode::BadRequest;
    }
    if (code == "internal_error" || code == "bad_gateway" || code == "service_unavailable"
        || code == "gateway_timeout" || code == "server_error") {
        return ErrorCode::Server;
    }
    if (status.has_value()) {
        int s = *status;
        if (s == 401 || s == 403) return ErrorCode::Unauthorized;
        if (s == 402) return ErrorCode::OutOfCredits;
        if (s == 404) return ErrorCode::NotFound;
        if (s == 409) return ErrorCode::AlreadyAttached;
        if (s == 429) return ErrorCode::NoRoom;
        if (s == 400 || s == 422) return ErrorCode::BadRequest;
        if (s >= 500) return ErrorCode::Server;
    }
    return ErrorCode::Other;
}

} // namespace respan::span03

namespace respan::span03::detail {

std::set<std::string> validate_questions(const nlohmann::json& questions);
bool valid_location(const nlohmann::json& item, bool points);
std::string url_encode_param(const std::string& value);
std::string build_ws_attach_url(const std::string& ws_url, const std::string& token, int res, uint64_t ack,
                                std::optional<uint64_t> image_base = std::nullopt, uint64_t elapsed_ms = 0);
std::vector<uint8_t> pack_frame(uint64_t seq, const uint8_t* data, size_t len, uint64_t t_ms);

struct ServerMessage {
    std::string type;
    nlohmann::json fields;
};

std::string stream_path(const std::string& id);
std::string created_id(const nlohmann::json& fields);
CreateStreamResponse parse_created(const nlohmann::json& fields);
StreamStatus parse_status(const nlohmann::json& fields);
std::string watch_config(const std::vector<Question>& questions);
nlohmann::json parse_config(const std::string& raw);
// Preserve extension fields for the raw JSON reader without reparsing typed answers.
struct ReceivedFrame {
    FrameResult result;
    nlohmann::json fields;
};
Location read_location(const nlohmann::json& item, bool points);
ServerMessage parse_message(const std::string& text);
bool is_finite_number(const nlohmann::json& value);
ReceivedFrame parse_result(nlohmann::json fields);

} // namespace respan::span03::detail
