#pragma once


#include <optional>
#include <stdexcept>
#include <string>

namespace respan::span03 {

namespace detail {
enum class CloseAction {
    CleanEnd,
    Reconnect,
    FatalAuth,
    FatalNotFound,
    FatalConflict,
    FatalProtocol,
    FatalCredits,
};

constexpr CloseAction classify_close_code(int code) noexcept {
    switch (code) {
        case 1000:
            return CloseAction::CleanEnd;
        case 4001:
            return CloseAction::FatalAuth;
        case 4004:
            return CloseAction::FatalNotFound;
        case 4009:
            return CloseAction::FatalConflict;
        case 4029:
        case 4400:
        case 4408:
        case 4413:
        case 4503:
            return CloseAction::FatalProtocol;
        case 4402:
            return CloseAction::FatalCredits;
        default:
            return CloseAction::Reconnect;
    }
}
} // namespace detail

enum class ErrorCode {
    Unauthorized,
    NotFound,
    NoRoom,
    UnknownModel,
    OutOfCredits,
    AlreadyAttached,
    BadFrame,
    BadRequest,
    InvalidInput,
    InvalidVp9,
    InvalidConfig,
    Protocol,
    Transport,
    Timeout,
    Server,
    Closed,
    Other,
    ResultOverflow,
};

inline bool is_retryable_http_status(int status) noexcept {
    switch (status) {
        case 429:
        case 500:
        case 502:
        case 503:
        case 504:
            return true;
        default:
            return false;
    }
}

inline std::string error_type_name(ErrorCode code) {
    switch (code) {
        case ErrorCode::Unauthorized:    return "auth";
        case ErrorCode::NotFound:        return "not_found";
        case ErrorCode::NoRoom:          return "rate_limited";
        case ErrorCode::UnknownModel:    return "invalid_request";
        case ErrorCode::OutOfCredits:    return "out_of_credits";
        case ErrorCode::AlreadyAttached: return "conflict";
        case ErrorCode::BadFrame:        return "protocol_error";
        case ErrorCode::BadRequest:      return "invalid_request";
        case ErrorCode::InvalidInput:    return "invalid_request";
        case ErrorCode::InvalidVp9:      return "invalid_request";
        case ErrorCode::InvalidConfig:   return "invalid_request";
        case ErrorCode::Protocol:        return "protocol_error";
        case ErrorCode::Timeout:         return "timeout";
        case ErrorCode::Transport:       return "transport";
        case ErrorCode::Server:          return "server_error";
        case ErrorCode::ResultOverflow:  return "result_overflow";
        case ErrorCode::Closed:          return "closed";
        case ErrorCode::Other:           return "other";
    }
    return "other";
}

class SpanError : public std::runtime_error {
public:
    SpanError(
        ErrorCode code,
        const std::string& message,
        std::optional<int> http_status = std::nullopt,
        std::optional<int> ws_close_code = std::nullopt,
        std::string raw_code = {},
        std::optional<bool> retryable_override = std::nullopt
    )
        : std::runtime_error(message),
          code_(code),
          http_status_(http_status),
          ws_close_code_(ws_close_code),
          raw_code_(std::move(raw_code)),
          message_(message),
          retryable_(compute_retryable(code, http_status, ws_close_code, retryable_override)) {}

    explicit SpanError(const std::string& message)
        : SpanError(ErrorCode::Other, message) {}

    ErrorCode code() const noexcept { return code_; }
    std::string error_type() const { return error_type_name(code_); }
    std::optional<int> http_status() const noexcept { return http_status_; }
    std::optional<int> ws_close_code() const noexcept { return ws_close_code_; }
    const std::string& raw_code() const noexcept { return raw_code_; }
    const std::string& message() const noexcept { return message_; }
    bool retryable() const noexcept { return retryable_; }

private:
    static bool compute_retryable(
        ErrorCode code,
        std::optional<int> http_status,
        std::optional<int> ws_close_code,
        std::optional<bool> override_val
    ) noexcept {
        if (override_val.has_value()) {
            return *override_val;
        }
        if (http_status.has_value()) {
            return is_retryable_http_status(*http_status);
        }
        if (ws_close_code.has_value()) {
            return detail::classify_close_code(*ws_close_code) == detail::CloseAction::Reconnect;
        }
        return code == ErrorCode::Timeout || code == ErrorCode::Transport || code == ErrorCode::NoRoom || code == ErrorCode::Server;
    }

    ErrorCode code_;
    std::optional<int> http_status_;
    std::optional<int> ws_close_code_;
    std::string raw_code_;
    std::string message_;
    bool retryable_ = false;
};

} // namespace respan::span03
