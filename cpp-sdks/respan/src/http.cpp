#include "respan/span03/client.hpp"
#include "close_codes.hpp"
#include "transport.hpp"
#include "protocol.hpp"

#include <ixwebsocket/IXHttpClient.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <random>
#include <thread>

namespace respan::span03 {
namespace {

constexpr int MAX_HTTP_ATTEMPTS = 4;

std::string resolve_base_url(const std::string& explicit_url) {
    const auto trim = [](const std::string& value) {
        const char* whitespace = " \t\r\n\f\v";
        const auto start = value.find_first_not_of(whitespace);
        if (start == std::string::npos) {
            return std::string{};
        }
        return value.substr(start, value.find_last_not_of(whitespace) - start + 1);
    };
    auto url = trim(explicit_url);
    if (url.empty()) {
        if (const char* value = std::getenv("RESPAN_GATEWAY_URL")) {
            url = trim(value);
        }
    }
    if (url.empty()) {
        return DEFAULT_BASE_URL;
    }
    while (!url.empty() && url.back() == '/') {
        url.pop_back();
    }
    return url;
}

std::string generate_idempotency_key() {
    static constexpr char hex[] = "0123456789abcdef";
    std::random_device rd;
    uint64_t seed_hi = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    uint64_t seed_lo = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    std::mt19937_64 gen(seed_hi ^ (seed_lo * 0x9e3779b97f4a7c15ULL));
    std::uniform_int_distribution<uint64_t> dist;
    uint64_t hi = dist(gen);
    uint64_t lo = dist(gen);
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        out[i] = hex[(hi >> ((15 - i) * 4)) & 0x0F];
        out[16 + i] = hex[(lo >> ((15 - i) * 4)) & 0x0F];
    }
    return out;
}

bool is_tls_error_message(const std::string& msg) {
    std::string lower;
    lower.reserve(msg.size());
    for (unsigned char c : msg) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    return lower.find("ssl") != std::string::npos
        || lower.find("tls") != std::string::npos
        || lower.find("certificate") != std::string::npos
        || lower.find("x509") != std::string::npos
        || lower.find("verify") != std::string::npos
        || lower.find("handshake") != std::string::npos;
}

std::optional<int64_t> parse_retry_after_ms(const ix::WebSocketHttpHeaders& headers) {
    for (const auto& kv : headers) {
        std::string lower = kv.first;
        for (char& ch : lower) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        if (lower == "retry-after") {
            try {
                double secs = std::stod(kv.second);
                if (std::isfinite(secs) && secs >= 0.0) {
                    int64_t ms = static_cast<int64_t>(secs * 1000.0);
                    return std::clamp<int64_t>(ms, 100, 5000);
                }
            } catch (...) {
            }
        }
    }
    return std::nullopt;
}


enum class Method { Create, Get, Delete };

std::string request(Method method, const std::string& url, const std::string& api_key,
                    const std::string& payload = {}, int timeout = HTTP_REQUEST_TIMEOUT_S,
                    bool retry = true) {
    using namespace std::chrono;
    const bool create = method == Method::Create;
    const bool remove = method == Method::Delete;
    const auto key = create ? generate_idempotency_key() : std::string{};
    const auto deadline = steady_clock::now() + seconds(timeout);
    const int attempts = retry ? MAX_HTTP_ATTEMPTS : 1;
    for (int attempt = 0; ; ++attempt) {
        ix::HttpClient http(false);
        if (url.rfind("https://", 0) == 0) {
            http.setTLSOptions(detail::default_tls_options());
        }
        auto args = http.createRequest();
        args->connectTimeout = remove ? std::min(timeout, END_DRAIN_TIMEOUT_S) : WS_CONNECT_TIMEOUT_S;
        args->transferTimeout = remove ? std::min(timeout, END_DRAIN_TIMEOUT_S) : timeout;
        args->compress = false;
        // IXWebSocket otherwise resends the original headers and method to Location.
        args->followRedirects = false;
        if (create) {
            args->extraHeaders["Content-Type"] = "application/json";
            args->extraHeaders["Idempotency-Key"] = key;
        }
        if (!api_key.empty()) {
            args->extraHeaders["Authorization"] = "Bearer " + api_key;
        }

        auto resp = create ? http.post(url, payload, args)
                           : remove ? http.Delete(url, args) : http.get(url, args);
        // IXWebSocket exposes the status only after attempting to read the body.
        // A body failure cannot undo a confirmed DELETE.
        if (remove && resp && (resp->statusCode / 100 == 2 || resp->statusCode == 404) &&
            (resp->errorCode == ix::HttpErrorCode::ChunkReadError ||
             resp->errorCode == ix::HttpErrorCode::CannotReadBody ||
             resp->errorCode == ix::HttpErrorCode::Gzip)) {
            return {};
        }
        const bool can_retry = attempt + 1 < attempts && (!remove || steady_clock::now() < deadline);
        int64_t delay = (remove ? 150LL : 200LL) << attempt;
        if (!resp || resp->errorCode != ix::HttpErrorCode::Ok) {
            // An ambiguous POST failure may have created the stream already.
            if (create || !can_retry || (resp && is_tls_error_message(resp->errorMsg))) {
                const std::string verb = create ? "POST" : remove ? "DELETE" : "GET";
                throw SpanError(ErrorCode::Transport, "HTTP " + verb + " /v1/streams " +
                    (resp ? "transport error " + std::to_string(static_cast<int>(resp->errorCode)) : "returned null response"));
            }
        } else {
            const int status = resp->statusCode;
            if (status / 100 == 2 || (remove && status == 404)) {
                return std::move(resp->body);
            }
            const bool retry_status = create ? status == 429 || status == 503
                                             : is_retryable_http_status(status);
            if (!can_retry || !retry_status) {
                throw error_from_http(status, resp->body);
            }
            delay = parse_retry_after_ms(resp->headers).value_or(delay);
            if (remove && steady_clock::now() + milliseconds(delay) >= deadline) {
                throw error_from_http(status, resp->body);
            }
        }
        std::this_thread::sleep_for(milliseconds(delay));
    }
}

} // namespace

SpanClient::SpanClient(const std::string& api_key, const std::string& base_url)
    : api_key_(api_key),
      base_url_(resolve_base_url(base_url)) {
    detail::ensure_net_system();
    if (base_url_.rfind("http://", 0) != 0 && base_url_.rfind("https://", 0) != 0) {
        throw SpanError(
            ErrorCode::InvalidConfig,
            "base_url must start with http:// or https://"
        );
    }
}

CreateStreamResponse SpanClient::post_stream(const std::string& payload) const {
    auto response = request(Method::Create, base_url_ + "/v1/streams", api_key_, payload);
    nlohmann::json fields;
    try {
        fields = nlohmann::json::parse(response);
        return detail::parse_created(fields);
    } catch (const SpanError&) {
        const auto id = detail::created_id(fields);
        if (!id.empty()) {
            try {
                delete_stream_with_timeout(id, END_DRAIN_TIMEOUT_S, false);
            } catch (...) {
                // A cleanup failure must not replace the malformed response error.
            }
        }
        throw;
    } catch (const std::exception&) {
        throw SpanError(
            ErrorCode::Transport,
            "invalid create_stream JSON",
            std::nullopt, std::nullopt, {}, false
        );
    }
}

CreateStreamResponse SpanClient::create_stream(const std::string& config_json) const {
    return post_stream(detail::parse_config(config_json).dump());
}

StreamStatus SpanClient::get_stream(const std::string& stream_id) const {
    std::string url = base_url_ + detail::stream_path(stream_id);
    auto response = request(Method::Get, url, api_key_);
    try {
        return detail::parse_status(nlohmann::json::parse(response));
    } catch (const SpanError&) {
        throw;
    } catch (const std::exception&) {
        throw SpanError(ErrorCode::Transport, "invalid get_stream JSON");
    }
}

void SpanClient::delete_stream_with_timeout(
    const std::string& stream_id,
    int timeout_secs,
    bool retry
) const {
    std::string url = base_url_ + detail::stream_path(stream_id);
    const int effective_timeout = retry
        ? std::max(timeout_secs, 1)
        : std::clamp(timeout_secs, 1, END_DRAIN_TIMEOUT_S);
    request(Method::Delete, url, api_key_, {}, effective_timeout, retry);
}

void SpanClient::delete_stream(const std::string& stream_id) const {
    delete_stream_with_timeout(stream_id, HTTP_REQUEST_TIMEOUT_S, true);
}

} // namespace respan::span03
