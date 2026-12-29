#include "protocol.hpp"
#include "respan/span03/client.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <string_view>
#include <cmath>
#include <set>

namespace respan::span03 {
namespace detail {

std::string url_encode_param(const std::string& value) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    out.reserve(value.size());
    for (unsigned char c : value) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
            || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(hex[(c >> 4) & 0x0F]);
            out.push_back(hex[c & 0x0F]);
        }
    }
    return out;
}

// Decode only names for comparison. Preserve routing parameters byte for byte.
static bool session_key(std::string_view key) {
    std::string name;
    while (!key.empty()) {
        if (key.front() == '%') {
            if (key.size() < 3) return false;
            unsigned value = 0;
            const auto end = key.data() + 3;
            if (std::from_chars(key.data() + 1, end, value, 16).ptr != end) return false;
            name += static_cast<char>(value);
            key.remove_prefix(3);
        } else {
            name += key.front();
            key.remove_prefix(1);
        }
    }
    return name == "res" || name == "token" || name == "ack" || name == "image_base" || name == "image_elapsed_ms";
}

std::string build_ws_attach_url(const std::string& ws_url, const std::string& token, int res, uint64_t ack,
                                std::optional<uint64_t> image_base, uint64_t elapsed_ms) {
    if (ws_url.rfind("ws://", 0) != 0 && ws_url.rfind("wss://", 0) != 0) {
        throw SpanError(ErrorCode::InvalidConfig, "invalid ws_url: must start with ws:// or wss://");
    }
    const auto target = std::string_view(ws_url).substr(0, ws_url.find('#'));
    const auto start = target.find('?');
    std::string url(target.substr(0, start));
    url += '?';
    if (start != target.npos) {
        auto query = target.substr(start + 1);
        while (!query.empty()) {
            const auto sep = query.find('&');
            const auto part = query.substr(0, sep);
            if (!part.empty() && !session_key(part.substr(0, part.find('=')))) {
                url.append(part).push_back('&');
            }
            if (sep == query.npos) break;
            query.remove_prefix(sep + 1);
        }
    }
    url += "token=" + url_encode_param(token) + "&ack=" + std::to_string(ack) + "&res=" + std::to_string(res);
    // An image stream always names its base, 0 included: the gateway then knows the images
    // that follow may be ones it already received.
    if (image_base) {
        url += "&image_base=" + std::to_string(*image_base) + "&image_elapsed_ms=" + std::to_string(elapsed_ms);
    }
    return url;
}

ServerMessage parse_message(const std::string& text) {
    auto fields = nlohmann::json::parse(text);
    if (!fields.is_object() || !fields.contains("type") || !fields["type"].is_string()) {
        throw SpanError(ErrorCode::Protocol, "expected server message with string 'type'");
    }
    auto type = fields["type"].get<std::string>();
    if (type.empty()) {
        throw SpanError(ErrorCode::Protocol, "empty server message type");
    }
    if (type == "ack" && (!fields.contains("seq") || !fields["seq"].is_number_unsigned())) {
        throw SpanError(ErrorCode::Protocol, "malformed server ack: missing non-negative integer 'seq'");
    }
    if (type == "dropped" &&
        (!fields["count"].is_number_unsigned() || fields["count"] == 0 || !fields["reason"].is_string())) {
        throw SpanError(ErrorCode::Protocol, "invalid dropped notification");
    }
    if (type == "dropped" && fields.contains("seq") &&
        (!fields["seq"].is_number_unsigned() || fields["seq"] == UINT64_MAX || fields["count"] != 1)) {
        throw SpanError(ErrorCode::Protocol, "invalid sequenced drop");
    }
    if (type == "error") {
        const auto code = fields["code"].is_string() ? fields["code"].get<std::string>() : "protocol_error";
        const auto message = fields["message"].is_string() ? fields["message"].get<std::string>() : code;
        throw SpanError(error_code_from_api(code), message, std::nullopt, std::nullopt, code, false);
    }
    if (type == "ended" &&
        ((fields.contains("reason") && !fields["reason"].is_null() && !fields["reason"].is_string()) ||
         (fields.contains("duration_s") && !fields["duration_s"].is_null() && !is_finite_number(fields["duration_s"])))) {
        throw SpanError(ErrorCode::Protocol, "malformed server ended message");
    }
    if (type == "ended" && fields.contains("reason") && fields["reason"].is_string()) {
        const auto reason = fields["reason"].get<std::string>();
        if (reason == "out_of_credits" || reason == "invalid" || reason == "model_error" ||
            reason == "server_error" || reason == "buffer_full") {
            throw SpanError(error_code_from_api(reason), "stream ended: " + reason, std::nullopt, std::nullopt, reason, false);
        }
    }
    return {std::move(type), std::move(fields)};
}

bool is_finite_number(const nlohmann::json& v) {
    if (!v.is_number()) {
        return false;
    }
    double d = v.get<double>();
    return std::isfinite(d);
}

bool valid_location(const nlohmann::json& item, bool points) {
    auto finite = [&](const char* key) { return item.contains(key) && is_finite_number(item[key]); };
    return points ? finite("x") && finite("y")
                  : finite("x0") && finite("y0") && finite("x1") && finite("y1");
}

static Answer parse_answer(const nlohmann::json& item) {
    if (!item.is_object() || !item.contains("question") || !item["question"].is_string() ||
        item["question"].get_ref<const std::string&>().empty() || !item.contains("value") || !item["value"].is_object()) {
        throw SpanError(ErrorCode::Protocol, "answer needs a question and value");
    }
    if (item.contains("heatmap") && !item["heatmap"].is_null() && !item["heatmap"].is_object()) {
        throw SpanError(ErrorCode::Protocol, "heatmap must be an object");
    }
    const auto& wrapped = item["value"];
    Answer answer{item["question"], "", nullptr, std::nullopt};
    if (!item.contains("confidence") || !is_finite_number(item["confidence"])) {
        throw SpanError(ErrorCode::Protocol, "missing or invalid confidence");
    }
    answer.confidence = item["confidence"].get<double>();
    for (const char* key : {"yes_no", "count", "moment", "choice", "points", "boxes"}) {
        if (!wrapped.contains(key)) continue;
        if (!answer.kind.empty()) throw SpanError(ErrorCode::Protocol, "ambiguous answer kind");
        answer.kind = key;
    }
    if (answer.kind.empty()) throw SpanError(ErrorCode::Protocol, "missing answer kind");
    const auto& v = wrapped.at(answer.kind);
    if (answer.kind == "points" || answer.kind == "boxes") {
        if (!v.is_array()) throw SpanError(ErrorCode::Protocol, "expected locations array");
        std::vector<Location> locations;
        locations.reserve(v.size());
        for (const auto& p : v) {
            bool points = answer.kind == "points";
            if (!valid_location(p, points))
                throw SpanError(ErrorCode::Protocol, "invalid location coordinate");
            locations.push_back(read_location(p, points));
        }
        answer.value = std::move(locations);
    } else if (answer.kind == "count" && is_finite_number(v)) {
        answer.value = v.get<double>();
    } else if (answer.kind == "choice" && v.is_string()) {
        answer.value = v.get<std::string>();
    } else if ((answer.kind == "yes_no" || answer.kind == "moment") && v.is_boolean()) {
        answer.value = v.get<bool>();
    } else {
        throw SpanError(ErrorCode::Protocol, "invalid answer value for " + answer.kind);
    }
    return answer;
}

ReceivedFrame parse_result(nlohmann::json fields) {
    if (!fields.contains("seq") || !fields["seq"].is_number_unsigned()) {
        throw SpanError(ErrorCode::Protocol, "expected non-negative result seq");
    }
    auto& latency = fields["latency_ms"];
    if (latency.is_null()) latency = 0.0;
    if (!is_finite_number(latency)) {
        throw SpanError(ErrorCode::Protocol, "latency_ms must be a number");
    }
    auto& error = fields["error"];
    if (!error.is_null() && !error.is_string()) error = error.dump();
    if (fields["answers"].is_null() && !error.is_null()) fields["answers"] = nlohmann::json::array();
    if (!fields["answers"].is_array()) throw SpanError(ErrorCode::Protocol, "expected answers array");
    FrameResult frame{};
    frame.seq = fields.at("seq");
    frame.latency_ms = latency;
    if (!error.is_null()) frame.error = error.get<std::string>();
    for (const auto& item : fields["answers"]) frame.answers.push_back(parse_answer(item));
    nlohmann::json result{
        {"seq", fields["seq"]}, {"latency_ms", latency},
        {"answers", std::move(fields["answers"])}, {"error", std::move(error)},
    };
    if (fields.contains("client_seq")) {
        if (!fields["client_seq"].is_number_unsigned()) {
            throw SpanError(ErrorCode::Protocol, "invalid client_seq");
        }
        frame.client_seq = fields["client_seq"].get<uint64_t>();
        result["client_seq"] = *frame.client_seq;
    }
    return {std::move(frame), std::move(result)};
}


} // namespace detail

namespace {
bool is_blank(const std::string& s) {
    for (unsigned char c : s) {
        if (c > ' ') {
            return false;
        }
    }
    return true;
}

} // namespace

// ============================================================================
// CreateStreamResponse & StreamStatus
// ============================================================================

static bool valid_stream_id(const std::string& id) {
    return !is_blank(id) && id != "." && id != "..";
}

std::string detail::stream_path(const std::string& id) {
    if (!valid_stream_id(id)) throw SpanError(ErrorCode::InvalidConfig, "invalid stream id");
    return "/v1/streams/" + url_encode_param(id);
}

std::string detail::created_id(const nlohmann::json& fields) {
    auto it = fields.find("id");
    if (it == fields.end() || !it->is_string()) return {};
    const auto& id = it->get_ref<const std::string&>();
    if (!valid_stream_id(id)) return {};
    return id;
}

CreateStreamResponse detail::parse_created(const nlohmann::json& j) {
    CreateStreamResponse out;
    out.id = created_id(j);
    if (out.id.empty() || !j.contains("ws_url") || !j["ws_url"].is_string()
        || !j.contains("token") || !j["token"].is_string() || is_blank(j["token"].get_ref<const std::string&>())) {
        throw SpanError(ErrorCode::Transport, "invalid create_stream response JSON",
                             std::nullopt, std::nullopt, {}, false);
    }
    out.ws_url = j.at("ws_url").get<std::string>();
    if (is_blank(out.ws_url)) {
        throw SpanError(ErrorCode::InvalidConfig, "invalid ws_url");
    }
    out.token = j.at("token").get<std::string>();
    if (const auto hold = j.find("hold_seconds"); hold != j.end()) {
        if (!hold->is_number() || hold->get<double>() < 0)
            throw SpanError(ErrorCode::Protocol, "invalid hold_seconds");
        out.hold_seconds = hold->get<double>();
    }
    return out;
}

std::string CreateStreamResponse::to_json() const {
    return nlohmann::json{
        {"id", id},
        {"ws_url", ws_url},
        {"token", token},
        {"hold_seconds", hold_seconds},
    }.dump();
}

StreamStatus detail::parse_status(const nlohmann::json& j) {
    if (!j.is_object() || !j.contains("id") || !j["id"].is_string()) {
        throw SpanError(ErrorCode::Transport, "invalid get_stream response JSON");
    }
    StreamStatus out;
    out.id = j.at("id").get<std::string>();
    if (j.contains("status") && j["status"].is_string()) {
        out.status = j["status"].get<std::string>();
    }
    if (j.contains("last_seq_in") && j["last_seq_in"].is_number_unsigned()) {
        out.last_seq_in = j["last_seq_in"].get<uint64_t>();
    }
    if (j.contains("last_result_out") && j["last_result_out"].is_number_unsigned()) {
        out.last_result_out = j["last_result_out"].get<uint64_t>();
    }
    if (j.contains("delay_ms") && j["delay_ms"].is_number()) {
        out.delay_ms = j["delay_ms"].get<double>();
    }
    if (j.contains("elapsed_s") && j["elapsed_s"].is_number()) {
        out.elapsed_s = j["elapsed_s"].get<double>();
    }
    return out;
}

std::string StreamStatus::to_json() const {
    nlohmann::json j = nlohmann::json::object();
    j["id"] = id;
    j["status"] = status ? nlohmann::json(*status) : nlohmann::json(nullptr);
    j["last_seq_in"] = last_seq_in ? nlohmann::json(*last_seq_in) : nlohmann::json(nullptr);
    j["last_result_out"] = last_result_out ? nlohmann::json(*last_result_out) : nlohmann::json(nullptr);
    j["delay_ms"] = delay_ms ? nlohmann::json(*delay_ms) : nlohmann::json(nullptr);
    j["elapsed_s"] = elapsed_s ? nlohmann::json(*elapsed_s) : nlohmann::json(nullptr);
    return j.dump();
}

static void validate_fields(const nlohmann::json& config) {
    if (!config.is_object()) {
        throw SpanError(ErrorCode::InvalidConfig, "stream config must be a JSON object");
    }
    if (config.contains("metadata") && !config["metadata"].is_object()) {
        throw SpanError(ErrorCode::InvalidConfig, "metadata must be an object");
    }
    if (config.contains("model") && !config["model"].is_string()) {
        throw SpanError(ErrorCode::InvalidConfig, "model must be a string");
    }
    std::string model = config.contains("model")
        ? config["model"].get<std::string>()
        : std::string(DEFAULT_MODEL);
    if (is_blank(model)) {
        throw SpanError(ErrorCode::InvalidConfig, "model must not be empty");
    }
    if (config.contains("answers_per_s")) {
        const auto& rates = config["answers_per_s"];
        static const std::set<std::string> kinds{"yes_no", "count", "choice", "points", "boxes", "moment"};
        if (!rates.is_object()) throw SpanError(ErrorCode::InvalidConfig, "invalid rates");
        for (const auto& [kind, rate] : rates.items()) {
            if (!kinds.count(kind) || !rate.is_number_integer() || rate < 0 || rate > 255) {
                throw SpanError(ErrorCode::InvalidConfig, "invalid per-kind rate");
            }
        }
    }
    if (auto res = config.find("res"); res != config.end()) {
        if (!res->is_number_integer() || *res <= 0 || *res > 65535) {
            throw SpanError(ErrorCode::InvalidConfig, "res must be an integer in 1..65535");
        }
    }
    if (!config.contains("questions") || detail::validate_questions(config.at("questions")).empty()) {
        throw SpanError(ErrorCode::InvalidConfig, "at least one question is required");
    }
}

std::set<std::string> detail::validate_questions(const nlohmann::json& questions) {
    if (!questions.is_array()) {
        throw SpanError(ErrorCode::InvalidConfig, "questions must be an array");
    }

    std::set<std::string> seen;
    for (const auto& q : questions) {
        if (!q.is_object()) {
            throw SpanError(ErrorCode::InvalidConfig, "each question must be an object");
        }
        if (!q.contains("id") || !q["id"].is_string() || is_blank(q["id"].get<std::string>())) {
            throw SpanError(ErrorCode::InvalidConfig, "question id must be a non-empty string");
        }
        std::string id = q["id"].get<std::string>();
        if (!seen.insert(id).second) {
            throw SpanError(ErrorCode::InvalidConfig, "duplicate question id '" + id + "'");
        }
        if (!q.contains("text") || !q["text"].is_string() || is_blank(q["text"].get<std::string>())) {
            throw SpanError(
                ErrorCode::InvalidConfig,
                "question '" + id + "' text must be a non-empty string"
            );
        }
        if (!q.contains("type")) {
            throw SpanError(
                ErrorCode::InvalidConfig,
                "question '" + id + "' missing type"
            );
        }
        const auto& kind = q["type"];
        if (kind.is_string()) {
            const auto& ks = kind.get_ref<const std::string&>();
            if (ks == "choice") {
                throw SpanError(ErrorCode::InvalidConfig,
                                     "choice question '" + id + "' requires a choice object with 2..32 options");
            }
            if (ks != "yes_no" && ks != "count" && ks != "moment" && ks != "points" && ks != "boxes") {
                throw SpanError(
                    ErrorCode::InvalidConfig,
                    "question '" + id + "' has unknown type '" + ks + "'"
                );
            }
        } else if (kind.is_object()) {
            if (kind.size() != 1) {
                throw SpanError(
                    ErrorCode::InvalidConfig,
                    "question '" + id + "' tagged type object must have exactly one key"
                );
            }
            if (kind.contains("choice")) {
                const auto& opts = kind["choice"];
                if (!opts.is_array() || opts.size() < MIN_CHOICE_OPTIONS || opts.size() > MAX_CHOICE_OPTIONS) {
                    throw SpanError(
                        ErrorCode::InvalidConfig,
                        "choice question '" + id + "' requires 2..32 non-empty options"
                    );
                }
                std::set<std::string> seen_opts;
                for (const auto& o : opts) {
                    if (!o.is_string() || is_blank(o.get<std::string>())) {
                        throw SpanError(
                            ErrorCode::InvalidConfig,
                            "choice question '" + id + "' requires non-empty string options"
                        );
                    }
                    std::string opt_str = o.get<std::string>();
                    if (!seen_opts.insert(opt_str).second) {
                        throw SpanError(
                            ErrorCode::InvalidConfig,
                            "choice question '" + id + "' contains duplicate option '" + opt_str + "'"
                        );
                    }
                }
            } else if (kind.contains("points") || kind.contains("boxes")) {
                const auto& options = kind.contains("points") ? kind["points"] : kind["boxes"];
                if (!options.is_object() || !options.contains("heatmap") || !options["heatmap"].is_boolean()) {
                    throw SpanError(ErrorCode::InvalidConfig,
                                         "location question '" + id + "' requires a boolean heatmap flag");
                }
            } else {
                throw SpanError(
                    ErrorCode::InvalidConfig,
                    "question '" + id + "' requires a choice, points or boxes type object"
                );
            }
        } else {
            throw SpanError(
                ErrorCode::InvalidConfig,
                "question '" + id + "' type must be a string or a tagged object"
            );
        }
    }
    return seen;
}

SpanError error_from_http(int status, const std::string& body) {
    try {
        auto parsed = nlohmann::json::parse(body);
        if (parsed.is_object() && parsed.contains("error")) {
            const auto& err_val = parsed["error"];
            if (err_val.is_string()) {
                std::string code_str = err_val.get<std::string>();
                std::string msg = parsed.contains("message") && parsed["message"].is_string()
                    ? parsed["message"].get<std::string>()
                    : code_str;
                return SpanError(
                    error_code_from_api(code_str, status),
                    "HTTP " + std::to_string(status) + " (" + code_str + "): " + msg,
                    status,
                    std::nullopt,
                    code_str,
                    is_retryable_http_status(status)
                );
            }
            if (err_val.is_object()) {
                std::string code_str = err_val.contains("code") && err_val["code"].is_string()
                    ? err_val["code"].get<std::string>()
                    : "";
                std::string msg = err_val.contains("message") && err_val["message"].is_string()
                    ? err_val["message"].get<std::string>()
                    : body;
                return SpanError(
                    error_code_from_api(code_str, status),
                    "HTTP " + std::to_string(status) + ": " + msg,
                    status,
                    std::nullopt,
                    code_str,
                    is_retryable_http_status(status)
                );
            }
        }
    } catch (...) {
        // Fall through to plain text formatting.
    }

    std::string trimmed = body;
    while (!trimmed.empty() && (trimmed.back() == '\n' || trimmed.back() == '\r' || trimmed.back() == ' ')) {
        trimmed.pop_back();
    }
    if (trimmed.size() > 300) {
        trimmed.resize(300);
    }
    std::string msg = trimmed.empty()
        ? ("HTTP " + std::to_string(status))
        : ("HTTP " + std::to_string(status) + ": " + trimmed);
    return SpanError(
        error_code_from_api("", status),
        msg,
        status,
        std::nullopt,
        {},
        is_retryable_http_status(status)
    );
}


std::string detail::watch_config(const std::vector<Question>& questions) {
    using Json = nlohmann::json;
    std::set<std::string> reserved;
    for (const auto& q : questions) {
        if (q.id) reserved.insert(*q.id);
    }
    Json items = Json::array();
    size_t next = 1;
    for (const auto& q : questions) {
        auto id = q.id;
        if (!id) {
            do {
                id = "q" + std::to_string(next++);
            } while (reserved.count(*id));
        }
        Json type;
        switch (q.kind) {
            case Question::Kind::YesNo:  type = "yes_no"; break;
            case Question::Kind::Count:  type = "count"; break;
            case Question::Kind::Moment: type = "moment"; break;
            case Question::Kind::Choice: type = {{"choice", q.options}}; break;
            case Question::Kind::Points: type = {{"points", {{"heatmap", q.heatmap}}}}; break;
            case Question::Kind::Boxes:  type = {{"boxes", {{"heatmap", q.heatmap}}}}; break;
        }
        items.push_back({{"id", *id}, {"text", q.text}, {"type", std::move(type)}});
    }
    try {
        return Json{{"model", DEFAULT_MODEL}, {"res", 640}, {"questions", std::move(items)}}.dump();
    } catch (const Json::exception& e) {
        throw SpanError(ErrorCode::InvalidConfig, e.what());
    }
}

nlohmann::json detail::parse_config(const std::string& raw) {
    try {
        auto config = nlohmann::json::parse(raw);
        validate_fields(config);
        if (!config.contains("model")) config["model"] = DEFAULT_MODEL;
        if (!config.contains("res")) config["res"] = 640;
        config.erase("fps");
        return config;
    } catch (const nlohmann::json::exception& e) {
        throw SpanError(ErrorCode::InvalidConfig, std::string("invalid config JSON: ") + e.what());
    }
}

void SpanClient::validate_config(const std::string& raw) {
    detail::parse_config(raw);
}

Location detail::read_location(const nlohmann::json& item, bool points) {
    if (points) return Point{item.at("x"), item.at("y")};
    return Box{item.at("x0"), item.at("y0"), item.at("x1"), item.at("y1")};
}

} // namespace respan::span03
