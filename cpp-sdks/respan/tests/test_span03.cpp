#include "vp9_fixtures.hpp"
#include "span03.hpp"
#include "../src/filter_core.hpp"
#include "../src/delivery_queue.hpp"
#include "../src/protocol.hpp"
#include "../src/replay_buffer.hpp"
#include "../src/send_log.hpp"
#include "../src/input_window.hpp"
#include "../src/image_resend.hpp"
#include "../src/reconnect_window.hpp"
#include "../src/close_codes.hpp"
#include <nlohmann/json.hpp>

namespace respan::span03 {
struct FilterInspector {
    static nlohmann::json snapshot(const FilterCore& engine, const std::string& id) {
        auto it = engine.machines_.find(id);
        if (it == engine.machines_.end()) {
            return nlohmann::json(nullptr);
        }
        return std::visit([](const auto& machine) -> nlohmann::json {
            using T = std::decay_t<decltype(machine)>;
            if constexpr (std::is_same_v<T, StateMachine>) {
                nlohmann::json since_val = machine.since()
                    ? nlohmann::json(*machine.since())
                    : nlohmann::json(nullptr);
                return nlohmann::json{
                    {"value", machine.current_value()},
                    {"active", machine.active()},
                    {"since", since_val},
                };
            } else if constexpr (std::is_same_v<T, EventMachine>) {
                nlohmann::json lf_val = machine.last_fired()
                    ? nlohmann::json(*machine.last_fired())
                    : nlohmann::json(nullptr);
                return nlohmann::json{
                    {"count", machine.count()},
                    {"last_fired", lf_val},
                };
            } else if constexpr (std::is_same_v<T, CountMachine>) {
                nlohmann::json lv_val = machine.level()
                    ? nlohmann::json(*machine.level())
                    : nlohmann::json(nullptr);
                return nlohmann::json{
                    {"value", lv_val},
                };
            } else if constexpr (std::is_same_v<T, LocationMachine>) {
                const nlohmann::json locations = machine.current_value();
                nlohmann::json out{{"point", nullptr}, {"box", nullptr}};
                if (!locations.empty()) {
                    const auto& first = locations.front();
                    if (std::string(machine.kind()) == "points") {
                        out["point"] = {first.at("x"), first.at("y")};
                    } else {
                        out["box"] = {first.at("x0"), first.at("y0"), first.at("x1"), first.at("y1")};
                        out["point"] = {(first.at("x0").get<double>() + first.at("x1").get<double>()) / 2,
                                        (first.at("y0").get<double>() + first.at("y1").get<double>()) / 2};
                    }
                }
                return out;
            }
        }, it->second);
    }
};
} // namespace respan::span03

#include <ixwebsocket/IXHttpClient.h>
#include <ixwebsocket/IXHttpServer.h>
#include <ixwebsocket/IXNetSystem.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef RESPAN_SPEC_DIR
#define RESPAN_SPEC_DIR "../spec"
#endif

// Always-active check macro (never compiles out under -DNDEBUG Release builds).
#define OW_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n";     \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

#define OW_CHECK_MSG(cond, msg)                                                                    \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond           \
                      << " | " << (msg) << "\n";                                                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

constexpr double SPEC_TOLERANCE = 1e-6;

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    OW_CHECK_MSG(ifs.is_open(), "failed to open file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

json read_json_file(const std::string& path) {
    return json::parse(read_file_text(path));
}

std::vector<fs::path> discover_json_files(const std::string& dir) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".json") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    OW_CHECK_MSG(!files.empty(), "no .json files discovered in " + dir);
    return files;
}

std::vector<uint8_t> hex_to_bytes(const std::string& hex) {
    OW_CHECK(hex.size() % 2 == 0);
    std::vector<uint8_t> out;
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); i += 2) {
        unsigned int val = std::stoul(hex.substr(i, 2), nullptr, 16);
        out.push_back(static_cast<uint8_t>(val));
    }
    return out;
}

bool same_json(const json& actual, const json& expected) {
    if (actual.is_number() && expected.is_number()) {
        return std::abs(actual.get<double>() - expected.get<double>()) <= SPEC_TOLERANCE;
    }
    if (actual.type() != expected.type()) {
        return false;
    }
    if (actual.is_array()) {
        if (actual.size() != expected.size()) {
            return false;
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!same_json(actual[i], expected[i])) {
                return false;
            }
        }
        return true;
    }
    if (actual.is_object()) {
        if (actual.size() != expected.size()) {
            return false;
        }
        for (auto it = expected.begin(); it != expected.end(); ++it) {
            if (!actual.contains(it.key()) || !same_json(actual.at(it.key()), it.value())) {
                return false;
            }
        }
        return true;
    }
    return actual == expected;
}

// ============================================================================
// 1. Auto-Discovered Protocol Conformance Tests (ALL spec/protocol/*.json)
// ============================================================================

void run_protocol_vp9_spec(const fs::path& path) {
    json spec = read_json_file(path.string());

    size_t parse_count = 0;
    for (const auto& c : spec.at("parse_cases")) {
        ++parse_count;
        std::string desc = c.value("description", "");
        auto bytes = hex_to_bytes(c.at("hex").get<std::string>());
        bool expect_ok = c.at("ok").get<bool>();

        if (expect_ok) {
            auto info = respan::span03::parse_vp9_header(bytes);
            OW_CHECK_MSG(info.profile == c.at("profile").get<uint8_t>(), desc);
            OW_CHECK_MSG(info.is_keyframe == c.at("is_keyframe").get<bool>(), desc);
            OW_CHECK_MSG(info.show_frame == c.at("show_frame").get<bool>(), desc);
            OW_CHECK_MSG(respan::span03::is_vp9_keyframe(bytes) == info.is_keyframe, desc);
            if (c.at("width").is_null()) {
                OW_CHECK_MSG(!info.width.has_value(), desc);
            } else {
                OW_CHECK_MSG(info.width.has_value() && *info.width == c.at("width").get<uint16_t>(), desc);
            }
            if (c.at("height").is_null()) {
                OW_CHECK_MSG(!info.height.has_value(), desc);
            } else {
                OW_CHECK_MSG(info.height.has_value() && *info.height == c.at("height").get<uint16_t>(), desc);
            }
        } else {
            bool threw = false;
            try {
                (void)respan::span03::parse_vp9_header(bytes);
            } catch (const respan::span03::SpanError&) {
                threw = true;
            }
            OW_CHECK_MSG(threw, "expected parse_vp9_header to reject: " + desc);
        }
    }

    size_t framing_count = 0;
    for (const auto& c : spec.at("framing_cases")) {
        ++framing_count;
        std::string desc = c.value("description", "");
        uint64_t seq = c.at("seq").get<uint64_t>();
        auto vp9 = hex_to_bytes(c.at("vp9_hex").get<std::string>());
        auto expected_wire = hex_to_bytes(c.at("wire_hex").get<std::string>());

        auto encoded = respan::span03::detail::pack_frame(seq, vp9.data(), vp9.size(), c.at("t_ms").get<uint64_t>());
        OW_CHECK_MSG(encoded == expected_wire, desc);

        auto [dec_seq, t_ms, dec_vp9] = fixtures::decode_v2_frame(expected_wire);
        OW_CHECK_MSG(dec_seq == seq, desc);
        OW_CHECK_MSG(t_ms == c.at("t_ms").get<uint64_t>(), desc);
        OW_CHECK_MSG(dec_vp9 == vp9, desc);
    }

    size_t invalid_wire_count = 0;
    for (const auto& c : spec.at("invalid_wire_cases")) {
        ++invalid_wire_count;
        std::string desc = c.value("description", "");
        auto wire = hex_to_bytes(c.at("wire_hex").get<std::string>());
        bool threw = false;
        try {
            (void)fixtures::decode_v2_frame(wire);
        } catch (const respan::span03::SpanError&) {
            threw = true;
        }
        OW_CHECK_MSG(threw, "expected decode_v2_frame to reject: " + desc);
    }

    auto kf = fixtures::synthetic_vp9_keyframe(1280, 720, {0xAA, 0xBB});
    auto kf_info = respan::span03::parse_vp9_header(kf);
    OW_CHECK(kf_info.is_keyframe && kf_info.profile == 0 && kf_info.show_frame);
    OW_CHECK(kf_info.width == 1280 && kf_info.height == 720);
    auto delta = fixtures::synthetic_vp9_delta({0xDE, 0xAD});
    auto delta_info = respan::span03::parse_vp9_header(delta);
    OW_CHECK(!delta_info.is_keyframe && delta_info.profile == 0 && delta_info.show_frame);

    std::cout << "[PASS] spec/protocol/vp9.json (" << parse_count << " parse, "
              << framing_count << " framing, " << invalid_wire_count << " invalid wire)\n";
}

void run_protocol_replay_buffer_spec(const fs::path& path) {
    json spec = read_json_file(path.string());
    auto kf = fixtures::synthetic_vp9_keyframe(640, 480, {1, 2});
    auto delta = fixtures::synthetic_vp9_delta({3, 4});

    size_t case_count = 0;
    for (const auto& c : spec.at("cases")) {
        ++case_count;
        std::string desc = c.value("description", "");
        size_t max_bytes = c.at("max_bytes").get<size_t>();
        size_t max_frames = c.at("max_frames").get<size_t>();
        respan::span03::ReplayBuffer buf(max_bytes, max_frames);

        for (const auto& step : c.at("steps")) {
            std::string op = step.at("op").get<std::string>();
            if (op == "push_keyframe" || op == "push_delta") {
                const auto& payload = (op == "push_keyframe") ? kf : delta;
                bool expect_err = step.value("expect_error", false);
                if (expect_err) {
                    bool threw = false;
                    try {
                        (void)buf.push(payload);
                    } catch (const respan::span03::SpanError&) {
                        threw = true;
                    }
                    OW_CHECK_MSG(threw, desc);
                } else {
                    uint64_t seq = buf.push(payload);
                    OW_CHECK_MSG(seq == step.at("expect_seq").get<uint64_t>(), desc);
                }
            } else if (op == "apply_server_ack") {
                buf.apply_server_ack(step.at("seq").get<uint64_t>());
                auto expected = step.at("expect_seqs").get<std::vector<uint64_t>>();
                OW_CHECK_MSG(buf.buffered_seqs() == expected, desc);
            } else if (op == "resume" || op == "frames_from") {
                auto seq = step.at("seq").get<uint64_t>();
                if (step.value("expect_error", false)) {
                    try {
                        buf.resume(seq);
                        OW_CHECK_MSG(false, desc);
                    } catch (const respan::span03::SpanError& e) {
                        OW_CHECK(e.code() == respan::span03::ErrorCode::Transport);
                    }
                    continue;
                }
                auto frames = op == "resume" ? buf.resume(seq) : buf.frames_from(seq);
                std::vector<uint64_t> actual;
                for (const auto& f : frames) {
                    actual.push_back(f.seq);
                }
                auto expected = step.at("expect_seqs").get<std::vector<uint64_t>>();
                OW_CHECK_MSG(actual == expected, desc);
            } else if (op == "record_result") {
                buf.record_result_received(step.at("seq").get<uint64_t>());
                OW_CHECK_MSG(buf.client_ack() == step.at("expect_client_ack").get<uint64_t>(), desc);
            } else {
                OW_CHECK_MSG(false, "unknown replay_buffer step op: " + op);
            }
        }
    }

    {
        respan::span03::ReplayBuffer buf(1 << 20, 1);
        buf.push(kf);
        buf.apply_server_ack(1);
        auto queued = buf.reserve(kf, 100);
        OW_CHECK(buf.resume(1).empty());
        buf.retain(queued);
        OW_CHECK(buf.resume(1).at(0).t_ms == 100);
    }

    {
        respan::span03::SendLog log;
        OW_CHECK(log.image() == 0);
        OW_CHECK(log.has_pending(false));
        log.images.record_sent({0xff});
        OW_CHECK(log.has_pending(true));
        OW_CHECK(!log.has_pending(false));
    }

    // ReplayBuffer invariants across caught-up acks and oversized GOPs.
    {
        // Caught-up server ack emptying the buffer mid-GOP must NOT drop subsequent deltas.
        respan::span03::ReplayBuffer buf(1048576, 100);
        OW_CHECK(buf.push(kf) == 0);
        OW_CHECK(buf.push(delta) == 1);
        OW_CHECK(buf.push(delta) == 2);
        buf.apply_server_ack(3);
        OW_CHECK(buf.empty());
        OW_CHECK(buf.push(delta) == 3);
        OW_CHECK(buf.push(delta) == 4);
        OW_CHECK((buf.buffered_seqs() == std::vector<uint64_t>{3, 4}));
        auto replayed = buf.frames_from(3);
        OW_CHECK(replayed.size() == 2 && replayed[0].seq == 3 && replayed[1].seq == 4);
    }
    {
        // A single GOP exceeding max_frames evicts the GOP and skips deltas until next keyframe.
        respan::span03::ReplayBuffer buf(1048576, 3);
        OW_CHECK(buf.push(kf) == 0);
        OW_CHECK(buf.push(delta) == 1);
        OW_CHECK(buf.push(delta) == 2);
        OW_CHECK(buf.push(delta) == 3); // Exceeds max_frames=3 with no second keyframe
        OW_CHECK(buf.empty());
        auto frames = buf.frames_from(0);
        OW_CHECK_MSG(frames.empty() || frames.front().is_keyframe, "delta at head after eviction");
        // Subsequent delta while awaiting keyframe after eviction must be skipped.
        OW_CHECK(buf.push(delta) == 4);
        OW_CHECK(buf.empty());
        frames = buf.frames_from(0);
        OW_CHECK_MSG(frames.empty() || frames.front().is_keyframe, "delta pushed while awaiting keyframe");
        // Next keyframe recovers cleanly and subsequent deltas buffer again.
        OW_CHECK(buf.push(kf) == 5);
        OW_CHECK(buf.push(delta) == 6);
        frames = buf.frames_from(5);
        OW_CHECK(frames.size() == 2 && frames[0].seq == 5 && frames[0].is_keyframe && frames[1].seq == 6);
    }
    {
        // A single oversized keyframe exceeding max_bytes must be evicted, not retained.
        respan::span03::ReplayBuffer buf(64 * 1024, 100);
        std::vector<uint8_t> huge_payload(70 * 1024, 0xAB);
        auto huge_kf = fixtures::synthetic_vp9_keyframe(1920, 1080, huge_payload);
        OW_CHECK(huge_kf.size() > 64 * 1024);
        OW_CHECK(buf.push(huge_kf) == 0);
        OW_CHECK_MSG(buf.empty() && buf.total_bytes() == 0, "violated: oversized lone keyframe not evicted");
        // Deltas after oversized keyframe eviction are skipped until next normal keyframe.
        OW_CHECK(buf.push(delta) == 1);
        OW_CHECK(buf.empty());
        OW_CHECK(buf.push(kf) == 2);
        OW_CHECK((buf.buffered_seqs() == std::vector<uint64_t>{2}));
    }

    std::cout << "[PASS] spec/protocol/replay_buffer.json (" << case_count << " cases + GOP invariants)\n";
}

void run_protocol_close_codes_spec(const fs::path& path) {
    json spec = read_json_file(path.string());
    size_t count = 0;
    for (const auto& c : spec.at("cases")) {
        ++count;
        int code = c.at("code").get<int>();
        std::string expected_action = c.at("action").get<std::string>();
        bool expected_retryable = c.at("retryable").get<bool>();

        auto action = respan::span03::classify_close_code(code);
        OW_CHECK_MSG(
            respan::span03::close_action_to_string(action) == expected_action,
            "close code " + std::to_string(code)
        );
        OW_CHECK_MSG(
            respan::span03::is_retryable_close_code(code) == expected_retryable,
            "retryable mismatch for code " + std::to_string(code)
        );
    }

    std::cout << "[PASS] spec/protocol/close_codes.json (" << count << " cases)\n";
}

void run_protocol_http_errors_spec(const fs::path& path) {
    json spec = read_json_file(path.string());
    size_t count = 0;
    for (const auto& c : spec.at("cases")) {
        ++count;
        int status = c.at("status").get<int>();
        std::string body_code = c.at("body_code").get<std::string>();
        std::string expected_type = c.at("error_type").get<std::string>();
        bool expected_retryable = c.at("retryable").get<bool>();

        std::string body = json{{"error", body_code}, {"message", "spec test"}}.dump();
        auto err = respan::span03::error_from_http(status, body);
        OW_CHECK_MSG(
            err.error_type() == expected_type,
            "HTTP " + std::to_string(status) + " (" + body_code + "): got " + err.error_type()
                + ", expected " + expected_type
        );
        OW_CHECK_MSG(
            err.retryable() == expected_retryable,
            "HTTP " + std::to_string(status) + " retryable mismatch"
        );
        OW_CHECK_MSG(
            respan::span03::is_retryable_http_status(status) == expected_retryable,
            "is_retryable_http_status(" + std::to_string(status) + ") mismatch"
        );
    }

    std::cout << "[PASS] spec/protocol/http_errors.json (" << count << " cases)\n";
}

void run_protocol_questions_spec(const fs::path& path) {
    json spec = read_json_file(path.string());
    respan::span03::FilterEngine empty("[]");
    OW_CHECK(empty.values().empty());
    auto expect_invalid = [](const json& input, const std::string& hint) {
        try {
            respan::span03::SpanClient::validate_config(input.dump());
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
            OW_CHECK_MSG(e.message().find(hint) != std::string::npos, e.message());
        }
    };
    expect_invalid({{"questions", nullptr}}, "array");
    expect_invalid({{"questions", json::object()}}, "array");
    expect_invalid({{"questions", json::array()}}, "at least one question");
    expect_invalid(json::parse(R"({"questions":[{"id":7,"text":"ok","type":"count"}]})"), "id must be a non-empty string");
    expect_invalid(json::parse(R"({"questions":[{"id":"q","text":42,"type":"count"}]})"), "text must be a non-empty string");
    expect_invalid(json::parse(R"({"questions":[{"id":"q","text":"ok","type":"choice"}]})"), "options");
    const json questions = json::array({spec.at("valid_cases").at(0).at("question")});
    for (auto res : {1, 65535}) {
        respan::span03::SpanClient::validate_config(json{{"questions", questions}, {"res", res}}.dump());
    }
    for (const auto& res : std::vector<json>{0, 65536, UINT64_MAX, -1, 1.5, true, "640", nullptr}) {
        expect_invalid({{"questions", questions}, {"res", res}}, "1..65535");
    }
    for (const auto* invalid : {
        R"({"questions":[{"id":"q","text":"open?","type":"yes_no"}],"metadata":"text"})",
        R"({"questions":[{"id":"q","text":"where?","type":{"points":{"heatmap":"true"}}}]})",
        R"({"questions":[{"id":"q","text":"where?","type":{"boxes":{"heatmap":1}}}]})"}) {
        try {
            respan::span03::SpanClient::validate_config(invalid);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
        }
    }
    size_t valid_count = 0;
    for (const auto& c : spec.at("valid_cases")) {
        ++valid_count;
        std::string desc = c.value("description", "");
        json cfg{
            {"model", "span-03"},
            {"res", 640},
            {"questions", json::array({c.at("question")})},
        };
        respan::span03::SpanClient::validate_config(cfg.dump());
        respan::span03::FilterEngine eng(cfg.at("questions").dump());
        (void)eng;
    }

    size_t invalid_count = 0;
    for (const auto& c : spec.at("invalid_cases")) {
        ++invalid_count;
        std::string desc = c.value("description", "");
        json cfg{
            {"model", "span-03"},
            {"res", 640},
            {"questions", json::array({c.at("question")})},
        };
        bool threw = false;
        try {
            respan::span03::SpanClient::validate_config(cfg.dump());
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK_MSG(e.code() == respan::span03::ErrorCode::InvalidConfig, desc);
            threw = true;
        }
        OW_CHECK_MSG(threw, "expected validate_config to reject: " + desc);
        try {
            respan::span03::FilterEngine invalid(cfg.at("questions").dump());
            OW_CHECK_MSG(false, "expected FilterEngine to reject: " + desc);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
        }
    }

    std::cout << "[PASS] spec/protocol/questions.json (" << valid_count << " valid, "
              << invalid_count << " invalid)\n";
}

void run_protocol_image_resend_spec(const fs::path& path) {
    const json spec = read_json_file(path.string());
    const auto& limits = spec.at("limits");
    OW_CHECK(limits.at("max_images").get<size_t>() == respan::span03::MAX_RESEND_IMAGES);
    OW_CHECK(limits.at("max_bytes").get<size_t>() == respan::span03::MAX_RESEND_BYTES);
    size_t case_count = 0;
    for (const auto& c : spec.at("cases")) {
        const auto description = c.at("description").get<std::string>();
        respan::span03::ImageResend images(c.value("max_images", limits.at("max_images").get<size_t>()),
                                      c.value("max_bytes", limits.at("max_bytes").get<size_t>()));
        for (const auto& step : c.at("steps")) {
            const auto op = step.at("op").get<std::string>();
            if (op == "send") {
                // Each image's bytes are its index, so a resend names what it carries.
                images.record_sent(std::vector<uint8_t>(step.at("size").get<size_t>(),
                                                        static_cast<uint8_t>(images.sent())));
            } else if (op == "result") {
                OW_CHECK_MSG(images.answered(step.at("client_seq").get<uint64_t>())
                                 == step.at("expect_delivered").get<bool>(), description);
            } else {
                const auto& base = step.at("expect_image_base");
                const auto got = images.image_base();
                OW_CHECK_MSG(base.is_null() ? !got : got == base.get<uint64_t>(), description);
                std::vector<uint64_t> resent;
                for (const auto& image : images.unanswered()) resent.push_back(image.at(0));
                OW_CHECK_MSG(resent == step.at("expect_resend").get<std::vector<uint64_t>>(), description);
            }
        }
        ++case_count;
    }
    std::cout << "[PASS] spec/protocol/image_resend.json (" << case_count << " cases)\n";
}

void run_protocol_state_machine_spec(const fs::path& path) {
    json spec = read_json_file(path.string());

    // Verify all canonical states exist in StreamState.
    const std::vector<respan::span03::StreamState> all_states = {
        respan::span03::StreamState::Connecting,
        respan::span03::StreamState::Open,
        respan::span03::StreamState::Reconnecting,
        respan::span03::StreamState::Closing,
        respan::span03::StreamState::Closed,
        respan::span03::StreamState::Failed,
    };
    std::vector<std::string> actual_states;
    for (auto s : all_states) {
        actual_states.push_back(respan::span03::stream_state_to_string(s));
    }
    OW_CHECK(actual_states == spec.at("states").get<std::vector<std::string>>());

    // Verify timeout constants.
    const auto& timeouts = spec.at("timeouts_s");
    OW_CHECK(respan::span03::HTTP_REQUEST_TIMEOUT_S == timeouts.at("http_request").get<int>());
    OW_CHECK(respan::span03::WS_CONNECT_TIMEOUT_S == timeouts.at("ws_connect").get<int>());
    OW_CHECK(respan::span03::END_DRAIN_TIMEOUT_S == timeouts.at("end_drain").get<int>());
    OW_CHECK(respan::span03::ACK_INTERVAL_S == timeouts.at("ack_interval").get<int>());
    OW_CHECK(respan::span03::DEFAULT_HOLD_SECONDS == timeouts.at("default_hold_seconds").get<uint64_t>());

    // Verify queue limits.
    const auto& limits = spec.at("limits");
    OW_CHECK(respan::span03::MAX_RESULT_QUEUE == limits.at("max_result_queue").get<size_t>());
    OW_CHECK(respan::span03::MAX_EVENT_QUEUE == limits.at("max_event_queue").get<size_t>());
    OW_CHECK(respan::span03::MAX_OUTBOUND_QUEUE == limits.at("max_outbound_queue").get<size_t>());
    OW_CHECK(respan::span03::ACK_EVERY_RESULTS == limits.at("ack_every_results").get<uint64_t>());

    // Verify HTTP retry statuses.
    for (int s : spec.at("http_retry_statuses").get<std::vector<int>>()) {
        OW_CHECK_MSG(respan::span03::is_retryable_http_status(s), "expected retryable HTTP status " + std::to_string(s));
    }

    std::cout << "[PASS] spec/protocol/state_machine.json (states, timeouts, limits, retry statuses)\n";
}

void test_relay_input_window() {
    using respan::span03::detail::InputWindow;
    InputWindow legacy(json::object());
    OW_CHECK(legacy.reserve(1) == 0 && !legacy.fits(1));
    legacy.acknowledge(1u);
    OW_CHECK(legacy.empty());
    for (auto invalid : {
        R"({"input_window":8})", R"({"input_window_bytes":16777216})",
        R"({"input_window":null,"input_window_bytes":null})",
        R"({"input_window":8.0,"input_window_bytes":16777216})",
        R"({"input_window":0,"input_window_bytes":16777216})",
        R"({"input_window":33,"input_window_bytes":16777216})",
        R"({"input_window":8,"input_window_bytes":16777215})",
        R"({"input_window":8,"input_window_bytes":33554433})"}) {
        try {
            InputWindow window(json::parse(invalid));
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& error) {
            OW_CHECK(error.code() == respan::span03::ErrorCode::Protocol);
        }
    }
    constexpr size_t cap = 16 << 20;
    InputWindow window(json::parse(R"({"input_window":8,"input_window_bytes":16777216})"));
    OW_CHECK(window.fits(cap));
    OW_CHECK(window.reserve(cap - 10) == 0);
    OW_CHECK(window.reserve(3) == 1);
    OW_CHECK(window.reserve(7) == 2);
    OW_CHECK(!window.fits(1));
    window.acknowledge(2u);
    OW_CHECK(window.fits(cap - 7) && !window.fits(cap - 6));
    for (size_t i = 3; i < 10; ++i) OW_CHECK(window.reserve(1) == i);
    OW_CHECK(!window.fits(1));
    for (const auto& invalid : json::array({nullptr, "3", 3.0, 1u, 2u, 11u})) {
        try {
            window.acknowledge(invalid);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& error) {
            OW_CHECK(error.code() == respan::span03::ErrorCode::Protocol);
        }
    }
    window.acknowledge(10u);
    OW_CHECK(window.empty() && window.fits(cap));
}

void test_vp9_source() {
    try {
        respan::span03::Vp9Source invalid("");
        OW_CHECK(false);
    } catch (const std::invalid_argument&) {}
    const auto* path = std::getenv("RESPAN_TEST_VIDEO");
    if (!path || !*path) return;
    using Backend = respan::span03::Vp9Backend;
    for (const auto mode : {Backend::Auto, Backend::GStreamer, Backend::FFmpeg}) {
        respan::span03::Vp9Source source(path, {mode});
        OW_CHECK(source.backend() == (mode == Backend::Auto ? Backend::GStreamer : mode));
        int count = 0;
        while (auto frame = source.next_frame()) {
            if (!count) OW_CHECK(respan::span03::is_vp9_keyframe(*frame));
            ++count;
        }
        OW_CHECK(count == 10);
    }
}

void test_base_url_precedence() {
    // Run before any worker threads are started and restore the caller's environment.
    std::map<std::string, std::optional<std::string>> saved;
    for (const auto* name : {"RESPAN_GATEWAY_URL", "SPAN03_BASE_URL"}) {
        const char* value = std::getenv(name);
        saved[name] = value ? std::optional<std::string>(value) : std::nullopt;
    }
    unsetenv("RESPAN_GATEWAY_URL");
    setenv("SPAN03_BASE_URL", "https://legacy.example", 1);
    OW_CHECK(respan::span03::SpanClient("test-key").base_url() == "https://gateway.respan.ai");
    setenv("RESPAN_GATEWAY_URL", "  ", 1);
    OW_CHECK(respan::span03::SpanClient("test-key", "").base_url() == "https://gateway.respan.ai");
    setenv("RESPAN_GATEWAY_URL", " https://proxy.example/base/// ", 1);
    OW_CHECK(respan::span03::SpanClient("test-key").base_url() == "https://proxy.example/base");
    OW_CHECK(respan::span03::SpanClient("test-key", " ").base_url() == "https://proxy.example/base");
    OW_CHECK(respan::span03::SpanClient("test-key", " https://custom.example/ ").base_url()
             == "https://custom.example");
    for (const auto& [name, value] : saved) {
        if (value) {
            setenv(name.c_str(), value->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
}

void test_all_protocol_specs_autodiscovered() {
    auto files = discover_json_files(std::string(RESPAN_SPEC_DIR) + "/protocol");
    size_t handled = 0;
    for (const auto& p : files) {
        std::string name = p.filename().string();
        if (name == "vp9.json") {
            run_protocol_vp9_spec(p);
        } else if (name == "replay_buffer.json") {
            run_protocol_replay_buffer_spec(p);
        } else if (name == "close_codes.json") {
            run_protocol_close_codes_spec(p);
        } else if (name == "http_errors.json") {
            run_protocol_http_errors_spec(p);
        } else if (name == "image_resend.json") {
            run_protocol_image_resend_spec(p);
        } else if (name == "questions.json") {
            run_protocol_questions_spec(p);
        } else if (name == "state_machine.json") {
            run_protocol_state_machine_spec(p);
        } else {
            OW_CHECK_MSG(false, "unhandled spec/protocol file discovered: " + name);
        }
        ++handled;
    }
    OW_CHECK(handled >= 7);
    std::cout << "[PASS] Auto-discovered and verified all " << handled << " spec/protocol/*.json files\n";
}

// ============================================================================
// 2. Shared Signal Conformance Tests (auto-discovered, via v2 FilterEngine)
// ============================================================================

json run_signal_case_via_filter_engine(const json& c) {
    std::string signal_kind = c.at("signal").get<std::string>();
    const auto& watch = c.at("watch");
    std::string watch_type = watch.at("type").get<std::string>();
    std::string watch_name = watch.value("name", "w");
    std::string watch_text = watch.value("text", "watch question");

    // Map spec watch into v2 Question JSON.
    json q_type;
    if (watch_type == "choice") {
        q_type = json{{"choice", json::array({"a", "b"})}};
    } else if (watch_type == "point") {
        q_type = json{{"points", {{"heatmap", false}}}};
    } else if (watch_type == "box") {
        q_type = json{{"boxes", {{"heatmap", false}}}};
    } else {
        q_type = watch_type == "number" ? "count" : watch_type;
    }
    json questions = json::array({
        {{"id", watch_name}, {"text", watch_text}, {"type", q_type}}
    });

    // Build v2 FilterEngine filter config (including signal compatibility check in SDK!).
    json filter_opts = (c.contains("options") && c["options"].is_object())
        ? c["options"]
        : json::object();
    filter_opts["signal"] = signal_kind;
    // Ungated spec cases observe raw firings before the delivery throttle.
    if (signal_kind == "event" && !c.value("gate", false) && filter_opts.value("throttle", 0.0) > 0) {
        filter_opts.erase("throttle");
    }
    json filters = json{{watch_name, filter_opts}};

    // Construct v2 FilterEngine (validates signal/watch compatibility and filter options!).
    respan::span03::FilterCore engine(questions, filters);

    json defaults = c.contains("defaults") ? c["defaults"] : json::object();
    json observations = c.contains("observations") ? c["observations"] : json::array();
    json finishes = c.contains("finish") ? c["finish"] : json::array();

    std::vector<respan::span03::StreamEvent> events;
    uint64_t seq = 0;
    for (const auto& raw : observations) {
        json merged = defaults.is_object() ? defaults : json::object();
        if (raw.is_object()) {
            for (auto it = raw.begin(); it != raw.end(); ++it) {
                merged[it.key()] = it.value();
            }
        }

        double t = (merged.contains("t") && merged["t"].is_number()) ? merged["t"].get<double>() : 0.0;
        std::string source = (merged.contains("source") && merged["source"].is_string())
            ? merged["source"].get<std::string>()
            : "span-03-v14";

        // Encode observation as a v2 FrameResult answer.
        json ans_val = json::object();
        if (watch_type == "yes_no") {
            ans_val["yes_no"] = merged.contains("value") ? merged["value"] : json(nullptr);
        } else if (watch_type == "choice") {
            ans_val["choice"] = merged.contains("value") ? merged["value"] : json(nullptr);
        } else if (watch_type == "moment") {
            bool fired = (merged.contains("fired") && merged["fired"].is_boolean())
                ? merged["fired"].get<bool>()
                : false;
            ans_val["moment"] = fired;
        } else if (watch_type == "number" || watch_type == "count") {
            ans_val["count"] = merged.contains("value") ? merged["value"] : json(nullptr);
        } else if (watch_type == "point" || watch_type == "box") {
            // The signal fixtures use tuples. The v2 engine accepts named coordinates.
            const bool points = watch_type == "point";
            const auto where = merged.value("where", json::object());
            const auto coords = where.value(watch_type, merged.value("value", json(nullptr)));
            auto& items = ans_val[points ? "points" : "boxes"] = json::array();
            if (!coords.is_null()) {
                if (points) {
                    items.push_back({{"x", coords.at(0)}, {"y", coords.at(1)}});
                } else {
                    items.push_back({{"x0", coords.at(0)}, {"y0", coords.at(1)},
                                     {"x1", coords.at(2)}, {"y1", coords.at(3)}});
                }
            }
        }

        json ans{
            {"question", watch_name},
            {"value", ans_val},
        };
        if (merged.contains("conf") && merged["conf"].is_number()) {
            ans["confidence"] = merged["conf"].get<double>();
        }
        if (merged.contains("probs") && merged["probs"].is_object()) {
            ans["probs"] = merged["probs"];
        }
        if (merged.contains("onset") && merged["onset"].is_number()) {
            ans["onset"] = merged["onset"].get<double>();
        }
        if (merged.contains("where")) {
            ans["where"] = merged["where"];
        }

        json frame_result{
            {"seq", seq++},
            {"t", t},
            {"source", source},
            {"answers", json::array({ans})},
        };

        auto evs = engine.process_frame(frame_result);
        events.insert(events.end(), evs.begin(), evs.end());
    }

    for (const auto& reason : finishes) {
        auto evs = engine.finish(reason.is_string() ? reason.get<std::string>() : "session_ended");
        events.insert(events.end(), evs.begin(), evs.end());
    }

    json ev_arr = json::array();
    for (const auto& ev : events) {
        ev_arr.push_back(json::parse(respan::span03::event_to_json(ev)));
    }

    return json{
        {"events", std::move(ev_arr)},
        {"final", respan::span03::FilterInspector::snapshot(engine, watch_name)},
    };
}

void test_all_signal_specs_autodiscovered_via_v2_engine() {
    auto files = discover_json_files(std::string(RESPAN_SPEC_DIR) + "/signals");

    size_t total = 0;
    for (const auto& path : files) {
        std::string fname = path.filename().string();
        json root = read_json_file(path.string());
        const auto& cases = root.at("cases");
        size_t file_count = 0;
        for (const auto& c : cases) {
            ++total;
            ++file_count;
            std::string desc = c.value("description", "unnamed");
            std::string label = "[" + fname + ": " + desc + "]";

            if (c.value("raises", false)) {
                bool threw = false;
                try {
                    (void)run_signal_case_via_filter_engine(c);
                } catch (const respan::span03::SpanError&) {
                    threw = true;
                }
                OW_CHECK_MSG(threw, label + " expected error from FilterEngine");
                continue;
            }

            json actual = run_signal_case_via_filter_engine(c);
            const json& expected = c.at("expected");
            OW_CHECK_MSG(
                same_json(actual.at("events"), expected.at("events")),
                label + " events mismatch\n  actual:   " + actual.at("events").dump()
                    + "\n  expected: " + expected.at("events").dump()
            );
            if (expected.contains("final")) {
                OW_CHECK_MSG(
                    same_json(actual.at("final"), expected.at("final")),
                    label + " final mismatch\n  actual:   " + actual.at("final").dump()
                        + "\n  expected: " + expected.at("final").dump()
                );
            }
        }
        std::cout << "[PASS] spec/signals/" << fname << " via v2 FilterEngine (" << file_count << " cases)\n";
    }
    OW_CHECK(total == 50);
    std::cout << "[PASS] Total signal conformance cases passed via v2 FilterEngine: " << total << "/50\n";
}

// ============================================================================
// 3. Standalone FilterEngine & 10,000-Event Cap Test
// ============================================================================

void test_large_reconnect_window() {
    using namespace respan::span03;
    for (uint64_t seconds : std::vector<uint64_t>{10'000'000'000ULL, UINT64_MAX}) {
        ReconnectWindow window(seconds);
        ReplayBuffer replay;
        window.begin(replay);
        OW_CHECK(window.deadline() > std::chrono::steady_clock::now() + std::chrono::hours(1));
        const auto first = window.deadline();
        window.attached(0);
        window.begin(replay);
        OW_CHECK(window.deadline() == first);
    }
}

void test_outbound_slot_held_during_write() {
    using namespace respan::span03;
    SendLog log;
    detail::OutboundQueue queue;
    std::mutex mutex;
    auto submit = [&](size_t i) {
        const uint8_t data[] = {static_cast<uint8_t>(i >> 8), static_cast<uint8_t>(i)};
        return queue.push_image(log, data, sizeof(data));
    };
    auto require_full = [&] {
        try {
            (void)submit(MAX_OUTBOUND_QUEUE);
            OW_CHECK(false);
        } catch (const SpanError& e) {
            OW_CHECK(e.code() == ErrorCode::Transport);
        }
    };
    for (size_t i = 0; i < MAX_OUTBOUND_QUEUE; ++i) OW_CHECK(submit(i) == i);
    OW_CHECK(queue.write_budget() == MAX_OUTBOUND_QUEUE);
    require_full();
    OW_CHECK(queue.write_budget() == MAX_OUTBOUND_QUEUE);
    for (size_t i = 0; i <= MAX_OUTBOUND_QUEUE; ++i) {
        const bool sent = queue.write_one(std::unique_lock<std::mutex>(mutex), [&](auto&& frame) {
            const auto& bytes = std::get<std::vector<uint8_t>>(frame);
            OW_CHECK(bytes.size() == 2 && bytes[0] * 256u + bytes[1] == i);
            if (i == 0) {
                std::lock_guard<std::mutex> lock(mutex);
                require_full();
            }
            return i != 0;
        });
        OW_CHECK(sent == (i != 0));
        if (i == 0) {
            OW_CHECK(submit(MAX_OUTBOUND_QUEUE) == MAX_OUTBOUND_QUEUE);
            require_full();
        }
    }
    OW_CHECK(queue.empty());
}

void test_delivery_preserves_endings() {
    respan::span03::detail::DeliveryQueue<int> queue(2, [](const int& item) { return item < 0; });
    // Negative items stand for state endings.
    for (int item : {-1, 1, 2}) queue.push(item);
    OW_CHECK(queue.receive(0) == -1);
    OW_CHECK(queue.receive(0) == 2);
    for (int item : {-1, -2, 3, -3}) queue.push(item);
    OW_CHECK(queue.receive(0) == -2);
    OW_CHECK(queue.receive(0) == -3);
}

void test_delivery_drains_before_failure() {
    respan::span03::detail::DeliveryQueue<int> queue(1);
    queue.push(-1);
    queue.push(0);
    queue.push(1);
    queue.close(respan::span03::SpanError(respan::span03::ErrorCode::Protocol, "failed"), {2, 3});
    queue.close();
    try {
        (void)queue.receive(0);
        OW_CHECK(false);
    } catch (const respan::span03::SpanError& e) {
        OW_CHECK(e.code() == respan::span03::ErrorCode::ResultOverflow);
    }
    for (int expected : {1, 2, 3}) OW_CHECK(queue.receive(0) == expected);
    try {
        (void)queue.receive(0);
        OW_CHECK(false);
    } catch (const respan::span03::SpanError& e) {
        OW_CHECK(e.code() == respan::span03::ErrorCode::Protocol);
    }
}

void test_filter_engine_and_bounded_events() {
    const std::string questions = R"([
        {"id": "door", "text": "is the door open?", "type": "yes_no"},
        {"id": "spill", "text": "did a spill happen?", "type": "moment"},
        {"id": "people", "text": "how many people?", "type": "count"}
    ])";
    const std::string filters = R"({
        "door": {"debounce": [0.4, 0.6], "hysteresis": [0.75, 0.35], "timeout": 2.0, "min_conf": 0.5},
        "spill": {"throttle": 1.0, "min_conf": 0.6},
        "people": {"window": 1.0, "deadband": 0.5, "integer": true, "min_conf": 0.5}
    })";

    respan::span03::FilterEngine engine(questions, filters);

    respan::span03::FilterEngine large(questions, filters);
    large.process_frame(R"({"seq":0,"t":0,"answers":[{"question":"people","value":{"count":1234567},"confidence":1}]})");
    OW_CHECK(large.timeline_text().find("1234567") != std::string::npos);

    respan::span03::FilterEngine extreme(questions, filters);
    extreme.process_frame(R"({"seq":0,"t":0,"answers":[{"question":"people","value":{"count":1e308},"confidence":1}]})");
    extreme.process_frame(R"({"seq":1,"t":1,"answers":[{"question":"people","value":{"count":1.5e308},"confidence":1}]})");
    OW_CHECK(std::get<double>(extreme.values().at("people")) == 1.25e308);

    auto ev0 = engine.process_result_json(R"({
        "seq": 0, "t": 0.0, "latency_ms": 10.0, "error": null,
        "answers": [
            {"question": "door", "value": {"yes_no": false}, "confidence": 0.9},
            {"question": "people", "value": {"count": 2.0}, "confidence": 0.9}
        ]
    })");
    OW_CHECK(ev0.find("count_changed") != std::string::npos);

    auto ev1 = engine.process_result_json(R"({
        "seq": 1, "t": 0.2, "latency_ms": 10.0, "error": null,
        "answers": [
            {"question": "door", "value": {"yes_no": true}, "confidence": 0.9},
            {"question": "spill", "value": {"moment": true}, "confidence": 0.92}
        ]
    })");
    OW_CHECK(ev1.find("event_fired") != std::string::npos);

    auto ev2 = engine.process_result_json(R"({
        "seq": 2, "t": 0.6, "latency_ms": 10.0, "error": null,
        "answers": [
            {"question": "door", "value": {"yes_no": true}, "confidence": 0.95},
            {"question": "spill", "value": {"moment": true}, "confidence": 0.95}
        ]
    })");
    OW_CHECK(ev2.find("state_started") != std::string::npos);
    OW_CHECK(ev2.find("event_fired") == std::string::npos);

    OW_CHECK(std::get<bool>(engine.values().at("door")));
    OW_CHECK(engine.values_json().find("\"door\":true") != std::string::npos);
    OW_CHECK(engine.events_json().find("state_started") != std::string::npos);
    OW_CHECK(engine.timeline_text().find("START  door=true") != std::string::npos);
    OW_CHECK(engine.timeline_text().find("FIRED  spill") != std::string::npos);

    auto closed = engine.finish_json("stream_ended");
    OW_CHECK(closed.find("state_ended") != std::string::npos);

    // LocationMachine::answer must not throw on non-numeric x/y/x0..y1
    respan::span03::FilterEngine loc_eng(R"([
        {"id": "pts", "text": "pts?", "type": {"points": {"heatmap": false}}},
        {"id": "bxs", "text": "bxs?", "type": {"boxes": {"heatmap": false}}}
    ])");
    loc_eng.process_frame(json{
        {"seq", 0}, {"t", 0.0},
        {"answers", json::array({
            {{"question", "pts"}, {"value", {{"points", json::array({{{"x", "bad"}, {"y", nullptr}}})}}}, {"confidence", 0.9}},
            {{"question", "bxs"}, {"value", {{"boxes", json::array({{{"x0", "bad"}, {"y0", 0}, {"x1", 1}, {"y1", 1}}})}}}, {"confidence", 0.9}},
        })}
    }.dump());

    using Locations = std::vector<respan::span03::Location>;
    OW_CHECK(std::get<Locations>(loc_eng.values().at("pts")).empty());
    OW_CHECK(std::get<Locations>(loc_eng.values().at("bxs")).empty());
    loc_eng.process_frame(R"({"seq":1,"t":1,"answers":[
        {"question":"pts","value":{"points":[{"x":1,"y":2}]}}
    ]})");
    loc_eng.process_frame(R"({"seq":2,"t":2,"answers":[
        {"question":"pts","value":{"points":[{"x":3,"y":4},{"x":"bad"}]}}
    ]})");
    const auto pts = std::get<Locations>(loc_eng.values().at("pts"));
    OW_CHECK(pts.size() == 1 && std::get<respan::span03::Point>(pts[0]).x == 1);

    loc_eng.process_frame(R"({"seq":3,"t":3,"answers":[
        {"question":"bxs","value":{"boxes":[{"x0":0.25,"y0":0,"x1":1,"y1":1}]},"where":{"point":[0.4,0.5]}}
    ]})");
    const auto boxes = std::get<Locations>(loc_eng.values().at("bxs"));
    OW_CHECK(boxes.size() == 1 && std::get<respan::span03::Box>(boxes[0]).x0 == 0.25);

    // Offline v2 filters must ignore unwrapped coordinates even with explicit where.
    for (const auto& raw : {json::array({1}), json::array({1, "bad"}), json::array({1, 2, 3, 4}), json::array({0.2, 0.3})}) {
        loc_eng.process_frame(json{
            {"t", 4}, {"answers", json::array({
                {{"question", "pts"}, {"value", raw}, {"where", {{"point", {1, 2}}}}}
            })}
        }.dump());
        const auto current = std::get<Locations>(loc_eng.values().at("pts"));
        OW_CHECK(current.size() == 1 && std::get<respan::span03::Point>(current.front()).x == 1);
    }

    loc_eng.process_frame(R"({"t":5,"answers":[
        {"question":"pts","value":[0.1,0.2],"where":{"point":[0.1,"bad"]}}
    ]})");
    OW_CHECK(std::get<Locations>(loc_eng.values().at("pts")).size() == 1);

    // Extension fields are preserved without changing the declared location kind.
    loc_eng.process_frame(R"({"t":6,"answers":[
        {"question":"bxs","value":{"boxes":[{"x0":0.33,"y0":0,"x1":1,"y1":1,"x":"extension","score":0.75}]}},
        {"question":"pts","value":{"points":[{"x":0.5,"y":0.25,"x0":1}]}}
    ]})");
    const auto snapshot = loc_eng.values();
    OW_CHECK(std::get<respan::span03::Box>(std::get<Locations>(snapshot.at("bxs")).at(0)).x0 == 0.33);
    OW_CHECK(std::get<respan::span03::Point>(std::get<Locations>(snapshot.at("pts")).at(0)).y == 0.25);
    const auto raw_box = json::parse(loc_eng.values_json()).at("bxs").at(0);
    OW_CHECK(raw_box.contains("x") && raw_box.at("x") == "extension" && raw_box.at("score") == 0.75);
    loc_eng.process_frame(R"({"t":7,"answers":[
        {"question":"bxs","value":{"boxes":[]}},
        {"question":"pts","value":null}
    ]})");
    OW_CHECK(std::get<Locations>(loc_eng.values().at("pts")).empty());
    OW_CHECK(std::get<Locations>(loc_eng.values().at("bxs")).empty());

    // Verify bounded timeline at 10,000 events.
    respan::span03::FilterEngine bounded(
        R"([{"id": "ping", "text": "ping?", "type": "moment"}])",
        R"({"ping": {"throttle": 0.0}})"
    );
    for (int i = 0; i < 10050; ++i) {
        bounded.process_frame(json{
            {"seq", i},
            {"t", static_cast<double>(i) * 0.1},
            {"answers", json::array({
                {{"question", "ping"}, {"value", {{"moment", true}}}, {"confidence", 0.95}}
            })},
        }.dump());
    }
    OW_CHECK(bounded.events().size() == respan::span03::MAX_TIMELINE_EVENTS);
    OW_CHECK(std::abs(std::get<respan::span03::EventFired>(bounded.events().front()).t - 5.0) < 1e-6);

    std::cout << "[PASS] test_filter_engine_and_bounded_events\n";
}

// ============================================================================
// 4. Shared Out-of-Process Spec Mock Server (spec/mock-server/server.mjs)
// ============================================================================

class NodeMockServer {
public:
    NodeMockServer() {
        std::string script = std::string(RESPAN_SPEC_DIR) + "/mock-server/server.mjs";
        OW_CHECK_MSG(fs::exists(script), "mock server script not found: " + script);

        int pipefd[2];
        OW_CHECK(::pipe(pipefd) == 0);

        // EOF also ends the mock when a failed assertion aborts this process.
        int lifetime[2];
        OW_CHECK(::pipe(lifetime) == 0);
        pid_ = ::fork();
        OW_CHECK(pid_ >= 0);
        if (pid_ == 0) {
            ::close(lifetime[1]);
            ::dup2(lifetime[0], STDIN_FILENO);
            ::close(lifetime[0]);
            ::close(pipefd[0]);
            ::dup2(pipefd[1], STDOUT_FILENO);
            ::close(pipefd[1]);
            const char* args[] = {"node", script.c_str(), "--port", "0", "--exit-on-stdin-eof", nullptr};
            ::execvp("node", const_cast<char* const*>(args));
            ::_exit(127);
        }

        ::close(lifetime[0]);
        lifetime_ = lifetime[1];
        ::close(pipefd[1]);
        std::string line;
        char ch = 0;
        while (::read(pipefd[0], &ch, 1) == 1) {
            if (ch == '\n') break;
            line.push_back(ch);
        }
        ::close(pipefd[0]);

        const std::string prefix = "READY ";
        OW_CHECK_MSG(line.rfind(prefix, 0) == 0, "unexpected mock-server output: " + line);
        json ready = json::parse(line.substr(prefix.size()));
        url_ = ready.at("url").get<std::string>();
    }

    ~NodeMockServer() {
        if (pid_ > 0) {
            ::close(lifetime_);
            int status = 0;
            ::waitpid(pid_, &status, 0);
            pid_ = -1;
        }
    }

    const std::string& url() const { return url_; }

    json inspect(const std::string& stream_id) const {
        ix::HttpClient http(false);
        auto args = http.createRequest();
        args->connectTimeout = 5;
        args->transferTimeout = 5;
        auto resp = http.get(url_ + "/_inspect/" + stream_id, args);
        OW_CHECK(resp && resp->errorCode == ix::HttpErrorCode::Ok && resp->statusCode == 200);
        return json::parse(resp->body);
    }

    void reset() const {
        ix::HttpClient http(false);
        auto args = http.createRequest();
        args->connectTimeout = 5;
        args->transferTimeout = 5;
        auto resp = http.post(url_ + "/_reset", "", args);
        OW_CHECK(resp && resp->errorCode == ix::HttpErrorCode::Ok && resp->statusCode == 204);
    }

private:
    int lifetime_ = -1;
    pid_t pid_ = -1;
    std::string url_;
};

json make_scenario_config(
    const std::string& scenario,
    const json& extra_metadata = json::object(),
    const json& questions = json::array({
        {{"id", "door"}, {"text", "is the door open?"}, {"type", "yes_no"}}
    })
) {
    json meta = extra_metadata.is_object() ? extra_metadata : json::object();
    meta["scenario"] = scenario;
    return json{
        {"model", "span-03"},
        {"res", 640},
        {"questions", questions},
        {"metadata", meta},
    };
}

void test_watch_questions() {
    using respan::span03::Question;
    const auto points = Question::points("Where?");
    const auto cfg = respan::span03::detail::parse_config(respan::span03::detail::watch_config({
        points, Question::boxes("Cars").with_id("q1"), Question::points("Hands", true),
        Question::boxes("People", true), Question::moment("Arrival").with_id("q3"), points
    }));
    const auto& qs = cfg.at("questions");
    const auto minimal = respan::span03::detail::parse_config(json{{"questions", qs}}.dump());
    OW_CHECK(minimal.at("model") == "span-03" && minimal.at("res") == 640);
    OW_CHECK(!points.id && qs[0]["id"] == "q2" && qs[1]["id"] == "q1" && qs[2]["id"] == "q4");
    OW_CHECK(qs[3]["id"] == "q5" && qs[4]["id"] == "q3" && qs[5]["id"] == "q6");
    OW_CHECK(qs[0]["type"]["points"]["heatmap"] == false && qs[1]["type"]["boxes"]["heatmap"] == false);
    OW_CHECK(qs[2]["type"]["points"]["heatmap"] == true && qs[3]["type"]["boxes"]["heatmap"] == true);

    respan::span03::SpanClient client("test-key", "http://localhost");
    const auto invalid = [&](const auto& arg) {
        try {
            client.watch("absent.mp4", arg, [](const auto&) { return true; });
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
        }
    };
    for (auto value : {"", " \t", "  {bad", "[", "null", "123", "\"question\"",
                       R"({"questions":[{"text":"Here?","type":"yes_no"}]})"}) invalid(value);
    try {
        client.watch_images([] { return std::nullopt; }, {}, [](const auto&) { return true; });
        OW_CHECK(false);
    } catch (const respan::span03::SpanError& e) {
        OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
    }
    invalid(std::vector<Question>{});
    invalid(std::vector<Question>{points.with_id("a"), points.with_id("a")});
    invalid(points.with_id(" "));
    invalid(Question::count(" "));
    invalid(Question::choice("Which?", {"one"}));
    invalid(Question::choice("Which?", {"one", "one"}));
    invalid(Question::choice("Which?", {"one", " "}));
}

void test_shared_mock_server_scenarios() {
    NodeMockServer mock;
    respan::span03::SpanClient client("test-key", mock.url());
    {
        using respan::span03::Question;
        const auto clip = mock.url() + "/source/clip.mp4";
        std::vector<respan::span03::FrameResult> frames;
        const auto first = [&](const auto& frame) { frames.push_back(frame); return false; };
        client.watch(clip, "Is anyone here?", first);
        OW_CHECK(frames.size() == 1 && frames[0].seq == 0 && frames[0].t == 0 && frames[0].latency_ms == 3.5);
        OW_CHECK(frames[0].answers.size() == 1 && frames[0].answers[0].question == "q1");
        OW_CHECK(frames[0].answers[0].kind == "yes_no" && !std::get<bool>(frames[0].answers[0].value));

        client.watch(clip, Question::count("How many?"), first, false);
        OW_CHECK(frames.size() == 2 && std::get<double>(frames[1].answers[0].value) == 1);
        client.watch(clip, {Question::choice("Door?", {"open", "closed"}),
                            Question::moment("Arrival").with_id("q1")}, first);
        OW_CHECK(frames.size() == 3 && frames[2].answers.size() == 2);
        OW_CHECK(frames[2].answers[0].question == "q2" && std::get<std::string>(frames[2].answers[0].value) == "open");
        OW_CHECK(frames[2].answers[1].question == "q1" && frames[2].answers[1].kind == "moment");

        bool sent = false;
        client.watch_images([&]() -> std::optional<std::vector<uint8_t>> {
            if (sent) return std::nullopt;
            sent = true;
            return std::vector<uint8_t>{0xff, 0xd8, 0xff};
        }, Question::yes_no("Here?"), first);
        OW_CHECK(frames.size() == 4 && frames[3].answers[0].question == "q1");

        // A questions-only config uses the same upload defaults as shorthand.
        client.watch(clip, R"({"questions":[
            {"id":"people","text":"How many people?","type":"count"},
            {"id":"cars","text":"How many cars?","type":"count"}
        ]})", first);
        OW_CHECK(frames.size() == 5 && frames.back().answers.size() == 2);
        const auto& counts = frames.back().answers;
        OW_CHECK(counts[0].question == "people" && counts[0].kind == "count");
        OW_CHECK(counts[1].question == "cars" && counts[1].kind == "count");
    }
    if (const auto* video = std::getenv("RESPAN_WATCH_VIDEO")) {
        for (bool stop_early : {false, true}) {
            uint64_t count = 0;
            client.watch(video, make_scenario_config("normal").dump(), [&](const auto& result) {
                OW_CHECK(result.seq == count && result.t == count / 5.0);
                OW_CHECK(!result.answers.empty());
                ++count;
                return !stop_early;
            });
            OW_CHECK(count == (stop_early ? 1u : 5u));
        }
    }
    auto cfg = make_scenario_config("normal");
    if (std::getenv("RESPAN_RTSP_TEST")) {
        ix::HttpClient http(false);
        auto resp = http.get(mock.url() + "/source/rtsp", http.createRequest());
        OW_CHECK(resp && resp->statusCode == 200);
        for (auto codec : {"h264", "h265", "mjpeg"}) {
            auto camera = resp->body.substr(0, resp->body.rfind('/') + 1) + codec;
            int count = 0;
            client.watch(camera, cfg.dump(), [&](const auto&) { ++count; return true; });
            OW_CHECK(count == 2);
        }
    }
    if (auto video = std::getenv("RESPAN_WATCH_VIDEO")) {
        int count = 0;
        client.watch(video, cfg.dump(), [&](const auto& frame) {
            OW_CHECK(frame.t == count / 5.0);
            ++count;
            return true;
        }, true);
        OW_CHECK(count == 5);
    }
    for (const auto& [source, expected] : std::map<std::string,int>{{"clip.mp4",5},{"photo.jpg",1},
            {"camera.mjpg",2},{"thumbnail.mjpg",2},{"master.m3u8",2},{"init.m3u8",2}}) {
        int count = 0;
        client.watch(mock.url() + "/source/" + source, cfg.dump(), [&](const auto&) {
            ++count;
            return true;
        });
        OW_CHECK(count == expected);
    }
    for (bool fail : {false, true}) {
        size_t sent = 0, received = 0;
        bool failed = false;
        try {
            client.watch_images([&]() -> std::optional<std::vector<uint8_t>> {
                if (sent++ == 32) return std::nullopt;
                return std::vector<uint8_t>{0xff, 0xd8, 0xff};
            }, "Here?", [&](const auto&) {
                ++received;
                if (fail) throw std::logic_error("handler failed");
                return false;
            });
        } catch (const std::logic_error& error) {
            OW_CHECK(std::string(error.what()) == "handler failed");
            failed = true;
        }
        OW_CHECK(received == 1 && failed == fail);
    }
    for (const std::string mode : {"sparse-watch", "silent-watch"}) {
        size_t sent = 0, received = 0;
        client.watch_images([&]() -> std::optional<std::vector<uint8_t>> {
            if (sent == 3) return std::nullopt;
            ++sent;
            return std::vector<uint8_t>{0xff, 0xd8, 0xff};
        }, mode, [&](const auto& row) {
            OW_CHECK(row.client_seq == 2);
            ++received;
            return true;
        });
        OW_CHECK(sent == 3);
        OW_CHECK(received == (mode == "sparse-watch" ? 1u : 0u));
    }
    {
        const std::vector<std::string> signatures = {"\xff\xd8\xff", "\x89PNG\r\n\x1a\n",
            "RIFF0000WEBP", "GIF89a", "BM", std::string("II*\0",4), "0000ftypavif", "0000ftypheic", "0000ftypmif1"};
        size_t sent = 0, received = 0;
        client.watch_images([&]() -> std::optional<std::vector<uint8_t>> {
            if (sent == signatures.size()) return std::nullopt;
            const auto& bytes = signatures[sent++];
            return std::vector<uint8_t>(bytes.begin(), bytes.end());
        }, cfg.dump(), [&](const auto&) { ++received; return true; });
        OW_CHECK(received == signatures.size());
    }
    {
        int count = 0;
        client.watch(mock.url() + "/source/live.ts", cfg.dump(), [&](const auto&) { ++count; return true; });
        OW_CHECK(count > 0);
        cfg["model"] = "mock:delayed";
        auto start = std::chrono::steady_clock::now();
        count = 0;
        client.watch(mock.url() + "/source/stalled.ts", cfg.dump(), [&](const auto&) { ++count; return false; });
        OW_CHECK(count == 1 && std::chrono::steady_clock::now() - start < std::chrono::seconds(6));
        const auto live = mock.url() + "/source/live.m3u8";
        // The windowed peer waits for segment two before acknowledging both.
        for (auto model : {"mock:window", "mock:single"}) {
            cfg["model"] = model;
            uint64_t seq = 0;
            client.watch(live, cfg.dump(), [&](const auto& result) {
                OW_CHECK(result.seq == seq++);
                return true;
            });
            OW_CHECK(seq == 2);
        }
        for (auto model : {"mock:legacy", "mock:bad-window"}) {
            cfg["model"] = model;
            try {
                client.watch(live, cfg.dump(), [](const auto&) { return true; });
                OW_CHECK(false);
            } catch (const respan::span03::SpanError& error) {
                OW_CHECK(error.code() == respan::span03::ErrorCode::Protocol);
            }
        }
    }
    // A numbered drop stands for frame 2: skip it and read on to ended.
    for (auto model : {"mock:dropped", "mock:large-dropped"}) {
        cfg["model"] = model;
        std::vector<uint64_t> seqs;
        client.watch(mock.url() + "/source/clip.mp4", cfg.dump(), [&](const auto& result) {
            seqs.push_back(result.seq);
            return true;
        });
        OW_CHECK((seqs == std::vector<uint64_t>{0, 1, 3, 4}));
    }
    for (auto model : {"mock:large", "mock:truncated", "mock:error"}) {
        cfg["model"] = model;
        int count = 0;
        bool failed = false;
        try {
            client.watch(mock.url() + "/source/clip.mp4", cfg.dump(), [&](const auto& result) {
                OW_CHECK(result.t == count / 5.0);
                ++count;
                return true;
            });
        } catch (const respan::span03::SpanError&) { failed = true; }
        OW_CHECK(failed == (cfg["model"] != "mock:large"));
        OW_CHECK(count == 5);
    }
    auto kf = fixtures::synthetic_vp9_keyframe(640, 480, {1, 2});
    auto delta = fixtures::synthetic_vp9_delta({3, 4});

    try {
        client.create_stream(make_scenario_config("truncated_create").dump());
        OW_CHECK(false);
    } catch (const respan::span03::SpanError& e) {
        OW_CHECK(e.code() == respan::span03::ErrorCode::Transport);
        OW_CHECK(std::string(e.what()).find("marker-secret") == std::string::npos);
    }

    for (const auto* id : {"bad_null", "bad_array", "bad_string", "bad_json"}) {
        try {
            client.get_stream(id);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Transport);
            OW_CHECK(std::string(e.what()).find("marker-") == std::string::npos);
        }
    }

    for (const auto* id : {"", " ", ".", ".."}) {
        for (bool remove : {true, false}) {
            try {
                if (remove) client.delete_stream(id);
                else client.get_stream(id);
                OW_CHECK(false);
            } catch (const respan::span03::SpanError& e) {
                OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
            }
        }
    }

    for (const auto& [scenario, status] : {std::pair{"redirect_delete", 307}, std::pair{"redirect_get", 303}}) {
        auto created = client.create_stream(make_scenario_config(scenario).dump());
        try {
            client.delete_stream(created.id);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.http_status() == status);
        }
        OW_CHECK(mock.inspect(created.id).at("delete_attempts") == 1);
    }

    {
        auto created = client.create_stream(make_scenario_config("stall_delete_body").dump());
        client.delete_stream(created.id);
        OW_CHECK(mock.inspect(created.id).at("delete_attempts") == 1);
    }

    for (bool invalid_base : {false, true}) {
        try {
            if (invalid_base) {
                respan::span03::SpanClient invalid("test", "bad://marker-base");
            } else {
                client.connect(make_scenario_config("invalid_ws_scheme").dump());
            }
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
            OW_CHECK(std::string(e.what()).find("marker-") == std::string::npos);
        }
    }

    for (bool blank_url : {true, false}) {
        auto config = make_scenario_config("malformed_create", {{"blank_url", blank_url}});
        try {
            client.create_stream(config.dump());
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == (blank_url ? respan::span03::ErrorCode::InvalidConfig : respan::span03::ErrorCode::Transport));
            OW_CHECK(!e.retryable());
        }
        OW_CHECK(mock.inspect("str_malformed").at("delete_attempts") == 1);
    }

    try {
        auto stream = client.connect(make_scenario_config("reject_upgrade").dump());
        OW_CHECK(false);
    } catch (const respan::span03::SpanError& e) {
        OW_CHECK(e.http_status() == 401);
        OW_CHECK(!e.retryable());
        OW_CHECK(std::string(e.what()).find("token=") == std::string::npos);
    }

    {
        auto cfg = make_scenario_config("two_boxes");
        cfg["questions"] = nlohmann::json::parse(R"([{"id":"objects","type":{"boxes":{"heatmap":false}},"text":"where?"}])");
        cfg["questions"].push_back({{"id", "people"}, {"type", "count"}, {"text", "how many?"}});
        auto stream = client.connect(cfg.dump(), R"({"objects":{}})");
        stream.send_vp9(kf);
        const auto raw = stream.receive_result(3000);
        OW_CHECK(raw && raw->answers.size() == 2 && raw->answers[1].question == "people");
        OW_CHECK(stream.values().size() == 1);
        try {
            stream.send_image(std::vector<uint8_t>{1});
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
        }
        const auto values = stream.values();
        OW_CHECK(std::get<std::vector<respan::span03::Location>>(values.at("objects")).size() == 2);
        stream.close();
    }
    {
        const auto questions = R"([{"id":"door","text":"open?","type":"yes_no"}])";
        for (const auto* filters : {R"({"door":{"timeout":-1}})", R"({"door":{"throttle":5}})",
                                    R"({"door":{"integer":false}})", R"({"door":{"throtle":5}})",
                                    R"({"door":null})", R"({"door":{"min_conf":0.2,"minConf":0.9}})"}) {
            try {
                respan::span03::FilterEngine invalid(questions, filters);
                OW_CHECK(false);
            } catch (const respan::span03::SpanError& e) {
                OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
            }
        }
        try {
            respan::span03::FilterEngine invalid(R"([{"id":"entry","text":"entered?","type":"moment"}])",
                                            R"({"entry":{"debounce":0}})");
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
        }
        try {
            respan::span03::FilterEngine invalid(R"([{"id":"entry","text":"entered?","type":"moment"}])",
                                            R"({"entry":{"throttle":5,"gate":false}})");
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidConfig);
        }
        respan::span03::FilterEngine engine(questions, R"({"door":{"debounce":0}})");
        OW_CHECK(engine.process_frame(R"({"seq":0,"t":0,"answers":[{"question":"door","value":{"choice":"no"},"confidence":1}]})").empty());
    }

    {
        auto stream = client.connect(make_scenario_config("close_with_pending").dump());
        for (int n = 0; n < 2000 && stream.state() != respan::span03::StreamState::Reconnecting; ++n) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        OW_CHECK(stream.state() == respan::span03::StreamState::Reconnecting);
        stream.send_vp9(kf);
        stream.close();
        OW_CHECK(stream.state() == respan::span03::StreamState::Failed);
        OW_CHECK(stream.last_error()->code() == respan::span03::ErrorCode::Transport);
    }

    for (const std::string scenario : {"credits_with_backlog", "credits_during_replay"}) {
        auto stream = client.connect(make_scenario_config(scenario).dump());
        stream.send_vp9(kf);
        auto packet = delta;
        packet.resize(65536);
        for (int n = 0; n < 64; ++n) {
            try {
                stream.send_vp9(packet);
            } catch (const respan::span03::SpanError& e) {
                OW_CHECK(e.code() == respan::span03::ErrorCode::Closed);
                break;
            }
        }
        if (scenario == "credits_with_backlog") stream.close();
        OW_CHECK(stream.receive_result(5000).value().seq == 0);
        try {
            (void)stream.receive_result(5000);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::OutOfCredits);
        }
        stream.close();
    }

    {
        auto stream = client.connect(make_scenario_config("unacked_reattach").dump());
        stream.send_vp9(kf);
        try {
            (void)stream.receive_result(5000);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Transport);
        }
        stream.close();
    }

    {
        auto stream = client.connect(make_scenario_config("credits_during_drain").dump());
        stream.close();
        auto error = stream.last_error();
        OW_CHECK(error && error->code() == respan::span03::ErrorCode::OutOfCredits);
        for (bool event : {false, true, false}) {
            try {
                if (event) (void)stream.receive_event(0);
                else (void)stream.receive_result(0);
                OW_CHECK(false);
            } catch (const respan::span03::SpanError& e) {
                OW_CHECK(e.code() == respan::span03::ErrorCode::OutOfCredits);
            }
        }
    }

    {
        auto stream = client.connect(make_scenario_config("ack_burst").dump());
        for (uint64_t seq = 0; seq < 100; ++seq) {
            OW_CHECK(stream.send_vp9(seq == 0 ? kf : delta) == seq);
        }
        for (uint64_t seq = 0; seq < 100; ++seq) {
            auto result = stream.receive_result(3000);
            OW_CHECK(result && result->seq == seq);
        }
        stream.close();
        auto messages = mock.inspect(stream.stream_id()).at("client_messages");
        OW_CHECK(messages.size() == 5);
        for (int i = 0; i < 3; ++i) OW_CHECK(messages.at(i).at("seq") == 32 * (i + 1));
        OW_CHECK(messages.at(3).at("seq") == 100);
        OW_CHECK(messages.at(4).at("type") == "end");
    }

    // 1. normal (+ max_fps never drops VP9, concurrent senders, flush on close)
    {
        auto stream = client.connect(make_scenario_config("normal").dump());
        OW_CHECK(stream.state() == respan::span03::StreamState::Open);
        OW_CHECK(!stream.last_error().has_value());
        std::string sid = stream.stream_id();

        for (const auto& input : std::vector<std::pair<const uint8_t*, size_t>>{
                 {nullptr, 0}, {nullptr, 8}, {kf.data(), 0}}) {
            bool invalid = false;
            try {
                (void)stream.send_vp9(input.first, input.second);
            } catch (const respan::span03::SpanError& e) {
                invalid = e.code() == respan::span03::ErrorCode::InvalidVp9;
            }
            OW_CHECK(invalid);
        }

        // Even with max_fps=0.1, send_vp9 must NOT drop encoded VP9 frames.
        stream.set_max_fps(0.1);
        OW_CHECK(stream.send_vp9(kf, 0) == 0);
        bool rejected_duplicate_time = false;
        try {
            (void)stream.send_vp9(delta, 0);
        } catch (const respan::span03::SpanError& e) {
            rejected_duplicate_time = e.code() == respan::span03::ErrorCode::InvalidConfig;
        }
        OW_CHECK(rejected_duplicate_time);
        OW_CHECK(stream.send_vp9(delta) == 1);
        OW_CHECK(stream.send_vp9(delta) == 2);

        // Concurrent senders must never put frames on the wire out of order!
        std::vector<std::thread> senders;
        for (int t = 0; t < 4; ++t) {
            senders.emplace_back([&]() {
                for (int i = 0; i < 10; ++i) {
                    auto s = stream.send_vp9(delta);
                    OW_CHECK(s >= 3 && s < 43);
                }
            });
        }
        for (auto& th : senders) th.join();

        // close() must flush all 43 accepted frames before sending end!
        stream.close();
        OW_CHECK(stream.values().empty());
        OW_CHECK(!stream.receive_event(0).has_value());
        OW_CHECK(stream.state() == respan::span03::StreamState::Closed);
        OW_CHECK(!stream.last_error().has_value());

        json info = mock.inspect(sid);
        OW_CHECK(info.at("deleted").get<bool>() == true);
        OW_CHECK(info.at("vp9_errors").empty());
        OW_CHECK(info.at("out_of_order_seqs").empty());
        OW_CHECK_MSG(
            info.at("received_seqs").size() == 43,
            "expected all 43 frames flushed before end, got " + std::to_string(info.at("received_seqs").size())
        );
        std::cout << "[PASS] mock-server scenario: normal (incl. concurrent senders, flush)\n";
    }

    {
        auto config = make_scenario_config("image_drop_once");
        config["res"] = 854;
        auto stream = client.connect(config.dump());
        for (uint8_t seq : {0, 1}) {
            OW_CHECK(stream.send_image({0xff, 0xd8, seq, 0xff, 0xd9}) == seq);
            auto result = stream.receive_result(3000);
            OW_CHECK(result && result->seq == seq);
        }
        stream.close();
        const auto info = mock.inspect(stream.stream_id());
        OW_CHECK(info.at("deleted") == true);
        OW_CHECK(info.at("attach_count") == 2);
        OW_CHECK(info.at("received_seqs") == json::array({0, 1}));
    }

    {
        // Images written after the gateway's last one are resent from the oldest unanswered.
        auto stream = client.connect(make_scenario_config("image_lost_in_transit").dump());
        OW_CHECK(stream.send_image({0xff, 0xd8, 0, 0xff, 0xd9}) == 0);
        auto first = stream.receive_result(3000);
        OW_CHECK(first && first->client_seq == 0u);
        for (uint8_t index : {1, 2, 3}) {
            OW_CHECK(stream.send_image({0xff, 0xd8, index, 0xff, 0xd9}) == index);
        }
        for (uint64_t index : {1, 2, 3}) {
            auto result = stream.receive_result(3000);
            OW_CHECK(result && result->client_seq == index);
        }
        stream.close();
        const auto info = mock.inspect(stream.stream_id());
        OW_CHECK(info.at("attach_count") == 2);
        OW_CHECK(info.at("received_seqs") == json::array({0, 1, 2, 3}));
        std::cout << "[PASS] mock-server scenario: image_lost_in_transit\n";
    }

    {
        auto stream = client.connect(make_scenario_config("close_4408").dump());
        stream.send_vp9(kf);
        OW_CHECK(stream.receive_result(3000).has_value());
        stream.send_vp9(delta);
        bool timed_out = false;
        try {
            (void)stream.receive_result(5000);
        } catch (const respan::span03::SpanError& err) {
            OW_CHECK(err.ws_close_code() == 4408 && !err.retryable());
            OW_CHECK(std::string(err.what()).find("no ack for 60 s") != std::string::npos);
            timed_out = true;
        }
        OW_CHECK(timed_out);
        OW_CHECK(mock.inspect(stream.stream_id()).at("attach_count") == 1);
        stream.close();
    }

    for (const auto* scenario : {"drop_1011_once", "unknown_close_once"}) {
        auto stream = client.connect(make_scenario_config(scenario).dump());
        std::string sid = stream.stream_id();
        OW_CHECK(stream.send_vp9(kf) == 0);
        auto r0 = stream.receive_result(3000);
        OW_CHECK(r0.has_value() && r0->seq == 0);
        OW_CHECK(r0->answers.size() == 1);
        const auto& answer = r0->answers.front();
        OW_CHECK(answer.question == "door" && answer.kind == "yes_no");
        OW_CHECK(!std::get<bool>(answer.value));
        OW_CHECK(answer.confidence == 0.95);

        OW_CHECK(stream.send_vp9(delta) == 1); // triggers a disconnect
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        OW_CHECK(stream.send_vp9(delta) == 2);
        OW_CHECK(stream.send_vp9(delta) == 3);

        std::vector<uint64_t> seqs;
        for (int i = 0; i < 3; ++i) {
            auto r = stream.receive_result(5000);
            OW_CHECK_MSG(r.has_value(), "missing result after reattach at " + std::to_string(i));
            seqs.push_back(r->seq);
        }
        OW_CHECK((seqs == std::vector<uint64_t>{1, 2, 3}));
        stream.close();

        json info = mock.inspect(sid);
        OW_CHECK(info.at("attach_acks") == json::array({0, 1}));
        OW_CHECK(info.at("vp9_errors").empty());
        OW_CHECK(info.at("out_of_order_seqs").empty());
        std::cout << "[PASS] mock-server scenario: " << scenario << "\n";
    }

    // 3. replay_duplicate_result
    {
        auto stream = client.connect(make_scenario_config("replay_duplicate_result").dump());
        OW_CHECK(stream.send_vp9(kf) == 0);
        auto r0 = stream.receive_result(3000);
        OW_CHECK(r0.has_value() && r0->seq == 0);

        OW_CHECK(stream.send_vp9(delta) == 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        OW_CHECK(stream.send_vp9(delta) == 2);

        // Mock intentionally re-sends result seq=0 on reattach; MUST drop it!
        auto r1 = stream.receive_result(5000);
        auto r2 = stream.receive_result(5000);
        OW_CHECK(r1.has_value() && r1->seq == 1);
        OW_CHECK(r2.has_value() && r2->seq == 2);
        stream.close();
        std::cout << "[PASS] mock-server scenario: replay_duplicate_result (dedup)\n";
    }

    // 4. ack_then_drop_loop (persistent hold deadline)
    {
        auto t0 = std::chrono::steady_clock::now();
        auto stream = client.connect(make_scenario_config("ack_then_drop_loop", {{"hold_seconds", 1}}).dump());
        bool threw = false;
        try {
            (void)stream.receive_result(6000);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Transport);
            OW_CHECK(std::string(e.what()).find("hold_seconds") != std::string::npos);
            threw = true;
        }
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0
        ).count();
        OW_CHECK_MSG(threw, "ack_then_drop_loop must fail after hold_seconds");
        const int count = mock.inspect(stream.stream_id()).at("attach_count").get<int>();
        OW_CHECK_MSG(count >= 2 && count <= 3, "unexpected attach count: " + std::to_string(count));
        OW_CHECK_MSG(elapsed_ms >= 800 && elapsed_ms < 5000, "unexpected hold duration: " + std::to_string(elapsed_ms));
        OW_CHECK(stream.state() == respan::span03::StreamState::Failed);
        OW_CHECK(stream.last_error().has_value());
        stream.close();
        std::cout << "[PASS] mock-server scenario: ack_then_drop_loop (expired in " << elapsed_ms << "ms)\n";
    }

    for (const std::string scenario : {"error_before_ack", "error_on_resume"}) {
        bool failed = false;
        try {
            auto stream = client.connect(make_scenario_config(scenario).dump());
            OW_CHECK(scenario == "error_on_resume");
            stream.send_vp9(kf);
            (void)stream.receive_result(4000);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::OutOfCredits);
            failed = true;
        }
        OW_CHECK(failed);
    }

    // 5. fatal_on_connect_4001
    {
        bool threw_4001 = false;
        try {
            auto stream = client.connect(make_scenario_config("fatal_on_connect_4001").dump());
            (void)stream;
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Unauthorized);
            OW_CHECK(e.ws_close_code() == std::optional<int>(4001));
            threw_4001 = true;
        }
        OW_CHECK_MSG(threw_4001, "connect() must wait for initial ack and throw on 4001");
        std::cout << "[PASS] mock-server scenario: fatal_on_connect_4001\n";
    }

    // 6. clean_close_1000
    {
        auto stream = client.connect(make_scenario_config("clean_close_1000").dump());
        try {
            (void)stream.receive_result(0);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Timeout);
        }
        try {
            (void)stream.receive_event(2);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Timeout);
        }
        OW_CHECK(stream.send_vp9(kf) == 0);
        OW_CHECK(stream.send_vp9(delta) == 1);

        auto r0 = stream.receive_result(3000);
        auto r1 = stream.receive_result(3000);
        OW_CHECK(r0.has_value() && r0->seq == 0);
        OW_CHECK(r1.has_value() && r1->seq == 1);

        // Next receive_result must return nullopt cleanly without hanging.
        auto r2 = stream.receive_result(3000);
        OW_CHECK(!r2.has_value());
        OW_CHECK(stream.state() == respan::span03::StreamState::Closed);
        OW_CHECK(!stream.last_error().has_value());

        // Sending after clean close 1000 MUST fail immediately!
        bool send_failed = false;
        try {
            (void)stream.send_vp9(delta);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Closed);
            send_failed = true;
        }
        OW_CHECK_MSG(send_failed, "send_vp9 must fail after clean_close_1000");
        stream.close();
        std::cout << "[PASS] mock-server scenario: clean_close_1000\n";
    }

    // 7. bad_answer
    {
        auto stream = client.connect(make_scenario_config("bad_answer").dump());
        OW_CHECK(stream.send_vp9(kf) == 0);
        bool threw_proto = false;
        try {
            (void)stream.receive_result(3000);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Protocol);
            threw_proto = true;
        }
        OW_CHECK_MSG(threw_proto, "bad_answer must fail stream with protocol error");
        OW_CHECK(stream.state() == respan::span03::StreamState::Failed);
        OW_CHECK(stream.last_error().has_value());
        OW_CHECK(stream.client_ack() == 0);
        stream.close();
        std::cout << "[PASS] mock-server scenario: bad_answer\n";
    }

    {
        auto stream = client.connect(make_scenario_config("drop_then_failure").dump());
        stream.send_vp9(kf);
        try {
            (void)stream.receive_result(3000);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::OutOfCredits);
        }
        OW_CHECK(stream.client_ack() == 1);
        OW_CHECK(stream.dropped_frames().at("overloaded") == 1);
        stream.close();
    }

    for (const auto* scenario : {"malformed_message", "wrong_answer_kind", "ambiguous_answer", "server_error", "missing_payload", "missing_confidence"}) {
        auto questions = json::array({
            {{"id", "entry"}, {"text", "someone enters"}, {"type", "moment"}},
            {{"id", "door"}, {"text", "is the door open?"}, {"type", "yes_no"}}
        });
        auto stream = client.connect(make_scenario_config(scenario, json::object(), questions).dump());
        OW_CHECK(stream.send_vp9(kf) == 0);
        bool threw_proto = false;
        try {
            (void)stream.receive_result(3000);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Protocol);
            threw_proto = true;
        }
        OW_CHECK_MSG(threw_proto, "invalid result or server error must fail the stream");
        OW_CHECK(stream.state() == respan::span03::StreamState::Failed);
        OW_CHECK(stream.last_error().has_value());
        OW_CHECK(stream.client_ack() == 0);
        try {
            (void)stream.receive_event(0);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Protocol);
        }
        stream.close();
        std::cout << "[PASS] mock-server scenario: " << scenario << "\n";
    }

    // 9. cold_start_429 (retry with backoff)
    {
        auto stream = client.connect(make_scenario_config("cold_start_429", {{"cold_start_key", "cpp_test_1"}}).dump());
        OW_CHECK(stream.state() == respan::span03::StreamState::Open);
        OW_CHECK(stream.send_vp9(kf) == 0);
        auto r0 = stream.receive_result(3000);
        OW_CHECK(r0.has_value() && r0->seq == 0);
        stream.close();
        std::cout << "[PASS] mock-server scenario: cold_start_429\n";
    }

    // 10. permanent_4001_on_reconnect
    {
        auto stream = client.connect(make_scenario_config("permanent_4001_on_reconnect", {{"hold_seconds", 60}}).dump());
        auto t0 = std::chrono::steady_clock::now();
        OW_CHECK(stream.send_vp9(kf) == 0);

        bool threw_4001 = false;
        try {
            (void)stream.receive_result(5000);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Unauthorized);
            OW_CHECK(e.ws_close_code() == std::optional<int>(4001));
            threw_4001 = true;
        }
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0
        ).count();
        OW_CHECK(threw_4001);
        OW_CHECK_MSG(elapsed_ms < 4000, "permanent_4001_on_reconnect took too long: " + std::to_string(elapsed_ms));
        OW_CHECK(stream.state() == respan::span03::StreamState::Failed);
        OW_CHECK(stream.last_error().has_value());
        stream.close();
        std::cout << "[PASS] mock-server scenario: permanent_4001_on_reconnect (failed in " << elapsed_ms << "ms)\n";
    }
}

// ============================================================================
// 5. Localhost Mock Span-03 v2 Server for raw JSON, images and concurrency
// ============================================================================

struct MockV2Options {
    bool image_mode = false;
    std::shared_future<void> resume_gate;
    uint64_t hold_seconds = 60;
    std::optional<std::string> raw_text_after_first_frame;
    std::optional<std::string> extra_text_before_initial_ack;
    std::optional<std::string> extra_text_before_result;
    std::vector<int> post_status_sequence;
    int delete_status = 200;
    bool fail_attach_4001 = false;
};

int pick_free_localhost_port() {
    ix::initNetSystem();
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    OW_CHECK(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    OW_CHECK(::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t len = sizeof(addr);
    OW_CHECK(::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
    int port = static_cast<int>(ntohs(addr.sin_port));
    ::close(fd);
    return port;
}

class MockV2Server {
public:
    explicit MockV2Server(MockV2Options opts = {}) : opts_(std::move(opts)) {
        ix::initNetSystem();
        for (int tries = 0; tries < 10; ++tries) {
            port_ = pick_free_localhost_port();
            server_ = std::make_unique<ix::HttpServer>(port_, "127.0.0.1");
            server_->disablePerMessageDeflate();

            server_->setOnConnectionCallback(
                [this](ix::HttpRequestPtr req, std::shared_ptr<ix::ConnectionState>) {
                    return handle_http(req);
                }
            );

            server_->setOnClientMessageCallback(
                [this](
                    std::shared_ptr<ix::ConnectionState> state,
                    ix::WebSocket& ws,
                    const ix::WebSocketMessagePtr& msg
                ) {
                    handle_ws_msg(state, ws, msg);
                }
            );

            auto res = server_->listen();
            if (res.first) {
                server_->start();
                return;
            }
            server_.reset();
        }
        OW_CHECK_MSG(false, "failed to bind MockV2Server to localhost port");
    }

    ~MockV2Server() { stop(); }

    std::string base_url() const { return "http://127.0.0.1:" + std::to_string(port_); }

    std::vector<std::vector<uint8_t>> received_images(const std::string& stream_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = streams_.find(stream_id);
        if (it == streams_.end()) return {};
        return it->second.received_images;
    }

    int post_count() const { return post_count_.load(); }
    int delete_count() const { return delete_count_.load(); }
    int attach_count() const { return attach_count_.load(); }

    std::vector<std::string> post_idempotency_keys() const {
        std::lock_guard<std::mutex> lk(mu_);
        return post_idempotency_keys_;
    }

    void close_all_ws(uint16_t code, const std::string& reason) {
        if (!server_) return;
        for (const auto& client_ws : server_->getClients()) {
            if (client_ws) {
                client_ws->close(code, reason);
            }
        }
    }

    void stop() {
        if (server_) {
            server_->stop();
            server_.reset();
        }
    }

private:
    struct StreamState {
        json config;
        std::string token;
        uint64_t next_image_seq = 0;
        std::vector<std::vector<uint8_t>> received_images;
    };

    ix::HttpResponsePtr make_json_resp(int status, const std::string& desc, const json& body) {
        ix::WebSocketHttpHeaders headers;
        headers["Content-Type"] = "application/json";
        headers["Connection"] = "close";
        return std::make_shared<ix::HttpResponse>(
            status, desc, ix::HttpErrorCode::Ok, headers, body.dump()
        );
    }

    ix::HttpResponsePtr handle_http(const ix::HttpRequestPtr& req) {
        std::string path = req->uri;
        auto qpos = path.find('?');
        if (qpos != std::string::npos) path = path.substr(0, qpos);

        if (req->method == "POST" && path == "/v1/streams") {
            int idx = post_count_.fetch_add(1);
            std::string idem_key;
            for (const auto& kv : req->headers) {
                std::string lower = kv.first;
                for (char& ch : lower) {
                    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
                if (lower == "idempotency-key") {
                    idem_key = kv.second;
                    break;
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                post_idempotency_keys_.push_back(idem_key);
            }
            if (static_cast<size_t>(idx) < opts_.post_status_sequence.size()) {
                int st = opts_.post_status_sequence[static_cast<size_t>(idx)];
                return make_json_resp(st, "Simulated Error", json{
                    {"error", "server_error"},
                    {"message", "simulated status " + std::to_string(st)},
                });
            }
            json cfg = json::parse(req->body);
            uint64_t n = counter_.fetch_add(1);
            std::string id = "str_inproc_" + std::to_string(n);
            std::string token = "wst_inproc_" + std::to_string(n);
            {
                std::lock_guard<std::mutex> lk(mu_);
                streams_[id] = StreamState{cfg, token, 0, {}};
            }
            return make_json_resp(201, "Created", json{
                {"id", id},
                {"ws_url", "ws://127.0.0.1:" + std::to_string(port_) + "/v1/streams/" + id + "/ws"},
                {"token", token},
                {"hold_seconds", opts_.hold_seconds},
            });
        }
        const std::string prefix = "/v1/streams/";
        if (path.rfind(prefix, 0) == 0 && req->method == "DELETE") {
            delete_count_.fetch_add(1);
            std::lock_guard<std::mutex> lk(mu_);
            streams_.erase(path.substr(prefix.size()));
            if (opts_.delete_status >= 400) {
                return make_json_resp(opts_.delete_status, "Delete Error", json{
                    {"error", "service_unavailable"},
                    {"message", "simulated delete error"},
                });
            }
            return make_json_resp(opts_.delete_status, "OK", json::object());
        }
        return make_json_resp(404, "Not Found", json{{"error", "not_found"}});
    }

    void handle_ws_msg(
        const std::shared_ptr<ix::ConnectionState>& state,
        ix::WebSocket& ws,
        const ix::WebSocketMessagePtr& msg
    ) {
        std::string conn_id = state->getId();
        if (msg->type == ix::WebSocketMessageType::Open) {
            const int prior_attaches = attach_count_.fetch_add(1);
            std::string path = msg->openInfo.uri;
            auto qpos = path.find('?');
            if (qpos != std::string::npos) path = path.substr(0, qpos);
            const std::string pfx = "/v1/streams/";
            const std::string sfx = "/ws";
            std::string sid = path.substr(pfx.size(), path.size() - pfx.size() - sfx.size());
            {
                std::lock_guard<std::mutex> lk(mu_);
                conn_stream_[conn_id] = sid;
            }
            if (opts_.fail_attach_4001) {
                ws.close(4001, "unauthorized");
                return;
            }
            if (prior_attaches && opts_.resume_gate.valid()) {
                if (opts_.resume_gate.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                    ws.close(1011, "test resume gate timed out");
                    return;
                }
            }
            if (opts_.extra_text_before_initial_ack.has_value()) {
                ws.sendText(*opts_.extra_text_before_initial_ack);
            }
            ws.sendText(json{{"type", "ack"}, {"seq", 0}}.dump());
            return;
        }
        if (msg->type == ix::WebSocketMessageType::Close) {
            std::lock_guard<std::mutex> lk(mu_);
            conn_stream_.erase(conn_id);
            return;
        }
        if (msg->type != ix::WebSocketMessageType::Message) return;

        std::string sid;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = conn_stream_.find(conn_id);
            if (it == conn_stream_.end()) return;
            sid = it->second;
        }

        if (msg->binary) {
            if (opts_.raw_text_after_first_frame.has_value()) {
                ws.sendText(*opts_.raw_text_after_first_frame);
                return;
            }
            if (opts_.image_mode) {
                const auto* raw = reinterpret_cast<const uint8_t*>(msg->str.data());
                size_t len = msg->str.size();
                uint64_t seq = 0;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    auto& st = streams_.at(sid);
                    seq = st.next_image_seq++;
                    st.received_images.emplace_back(raw, raw + len);
                }
                ws.sendText(json{
                    {"type", "result"},
                    {"seq", seq},
                    {"answers", json::array({
                        {{"question", "door"}, {"value", {{"yes_no", true}}}, {"confidence", 0.9}}
                    })},
                    {"latency_ms", 5.0},
                }.dump());
                return;
            }
            auto [seq, t_ms, vp9] = fixtures::decode_v2_frame(
                reinterpret_cast<const uint8_t*>(msg->str.data()),
                msg->str.size()
            );
            (void)t_ms;
            (void)vp9;
            if (opts_.extra_text_before_result.has_value()) {
                ws.sendText(*opts_.extra_text_before_result);
            }
            ws.sendText(json{
                {"type", "result"},
                {"seq", seq},
                {"answers", json::array({
                    {{"question", "door"}, {"value", {{"yes_no", true}}}, {"confidence", 0.9}}
                })},
                {"latency_ms", 5.0},
            }.dump());
        } else {
            try {
                json parsed = json::parse(msg->str);
                if (parsed.value("type", "") == "end") {
                    ws.sendText(json{{"type", "ended"}, {"reason", "client_ended"}, {"duration_s", 0.1}}.dump());
                    ws.close(1000, "ended");
                }
            } catch (...) {
            }
        }
    }

    MockV2Options opts_;
    int port_ = 0;
    std::unique_ptr<ix::HttpServer> server_;
    mutable std::mutex mu_;
    std::map<std::string, StreamState> streams_;
    std::map<std::string, std::string> conn_stream_;
    std::vector<std::string> post_idempotency_keys_;
    std::atomic<uint64_t> counter_{1};
    std::atomic<int> post_count_{0};
    std::atomic<int> delete_count_{0};
    std::atomic<int> attach_count_{0};
};

void test_p2_malformed_raw_server_json_never_terminates() {
    const std::vector<std::string> payloads = {
        "[]",
        R"({"type": 5})",
        "not valid json {{{",
    };
    const std::string config = R"({
        "model": "span-03", "res": 640,
        "questions": [{"id": "door", "text": "is the door open?", "type": "yes_no"}]
    })";
    auto kf = fixtures::synthetic_vp9_keyframe(640, 360, {1});

    for (const auto& payload : payloads) {
        MockV2Options opts;
        opts.raw_text_after_first_frame = payload;
        MockV2Server server(opts);
        respan::span03::SpanClient client("test-key", server.base_url());

        auto stream = client.connect(config);
        OW_CHECK(stream.send_vp9(kf) == 0);

        bool threw_proto = false;
        try {
            (void)stream.receive_result(3000);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Protocol);
            threw_proto = true;
        }
        OW_CHECK_MSG(threw_proto, "expected Protocol error for payload: " + payload);
        OW_CHECK(stream.state() == respan::span03::StreamState::Failed);
        OW_CHECK(stream.last_error().has_value());
        stream.close();
        server.stop();
    }
    std::cout << "[PASS] test_p2_malformed_raw_server_json_never_terminates (3 payloads)\n";
}

void test_outbound_capacity_during_reattach(bool images) {
    using namespace respan::span03;
    std::promise<void> resume;
    MockV2Options opts;
    opts.image_mode = images;
    opts.resume_gate = resume.get_future().share();
    MockV2Server server(opts);
    SpanClient client("test-key", server.base_url());
    auto stream = client.connect(make_scenario_config("normal").dump());
    server.close_all_ws(1011, "hold resume ack");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (server.attach_count() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    OW_CHECK(server.attach_count() == 2 && stream.state() == StreamState::Reconnecting);
    const auto key = fixtures::synthetic_vp9_keyframe(640, 480, {1, 2});
    std::vector<std::vector<uint8_t>> expected;
    auto send = [&](size_t i) {
        if (!images) return stream.send_vp9(key);
        std::vector<uint8_t> bytes{0xff, 0xd8, 0xff, static_cast<uint8_t>(i >> 8), static_cast<uint8_t>(i)};
        auto seq = stream.send_image(bytes).value();
        expected.push_back(std::move(bytes));
        return seq;
    };
    for (size_t i = 0; i < MAX_OUTBOUND_QUEUE; ++i) OW_CHECK(send(i) == i);
    try {
        (void)send(MAX_OUTBOUND_QUEUE);
        OW_CHECK(false);
    } catch (const SpanError& e) {
        OW_CHECK(e.code() == ErrorCode::Transport);
    }
    resume.set_value();
    for (size_t i = 0; i < MAX_OUTBOUND_QUEUE; ++i) {
        auto result = stream.receive_result(3000);
        OW_CHECK(result && result->seq == i);
    }
    OW_CHECK(send(MAX_OUTBOUND_QUEUE) == MAX_OUTBOUND_QUEUE);
    const auto last = stream.receive_result(3000);
    OW_CHECK(last && last->seq == MAX_OUTBOUND_QUEUE);
    if (images) OW_CHECK(server.received_images(stream.stream_id()) == expected);
    stream.close();
}

void test_live_send_image_ingress() {
    MockV2Options opts;
    opts.image_mode = true;
    MockV2Server server(opts);

    respan::span03::SpanClient client("test-key", server.base_url());
    const std::string config = R"({
        "model": "span-03", "res": 640,
        "questions": [{"id": "door", "text": "is the door open?", "type": "yes_no"}]
    })";

    auto stream = client.connect(config);
    std::string sid = stream.stream_id();

    std::vector<uint8_t> jpeg0 = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0xFF, 0xD9};
    std::vector<uint8_t> jpeg1 = {0xFF, 0xD8, 0xFF, 0xDB, 0x11, 0x22, 0x33, 0xFF, 0xD9};

    OW_CHECK(stream.send_image(jpeg0) == std::optional<uint64_t>(0));
    OW_CHECK(stream.send_image(jpeg1) == std::optional<uint64_t>(1));

    auto r0 = stream.receive_result(3000);
    auto r1 = stream.receive_result(3000);
    OW_CHECK(r0.has_value() && r0->seq == 0);
    OW_CHECK(r1.has_value() && r1->seq == 1);

    auto imgs = server.received_images(sid);
    OW_CHECK(imgs.size() == 2 && imgs[0] == jpeg0 && imgs[1] == jpeg1);

    stream.close();
    server.stop();
    std::cout << "[PASS] test_live_send_image_ingress\n";
}

void test_cp2_concurrent_close_and_receive_no_race() {
    MockV2Server server;
    respan::span03::SpanClient client("test-key", server.base_url());
    const std::string config = R"({
        "model": "span-03", "res": 640,
        "questions": [{"id": "door", "text": "is the door open?", "type": "yes_no"}]
    })";

    for (int iter = 0; iter < 5; ++iter) {
        auto stream = std::make_unique<respan::span03::LiveStream>(client.connect(config));
        std::atomic<bool> receiver_started{false};
        std::thread receiver([&]() {
            receiver_started.store(true);
            auto r = stream->receive_result(-1); // Wait indefinitely until closed
            OW_CHECK(!r.has_value());
        });
        while (!receiver_started.load()) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

        // Concurrent close() from two threads.
        std::thread closer1([&]() { stream->close(); });
        std::thread closer2([&]() { stream->close(); });
        closer1.join();
        closer2.join();
        receiver.join();
        stream.reset();
    }

    server.stop();
    std::cout << "[PASS] test_cp2_concurrent_close_and_receive_no_race (5 iterations)\n";
}

void test_n3_n12_n15_http_retry_and_delete_semantics() {
    const std::string config = R"({
        "model": "span-03", "res": 640,
        "questions": [{"id": "door", "text": "is the door open?", "type": "yes_no"}]
    })";

    // POST /v1/streams MUST NOT retry 500, 502, or 504, and MUST attach a hex Idempotency-Key.
    for (int non_retryable_status : {500, 502, 504}) {
        MockV2Options opts;
        opts.post_status_sequence = {non_retryable_status};
        MockV2Server server(opts);
        respan::span03::SpanClient client("test-key", server.base_url());

        bool threw = false;
        try {
            (void)client.create_stream(config);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.http_status() == std::optional<int>(non_retryable_status));
            threw = true;
        }
        OW_CHECK_MSG(threw, "expected create_stream to fail on HTTP " + std::to_string(non_retryable_status));
        OW_CHECK_MSG(
            server.post_count() == 1,
            "POST /v1/streams retried HTTP " + std::to_string(non_retryable_status)
        );
        auto keys = server.post_idempotency_keys();
        OW_CHECK(keys.size() == 1 && keys[0].size() == 32);
        for (char c : keys[0]) {
            OW_CHECK((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
        }
        server.stop();
    }

    // POST /v1/streams retries ONLY 429 and 503 with the same Idempotency-Key.
    {
        MockV2Options opts;
        opts.post_status_sequence = {429, 503};
        MockV2Server server(opts);
        respan::span03::SpanClient client("test-key", server.base_url());

        auto created = client.create_stream(config);
        OW_CHECK(!created.id.empty());
        OW_CHECK(server.post_count() == 3);
        auto keys = server.post_idempotency_keys();
        OW_CHECK(keys.size() == 3 && !keys[0].empty());
        OW_CHECK(keys[0] == keys[1] && keys[1] == keys[2]);
        server.stop();
    }

    // DELETE on close() is a single best-effort request with no retry loop.
    {
        MockV2Options opts;
        opts.delete_status = 503;
        MockV2Server server(opts);
        respan::span03::SpanClient client("test-key", server.base_url());

        {
            auto stream = client.connect(config);
            stream.close();
        }
        OW_CHECK_MSG(
            server.delete_count() == 1,
            "expected single best-effort DELETE on close, got " + std::to_string(server.delete_count())
        );
        server.stop();
    }

    // Failed attach sends DELETE at most once (no double DELETE from connect() + ~Impl()).
    {
        MockV2Options opts;
        opts.fail_attach_4001 = true;
        MockV2Server server(opts);
        respan::span03::SpanClient client("test-key", server.base_url());

        bool threw = false;
        try {
            auto stream = client.connect(config);
            (void)stream;
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Unauthorized);
            OW_CHECK(e.ws_close_code() == std::optional<int>(4001));
            threw = true;
        }
        OW_CHECK(threw);
        OW_CHECK_MSG(
            server.delete_count() == 1,
            "expected exactly 1 DELETE on failed attach, got " + std::to_string(server.delete_count())
        );
        server.stop();
    }

    std::cout << "[PASS] test_n3_n12_n15_http_retry_and_delete_semantics\n";
}

void test_n4_idle_stream_survives_second_drop_after_hold_seconds() {
    MockV2Options opts;
    opts.hold_seconds = 1;
    MockV2Server server(opts);
    respan::span03::SpanClient client("test-key", server.base_url());
    const std::string config = R"({
        "model": "span-03", "res": 640,
        "questions": [{"id": "door", "text": "is the door open?", "type": "yes_no"}]
    })";
    auto kf = fixtures::synthetic_vp9_keyframe(640, 480, {1, 2});
    auto delta = fixtures::synthetic_vp9_delta({3, 4});

    auto stream = client.connect(config);
    OW_CHECK(stream.state() == respan::span03::StreamState::Open);
    OW_CHECK(server.attach_count() == 1);

    // First transient drop while idle (no frames sent, server_ack stays 0).
    server.close_all_ws(1011, "first idle drop");
    auto wait_attach_open = [&](int expected_attaches) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < deadline) {
            if (server.attach_count() >= expected_attaches && stream.state() == respan::span03::StreamState::Open) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return false;
    };
    OW_CHECK_MSG(wait_attach_open(2), "idle stream did not recover from first drop");

    // Remain attached and healthy while idle for longer than hold_seconds (1s).
    std::this_thread::sleep_for(std::chrono::milliseconds(1250));
    OW_CHECK(stream.state() == respan::span03::StreamState::Open);

    // Second transient drop after > hold_seconds of healthy idle time MUST get a fresh budget!
    server.close_all_ws(1011, "second idle drop");
    OW_CHECK_MSG(wait_attach_open(3), "idle stream failed on second drop after > hold_seconds");
    OW_CHECK(!stream.last_error().has_value());

    // Stream remains fully functional after second reconnect.
    OW_CHECK(stream.send_vp9(kf) == 0);
    OW_CHECK(stream.send_vp9(delta) == 1);
    auto r0 = stream.receive_result(3000);
    auto r1 = stream.receive_result(3000);
    OW_CHECK(r0.has_value() && r0->seq == 0);
    OW_CHECK(r1.has_value() && r1->seq == 1);

    stream.close();
    server.stop();
    std::cout << "[PASS] test_n4_idle_stream_survives_second_drop_after_hold_seconds\n";
}

void test_dropped_frames_do_not_wrap() {
    MockV2Options opts;
    opts.extra_text_before_result = R"({"type":"dropped","count":18446744073709551615,"reason":"overload"})";
    MockV2Server server(opts);
    respan::span03::SpanClient client("test-key", server.base_url());
    auto stream = client.connect(make_scenario_config("normal").dump());
    auto key = fixtures::synthetic_vp9_keyframe(640, 480, {1});
    for (int i = 0; i < 2; ++i) {
        stream.send_vp9(key);
        OW_CHECK(stream.receive_result(3000).has_value());
    }
    OW_CHECK(stream.dropped_frames().at("overload") == UINT64_MAX);
    stream.close();
}

void test_n7_unknown_server_message_ignored() {
    MockV2Options opts;
    opts.extra_text_before_initial_ack = R"({"type":"stats","phase":"attach","fps":5.0})";
    opts.extra_text_before_result = R"({"type":"stats","fps":5.0,"dropped":0})";
    MockV2Server server(opts);

    respan::span03::SpanClient client("test-key", server.base_url());
    const std::string config = R"({
        "model": "span-03", "res": 640,
        "questions": [{"id": "door", "text": "is the door open?", "type": "yes_no"}]
    })";
    auto kf = fixtures::synthetic_vp9_keyframe(640, 480, {1, 2});
    auto delta = fixtures::synthetic_vp9_delta({3, 4});

    auto stream = client.connect(config);
    OW_CHECK(stream.state() == respan::span03::StreamState::Open);

    OW_CHECK(stream.send_vp9(kf) == 0);
    OW_CHECK(stream.send_vp9(delta) == 1);

    auto r0 = stream.receive_result(3000);
    auto r1 = stream.receive_result(3000);
    OW_CHECK_MSG(r0.has_value() && r0->seq == 0, "stats message broke result 0");
    OW_CHECK_MSG(r1.has_value() && r1->seq == 1, "stats message broke result 1");
    OW_CHECK(stream.state() == respan::span03::StreamState::Open);
    OW_CHECK(!stream.last_error().has_value());

    stream.close();
    server.stop();
    std::cout << "[PASS] test_n7_unknown_server_message_ignored\n";
}

void test_malformed_frame_result_is_rejected() {
    for (const auto* bad_message : {R"({"type":"ended","reason":42})",
                                    R"({"type":"ended","duration_s":"1.5"})",
                                    R"({"type":"dropped","reason":"overload"})",
                                    R"({"type":"dropped","count":-1,"reason":"overload"})",
                                    R"({"type":"dropped","count":1.5,"reason":"overload"})",
                                    R"({"type":"dropped","count":0,"reason":"overload"})",
                                    R"({"type":"dropped","count":1,"reason":false})"}) {
        try {
            (void)respan::span03::detail::parse_message(bad_message);
            OW_CHECK(false);
        } catch (const respan::span03::SpanError& e) {
            OW_CHECK(e.code() == respan::span03::ErrorCode::Protocol);
        }
    }
    auto frame = json::parse(R"({"seq":0,"answers":[{"question":"door","value":{"yes_no":true},"confidence":0.9,"heatmap":[1,1,"AA=="]}]})");
    try {
        (void)respan::span03::detail::parse_result(frame);
        OW_CHECK(false);
    } catch (const respan::span03::SpanError& e) {
        OW_CHECK(e.code() == respan::span03::ErrorCode::Protocol);
    }
    frame["answers"][0]["heatmap"] = {{"w",1},{"h",1},{"cells","AA=="}};
    (void)respan::span03::detail::parse_result(frame);
    respan::span03::FilterEngine engine(
        json::array({{{"id", "door"}, {"text", "is the door open?"}, {"type", "yes_no"}}}).dump()
    );
    for (const json& bad : {json("text"), json{{"answers", json::array()}}, json{{"t", "1"}}}) {
        bool rejected = false;
        try {
            (void)engine.process_frame(bad.dump());
        } catch (const respan::span03::SpanError& e) {
            rejected = e.code() == respan::span03::ErrorCode::InvalidInput;
        }
        OW_CHECK(rejected);
    }
    auto moved = std::move(engine);
    OW_CHECK(engine.events().empty());
    try {
        (void)engine.values();
        OW_CHECK(false);
    } catch (const respan::span03::SpanError& e) {
        OW_CHECK(e.code() == respan::span03::ErrorCode::InvalidInput);
    }
    OW_CHECK(moved.events().empty());
}

} // namespace

void test_image_reattach_url() {
    const auto url = respan::span03::detail::build_ws_attach_url(
        "wss://example.invalid/ws?tag=%2f&ack&to%6Ben=old&tag=x+y&image_base=7&image_elapsed%5fms=50",
        "a+b &", 854, 4, 5, 100);
    OW_CHECK(url == "wss://example.invalid/ws?tag=%2f&tag=x+y&token=a%2Bb%20%26&ack=4&res=854&image_base=5&image_elapsed_ms=100");
    // An image stream names its base even when it is 0; a stream with no image omits it.
    OW_CHECK(respan::span03::detail::build_ws_attach_url("wss://example.invalid/ws", "t", 854, 2, 0u, 9)
             == "wss://example.invalid/ws?token=t&ack=2&res=854&image_base=0&image_elapsed_ms=9");
    OW_CHECK(respan::span03::detail::build_ws_attach_url("wss://example.invalid/ws", "t", 854, 2)
             == "wss://example.invalid/ws?token=t&ack=2&res=854");
}

int main() {
    test_image_reattach_url();
    using respan::span03::round_half_to_even;
    OW_CHECK(round_half_to_even(2.5) == 2.0);
    OW_CHECK(round_half_to_even(-3.5) == -4.0);
    OW_CHECK(round_half_to_even(std::nextafter(2.5, 3.0)) == 3.0);
    OW_CHECK(round_half_to_even(std::nextafter(3.5, 3.0)) == 3.0);
    OW_CHECK(round_half_to_even(0x1p63) == 0x1p63);
    for (double x : {-0.5, -0.3, -0.0}) {
        OW_CHECK(round_half_to_even(x) == 0.0 && !std::signbit(round_half_to_even(x)));
    }
    test_malformed_frame_result_is_rejected();
    std::cout << "Span Pure C++17 SDK Test Suite (v" << respan::span03::version() << ")\n";
    OW_CHECK(!respan::span03::version().empty());
    test_base_url_precedence();
    test_relay_input_window();
    test_vp9_source();
    test_all_protocol_specs_autodiscovered();
    test_all_signal_specs_autodiscovered_via_v2_engine();
    test_filter_engine_and_bounded_events();
    test_large_reconnect_window();
    test_outbound_slot_held_during_write();
    test_delivery_preserves_endings();
    test_delivery_drains_before_failure();
    test_watch_questions();
    test_shared_mock_server_scenarios();
    test_p2_malformed_raw_server_json_never_terminates();
    test_outbound_capacity_during_reattach(false);
    test_outbound_capacity_during_reattach(true);
    test_live_send_image_ingress();
    test_cp2_concurrent_close_and_receive_no_race();
    test_n3_n12_n15_http_retry_and_delete_semantics();
    test_n4_idle_stream_survives_second_drop_after_hold_seconds();
    test_dropped_frames_do_not_wrap();
    test_n7_unknown_server_message_ignored();
    std::cout << "ALL PURE C++17 SDK TESTS PASSED.\n";
    return 0;
}
