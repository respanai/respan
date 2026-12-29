#include "respan/span03/client.hpp"
#include "close_codes.hpp"
#include "send_log.hpp"
#include "delivery_queue.hpp"
#include "reconnect_window.hpp"
#include "respan/span03/vp9.hpp"

#include "protocol.hpp"
#include "filter_core.hpp"
#include "transport.hpp"
#include <ixwebsocket/IXWebSocket.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <variant>

namespace respan::span03 {

using detail::ensure_net_system;
using detail::default_tls_options;

struct LiveStream::Impl {
    enum class WsEventKind {
        Open,
        Text,
        Close,
        Error,
    };

    struct WsEvent {
        uint64_t gen = 0;
        WsEventKind kind = WsEventKind::Error;
        std::string text;
        int close_code = 1000;
        int http_status = 0;
        std::string reason;
    };

    SpanClient client;
    CreateStreamResponse created;
    const int resolution;

    // Serializes close() and ~Impl()
    std::mutex close_mu;
    bool delete_sent = false;

    // shared_mu guards the send log, pacing, stream state and error. engine_mu guards filters.
    mutable std::mutex shared_mu;
    std::map<std::string, uint64_t> dropped_frames;
    SendLog log;
    std::mutex engine_mu;
    std::map<std::string, std::string> question_kinds;
    FilterCore engine;
    std::optional<double> max_fps;
    std::optional<std::chrono::steady_clock::time_point> last_paced;
    StreamState stream_state = StreamState::Connecting;
    std::optional<SpanError> last_err;
    bool closed = false;

    // Protected by loop_mu: WS inbox, outbound frames, shutdown flags
    std::mutex loop_mu;
    std::condition_variable loop_cv;
    std::deque<WsEvent> inbox;
    detail::OutboundQueue outbound;
    bool end_requested = false;
    bool force_stop = false;
    bool worker_done = false;
    std::condition_variable done_cv;

    // Hold shared_mu and loop_mu across sequence assignment and enqueue.
    void require_sendable() const {
        if (stream_state == StreamState::Failed && last_err) {
            throw SpanError(ErrorCode::Closed, "stream failed: " + last_err->message(),
                last_err->http_status(), last_err->ws_close_code(), last_err->raw_code(), false);
        }
        if (closed || worker_done || stream_state == StreamState::Closing ||
            stream_state == StreamState::Closed || stream_state == StreamState::Failed) {
            throw SpanError(ErrorCode::Closed, "stream closed");
        }
    }

    bool pace_ready() const {
        if (!max_fps || !last_paced) return true;
        const auto elapsed = std::chrono::duration<double>(Clock::now() - *last_paced).count();
        return elapsed >= (1.0 / *max_fps) - 1e-6;
    }

    uint64_t notify_queued(uint64_t seq) {
        last_paced = Clock::now();
        loop_cv.notify_all();
        return seq;
    }

    uint64_t submit_vp9(const std::vector<uint8_t>& bytes, std::optional<uint64_t> timestamp) {
        std::scoped_lock lk(shared_mu, loop_mu);
        require_sendable();
        return notify_queued(outbound.push_vp9(log, bytes, timestamp));
    }

    std::optional<uint64_t> submit_image(const uint8_t* data, size_t len) {
        std::scoped_lock lk(shared_mu, loop_mu);
        require_sendable();
        if (!pace_ready()) return std::nullopt;
        return notify_queued(outbound.push_image(log, data, len));
    }

    detail::DeliveryQueue<detail::ReceivedFrame> results{MAX_RESULT_QUEUE};
    detail::DeliveryQueue<StreamEvent> events{MAX_EVENT_QUEUE, [](const StreamEvent& event) {
        return std::holds_alternative<StateEnded>(event);
    }};

    // Owned exclusively by initial attach (before worker starts) and then by worker_thread
    std::unique_ptr<ix::WebSocket> ws;
    uint64_t current_gen = 0;
    std::thread worker_thread;

    Impl(SpanClient c, CreateStreamResponse cr, int res, FilterCore eng)
        : client(std::move(c)),
          created(std::move(cr)),
          resolution(res),
          engine(std::move(eng)) {}

    ~Impl() {
        try {
            close_stream();
        } catch (...) {
        }
    }

    std::unique_ptr<ix::WebSocket> start_ws_socket(const std::string& url, uint64_t gen) {
        auto sock = std::make_unique<ix::WebSocket>();
        sock->setUrl(url);
        sock->disableAutomaticReconnection();
        sock->disablePerMessageDeflate();
        sock->setHandshakeTimeout(WS_CONNECT_TIMEOUT_S);
        sock->setPingInterval(20);
        if (url.rfind("wss://", 0) == 0) {
            sock->setTLSOptions(default_tls_options());
        }
        sock->setOnMessageCallback([this, gen](const ix::WebSocketMessagePtr& msg) {
            if (!msg) {
                return;
            }
            WsEvent ev;
            ev.gen = gen;
            switch (msg->type) {
                case ix::WebSocketMessageType::Open:
                    ev.kind = WsEventKind::Open;
                    break;
                case ix::WebSocketMessageType::Message:
                    if (!msg->binary) {
                        ev.kind = WsEventKind::Text;
                        ev.text = msg->str;
                    } else {
                        return;
                    }
                    break;
                case ix::WebSocketMessageType::Close:
                    ev.kind = WsEventKind::Close;
                    ev.close_code = static_cast<int>(msg->closeInfo.code);
                    ev.reason = msg->closeInfo.reason;
                    break;
                case ix::WebSocketMessageType::Error:
                    ev.kind = WsEventKind::Error;
                    // IXWebSocket reasons can include the attachment URL and its token.
                    ev.http_status = msg->errorInfo.http_status;
                    break;
                default:
                    return;
            }
            {
                std::lock_guard<std::mutex> lk(loop_mu);
                inbox.push_back(std::move(ev));
            }
            loop_cv.notify_all();
        });
        sock->start();
        return sock;
    }

    void set_state(StreamState st) {
        std::lock_guard<std::mutex> slk(shared_mu);
        if (stream_state == StreamState::Failed || stream_state == StreamState::Closed || stream_state == StreamState::Closing) {
            return;
        }
        stream_state = st;
    }

    void mark_terminal(StreamState st, std::optional<SpanError> err = std::nullopt) {
        std::scoped_lock lk(shared_mu, loop_mu);
        if (stream_state != StreamState::Failed) {
            stream_state = st;
        }
        if (err.has_value() && !last_err.has_value()) {
            last_err = *err;
        }
        closed = true;
        outbound.clear();
        log.finish();
    }

    SpanError make_ws_close_error(int code, const std::string& reason) const {
        std::string msg = reason.empty()
            ? ("WebSocket closed with code " + std::to_string(code))
            : ("WebSocket closed with code " + std::to_string(code) + ": " + reason);
        return SpanError(
            error_code_from_ws_close(code),
            msg,
            std::nullopt,
            code,
            close_action_to_string(classify_close_code(code))
        );
    }

    using Clock = std::chrono::steady_clock;

    // Only consume through the ack. Later messages in the same batch stay in
    // the inbox for normal dispatch. Ignore late callbacks from older sockets.
    std::optional<uint64_t> connect_and_await_ack(
        const std::string& url, Clock::time_point deadline, bool resume
    ) {
        if (ws) {
            ws->stop();
            ws.reset();
        }
        {
            std::lock_guard<std::mutex> lock(loop_mu);
            inbox.clear();
        }
        ws = start_ws_socket(url, ++current_gen);
        while (Clock::now() < deadline) {
            std::unique_lock<std::mutex> lock(loop_mu);
            if (!loop_cv.wait_until(lock, deadline, [&] {
                return !inbox.empty() || (resume && (force_stop || end_requested));
            })) break;
            if (resume && (force_stop || end_requested)) return std::nullopt;
            WsEvent ev = std::move(inbox.front());
            inbox.pop_front();
            lock.unlock();

            if (ev.gen != current_gen || ev.kind == WsEventKind::Open) continue;
            if (ev.kind == WsEventKind::Close) {
                throw make_ws_close_error(ev.close_code, ev.reason);
            }
            if (ev.kind == WsEventKind::Error) {
                if (ev.http_status >= 400) throw error_from_http(ev.http_status, "WebSocket upgrade rejected");
                throw SpanError(ErrorCode::Transport, "WebSocket connect failed");
            }
            try {
                auto [type, msg] = detail::parse_message(ev.text);
                if (type == "ack") return msg.at("seq").get<uint64_t>();
                if (type == "ended" && resume) return std::nullopt;
                if (type == "ended" || type == "result") {
                    throw SpanError(ErrorCode::Protocol, "unexpected message before ack: " + type);
                }
            } catch (const nlohmann::json::exception& e) {
                throw SpanError(ErrorCode::Protocol, std::string("invalid attach JSON: ") + e.what());
            }
        }
        throw SpanError(ErrorCode::Transport, "WebSocket timed out waiting for initial server ack");
    }

    void attach_initial() {
        ensure_net_system();
        try {
            const auto url = detail::build_ws_attach_url(created.ws_url, created.token, resolution, 0);
            const auto deadline = Clock::now() + std::chrono::seconds(WS_CONNECT_TIMEOUT_S);
            const auto ack = connect_and_await_ack(url, deadline, false);
            std::lock_guard<std::mutex> lock(shared_mu);
            log.replay.apply_server_ack(ack.value());
            stream_state = StreamState::Open;
        } catch (const SpanError& err) {
            if (ws) ws->stop();
            ws.reset();
            mark_terminal(StreamState::Failed, err);
            throw;
        }
        worker_thread = std::thread([this]() { run_ws_loop(); });
    }

    bool resume(ReconnectWindow& window, bool image_write_failed, uint64_t& ack) {
        const auto deadline = window.deadline();
        while (Clock::now() < deadline) {
            {
                std::unique_lock<std::mutex> lock(loop_mu);
                const auto wake = std::min(Clock::now() + window.next_delay(), deadline);
                if (loop_cv.wait_until(lock, wake, [&] { return end_requested || force_stop; })) {
                    return false;
                }
            }
            if (Clock::now() >= deadline) break;
            uint64_t client_ack;
            std::optional<uint64_t> image_base;
            {
                std::lock_guard<std::mutex> lock(shared_mu);
                client_ack = log.replay.client_ack();
                image_base = log.images.image_base();
            }
            const auto url = detail::build_ws_attach_url(
                created.ws_url, created.token, resolution, client_ack, image_base, log.elapsed_ms());
            try {
                const auto limit = Clock::now() + std::chrono::seconds(WS_CONNECT_TIMEOUT_S);
                const auto result = connect_and_await_ack(url, std::min(limit, deadline), true);
                if (!result) return false;
                ack = *result;
            } catch (const SpanError& err) {
                if (err.ws_close_code() == 1000) {
                    std::lock_guard<std::mutex> lock(shared_mu);
                    if (log.has_pending(image_write_failed))
                        throw SpanError(ErrorCode::Transport, "closed with undelivered frames");
                    return false;
                }
                if (err.retryable()) continue;
                throw;
            }

            return true;
        }
        throw SpanError(ErrorCode::Transport, "failed to reconnect within hold_seconds");
    }

    struct WsSession {
        Impl& owner;
        explicit WsSession(Impl& stream) : owner(stream) {}
        uint64_t last_sent_ack = 0;
        bool image_write_failed = false;
        bool ending = false;
        Clock::time_point end_deadline{};
        bool reconnecting = false;
        ReconnectWindow window{owner.created.hold_seconds};
        Clock::time_point next_ack_at = Clock::now() + std::chrono::seconds(ACK_INTERVAL_S);

        void retry() {
            if (ending) throw SpanError(ErrorCode::Transport, "connection lost during drain");
            {
                std::lock_guard<std::mutex> lock(owner.shared_mu);
                window.begin(owner.log.replay);
            }
            owner.set_state(StreamState::Reconnecting);
            reconnecting = true;
        }

        bool reattach() {
            uint64_t ack = 0;
            if (!owner.resume(window, image_write_failed, ack)) {
                std::scoped_lock lock(owner.shared_mu, owner.loop_mu);
                if (owner.end_requested && owner.log.has_pending(image_write_failed)) {
                    throw SpanError(ErrorCode::Transport, "closed with undelivered frames");
                }
                return false;
            }
            std::vector<BufferedFrame> frames;
            std::vector<std::vector<uint8_t>> images;
            {
                std::lock_guard<std::mutex> lock(owner.shared_mu);
                frames = owner.log.replay.resume(ack);
                images = owner.log.images.unanswered();
            }
            reconnecting = false;
            for (const auto& frame : frames) {
                auto encoded = detail::pack_frame(frame.seq, frame.vp9.data(), frame.vp9.size(), frame.t_ms);
                const std::string bytes(reinterpret_cast<const char*>(encoded.data()), encoded.size());
                if (!owner.ws->sendBinary(bytes).success) return write_failed();
            }
            // From the image_base the attach named: the gateway skips those it received.
            for (const auto& image : images) {
                const std::string bytes(reinterpret_cast<const char*>(image.data()), image.size());
                if (!owner.ws->sendBinary(bytes).success) return write_failed();
            }
            image_write_failed = false;
            window.attached(ack);
            next_ack_at = Clock::now() + std::chrono::seconds(ACK_INTERVAL_S);
            owner.set_state(StreamState::Open);
            return true;
        }

        void wait(std::deque<WsEvent>& local_inbox, size_t& send_budget,
                  bool& trigger_end) {
            bool tx_backpressured = (owner.ws && owner.ws->bufferedAmount() > MAX_WS_TX_BUFFER_BYTES);

            std::unique_lock<std::mutex> lk(owner.loop_mu);
            auto wake_at = ending ? std::min(end_deadline, next_ack_at) : next_ack_at;
            if (tx_backpressured && !owner.outbound.empty()) {
                wake_at = std::min(wake_at, Clock::now() + std::chrono::milliseconds(20));
            }
            owner.loop_cv.wait_until(lk, wake_at, [&]() {
                return owner.force_stop || !owner.inbox.empty() ||
                       (!ending && (owner.end_requested || (!tx_backpressured && !owner.outbound.empty())));
            });
            if (owner.force_stop) {
                throw SpanError(ErrorCode::Transport, "stream drain timed out");
            }
            local_inbox.swap(owner.inbox);
            if (!ending && owner.end_requested) {
                send_budget = owner.outbound.write_budget();
                trigger_end = true;
                ending = true;
                end_deadline = Clock::now() + std::chrono::seconds(END_DRAIN_TIMEOUT_S);
            } else if (!ending && !tx_backpressured) {
                send_budget = owner.outbound.write_budget();
            }
        }

        void deliver(detail::ReceivedFrame frame) {
            auto& result = frame.result;
            for (const auto& answer : result.answers) {
                const auto it = owner.question_kinds.find(answer.question);
                if (it != owner.question_kinds.end() && it->second != answer.kind) {
                    throw SpanError(ErrorCode::Protocol, "unexpected answer kind for question " + answer.question);
                }
            }
            {
                std::lock_guard<std::mutex> lock(owner.shared_mu);
                if (result.seq < owner.log.replay.client_ack()) return;
                if (result.client_seq && !owner.log.images.answered(*result.client_seq)) {
                    // An image resent after a reconnect, answered twice by an older gateway.
                    owner.log.replay.record_result_received(result.seq);
                    window.progress(owner.log.replay.client_ack(), 0);
                    return;
                }
                result.t = owner.log.result_time(result.client_seq.value_or(result.seq));
                frame.fields["t"] = result.t;
                owner.log.replay.record_result_received(result.seq);
                window.progress(owner.log.replay.client_ack(), 0);
            }
            std::vector<StreamEvent> emitted;
            {
                std::lock_guard<std::mutex> lock(owner.engine_mu);
                emitted = owner.engine.process_frame(frame.fields);
            }
            for (auto& ev : emitted) owner.events.push(std::move(ev));
            owner.results.push(std::move(frame));
        }

        void require_delivered() {
            std::lock_guard<std::mutex> lock(owner.shared_mu);
            if (owner.log.has_pending(image_write_failed))
                throw SpanError(ErrorCode::Transport, "closed with undelivered frames");
        }

        bool dispatch(const WsEvent& ev) {
            if (ev.gen != owner.current_gen || ev.kind == WsEventKind::Open) return true;
            if (ev.kind == WsEventKind::Close) {
                if (ev.close_code == 1000) {
                    require_delivered();
                    return false;
                }
                if (!is_retryable_close_code(ev.close_code)) throw owner.make_ws_close_error(ev.close_code, ev.reason);
                if (ending) throw SpanError(ErrorCode::Transport, "WebSocket closed during drain");
                retry();
                return true;
            }
            if (ev.kind == WsEventKind::Error) {
                retry();
                return true;
            }
            auto [type, msg] = detail::parse_message(ev.text);
            if (type == "ack") {
                const auto seq = msg.at("seq").get<uint64_t>();
                std::lock_guard<std::mutex> lock(owner.shared_mu);
                owner.log.replay.apply_server_ack(seq);
                window.progress(0, seq);
            } else if (type == "dropped") {
                std::lock_guard<std::mutex> lock(owner.shared_mu);
                if (msg.contains("seq")) {
                    auto& replay = owner.log.replay;
                    const auto seq = msg.at("seq").get<uint64_t>();
                    if (seq < replay.client_ack()) return true;
                    replay.record_result_received(seq);
                    window.progress(replay.client_ack(), 0);
                }
                auto& total = owner.dropped_frames[msg.at("reason").get<std::string>()];
                total += std::min(msg.at("count").get<uint64_t>(), UINT64_MAX - total);
            } else if (type == "result") {
                deliver(detail::parse_result(std::move(msg)));
            } else if (type == "ended") {
                return false;
            }
            return true;
        }

        // IXWebSocket may report a failed send just before the close callback.
        // Dispatch pending results and the peer's close before replacing the socket.
        bool write_failed() {
            auto deadline = Clock::now() + std::chrono::milliseconds(100);
            if (ending) deadline = std::min(deadline, end_deadline);
            do {
                std::deque<WsEvent> pending;
                {
                    std::unique_lock<std::mutex> lock(owner.loop_mu);
                    owner.loop_cv.wait_until(lock, deadline, [&] { return owner.force_stop || !owner.inbox.empty(); });
                    if (owner.inbox.empty()) break;
                    pending.swap(owner.inbox);
                }
                for (const auto& event : pending) {
                    if (!dispatch(event)) {
                        require_delivered();
                        return false;
                    }
                    if (reconnecting) return true;
                }
            } while (Clock::now() < deadline);
            retry();
            return true;
        }

        bool write_frame(detail::OutboundQueue::Frame&& cmd) {
            auto* frame = std::get_if<BufferedFrame>(&cmd);
            std::vector<uint8_t> payload;
            if (frame) {
                payload = detail::pack_frame(frame->seq, frame->vp9.data(), frame->vp9.size(), frame->t_ms);
                std::lock_guard<std::mutex> lock(owner.shared_mu);
                owner.log.replay.retain(std::move(*frame));
            } else {
                payload = std::get<std::vector<uint8_t>>(std::move(cmd));
                std::lock_guard<std::mutex> lock(owner.shared_mu);
                owner.log.images.record_sent(payload);
            }
            std::string data(reinterpret_cast<const char*>(payload.data()), payload.size());
            const bool sent = owner.ws->sendBinary(data).success;
            if (!sent) image_write_failed = !frame;
            return sent;
        }

        bool flush(size_t budget) {
            for (size_t i = 0; i < budget && !reconnecting; ++i) {
                if (!ending && owner.ws->bufferedAmount() > MAX_WS_TX_BUFFER_BYTES) break;
                std::unique_lock<std::mutex> lock(owner.loop_mu);
                if (owner.force_stop) throw SpanError(ErrorCode::Transport, "stream drain timed out");
                const bool sent = owner.outbound.write_one(std::move(lock),
                    [this](auto&& cmd) { return write_frame(std::move(cmd)); });
                owner.loop_cv.notify_all();
                if (!sent && !write_failed()) return false;
            }
            return true;
        }

        bool acknowledge(bool force) {
            if (!owner.ws) return true;
            const auto now = Clock::now();
            const bool tick = now >= next_ack_at;
            if (tick) next_ack_at = now + std::chrono::seconds(ACK_INTERVAL_S);
            uint64_t seq;
            {
                std::lock_guard<std::mutex> lock(owner.shared_mu);
                seq = owner.log.replay.client_ack();
            }
            if (seq <= last_sent_ack || (!force && !tick && seq - last_sent_ack < ACK_EVERY_RESULTS)) return true;
            const auto text = nlohmann::json{{"type", "ack"}, {"seq", seq}}.dump();
            if (!owner.ws->sendText(text).success) return false;
            last_sent_ack = seq;
            return true;
        }

        void run() {
            for (;;) {
                if (reconnecting && !reattach()) return;
                if (reconnecting) continue;
                std::deque<WsEvent> incoming;
                size_t send_budget = 0;
                bool trigger_end = false;
                wait(incoming, send_budget, trigger_end);
                bool ack_failed = false;
                for (const auto& ev : incoming) {
                    if (!dispatch(ev)) return;
                    if (reconnecting) break;
                    // Drain this batch before handling a failed ACK. A peer close
                    // already in the inbox may explain the failed write.
                    if (!ack_failed && !acknowledge(false)) ack_failed = true;
                }
                if (reconnecting) continue;
                if (ack_failed) {
                    if (!write_failed()) return;
                    continue;
                }
                if (!flush(send_budget)) return;
                if (reconnecting) continue;
                if (!acknowledge(trigger_end)) {
                    if (!write_failed()) return;
                    continue;
                }
                if (trigger_end && !owner.ws->sendText(R"({"type":"end"})").success) {
                    write_failed();
                    return;
                }
                if (ending && Clock::now() >= end_deadline)
                    throw SpanError(ErrorCode::Transport, "stream drain timed out");
            }
        }
    };

    void run_ws_loop() {
        try {
            WsSession(*this).run();
            mark_terminal(StreamState::Closed);
        } catch (const SpanError& err) {
            mark_terminal(StreamState::Failed, err);
        } catch (const std::exception& e) {
            SpanError err(ErrorCode::Protocol, std::string("malformed server message: ") + e.what(),
                               std::nullopt, std::nullopt, "protocol_error", false);
            mark_terminal(StreamState::Failed, err);
        }
        if (ws) {
            ws->stop();
            ws.reset();
        }

        std::optional<SpanError> failure;
        {
            std::lock_guard lock(shared_mu);
            failure = last_err;
        }
        std::vector<StreamEvent> final_events;
        {
            std::lock_guard lock(engine_mu);
            final_events = engine.finish("stream_ended");
        }
        events.close(failure, std::move(final_events));
        results.close(failure);
        {
            std::lock_guard lock(loop_mu);
            inbox.clear();
            worker_done = true;
        }
        loop_cv.notify_all();
        done_cv.notify_all();
    }

    void close_stream() {
        // Serialize concurrent close() and ~Impl() calls so worker_thread is always joined safely.
        std::lock_guard<std::mutex> close_lk(close_mu);

        bool already_deleted = false;
        {
            std::scoped_lock lk(shared_mu, loop_mu);
            if (closed && !worker_thread.joinable() && worker_done) {
                already_deleted = true;
            } else {
                if (stream_state != StreamState::Failed && stream_state != StreamState::Closed) {
                    stream_state = StreamState::Closing;
                }
                closed = true;
                end_requested = true;
            }
        }
        if (already_deleted) {
            return;
        }
        loop_cv.notify_all();

        if (worker_thread.joinable()) {
            {
                std::unique_lock<std::mutex> lk(loop_mu);
                bool finished = done_cv.wait_for(
                    lk,
                    std::chrono::seconds(END_DRAIN_TIMEOUT_S + 1),
                    [&]() { return worker_done; }
                );
                if (!finished) {
                    force_stop = true;
                    loop_cv.notify_all();
                }
            }
            worker_thread.join();
        } else {
            // Worker was never started; stop any open socket and ensure waiters wake up cleanly.
            if (ws) {
                ws->stop();
                ws.reset();
            }
            {
                std::lock_guard<std::mutex> lk(loop_mu);
                worker_done = true;
            }
            results.close();
            events.close();
        }

        if (!delete_sent) {
            delete_sent = true;
            try {
                // Single best-effort DELETE with short timeout (<= 5s, no retry loop).
                client.delete_stream_with_timeout(created.id, END_DRAIN_TIMEOUT_S, false);
            } catch (...) {
                // Best-effort cleanup on close.
            }
        }
    }
};

// ============================================================================
// LiveStream public methods
// ============================================================================

LiveStream::LiveStream(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LiveStream::LiveStream(LiveStream&& other) noexcept = default;
LiveStream& LiveStream::operator=(LiveStream&& other) noexcept = default;
LiveStream::~LiveStream() = default;

LiveStream::Impl& LiveStream::require_impl() const {
    if (!impl_) throw SpanError(ErrorCode::Closed, "stream is closed");
    return *impl_;
}

// Watch has a single producer. Bound its read-ahead by socket writes,
// independent of whether the model produces any decisions.
bool LiveStream::await_watch_capacity(const std::function<bool()>& stopped) {
    auto& impl = require_impl();
    std::unique_lock lock(impl.loop_mu);
    while (!impl.worker_done && !stopped() && impl.outbound.write_budget() >= 8)
        impl.loop_cv.wait_for(lock, std::chrono::milliseconds(100));
    return !impl.worker_done && !stopped();
}

std::string LiveStream::stream_id() const {
    return require_impl().created.id;
}

void LiveStream::set_max_fps(std::optional<double> max_fps) {
    auto& impl = require_impl();
    if (max_fps.has_value() && (!std::isfinite(*max_fps) || *max_fps <= 0.0)) {
        throw SpanError(
            ErrorCode::InvalidConfig,
            "max_fps must be finite and > 0"
        );
    }
    std::lock_guard<std::mutex> lk(impl.shared_mu);
    impl.max_fps = max_fps;
}

bool LiveStream::should_send() const {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->shared_mu);
    return impl_->pace_ready();
}

uint64_t LiveStream::send_vp9(const uint8_t* data, size_t len, std::optional<uint64_t> timestamp) {
    auto& impl = require_impl();
    if (!data || len == 0) {
        throw SpanError(ErrorCode::InvalidVp9, "VP9 payload must not be empty");
    }
    return impl.submit_vp9(std::vector<uint8_t>(data, data + len), timestamp);
}

uint64_t LiveStream::send_vp9(const std::vector<uint8_t>& bytes, std::optional<uint64_t> timestamp) {
    return require_impl().submit_vp9(bytes, timestamp);
}

std::optional<uint64_t> LiveStream::send_image(const uint8_t* data, size_t len) {
    auto& impl = require_impl();
    if (!data || len == 0) {
        throw SpanError(ErrorCode::InvalidConfig, "image payload must not be empty");
    }
    return impl.submit_image(data, len);
}

std::optional<uint64_t> LiveStream::send_image(const std::vector<uint8_t>& bytes) {
    return send_image(bytes.data(), bytes.size());
}

std::optional<FrameResult> LiveStream::receive_result(int64_t timeout_ms) {
    if (!impl_) return std::nullopt;
    auto raw = impl_->results.receive(timeout_ms);
    if (!raw) return std::nullopt;
    return std::move(raw->result);
}

std::optional<std::string> LiveStream::receive_result_json(int64_t timeout_ms) {
    if (!impl_) return std::nullopt;
    auto res = impl_->results.receive(timeout_ms);
    if (!res.has_value()) {
        return std::nullopt;
    }
    return res->fields.dump();
}

std::optional<StreamEvent> LiveStream::receive_event(int64_t timeout_ms) {
    if (!impl_) return std::nullopt;
    return impl_->events.receive(timeout_ms);
}

std::optional<std::string> LiveStream::receive_event_json(int64_t timeout_ms) {
    auto ev = receive_event(timeout_ms);
    if (!ev.has_value()) {
        return std::nullopt;
    }
    return event_to_json(*ev);
}

Values LiveStream::values() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    return impl_->engine.values();
}

std::string LiveStream::values_json() const {
    if (!impl_) return "{}";
    std::lock_guard<std::mutex> lock(impl_->engine_mu);
    return impl_->engine.values_json();
}

std::string LiveStream::events_json() const {
    if (!impl_) return "[]";
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    return impl_->engine.events_json();
}

std::string LiveStream::timeline_text() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    return impl_->engine.timeline_text();
}

uint64_t LiveStream::server_ack() const {
    if (!impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->shared_mu);
    return impl_->log.replay.server_ack();
}

std::map<std::string, uint64_t> LiveStream::dropped_frames() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->shared_mu);
    return impl_->dropped_frames;
}

uint64_t LiveStream::client_ack() const {
    if (!impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->shared_mu);
    return impl_->log.replay.client_ack();
}

StreamState LiveStream::state() const {
    if (!impl_) return StreamState::Closed;
    std::lock_guard<std::mutex> lk(impl_->shared_mu);
    return impl_->stream_state;
}

std::optional<SpanError> LiveStream::last_error() const {
    if (!impl_) return std::nullopt;
    std::lock_guard<std::mutex> lk(impl_->shared_mu);
    return impl_->last_err;
}

void LiveStream::close() {
    if (impl_) {
        impl_->close_stream();
    }
}

LiveStream SpanClient::connect(
    const std::string& config_json,
    const std::string& filters_json
) const {
    auto cfg = detail::parse_config(config_json);
    nlohmann::json flt = nlohmann::json::object();
    if (!filters_json.empty()) {
        try {
            flt = nlohmann::json::parse(filters_json);
        } catch (const std::exception& e) {
            throw SpanError(
                ErrorCode::InvalidConfig,
                std::string("invalid filters JSON: ") + e.what()
            );
        }
    }
    auto configured = nlohmann::json::array();
    std::map<std::string, std::string> kinds;
    for (const auto& q : cfg.at("questions")) {
        const auto id = q.at("id").get<std::string>();
        const auto& kind = q.at("type");
        kinds.emplace(id, kind.is_string() ? kind.get<std::string>() : kind.begin().key());
        if (flt.contains(id)) configured.push_back(q);
    }
    FilterCore engine(configured, flt);
    auto created = post_stream(cfg.dump());
    auto impl = std::make_unique<LiveStream::Impl>(*this, created, cfg.value("res", 640), std::move(engine));
    impl->question_kinds = std::move(kinds);
    impl->attach_initial();
    return LiveStream(std::move(impl));
}

} // namespace respan::span03
