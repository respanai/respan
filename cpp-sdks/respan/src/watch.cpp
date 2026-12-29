#include "protocol.hpp"
#include "input_window.hpp"
#include "respan/span03/vp9_source.hpp"
#include "transport.hpp"

#include <curl/curl.h>
#include <ixwebsocket/IXWebSocket.h>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <string_view>
#include <mutex>
#include <sstream>
#include <thread>

namespace respan::span03 {
namespace {
using namespace std::chrono_literals;
using Json = nlohmann::json;
using Handler = SpanClient::ResultHandler;
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
constexpr size_t limit = 16 << 20;
constexpr uint64_t max_file = 10000ull * limit;

void require(bool ok, const char* why) {
    if (!ok) throw SpanError(ErrorCode::Protocol, why);
}

bool deliver(const detail::ServerMessage& message, const Handler& handler) {
    if (message.type != "result") return true;
    auto result = detail::parse_result(message.fields).result;
    if (message.fields.contains("video_ms")) {
        const auto& time = message.fields.at("video_ms");
        require(detail::is_finite_number(time) && time >= 0, "invalid video_ms");
        result.t = time.get<double>() / 1000;
    } else result.t = message.fields.value("t", 0.0);
    return handler(result);
}

bool image(std::string_view bytes) {
    const auto begins = [bytes](std::string_view prefix) { return bytes.substr(0, prefix.size()) == prefix; };
    if (begins("\xff\xd8\xff") || begins("\x89PNG\r\n\x1a\n") || begins("GIF87a") || begins("GIF89a") ||
        begins("BM") || begins({"II*\0", 4}) || begins({"MM\0*", 4})) return true;
    if (bytes.size() < 12) return false;
    if (begins("RIFF") && bytes.substr(8,4) == "WEBP") return true;
    if (bytes.substr(4,4) != "ftyp") return false;
    for (auto brand : {"avif","avis","heic","heix","hevc","hevx","mif1","msf1"})
        if (bytes.substr(8,4) == brand) return true;
    return false;
}

// APP and comment sections can contain whole thumbnails, including an EOI marker.
class MjpegReader {
    bool marker = false;
    int length_bytes = 0;
    size_t skip = 0;
    std::vector<uint8_t> frame;
public:
    bool partial() const { return !frame.empty(); }
    template<class Send>
    bool feed(std::string_view chunk, Send send) {
        for (unsigned char b : chunk) {
            if (frame.empty()) {
                if (marker && b == 0xd8) frame = {0xff, 0xd8};
                marker = b == 0xff;
                continue;
            }
            require(frame.size() < limit, "oversized MJPEG frame");
            frame.push_back(b);
            if (length_bytes) {
                skip = (skip << 8) | b;
                if (!--length_bytes) {
                    require(skip >= 2, "invalid JPEG segment length");
                    skip -= 2;
                }
            } else if (skip) {
                --skip;
            } else if (marker && b != 0xff) {
                marker = false;
                if (b == 0xd9) {
                    if (!send(frame)) return false;
                    frame.clear();
                } else if (b > 1 && (b < 0xd0 || b > 0xd8)) {
                    length_bytes = 2;
                }
            } else marker = b == 0xff;
        }
        return true;
    }
};

// Keep callbacks synchronous. Exceptions and early returns must not cross the C ABI.
class Request {
    using Sink = std::function<bool(std::string_view, std::string_view)>;
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl{curl_easy_init(), curl_easy_cleanup};
    Sink sink;
    std::function<bool()> cancelled;
    std::exception_ptr error;
    bool stopped = false;
    std::string body;
    curl_slist* headers = nullptr;
    static int progress(void* ctx, curl_off_t, curl_off_t, curl_off_t, curl_off_t) noexcept {
        auto& req = *static_cast<Request*>(ctx);
        try {
            if (!req.cancelled()) return 0;
            req.stopped = true;
        } catch (...) { req.error = std::current_exception(); }
        return 1;
    }
    static size_t read(char* data, size_t size, size_t n, void* ctx) noexcept {
        auto* file = static_cast<FILE*>(ctx);
        auto bytes = std::fread(data, 1, size * n, file);
        return std::ferror(file) ? CURL_READFUNC_ABORT : bytes;
    }
    static size_t write(char* data, size_t size, size_t n, void* ctx) noexcept {
        auto& req = *static_cast<Request*>(ctx);
        try {
            long status = 0;
            char* type = nullptr;
            curl_easy_getinfo(req.curl.get(), CURLINFO_RESPONSE_CODE, &status);
            curl_easy_getinfo(req.curl.get(), CURLINFO_CONTENT_TYPE, &type);
            if (status / 100 == 2 && req.sink) {
                std::string mime = type ? type : "";
                for (char& c : mime) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (mime.rfind("video/mp2t", 0) == 0) {
                    curl_off_t length = -1;
                    curl_easy_getinfo(req.curl.get(), CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &length);
                    if (length >= 0) mime.clear(); // finite TS files follow the video upload path
                }
                if (!req.sink({data, size * n}, mime)) {
                    req.stopped = true;
                    return 0;
                }
            } else {
                require(req.body.size() + size * n <= limit, "oversized response");
                req.body.append(data, size * n);
            }
            return size * n;
        } catch (...) {
            req.error = std::current_exception();
            return 0;
        }
    }

    void header(const std::string& field) {
        auto* list = curl_slist_append(headers, field.c_str());
        require(list != nullptr, "cannot allocate header");
        headers = list;
    }
public:
    explicit Request(std::function<bool()> cancel = {}) : cancelled(std::move(cancel)) {}
    ~Request() { curl_slist_free_all(headers); }
    std::string run(const std::string& url, const std::string& key = {}, const char* method = "GET",
                    Sink callback = {}, FILE* file = nullptr, uint64_t length = 0, const char* part = nullptr) {
        require(curl && (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0), "invalid HTTP URL");
        require(key.find_first_of("\r\n") == std::string::npos, "invalid API key");
        auto* c = curl.get();
        sink = std::move(callback);
        curl_easy_setopt(c, CURLOPT_URL, url.c_str());
        if (cancelled) {
            curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, &progress);
            curl_easy_setopt(c, CURLOPT_XFERINFODATA, this);
            curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
        }
        curl_easy_setopt(c, CURLOPT_DISALLOW_USERNAME_IN_URL, 1L);
        curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 15L);
        curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 1L);
        curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, 90L);
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, &write);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, this);
        if (!key.empty()) header("Authorization: Bearer " + key);
        if (std::string_view(method) != "GET") {
            header("Content-Type: application/octet-stream");
            header("Expect:");
            curl_easy_setopt(c, CURLOPT_CUSTOMREQUEST, method);
            curl_easy_setopt(c, CURLOPT_POST, 1L);
            curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(length));
            if (file) {
                curl_easy_setopt(c, CURLOPT_READFUNCTION, &read);
                curl_easy_setopt(c, CURLOPT_READDATA, file);
            } else curl_easy_setopt(c, CURLOPT_POSTFIELDS, part ? part : "");
        }
        curl_easy_setopt(c, CURLOPT_HTTPHEADER, headers);
        auto rc = curl_easy_perform(c);
        if (error) std::rethrow_exception(error);
        if (stopped) return {};
        long status = 0;
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &status);
        if (status && status / 100 != 2) throw error_from_http(static_cast<int>(status), body);
        if (rc != CURLE_OK) throw SpanError(ErrorCode::Transport, curl_easy_strerror(rc));
        return body;
    }
};

std::string query(const Json& config) {
    std::string result = "?fps=5&model=" + detail::url_encode_param(config.value("model", DEFAULT_MODEL))
                       + "&res=" + std::to_string(config.value("res", 640));
    for (auto key : {"questions","answers_per_s"}) {
        if (!config.contains(key)) continue;
        auto value = config[key].is_string() ? config[key].get<std::string>() : config[key].dump();
        result += "&" + std::string(key) + "=" + detail::url_encode_param(value);
    }
    return result;
}

class Upload {
    std::string url;
    const std::string& key;
    const Handler& handler;

    Json fetch(const std::string& path) const {
        for (int attempt = 0;; ++attempt) {
            try {
                return Json::parse(Request().run(path, key));
            } catch (const SpanError& e) {
                if (!e.retryable() || attempt == 3) throw;
                std::this_thread::sleep_for(200ms * (1 << attempt));
            }
        }
    }

    void multipart(FILE* file, const std::string& params) {
        auto upload = url + "/uploads";
        auto job = Json::parse(Request().run(upload + params, key, "POST"));
        auto id = job.at("id").get<std::string>();
        require(!id.empty() && id.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-")
                == std::string::npos, "invalid upload id");
        upload += "/" + id;
        std::vector<char> buffer(limit);
        for (size_t part = 1;; ++part) {
            auto n = fread(buffer.data(), 1, limit, file);
            require(!ferror(file), "video read failed");
            if (!n) break;
            auto path = upload + "/parts/" + std::to_string(part);
            for (int attempt = 0;; ++attempt) {
                try {
                    Request().run(path, key, "PUT", {}, nullptr, n, buffer.data());
                    break;
                } catch (const SpanError& e) {
                    if ((!e.retryable() && e.raw_code() != "part_failed") || attempt == 3) throw;
                    std::this_thread::sleep_for(200ms * (1 << attempt));
                }
            }
        }
        Request().run(upload + ":complete", key, "POST");
        auto path = url + "/" + id;
        auto deadline = std::chrono::steady_clock::now() + 24h;
        for (;;) {
            auto state = fetch(path);
            if (state["status"] == "done") break;
            require(state["status"] == "processing" && std::chrono::steady_clock::now() < deadline,
                    "video job failed or expired");
            std::this_thread::sleep_for(1s);
        }
        uint64_t after = 0;
        for (;;) {
            auto page = fetch(path + "/results?after=" + std::to_string(after) + "&limit=500");
            require(page["data"].is_array() && page["has_more"].is_boolean(), "invalid result page");
            for (const auto& row : page["data"])
                if (!deliver(detail::parse_message(row.dump()), handler)) return;
            if (page["has_more"] == false) return;
            require(page["next_after"].is_number_unsigned() && page["next_after"] > after, "invalid result cursor");
            after = page["next_after"];
        }
    }
public:
    Upload(const std::string& base, const std::string& token, const Handler& cb)
        : url(base + "/v1/streams/videos"), key(token), handler(cb) {}

    void run(FILE* file, uint64_t length, const Json& config) {
        auto params = query(config);
        if (length > 500000000) return multipart(file, params);
        std::string line;
        bool done = false;
        bool response_started = false;
        auto consume = [&](std::string_view data, std::string_view) {
            response_started = true;
            for (char c : data) {
                if (c != '\n') {
                    require(line.size() < limit, "oversized video result");
                    line += c;
                } else if (!line.empty()) {
                    if (line.find_first_not_of(" \r\t") != std::string::npos) {
                        auto msg = detail::parse_message(line);
                        if (msg.type == "ended" || !deliver(msg, handler)) {
                            done = true;
                            return false;
                        }
                    }
                    line.clear();
                }
            }
            return true;
        };
        try {
            Request().run(url + params, key, "POST", consume, file, length);
        } catch (const SpanError& e) {
            if (e.http_status() != 413 || response_started) throw;
            rewind(file);
            return multipart(file, params);
        }
        if (!done) consume("\n", {});
        require(done, "video response missing ended");
    }
};

class Relay {
    const SpanClient& client;
    const Handler& handler;
    CreateStreamResponse created;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::string> queue;
    size_t queued_bytes = 0;
    bool closed = false;
    detail::InputWindow window;
    ix::WebSocket socket;
    std::thread receiver;
    std::exception_ptr failure;
    bool stopped = false, ending = false;

    detail::ServerMessage read() {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait_for(lock, 60s, [&]{ return closed || !queue.empty(); });
        require(!queue.empty(), "relay interrupted");
        auto text = std::move(queue.front());
        queue.pop_front();
        queued_bytes -= text.size();
        lock.unlock();
        return detail::parse_message(text);
    }

    // Keep draining while the camera or playlist blocks on the next input.
    void receive() {
        std::exception_ptr error;
        try {
            for (;;) {
                auto message = read();
                if (message.type == "input_ack") {
                    std::lock_guard<std::mutex> lock(mutex);
                    window.acknowledge(message.fields["next"]);
                    ready.notify_all();
                } else if (message.type == "ended") {
                    std::lock_guard<std::mutex> lock(mutex);
                    require(ending, "relay ended early");
                    break;
                } else if (message.type == "result" || message.type == "dropped") {
                    if (!deliver(message, handler)) break;
                    if (message.fields.contains("seq")) {
                        auto seq = message.fields.at("seq").get<uint64_t>();
                        require(socket.sendText(Json{{"type","ack"}, {"seq", seq + 1}}.dump()).success, "ack failed");
                    }
                }
            }
        } catch (...) {
            error = std::current_exception();
        }
        std::lock_guard<std::mutex> lock(mutex);
        stopped = true;
        failure = error;
        ready.notify_all();
    }

    // Bound idle time between ACKs, even when several are needed to free enough bytes.
    template<class Ready>
    bool await_capacity(std::unique_lock<std::mutex>& lock, Ready available) {
        while (!stopped && !available()) {
            const auto pending = window.pending();
            require(ready.wait_for(lock, 60s, [&] {
                return stopped || window.pending() < pending;
            }), "relay input ack timeout");
        }
        if (failure) std::rethrow_exception(failure);
        return !stopped;
    }

    void cleanup() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            closed = true;
            queue.clear();
            ready.notify_all();
        }
        if (receiver.joinable()) receiver.join();
        socket.stop();
        try { client.delete_stream(created.id); } catch (...) {}
    }
public:
    Relay(const SpanClient& owner, const Json& cfg, const Handler& cb, const std::string& encoding)
        : client(owner), handler(cb), created(client.create_stream(cfg.dump())) {
        try {
            auto url = detail::build_ws_attach_url(created.ws_url, created.token, 0) + "&encoding=" + encoding
                + "&fps=5&res=" + std::to_string(cfg.value("res", 640));
            socket.setUrl(url);
            socket.setHandshakeTimeout(15);
            socket.disableAutomaticReconnection();
            socket.disablePerMessageDeflate();
            socket.setPingInterval(20);
            if (url.rfind("wss://",0) == 0) socket.setTLSOptions(detail::default_tls_options());
            socket.setOnMessageCallback([this](const ix::WebSocketMessagePtr& msg) {
                std::lock_guard<std::mutex> lock(mutex);
                if (closed) return;
                if (msg->type == ix::WebSocketMessageType::Message && queue.size() < 256 &&
                    msg->str.size() <= limit && queued_bytes + msg->str.size() <= 2 * limit) {
                    queued_bytes += msg->str.size();
                    queue.push_back(msg->str);
                } else if (msg->type == ix::WebSocketMessageType::Close || msg->type == ix::WebSocketMessageType::Error
                         || msg->type == ix::WebSocketMessageType::Message) closed = true;
                ready.notify_all();
            });
            socket.start();
            auto first = read();
            require(first.type == "ack" && first.fields["seq"] == 0 && first.fields["encoding"] == encoding &&
                    first.fields["input_next"].is_number_unsigned() && first.fields["input_next"] == 0,
                    "gateway refused relay encoding");
            window = detail::InputWindow(first.fields);
            receiver = std::thread(&Relay::receive, this);
        } catch (...) { cleanup(); throw; }
    }
    ~Relay() { cleanup(); }

    bool done() {
        std::lock_guard<std::mutex> lock(mutex);
        if (failure) std::rethrow_exception(failure);
        return stopped;
    }

    bool send(const std::string& payload, uint64_t pts, int flags) {
        require(!payload.empty() && payload.size() <= limit, "invalid segment size");
        std::string packet;
        packet.reserve(17 + payload.size());
        uint64_t seq;
        {
            std::unique_lock<std::mutex> lock(mutex);
            if (!await_capacity(lock, [&] { return window.fits(payload.size()); })) return false;
            seq = window.reserve(payload.size());
        }
        for (uint64_t value : {seq, pts})
            for (int shift = 56; shift >= 0; shift -= 8) packet += static_cast<char>(value >> shift);
        packet += static_cast<char>(flags);
        packet += payload;
        const bool sent = socket.sendBinary(packet).success;
        // A receiver error or a handler returning false takes precedence over
        // the concurrent socket write failing.
        std::unique_lock<std::mutex> lock(mutex);
        if (!sent) ready.wait_for(lock, 100ms, [&] { return stopped; });
        if (failure) std::rethrow_exception(failure);
        if (stopped) return false;
        require(sent, "segment send failed");
        return true;
    }
    void finish() {
        std::unique_lock<std::mutex> lock(mutex);
        if (!await_capacity(lock, [&] { return window.empty(); })) return;
        ending = true;
        lock.unlock();
        const bool sent = socket.sendText(R"({"type":"end"})").success;
        lock.lock();
        if (!sent) ready.wait_for(lock, 100ms, [&] { return stopped; });
        if (failure) std::rethrow_exception(failure);
        if (stopped) return;
        require(sent, "end send failed");
        // read() enforces an idle deadline per message during final drain.
        ready.wait(lock, [&] { return stopped; });
        if (failure) std::rethrow_exception(failure);
    }
};

std::string resolve(const std::string& base, const std::string& path) {
    std::unique_ptr<CURLU, decltype(&curl_url_cleanup)> handle(curl_url(), curl_url_cleanup);
    char* url = nullptr;
    require(handle && !curl_url_set(handle.get(), CURLUPART_URL, base.c_str(), 0)
        && !curl_url_set(handle.get(), CURLUPART_URL, path.c_str(), 0)
        && !curl_url_get(handle.get(), CURLUPART_URL, &url, 0), "invalid HLS URL");
    std::unique_ptr<char, decltype(&curl_free)> owned(url, curl_free);
    return url;
}

void hls(const SpanClient& owner, const Json& cfg, const Handler& handler,
         std::string uri, std::string manifest) {
    std::unique_ptr<Relay> relay;
    auto cancelled = [&] { return relay && relay->done(); };
    auto send_segment = [&](const std::string& url, int flags) {
        auto segment = Request(cancelled).run(url);
        return !cancelled() && relay->send(segment, 0, flags);
    };
    std::string init;
    uint64_t next = 0;
    int depth = 0;
    for (;;) {
        require(manifest.size() <= (1 << 20) && manifest.rfind("#EXTM3U", 0) == 0, "invalid HLS playlist");
        uint64_t seq = 0;
        std::string map;
        bool variant = false, done = false;
        int flags = 0;
        std::istringstream lines(manifest);
        for (std::string line; std::getline(lines, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line.rfind("#EXT-X-STREAM-INF:", 0) == 0) variant = true;
            else if (line == "#EXT-X-ENDLIST") done = true;
            else if (line == "#EXT-X-DISCONTINUITY") flags = 4;
            else if (line.rfind("#EXT-X-MEDIA-SEQUENCE:", 0) == 0) seq = std::stoull(line.substr(22));
            else if (line.rfind("#EXT-X-KEY:", 0) == 0 || line.find("BYTERANGE") != std::string::npos)
                throw SpanError(ErrorCode::InvalidInput, "encrypted or byte-range HLS not supported");
            else if (line.rfind("#EXT-X-MAP:", 0) == 0) {
                auto start = line.find("URI=\"");
                require(start != std::string::npos, "invalid HLS init");
                start += 5;
                auto end = line.find('"', start);
                require(end != std::string::npos, "invalid HLS init");
                map = resolve(uri, line.substr(start, end - start));
            } else if (line.front() != '#') {
                auto part = resolve(uri, line);
                if (variant) {
                    require(++depth <= 4 && !relay, "invalid HLS variant nesting");
                    uri = part;
                    break;
                }
                if (seq >= next) {
                    if (!relay) relay = std::make_unique<Relay>(owner, cfg, handler, map.empty() ? "mpegts" : "fmp4");
                    if (next && seq != next) flags |= 4;
                    // Only apply a map to an unseen segment, even on overlapping playlist refreshes.
                    if (!map.empty() && (map != init || (flags & 4))) {
                        if (!send_segment(map, flags | 2)) return;
                        init = map;
                        flags = 0;
                    }
                    if (!send_segment(part, flags)) return;
                    next = seq + 1;
                }
                ++seq;
                flags = 0;
            }
        }
        if (relay && relay->done()) return;
        if (done) {
            require(relay != nullptr, "empty HLS playlist");
            relay->finish();
            return;
        }
        if (!variant) std::this_thread::sleep_for(1s);
        manifest = Request(cancelled).run(uri);
        if (cancelled()) return;
    }
}

std::string question_or_config(const std::string& value) {
    // Keep JSON (including malformed objects/arrays) on the strict config path.
    const auto first = value.find_first_not_of(" \t\n\r");
    if (first == value.npos || value[first] == '{' || value[first] == '[' ||
        value[first] == '"' || Json::accept(value)) return value;
    return detail::watch_config({Question::yes_no(value)});
}

} // namespace

// Start the reader before writing frames and keep it active while close()
// sends end and drains any final decisions. Only the reader calls the handler.
class LiveStream::WatchFrames {
    LiveStream stream;
    std::atomic<bool> stopped{false};
    std::exception_ptr failure;
    std::thread receiver;
public:
    WatchFrames(LiveStream channel, const Handler& handler)
        : stream(std::move(channel)), receiver([this, &handler] {
            try {
                while (auto result = stream.receive_result(-1)) {
                    if (stopped || !handler(*result)) break;
                }
            } catch (...) {
                failure = std::current_exception();
            }
            stopped = true;
        }) {}

    ~WatchFrames() {
        if (!receiver.joinable()) return;
        stopped = true;
        stream.close();
        receiver.join();
    }

    bool done() const { return stopped; }

    bool send_image(const std::vector<uint8_t>& bytes) {
        if (!stream.await_watch_capacity([this] { return done(); })) return false;
        require(!bytes.empty() && bytes.size() <= limit &&
                image({reinterpret_cast<const char*>(bytes.data()), bytes.size()}), "invalid image");
        require(stream.dropped_frames().empty(), "image dropped");
        require(stream.send_image(bytes).has_value(), "image not accepted");
        return !done();
    }

    bool send_vp9(const std::vector<uint8_t>& bytes, std::optional<uint64_t> pts) {
        if (!stream.await_watch_capacity([this] { return done(); })) return false;
        stream.send_vp9(bytes, pts);
        return !done();
    }

    void finish() {
        stream.close();
        receiver.join();
        if (failure) std::rethrow_exception(failure);
        require(stream.dropped_frames().empty(), "image dropped");
    }
};

void SpanClient::watch_images(const ImageSource& next, const Question& question, const Handler& handler) const {
    watch_images(next, std::vector<Question>{question}, handler);
}

void SpanClient::watch_images(const ImageSource& next, const std::vector<Question>& questions,
                                   const Handler& handler) const {
    watch_images(next, detail::watch_config(questions), handler);
}

void SpanClient::watch_images(const ImageSource& next, const std::string& value, const Handler& handler) const {
    require(next && handler, "missing image supplier or handler");
    auto cfg = question_or_config(value);
    validate_config(cfg);
    auto image = next();
    if (!image) return;
    LiveStream::WatchFrames frames(connect(cfg), handler);
    while (image && frames.send_image(*image)) image = next();
    frames.finish();
}

void SpanClient::watch(const std::string& input, const Question& question,
                            const Handler& handler, bool encode_locally) const {
    watch(input, std::vector<Question>{question}, handler, encode_locally);
}

void SpanClient::watch(const std::string& input, const std::vector<Question>& questions,
                            const Handler& handler, bool encode_locally) const {
    watch(input, detail::watch_config(questions), handler, encode_locally);
}

void SpanClient::watch(const std::string& input, const std::string& value,
                            const Handler& handler, bool encode_locally) const {
    if (!handler) throw SpanError(ErrorCode::InvalidConfig, "missing result handler");
    if (input.empty() || input.find('\0') != std::string::npos)
        throw SpanError(ErrorCode::InvalidInput, "invalid watch source");
    auto config_json = question_or_config(value);
    auto cfg = detail::parse_config(config_json);
    bool live = input.rfind("rtsp://", 0) == 0 || input.rfind("rtsps://", 0) == 0;
    if (encode_locally) {
        Vp9SourceOptions options;
        options.res = cfg.value("res", options.res);
        Vp9Source source(input, options);
        LiveStream::WatchFrames frames(connect(config_json), handler);
        uint64_t pts = 0;
        auto next_send = std::chrono::steady_clock::now();
        while (!frames.done()) {
            auto frame = source.next_frame();
            if (!frame) break;
            if (!live) {
                std::this_thread::sleep_until(next_send);
                next_send = std::chrono::steady_clock::now() + 200ms;
            }
            if (!frames.send_vp9(*frame, live ? std::nullopt : std::optional<uint64_t>{pts})) break;
            pts += 200;
        }
        return frames.finish();
    }
    if (live) {
        auto source = Vp9Source::copy(input);
        if (source.codec() == "MJPG")
            return watch_images([&]{ return source.next_frame(); }, config_json, handler);
        Relay relay(*this, cfg, handler, source.codec() == "H264" ? "h264" : "h265");
        int flags = 1;
        while (auto frame = source.next_frame()) {
            std::string bytes(reinterpret_cast<const char*>(frame->data()), frame->size());
            if (!relay.send(bytes, source.pts(), flags)) return;
            flags = 0;
        }
        return relay.finish();
    }
    static const bool initialized = curl_global_init(CURL_GLOBAL_DEFAULT) == CURLE_OK;
    require(initialized, "curl init failed");
    File file(nullptr, std::fclose);
    uint64_t length = 0;
    if (input.rfind("http://", 0) == 0 || input.rfind("https://", 0) == 0) {
        std::optional<LiveStream::WatchFrames> stream;
        MjpegReader mjpeg;
        bool stopped = false, sent = false;
        std::string manifest, packets;
        std::unique_ptr<Relay> ts;
        auto send_packets = [&](size_t count) {
            require(count % 188 == 0, "truncated MPEG-TS packet");
            for (size_t i = 0; i < count; i += 188) require(packets[i] == 0x47, "invalid MPEG-TS sync byte");
            stopped = !ts->send(packets.substr(0, count), 0, 0);
            packets.erase(0, count);
            return !stopped;
        };
        Request([&] { return (ts && ts->done()) || (stream && stream->done()); }).run(input, {}, "GET", [&](std::string_view data, std::string_view mime) {
            if (mime.find("mpegurl") != std::string::npos || input.substr(0,input.find('?')).find(".m3u8") != std::string::npos) {
                require(manifest.size() + data.size() <= (1 << 20), "oversized HLS playlist");
                manifest.append(data);
            } else if (mime.rfind("video/mp2t", 0) == 0) {
                if (!ts) ts = std::make_unique<Relay>(*this, cfg, handler, "mpegts");
                packets.append(data);
                while (packets.size() >= 188 * 64)
                    if (!send_packets(188 * 64)) return false;
            } else if (mime.find("multipart/x-mixed-replace") != std::string::npos ||
                       mime.find("video/x-motion-jpeg") != std::string::npos) {
                if (!stream) stream.emplace(connect(config_json), handler);
                return mjpeg.feed(data, [&](const auto& frame) {
                    sent = true;
                    stopped = !stream->send_image(frame);
                    return !stopped;
                });
            } else {
                if (!file) file.reset(std::tmpfile());
                length += data.size();
                require(file && length <= max_file && fwrite(data.data(),1,data.size(),file.get()) == data.size(),
                        "cannot spool remote video");
            }
            return true;
        });
        if (ts) {
            if (!stopped && !ts->done() && (packets.empty() || send_packets(packets.size()))) ts->finish();
            return;
        }
        if (stream) {
            require(stopped || stream->done() || (sent && !mjpeg.partial()), "truncated MJPEG");
            return stream->finish();
        }
        if (!manifest.empty()) return hls(*this, cfg, handler, input, manifest);
        require(file && !std::fflush(file.get()), "empty or unreadable HTTP source");
        rewind(file.get());
    } else {
#ifdef _WIN32
        file.reset(_wfopen(std::filesystem::u8path(input).c_str(), L"rb"));
        require(file && !_fseeki64(file.get(), 0, SEEK_END), "cannot open video file");
        length = static_cast<uint64_t>(_ftelli64(file.get()));
#else
        file.reset(std::fopen(input.c_str(), "rb"));
        require(file && !std::fseek(file.get(), 0, SEEK_END), "cannot open video file");
        length = static_cast<uint64_t>(std::ftell(file.get()));
#endif
        rewind(file.get());
    }
    require(length > 0 && length <= max_file, "invalid video size");
    char prefix[12];
    auto n = fread(prefix, 1, sizeof(prefix), file.get());
    rewind(file.get());
    if (image({prefix,n})) {
        require(length <= limit, "oversized image");
        std::vector<uint8_t> bytes(length);
        require(fread(bytes.data(),1,length,file.get()) == length, "image read failed");
        LiveStream::WatchFrames frames(connect(config_json), handler);
        frames.send_image(bytes);
        return frames.finish();
    }
    Upload(base_url_, api_key_, handler).run(file.get(), length, cfg);
}

} // namespace respan::span03
