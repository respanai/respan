#include "respan.hpp"

#include <curl/curl.h>

#include <cstdlib>
#include <exception>
#include <memory>
#include <utility>
namespace respan {
namespace {
std::string setting(std::string value, const char* name,
                    const char* fallback = "") {
  if (value.empty()) {
    if (auto env = std::getenv(name)) value = env;
  }
  return value.empty() ? fallback : value;
}
std::string root(std::string value) {
  value = setting(value, "RESPAN_GATEWAY_URL", "https://gateway.respan.ai");
  while (!value.empty() && value.back() == '/') value.pop_back();
  if (value.empty()) throw std::invalid_argument("invalid gateway URL");
  return value;
}
struct Response {
  CURL* curl;
  const Handler& handler;
  std::string body, data;
  std::exception_ptr error;
  bool stopped = false;
  bool feed(std::string_view bytes) {
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    body.append(bytes);
    if (!handler || status / 100 != 2) return true;
    size_t start = 0, pos;
    while ((pos = body.find('\n', start)) != std::string::npos) {
      auto line = body.substr(start, pos - start);
      start = pos + 1;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.compare(0, 5, "data:") == 0) {
        auto first = line.find_first_not_of(" ", 5);
        if (!data.empty()) data += '\n';
        if (first != std::string::npos) data += line.substr(first);
      } else if (line.empty() && !data.empty()) {
        if (data == "[DONE]" || !handler(Json::parse(data))) {
          stopped = true;
          return false;
        }
        data.clear();
      }
    }
    body.erase(0, start);
    return true;
  }
  static size_t write(char* p, size_t size, size_t count, void* ctx) noexcept {
    auto& self = *static_cast<Response*>(ctx);
    try {
      return self.feed({p, size * count}) ? size * count : 0;
    } catch (...) {
      self.error = std::current_exception();
      return 0;
    }
  }
};
}  // namespace
GatewayError::GatewayError(long code, std::string payload)
    : std::runtime_error("Gateway HTTP " + std::to_string(code)),
      status(code),
      body(std::move(payload)) {}
Endpoint::Endpoint(std::string k, std::string u)
    : key(std::move(k)), url(std::move(u)) {}
Client::Client(std::string k, std::string u)
    : key(setting(k, "RESPAN_API_KEY")),
      base(root(u)),
      span(key, base),
      chat{Endpoint(key, base + "/v1/chat/completions")},
      messages(key, base + "/v1/messages"),
      responses(key, base + "/v1/responses"),
      models(Endpoint(key, base + "/v1beta/models/")) {
  if (key.empty() || key.find_first_of("\r\n") != std::string::npos)
    throw std::invalid_argument("Set RESPAN_API_KEY or pass api_key");
}
Json Endpoint::create(Json body) const { return send(std::move(body), {}); }
void Endpoint::stream(Json body, const Handler& fn) const {
  if (!fn) throw std::invalid_argument("stream requires a callback");
  send(std::move(body), fn);
}
Json Endpoint::send(Json body, const Handler& fn) const {
  std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(),
                                                           curl_easy_cleanup);
  if (!curl) throw std::runtime_error("curl initialization failed");
  auto h = curl.get();
  std::string target = url;
  if (target.back() == '/') {
    auto model = body.at("model").get<std::string>();
    body.erase("model");
    if (model.empty()) throw std::invalid_argument("model is required");
    std::unique_ptr<char, decltype(&curl_free)> encoded(
        curl_easy_escape(h, model.data(), static_cast<int>(model.size())),
        curl_free);
    if (!encoded) throw std::bad_alloc();
    target += encoded.get();
    target += fn ? ":streamGenerateContent?alt=sse" : ":generateContent";
  } else if (fn)
    body["stream"] = true;
  else if (body.value("stream", false))
    throw std::invalid_argument("use stream()");
  auto payload = body.dump();
  std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(
      curl_slist_append(nullptr, "Content-Type: application/json"),
      curl_slist_free_all);
  if (!headers || !curl_slist_append(headers.get(),
                                     ("Authorization: Bearer " + key).c_str()))
    throw std::bad_alloc();
  Response result{h, fn, {}, {}, {}};
  curl_easy_setopt(h, CURLOPT_URL, target.c_str());
  curl_easy_setopt(h, CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(h, CURLOPT_TIMEOUT, 120L);
  curl_easy_setopt(h, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(h, CURLOPT_POSTFIELDS, payload.c_str());
  curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, &Response::write);
  curl_easy_setopt(h, CURLOPT_WRITEDATA, &result);
  auto rc = curl_easy_perform(h);
  if (result.error) std::rethrow_exception(result.error);
  if (result.stopped) return nullptr;
  if (rc != CURLE_OK) throw std::runtime_error(curl_easy_strerror(rc));
  long code = 0;
  curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &code);
  if (code / 100 != 2) throw GatewayError(code, std::move(result.body));
  if (fn) return nullptr;
  return Json::parse(result.body);
}
}  // namespace respan
