#pragma once
#include <functional>
#include <nlohmann/json.hpp>
#include <respan/span03/client.hpp>
#include <stdexcept>
#include <string>

namespace respan {
using Json = nlohmann::json;
using Handler = std::function<bool(const Json&)>;
class GatewayError : public std::runtime_error {
 public:
  long status;
  std::string body;
  GatewayError(long status, std::string body);
};
class Endpoint {
 public:
  Json create(Json body) const;
  void stream(Json body, const Handler& handler) const;

 private:
  friend class Client;
  std::string key, url;
  Endpoint(std::string key, std::string url);
  Json send(Json body, const Handler& handler) const;
};
class Client {
  std::string key, base;
  span03::SpanClient span;

 public:
  explicit Client(std::string api_key = "", std::string gateway_url = "");
  struct Chat {
    Endpoint completions;
  };
  struct Models {
    Json generate_content(Json body) const {
      return endpoint.create(std::move(body));
    }
    void generate_content_stream(Json body, const Handler& fn) const {
      endpoint.stream(std::move(body), fn);
    }

   private:
    friend class Client;
    explicit Models(Endpoint e) : endpoint(std::move(e)) {}
    Endpoint endpoint;
  };
  const Chat chat;
  const Endpoint messages, responses;
  const Models models;
  template <typename Questions = std::initializer_list<span03::Question>>
  void watch(const std::string& input, const Questions& questions,
             const span03::SpanClient::ResultHandler& callback,
             bool encode_locally = false) const {
    span.watch(input, questions, callback, encode_locally);
  }
  template <typename Questions = std::initializer_list<span03::Question>>
  void watch_images(const span03::SpanClient::ImageSource& next, const Questions& questions,
                    const span03::SpanClient::ResultHandler& callback) const {
    span.watch_images(next, questions, callback);
  }
  const span03::SpanClient& streams() const { return span; }
  span03::LiveStream connect(const std::string& config, const std::string& filters = "") const {
    return span.connect(config, filters);
  }
};
}  // namespace respan
