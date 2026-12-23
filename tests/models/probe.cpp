#include <cstdlib>

#include "respan.hpp"
using respan::Json;
void check(bool ok) {
  if (!ok) throw std::runtime_error("unexpected gateway response");
}
int main() {
  respan::Client c;
  Json rows;
  auto handler = [&](const Json& row) {
    rows.push_back(row);
    return true;
  };
  for (auto e : {&c.chat.completions, &c.responses, &c.messages}) {
    Json body = {{"model", "test"}};
    if (e == &c.responses)
      body["input"] = "a";
    else {
      body["messages"] = Json::parse(R"([{"role":"user","content":"hello"}])");
      body["max_tokens"] = 8;
    }
    check(e->create(body).at("ok").get<bool>());
    rows = Json::array();
    e->stream(body, handler);
    check(rows.size() == 2 && rows[0]["text"] == "你好" && rows[1]["n"] == 2);
  }
  Json body = {
      {"model", "gemini"},
      {"contents",
       Json::parse(R"([{"role":"user","parts":[{"text":"hello"}]}])")}};
  check(c.models.generate_content(body).at("ok").get<bool>());
  rows = Json::array();
  c.models.generate_content_stream(body, handler);
  check(rows.size() == 2 && rows[0]["text"] == "你好" && rows[1]["n"] == 2);
  try {
    c.responses.create({{"model", "reject"}});
    check(false);
  } catch (const respan::GatewayError& e) {
    check(e.status == 429);
  }
  int count = 0;
  c.watch(std::getenv("VIDEO"), "Here?", [&](const auto&) {
    ++count;
    return true;
  });
  check(count == 82);
}
