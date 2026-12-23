import ai.respan.Respan;
import com.fasterxml.jackson.databind.JsonNode;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
public class Probe {
  static void check(boolean condition) {
    if (!condition)
      throw new AssertionError();
  }
  public static void main(String[] args) throws Exception {
    try (var c = new Respan()) {
      for (int i = 0; i < 4; i++) {
        var rows = new ArrayList<JsonNode>();
        if (i == 3) {
          var body = Map.of("model", "gemini", "contents",
              List.of(Map.of("role", "user", "parts", List.of(Map.of("text", "hello")))));
          check(c.models().generateContent(body).get("ok").asBoolean());
          c.models().generateContentStream(body, rows::add);
        } else {
          var endpoint = List.of(c.chat().completions(), c.responses(), c.messages()).get(i);
          var body = i == 1
              ? Map.of("model", "test", "input", "a")
              : Map.of("model", "test", "messages",
                    List.of(Map.of("role", "user", "content", "hello")), "max_tokens", 8);
          check(endpoint.create(body).get("ok").asBoolean());
          endpoint.stream(body, rows::add);
        }
        check(rows.size() == 2 && rows.get(0).get("text").asText().equals("你好")
            && rows.get(1).get("n").asInt() == 2);
      }
      try {
        c.responses().create(Map.of("model", "reject"));
        throw new AssertionError();
      } catch (Respan.GatewayException e) {
        check(e.status == 429);
      }
      int[] n = {0};
      c.watch(System.getenv("VIDEO"), "Here?", row -> {
        n[0]++;
        return true;
      });
      check(n[0] == 82);
    }
  }
}
