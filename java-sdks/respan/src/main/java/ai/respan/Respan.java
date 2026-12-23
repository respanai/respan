package ai.respan;

import ai.respan.span03.FilterEngine;
import ai.respan.span03.Protocol;
import ai.respan.span03.SpanClient;
import ai.respan.span03.SpanStream;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.io.*;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.*;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Map;
import java.util.Objects;
import java.util.function.Predicate;

/** Model-only client. Uses Respan credentials for all native request formats. */
public final class Respan implements AutoCloseable {
  private static final ObjectMapper JSON = new ObjectMapper();
  private final String key;
  private final String base;
  private final SpanClient span;
  private final HttpClient http =
      HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(15)).build();

  public Respan() {
    this(System.getenv("RESPAN_API_KEY"), System.getenv("RESPAN_GATEWAY_URL"));
  }
  public Respan(String apiKey, String gatewayUrl) {
    if (apiKey == null || apiKey.isBlank() || apiKey.contains("\r") || apiKey.contains("\n"))
      throw new IllegalArgumentException("Set RESPAN_API_KEY or pass apiKey");
    key = apiKey;
    base = gatewayUrl == null || gatewayUrl.isBlank() ? "https://gateway.respan.ai"
                                                      : gatewayUrl.replaceAll("/+$", "");
    span = new SpanClient(key, base);
  }
  public void watch(String input, String question, Predicate<Protocol.FrameResult> onResult)
      throws IOException {
    span.watch(input, question, onResult);
  }
  public void watch(String input, Protocol.StreamConfig config,
      Predicate<Protocol.FrameResult> onResult) throws IOException {
    span.watch(input, config, onResult);
  }
  public void watch(String input, Protocol.StreamConfig config, boolean encodeLocally,
                    Predicate<Protocol.FrameResult> onResult) throws IOException {
    span.watch(input, config, encodeLocally, onResult);
  }
  public void watch(Iterable<byte[]> images, Protocol.StreamConfig config,
                    Predicate<Protocol.FrameResult> onResult) throws IOException {
    span.watch(images, config, onResult);
  }
  public SpanClient span03() {
    return span;
  }
  public final class Streams {
    public Protocol.CreateStreamResponse create(Protocol.StreamConfig config) {
      return span.createStream(config);
    }
    public Protocol.StreamStatus get(String id) {
      return span.getStream(id);
    }
    public void delete(String id) {
      span.deleteStream(id);
    }
    public SpanStream connect(Protocol.StreamConfig config) {
      return span.connect(config);
    }
    public SpanStream connect(Protocol.StreamConfig config, Map<String, FilterEngine.FilterOptions> filters) {
      return span.connect(config, filters);
    }
  }
  public Streams streams() {
    return new Streams();
  }
  @Override
  public void close() {
    span.close();
  }

  public static final class GatewayException extends IOException {
    private static final long serialVersionUID = 1L;
    public final int status;
    public final String body;
    GatewayException(int status, String body) {
      super("Gateway HTTP " + status);
      this.status = status;
      this.body = body;
    }
  }

  public final class Chat {
    public Endpoint completions() {
      return new Endpoint("/v1/chat/completions");
    }
  }
  public Chat chat() {
    return new Chat();
  }
  public Endpoint messages() {
    return new Endpoint("/v1/messages");
  }
  public Endpoint responses() {
    return new Endpoint("/v1/responses");
  }
  public Models models() {
    return new Models();
  }
  public final class Models {
    private final Endpoint endpoint = new Endpoint(null);
    public JsonNode generateContent(Object body) throws IOException, InterruptedException {
      return endpoint.create(body);
    }
    public void generateContentStream(Object body, Predicate<JsonNode> fn)
        throws IOException, InterruptedException {
      endpoint.stream(body, fn);
    }
  }
  public final class Endpoint {
    private final String path;
    private Endpoint(String path) {
      this.path = path;
    }
    private InputStream post(Object input, boolean stream)
        throws IOException, InterruptedException {
      ObjectNode body = JSON.valueToTree(Objects.requireNonNull(input));
      String route = path;
      if (route == null) {
        String model = body.path("model").asText("");
        if (model.isBlank())
          throw new IllegalArgumentException("model is required");
        body.remove("model");
        route = "/v1beta/models/"
            + URLEncoder.encode(model, StandardCharsets.UTF_8).replace("+", "%20")
            + (stream ? ":streamGenerateContent?alt=sse" : ":generateContent");
      } else if (stream)
        body.put("stream", true);
      else if (body.path("stream").asBoolean())
        throw new IllegalArgumentException("Use stream() for streaming requests");
      HttpRequest request =
          HttpRequest.newBuilder(URI.create(base + route))
              .timeout(Duration.ofSeconds(120))
              .header("Content-Type", "application/json")
              .header("Authorization", "Bearer " + key)
              .POST(HttpRequest.BodyPublishers.ofByteArray(JSON.writeValueAsBytes(body)))
              .build();
      var response = http.send(request, HttpResponse.BodyHandlers.ofInputStream());
      if (response.statusCode() / 100 != 2) {
        try (var error = response.body()) {
          throw new GatewayException(
              response.statusCode(), new String(error.readNBytes(65536), StandardCharsets.UTF_8));
        }
      }
      return response.body();
    }
    public JsonNode create(Object input) throws IOException, InterruptedException {
      try (var body = post(input, false)) {
        return JSON.readTree(body);
      }
    }
    /** Return false from the callback to cancel a streaming request. */
    public void stream(Object input, Predicate<JsonNode> fn)
        throws IOException, InterruptedException {
      try (var reader = new BufferedReader(
               new InputStreamReader(post(input, true), StandardCharsets.UTF_8))) {
        String line;
        StringBuilder data = new StringBuilder();
        while ((line = reader.readLine()) != null) {
          if (line.startsWith("data:"))
            data.append(line.substring(5).stripLeading()).append('\n');
          if (!line.isEmpty() || data.length() == 0)
            continue;
          String payload = data.toString().strip();
          data.setLength(0);
          if (payload.equals("[DONE]"))
            return;
          if (!payload.isEmpty() && !fn.test(JSON.readTree(payload)))
            return;
        }
      }
    }
  }
}
