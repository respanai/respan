package ai.respan.span03;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpHeaders;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Predicate;
import java.util.function.Supplier;

/**
 * Pure-Java 17 HTTP and WebSocket client for the Span Span-03 v2 API ({@code /v1/streams}).
 *
 * <p>Uses only {@link java.net.http.HttpClient} and {@link java.net.http.WebSocket} with zero
 * external runtime dependencies and zero native libraries.
 */
public final class SpanClient implements AutoCloseable {
    static final Duration WS_CONNECT_TIMEOUT = Duration.ofSeconds(15);
    public static final Duration HTTP_REQUEST_TIMEOUT = Duration.ofSeconds(30);
    public static final Duration CLOSE_DELETE_TIMEOUT = Duration.ofSeconds(5);
    private static final int MAX_HTTP_ATTEMPTS = 4;
    private static final long INITIAL_RETRY_BACKOFF_MS = 200L;
    private static final long MAX_RETRY_AFTER_MS = 5_000L;

    private final String apiKey;
    private final String baseUrl;
    private final HttpClient http;

    public SpanClient(String apiKey) {
        this(apiKey, null);
    }

    /** A blank or omitted base URL uses RESPAN_GATEWAY_URL, then the public gateway. */
    public SpanClient(String apiKey, String baseUrl) {
        String rawBase = baseUrl;
        if (rawBase == null || rawBase.isBlank()) {
            rawBase = System.getenv("RESPAN_GATEWAY_URL");
        }
        rawBase = (rawBase == null || rawBase.isBlank()) ? Protocol.DEFAULT_BASE_URL : rawBase.strip();
        while (rawBase.endsWith("/")) {
            rawBase = rawBase.substring(0, rawBase.length() - 1);
        }
        if (!rawBase.startsWith("http://") && !rawBase.startsWith("https://")) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                    "baseUrl must start with http:// or https://");
        }
        this.apiKey = apiKey != null ? apiKey : "";
        this.baseUrl = rawBase;
        this.http = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(WS_CONNECT_TIMEOUT)
                .build();
    }

    public String baseUrl() {
        return baseUrl;
    }

    /**
     * {@code POST /v1/streams} — create a v2 stream and obtain its WebSocket URL and token.
     */
    public Protocol.CreateStreamResponse createStream(Protocol.StreamConfig config) {
        if (config == null) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "config must not be null");
        }
        config.validate();
        String bodyJson = config.toJson();

        String idempotencyKey = UUID.randomUUID().toString();
        HttpRequest.Builder req = request("/v1/streams", HTTP_REQUEST_TIMEOUT)
                .header("Content-Type", "application/json")
                .header("Idempotency-Key", idempotencyKey)
                .POST(HttpRequest.BodyPublishers.ofString(bodyJson, StandardCharsets.UTF_8));

        var fields = Json.parseObject(sendWithRetry(req.build()));
        try {
            return Protocol.CreateStreamResponse.fromMap(fields);
        } catch (SpanException error) {
            deleteStreamBestEffort(Json.asString(fields.get("id")));
            throw error;
        }
    }

    /**
     * {@code GET /v1/streams/{id}} — inspect stream status, last seq in/out, and delay.
     */
    public Protocol.StreamStatus getStream(String streamId) {
        HttpRequest.Builder req = request(streamPath(streamId), HTTP_REQUEST_TIMEOUT)
                .GET();

        return Protocol.StreamStatus.fromJson(sendWithRetry(req.build()));
    }

    /**
     * {@code DELETE /v1/streams/{id}} — end the stream (404 is treated as already ended).
     */
    public void deleteStream(String streamId) {
        HttpRequest.Builder req = request(streamPath(streamId), HTTP_REQUEST_TIMEOUT)
                .DELETE();

        sendWithRetry(req.build());
    }

    /**
     * Single best-effort {@code DELETE /v1/streams/{id}} with a short timeout and no retry loop,
     * used during {@link SpanStream#close()} and attach-failure cleanup.
     */
    void deleteStreamBestEffort(String streamId) {
        if (!Protocol.CreateStreamResponse.validId(streamId)) return;
        // An interrupted handshake must still get its bounded DELETE attempt.
        boolean interrupted = Thread.interrupted();
        try {
            HttpRequest.Builder req = request(streamPath(streamId), CLOSE_DELETE_TIMEOUT)
                    .DELETE();
            // Only the response headers matter. A stalled body must not delay teardown.
            http.send(req.build(), HttpResponse.BodyHandlers.ofInputStream()).body().close();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (IOException | RuntimeException ignored) {
            // Cleanup must preserve the original create or attach failure.
        } finally {
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    /** Ask one yes/no question with ID q1. Return false to stop early. */
    public void watch(String input, String text,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(input, Protocol.Question.yesNo(text), onResult);
    }

    public void watch(String input, Protocol.Question question,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(input, Protocol.StreamConfig.of(question), onResult);
    }

    public void watch(String input, List<Protocol.Question> questions,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(input, Protocol.StreamConfig.of(questions), onResult);
    }

    /** Forward a file, HTTP(S) source or camera. Return false to stop early. */
    public void watch(String input, Protocol.StreamConfig config,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(input, config, false, onResult);
    }

    public void watch(String input, String text, boolean encodeLocally,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(input, Protocol.Question.yesNo(text), encodeLocally, onResult);
    }

    public void watch(String input, Protocol.Question question, boolean encodeLocally,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(input, Protocol.StreamConfig.of(question), encodeLocally, onResult);
    }

    public void watch(String input, List<Protocol.Question> questions, boolean encodeLocally,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(input, Protocol.StreamConfig.of(questions), encodeLocally, onResult);
    }

    /** Set encodeLocally to encode a video file or RTSP camera as VP9 on this machine. */
    public void watch(String input, Protocol.StreamConfig config, boolean encodeLocally,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        new Watch(this, http, config, onResult).run(input, encodeLocally);
    }

    public void watch(Iterable<byte[]> images, String text,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(images, Protocol.Question.yesNo(text), onResult);
    }

    public void watch(Iterable<byte[]> images, Protocol.Question question,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(images, Protocol.StreamConfig.of(question), onResult);
    }

    public void watch(Iterable<byte[]> images, List<Protocol.Question> questions,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        watch(images, Protocol.StreamConfig.of(questions), onResult);
    }

    /** Read images independently of results. The receiver calls the handler serially on a separate thread. */
    public void watch(Iterable<byte[]> images, Protocol.StreamConfig config,
                      Predicate<Protocol.FrameResult> onResult) throws IOException {
        new Watch(this, http, config, onResult).images(images);
    }

    /**
     * Create a stream via {@code POST /v1/streams} and attach to its v2 WebSocket.
     */
    public SpanStream connect(Protocol.StreamConfig config) {
        return connect(config, Map.of());
    }

    /**
     * Create a stream via {@code POST /v1/streams} and attach to its v2 WebSocket with client-side filters.
     */
    public SpanStream connect(
            Protocol.StreamConfig config,
            Map<String, FilterEngine.FilterOptions> filters
    ) {
        if (config == null) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "config must not be null");
        }
        config.validate();
        var configured = config.questions().stream()
                .filter(q -> filters != null && filters.containsKey(q.id())).toList();
        FilterEngine engine = new FilterEngine(configured, filters);
        Protocol.CreateStreamResponse created = createStream(config);
        try {
            return SpanStream.attach(this, http, created, config.questions(), engine);
        } catch (RuntimeException | Error err) {
            deleteStreamBestEffort(created.id());
            throw err;
        }
    }

    /**
     * Convenience overload accepting JSON strings for config and optional filters.
     */
    public SpanStream connect(String configJson) {
        return connect(configJson, null);
    }

    /**
     * Convenience overload accepting JSON strings for config and filters.
     */
    public SpanStream connect(String configJson, String filtersJson) {
        Protocol.StreamConfig config = Protocol.StreamConfig.fromJson(configJson);
        Map<String, FilterEngine.FilterOptions> filters = FilterEngine.FilterOptions.parseFilterMapJson(filtersJson);
        return connect(config, filters);
    }

    @Override
    public void close() {
        // java.net.http.HttpClient does not require explicit closing on JDK 17.
    }

    HttpRequest.Builder request(String path, Duration timeout) {
        try {
            HttpRequest.Builder req = HttpRequest.newBuilder(URI.create(baseUrl + path)).timeout(timeout);
            if (!apiKey.isEmpty()) {
                req.header("Authorization", "Bearer " + apiKey);
            }
            return req;
        } catch (IllegalArgumentException invalid) {
            // JDK validation messages contain the raw URI or Authorization value.
            throw new IllegalArgumentException("invalid HTTP request URL or headers");
        }
    }

    private static boolean isCreateRetryableStatus(int status) {
        return status == 429 || status == 503;
    }

    private record Reply(int statusCode, HttpHeaders headers, String body) {}

    private Reply sendOnce(HttpRequest request) throws IOException, InterruptedException {
        HttpResponse.BodyHandler<Supplier<String>> handler = info -> {
            int status = info.statusCode();
            if (request.method().equals("DELETE") && (status / 100 == 2 || status == 404)) {
                // Close only after sendAsync completes. Closing inside the
                // subscriber can fail the exchange and retry an accepted DELETE.
                return HttpResponse.BodySubscribers.mapping(HttpResponse.BodySubscribers.ofInputStream(), input -> () -> {
                    try {
                        input.close();
                    } catch (IOException ignored) {
                        // The server already confirmed deletion.
                    }
                    return "";
                });
            }
            return HttpResponse.BodySubscribers.mapping(
                    HttpResponse.BodySubscribers.ofString(StandardCharsets.UTF_8), text -> () -> text);
        };
        // On older JDKs request.timeout() can stop covering the body once headers arrive.
        var response = http.sendAsync(request, handler);
        // Even if the waiter is interrupted as headers arrive, any completed
        // response still releases its stream exactly once.
        var reply = response.thenApply(received ->
                new Reply(received.statusCode(), received.headers(), received.body().get()));
        try {
            return reply.get(request.timeout().orElse(HTTP_REQUEST_TIMEOUT).toMillis(), TimeUnit.MILLISECONDS);
        } catch (InterruptedException e) {
            response.cancel(true);
            throw e;
        } catch (TimeoutException timeout) {
            response.cancel(true);
            throw new java.net.http.HttpTimeoutException("HTTP response timed out");
        } catch (ExecutionException failure) {
            if (failure.getCause() instanceof IOException io) throw io;
            throw new IOException("HTTP request failed", failure.getCause());
        }
    }

    String sendWithRetry(HttpRequest request) {
        boolean createMode = request.method().equals("POST");
        SpanException lastTransportErr = null;
        for (int attempt = 1; attempt <= MAX_HTTP_ATTEMPTS; attempt++) {
            try {
                Reply resp = sendOnce(request);
                int status = resp.statusCode();
                if (status / 100 == 2 || (request.method().equals("DELETE") && status == 404)) {
                    return resp.body();
                }
                boolean retryableStatus = createMode
                        ? isCreateRetryableStatus(status)
                        : SpanException.isRetryableHttpStatus(status);
                if (status == 400 && request.method().equals("PUT")) {
                    try {
                        retryableStatus = "part_failed".equals(Json.parseObject(resp.body()).get("error"));
                    } catch (RuntimeException ignored) {
                        // A malformed error body is not a reason to repeat the request.
                    }
                }
                if (!retryableStatus || attempt == MAX_HTTP_ATTEMPTS) {
                    throw SpanException.fromHttp(status, resp.body());
                }
                long delayMs = computeRetryDelayMs(resp, attempt);
                sleepRetry(delayMs);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new SpanException(SpanException.ErrorCode.TRANSPORT, "HTTP request interrupted", e);
            } catch (IOException e) {
                lastTransportErr = new SpanException(
                        SpanException.ErrorCode.TRANSPORT,
                        "HTTP request failed: " + e.getMessage(),
                        e
                );
                if (createMode || attempt == MAX_HTTP_ATTEMPTS) {
                    throw lastTransportErr;
                }
                sleepRetry(INITIAL_RETRY_BACKOFF_MS * (1L << (attempt - 1)));
            }
        }
        throw lastTransportErr != null
                ? lastTransportErr
                : new SpanException(SpanException.ErrorCode.TRANSPORT, "HTTP request failed");
    }

    private static long computeRetryDelayMs(Reply resp, int attempt) {
        String retryAfter = resp.headers().firstValue("Retry-After").orElse(null);
        if (retryAfter != null && !retryAfter.isBlank()) {
            try {
                long secs = Long.parseLong(retryAfter.trim());
                if (secs >= 0L) {
                    return Math.min(MAX_RETRY_AFTER_MS, secs * 1000L);
                }
            } catch (NumberFormatException ignored) {
                // Ignore non-integer Retry-After (e.g. HTTP-date) and fall back to exponential backoff.
            }
        }
        return Math.min(MAX_RETRY_AFTER_MS, INITIAL_RETRY_BACKOFF_MS * (1L << (attempt - 1)));
    }

    private static void sleepRetry(long delayMs) {
        if (delayMs <= 0L) {
            return;
        }
        try {
            Thread.sleep(delayMs);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new SpanException(SpanException.ErrorCode.TRANSPORT, "HTTP retry interrupted", e);
        }
    }

    private static String streamPath(String id) {
        if (!Protocol.CreateStreamResponse.validId(id)) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG, "invalid stream id");
        }
        return "/v1/streams/" + URLEncoder.encode(id, StandardCharsets.UTF_8).replace("+", "%20");
    }
}
