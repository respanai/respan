package span03

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/gorilla/websocket"
)

const httpMaxAttempts = 4

// ClientOption customizes a Client created by NewClient.
type ClientOption func(*Client)

// WithHTTPClient reuses the caller's transport, cookie jar and timeout.
// Stream requests do not follow redirects, even with a custom HTTP client.
func WithHTTPClient(hc *http.Client) ClientOption {
	return func(c *Client) {
		if hc != nil {
			c.httpClient.Transport = hc.Transport
			c.httpClient.Jar = hc.Jar
			c.httpClient.Timeout = hc.Timeout
		}
	}
}

// WithDialer configures a custom *websocket.Dialer for WebSocket connections.
func WithDialer(d *websocket.Dialer) ClientOption {
	return func(c *Client) {
		if d != nil {
			c.dialer = d
		}
	}
}

// WithPingInterval configures the WebSocket keepalive ping interval.
func WithPingInterval(d time.Duration) ClientOption {
	return func(c *Client) {
		if d > 0 {
			c.pingInterval = d
		}
	}
}

// WithPongTimeout configures the WebSocket read/pong idle timeout.
func WithPongTimeout(d time.Duration) ClientOption {
	return func(c *Client) {
		if d > 0 {
			c.pongTimeout = d
		}
	}
}

// Client is an HTTP + WebSocket client for the Span Span-03 v2 API (/v1/streams).
type Client struct {
	apiKey       string
	baseURL      string
	httpClient   *http.Client
	dialer       *websocket.Dialer
	pingInterval time.Duration
	pongTimeout  time.Duration
}

// String and GoString keep authorization and gateway credentials out of logs.
func (Client) String() string     { return "span03.Client{…}" }
func (c Client) GoString() string { return c.String() }

// NewClient constructs a new Span Span-03 v2 Client.
// A blank baseURL uses RESPAN_GATEWAY_URL, then DefaultBaseURL.
func NewClient(apiKey, baseURL string, opts ...ClientOption) (*Client, error) {
	baseURL = strings.TrimSpace(baseURL)
	if baseURL == "" {
		baseURL = strings.TrimSpace(os.Getenv("RESPAN_GATEWAY_URL"))
	}
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	baseURL = strings.TrimRight(baseURL, "/")
	if !strings.HasPrefix(baseURL, "http://") && !strings.HasPrefix(baseURL, "https://") {
		return nil, fmt.Errorf("%w: baseURL must start with http:// or https://", ErrInvalidConfig)
	}
	c := &Client{
		apiKey:  apiKey,
		baseURL: baseURL,
		httpClient: &http.Client{
			Timeout:       defaultHTTPRequestTimeout,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
		dialer: &websocket.Dialer{
			HandshakeTimeout: defaultWSConnectTimeout,
		},
		pingInterval: defaultWSPingInterval,
		pongTimeout:  defaultWSPongTimeout,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(c)
		}
	}
	if c.pongTimeout <= c.pingInterval {
		return nil, fmt.Errorf("%w: pong timeout must exceed ping interval", ErrInvalidConfig)
	}
	return c, nil
}

// BaseURL returns the configured API base URL without a trailing slash.
func (c *Client) BaseURL() string {
	return c.baseURL
}

func (c *Client) setAuth(req *http.Request) {
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
}

func retryDelay(attempt int, retryAfterHeader string) time.Duration {
	if retryAfterHeader != "" {
		if secs, err := strconv.Atoi(strings.TrimSpace(retryAfterHeader)); err == nil && secs >= 0 {
			d := time.Duration(secs) * time.Second
			if d == 0 {
				d = 100 * time.Millisecond
			}
			if d > 5*time.Second {
				d = 5 * time.Second
			}
			return d
		}
	}
	d := time.Duration(200<<uint(attempt)) * time.Millisecond
	if d > 2*time.Second {
		d = 2 * time.Second
	}
	return d
}

func newIdempotencyKey() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("ow-%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}

// isCreateStreamRetryStatus reports whether POST /v1/streams may safely retry status.
// Only explicit non-creation responses (429, 503) are retried; 500/502/504 and transport
// errors/timeouts are never retried so a lost response cannot orphan a billed GPU stream.
func isCreateStreamRetryStatus(status int) bool {
	return status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable
}

func (c *Client) doHTTP(
	ctx context.Context,
	maxAttempts int,
	shouldRetry func(status int) bool,
	buildReq func() (*http.Request, error),
) ([]byte, error) {
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	for attempt := 0; attempt < maxAttempts; attempt++ {
		req, err := buildReq()
		if err != nil {
			return nil, fmt.Errorf("%w: invalid HTTP request", ErrTransport)
		}
		resp, err := c.httpClient.Do(req)
		if err != nil && req.Method == http.MethodPut && attempt+1 < maxAttempts {
			if err := waitRetry(ctx, attempt, ""); err != nil {
				return nil, err
			}
			continue
		}
		if err != nil {
			// net/http puts the full request URL in the outer error.
			if requestErr, ok := err.(*url.Error); ok {
				err = requestErr.Err
			}
			return nil, fmt.Errorf("%w: %w", ErrTransport, err)
		}
		if req.Method == http.MethodDelete && (resp.StatusCode/100 == 2 || resp.StatusCode == http.StatusNotFound) {
			_ = resp.Body.Close()
			return nil, nil
		}
		body, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		// A failed numbered part can be replayed independently, even when
		// the object store returns HTTP 400 for a truncated upload.
		retryPart := false
		if req.Method == http.MethodPut {
			var detail struct{ Error string }
			retryPart = readErr != nil || (resp.StatusCode == 400 && json.Unmarshal(body, &detail) == nil && detail.Error == "part_failed")
		}
		if (retryPart || shouldRetry != nil && shouldRetry(resp.StatusCode)) && attempt+1 < maxAttempts {
			if err := waitRetry(ctx, attempt, resp.Header.Get("Retry-After")); err != nil {
				return nil, err
			}
			continue
		}
		if readErr != nil {
			return nil, fmt.Errorf("%w: %w", ErrTransport, readErr)
		}
		if resp.StatusCode/100 != 2 {
			return nil, parseHTTPError(resp.StatusCode, string(body))
		}
		return body, nil
	}
	return nil, fmt.Errorf("%w: exhausted HTTP retry attempts", ErrTransport)
}

func waitRetry(ctx context.Context, attempt int, header string) error {
	timer := time.NewTimer(retryDelay(attempt, header))
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return fmt.Errorf("%w: %w", ErrTransport, ctx.Err())
	}
}

// CreateStream calls POST /v1/streams to create a Span-03 v2 stream.
// Generates a per-call Idempotency-Key and retries ONLY explicit non-creation
// responses (429 and 503), never 500/502/504 or transport errors.
func (c *Client) CreateStream(ctx context.Context, cfg StreamConfig) (*CreateStreamResponse, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	payload, err := json.Marshal(cfg)
	if err != nil {
		return nil, fmt.Errorf("%w: marshal StreamConfig: %w", ErrInvalidConfig, err)
	}
	idempotencyKey := newIdempotencyKey()
	body, err := c.doHTTP(ctx, httpMaxAttempts, isCreateStreamRetryStatus, func() (*http.Request, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/streams", bytes.NewReader(payload))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Idempotency-Key", idempotencyKey)
		c.setAuth(req)
		return req, nil
	})
	if err != nil {
		return nil, err
	}
	var out CreateStreamResponse
	if err := json.Unmarshal(body, &out); err != nil {
		// A malformed token or URL can fail decoding after the stream was created.
		var created struct {
			ID string `json:"id"`
		}
		if json.Unmarshal(body, &created) == nil && validStreamID(created.ID) {
			c.discardStream(created.ID)
		}
		return nil, fmt.Errorf("%w: invalid create_stream JSON", ErrTransport)
	}
	if !validStreamID(out.ID) {
		return nil, fmt.Errorf("%w: invalid create_stream response id", ErrTransport)
	}
	if strings.TrimSpace(out.WSURL) == "" || strings.TrimSpace(out.Token) == "" {
		c.discardStream(out.ID)
		return nil, fmt.Errorf("%w: missing ws_url or token in create_stream response", ErrTransport)
	}
	return &out, nil
}

func validStreamID(id string) bool {
	return strings.TrimSpace(id) != "" && id != "." && id != ".."
}

func (c *Client) discardStream(id string) {
	ctx, cancel := context.WithTimeout(context.Background(), defaultEndDrainTimeout)
	defer cancel()
	_ = c.deleteStreamOnce(ctx, id)
}

// GetStream calls GET /v1/streams/{id} to inspect stream status and progress.
func (c *Client) GetStream(ctx context.Context, streamID string) (*StreamStatus, error) {
	body, err := c.streamRequest(ctx, http.MethodGet, streamID, httpMaxAttempts)
	if err != nil {
		return nil, err
	}
	var out *StreamStatus
	if err := json.Unmarshal(body, &out); err != nil || out == nil {
		return nil, fmt.Errorf("%w: invalid get_stream response", ErrTransport)
	}
	return out, nil
}

// DeleteStream calls DELETE /v1/streams/{id} to end and clean up the stream.
func (c *Client) DeleteStream(ctx context.Context, streamID string) error {
	return c.deleteStream(ctx, streamID, httpMaxAttempts)
}

func (c *Client) deleteStreamOnce(ctx context.Context, streamID string) error {
	return c.deleteStream(ctx, streamID, 1)
}

func (c *Client) deleteStream(ctx context.Context, streamID string, attempts int) error {
	_, err := c.streamRequest(ctx, http.MethodDelete, streamID, attempts)
	return err
}

func (c *Client) streamRequest(ctx context.Context, method, id string, attempts int) ([]byte, error) {
	if !validStreamID(id) {
		return nil, fmt.Errorf("%w: invalid stream id", ErrInvalidConfig)
	}
	endpoint := c.baseURL + "/v1/streams/" + url.PathEscape(id)
	return c.doHTTP(ctx, attempts, IsHTTPRetryStatus, func() (*http.Request, error) {
		req, err := http.NewRequestWithContext(ctx, method, endpoint, nil)
		if err != nil {
			return nil, err
		}
		c.setAuth(req)
		return req, nil
	})
}

// Connect creates a stream via POST /v1/streams and attaches to its Span-03 v2 WebSocket.
// Only IDs present in filters produce events and values. Results include all questions.
// Connect waits for the server's initial ack (ws_initial_ack) before returning; if attach
// fails before initial ack, it DELETEs the created stream and returns the error.
func (c *Client) Connect(ctx context.Context, cfg StreamConfig, filters map[string]FilterOptions) (*Stream, error) {
	kinds, err := validateQuestions(cfg.Questions)
	if err != nil {
		return nil, err
	}
	configured := make([]Question, 0, len(filters))
	for _, q := range cfg.Questions {
		if _, ok := filters[q.ID]; ok {
			configured = append(configured, q)
		}
	}
	engine, err := NewFilterEngine(configured, filters)
	if err != nil {
		return nil, err
	}
	created, err := c.CreateStream(ctx, cfg)
	if err != nil {
		return nil, err
	}
	stream, err := attachStream(ctx, c, *created, cfg.Res, engine, kinds)
	if err != nil {
		c.discardStream(created.ID)
		return nil, err
	}
	return stream, nil
}
