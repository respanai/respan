// Package respan calls the Respan Gateway and Span-03 without tracing.
package respan

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/respanai/respan/go-sdks/respan/span03"
)

type JSON = map[string]any
type FrameResult = span03.FrameResult
type StreamConfig = span03.StreamConfig
type Stream = span03.Stream

type Client struct {
	Chat                struct{ Completions Endpoint }
	Messages, Responses Endpoint
	Models              Models
	Streams             Streams
}
type Streams struct{ span *span03.Client }
type Endpoint struct {
	gateway *gateway
	path    string
}
type Models struct{ gemini Endpoint }
type gateway struct {
	key, base string
	http      *http.Client
}

func NewClient(apiKey, gatewayURL string, opts ...span03.ClientOption) (*Client, error) {
	if apiKey == "" {
		apiKey = os.Getenv("RESPAN_API_KEY")
	}
	if strings.TrimSpace(apiKey) == "" || strings.ContainsAny(apiKey, "\r\n") {
		return nil, fmt.Errorf("set RESPAN_API_KEY or pass apiKey")
	}
	if gatewayURL == "" {
		gatewayURL = os.Getenv("RESPAN_GATEWAY_URL")
	}
	if gatewayURL == "" {
		gatewayURL = span03.DefaultBaseURL
	}
	base := strings.TrimRight(gatewayURL, "/")
	span, err := span03.NewClient(apiKey, base, opts...)
	if err != nil {
		return nil, err
	}
	g := &gateway{apiKey, base, &http.Client{Timeout: 120 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
	c := &Client{Streams: Streams{span}, Messages: Endpoint{g, "/v1/messages"}, Responses: Endpoint{g, "/v1/responses"}, Models: Models{Endpoint{g, ""}}}
	c.Chat.Completions = Endpoint{g, "/v1/chat/completions"}
	return c, nil
}

// Span03 returns the protocol client sharing this client's credentials and options.
func (c *Client) Span03() *span03.Client { return c.Streams.span }

func (c *Client) Watch(ctx context.Context, source string, questions any, fn func(*FrameResult) error) error {
	return c.Streams.span.Watch(ctx, source, questions, fn)
}
func (c *Client) WatchImages(ctx context.Context, next func() ([]byte, error), questions any, fn func(*FrameResult) error) error {
	return c.Streams.span.WatchImages(ctx, next, questions, fn)
}
func (s Streams) Create(ctx context.Context, cfg StreamConfig) (*span03.CreateStreamResponse, error) {
	return s.span.CreateStream(ctx, cfg)
}
func (s Streams) Get(ctx context.Context, id string) (*span03.StreamStatus, error) {
	return s.span.GetStream(ctx, id)
}
func (s Streams) Delete(ctx context.Context, id string) error { return s.span.DeleteStream(ctx, id) }
func (s Streams) Connect(ctx context.Context, cfg StreamConfig) (*Stream, error) {
	return s.ConnectWithFilters(ctx, cfg, nil)
}

func (s Streams) ConnectWithFilters(ctx context.Context, cfg StreamConfig, filters map[string]span03.FilterOptions) (*Stream, error) {
	return s.span.Connect(ctx, cfg, filters)
}
func (m Models) GenerateContent(ctx context.Context, input JSON) (JSON, error) {
	return m.gemini.Create(ctx, input)
}
func (m Models) GenerateContentStream(ctx context.Context, input JSON, fn func(JSON) error) error {
	return m.gemini.Stream(ctx, input, fn)
}

type HTTPError struct {
	Status int
	Body   string
}

func (e *HTTPError) Error() string { return fmt.Sprintf("Gateway HTTP %d", e.Status) }

func (e Endpoint) post(ctx context.Context, input JSON, stream bool) (io.ReadCloser, error) {
	body := make(JSON, len(input)+1)
	for k, v := range input {
		body[k] = v
	}
	path := e.path
	if path == "" {
		model, _ := body["model"].(string)
		if model == "" {
			return nil, fmt.Errorf("model is required")
		}
		delete(body, "model")
		path = "/v1beta/models/" + url.PathEscape(model)
		if stream {
			path += ":streamGenerateContent?alt=sse"
		} else {
			path += ":generateContent"
		}
	} else if stream {
		body["stream"] = true
	} else if body["stream"] == true {
		return nil, fmt.Errorf("use Stream for streaming requests")
	}
	data, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", e.gateway.base+path, bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+e.gateway.key)
	req.Header.Set("Content-Type", "application/json")
	res, err := e.gateway.http.Do(req)
	if err != nil {
		return nil, err
	}
	if res.StatusCode/100 != 2 {
		defer res.Body.Close()
		msg, _ := io.ReadAll(io.LimitReader(res.Body, 65536))
		return nil, &HTTPError{res.StatusCode, string(msg)}
	}
	return res.Body, nil
}

func (e Endpoint) Create(ctx context.Context, input JSON) (JSON, error) {
	r, err := e.post(ctx, input, false)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	var result JSON
	err = json.NewDecoder(r).Decode(&result)
	return result, err
}

func (e Endpoint) Stream(ctx context.Context, input JSON, fn func(JSON) error) error {
	r, err := e.post(ctx, input, true)
	if err != nil {
		return err
	}
	defer r.Close()
	lines := bufio.NewScanner(r)
	lines.Buffer(nil, 16<<20)
	var data []string
	for lines.Scan() {
		line := lines.Text()
		if v, ok := strings.CutPrefix(line, "data:"); ok {
			data = append(data, strings.TrimSpace(v))
		}
		if line != "" || len(data) == 0 {
			continue
		}
		payload := strings.Join(data, "\n")
		data = nil
		if payload == "[DONE]" {
			return nil
		}
		if payload == "" {
			continue
		}
		var event JSON
		if err = json.Unmarshal([]byte(payload), &event); err != nil {
			return err
		}
		if err = fn(event); err != nil {
			return err
		}
	}
	return lines.Err()
}
