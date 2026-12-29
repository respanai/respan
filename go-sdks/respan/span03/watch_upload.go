package span03

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"time"
)

func (c *Client) uploadVideo(ctx context.Context, r io.Reader, cfg StreamConfig, cb func(*FrameResult) error) error {
	call := func(method, path string, body []byte, out any) error {
		attempts := httpMaxAttempts
		if method == "POST" {
			attempts = 1
		}
		data, err := c.doHTTP(ctx, attempts, IsHTTPRetryStatus, func() (*http.Request, error) {
			req, err := http.NewRequestWithContext(ctx, method, c.baseURL+"/v1/streams/videos/"+path, bytes.NewReader(body))
			if err == nil {
				c.setAuth(req)
				if body != nil {
					req.Header.Set("Content-Type", "application/octet-stream")
				}
			}
			return req, err
		})
		if err != nil {
			return err
		}
		if out != nil && json.Unmarshal(data, out) != nil {
			return fmt.Errorf("%w: invalid upload response", ErrProtocol)
		}
		return nil
	}
	var init struct {
		ID       string
		PartSize int `json:"min_part_bytes"`
		Limit    int `json:"max_parts"`
	}
	if err := call("POST", "uploads?"+videoQuery(cfg), nil, &init); err != nil {
		return err
	}
	if !validStreamID(init.ID) || init.PartSize < 1 || init.PartSize > maxSegment || init.Limit < 1 {
		return fmt.Errorf("%w: invalid upload parameters", ErrProtocol)
	}
	id := url.PathEscape(init.ID)
	buf := make([]byte, init.PartSize)
	for i := 1; ; i++ {
		n, err := io.ReadFull(r, buf)
		if err == io.EOF {
			break
		}
		if err != nil && err != io.ErrUnexpectedEOF {
			return err
		}
		if i > init.Limit {
			return fmt.Errorf("%w: too many video parts", ErrInvalidConfig)
		}
		if err := call("PUT", fmt.Sprintf("uploads/%s/parts/%d", id, i), buf[:n], nil); err != nil {
			return err
		}
		if n < len(buf) {
			break
		}
	}
	if err := call("POST", "uploads/"+id+":complete", nil, nil); err != nil {
		return err
	}
	results := newVideoResults(cfg, cb)
	var after uint64
	for {
		var job struct{ Status string }
		if err := call("GET", id, nil, &job); err != nil {
			return err
		}
		switch job.Status {
		case "processing", "done":
		case "failed":
			return fmt.Errorf("%w: video processing failed", ErrTransport)
		default:
			return fmt.Errorf("%w: invalid job status", ErrProtocol)
		}
		for {
			var page struct {
				Data []json.RawMessage
				More bool   `json:"has_more"`
				Next uint64 `json:"next_after"`
			}
			if err := call("GET", fmt.Sprintf("%s/results?after=%d&limit=500", id, after), nil, &page); err != nil {
				return err
			}
			if page.Data == nil || ((len(page.Data) > 0 || page.More) && page.Next <= after) {
				return fmt.Errorf("%w: invalid results page", ErrProtocol)
			}
			for _, line := range page.Data {
				if _, err := results.deliver(line); err != nil {
					return err
				}
			}
			after = page.Next
			if !page.More {
				break
			}
		}
		if job.Status == "done" {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Second):
		}
	}
}
