package span03

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
)

const (
	maxImage   = 4 << 20
	maxVideo   = 500_000_000
	maxSegment = 16 << 20
)

// Watch reads a local file, HTTP(S) source or RTSP(S) camera without a local
// encoder. Return an error from onResult or cancel ctx to stop.
// Pass a string for yes/no, a Question, []string, []Question or a complete
// StreamConfig. Shorthand questions get q1, q2, ... skipping explicit IDs.
func (c *Client) Watch(ctx context.Context, input string, questions any, onResult func(*FrameResult) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	cfg, err := watchConfig(questions)
	if err != nil {
		return err
	}
	if onResult == nil || input == "" {
		return fmt.Errorf("%w: missing input or result handler", ErrInvalidConfig)
	}
	address, _ := url.Parse(input)
	var body io.ReadCloser
	var size int64
	if address != nil && (address.Scheme == "rtsp" || address.Scheme == "rtsps") {
		return c.watchRTSP(ctx, input, cfg, onResult)
	}
	if address != nil && (address.Scheme == "http" || address.Scheme == "https") {
		resp, err := sourceGET(ctx, address)
		if err != nil {
			return err
		}
		body, size = resp.Body, resp.ContentLength
		defer body.Close()
		media, params, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
		if size < 0 && media == "video/mp2t" {
			next := func() (relayUnit, error) { return readTS(body) }
			return c.watchCompressed(ctx, "mpegts", next, func() { _ = body.Close() }, cfg, onResult)
		}
		if media == "multipart/x-mixed-replace" {
			if params["boundary"] == "" {
				return fmt.Errorf("%w: missing MJPEG boundary", ErrProtocol)
			}
			parts := multipart.NewReader(body, strings.TrimPrefix(params["boundary"], "--"))
			return c.watchImages(ctx, func() ([]byte, error) {
				part, err := parts.NextPart()
				if err != nil {
					return nil, err
				}
				return readLimited(part, maxImage)
			}, cfg, onResult, func() { _ = body.Close() })
		}
	} else {
		if strings.Contains(input, "://") {
			return fmt.Errorf("%w: unsupported source scheme", ErrInvalidConfig)
		}
		file, err := os.Open(input)
		if err != nil {
			return err
		}
		defer file.Close()
		info, err := file.Stat()
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() {
			return fmt.Errorf("%w: expected regular file", ErrInvalidConfig)
		}
		body, size = file, info.Size()
		address = nil
	}
	reader := bufio.NewReader(body)
	prefix, err := reader.Peek(12)
	if err != nil && err != io.EOF {
		return err
	}
	if len(prefix) == 0 {
		return fmt.Errorf("%w: empty input", ErrInvalidConfig)
	}
	// GIF files may be animated. WatchImages is the explicit still-image path.
	if isImage(prefix) && !bytes.HasPrefix(prefix, []byte("GIF8")) {
		data, err := readLimited(reader, maxImage)
		if err != nil {
			return err
		}
		return c.WatchImages(ctx, func() ([]byte, error) {
			if data == nil {
				return nil, io.EOF
			}
			img := data
			data = nil
			return img, nil
		}, cfg, onResult)
	}
	if bytes.HasPrefix(prefix, []byte("#EXTM3U")) {
		if address == nil {
			return fmt.Errorf("%w: HLS requires an HTTP(S) URL", ErrInvalidConfig)
		}
		return c.watchHLS(ctx, address, reader, cfg, onResult)
	}
	if size < 0 || size > maxVideo {
		return c.uploadVideo(ctx, reader, cfg, onResult)
	}
	resp, err := c.postRecording(ctx, reader, size, cfg)
	if err != nil {
		return err
	}
	if resp.StatusCode == http.StatusRequestEntityTooLarge {
		// Some deployments use a smaller single-request limit. The server
		// may reject before the original HTTP writer has finished reading.
		_ = resp.Body.Close()
		if address != nil {
			replay, err := sourceGET(ctx, address)
			if err != nil {
				return err
			}
			defer replay.Body.Close()
			if replay.ContentLength != size {
				return fmt.Errorf("%w: source changed during upload", ErrTransport)
			}
			return c.uploadVideo(ctx, replay.Body, cfg, onResult)
		}
		return c.uploadVideo(ctx, io.NewSectionReader(body.(*os.File), 0, size), cfg, onResult)
	}
	defer resp.Body.Close()
	return readRecording(resp, newVideoResults(cfg, onResult))
}

func (c *Client) postRecording(ctx context.Context, reader io.Reader, size int64, cfg StreamConfig) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, "POST", c.baseURL+"/v1/streams/videos?"+videoQuery(cfg), reader)
	if err != nil {
		return nil, fmt.Errorf("%w: invalid video URL", ErrInvalidConfig)
	}
	c.setAuth(req)
	req.ContentLength = size
	req.Header.Set("Content-Type", "application/octet-stream")
	client := *c.httpClient
	client.Timeout = 0 // Long videos may take longer than a single REST request. ctx bounds the job.
	resp, err := client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("%w: video upload failed", ErrTransport)
	}
	return resp, nil
}

func readRecording(resp *http.Response, results videoResults) error {
	if resp.StatusCode/100 != 2 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		return parseHTTPError(resp.StatusCode, string(msg))
	}
	scan := bufio.NewScanner(resp.Body)
	scan.Buffer(nil, maxSegment)
	for scan.Scan() {
		if len(bytes.TrimSpace(scan.Bytes())) == 0 {
			continue
		}
		msg, err := results.deliver(scan.Bytes())
		if err != nil {
			return err
		}
		if msg.Type == "ended" {
			return nil
		}
	}
	if err := scan.Err(); err != nil {
		return err
	}
	return fmt.Errorf("%w: video ended without terminal message", ErrProtocol)
}

func readTS(body io.Reader) (relayUnit, error) {
	data := make([]byte, 64*188)
	n, err := io.ReadFull(body, data)
	if err != nil && err != io.ErrUnexpectedEOF {
		return relayUnit{}, err
	}
	if n%188 != 0 {
		return relayUnit{}, fmt.Errorf("%w: partial TS packet", ErrProtocol)
	}
	for i := 0; i < n; i += 188 {
		if data[i] != 0x47 {
			return relayUnit{}, fmt.Errorf("%w: invalid TS packet", ErrProtocol)
		}
	}
	return relayUnit{data: data[:n]}, nil
}

func sourceGET(ctx context.Context, u *url.URL) (*http.Response, error) {
	if u == nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("%w: invalid HTTP source", ErrInvalidConfig)
	}
	req, err := http.NewRequestWithContext(ctx, "GET", u.String(), nil)
	if err != nil {
		return nil, fmt.Errorf("%w: invalid source", ErrInvalidConfig)
	}
	client := http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("%w: cannot read source", ErrTransport)
	}
	if resp.StatusCode != 200 {
		resp.Body.Close()
		return nil, fmt.Errorf("%w: source HTTP %d", ErrTransport, resp.StatusCode)
	}
	return resp, nil
}

func readLimited(r io.Reader, limit int) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(r, int64(limit)+1))
	if len(data) > limit {
		return nil, fmt.Errorf("%w: source unit exceeds %d bytes", ErrInvalidConfig, limit)
	}
	return data, err
}

func isImage(data []byte) bool {
	for _, magic := range []string{"\xff\xd8\xff", "\x89PNG\r\n\x1a\n", "GIF87a", "GIF89a", "BM", "II*\x00", "MM\x00*"} {
		if bytes.HasPrefix(data, []byte(magic)) {
			return true
		}
	}
	if len(data) < 12 {
		return false
	}
	if string(data[:4]) == "RIFF" && string(data[8:12]) == "WEBP" {
		return true
	}
	if string(data[4:8]) == "ftyp" {
		switch string(data[8:12]) {
		case "avif", "avis", "heic", "heix", "hevc", "hevx", "mif1", "msf1":
			return true
		}
	}
	return false
}

// WatchImages reads one encoded image at a time until next returns io.EOF.
// next and onResult run concurrently. A blocking next must observe ctx.
// Questions accept the same forms as Watch.
func (c *Client) WatchImages(ctx context.Context, next func() ([]byte, error), questions any, onResult func(*FrameResult) error) error {
	return c.watchImages(ctx, next, questions, onResult, nil)
}

func (c *Client) watchImages(ctx context.Context, next func() ([]byte, error), questions any, onResult func(*FrameResult) error, interrupt func()) error {
	if next == nil || onResult == nil {
		return fmt.Errorf("%w: missing callback", ErrInvalidConfig)
	}
	cfg, err := watchConfig(questions)
	if err != nil {
		return err
	}
	read := func() ([]byte, error) {
		img, err := next()
		if err == nil && (len(img) > maxImage || !isImage(img)) {
			return nil, fmt.Errorf("%w: unsupported or oversized image", ErrInvalidConfig)
		}
		return img, err
	}
	return c.watchFrames(ctx, cfg, read, func(s *Stream, frame []byte, _ uint64) error {
		_, err := s.SendImage(frame)
		return err
	}, onResult, interrupt)
}

// Keep the source on the caller's goroutine. On EOF, Close flushes the
// outbound queue and sends end while the receiver drains any final results.
func (c *Client) watchFrames(ctx context.Context, cfg StreamConfig, next func() ([]byte, error), send func(*Stream, []byte, uint64) error, cb func(*FrameResult) error, interrupt func()) (err error) {
	if err = ctx.Err(); err != nil {
		return err
	}
	frame, err := next()
	if err == io.EOF {
		return nil
	}
	if err != nil {
		return err
	}
	stream, err := c.Connect(ctx, cfg, nil)
	if err != nil {
		return err
	}
	readCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	received := make(chan error, 1)
	go func() {
		var result *FrameResult
		var recvErr error
		for {
			result, recvErr = stream.ReceiveResult(readCtx)
			if recvErr == io.EOF {
				recvErr = nil
				break
			}
			if recvErr != nil {
				break
			}
			if recvErr = cb(result); recvErr != nil {
				break
			}
		}
		cancel()
		if interrupt != nil {
			interrupt()
		}
		received <- recvErr
	}()
	defer func() {
		if err != nil {
			cancel()
		}
		closeErr := stream.Close(ctx)
		recvErr := <-received
		if ctx.Err() != nil {
			err = ctx.Err()
		} else if recvErr != nil && (err == nil || recvErr != context.Canceled) {
			err = recvErr
		} else if err == nil {
			err = closeErr
		}
	}()
	for i := uint64(0); ; i++ {
		if !stream.waitForWatchCapacity(readCtx) {
			return nil
		}
		if err = send(stream, frame, i); err != nil {
			return err
		}
		if readCtx.Err() != nil {
			return nil
		}
		frame, err = next()
		if err == io.EOF || readCtx.Err() != nil {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

// Bound read-ahead for fast files by socket write progress, not model output.
func (s *Stream) waitForWatchCapacity(ctx context.Context) bool {
	for ctx.Err() == nil {
		s.mu.Lock()
		ready := len(s.outbound) < 8
		s.mu.Unlock()
		if ready {
			return true
		}
		select {
		case <-ctx.Done():
			return false
		case <-s.workerDone:
			return false
		case <-s.writeProgress:
		}
	}
	return false
}

func videoQuery(cfg StreamConfig) string {
	q, _ := json.Marshal(cfg.Questions)
	values := url.Values{"model": {cfg.Model}, "res": {strconv.Itoa(int(cfg.Res))}, "fps": {"5"}, "questions": {string(q)}}
	if len(cfg.AnswersPerS) > 0 {
		rates, _ := json.Marshal(cfg.AnswersPerS)
		values.Set("answers_per_s", string(rates))
	}
	return values.Encode()
}

type videoResults struct {
	kinds    map[string]KindType
	onResult func(*FrameResult) error
}

func newVideoResults(cfg StreamConfig, cb func(*FrameResult) error) videoResults {
	kinds, _ := validateQuestions(cfg.Questions)
	return videoResults{kinds, cb}
}

func (v videoResults) deliver(line []byte) (*serverMsg, error) {
	msg, err := parseServerMsg(line)
	if err != nil {
		return nil, err
	}
	if msg.Type == "result" {
		var stamp struct {
			MS json.RawMessage `json:"video_ms"`
		}
		var ms float64
		if json.Unmarshal(line, &stamp) != nil || stamp.MS != nil && (isJSONNull(stamp.MS) || json.Unmarshal(stamp.MS, &ms) != nil || ms < 0) {
			return nil, fmt.Errorf("%w: invalid video timestamp", ErrProtocol)
		}
		for _, ans := range msg.Answers {
			if err = validateAnswerKind(v.kinds[ans.Question], ans); err != nil {
				return nil, err
			}
		}
		return msg, v.onResult(msg.frameResult(ms / 1000))
	}
	return msg, nil
}
