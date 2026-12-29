package span03

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
)

// imageBase is nil on a stream that sent no image; an image stream names it, 0 included, so
// the gateway knows the images that follow may be ones it already received.
func buildWSAttachURL(wsURL, token string, res uint16, ack uint64, imageBase *uint64, imageElapsedMS uint64) (string, error) {
	u, err := url.Parse(wsURL)
	if err != nil {
		return "", fmt.Errorf("%w: invalid ws_url", ErrInvalidConfig)
	}
	// Query() discards valid opaque routing values containing semicolons.
	var query strings.Builder
	for _, part := range strings.Split(u.RawQuery, "&") {
		raw, _, _ := strings.Cut(part, "=")
		key, _ := url.QueryUnescape(raw)
		switch key {
		case "res", "token", "ack", "image_base", "image_elapsed_ms":
			continue
		}
		if part != "" {
			query.WriteString(part)
			query.WriteByte('&')
		}
	}
	query.WriteString("token=" + url.QueryEscape(token) + "&ack=" + strconv.FormatUint(ack, 10))
	query.WriteString("&res=" + strconv.Itoa(int(res)))
	if imageBase != nil {
		query.WriteString("&image_base=" + strconv.FormatUint(*imageBase, 10))
		query.WriteString("&image_elapsed_ms=" + strconv.FormatUint(imageElapsedMS, 10))
	}
	u.RawQuery = query.String()
	return u.String(), nil
}

func configureWSKeepalive(conn *websocket.Conn, pongTimeout time.Duration) {
	if pongTimeout <= 0 {
		pongTimeout = defaultWSPongTimeout
	}
	_ = conn.SetReadDeadline(time.Now().Add(pongTimeout))
	conn.SetPongHandler(func(string) error {
		return conn.SetReadDeadline(time.Now().Add(pongTimeout))
	})
}

func dialWSWithCancel(ctx context.Context, base *websocket.Dialer, urlStr string) (*websocket.Conn, *http.Response, error) {
	d := *base
	var (
		mu       sync.Mutex
		rawConns []net.Conn
		done     bool
		canceled bool
	)
	trackConn := func(c net.Conn) {
		mu.Lock()
		if done {
			mu.Unlock()
			return
		}
		rawConns = append(rawConns, c)
		mu.Unlock()
	}
	stop := context.AfterFunc(ctx, func() {
		mu.Lock()
		if done {
			mu.Unlock()
			return
		}
		done = true
		canceled = true
		conns := rawConns
		rawConns = nil
		mu.Unlock()
		for _, c := range conns {
			_ = c.Close()
		}
	})

	origDial := d.NetDialContext
	if origDial == nil && d.NetDial == nil {
		nd := &net.Dialer{}
		origDial = nd.DialContext
	}
	if origDial != nil {
		d.NetDialContext = func(dialCtx context.Context, network, addr string) (net.Conn, error) {
			c, err := origDial(dialCtx, network, addr)
			if err == nil && c != nil {
				trackConn(c)
			}
			return c, err
		}
	}
	if origTLSDial := d.NetDialTLSContext; origTLSDial != nil {
		d.NetDialTLSContext = func(dialCtx context.Context, network, addr string) (net.Conn, error) {
			c, err := origTLSDial(dialCtx, network, addr)
			if err == nil && c != nil {
				trackConn(c)
			}
			return c, err
		}
	}

	conn, resp, err := d.DialContext(ctx, urlStr, nil)
	mu.Lock()
	wasCanceled := canceled
	done = true
	rawConns = nil
	mu.Unlock()
	stop()
	if wasCanceled && err == nil {
		if conn != nil {
			_ = conn.Close()
		}
		return nil, resp, ctx.Err()
	}
	return conn, resp, err
}

// readAttachMessage skips extension messages on both initial attach and resume.
// Only one reader owns conn. Interrupt its underlying socket on cancellation.
func readAttachMessage(ctx context.Context, conn *websocket.Conn) (*serverMsg, error) {
	if dl, ok := ctx.Deadline(); ok {
		_ = conn.SetReadDeadline(dl)
	}
	done := make(chan struct{})
	stop := context.AfterFunc(ctx, func() { _ = conn.UnderlyingConn().SetReadDeadline(time.Now()); close(done) })
	defer func() {
		if !stop() {
			<-done
		}
		_ = conn.SetReadDeadline(time.Time{})
	}()
	for {
		mt, data, err := conn.ReadMessage()
		if err != nil {
			return nil, err
		}
		if mt != websocket.TextMessage {
			return nil, fmt.Errorf("%w: expected text during attach, got opcode %d", ErrProtocol, mt)
		}
		msg, err := parseServerMsg(data)
		if err != nil {
			return nil, err
		}
		if msg.Type != serverMsgTypeUnknown && msg.Type != "dropped" {
			return msg, nil
		}
	}
}

// A nil socket without an error means the stream ended cleanly during resume.
func connectAndAwaitAck(ctx context.Context, client *Client, url string, resume bool) (*websocket.Conn, uint64, error) {
	connectCtx := ctx
	var cancelConnect context.CancelFunc
	if dl, ok := ctx.Deadline(); !ok || time.Until(dl) > defaultWSConnectTimeout {
		connectCtx, cancelConnect = context.WithTimeout(ctx, defaultWSConnectTimeout)
		defer cancelConnect()
	}

	conn, resp, err := dialWSWithCancel(connectCtx, client.dialer, url)
	if err != nil {
		if resp != nil {
			body, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode >= 400 {
				return nil, 0, parseHTTPError(resp.StatusCode, string(body))
			}
		}
		return nil, 0, fmt.Errorf("%w: WebSocket connect failed: %w", ErrTransport, err)
	}

	msg, err := readAttachMessage(connectCtx, conn)
	if err != nil {
		_ = conn.Close()
		var ce *websocket.CloseError
		if errors.As(err, &ce) {
			if resume && classifyCloseCode(ce.Code) == closeActionCleanEnd {
				return nil, 0, ErrClosed
			}
			return nil, 0, closeErrorToAPIError(ce)
		}
		var api *APIError
		if errors.As(err, &api) || errors.Is(err, ErrProtocol) {
			return nil, 0, err
		}
		if connectCtx.Err() != nil {
			err = connectCtx.Err()
		}
		return nil, 0, fmt.Errorf("%w: waiting for initial ack: %w", ErrTransport, err)
	}
	if resume && msg.Type == "ended" {
		_ = conn.Close()
		return nil, 0, nil
	}
	if msg.Type != "ack" {
		_ = conn.Close()
		return nil, 0, fmt.Errorf("%w: expected initial ack message, got %q", ErrProtocol, msg.Type)
	}
	return conn, msg.Seq, nil
}

func attachStream(
	ctx context.Context,
	client *Client,
	created CreateStreamResponse,
	res uint16,
	engine *FilterEngine,
	questionKinds map[string]KindType,
) (*Stream, error) {
	initialURL, err := buildWSAttachURL(created.WSURL, created.Token, res, 0, nil, 0)
	if err != nil {
		return nil, err
	}

	conn, seq, err := connectAndAwaitAck(ctx, client, initialURL, false)
	if err != nil {
		return nil, err
	}
	configureWSKeepalive(conn, client.pongTimeout)

	replay := newDefaultReplayBuffer()
	replay.ApplyServerAck(seq)

	s := &Stream{
		client:        client,
		id:            created.ID,
		created:       created,
		res:           res,
		log:           newSendLog(replay),
		engine:        engine,
		questionKinds: questionKinds,
		state:         StreamStateOpen,
		outbound:      make(chan outboundCmd, maxOutboundQueueSize),
		writeProgress: make(chan struct{}, 1),
		results:       newBoundedQueue[FrameResult](maxResultQueueSize),
		events:        newEventQueue(maxEventQueueSize),
		endReqCh:      make(chan struct{}),
		workerDone:    make(chan struct{}),
		closeDone:     make(chan struct{}),
	}

	go s.runLoop(conn)
	return s, nil
}

type wsReadEvent struct {
	msgType int
	data    []byte
	err     error
}

func startWSReader(conn *websocket.Conn, pongTimeout time.Duration, cancel <-chan struct{}) (<-chan wsReadEvent, <-chan struct{}) {
	ch := make(chan wsReadEvent, 64)
	done := make(chan struct{})
	go func() {
		defer close(done)
		defer close(ch)
		for {
			mt, data, err := conn.ReadMessage()
			if err == nil && pongTimeout > 0 {
				_ = conn.SetReadDeadline(time.Now().Add(pongTimeout))
			}
			select {
			case ch <- wsReadEvent{msgType: mt, data: data, err: err}:
			case <-cancel:
				return
			}
			if err != nil {
				return
			}
		}
	}()
	return ch, done
}

func closeErrorToAPIError(ce *websocket.CloseError) *APIError {
	msg := ce.Text
	if msg == "" {
		msg = fmt.Sprintf("WebSocket closed with code %d", ce.Code)
	}
	policy := closePolicy(ce.Code)
	return &APIError{
		WSCode:    ce.Code,
		Code:      policy.code,
		Type:      policy.kind,
		Message:   msg,
		retryable: policy.action.Retryable(),
	}
}
