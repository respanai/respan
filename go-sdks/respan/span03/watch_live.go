package span03

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"sync"
	"time"

	"github.com/Eyevinn/hls-m3u8/m3u8"
	"github.com/gorilla/websocket"
)

type relayUnit struct {
	data  []byte
	pts   uint64
	flags byte
}

// An explicit encoding echo separates compressed inputs from VP9. Never
// transmit a packet to a gateway which hasn't negotiated this protocol.
func (c *Client) watchCompressed(ctx context.Context, encoding string, next func() (relayUnit, error), stopInput func(), cfg StreamConfig, cb func(*FrameResult) error) error {
	created, err := c.CreateStream(ctx, cfg)
	if err != nil {
		return err
	}
	defer c.discardStream(created.ID)
	addr, err := buildWSAttachURL(created.WSURL, created.Token, 0, nil, 0)
	if err != nil {
		return err
	}
	addr += fmt.Sprintf("&encoding=%s&fps=5&res=%d", encoding, cfg.Res)
	ws, _, err := dialWSWithCancel(ctx, c.dialer, addr)
	if err != nil {
		return fmt.Errorf("%w: cannot attach compressed input", ErrTransport)
	}
	defer ws.Close()
	stop := context.AfterFunc(ctx, func() { ws.Close() })
	defer stop()
	ws.SetReadLimit(maxSegment)
	read := func() ([]byte, error) {
		ws.SetReadDeadline(time.Now().Add(c.pongTimeout))
		kind, data, err := ws.ReadMessage()
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			return nil, fmt.Errorf("%w: compressed stream disconnected", ErrTransport)
		}
		if kind != websocket.TextMessage {
			return nil, fmt.Errorf("%w: expected JSON message", ErrProtocol)
		}
		return data, nil
	}
	line, err := read()
	if err != nil {
		return err
	}
	window, err := validateRelayHello(line, encoding)
	if err != nil {
		return err
	}
	return runRelay(ctx, ws, read, next, stopInput, newVideoResults(cfg, cb), window)
}

// Keep payload sizes only. Cumulative input acknowledgements release both
// count and byte credits, independently of inference results.
type relayWindow struct {
	limit       uint64
	bytesLeft   int
	sent, acked uint64
	sizes       [32]int
}

func validateRelayHello(line []byte, encoding string) (relayWindow, error) {
	var w relayWindow
	msg, err := parseServerMsg(line)
	if err != nil {
		return w, err
	}
	var hello struct {
		Encoding string
		Next     *uint64         `json:"input_next"`
		Units    json.RawMessage `json:"input_window"`
		Bytes    json.RawMessage `json:"input_window_bytes"`
	}
	if msg.Type != "ack" || msg.Seq != 0 || json.Unmarshal(line, &hello) != nil || hello.Encoding != encoding || hello.Next == nil || *hello.Next != 0 {
		return w, fmt.Errorf("%w: gateway did not accept %s", ErrProtocol, encoding)
	}
	if hello.Units == nil && hello.Bytes == nil {
		w.limit, w.bytesLeft = 1, maxSegment
	} else {
		count, countErr := parseStrictUint64(hello.Units, "input_window")
		size, sizeErr := parseStrictUint64(hello.Bytes, "input_window_bytes")
		if countErr != nil || sizeErr != nil || count < 1 || count > 32 || size < maxSegment || size > 2*maxSegment {
			return w, fmt.Errorf("%w: invalid compressed input window", ErrProtocol)
		}
		w.limit, w.bytesLeft = count, int(size)
	}
	return w, nil
}

func (w *relayWindow) canRead() bool {
	return w.sent-w.acked < w.limit && w.bytesLeft > 0
}

func (w *relayWindow) reserve(n int) (uint64, bool) {
	if !w.canRead() || n > w.bytesLeft {
		return 0, false
	}
	index := w.sent
	w.sizes[index%32] = n
	w.sent++
	w.bytesLeft -= n
	return index, true
}

func (w *relayWindow) acknowledge(next uint64) error {
	if next <= w.acked || next > w.sent {
		return fmt.Errorf("%w: invalid input acknowledgement", ErrProtocol)
	}
	for w.acked < next {
		w.bytesLeft += w.sizes[w.acked%32]
		w.acked++
	}
	return nil
}

func (u relayUnit) packet(index uint64) []byte {
	data := make([]byte, 17+len(u.data))
	binary.BigEndian.PutUint64(data, index)
	binary.BigEndian.PutUint64(data[8:], u.pts)
	data[16] = u.flags
	copy(data[17:], u.data)
	return data
}

func runRelay(ctx context.Context, ws *websocket.Conn, read func() ([]byte, error), next func() (relayUnit, error), stopInput func(), results videoResults, window relayWindow) error {
	// Source reads may block on camera traffic or HLS refresh. Keep receiving
	// and acknowledging results independently, staging at most one unsent unit.
	type inbound struct {
		data []byte
		err  error
	}
	type packet struct {
		unit relayUnit
		err  error
	}
	done := make(chan struct{})
	requests := make(chan struct{}, 1)
	inputs := make(chan packet, 1)
	messages := make(chan inbound)
	// One writer owns the socket and one write may be pending. This lets
	// terminal messages and callback cancellation interrupt a blocked send.
	writes := make(chan func() error, 1)
	written := make(chan error, 1)
	var wg sync.WaitGroup
	wg.Add(3)
	defer func() {
		close(done)
		stopInput()
		ws.Close()
		wg.Wait()
	}()
	go func() {
		defer wg.Done()
		for {
			data, err := read()
			select {
			case <-done:
				return
			case messages <- inbound{data, err}:
			}
			if err != nil {
				return
			}
		}
	}()
	go func() {
		defer wg.Done()
		for {
			select {
			case <-done:
				return
			case <-requests:
			}
			unit, err := next()
			inputs <- packet{unit, err}
			if err != nil {
				return
			}
		}
	}()
	go func() {
		defer wg.Done()
		for {
			select {
			case <-done:
				return
			case send := <-writes:
				_ = ws.SetWriteDeadline(time.Now().Add(defaultWSWriteTimeout))
				err := send()
				if err != nil {
					// Allow the reader to report an in-flight result or peer error.
					select {
					case <-done:
						return
					case <-time.After(100 * time.Millisecond):
					}
				}
				written <- err
				if err != nil {
					return
				}
			}
		}
	}()
	var staged *relayUnit
	var reading, writing, eof, endSent bool
	var pendingAck uint64
	for {
		if !writing {
			switch {
			case pendingAck != 0:
				ack := newClientAck(pendingAck)
				pendingAck = 0
				writes <- func() error { return ws.WriteJSON(ack) }
				writing = true
			case staged != nil:
				if index, ok := window.reserve(len(staged.data)); ok {
					frame := staged.packet(index)
					staged = nil
					writes <- func() error { return ws.WriteMessage(websocket.BinaryMessage, frame) }
					writing = true
				}
			case eof && !endSent && window.sent == window.acked:
				writes <- func() error { return ws.WriteJSON(newClientEnd()) }
				writing, endSent = true, true
			}
		}
		if !writing && !reading && !eof && staged == nil && window.canRead() {
			requests <- struct{}{}
			reading = true
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case err := <-written:
			if err != nil {
				return fmt.Errorf("%w: compressed stream write failed: %w", ErrTransport, err)
			}
			writing = false
		case input := <-inputs:
			reading = false
			if input.err == io.EOF {
				eof = true
				continue
			}
			if input.err != nil {
				return input.err
			}
			if len(input.unit.data) == 0 || len(input.unit.data) > maxSegment {
				return fmt.Errorf("%w: invalid compressed packet size", ErrInvalidConfig)
			}
			staged = &input.unit
		case response := <-messages:
			if response.err != nil {
				return response.err
			}
			msg, err := results.deliver(response.data)
			if err != nil {
				return err
			}
			if msg.Type == "ended" {
				if !endSent {
					return fmt.Errorf("%w: premature stream end", ErrProtocol)
				}
				return nil
			}
			if msg.Type == "result" || msg.HasDropSeq {
				if msg.Seq == ^uint64(0) {
					return fmt.Errorf("%w: invalid result sequence", ErrProtocol)
				}
				pendingAck = max(pendingAck, msg.Seq+1)
			}
			if msg.Type != serverMsgTypeUnknown {
				continue
			}
			var ack struct {
				Type string
				Next json.RawMessage
			}
			if json.Unmarshal(response.data, &ack) == nil && ack.Type == "input_ack" {
				next, err := parseStrictUint64(ack.Next, "next")
				if err != nil {
					return err
				}
				if err := window.acknowledge(next); err != nil {
					return err
				}
			}
		}
	}
}

type hlsSegment struct {
	uri   string
	flags byte
}
type hlsPlaylist struct {
	variant  string
	init     string
	seq      uint64
	segments []hlsSegment
	done     bool
	refresh  time.Duration
}

func parseHLS(data []byte) (hlsPlaylist, error) {
	var p hlsPlaylist
	bad := fmt.Errorf("%w: invalid or unsupported HLS playlist", ErrProtocol)
	parsed, _, err := m3u8.DecodeFrom(bytes.NewReader(data), true)
	if err != nil {
		return p, bad
	}
	switch list := parsed.(type) {
	case *m3u8.MasterPlaylist:
		for _, v := range list.Variants {
			if v.URI != "" && !v.Iframe {
				p.variant = v.URI
				return p, nil
			}
		}
	case *m3u8.MediaPlaylist:
		p.seq, p.done = list.SeqNo, list.Closed
		p.refresh = time.Duration(max(1, min(30, list.TargetDuration))) * time.Second / 2
		if list.Map != nil {
			if list.Map.Limit != 0 {
				return p, bad
			}
			p.init = list.Map.URI
		}
		for _, key := range list.Keys {
			if key.Method != "NONE" {
				return p, bad
			}
		}
		for _, seg := range list.GetAllSegments() {
			if seg.Gap || seg.Limit != 0 {
				return p, bad
			}
			for _, key := range seg.Keys {
				if key.Method != "NONE" {
					return p, bad
				}
			}
			if seg.Map != nil {
				if seg.Map.Limit != 0 || p.init != "" && seg.Map.URI != p.init {
					return p, bad
				}
				p.init = seg.Map.URI
			}
			var flags byte
			if seg.Discontinuity {
				flags = 4
			}
			p.segments = append(p.segments, hlsSegment{seg.URI, flags})
		}
		if len(p.segments) > 0 {
			return p, nil
		}
	}
	return p, bad
}

func (c *Client) watchHLS(ctx context.Context, base *url.URL, source io.Reader, cfg StreamConfig, cb func(*FrameResult) error) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	fetch := func(ref string, limit int) ([]byte, *url.URL, error) {
		u, err := base.Parse(ref)
		if err != nil || base.Scheme == "https" && u.Scheme != "https" {
			return nil, nil, fmt.Errorf("%w: invalid HLS link", ErrInvalidConfig)
		}
		reqCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
		defer cancel()
		resp, err := sourceGET(reqCtx, u)
		if err != nil {
			return nil, nil, err
		}
		defer resp.Body.Close()
		data, err := readLimited(resp.Body, limit)
		return data, u, err
	}
	data, err := readLimited(source, 1<<20)
	if err != nil {
		return err
	}
	p, err := parseHLS(data)
	if err != nil {
		return err
	}
	if p.variant != "" {
		data, base, err = fetch(p.variant, 1<<20)
		if err != nil {
			return err
		}
		p, err = parseHLS(data)
		if err != nil || p.variant != "" {
			return fmt.Errorf("%w: invalid HLS variant", ErrProtocol)
		}
	}
	encoding := "mpegts"
	if p.init != "" {
		encoding = "fmp4"
	}
	var init string
	seq := p.seq
	next := func() (relayUnit, error) {
		for {
			if p.init != init {
				data, _, err := fetch(p.init, maxSegment)
				init = p.init
				return relayUnit{data: data, flags: 2}, err
			}
			if seq < p.seq {
				return relayUnit{}, fmt.Errorf("%w: HLS segment gap", ErrProtocol)
			}
			if i := seq - p.seq; i < uint64(len(p.segments)) {
				segment := p.segments[i]
				seq++
				data, _, err := fetch(segment.uri, maxSegment)
				return relayUnit{data: data, flags: segment.flags}, err
			}
			if p.done {
				return relayUnit{}, io.EOF
			}
			select {
			case <-ctx.Done():
				return relayUnit{}, ctx.Err()
			case <-time.After(p.refresh):
			}
			data, _, err := fetch("", 1<<20)
			if err != nil {
				return relayUnit{}, err
			}
			p, err = parseHLS(data)
			if err != nil {
				return relayUnit{}, err
			}
			if p.variant != "" || (p.init != "") != (encoding == "fmp4") {
				return relayUnit{}, fmt.Errorf("%w: HLS encoding changed", ErrProtocol)
			}
		}
	}
	return c.watchCompressed(ctx, encoding, next, cancel, cfg, cb)
}
