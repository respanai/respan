package span03

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func TestRelayHello(t *testing.T) {
	const valid = `{"type":"ack","seq":0,"encoding":"h264","input_next":0}`
	if _, err := validateRelayHello([]byte(valid), "h264"); err != nil {
		t.Fatal(err)
	}
	if _, err := validateRelayHello([]byte(valid), "h265"); err == nil {
		t.Fatal("wrong codec accepted")
	}
	for _, value := range []string{"", `,"input_next":null`, `,"input_next":1`, `,"input_next":false`, `,"input_next":-1`} {
		data := strings.Replace(valid, `,"input_next":0`, value, 1)
		if _, err := validateRelayHello([]byte(data), "h264"); err == nil {
			t.Errorf("accepted invalid cursor in %s", data)
		}
	}
}

func TestMultipartPartRetry(t *testing.T) {
	const payload = "sample-file"
	attempts := []string{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-key" {
			t.Error("missing authorization")
		}
		switch r.URL.Path {
		case "/v1/streams/videos/uploads":
			fmt.Fprint(w, `{"id":"test","min_part_bytes":6,"max_parts":2}`)
		case "/v1/streams/videos/uploads/test/parts/1", "/v1/streams/videos/uploads/test/parts/2":
			data, err := io.ReadAll(r.Body)
			if err != nil || int64(len(data)) != r.ContentLength {
				t.Errorf("bad part %s: %v", r.URL.Path, err)
			}
			attempts = append(attempts, string(data))
			if len(attempts) == 1 {
				w.WriteHeader(400)
				fmt.Fprint(w, `{"error":"part_failed"}`)
				return
			}
			fmt.Fprint(w, "{}")
		case "/v1/streams/videos/uploads/test:complete":
			fmt.Fprint(w, `{"status":"processing"}`)
		case "/v1/streams/videos/test":
			fmt.Fprint(w, `{"status":"done"}`)
		case "/v1/streams/videos/test/results":
			fmt.Fprint(w, `{"data":[],"next_after":0,"has_more":false}`)
		default:
			t.Errorf("unexpected request %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	c, err := NewClient("test-key", server.URL)
	if err != nil {
		t.Fatal(err)
	}
	cfg := NewStreamConfig(Question{ID: "a", Text: "Is it open?", Kind: KindYesNo()})
	if err = c.uploadVideo(context.Background(), strings.NewReader(payload), cfg, func(*FrameResult) error { return nil }); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(attempts, ","); got != "sample,sample,-file" {
		t.Errorf("replayed %s", got)
	}
}

func TestWatchRejectSourceRedirect(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Error("source received API key")
		}
		if r.URL.Path != "/clip" {
			t.Error("redirect followed")
		}
		http.Redirect(w, r, "/other", 307)
	}))
	defer server.Close()
	c, err := NewClient("secret", server.URL)
	if err != nil {
		t.Fatal(err)
	}
	cfg := NewStreamConfig(Question{ID: "a", Text: "Is it open?", Kind: KindYesNo()})
	err = c.Watch(context.Background(), server.URL+"/clip", cfg, func(*FrameResult) error { return nil })
	if err == nil || !strings.Contains(err.Error(), "307") {
		t.Fatalf("unexpected redirect response: %v", err)
	}
}

func TestRelayWindow(t *testing.T) {
	hello := func(fields string) (relayWindow, error) {
		return validateRelayHello([]byte(`{"type":"ack","seq":0,"encoding":"h265","input_next":0`+fields+"}"), "h265")
	}
	legacy, err := hello("")
	if index, ok := legacy.reserve(1); err != nil || !ok || index != 0 || legacy.canRead() {
		t.Fatal("legacy session must allow exactly one input")
	}
	for _, fields := range []string{
		`,"input_window":8`, `,"input_window_bytes":16777216`,
		`,"input_window":null,"input_window_bytes":null`,
		`,"input_window":8.0,"input_window_bytes":16777216`,
		`,"input_window":8,"input_window_bytes":"16777216"`,
		`,"input_window":0,"input_window_bytes":16777216`,
		`,"input_window":33,"input_window_bytes":16777216`,
		`,"input_window":8,"input_window_bytes":16777215`,
		`,"input_window":8,"input_window_bytes":33554433`,
	} {
		if _, err := hello(fields); err == nil {
			t.Errorf("accepted invalid window: %s", fields)
		}
	}
	w, err := hello(`,"input_window":8,"input_window_bytes":16777216`)
	if err != nil {
		t.Fatal(err)
	}
	first, ok := w.reserve(maxSegment - 17)
	_, over := w.reserve(18)
	second, full := w.reserve(17)
	if !ok || first != 0 || over || !full || second != 1 || w.canRead() {
		t.Fatal("incorrect payload budget")
	}
	if w.acknowledge(3) == nil || w.acknowledge(1) != nil || w.acknowledge(1) == nil || w.bytesLeft != maxSegment-17 {
		t.Fatal("invalid partial or duplicate ACK handling")
	}
	if index, ok := w.reserve(5); !ok || index != 2 || w.acknowledge(3) != nil || w.bytesLeft != maxSegment || w.acknowledge(2) == nil {
		t.Fatal("invalid cumulative or decreasing ACK handling")
	}
	w, err = hello(`,"input_window":32,"input_window_bytes":33554432`)
	if err != nil {
		t.Fatal(err)
	}
	for cycle := uint64(1); cycle <= 3; cycle++ {
		for i := 1; i <= 32; i++ {
			if index, ok := w.reserve(i); !ok || index != (cycle-1)*32+uint64(i-1) {
				t.Fatal("exhausted window too soon")
			}
		}
		if _, ok := w.reserve(1); ok || w.acknowledge(cycle*32) != nil || w.bytesLeft != 2*maxSegment {
			t.Fatal("incorrect count credit across wrap-around")
		}
	}
}

// Holding the receive buffer full must not prevent a result callback from
// stopping capture or hide the peer's terminal error behind a write timeout.
func TestRelayReadsDuringBlockedSend(t *testing.T) {
	for _, failure := range []bool{false, true} {
		t.Run(fmt.Sprintf("peer_error=%v", failure), func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var up websocket.Upgrader
				peer, err := up.Upgrade(w, r, nil)
				if err != nil {
					t.Error(err)
					return
				}
				defer peer.Close()
				tcp := peer.UnderlyingConn().(*net.TCPConn)
				_ = tcp.SetReadBuffer(4096)
				// Accept only the first byte of the input, then stop reading.
				if _, err = io.ReadFull(tcp, make([]byte, 1)); err != nil {
					return
				}
				text := `{"type":"result","seq":0,"answers":[]}`
				if failure {
					text = `{"type":"error","message":"camera rejected"}`
				}
				if err = peer.WriteMessage(websocket.TextMessage, []byte(text)); err != nil {
					t.Error(err)
				}
				<-ctx.Done()
			}))
			defer server.Close()
			defer cancel()
			ws, _, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(server.URL, "http"), nil)
			if err != nil {
				t.Fatal(err)
			}
			_ = ws.UnderlyingConn().(*net.TCPConn).SetWriteBuffer(4096)
			read := func() ([]byte, error) { _, data, err := ws.ReadMessage(); return data, err }
			next := func() (relayUnit, error) { return relayUnit{data: make([]byte, 2<<20)}, nil }
			stop := errors.New("stop")
			results := newVideoResults(StreamConfig{}, func(*FrameResult) error { return stop })
			err = runRelay(ctx, ws, read, next, func() {}, results, relayWindow{limit: 1, bytesLeft: maxSegment})
			if failure {
				if err == nil || !strings.Contains(err.Error(), "camera rejected") {
					t.Fatalf("peer error lost: %v", err)
				}
			} else if !errors.Is(err, stop) {
				t.Fatalf("late callback: %v", err)
			}
		})
	}
}
