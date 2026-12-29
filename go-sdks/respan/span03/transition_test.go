package span03

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func TestDroppedFramesDoNotWrap(t *testing.T) {
	w := streamWorker{Stream: &Stream{}}
	for _, count := range []uint64{^uint64(0), 1} {
		text := fmt.Sprintf(`{"type":"dropped","reason":"overload","count":%d}`, count)
		if !w.receive(wsReadEvent{msgType: websocket.TextMessage, data: []byte(text)}, true, false, false) {
			t.Fatal("rejected valid notification")
		}
	}
	if got := w.DroppedFrames()["overload"]; got != ^uint64(0) {
		t.Fatalf("drop counter wrapped to %d", got)
	}
}

func TestLargeReconnectWindow(t *testing.T) {
	for _, seconds := range []uint64{10_000_000_000, ^uint64(0)} {
		w := newReconnectWindow(float64(seconds))
		replay := newReplayBuffer(1048576, 1)
		w.begin(replay)
		if time.Until(w.deadline) < time.Hour {
			t.Fatalf("large hold_seconds wrapped to %s", w.hold)
		}
		first := w.deadline
		w.attached(0)
		w.begin(replay)
		if !w.deadline.Equal(first) {
			t.Fatal("deadline reset without progress")
		}
	}
}

func TestReservedFrameDoesNotCreateReplayGap(t *testing.T) {
	b := newReplayBuffer(1048576, 1)
	key := []byte{0xb1, 0x24, 0xc1, 0xa1, 0x48, 0x01, 0x3f, 0x80, 0, 0xb3, 0x80, 0, 0}
	if _, err := b.Push(key); err != nil {
		t.Fatal(err)
	}
	b.ApplyServerAck(1)
	queued, err := b.reserve(key, 100)
	if err != nil {
		t.Fatal(err)
	}
	if frames, err := b.Resume(1); err != nil || len(frames) != 0 {
		t.Fatalf("premature replay %v, %v", frames, err)
	}
	b.retain(queued)
	if frames, err := b.Resume(1); err != nil || len(frames) != 1 || frames[0].Seq != 1 {
		t.Fatalf("missing replay %v, %v", frames, err)
	}
}

func TestImageReattachPreservesOpaqueRouting(t *testing.T) {
	input := "wss://example.test/ws?tag=%2f&ack&to%6Ben=old&tag=x+y&image_base=7&image_elapsed%5fms=50"
	base := uint64(5)
	got, err := buildWSAttachURL(input, "a+b &", 854, 4, &base, 100)
	want := "wss://example.test/ws?tag=%2f&tag=x+y&token=a%2Bb+%26&ack=4&res=854&image_base=5&image_elapsed_ms=100"
	if err != nil || got != want {
		t.Fatalf("unexpected attach URL %q, %v", got, err)
	}
}

func TestURLDiagnosticsOmitCredentials(t *testing.T) {
	_, configErr := NewClient("", "bad://marker-base")
	_, attachErr := buildWSAttachURL("wss://[bad?token=marker-query", "marker-token", 854, 0, nil, 0)
	for _, err := range []error{configErr, attachErr} {
		if !errors.Is(err, ErrInvalidConfig) || strings.Contains(err.Error(), "marker-") {
			t.Errorf("invalid URL diagnostics exposed credentials or changed error type")
		}
	}
}

func TestDiagnosticsOmitCredentials(t *testing.T) {
	client, err := NewClient("marker-key", "https://example.invalid")
	if err != nil {
		t.Fatal(err)
	}
	response := CreateStreamResponse{ID: "s", WSURL: "wss://example.invalid/?token=marker-query", Token: "marker-token"}
	stream := &Stream{id: response.ID, created: response, client: client}
	for _, value := range []any{client, *client, response, &response, stream} {
		for _, format := range []string{"%v", "%+v", "%#v"} {
			if strings.Contains(fmt.Sprintf(format, value), "marker-") {
				t.Errorf("%T leaked credentials with %s", value, format)
			}
		}
		var buf bytes.Buffer
		slog.New(slog.NewJSONHandler(&buf, nil)).Info("test", "value", value)
		if strings.Contains(buf.String(), "marker-") {
			t.Errorf("%T leaked credentials to JSON logs", value)
		}
	}
	wire, err := json.Marshal(response)
	if err != nil || !strings.Contains(string(wire), response.Token) || !strings.Contains(string(wire), response.WSURL) {
		t.Fatal("diagnostic redaction changed wire JSON")
	}
}

// TestTransitionNeverLeavesClosingForReconnecting verifies that once a stream
// enters StreamStateClosing, transition() never moves it back to StreamStateReconnecting
// or StreamStateOpen (only StreamStateClosed or StreamStateFailed are allowed).
func TestTransitionNeverLeavesClosingForReconnecting(t *testing.T) {
	s := &Stream{state: StreamStateClosing}

	s.transition(StreamStateReconnecting, nil)
	if s.State() != StreamStateClosing {
		t.Fatalf("Closing transitioned to %q on Reconnecting", s.State())
	}

	s.transition(StreamStateOpen, nil)
	if s.State() != StreamStateClosing {
		t.Fatalf("Closing transitioned to %q on Open", s.State())
	}

	s.transition(StreamStateClosed, nil)
	if s.State() != StreamStateClosed {
		t.Fatalf("expected Closing -> Closed, got %q", s.State())
	}

	s2 := &Stream{state: StreamStateClosing}
	s2.transition(StreamStateFailed, ErrTransport)
	if s2.State() != StreamStateFailed {
		t.Fatalf("expected Closing -> Failed, got %q", s2.State())
	}
}

func TestExpiredWriteDrainsBufferedMessages(t *testing.T) {
	for _, code := range []int{1000, 4402} {
		engine, err := NewFilterEngine([]Question{{ID: "door", Text: "Open?", Kind: KindYesNo()}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		input := make(chan wsReadEvent, 2)
		input <- wsReadEvent{msgType: websocket.TextMessage, data: []byte(`{"type":"result","seq":0,"answers":[]}`)}
		input <- wsReadEvent{err: &websocket.CloseError{Code: code}}
		s := &Stream{state: StreamStateClosing, engine: engine, log: newSendLog(newDefaultReplayBuffer()), results: newBoundedQueue[FrameResult](2), events: newEventQueue(2)}
		s.log.replay.nextSeq = 2
		w := streamWorker{Stream: s, readCh: input}
		if w.writeFailed(errors.New("write timeout"), time.Now().Add(-time.Second)) {
			t.Fatal("retried a terminal close")
		}
		if s.ClientAck() != 1 || len(s.results.items) != 1 || s.results.items[0].Seq != 0 {
			t.Fatalf("lost queued result before close %d", code)
		}
		var api *APIError
		if code == 4402 && (!errors.As(s.Err(), &api) || api.WSCode != code) {
			t.Fatalf("lost peer error: %v", s.Err())
		}
		if code == 1000 && !errors.Is(s.Err(), ErrTransport) {
			t.Fatalf("missing undelivered-frame error: %v", s.Err())
		}
	}
}

func TestDrainDeadlineInterruptsStalledWrite(t *testing.T) {
	writer, peer := net.Pipe()
	defer writer.Close()
	defer peer.Close()
	s := &Stream{endReqCh: make(chan struct{})}
	detached := make(chan struct{})
	defer close(detached)
	go s.watchDrain(writer, detached)
	result := make(chan error, 1)
	go func() { _, err := writer.Write([]byte("blocked")); result <- err }()
	s.drainDeadline = time.Now().Add(20 * time.Millisecond)
	close(s.endReqCh)
	select {
	case err := <-result:
		if err == nil {
			t.Fatal("write succeeded without a reader")
		}
	case <-time.After(time.Second):
		t.Fatal("write outlived drain")
	}
}

func TestImageAttachNamesBaseZero(t *testing.T) {
	zero := uint64(0)
	got, err := buildWSAttachURL("wss://example.test/ws", "t", 854, 0, &zero, 7)
	want := "wss://example.test/ws?token=t&ack=0&res=854&image_base=0&image_elapsed_ms=7"
	if err != nil || got != want {
		t.Fatalf("unexpected attach URL %q, %v", got, err)
	}
	if got, _ := buildWSAttachURL("wss://example.test/ws", "t", 854, 0, nil, 7); got != "wss://example.test/ws?token=t&ack=0&res=854" {
		t.Fatalf("a stream with no image named image_base: %q", got)
	}
}
