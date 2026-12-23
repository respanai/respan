package span03_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	span03 "github.com/respanai/respan/go-sdks/respan/span03"
)

type mockV2Options struct {
	dropOnceAfterSeq     *uint64
	reconnectAckSeq      uint64
	closeOnReconnectCode int
	imageMode            bool
}

type mockStreamState struct {
	config         span03.StreamConfig
	token          string
	lastSeqIn      *uint64
	lastResultOut  *uint64
	receivedSeqs   []uint64
	receivedImages [][]byte
	deleted        bool
}

type mockV2Server struct {
	srv     *httptest.Server
	opts    mockV2Options
	mu      sync.Mutex
	streams map[string]*mockStreamState
	dropped atomic.Bool
	counter atomic.Uint64
}

func startMockV2Server(opts mockV2Options) *mockV2Server {
	m := &mockV2Server{
		opts:    opts,
		streams: make(map[string]*mockStreamState),
	}
	upgrader := websocket.Upgrader{
		CheckOrigin: func(r *http.Request) bool { return true },
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/streams", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		var cfg span03.StreamConfig
		if err := json.NewDecoder(r.Body).Decode(&cfg); err != nil {
			w.WriteHeader(http.StatusUnprocessableEntity)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "invalid_request", "message": err.Error()})
			return
		}
		if err := cfg.Validate(); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "invalid_request", "message": err.Error()})
			return
		}
		n := m.counter.Add(1)
		id := fmt.Sprintf("str_mock_%04d", n)
		token := fmt.Sprintf("wst_mock_%04d", n)
		wsURL := "ws" + strings.TrimPrefix(m.srv.URL, "http") + "/v1/streams/" + id + "/ws"

		m.mu.Lock()
		m.streams[id] = &mockStreamState{
			config: cfg,
			token:  token,
		}
		m.mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusCreated)
		_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
			ID:          id,
			WSURL:       wsURL,
			Token:       token,
			HoldSeconds: 60,
		})
	})

	mux.HandleFunc("/v1/streams/", func(w http.ResponseWriter, r *http.Request) {
		trimmed := strings.TrimPrefix(r.URL.Path, "/v1/streams/")
		if strings.HasSuffix(trimmed, "/ws") {
			streamID := strings.TrimSuffix(trimmed, "/ws")
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			var clientAck uint64
			if ackStr := r.URL.Query().Get("ack"); ackStr != "" {
				_, _ = fmt.Sscanf(ackStr, "%d", &clientAck)
			}
			go m.handleWS(conn, streamID, r.URL.Query().Get("token"), clientAck)
			return
		}

		streamID := trimmed
		switch r.Method {
		case http.MethodGet:
			m.mu.Lock()
			st, ok := m.streams[streamID]
			if !ok || st.deleted {
				m.mu.Unlock()
				w.WriteHeader(http.StatusNotFound)
				_ = json.NewEncoder(w).Encode(map[string]string{"error": "not_found", "message": "no such stream"})
				return
			}
			statusStr := "active"
			delay := 12.0
			elapsed := 1.0
			resp := span03.StreamStatus{
				ID:            streamID,
				Status:        &statusStr,
				LastSeqIn:     st.lastSeqIn,
				LastResultOut: st.lastResultOut,
				DelayMS:       &delay,
				ElapsedS:      &elapsed,
			}
			m.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)

		case http.MethodDelete:
			m.mu.Lock()
			if st, ok := m.streams[streamID]; ok {
				st.deleted = true
			}
			m.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{}`))
		default:
			w.WriteHeader(http.StatusMethodNotAllowed)
		}
	})

	m.srv = httptest.NewServer(mux)
	return m
}

func (m *mockV2Server) close() {
	m.srv.Close()
}

func (m *mockV2Server) receivedSeqs(streamID string) []uint64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	st := m.streams[streamID]
	if st == nil {
		return nil
	}
	out := make([]uint64, len(st.receivedSeqs))
	copy(out, st.receivedSeqs)
	return out
}

func (m *mockV2Server) isDeleted(streamID string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	st := m.streams[streamID]
	return st != nil && st.deleted
}

func (m *mockV2Server) receivedImageCount(streamID string) int {
	m.mu.Lock()
	defer m.mu.Unlock()
	st := m.streams[streamID]
	if st == nil {
		return 0
	}
	return len(st.receivedImages)
}

func (m *mockV2Server) synthAnswers(cfg span03.StreamConfig, seq uint64) []span03.Answer {
	answers := make([]span03.Answer, 0, len(cfg.Questions))
	for _, q := range cfg.Questions {
		switch q.Kind.Type {
		case span03.KindTypeYesNo:
			answers = append(answers, span03.Answer{
				Question:   q.ID,
				Value:      span03.ValueYesNo(true),
				Confidence: 0.92,
			})
		case span03.KindTypeCount:
			answers = append(answers, span03.Answer{
				Question:   q.ID,
				Value:      span03.ValueCount(float64(seq + 1)),
				Confidence: 0.88,
			})
		case span03.KindTypeChoice:
			choice := "unknown"
			if len(q.Kind.Choices) > 0 {
				choice = q.Kind.Choices[int(seq)%len(q.Kind.Choices)]
			}
			answers = append(answers, span03.Answer{
				Question:   q.ID,
				Value:      span03.ValueChoice(choice),
				Confidence: 0.91,
			})
		case span03.KindTypeMoment:
			answers = append(answers, span03.Answer{
				Question:   q.ID,
				Value:      span03.ValueMoment(seq == 0),
				Confidence: 0.95,
			})
		case span03.KindTypePoints:
			var hm *span03.Heatmap
			if q.Kind.Heatmap {
				hm = &span03.Heatmap{W: 2, H: 2, Cells: []byte{10, 20, 30, 40}}
			}
			answers = append(answers, span03.Answer{
				Question:   q.ID,
				Value:      span03.ValuePoints([]span03.Point{{X: 0.5, Y: 0.5, Score: 0.9}}),
				Confidence: 0.9,
				Heatmap:    hm,
			})
		case span03.KindTypeBoxes:
			var hm *span03.Heatmap
			if q.Kind.Heatmap {
				hm = &span03.Heatmap{W: 2, H: 2, Cells: []byte{1, 2, 3, 4}}
			}
			answers = append(answers, span03.Answer{
				Question:   q.ID,
				Value:      span03.ValueBoxes([]span03.Rect{{X0: 0.1, Y0: 0.2, X1: 0.5, Y1: 0.6, Score: 0.9}}),
				Confidence: 0.9,
				Heatmap:    hm,
			})
		}
	}
	return answers
}

func (m *mockV2Server) handleWS(conn *websocket.Conn, streamID, token string, clientAck uint64) {
	defer conn.Close()

	m.mu.Lock()
	st, ok := m.streams[streamID]
	if !ok || st.token != token {
		m.mu.Unlock()
		_ = conn.WriteControl(websocket.CloseMessage,
			websocket.FormatCloseMessage(4001, "unauthorized"), time.Now().Add(time.Second))
		return
	}
	cfg := st.config
	isReconnect := m.dropped.Load()
	m.mu.Unlock()

	if isReconnect && m.opts.closeOnReconnectCode != 0 {
		_ = conn.WriteControl(websocket.CloseMessage,
			websocket.FormatCloseMessage(m.opts.closeOnReconnectCode, "permanent auth failure"),
			time.Now().Add(time.Second))
		return
	}

	initialAck := uint64(0)
	if isReconnect {
		initialAck = m.opts.reconnectAckSeq
	}
	ackMsg, _ := json.Marshal(span03.ServerMsg{Type: "ack", Seq: initialAck})
	if err := conn.WriteMessage(websocket.TextMessage, ackMsg); err != nil {
		return
	}

	var imgSeq uint64
	for {
		mt, data, err := conn.ReadMessage()
		if err != nil {
			return
		}
		if mt == websocket.TextMessage {
			var cm span03.ClientMsg
			if json.Unmarshal(data, &cm) == nil && cm.Type == "end" {
				ended, _ := json.Marshal(span03.ServerMsg{Type: "ended", Reason: "client_ended", DurationS: 1.0})
				_ = conn.WriteMessage(websocket.TextMessage, ended)
				_ = conn.WriteControl(websocket.CloseMessage,
					websocket.FormatCloseMessage(websocket.CloseNormalClosure, "ended"),
					time.Now().Add(time.Second))
				return
			}
			continue
		}
		if mt != websocket.BinaryMessage {
			continue
		}

		var seq uint64
		if m.opts.imageMode {
			seq = imgSeq
			imgSeq++
			m.mu.Lock()
			copied := make([]byte, len(data))
			copy(copied, data)
			st.receivedImages = append(st.receivedImages, copied)
			st.receivedSeqs = append(st.receivedSeqs, seq)
			sCopy := seq
			st.lastSeqIn = &sCopy
			m.mu.Unlock()
		} else {
			decoded, err := span03.DecodeV2Frame(data)
			parsedSeq := decoded.Seq
			if err != nil {
				_ = conn.WriteControl(websocket.CloseMessage,
					websocket.FormatCloseMessage(4400, err.Error()),
					time.Now().Add(time.Second))
				return
			}
			seq = parsedSeq
			m.mu.Lock()
			st.receivedSeqs = append(st.receivedSeqs, seq)
			sCopy := seq
			st.lastSeqIn = &sCopy
			m.mu.Unlock()
		}

		if m.opts.dropOnceAfterSeq != nil && seq == *m.opts.dropOnceAfterSeq {
			if m.dropped.CompareAndSwap(false, true) {
				_ = conn.WriteControl(websocket.CloseMessage,
					websocket.FormatCloseMessage(1011, "simulated worker failover"),
					time.Now().Add(time.Second))
				return
			}
		}

		// Only emit results for seq >= clientAck (server never resends acked results).
		if seq < clientAck {
			continue
		}

		m.mu.Lock()
		sCopy := seq
		st.lastResultOut = &sCopy
		m.mu.Unlock()

		resMsg, _ := json.Marshal(span03.ServerMsg{
			Type:      "result",
			Seq:       seq,
			Answers:   m.synthAnswers(cfg, seq),
			LatencyMS: 14.5,
		})
		if err := conn.WriteMessage(websocket.TextMessage, resMsg); err != nil {
			return
		}
	}
}

func TestIntegrationFullStreamLifecycle(t *testing.T) {
	srv := startMockV2Server(mockV2Options{})
	defer srv.close()

	client, err := span03.NewClient("test-key", srv.srv.URL)
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}

	cfg := span03.NewStreamConfig(
		span03.Question{ID: "door", Text: "is the door open?", Kind: span03.KindYesNo()},
		span03.Question{ID: "people", Text: "how many people?", Kind: span03.KindCount()},
		span03.Question{ID: "light", Text: "what color is the light?", Kind: span03.KindChoice("red", "green")},
		span03.Question{ID: "spill", Text: "did a spill happen?", Kind: span03.KindMoment()},
		span03.Question{ID: "hands", Text: "where are the hands?", Kind: span03.KindPoints(true)},
		span03.Question{ID: "boxes", Text: "where are the boxes?", Kind: span03.KindBoxes(true)},
	)
	filters := map[string]span03.FilterOptions{
		"door":  {Debounce: span03.DebounceScalar(0.2)},
		"spill": {},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	stream, err := client.Connect(ctx, cfg, filters)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	if !strings.HasPrefix(stream.ID(), "str_mock_") {
		t.Fatalf("unexpected stream ID: %q", stream.ID())
	}

	kf := SyntheticVP9Keyframe(640, 360, []byte{1, 2, 3})
	delta := SyntheticVP9Delta([]byte{4, 5, 6})

	if seq, err := stream.SendVP9At(kf, 0); err != nil || seq != 0 {
		t.Fatalf("SendVP9(kf) = (%d, %v), want (0, nil)", seq, err)
	}
	if seq, err := stream.SendVP9At(delta, 235); err != nil || seq != 1 {
		t.Fatalf("SendVP9(delta1) = (%d, %v), want (1, nil)", seq, err)
	}
	for _, ts := range []uint64{235, 234} {
		if _, err := stream.SendVP9At(delta, ts); !errors.Is(err, span03.ErrInvalidConfig) {
			t.Fatalf("timestamp %d should fail before enqueue, got %v", ts, err)
		}
	}
	if seq, err := stream.SendVP9At(delta, 470); err != nil || seq != 2 {
		t.Fatalf("SendVP9(delta2) = (%d, %v), want (2, nil)", seq, err)
	}

	var results []*span03.FrameResult
	for i := 0; i < 3; i++ {
		r, err := stream.ReceiveResult(ctx)
		if err != nil {
			t.Fatalf("ReceiveResult(%d): %v", i, err)
		}
		results = append(results, r)
	}
	if results[2].T != 0.47 {
		t.Fatalf("unexpected elapsed time %v", results[2].T)
	}
	if results[0].Seq != 0 || results[2].Seq != 2 {
		t.Fatalf("unexpected seqs: %d..%d", results[0].Seq, results[2].Seq)
	}
	if len(results[0].Answers) != 6 {
		t.Fatalf("expected 6 answers, got %d", len(results[0].Answers))
	}

	foundHeatmap := false
	for _, ans := range results[0].Answers {
		if ans.Question == "hands" && ans.Heatmap != nil && len(ans.Heatmap.Cells) == 4 {
			foundHeatmap = true
		}
	}
	if !foundHeatmap {
		t.Fatalf("expected 4-byte heatmap on hands answer")
	}

	// Receive at least one semantic event via ReceiveEvent.
	ev, err := stream.ReceiveEvent(ctx)
	if err != nil {
		t.Fatalf("ReceiveEvent: %v", err)
	}
	if ev == nil || ev.Name == "" {
		t.Fatalf("expected non-empty event, got %+v", ev)
	}

	// Verify GET /v1/streams/{id}.
	status, err := client.GetStream(ctx, stream.ID())
	if err != nil {
		t.Fatalf("GetStream: %v", err)
	}
	if status.LastSeqIn == nil || *status.LastSeqIn != 2 {
		t.Fatalf("LastSeqIn = %v, want 2", status.LastSeqIn)
	}
	if status.LastResultOut == nil || *status.LastResultOut != 2 {
		t.Fatalf("LastResultOut = %v, want 2", status.LastResultOut)
	}

	// Verify Values, Events, and TimelineText.
	vals := stream.Values()
	if len(vals) != 2 {
		t.Fatalf("unexpected values for unconfigured questions: %v", vals)
	}
	if vals["door"] != true {
		t.Fatalf("Values()[door] = %v, want true", vals["door"])
	}
	if len(stream.Events()) == 0 {
		t.Fatalf("expected recorded events in stream.Events()")
	}
	timeline := stream.TimelineText()
	if !strings.Contains(timeline, "START  door=true") || !strings.Contains(timeline, "FIRED  spill") {
		t.Fatalf("unexpected TimelineText:\n%s", timeline)
	}

	if err := stream.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !srv.isDeleted(stream.ID()) {
		t.Fatalf("expected DELETE /v1/streams/%s to be called on Close", stream.ID())
	}
}

func TestIntegrationSendImageRawJPEGPath(t *testing.T) {
	srv := startMockV2Server(mockV2Options{imageMode: true})
	defer srv.close()

	client, err := span03.NewClient("test-key", srv.srv.URL)
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}

	cfg := span03.NewStreamConfig(
		span03.Question{ID: "door", Text: "is the door open?", Kind: span03.KindYesNo()},
		span03.Question{ID: "people", Text: "how many people?", Kind: span03.KindCount()},
	)
	filters := map[string]span03.FilterOptions{
		"door": {Debounce: span03.DebounceScalar(0.2)},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	stream, err := client.Connect(ctx, cfg, filters)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	// Raw JPEG bytes (not valid VP9!) must bypass VP9 header checks and flow to span-ingress.
	fakeJPEG := []byte{0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0xFF, 0xD9}
	if _, err := span03.ParseVP9Header(fakeJPEG); err == nil {
		t.Fatalf("fakeJPEG should not be valid VP9")
	}

	for i := uint64(0); i < 3; i++ {
		if i != 0 {
			time.Sleep(205 * time.Millisecond)
		}
		seq, err := stream.SendImage(fakeJPEG)
		if err != nil || seq != i {
			t.Fatalf("SendImage(%d) = (%d, %v), want (%d, nil)", i, seq, err, i)
		}
	}

	for i := uint64(0); i < 3; i++ {
		res, err := stream.ReceiveResult(ctx)
		if err != nil {
			t.Fatalf("ReceiveResult(%d): %v", i, err)
		}
		if res.Seq != i {
			t.Fatalf("res.Seq = %d, want %d", res.Seq, i)
		}
	}

	if got := srv.receivedImageCount(stream.ID()); got != 3 {
		t.Fatalf("server received %d raw images, want 3", got)
	}
	if vals := stream.Values(); vals["door"] != true {
		t.Fatalf("Values()[door] = %v, want true", vals["door"])
	}
	if !strings.Contains(stream.TimelineText(), "START  door=true") {
		t.Fatalf("expected door state in timeline, got:\n%s", stream.TimelineText())
	}

	if err := stream.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestIntegrationH4ReconnectReplayZeroDuplicates(t *testing.T) {
	dropAt := uint64(1)
	srv := startMockV2Server(mockV2Options{
		dropOnceAfterSeq: &dropAt,
		reconnectAckSeq:  0,
	})
	defer srv.close()

	client, err := span03.NewClient("test-key", srv.srv.URL)
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	cfg := span03.NewStreamConfig(
		span03.Question{ID: "door", Text: "is the door open?", Kind: span03.KindYesNo()},
	)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	stream, err := client.Connect(ctx, cfg, nil)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	sid := stream.ID()

	kf := SyntheticVP9Keyframe(640, 360, []byte{1})
	delta := SyntheticVP9Delta([]byte{2})

	if _, err := stream.SendVP9(kf); err != nil {
		t.Fatalf("SendVP9(0): %v", err)
	}
	r0, err := stream.ReceiveResult(ctx)
	if err != nil || r0.Seq != 0 {
		t.Fatalf("ReceiveResult(0) = (%+v, %v)", r0, err)
	}

	// seq 1 triggers 1011 drop; immediately queue seq 2 and seq 3 while reconnecting.
	if _, err := stream.SendVP9(delta); err != nil {
		t.Fatalf("SendVP9(1): %v", err)
	}
	time.Sleep(25 * time.Millisecond)
	if _, err := stream.SendVP9(delta); err != nil {
		t.Fatalf("SendVP9(2): %v", err)
	}
	if _, err := stream.SendVP9(delta); err != nil {
		t.Fatalf("SendVP9(3): %v", err)
	}

	got := make([]uint64, 0, 3)
	for i := 0; i < 3; i++ {
		r, err := stream.ReceiveResult(ctx)
		if err != nil {
			t.Fatalf("ReceiveResult(%d): %v", i+1, err)
		}
		got = append(got, r.Seq)
	}
	if got[0] != 1 || got[1] != 2 || got[2] != 3 {
		t.Fatalf("expected strictly monotonic results [1 2 3], got %v", got)
	}

	seen := srv.receivedSeqs(sid)
	var count2, count3 int
	for _, s := range seen {
		if s == 2 {
			count2++
		}
		if s == 3 {
			count3++
		}
	}
	// Server must have replayed from keyframe 0 and received seq 2 and seq 3 exactly once each!
	if count2 != 1 || count3 != 1 {
		t.Fatalf("seq 2 count=%d, seq 3 count=%d (server saw %v)", count2, count3, seen)
	}
	if len(seen) < 6 || seen[2] != 0 {
		t.Fatalf("expected keyframe-aligned replay from seq 0 after drop, server saw %v", seen)
	}

	if err := stream.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestIntegrationH5PermanentClose4001FailsFast(t *testing.T) {
	dropAt := uint64(0)
	srv := startMockV2Server(mockV2Options{
		dropOnceAfterSeq:     &dropAt,
		reconnectAckSeq:      0,
		closeOnReconnectCode: 4001,
	})
	defer srv.close()

	client, err := span03.NewClient("test-key", srv.srv.URL)
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	cfg := span03.NewStreamConfig(
		span03.Question{ID: "door", Text: "is the door open?", Kind: span03.KindYesNo()},
	)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	stream, err := client.Connect(ctx, cfg, nil)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	start := time.Now()
	kf := SyntheticVP9Keyframe(640, 360, []byte{1})
	if _, err := stream.SendVP9(kf); err != nil {
		t.Fatalf("SendVP9(0): %v", err)
	}

	_, err = stream.ReceiveResult(ctx)
	elapsed := time.Since(start)
	if err == nil {
		t.Fatalf("expected fatal 4001 error on reconnect, got nil")
	}
	var apiErr *span03.APIError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *span03.APIError, got %T: %v", err, err)
	}
	if apiErr.WSCode != 4001 || apiErr.Code != span03.ErrorCodeUnauthorized {
		t.Fatalf("expected WSCode=4001 Code=unauthorized, got %+v", apiErr)
	}
	// HoldSeconds is 60s; failing fast must complete in well under 3s.
	if elapsed > 3*time.Second {
		t.Fatalf("4001 close took %v (should fail fast without spinning)", elapsed)
	}

	if err := stream.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
}
