package span03_test

import (
	"context"
	"encoding/json"
	"errors"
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

func TestHTTPDiagnosticsOmitBaseURL(t *testing.T) {
	cause := errors.New("offline")
	httpClient := &http.Client{Transport: roundTripperFunc(func(*http.Request) (*http.Response, error) { return nil, cause })}
	client, err := span03.NewClient("test", "https://example.invalid/marker-base", span03.WithHTTPClient(httpClient))
	if err != nil {
		t.Fatal(err)
	}
	cfg := span03.NewStreamConfig(span03.Question{ID: "door", Text: "Open?", Kind: span03.KindYesNo()})
	_, err = client.CreateStream(context.Background(), cfg)
	if !errors.Is(err, cause) || !errors.Is(err, span03.ErrTransport) {
		t.Fatal("transport cause lost")
	}
	if strings.Contains(err.Error(), "marker-") {
		t.Fatal("HTTP error leaked the base URL")
	}
}

func TestInvalidResponseDiagnosticsOmitWireValues(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"hold_seconds":-1234567890,"last_seq_in":-1234567890}`))
	}))
	defer srv.Close()
	client, err := span03.NewClient("test", srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	cfg := span03.NewStreamConfig(span03.Question{ID: "door", Text: "Open?", Kind: span03.KindYesNo()})
	_, create := client.CreateStream(context.Background(), cfg)
	_, get := client.GetStream(context.Background(), "s")
	for _, failure := range []error{create, get} {
		if !errors.Is(failure, span03.ErrTransport) || strings.Contains(failure.Error(), "1234567890") {
			t.Errorf("unexpected response diagnostic: %v", failure)
		}
	}
}

func TestIncompleteCreateResponse(t *testing.T) {
	cfg := span03.NewStreamConfig(span03.Question{ID: "door", Text: "Open?", Kind: span03.KindYesNo()})
	for _, tc := range []struct {
		body    string
		deletes int32
	}{
		{"{}", 0},
		{`{"id":"s","ws_url":123,"token":"t"}`, 1},
		{`{"id":"s","ws_url":"wss://example.test","token":9}`, 1},
		{`{"id":"..","token":9}`, 0},
		{`{"id":123,"token":9}`, 0},
		{`{"id":"s",`, 0},
		{`{"id":"s"}`, 1},
		{`{"id":"s","token":"t","ws_url":null}`, 1},
	} {
		t.Run(tc.body, func(t *testing.T) {
			var deleted atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodDelete {
					if r.URL.Path != "/v1/streams/s" {
						t.Errorf("unexpected path %s", r.URL.Path)
					}
					deleted.Add(1)
					w.WriteHeader(503)
					return
				}
				w.WriteHeader(201)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()
			client, err := span03.NewClient("test", srv.URL)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := client.CreateStream(context.Background(), cfg); !errors.Is(err, span03.ErrTransport) {
				t.Fatalf("expected transport error, got %v", err)
			}
			if deleted.Load() != tc.deletes {
				t.Fatalf("DELETE count = %d", deleted.Load())
			}
		})
	}
}

func TestBaseURLPrecedence(t *testing.T) {
	t.Setenv("SPAN03_BASE_URL", "https://legacy.example")
	for _, tc := range []struct{ explicit, env, want string }{
		{"", "", "https://gateway.respan.ai"},
		{"", "  ", "https://gateway.respan.ai"},
		{"", " https://proxy.example/base/// ", "https://proxy.example/base"},
		{" ", "http://localhost:8000", "http://localhost:8000"},
		{" https://custom.example/ ", "https://proxy.example", "https://custom.example"},
	} {
		t.Setenv("RESPAN_GATEWAY_URL", tc.env)
		client, err := span03.NewClient("test-key", tc.explicit)
		if err != nil {
			t.Fatal(err)
		}
		if got := client.BaseURL(); got != tc.want {
			t.Errorf("explicit %q, env %q: got %q, want %q", tc.explicit, tc.env, got, tc.want)
		}
	}
}

// TestN1ReplayBufferMidGOPCaughtUpAckRetainsDeltas verifies:
//  1. After a caught-up server ack empties the buffer mid-GOP, subsequent delta frames
//     are still buffered and returned by FramesFrom.
//  2. Oversized single GOP eviction (by maxFrames or oversized single keyframe > maxBytes)
//     sets awaitingKeyframe so orphan deltas are skipped until a fresh keyframe arrives,
//     and totalBytes never violates maxBytes.
func TestN1ReplayBufferMidGOPCaughtUpAckRetainsDeltas(t *testing.T) {
	kf := SyntheticVP9Keyframe(640, 360, []byte{1, 2, 3})
	delta := SyntheticVP9Delta([]byte{4, 5, 6})

	t.Run("caught_up_server_ack_mid_gop_buffers_subsequent_deltas", func(t *testing.T) {
		buf := span03.NewReplayBuffer(1024*1024, 100)
		for i := uint64(0); i < 3; i++ {
			frame := delta
			if i == 0 {
				frame = kf
			}
			if seq, err := buf.Push(frame); err != nil || seq != i {
				t.Fatalf("Push(%d) = (%d, %v)", i, seq, err)
			}
		}
		// Server catches up and acks seq=3, emptying the buffer mid-GOP.
		buf.ApplyServerAck(3)
		if !buf.IsEmpty() {
			t.Fatalf("expected empty buffer after caught-up ApplyServerAck(3), got len=%d", buf.Len())
		}

		// Client pushes deltas 3 and 4; both MUST be retained in the replay buffer.
		if seq, err := buf.Push(delta); err != nil || seq != 3 {
			t.Fatalf("Push(delta 3) = (%d, %v)", seq, err)
		}
		if seq, err := buf.Push(delta); err != nil || seq != 4 {
			t.Fatalf("Push(delta 4) = (%d, %v)", seq, err)
		}

		if buf.Len() != 2 {
			t.Fatalf("expected 2 buffered deltas after caught-up ack, got %d", buf.Len())
		}
		frames := buf.FramesFrom(3)
		if len(frames) != 2 || frames[0].Seq != 3 || frames[1].Seq != 4 {
			t.Fatalf("FramesFrom(3) = %+v, want seqs [3, 4]", frames)
		}
	})

	t.Run("oversized_gop_eviction_skips_deltas_until_keyframe", func(t *testing.T) {
		buf := span03.NewReplayBuffer(1024*1024, 2)
		if _, err := buf.Push(kf); err != nil {
			t.Fatalf("Push(kf 0): %v", err)
		}
		if _, err := buf.Push(delta); err != nil {
			t.Fatalf("Push(delta 1): %v", err)
		}
		// Pushing delta 2 exceeds maxFrames=2 within a single GOP -> entire GOP evicted.
		if _, err := buf.Push(delta); err != nil {
			t.Fatalf("Push(delta 2): %v", err)
		}
		if !buf.IsEmpty() {
			t.Fatalf("expected empty buffer after oversized GOP eviction, got len=%d", buf.Len())
		}
		// Subsequent delta 3 must be skipped until a keyframe arrives.
		if seq, err := buf.Push(delta); err != nil || seq != 3 {
			t.Fatalf("Push(delta 3) = (%d, %v)", seq, err)
		}
		if !buf.IsEmpty() {
			t.Fatalf("expected delta 3 to be skipped while awaiting keyframe, got len=%d", buf.Len())
		}
		// Keyframe 4 clears awaitingKeyframe and resumes buffering.
		if seq, err := buf.Push(kf); err != nil || seq != 4 {
			t.Fatalf("Push(kf 4) = (%d, %v)", seq, err)
		}
		if seq, err := buf.Push(delta); err != nil || seq != 5 {
			t.Fatalf("Push(delta 5) = (%d, %v)", seq, err)
		}
		frames := buf.FramesFrom(0)
		if len(frames) != 2 || !frames[0].IsKeyframe || frames[0].Seq != 4 || frames[1].Seq != 5 {
			t.Fatalf("unexpected frames after recovery keyframe: %+v", frames)
		}
	})

	t.Run("oversized_single_keyframe_evicted_and_awaits_next_keyframe", func(t *testing.T) {
		// minBufferBytes is 64 KiB; create a keyframe larger than 64 KiB.
		const capBytes = 64 * 1024
		buf := span03.NewReplayBuffer(capBytes, 100)
		hugePayload := make([]byte, capBytes+1024)
		hugeKF := SyntheticVP9Keyframe(640, 360, hugePayload)

		if seq, err := buf.Push(hugeKF); err != nil || seq != 0 {
			t.Fatalf("Push(hugeKF 0) = (%d, %v)", seq, err)
		}
		if buf.TotalBytes() > capBytes || !buf.IsEmpty() {
			t.Fatalf("oversized single keyframe violated maxBytes: len=%d totalBytes=%d cap=%d", buf.Len(), buf.TotalBytes(), capBytes)
		}
		// Delta after evicted oversized keyframe must be skipped.
		if seq, err := buf.Push(delta); err != nil || seq != 1 {
			t.Fatalf("Push(delta 1) = (%d, %v)", seq, err)
		}
		if !buf.IsEmpty() {
			t.Fatalf("expected delta after oversized keyframe eviction to be skipped, got len=%d", buf.Len())
		}
		// Normal keyframe restores buffering.
		if seq, err := buf.Push(kf); err != nil || seq != 2 {
			t.Fatalf("Push(kf 2) = (%d, %v)", seq, err)
		}
		frames := buf.FramesFrom(0)
		if len(frames) != 1 || frames[0].Seq != 2 || !frames[0].IsKeyframe {
			t.Fatalf("unexpected frames after normal keyframe: %+v", frames)
		}
	})
}

// TestN1IntegrationDeltasReplayedAfterCaughtUpAck checks this end-to-end:
// server receives frames 0..2, sends ack=3 (emptying client's replay buffer mid-GOP),
// drops connection when client sends delta 3, and on reattach with ack=3 verifies
// deltas 3 and 4 are replayed and answered.
func TestN1IntegrationDeltasReplayedAfterCaughtUpAck(t *testing.T) {
	upgrader := websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}
	var (
		srvURL      string
		attachCount atomic.Int32
		mu          sync.Mutex
		reattachSeq []uint64
	)

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/streams", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusCreated)
		_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
			ID:          "str_n1",
			WSURL:       "ws" + strings.TrimPrefix(srvURL, "http") + "/v1/streams/str_n1/ws",
			Token:       "tok_n1",
			HoldSeconds: 10,
		})
	})
	mux.HandleFunc("/v1/streams/str_n1", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("/v1/streams/str_n1/ws", func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()

		attempt := attachCount.Add(1)
		initAck := uint64(0)
		if attempt > 1 {
			initAck = 3
		}
		ackMsg, _ := json.Marshal(span03.ServerMsg{Type: "ack", Seq: initAck})
		if err := conn.WriteMessage(websocket.TextMessage, ackMsg); err != nil {
			return
		}

		for {
			mt, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if mt == websocket.TextMessage {
				if strings.Contains(string(data), `"end"`) {
					ended, _ := json.Marshal(span03.ServerMsg{Type: "ended", Reason: "client_ended"})
					_ = conn.WriteMessage(websocket.TextMessage, ended)
					return
				}
				continue
			}
			if mt != websocket.BinaryMessage {
				continue
			}
			decoded, err := span03.DecodeV2Frame(data)
			seq := decoded.Seq
			if err != nil {
				return
			}
			if attempt == 1 && seq == 3 {
				// Drop connection right after seq=3 arrives without answering it.
				_ = conn.WriteControl(websocket.CloseMessage,
					websocket.FormatCloseMessage(1011, "drop after caught-up ack"),
					time.Now().Add(time.Second))
				return
			}
			if attempt > 1 {
				mu.Lock()
				reattachSeq = append(reattachSeq, seq)
				mu.Unlock()
			}
			res, _ := json.Marshal(span03.ServerMsg{
				Type: "result",
				Seq:  seq,
				Answers: []span03.Answer{
					{Question: "door", Value: span03.ValueYesNo(true), Confidence: 0.9},
				},
			})
			if err := conn.WriteMessage(websocket.TextMessage, res); err != nil {
				return
			}
			if attempt == 1 && seq == 2 {
				// Send caught-up ack=3 mid-GOP so client empties its replay buffer.
				caughtUp, _ := json.Marshal(span03.ServerMsg{Type: "ack", Seq: 3})
				_ = conn.WriteMessage(websocket.TextMessage, caughtUp)
			}
		}
	})

	srv := httptest.NewServer(mux)
	defer srv.Close()
	srvURL = srv.URL

	client, err := span03.NewClient("test-key", srv.URL)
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
	defer stream.Close(ctx)

	kf := SyntheticVP9Keyframe(640, 360, []byte{1})
	delta := SyntheticVP9Delta([]byte{2})

	if _, err := stream.SendVP9(kf); err != nil {
		t.Fatalf("SendVP9(0): %v", err)
	}
	if _, err := stream.SendVP9(delta); err != nil {
		t.Fatalf("SendVP9(1): %v", err)
	}
	if _, err := stream.SendVP9(delta); err != nil {
		t.Fatalf("SendVP9(2): %v", err)
	}
	for i := uint64(0); i < 3; i++ {
		r, err := stream.ReceiveResult(ctx)
		if err != nil || r.Seq != i {
			t.Fatalf("ReceiveResult(%d) = (%+v, %v)", i, r, err)
		}
	}

	// Wait until client has processed the caught-up server ack=3.
	deadline := time.Now().Add(2 * time.Second)
	for stream.ServerAck() < 3 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if stream.ServerAck() != 3 {
		t.Fatalf("expected ServerAck()==3 before pushing deltas 3 and 4, got %d", stream.ServerAck())
	}

	// Push deltas 3 and 4; seq 3 triggers a 1011 drop, so both 3 and 4 must be replayed on reconnect.
	if seq, err := stream.SendVP9(delta); err != nil || seq != 3 {
		t.Fatalf("SendVP9(3) = (%d, %v)", seq, err)
	}
	if seq, err := stream.SendVP9(delta); err != nil || seq != 4 {
		t.Fatalf("SendVP9(4) = (%d, %v)", seq, err)
	}

	for _, want := range []uint64{3, 4} {
		r, err := stream.ReceiveResult(ctx)
		if err != nil || r.Seq != want {
			t.Fatalf("ReceiveResult(%d) = (%+v, %v)", want, r, err)
		}
	}

	mu.Lock()
	gotReplayed := append([]uint64(nil), reattachSeq...)
	mu.Unlock()
	if len(gotReplayed) != 2 || gotReplayed[0] != 3 || gotReplayed[1] != 4 {
		t.Fatalf("expected server to receive replayed seqs [3, 4], got %v", gotReplayed)
	}
}

// TestN3CreateStreamIdempotencyAndSafeRetries verifies:
// 1. POST /v1/streams includes a random Idempotency-Key reused across retries.
// 2. Retries ONLY 429 and 503.
// 3. NEVER retries 500, 502, 504, or transport errors.
func TestN3CreateStreamIdempotencyAndSafeRetries(t *testing.T) {
	cfg := span03.NewStreamConfig(
		span03.Question{ID: "door", Text: "is the door open?", Kind: span03.KindYesNo()},
	)

	t.Run("retries_429_and_503_with_same_idempotency_key", func(t *testing.T) {
		var (
			mu       sync.Mutex
			keys     []string
			attempts int
		)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			attempts++
			cur := attempts
			keys = append(keys, r.Header.Get("Idempotency-Key"))
			mu.Unlock()

			switch cur {
			case 1:
				w.Header().Set("Retry-After", "0")
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte(`{"error":"no_room","message":"retry 429"}`))
			case 2:
				w.Header().Set("Retry-After", "0")
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"error":"service_unavailable","message":"retry 503"}`))
			default:
				w.WriteHeader(http.StatusCreated)
				_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
					ID:          "str_n3_ok",
					WSURL:       "ws://127.0.0.1/ws",
					Token:       "tok",
					HoldSeconds: 60,
				})
			}
		}))
		defer srv.Close()

		client, err := span03.NewClient("test-key", srv.URL)
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		resp, err := client.CreateStream(ctx, cfg)
		if err != nil {
			t.Fatalf("CreateStream failed after 429/503 retries: %v", err)
		}
		if resp.ID != "str_n3_ok" {
			t.Fatalf("resp.ID = %q, want str_n3_ok", resp.ID)
		}
		mu.Lock()
		defer mu.Unlock()
		if attempts != 3 {
			t.Fatalf("attempts = %d, want 3", attempts)
		}
		if len(keys[0]) != 32 {
			t.Fatalf("expected 32-char hex Idempotency-Key, got %q", keys[0])
		}
		if keys[1] != keys[0] || keys[2] != keys[0] {
			t.Fatalf("Idempotency-Key changed across retries: %v", keys)
		}
	})

	for _, status := range []int{http.StatusInternalServerError, http.StatusBadGateway, http.StatusGatewayTimeout} {
		status := status
		t.Run("never_retries_"+http.StatusText(status), func(t *testing.T) {
			var attempts atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				attempts.Add(1)
				w.WriteHeader(status)
				_, _ = w.Write([]byte(`{"error":"server_error","message":"ambiguous failure"}`))
			}))
			defer srv.Close()

			client, err := span03.NewClient("test-key", srv.URL)
			if err != nil {
				t.Fatalf("NewClient: %v", err)
			}
			_, err = client.CreateStream(context.Background(), cfg)
			if err == nil {
				t.Fatalf("expected error on HTTP %d, got nil", status)
			}
			var apiErr *span03.APIError
			if !errors.As(err, &apiErr) || apiErr.Status != status {
				t.Fatalf("expected APIError(%d), got %v", status, err)
			}
			if got := attempts.Load(); got != 1 {
				t.Fatalf("POST /v1/streams retried HTTP %d (%d attempts, want 1)", status, got)
			}
		})
	}

	t.Run("never_retries_transport_timeout", func(t *testing.T) {
		var attempts atomic.Int32
		rt := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			attempts.Add(1)
			return nil, context.DeadlineExceeded
		})
		hc := &http.Client{Transport: rt}
		client, err := span03.NewClient("test-key", "http://127.0.0.1:1", span03.WithHTTPClient(hc))
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		_, err = client.CreateStream(context.Background(), cfg)
		if !errors.Is(err, span03.ErrTransport) {
			t.Fatalf("expected ErrTransport, got %v", err)
		}
		if got := attempts.Load(); got != 1 {
			t.Fatalf("POST /v1/streams retried transport timeout (%d attempts, want 1)", got)
		}
	})
}

// TestN12CloseDeleteIsSingleFastBestEffort verifies Stream.Close() issues at most
// a single DELETE request (no retry loop on 503) and returns promptly.
func TestN12CloseDeleteIsSingleFastBestEffort(t *testing.T) {
	upgrader := websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}
	var (
		srvURL      string
		deleteCalls atomic.Int32
	)
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/streams", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusCreated)
		_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
			ID:          "str_n12",
			WSURL:       "ws" + strings.TrimPrefix(srvURL, "http") + "/v1/streams/str_n12/ws",
			Token:       "tok_n12",
			HoldSeconds: 60,
		})
	})
	mux.HandleFunc("/v1/streams/str_n12/ws", func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		ack, _ := json.Marshal(span03.ServerMsg{Type: "ack", Seq: 0})
		_ = conn.WriteMessage(websocket.TextMessage, ack)
		for {
			mt, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if mt == websocket.TextMessage && strings.Contains(string(data), `"end"`) {
				ended, _ := json.Marshal(span03.ServerMsg{Type: "ended", Reason: "client_ended"})
				_ = conn.WriteMessage(websocket.TextMessage, ended)
				return
			}
		}
	})
	mux.HandleFunc("/v1/streams/str_n12", func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodDelete {
			deleteCalls.Add(1)
			w.Header().Set("Retry-After", "5")
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":"service_unavailable","message":"busy"}`))
		}
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	srvURL = srv.URL

	client, err := span03.NewClient("test-key", srv.URL)
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	cfg := span03.NewStreamConfig(
		span03.Question{ID: "door", Text: "open?", Kind: span03.KindYesNo()},
	)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	stream, err := client.Connect(ctx, cfg, nil)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	start := time.Now()
	closeErr := stream.Close(ctx)
	elapsed := time.Since(start)

	if deleteCalls.Load() != 1 {
		t.Fatalf("expected 1 DELETE call on Close(), got %d", deleteCalls.Load())
	}
	if elapsed > 2*time.Second {
		t.Fatalf("Close() took %v on 503 DELETE (should not retry)", elapsed)
	}
	var apiErr *span03.APIError
	if !errors.As(closeErr, &apiErr) || apiErr.Status != http.StatusServiceUnavailable {
		t.Fatalf("expected Close() to return 503 APIError, got %v", closeErr)
	}
}

// TestN4IdleStreamSecondDropGetsFreshBudgetAndP3StillFails verifies BOTH:
// (a) ack_then_drop_loop still fails at hold_seconds.
// (b) an idle stream that stays open > hold_seconds after reattach still retries
//
//	cleanly on a second drop.
func TestN4IdleStreamSecondDropGetsFreshBudgetAndP3StillFails(t *testing.T) {
	t.Run("p3_ack_then_drop_loop_still_fails_at_hold_seconds", func(t *testing.T) {
		upgrader := websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}
		var srvURL string
		mux := http.NewServeMux()
		mux.HandleFunc("/v1/streams", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
				ID:          "str_p3",
				WSURL:       "ws" + strings.TrimPrefix(srvURL, "http") + "/v1/streams/str_p3/ws",
				Token:       "tok_p3",
				HoldSeconds: 1,
			})
		})
		mux.HandleFunc("/v1/streams/str_p3", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNoContent)
		})
		mux.HandleFunc("/v1/streams/str_p3/ws", func(w http.ResponseWriter, r *http.Request) {
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer conn.Close()
			ack, _ := json.Marshal(span03.ServerMsg{Type: "ack", Seq: 0})
			_ = conn.WriteMessage(websocket.TextMessage, ack)
			_ = conn.WriteControl(websocket.CloseMessage,
				websocket.FormatCloseMessage(1011, "immediate drop"),
				time.Now().Add(time.Second))
		})
		srv := httptest.NewServer(mux)
		defer srv.Close()
		srvURL = srv.URL

		client, err := span03.NewClient("test-key", srv.URL)
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		cfg := span03.NewStreamConfig(
			span03.Question{ID: "door", Text: "open?", Kind: span03.KindYesNo()},
		)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		start := time.Now()
		stream, err := client.Connect(ctx, cfg, nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		defer stream.Close(ctx)

		_, err = stream.ReceiveResult(ctx)
		elapsed := time.Since(start)
		if !errors.Is(err, span03.ErrTransport) {
			t.Fatalf("expected ErrTransport, got %v", err)
		}
		if elapsed > 3*time.Second {
			t.Fatalf("took %v with hold_seconds=1", elapsed)
		}
		if stream.State() != span03.StreamStateFailed {
			t.Fatalf("expected failed state, got %q", stream.State())
		}
	})

	t.Run("n4_idle_stream_open_past_hold_seconds_recovers_on_second_drop", func(t *testing.T) {
		upgrader := websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}
		var (
			srvURL      string
			attachCount atomic.Int32
		)
		thirdAttached := make(chan struct{})

		mux := http.NewServeMux()
		mux.HandleFunc("/v1/streams", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
				ID:          "str_n4",
				WSURL:       "ws" + strings.TrimPrefix(srvURL, "http") + "/v1/streams/str_n4/ws",
				Token:       "tok_n4",
				HoldSeconds: 1,
			})
		})
		mux.HandleFunc("/v1/streams/str_n4", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNoContent)
		})
		mux.HandleFunc("/v1/streams/str_n4/ws", func(w http.ResponseWriter, r *http.Request) {
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer conn.Close()

			attempt := attachCount.Add(1)
			ack, _ := json.Marshal(span03.ServerMsg{Type: "ack", Seq: 0})
			if err := conn.WriteMessage(websocket.TextMessage, ack); err != nil {
				return
			}

			switch attempt {
			case 1:
				// First drop quickly after initial attach.
				time.Sleep(20 * time.Millisecond)
				_ = conn.WriteControl(websocket.CloseMessage,
					websocket.FormatCloseMessage(1011, "first drop"),
					time.Now().Add(time.Second))
				return
			case 2:
				// Stay open and idle for > hold_seconds (1.2s > 1s), then drop a second time!
				time.Sleep(1200 * time.Millisecond)
				_ = conn.WriteControl(websocket.CloseMessage,
					websocket.FormatCloseMessage(1011, "second drop after healthy idle"),
					time.Now().Add(time.Second))
				return
			default:
				// Third attach succeeds and processes frames normally.
				select {
				case <-thirdAttached:
				default:
					close(thirdAttached)
				}
				for {
					mt, data, err := conn.ReadMessage()
					if err != nil {
						return
					}
					if mt == websocket.BinaryMessage {
						decoded, err := span03.DecodeV2Frame(data)
						seq := decoded.Seq
						if err != nil {
							return
						}
						res, _ := json.Marshal(span03.ServerMsg{
							Type: "result",
							Seq:  seq,
							Answers: []span03.Answer{
								{Question: "door", Value: span03.ValueYesNo(true), Confidence: 0.9},
							},
						})
						if err := conn.WriteMessage(websocket.TextMessage, res); err != nil {
							return
						}
					} else if mt == websocket.TextMessage && strings.Contains(string(data), `"end"`) {
						ended, _ := json.Marshal(span03.ServerMsg{Type: "ended", Reason: "client_ended"})
						_ = conn.WriteMessage(websocket.TextMessage, ended)
						return
					}
				}
			}
		})
		srv := httptest.NewServer(mux)
		defer srv.Close()
		srvURL = srv.URL

		client, err := span03.NewClient("test-key", srv.URL)
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		cfg := span03.NewStreamConfig(
			span03.Question{ID: "door", Text: "open?", Kind: span03.KindYesNo()},
		)
		ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
		defer cancel()

		stream, err := client.Connect(ctx, cfg, nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		defer stream.Close(ctx)

		select {
		case <-thirdAttached:
		case <-time.After(4 * time.Second):
			t.Fatalf("idle stream did not reconnect on second drop (state=%q err=%v attaches=%d)",
				stream.State(), stream.Err(), attachCount.Load())
		}

		// Verify the stream is healthy and processes frames on the third connection.
		kf := SyntheticVP9Keyframe(640, 360, []byte{1})
		if _, err := stream.SendVP9(kf); err != nil {
			t.Fatalf("SendVP9(0) after second reconnect: %v", err)
		}
		res, err := stream.ReceiveResult(ctx)
		if err != nil || res.Seq != 0 {
			t.Fatalf("ReceiveResult(0) after second reconnect = (%+v, %v)", res, err)
		}
	})
}

func TestServerErrorsDoNotRetryAsHTTPResponses(t *testing.T) {
	for _, code := range []string{"server_error", "no_room", "internal_error"} {
		_, err := span03.ParseServerMsg([]byte(`{"type":"error","code":"` + code + `"}`))
		var api *span03.APIError
		if !errors.As(err, &api) || api.Retryable() {
			t.Fatalf("expected terminal server error for %s, got %v", code, err)
		}
	}
}

func TestN7ForwardCompatibleUnknownServerMsg(t *testing.T) {
	t.Run("parse_unknown_vs_malformed", func(t *testing.T) {
		for _, raw := range []string{
			`{"type":"stats","gpu_ms":4.2}`,
			`{"type":"status","state":"warming"}`,
		} {
			msg, err := span03.ParseServerMsg([]byte(raw))
			if err != nil {
				t.Fatalf("ParseServerMsg(%s) unexpected error: %v", raw, err)
			}
			if msg.Type != span03.ServerMsgTypeUnknown {
				t.Fatalf("ParseServerMsg(%s).Type = %q, want %q", raw, msg.Type, span03.ServerMsgTypeUnknown)
			}
		}

		invalidPayloads := []string{
			`{not json`,
			`null`,
			`[]`,
			`"hello"`,
			`{}`,
			`{"type":null}`,
			`{"type":123}`,
			`{"type":""}`,
			`{"type":"   "}`,
			`{"type":"ack"}`,
			`{"type":"ack","seq":"bad"}`,
			`{"type":"result","seq":0,"answers":"bad"}`,
			`{"type":"ended","duration_s":"bad"}`,
		}
		for _, raw := range invalidPayloads {
			msg, err := span03.ParseServerMsg([]byte(raw))
			if !errors.Is(err, span03.ErrProtocol) {
				t.Fatalf("ParseServerMsg(%s) = (%+v, %v), want ErrProtocol", raw, msg, err)
			}
		}
	})

	t.Run("stream_ignores_stats_message_and_stays_open", func(t *testing.T) {
		upgrader := websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}
		var srvURL string
		mux := http.NewServeMux()
		mux.HandleFunc("/v1/streams", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
				ID:          "str_n7",
				WSURL:       "ws" + strings.TrimPrefix(srvURL, "http") + "/v1/streams/str_n7/ws",
				Token:       "tok_n7",
				HoldSeconds: 10,
			})
		})
		mux.HandleFunc("/v1/streams/str_n7", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNoContent)
		})
		mux.HandleFunc("/v1/streams/str_n7/ws", func(w http.ResponseWriter, r *http.Request) {
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer conn.Close()

			ack, _ := json.Marshal(span03.ServerMsg{Type: "ack", Seq: 0})
			_ = conn.WriteMessage(websocket.TextMessage, ack)
			// Send an unknown forward-compatible stats message right after ack.
			_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"stats","gpu_ms":4.2}`))

			for {
				mt, data, err := conn.ReadMessage()
				if err != nil {
					return
				}
				if mt == websocket.BinaryMessage {
					decoded, err := span03.DecodeV2Frame(data)
					seq := decoded.Seq
					if err != nil {
						return
					}
					// Send another unknown message before each result.
					_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"stats","gpu_ms":4.2}`))
					res, _ := json.Marshal(span03.ServerMsg{
						Type: "result",
						Seq:  seq,
						Answers: []span03.Answer{
							{Question: "door", Value: span03.ValueYesNo(true), Confidence: 0.9},
						},
					})
					if err := conn.WriteMessage(websocket.TextMessage, res); err != nil {
						return
					}
				} else if mt == websocket.TextMessage && strings.Contains(string(data), `"end"`) {
					ended, _ := json.Marshal(span03.ServerMsg{Type: "ended", Reason: "client_ended"})
					_ = conn.WriteMessage(websocket.TextMessage, ended)
					return
				}
			}
		})
		srv := httptest.NewServer(mux)
		defer srv.Close()
		srvURL = srv.URL

		client, err := span03.NewClient("test-key", srv.URL)
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		cfg := span03.NewStreamConfig(
			span03.Question{ID: "door", Text: "open?", Kind: span03.KindYesNo()},
		)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		stream, err := client.Connect(ctx, cfg, nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}

		kf := SyntheticVP9Keyframe(640, 360, []byte{1})
		if _, err := stream.SendVP9(kf); err != nil {
			t.Fatalf("SendVP9(0): %v", err)
		}
		res, err := stream.ReceiveResult(ctx)
		if err != nil || res.Seq != 0 {
			t.Fatalf("ReceiveResult(0) = (%+v, %v)", res, err)
		}
		if stream.State() != span03.StreamStateOpen || stream.Err() != nil {
			t.Fatalf("expected open/nil, got State=%q Err=%v", stream.State(), stream.Err())
		}
		if err := stream.Close(ctx); err != nil {
			t.Fatalf("Close: %v", err)
		}
	})
}

// TestN16CloseDuringReconnectStopsCleanly verifies calling Close() while a stream
// is actively reconnecting terminates promptly in StreamStateClosed.
func TestN16CloseDuringReconnectStopsCleanly(t *testing.T) {
	upgrader := websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}
	var (
		srvURL      string
		attachCount atomic.Int32
	)
	reconnectingCh := make(chan struct{})

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/streams", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusCreated)
		_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
			ID:          "str_n16",
			WSURL:       "ws" + strings.TrimPrefix(srvURL, "http") + "/v1/streams/str_n16/ws",
			Token:       "tok_n16",
			HoldSeconds: 30,
		})
	})
	mux.HandleFunc("/v1/streams/str_n16", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("/v1/streams/str_n16/ws", func(w http.ResponseWriter, r *http.Request) {
		attempt := attachCount.Add(1)
		if attempt > 1 {
			// Stall reattach upgrade attempts to hold client in reconnecting state.
			select {
			case <-reconnectingCh:
			default:
				close(reconnectingCh)
			}
			select {
			case <-r.Context().Done():
			case <-time.After(5 * time.Second):
			}
			return
		}
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		ack, _ := json.Marshal(span03.ServerMsg{Type: "ack", Seq: 0})
		_ = conn.WriteMessage(websocket.TextMessage, ack)
		// Drop right after initial ack to put client into reconnecting.
		time.Sleep(15 * time.Millisecond)
		_ = conn.WriteControl(websocket.CloseMessage,
			websocket.FormatCloseMessage(1011, "trigger reconnect"),
			time.Now().Add(time.Second))
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	srvURL = srv.URL

	client, err := span03.NewClient("test-key", srv.URL)
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	cfg := span03.NewStreamConfig(
		span03.Question{ID: "door", Text: "open?", Kind: span03.KindYesNo()},
	)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	stream, err := client.Connect(ctx, cfg, nil)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	// Wait until the stream is in the middle of a stalled reconnect dial.
	select {
	case <-reconnectingCh:
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for reconnect attempt")
	}

	start := time.Now()
	if err := stream.Close(ctx); err != nil {
		t.Fatalf("Close during reconnect: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("Close() during stalled reconnect took %v", elapsed)
	}
	if stream.State() != span03.StreamStateClosed {
		t.Fatalf("State() after Close = %q, want closed", stream.State())
	}
}

func TestCreateStreamRejectsNullHoldSeconds(t *testing.T) {
	var created span03.CreateStreamResponse
	if err := json.Unmarshal([]byte(`{"id":"s","hold_seconds":null}`), &created); err == nil {
		t.Fatal("null hold_seconds accepted")
	}
}

func TestCreateStreamAcceptsDecimalHoldSeconds(t *testing.T) {
	var created span03.CreateStreamResponse
	if err := json.Unmarshal([]byte(`{"id":"s","ws_url":"ws://localhost","token":"mock","hold_seconds":1.9}`), &created); err != nil || created.HoldSeconds != 1.9 || created.ID != "s" {
		t.Fatalf("create response %v %v", created, err)
	}
}
