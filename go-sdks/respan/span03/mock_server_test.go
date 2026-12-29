package span03_test

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	span03 "github.com/respanai/respan/go-sdks/respan/span03"
)

type sharedMockServer struct {
	cmd *exec.Cmd
	url string
}

func startSharedMockServer(t *testing.T) *sharedMockServer {
	t.Helper()
	serverPath := filepath.Join("..", "..", "..", "tests", "models", "spec", "mock-server", "server.mjs")
	cmd := exec.Command("node", serverPath, "--port", "0")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("stdout pipe: %v", err)
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		t.Fatalf("stderr pipe: %v", err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatalf("start node mock server: %v", err)
	}

	readyCh := make(chan string, 1)
	errCh := make(chan error, 1)
	go func() {
		scanner := bufio.NewScanner(stdout)
		for scanner.Scan() {
			line := scanner.Text()
			if strings.HasPrefix(line, "READY ") {
				readyCh <- strings.TrimPrefix(line, "READY ")
				return
			}
		}
		errBytes, _ := io.ReadAll(stderr)
		errCh <- fmt.Errorf("mock server exited before READY: %s", string(errBytes))
	}()

	var readyJSON string
	select {
	case readyJSON = <-readyCh:
	case err := <-errCh:
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatal(err)
	case <-time.After(10 * time.Second):
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatal("timed out waiting for mock server READY")
	}

	var info struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal([]byte(readyJSON), &info); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("parse READY json %q: %v", readyJSON, err)
	}

	ms := &sharedMockServer{cmd: cmd, url: info.URL}
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	})
	return ms
}

type mockInspect struct {
	DeleteAttempts int      `json:"delete_attempts"`
	ID             string   `json:"id"`
	Scenario       string   `json:"scenario"`
	AttachCount    int      `json:"attach_count"`
	ServerAck      uint64   `json:"server_ack"`
	AttachAcks     []uint64 `json:"attach_acks"`
	ClientMessages []struct {
		Type string `json:"type"`
		Seq  uint64 `json:"seq"`
	} `json:"client_messages"`
	ClientAck                  uint64   `json:"client_ack"`
	ReceivedSeqs               []uint64 `json:"received_seqs"`
	DuplicateSeqs              []uint64 `json:"duplicate_seqs"`
	PostReconnectDuplicateSeqs []uint64 `json:"post_reconnect_duplicate_seqs"`
	OutOfOrderSeqs             []any    `json:"out_of_order_seqs"`
	VP9Errors                  []any    `json:"vp9_errors"`
	Deleted                    bool     `json:"deleted"`
	Status                     string   `json:"status"`
}

func (ms *sharedMockServer) inspect(t *testing.T, streamID string) mockInspect {
	t.Helper()
	resp, err := http.Get(ms.url + "/_inspect/" + streamID)
	if err != nil {
		t.Fatalf("inspect %s: %v", streamID, err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 {
		t.Fatalf("inspect %s status %d: %s", streamID, resp.StatusCode, string(body))
	}
	var out mockInspect
	if err := json.Unmarshal(body, &out); err != nil {
		t.Fatalf("unmarshal inspect: %v", err)
	}
	return out
}

func (ms *sharedMockServer) reset(t *testing.T) {
	t.Helper()
	resp, err := http.Post(ms.url+"/_reset", "application/json", nil)
	if err != nil {
		t.Fatalf("reset mock server: %v", err)
	}
	_ = resp.Body.Close()
}

func TestSharedMockServerScenarios(t *testing.T) {
	ms := startSharedMockServer(t)
	kf := SyntheticVP9Keyframe(640, 360, []byte{1, 2, 3})
	delta := SyntheticVP9Delta([]byte{4, 5, 6})

	newClient := func(t *testing.T) *span03.Client {
		t.Helper()
		c, err := span03.NewClient("test-key", ms.url)
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		return c
	}

	scenarioCfg := func(scenario string, extraMeta map[string]any, qs ...span03.Question) span03.StreamConfig {
		if len(qs) == 0 {
			qs = []span03.Question{
				{ID: "door", Text: "is the door open?", Kind: span03.KindYesNo()},
				{ID: "people", Text: "how many people?", Kind: span03.KindCount()},
			}
		}
		meta := map[string]any{"scenario": scenario}
		for k, v := range extraMeta {
			meta[k] = v
		}
		cfg := span03.NewStreamConfig(qs...)
		cfg.Metadata = meta
		return cfg
	}

	t.Run("watch_shorthand", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		c := newClient(t)
		source := ms.url + "/source/clip.mp4"
		var count uint64
		err := c.Watch(ctx, source, "Is anyone here?", func(r *span03.FrameResult) error {
			if r.Seq != count || r.T != float64(count)/5 || r.LatencyMS != 3.5 || len(r.Answers) != 1 ||
				r.Answers[0].Question != "q1" || r.Answers[0].Value.Type != span03.KindTypeYesNo || r.Answers[0].Value.Bool != (count > 0) {
				t.Fatalf("unexpected result: %+v", r)
			}
			count++
			return nil
		})
		if err != nil || count != 5 {
			t.Fatalf("Watch returned %d results: %v", count, err)
		}

		stop := errors.New("stop")
		err = c.WatchWithOptions(ctx, source, span03.Count("People?"), span03.WatchOptions{}, func(r *span03.FrameResult) error {
			if len(r.Answers) != 1 || r.Answers[0].Value.Count != 1 {
				t.Fatalf("unexpected count: %+v", r)
			}
			return stop
		})
		if !errors.Is(err, stop) {
			t.Fatalf("WatchWithOptions: %v", err)
		}

		qs := []span03.Question{span03.Count("People?"), span03.YesNo("Open?").WithID("q1")}
		next := func() ([]byte, error) { return []byte("BMFixture"), nil }
		err = c.WatchImages(ctx, next, qs, func(r *span03.FrameResult) error {
			if len(r.Answers) != 2 || r.Answers[0].Question != "q2" || r.Answers[1].Question != "q1" {
				t.Fatalf("unexpected answers: %+v", r)
			}
			return stop
		})
		if !errors.Is(err, stop) || qs[0].ID != "" {
			t.Fatalf("WatchImages: %+v, %v", qs, err)
		}
	})

	t.Run("watch_video", func(t *testing.T) {
		path := os.Getenv("RESPAN_WATCH_VIDEO")
		if path == "" {
			t.Skip("set RESPAN_WATCH_VIDEO to tests/models/spec/mock-server/test.mp4")
		}
		c := newClient(t)
		var count uint64
		err := c.Watch(context.Background(), path, scenarioCfg("normal", nil), func(result *span03.FrameResult) error {
			if result.Seq != count || result.T != float64(count)/5 || len(result.Answers) == 0 {
				t.Fatalf("unexpected result: %+v", result)
			}
			count++
			return nil
		})
		if err != nil || count != 5 {
			t.Fatalf("Watch returned %d results: %v", count, err)
		}
		stop := errors.New("stop")
		err = c.Watch(context.Background(), path, scenarioCfg("normal", nil), func(*span03.FrameResult) error { return stop })
		if !errors.Is(err, stop) {
			t.Fatalf("Watch: %v", err)
		}
	})

	t.Run("watch_sources", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		c := newClient(t)
		for name, n := range map[string]int{"live.ts": 2, "photo.jpg": 1, "camera.mjpg": 2, "clip.mp4": 5, "live.m3u8": 2, "init.m3u8": 2, "master.m3u8": 2} {
			count := 0
			err := c.Watch(ctx, ms.url+"/source/"+name, scenarioCfg("normal", nil), func(result *span03.FrameResult) error {
				if result.Seq != uint64(count) || len(result.Answers) == 0 {
					t.Fatalf("%s: invalid result: %+v", name, result)
				}
				count++
				return nil
			})
			if err != nil || count != n {
				t.Errorf("%s: got %d results, err=%v", name, count, err)
			}
		}
		large := scenarioCfg("normal", nil)
		large.Model = "mock:large"
		received := 0
		if err := c.Watch(ctx, ms.url+"/source/clip.mp4", large, func(*span03.FrameResult) error { received++; return nil }); err != nil || received != 5 {
			t.Errorf("HTTP 413 fallback got %d results: %v", received, err)
		}
		// A numbered drop stands for frame 2: skip it and read on to ended.
		for _, model := range []string{"mock:dropped", "mock:large-dropped"} {
			cfg := scenarioCfg("normal", nil)
			cfg.Model = model
			var seqs []uint64
			err := c.Watch(ctx, ms.url+"/source/clip.mp4", cfg, func(r *span03.FrameResult) error { seqs = append(seqs, r.Seq); return nil })
			if err != nil || fmt.Sprint(seqs) != "[0 1 3 4]" {
				t.Errorf("%s: got %v, err=%v", model, seqs, err)
			}
		}
		legacy := scenarioCfg("normal", nil)
		legacy.Model = "mock:legacy"
		if err := c.Watch(ctx, ms.url+"/source/live.m3u8", legacy, func(*span03.FrameResult) error { t.Fatal("sent compressed packet without negotiation"); return nil }); !errors.Is(err, span03.ErrProtocol) {
			t.Fatalf("legacy gateway: %v", err)
		}
		path := os.Getenv("RESPAN_WATCH_VIDEO")
		if path == "" {
			return
		}
		for _, model := range []string{"mock:truncated", "mock:error", "mock:large"} {
			cfg := scenarioCfg("normal", nil)
			cfg.Model = model
			count := 0
			err := c.Watch(ctx, path, cfg, func(*span03.FrameResult) error { count++; return nil })
			if count != 5 || (err == nil) != (model == "mock:large") {
				t.Errorf("%s: got %d results, err=%v", model, count, err)
			}
		}
	})

	t.Run("watch_input_window", func(t *testing.T) {
		c := newClient(t)
		for _, model := range []string{"mock:window", "mock:single", "mock:bad-window"} {
			cfg := scenarioCfg("normal", nil)
			cfg.Model = model
			ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
			count := 0
			err := c.Watch(ctx, ms.url+"/source/live.m3u8", cfg, func(*span03.FrameResult) error { count++; return nil })
			cancel()
			if model == "mock:bad-window" {
				if !errors.Is(err, span03.ErrProtocol) || count != 0 {
					t.Errorf("invalid window: %d results, %v", count, err)
				}
			} else if err != nil || count != 2 {
				t.Errorf("%s: %d results, %v", model, count, err)
			}
		}
	})
	t.Run("watch_delayed_result", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		cfg := scenarioCfg("normal", nil)
		cfg.Model = "mock:delayed"
		stop := errors.New("stop")
		err := newClient(t).Watch(ctx, ms.url+"/source/stalled.ts", cfg, func(*span03.FrameResult) error { return stop })
		if !errors.Is(err, stop) {
			t.Fatalf("result blocked by pending input: %v", err)
		}
	})

	t.Run("watch_sparse_images", func(t *testing.T) {
		for question, want := range map[string]int{"sparse-watch": 1, "silent-watch": 0} {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			sent, received := 0, 0
			err := newClient(t).WatchImages(ctx, func() ([]byte, error) {
				if sent == 3 {
					return nil, io.EOF
				}
				sent++
				return []byte("BMFixture"), nil
			}, question, func(r *span03.FrameResult) error {
				if r.Seq != 0 || r.ClientSeq == nil || *r.ClientSeq != 2 {
					return errors.New("incorrect input mapping")
				}
				received++
				return nil
			})
			cancel()
			if err != nil || sent != 3 || received != want {
				t.Fatalf("%s: sent %d, received %d: %v", question, sent, received, err)
			}
		}
	})

	t.Run("watch_stalled_mjpeg", func(t *testing.T) {
		src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "multipart/x-mixed-replace; boundary=frame")
			_, _ = io.WriteString(w, "--frame\r\nContent-Type: image/jpeg\r\n\r\n\xff\xd8\xfffixture\r\n--frame\r\n")
			w.(http.Flusher).Flush()
			<-r.Context().Done()
		}))
		defer src.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		stop := errors.New("stop")
		err := newClient(t).Watch(ctx, src.URL, "Here?", func(*span03.FrameResult) error { return stop })
		if !errors.Is(err, stop) {
			t.Fatalf("callback blocked by pending image read: %v", err)
		}
	})

	t.Run("watch_images", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		c := newClient(t)
		cfg := scenarioCfg("normal", nil)
		images := []string{"GIF89aFixture", "BMFixture", "II*\x00Fixture", "MM\x00*Fixture", "\x00\x00\x00\x18ftypavif", "\x00\x00\x00\x18ftypheic", "RIFFxxxxWEBP", "\x89PNG\r\n\x1a\n"}
		sent, received := 0, 0
		err := c.WatchImages(ctx, func() ([]byte, error) {
			if sent == len(images) {
				return nil, io.EOF
			}
			sent++
			return []byte(images[sent-1]), nil
		}, cfg, func(*span03.FrameResult) error { received++; return nil })
		if err != nil || received != len(images) {
			t.Fatalf("received %d: %v", received, err)
		}
		gif := filepath.Join(t.TempDir(), "animation.bin")
		if err = os.WriteFile(gif, []byte(images[0]), 0600); err != nil {
			t.Fatal(err)
		}
		count := 0
		err = c.Watch(ctx, gif, cfg, func(*span03.FrameResult) error { count++; return nil })
		if err != nil || count != 5 {
			t.Fatalf("GIF did not use video upload: %d results: %v", count, err)
		}
	})

	t.Run("watch_media", func(t *testing.T) {
		if os.Getenv("RESPAN_RTSP_TEST") != "1" {
			t.Skip("requires GStreamer capture worker")
		}
		ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
		defer cancel()
		c := newClient(t)
		resp, err := http.Get(ms.url + "/source/rtsp")
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		url, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatal(err)
		}
		for _, codec := range []string{"h264", "h265", "mjpeg"} {
			count := 0
			err := c.Watch(ctx, strings.Replace(string(url), "/h264", "/"+codec, 1), scenarioCfg("normal", nil), func(*span03.FrameResult) error { count++; return nil })
			if err != nil || count != 2 {
				t.Errorf("%s: got %d results, err=%v", codec, count, err)
			}
		}
		stop := errors.New("received local camera frame")
		err = c.WatchWithOptions(ctx, string(url), scenarioCfg("normal", nil), span03.WatchOptions{EncodeLocally: true}, func(*span03.FrameResult) error { return stop })
		if !errors.Is(err, stop) {
			t.Fatalf("local camera VP9: %v", err)
		}
		if path := os.Getenv("RESPAN_WATCH_VIDEO"); path != "" {
			count := 0
			err := c.WatchWithOptions(ctx, path, scenarioCfg("normal", nil), span03.WatchOptions{EncodeLocally: true}, func(result *span03.FrameResult) error {
				if result.T != float64(count)/5 {
					t.Errorf("expected sample %d, got t=%f", count, result.T)
				}
				count++
				return nil
			})
			if err != nil || count != 5 {
				t.Errorf("local VP9: got %d results, err=%v", count, err)
			}
		}
	})

	t.Run("cancel_stalled_drain", func(t *testing.T) {
		stream, err := newClient(t).Connect(context.Background(), scenarioCfg("stall_during_drain", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		start := time.Now()
		if err := stream.Close(ctx); !errors.Is(err, context.Canceled) {
			t.Fatalf("Close: %v", err)
		}
		if stream.State() == span03.StreamStateClosing || time.Since(start) > 2*time.Second {
			t.Fatalf("Close returned with state %v after %v", stream.State(), time.Since(start))
		}
		if n := ms.inspect(t, stream.ID()).DeleteAttempts; n != 1 {
			t.Fatalf("DELETE attempts = %d", n)
		}
	})

	t.Run("cancel_during_cleanup", func(t *testing.T) {
		ms.reset(t)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		transport := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			if req.Method == http.MethodDelete {
				cancel()
			}
			return http.DefaultTransport.RoundTrip(req)
		})
		c, err := span03.NewClient("test", ms.url, span03.WithHTTPClient(&http.Client{Transport: transport}))
		if err != nil {
			t.Fatal(err)
		}
		stream, err := c.Connect(ctx, scenarioCfg("normal", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := stream.Close(ctx); err != nil {
			t.Fatal(err)
		}
		if n := ms.inspect(t, stream.ID()).DeleteAttempts; n != 1 {
			t.Fatalf("close attempts = %d", n)
		}
	})

	t.Run("invalid_status", func(t *testing.T) {
		c := newClient(t)
		for _, id := range []string{"bad_null", "bad_array", "bad_string", "bad_json"} {
			_, err := c.GetStream(context.Background(), id)
			if !errors.Is(err, span03.ErrTransport) || strings.Contains(err.Error(), "marker-") {
				t.Errorf("invalid status for %s: %v", id, err)
			}
		}
	})

	t.Run("invalid_stream_id", func(t *testing.T) {
		c := newClient(t)
		for _, id := range []string{"", " ", ".", ".."} {
			if err := c.DeleteStream(context.Background(), id); !errors.Is(err, span03.ErrInvalidConfig) {
				t.Errorf("DELETE %q: %v", id, err)
			}
			if _, err := c.GetStream(context.Background(), id); !errors.Is(err, span03.ErrInvalidConfig) {
				t.Errorf("GET %q: %v", id, err)
			}
		}
	})

	t.Run("redirect_delete", func(t *testing.T) {
		ms.reset(t)
		c := newClient(t)
		injected := &http.Client{Timeout: 3 * time.Second}
		custom, err := span03.NewClient("test-key", ms.url, span03.WithHTTPClient(injected))
		if err != nil {
			t.Fatal(err)
		}
		for _, client := range []*span03.Client{c, custom} {
			for scenario, status := range map[string]int{"redirect_delete": 307, "redirect_get": 303} {
				created, err := client.CreateStream(context.Background(), scenarioCfg(scenario, nil))
				if err != nil {
					t.Fatal(err)
				}
				err = client.DeleteStream(context.Background(), created.ID)
				var api *span03.APIError
				if !errors.As(err, &api) || api.Status != status {
					t.Fatalf("expected HTTP %d, got %v", status, err)
				}
				if n := ms.inspect(t, created.ID).DeleteAttempts; n != 1 {
					t.Fatalf("redirected DELETE attempts = %d", n)
				}
			}
		}
		if injected.CheckRedirect != nil {
			t.Fatal("caller-owned HTTP client was modified")
		}
	})

	t.Run("stall_delete_body", func(t *testing.T) {
		ms.reset(t)
		c := newClient(t)
		cfg := scenarioCfg("stall_delete_body", nil)
		created, err := c.CreateStream(context.Background(), cfg)
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		if err := c.DeleteStream(ctx, created.ID); err != nil {
			t.Fatal(err)
		}
		if n := ms.inspect(t, created.ID).DeleteAttempts; n != 1 {
			t.Fatalf("DELETE attempts = %d", n)
		}
		stream, err := c.Connect(context.Background(), cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := stream.Close(context.Background()); err != nil {
			t.Fatal(err)
		}
		if n := ms.inspect(t, stream.ID()).DeleteAttempts; n != 1 {
			t.Fatalf("close attempts = %d", n)
		}
	})

	t.Run("malformed_create", func(t *testing.T) {
		ms.reset(t)
		_, err := newClient(t).CreateStream(context.Background(), scenarioCfg("malformed_create", nil))
		if !errors.Is(err, span03.ErrTransport) {
			t.Fatalf("expected transport error, got %v", err)
		}
		if n := ms.inspect(t, "str_malformed").DeleteAttempts; n != 1 {
			t.Fatalf("DELETE attempts = %d", n)
		}
	})

	t.Run("two_boxes", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		q := span03.Question{ID: "objects", Text: "where?", Kind: span03.KindBoxes(false)}
		stream, err := newClient(t).Connect(ctx, scenarioCfg("two_boxes", nil, q), map[string]span03.FilterOptions{"objects": {}})
		if err != nil {
			t.Fatal(err)
		}
		defer stream.Close(ctx)
		if _, err := stream.SendVP9(kf); err != nil {
			t.Fatal(err)
		}
		if _, err := stream.ReceiveResult(ctx); err != nil {
			t.Fatal(err)
		}
		if _, err := stream.SendImage([]byte{1}); err == nil {
			t.Fatal("mixed payloads accepted")
		}
		boxes, ok := stream.Values()["objects"].([]span03.Rect)
		if !ok || len(boxes) != 2 || boxes[1].X0 != 0.5 {
			t.Fatalf("boxes: %v", boxes)
		}
	})

	t.Run("close_with_pending", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		stream, err := newClient(t).Connect(ctx, scenarioCfg("close_with_pending", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		defer stream.Close(ctx)
		for stream.State() != span03.StreamStateReconnecting {
			if ctx.Err() != nil {
				t.Fatal("did not reconnect")
			}
			time.Sleep(time.Millisecond)
		}
		if _, err := stream.SendVP9(kf); err != nil {
			t.Fatal(err)
		}
		if err := stream.Close(ctx); !errors.Is(err, span03.ErrTransport) || stream.State() != span03.StreamStateFailed {
			t.Fatalf("undelivered frame: state=%s err=%v", stream.State(), err)
		}
	})

	for _, scenario := range []string{"credits_with_backlog", "credits_during_replay"} {
		t.Run(scenario, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 6*time.Second)
			defer cancel()
			stream, err := newClient(t).Connect(ctx, scenarioCfg(scenario, nil), nil)
			if err != nil {
				t.Fatal(err)
			}
			if _, err = stream.SendVP9(kf); err != nil {
				t.Fatal(err)
			}
			frame := SyntheticVP9Delta(make([]byte, 65536))
			for i := 0; i < 64; i++ {
				if _, err = stream.SendVP9(frame); err != nil {
					break
				}
			}
			defer stream.Close(ctx)
			if scenario == "credits_with_backlog" {
				_ = stream.Close(ctx)
			}
			if result, err := stream.ReceiveResult(ctx); err != nil || result == nil || result.Seq != 0 {
				t.Fatalf("missing first result: %v", err)
			}
			var failure *span03.APIError
			if _, err := stream.ReceiveResult(ctx); !errors.As(err, &failure) || failure.Code != span03.ErrorCodeOutOfCredits {
				t.Fatalf("expected credit failure, got %v", err)
			}
		})

	}
	t.Run("unacked_reattach", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		stream, err := newClient(t).Connect(ctx, scenarioCfg("unacked_reattach", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		defer stream.Close(ctx)
		if _, err = stream.SendVP9(kf); err != nil {
			t.Fatal(err)
		}
		if _, err = stream.ReceiveResult(ctx); !errors.Is(err, span03.ErrTransport) {
			t.Fatalf("expected undelivered frame, got %v", err)
		}
	})

	t.Run("credits_during_drain", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		stream, err := newClient(t).Connect(ctx, scenarioCfg("credits_during_drain", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		var failure *span03.APIError
		if err := stream.Close(ctx); !errors.As(err, &failure) || failure.Code != span03.ErrorCodeOutOfCredits {
			t.Fatalf("expected credit failure, got %v", err)
		}
		for i := 0; i < 2; i++ {
			if _, err := stream.ReceiveResult(ctx); !errors.Is(err, failure) {
				t.Fatalf("terminal result error: %v", err)
			}
			if _, err := stream.ReceiveEvent(ctx); !errors.Is(err, failure) {
				t.Fatalf("terminal event error: %v", err)
			}
		}
	})

	t.Run("drop_during_drain", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		stream, err := newClient(t).Connect(ctx, scenarioCfg("drop_during_drain", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 2; i++ {
			if err := stream.Close(ctx); err == nil || stream.State() != span03.StreamStateFailed {
				t.Fatalf("close: %v, state: %v", err, stream.State())
			}
		}
	})

	t.Run("normal", func(t *testing.T) {
		ms.reset(t)
		client := newClient(t)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		stream, err := client.Connect(ctx, scenarioCfg("normal", nil), nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		if stream.State() != span03.StreamStateOpen {
			t.Fatalf("State() = %q, want open", stream.State())
		}

		if seq, err := stream.SendVP9(kf); err != nil || seq != 0 {
			t.Fatalf("SendVP9(0) = (%d, %v)", seq, err)
		}
		for i := uint64(1); i < 5; i++ {
			if seq, err := stream.SendVP9(delta); err != nil || seq != i {
				t.Fatalf("SendVP9(%d) = (%d, %v)", i, seq, err)
			}
		}
		for i := uint64(0); i < 5; i++ {
			res, err := stream.ReceiveResult(ctx)
			if err != nil || res.Seq != i {
				t.Fatalf("ReceiveResult(%d) = (%+v, %v)", i, res, err)
			}
		}
		if err := stream.Close(ctx); err != nil {
			t.Fatalf("Close: %v", err)
		}
		if stream.State() != span03.StreamStateClosed || stream.Err() != nil {
			t.Fatalf("after Close: State=%q Err=%v", stream.State(), stream.Err())
		}
		if len(stream.Values()) != 0 || len(stream.Events()) != 0 {
			t.Fatal("unfiltered stream derived state or events")
		}
		ins := ms.inspect(t, stream.ID())
		if !ins.Deleted || ins.ClientAck != 5 || len(ins.OutOfOrderSeqs) != 0 || len(ins.VP9Errors) != 0 {
			t.Fatalf("unexpected inspect: %+v", ins)
		}
	})

	t.Run("image_drop_once", func(t *testing.T) {
		ms.reset(t)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		cfg := scenarioCfg("image_drop_once", nil)
		cfg.Res = 854
		stream, err := newClient(t).Connect(ctx, cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if t.Failed() {
				_ = stream.Close(context.Background())
			}
		}()
		for seq := uint64(0); seq < 2; seq++ {
			if n, err := stream.SendImage([]byte{0xff, 0xd8, byte(seq), 0xff, 0xd9}); err != nil || n != seq {
				t.Fatalf("send %d: %d %v", seq, n, err)
			}
			if r, err := stream.ReceiveResult(ctx); err != nil || r.Seq != seq {
				t.Fatalf("receive %d: %v %v", seq, r, err)
			}
		}
		if err := stream.Close(ctx); err != nil {
			t.Fatal(err)
		}
		info := ms.inspect(t, stream.ID())
		if !info.Deleted || info.AttachCount != 2 || !slices.Equal(info.ReceivedSeqs, []uint64{0, 1}) {
			t.Errorf("unexpected image delivery: %+v", info)
		}
	})

	t.Run("image_lost_in_transit", func(t *testing.T) {
		ms.reset(t)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		stream, err := newClient(t).Connect(ctx, scenarioCfg("image_lost_in_transit", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if t.Failed() {
				_ = stream.Close(context.Background())
			}
		}()
		if n, err := stream.SendImage([]byte{0xff, 0xd8, 0, 0xff, 0xd9}); err != nil || n != 0 {
			t.Fatalf("send 0: %d %v", n, err)
		}
		if r, err := stream.ReceiveResult(ctx); err != nil || r.ClientSeq == nil || *r.ClientSeq != 0 {
			t.Fatalf("receive 0: %v %v", r, err)
		}
		// Images written after the mock's last one are lost with the socket and resent.
		for index := uint64(1); index < 4; index++ {
			if n, err := stream.SendImage([]byte{0xff, 0xd8, byte(index), 0xff, 0xd9}); err != nil || n != index {
				t.Fatalf("send %d: %d %v", index, n, err)
			}
		}
		for index := uint64(1); index < 4; index++ {
			if r, err := stream.ReceiveResult(ctx); err != nil || r.ClientSeq == nil || *r.ClientSeq != index {
				t.Fatalf("receive %d: %v %v", index, r, err)
			}
		}
		if err := stream.Close(ctx); err != nil {
			t.Fatal(err)
		}
		info := ms.inspect(t, stream.ID())
		if info.AttachCount != 2 || !slices.Equal(info.ReceivedSeqs, []uint64{0, 1, 2, 3}) {
			t.Errorf("unexpected image delivery: %+v", info)
		}
	})

	t.Run("ack_burst", func(t *testing.T) {
		ms.reset(t)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		s, err := newClient(t).Connect(ctx, scenarioCfg("ack_burst", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 100; i++ {
			frame := delta
			if i == 0 {
				frame = kf
			}
			if _, err = s.SendVP9(frame); err != nil {
				t.Fatal(err)
			}
		}
		for i := uint64(0); i < 100; i++ {
			r, err := s.ReceiveResult(ctx)
			if err != nil || r.Seq != i {
				t.Fatalf("result %d: %v %v", i, r, err)
			}
		}
		if err = s.Close(ctx); err != nil {
			t.Fatal(err)
		}
		messages := ms.inspect(t, s.ID()).ClientMessages
		if len(messages) != 5 || messages[4].Type != "end" {
			t.Fatalf("unexpected messages: %v", messages)
		}
		for i, seq := range []uint64{32, 64, 96, 100} {
			if messages[i].Type != "ack" || messages[i].Seq != seq {
				t.Fatalf("unexpected ack: %v", messages)
			}
		}
	})
	t.Run("close_4408", func(t *testing.T) {
		ms.reset(t)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		stream, err := newClient(t).Connect(ctx, scenarioCfg("close_4408", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		defer stream.Close(ctx)
		if _, err = stream.SendVP9(kf); err != nil {
			t.Fatal(err)
		}
		if _, err = stream.ReceiveResult(ctx); err != nil {
			t.Fatal(err)
		}
		if _, err = stream.SendVP9(delta); err != nil {
			t.Fatal(err)
		}
		_, err = stream.ReceiveResult(ctx)
		var failure *span03.APIError
		if !errors.As(err, &failure) || failure.WSCode != 4408 || failure.Retryable() || !strings.Contains(failure.Message, "no ack for 60 s") {
			t.Fatalf("expected terminal ACK timeout, got %v", err)
		}
		if ms.inspect(t, stream.ID()).AttachCount != 1 {
			t.Fatal("retried ACK timeout")
		}
	})

	for _, scenario := range []string{"drop_1011_once", "unknown_close_once"} {
		t.Run(scenario, func(t *testing.T) {
			ms.reset(t)
			client := newClient(t)
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()

			stream, err := client.Connect(ctx, scenarioCfg(scenario, nil), nil)
			if err != nil {
				t.Fatalf("Connect: %v", err)
			}
			if _, err := stream.SendVP9(kf); err != nil {
				t.Fatalf("SendVP9(0): %v", err)
			}
			r0, err := stream.ReceiveResult(ctx)
			if err != nil || r0.Seq != 0 {
				t.Fatalf("ReceiveResult(0) = (%+v, %v)", r0, err)
			}
			// seq 1 triggers a disconnect; send seq 2 and 3 as well.
			for i := 1; i <= 3; i++ {
				if _, err := stream.SendVP9(delta); err != nil {
					t.Fatalf("SendVP9(%d): %v", i, err)
				}
			}
			for i := uint64(1); i <= 3; i++ {
				r, err := stream.ReceiveResult(ctx)
				if err != nil || r.Seq != i {
					t.Fatalf("ReceiveResult(%d) = (%+v, %v)", i, r, err)
				}
			}
			if err := stream.Close(ctx); err != nil {
				t.Fatalf("Close: %v", err)
			}
			ins := ms.inspect(t, stream.ID())
			if !slices.Equal(ins.AttachAcks, []uint64{0, 1}) || ins.AttachCount != 2 || len(ins.PostReconnectDuplicateSeqs) != 0 || len(ins.OutOfOrderSeqs) != 0 || len(ins.VP9Errors) != 0 {
				t.Fatalf("unexpected inspect: %+v", ins)
			}
		})
	}

	t.Run("replay_duplicate_result", func(t *testing.T) {
		ms.reset(t)
		client := newClient(t)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		stream, err := client.Connect(ctx, scenarioCfg("replay_duplicate_result", nil), nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		if _, err := stream.SendVP9(kf); err != nil {
			t.Fatalf("SendVP9(0): %v", err)
		}
		r0, err := stream.ReceiveResult(ctx)
		if err != nil || r0.Seq != 0 {
			t.Fatalf("ReceiveResult(0) = (%+v, %v)", r0, err)
		}
		for i := 1; i <= 3; i++ {
			if _, err := stream.SendVP9(delta); err != nil {
				t.Fatalf("SendVP9(%d): %v", i, err)
			}
		}
		// Server intentionally re-sends result seq=0 after replay; client MUST deduplicate it!
		var got []uint64
		for i := 0; i < 3; i++ {
			r, err := stream.ReceiveResult(ctx)
			if err != nil {
				t.Fatalf("ReceiveResult(%d): %v", i+1, err)
			}
			got = append(got, r.Seq)
		}
		if len(got) != 3 || got[0] != 1 || got[1] != 2 || got[2] != 3 {
			t.Fatalf("expected strictly monotonic [1 2 3], got %v", got)
		}
		if err := stream.Close(ctx); err != nil {
			t.Fatalf("Close: %v", err)
		}
	})

	t.Run("ack_then_drop_loop", func(t *testing.T) {
		ms.reset(t)
		client := newClient(t)
		ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
		defer cancel()

		start := time.Now()
		stream, err := client.Connect(ctx, scenarioCfg("ack_then_drop_loop", map[string]any{"hold_seconds": 1}), nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		_, err = stream.ReceiveResult(ctx)
		elapsed := time.Since(start)
		if err == nil || !errors.Is(err, span03.ErrTransport) {
			t.Fatalf("expected ErrTransport on hold expiry, got %v", err)
		}
		if count := ms.inspect(t, stream.ID()).AttachCount; count < 2 || count > 3 {
			t.Fatalf("unexpected attach count without progress: %d", count)
		}
		if elapsed < 800*time.Millisecond || elapsed > 4*time.Second {
			t.Fatalf("ack_then_drop_loop took %v with hold_seconds=1", elapsed)
		}
		if stream.State() != span03.StreamStateFailed || stream.Err() == nil {
			t.Fatalf("State=%q Err=%v, want failed with error", stream.State(), stream.Err())
		}
		// Subsequent ReceiveResult and SendVP9 must also fail immediately.
		if _, err2 := stream.ReceiveResult(ctx); err2 == nil {
			t.Fatalf("second ReceiveResult returned nil error after failure")
		}
		if _, err3 := stream.SendVP9(kf); err3 == nil {
			t.Fatalf("SendVP9 succeeded on failed stream")
		}
		_ = stream.Close(ctx)
	})

	for _, scenario := range []string{"error_before_ack", "error_on_resume"} {
		t.Run(scenario, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
			defer cancel()
			stream, err := newClient(t).Connect(ctx, scenarioCfg(scenario, nil), nil)
			if scenario == "error_on_resume" {
				if err != nil {
					t.Fatal(err)
				}
				defer stream.Close(ctx)
				if _, err := stream.SendVP9(kf); err != nil {
					t.Fatal(err)
				}
				_, err = stream.ReceiveResult(ctx)
			}
			var api *span03.APIError
			if !errors.As(err, &api) || api.Code != span03.ErrorCodeOutOfCredits ||
				api.Retryable() || errors.Is(err, span03.ErrTransport) {
				t.Fatalf("expected a terminal credit error, got %v", err)
			}
		})
	}

	t.Run("fatal_on_connect_4001", func(t *testing.T) {
		ms.reset(t)
		client := newClient(t)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		_, err := client.Connect(ctx, scenarioCfg("fatal_on_connect_4001", nil), nil)
		if err == nil {
			t.Fatalf("expected Connect to fail on immediate 4001 close")
		}
		var apiErr *span03.APIError
		if !errors.As(err, &apiErr) || apiErr.WSCode != 4001 || apiErr.Type != span03.ErrorTypeAuth {
			t.Fatalf("expected APIError(4001, auth), got %T: %v", err, err)
		}
	})

	t.Run("clean_close_1000", func(t *testing.T) {
		ms.reset(t)
		client := newClient(t)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		stream, err := client.Connect(ctx, scenarioCfg("clean_close_1000", nil), nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		poll, stop := context.WithTimeout(ctx, 0)
		defer stop()
		if _, err := stream.ReceiveResult(poll); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("poll on idle stream: %v", err)
		}
		wait, stopWait := context.WithTimeout(ctx, 2*time.Millisecond)
		defer stopWait()
		if _, err := stream.ReceiveEvent(wait); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("event timeout: %v", err)
		}
		if _, err := stream.SendVP9(kf); err != nil {
			t.Fatalf("SendVP9(0): %v", err)
		}
		if _, err := stream.SendVP9(delta); err != nil {
			t.Fatalf("SendVP9(1): %v", err)
		}
		for i := uint64(0); i < 2; i++ {
			r, err := stream.ReceiveResult(ctx)
			if err != nil || r.Seq != i {
				t.Fatalf("ReceiveResult(%d) = (%+v, %v)", i, r, err)
			}
		}
		// Next ReceiveResult must return io.EOF cleanly.
		if _, err := stream.ReceiveResult(ctx); !errors.Is(err, io.EOF) {
			t.Fatalf("expected io.EOF after clean_close_1000, got %v", err)
		}
		if stream.State() != span03.StreamStateClosed || stream.Err() != nil {
			t.Fatalf("State=%q Err=%v, want closed/nil", stream.State(), stream.Err())
		}
		// Sending after server-initiated clean close must fail immediately!
		if _, err := stream.SendVP9(delta); !errors.Is(err, span03.ErrClosed) {
			t.Fatalf("expected ErrClosed after clean_close_1000, got %v", err)
		}
		if err := stream.Close(ctx); err != nil {
			t.Fatalf("Close: %v", err)
		}
	})

	t.Run("bad_answer", func(t *testing.T) {
		ms.reset(t)
		client := newClient(t)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		stream, err := client.Connect(ctx, scenarioCfg("bad_answer", nil), nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		if _, err := stream.SendVP9(kf); err != nil {
			t.Fatalf("SendVP9(0): %v", err)
		}
		_, err = stream.ReceiveResult(ctx)
		if err == nil || !errors.Is(err, span03.ErrProtocol) {
			t.Fatalf("expected ErrProtocol on bad_answer, got %v", err)
		}
		if stream.State() != span03.StreamStateFailed || !errors.Is(stream.Err(), span03.ErrProtocol) {
			t.Fatalf("State=%q Err=%v", stream.State(), stream.Err())
		}
		if stream.ClientAck() != 0 {
			t.Fatalf("client_ack must not advance on bad_answer, got %d", stream.ClientAck())
		}
		_ = stream.Close(ctx)
	})

	t.Run("invalid_initial_seq", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_, err := newClient(t).Connect(ctx, scenarioCfg("invalid_initial_seq", nil), nil)
		if !errors.Is(err, span03.ErrProtocol) || strings.Contains(err.Error(), "1234567890") {
			t.Fatalf("unexpected handshake error: %v", err)
		}
	})

	t.Run("drop_then_failure", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		s, err := newClient(t).Connect(ctx, scenarioCfg("drop_then_failure", nil), nil)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close(ctx)
		if _, err = s.SendVP9(kf); err != nil {
			t.Fatal(err)
		}
		_, err = s.ReceiveResult(ctx)
		var failure *span03.APIError
		if !errors.As(err, &failure) || failure.Code != span03.ErrorCodeOutOfCredits || s.ClientAck() != 1 || s.DroppedFrames()["overloaded"] != 1 {
			t.Fatalf("err=%v ack=%d drops=%v", err, s.ClientAck(), s.DroppedFrames())
		}
	})

	for _, scenario := range []string{"invalid_ack_seq", "malformed_message", "wrong_answer_kind", "ambiguous_answer", "server_error", "missing_payload", "missing_confidence"} {
		t.Run(scenario, func(t *testing.T) {
			ms.reset(t)
			client := newClient(t)
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()

			stream, err := client.Connect(ctx, scenarioCfg(scenario, nil,
				span03.Question{ID: "entry", Text: "someone enters", Kind: span03.KindMoment()},
				span03.Question{ID: "door", Text: "is the door open?", Kind: span03.KindYesNo()},
			), nil)
			if err != nil {
				t.Fatalf("Connect: %v", err)
			}
			if _, err := stream.SendVP9(kf); err != nil {
				t.Fatalf("SendVP9(0): %v", err)
			}
			_, err = stream.ReceiveResult(ctx)
			if err == nil || !errors.Is(err, span03.ErrProtocol) {
				t.Fatalf("expected ErrProtocol on server failure, got %v", err)
			}
			if strings.Contains(err.Error(), "1234567890") {
				t.Fatal("protocol diagnostic echoed the malformed value")
			}
			if stream.State() != span03.StreamStateFailed || !errors.Is(stream.Err(), span03.ErrProtocol) {
				t.Fatalf("State=%q Err=%v", stream.State(), stream.Err())
			}
			if stream.ClientAck() != 0 {
				t.Fatalf("client_ack must not advance on server failure, got %d", stream.ClientAck())
			}
			// ReceiveEvent must also report the failure error.
			_, evErr := stream.ReceiveEvent(ctx)
			if !errors.Is(evErr, span03.ErrProtocol) {
				t.Fatalf("ReceiveEvent expected ErrProtocol, got %v", evErr)
			}
			_ = stream.Close(ctx)
		})
	}

	t.Run("cold_start_429", func(t *testing.T) {
		ms.reset(t)
		client := newClient(t)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		// First POST returns 429 with Retry-After: 1; client must retry and succeed!
		stream, err := client.Connect(ctx, scenarioCfg("cold_start_429", map[string]any{"cold_start_key": "go_test"}), nil)
		if err != nil {
			t.Fatalf("cold_start_429 should retry and succeed, got %v", err)
		}
		if _, err := stream.SendVP9(kf); err != nil {
			t.Fatalf("SendVP9(0): %v", err)
		}
		res, err := stream.ReceiveResult(ctx)
		if err != nil || res.Seq != 0 {
			t.Fatalf("ReceiveResult(0) = (%+v, %v)", res, err)
		}
		if err := stream.Close(ctx); err != nil {
			t.Fatalf("Close: %v", err)
		}
	})

	t.Run("permanent_4001_on_reconnect", func(t *testing.T) {
		ms.reset(t)
		client := newClient(t)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		stream, err := client.Connect(ctx, scenarioCfg("permanent_4001_on_reconnect", nil), nil)
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}
		start := time.Now()
		if _, err := stream.SendVP9(kf); err != nil {
			t.Fatalf("SendVP9(0): %v", err)
		}
		_, err = stream.ReceiveResult(ctx)
		elapsed := time.Since(start)
		var apiErr *span03.APIError
		if !errors.As(err, &apiErr) || apiErr.WSCode != 4001 {
			t.Fatalf("expected APIError(4001), got %T: %v", err, err)
		}
		if elapsed > 3*time.Second {
			t.Fatalf("permanent_4001_on_reconnect took %v (should fail fast)", elapsed)
		}
		if stream.State() != span03.StreamStateFailed {
			t.Fatalf("State() = %q, want failed", stream.State())
		}
		_ = stream.Close(ctx)
	})
}

// TestP6SendVP9DoesNotDropEncodedFrames verifies SendVP9 never drops already-encoded VP9 frames
// due to max_fps pacing, while ShouldSend reflects the pacing gate.
func TestP6SendVP9DoesNotDropEncodedFrames(t *testing.T) {
	srv := startMockV2Server(mockV2Options{})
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
	defer stream.Close(ctx)

	maxFPS := 1.0 // 1 frame per second
	if err := stream.SetMaxFPS(&maxFPS); err != nil {
		t.Fatalf("SetMaxFPS: %v", err)
	}
	kf := SyntheticVP9Keyframe(640, 360, []byte{1})
	delta := SyntheticVP9Delta([]byte{2})

	if !stream.ShouldSend() {
		t.Fatalf("ShouldSend() should be true before first frame")
	}
	if seq, err := stream.SendVP9(kf); err != nil || seq != 0 {
		t.Fatalf("SendVP9(0) = (%d, %v)", seq, err)
	}
	if stream.ShouldSend() {
		t.Fatalf("ShouldSend() should be false immediately after frame at 1 FPS")
	}
	// SendVP9 must NOT drop delta frame even though ShouldSend() is false.
	if seq, err := stream.SendVP9(delta); err != nil || seq != 1 {
		t.Fatalf("SendVP9(1) = (%d, %v), want (1, nil)", seq, err)
	}
}

// TestP7ReplayBufferOversizedGOPEviction verifies that when a single GOP exceeds maxFrames,
// eviction NEVER leaves a delta frame at head.
func TestP7ReplayBufferOversizedGOPEviction(t *testing.T) {
	buf := span03.NewReplayBuffer(1024*1024, 3)
	kf := SyntheticVP9Keyframe(640, 360, []byte{1})
	delta := SyntheticVP9Delta([]byte{2})

	if seq, err := buf.Push(kf); err != nil || seq != 0 {
		t.Fatalf("Push(kf 0) = (%d, %v)", seq, err)
	}
	for i := uint64(1); i <= 5; i++ {
		if seq, err := buf.Push(delta); err != nil || seq != i {
			t.Fatalf("Push(delta %d) = (%d, %v)", i, seq, err)
		}
		frames := buf.FramesFrom(0)
		if len(frames) > 0 && !frames[0].IsKeyframe {
			t.Fatalf("at seq %d: buffer head is delta frame seq=%d", i, frames[0].Seq)
		}
	}
	// Pushing a new keyframe restores a decodable buffer starting at seq=6.
	if seq, err := buf.Push(kf); err != nil || seq != 6 {
		t.Fatalf("Push(kf 6) = (%d, %v)", seq, err)
	}
	if seq, err := buf.Push(delta); err != nil || seq != 7 {
		t.Fatalf("Push(delta 7) = (%d, %v)", seq, err)
	}
	frames := buf.FramesFrom(0)
	if len(frames) != 2 || !frames[0].IsKeyframe || frames[0].Seq != 6 || frames[1].Seq != 7 {
		t.Fatalf("unexpected frames after recovery keyframe: %+v", frames)
	}
}

// TestP10ConcurrentSendVP9MonotonicOrder verifies concurrent SendVP9 calls never invert seqs on the wire.
func TestP10ConcurrentSendVP9MonotonicOrder(t *testing.T) {
	srv := startMockV2Server(mockV2Options{})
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

	kf := SyntheticVP9Keyframe(640, 360, []byte{1})
	delta := SyntheticVP9Delta([]byte{2})
	if _, err := stream.SendVP9(kf); err != nil {
		t.Fatalf("SendVP9(0): %v", err)
	}

	const goroutines = 8
	const perGoroutine = 25
	var wg sync.WaitGroup
	wg.Add(goroutines)
	for g := 0; g < goroutines; g++ {
		go func() {
			defer wg.Done()
			for i := 0; i < perGoroutine; i++ {
				if _, err := stream.SendVP9(delta); err != nil {
					t.Errorf("SendVP9: %v", err)
					return
				}
			}
		}()
	}
	wg.Wait()

	if err := stream.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}

	seqs := srv.receivedSeqs(stream.ID())
	wantTotal := 1 + goroutines*perGoroutine
	if len(seqs) != wantTotal {
		t.Fatalf("server received %d frames, want %d", len(seqs), wantTotal)
	}
	for i, s := range seqs {
		if s != uint64(i) {
			t.Fatalf("wire seq inversion at index %d: got %d, want %d", i, s, i)
		}
	}
}

// TestP11CloseFlushesAcceptedFrames verifies Close() flushes all accepted outbound frames before sending end.
func TestP11CloseFlushesAcceptedFrames(t *testing.T) {
	srv := startMockV2Server(mockV2Options{})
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

	kf := SyntheticVP9Keyframe(640, 360, []byte{1})
	delta := SyntheticVP9Delta([]byte{2})
	if _, err := stream.SendVP9(kf); err != nil {
		t.Fatalf("SendVP9(0): %v", err)
	}
	const total = 50
	for i := 1; i < total; i++ {
		if _, err := stream.SendVP9(delta); err != nil {
			t.Fatalf("SendVP9(%d): %v", i, err)
		}
	}
	// Immediately call Close() without waiting for sends to drain.
	if err := stream.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	seqs := srv.receivedSeqs(stream.ID())
	if len(seqs) != total {
		t.Fatalf("server received %d/%d accepted frames before Close", len(seqs), total)
	}
}

// TestGO1CloseAlwaysDeletesAndWaits verifies:
// 1. Close with an expired context still calls DELETE.
// 2. DELETE errors are returned by Close.
// 3. A second concurrent Close waits for the first Close (including DELETE) to finish.
func TestGO1CloseAlwaysDeletesAndWaits(t *testing.T) {
	var deleteCalls atomic.Int32
	var deleteFail atomic.Bool
	deleteStarted := make(chan struct{}, 1)
	releaseDelete := make(chan struct{})

	upgrader := websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}
	mux := http.NewServeMux()
	var srvURL string
	mux.HandleFunc("/v1/streams", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusCreated)
		_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
			ID:          "str_go1",
			WSURL:       "ws" + strings.TrimPrefix(srvURL, "http") + "/v1/streams/str_go1/ws",
			Token:       "tok",
			HoldSeconds: 60,
		})
	})
	mux.HandleFunc("/v1/streams/str_go1/ws", func(w http.ResponseWriter, r *http.Request) {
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
	mux.HandleFunc("/v1/streams/str_go1", func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodDelete {
			deleteCalls.Add(1)
			select {
			case deleteStarted <- struct{}{}:
			default:
			}
			<-releaseDelete
			if deleteFail.Load() {
				w.WriteHeader(http.StatusForbidden)
				_, _ = w.Write([]byte(`{"error":"forbidden","message":"cannot delete"}`))
				return
			}
			w.WriteHeader(http.StatusNoContent)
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
	ctx := context.Background()
	stream, err := client.Connect(ctx, cfg, nil)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	deleteFail.Store(true)
	canceledCtx, cancel := context.WithCancel(context.Background())
	cancel()

	errCh1 := make(chan error, 1)
	go func() {
		errCh1 <- stream.Close(canceledCtx)
	}()

	// Wait until DELETE is in flight, then call a second Close and verify it waits.
	<-deleteStarted
	secondDone := make(chan error, 1)
	go func() {
		secondDone <- stream.Close(context.Background())
	}()

	select {
	case err := <-secondDone:
		t.Fatalf("second Close returned early (%v) before DELETE finished", err)
	case <-time.After(80 * time.Millisecond):
	}

	close(releaseDelete)
	err1 := <-errCh1
	err2 := <-secondDone

	if deleteCalls.Load() != 1 {
		t.Fatalf("expected exactly 1 DELETE call, got %d", deleteCalls.Load())
	}
	var apiErr *span03.APIError
	if !errors.As(err1, &apiErr) || apiErr.Status != http.StatusForbidden {
		t.Fatalf("expected Close #1 to return 403 APIError, got %v", err1)
	}
	if !errors.As(err2, &apiErr) || apiErr.Status != http.StatusForbidden {
		t.Fatalf("expected Close #2 to return same 403 APIError, got %v", err2)
	}
}

// TestGO2ErrorsWrapCauseWithDoublePercentW verifies errors.Is(err, context.Canceled) works.
func TestGO2ErrorsWrapCauseWithDoublePercentW(t *testing.T) {
	srv := startMockV2Server(mockV2Options{})
	defer srv.close()

	client, err := span03.NewClient("test-key", srv.srv.URL)
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err = client.GetStream(ctx, "str_missing")
	if !errors.Is(err, span03.ErrTransport) {
		t.Fatalf("expected ErrTransport, got %v", err)
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("errors.Is(err, context.Canceled) is false for %v", err)
	}
}

// TestGO3KeepaliveDetectsSilentHalfOpenPeer verifies that a silent peer that never responds
// to pings triggers read-deadline expiry and reconnection.
func TestGO3KeepaliveDetectsSilentHalfOpenPeer(t *testing.T) {
	var attachCount atomic.Int32
	upgrader := websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}
	mux := http.NewServeMux()
	var srvURL string
	mux.HandleFunc("/v1/streams", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusCreated)
		_ = json.NewEncoder(w).Encode(span03.CreateStreamResponse{
			ID:          "str_go3",
			WSURL:       "ws" + strings.TrimPrefix(srvURL, "http") + "/v1/streams/str_go3/ws",
			Token:       "tok",
			HoldSeconds: 5,
		})
	})
	mux.HandleFunc("/v1/streams/str_go3", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("/v1/streams/str_go3/ws", func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		n := attachCount.Add(1)
		ack, _ := json.Marshal(span03.ServerMsg{Type: "ack", Seq: 0})
		_ = conn.WriteMessage(websocket.TextMessage, ack)
		if n == 1 {
			// Half-open silent peer: never read or send pong, just block until test ends.
			time.Sleep(3 * time.Second)
			return
		}
		// Second attach answers normally!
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
				_ = conn.WriteMessage(websocket.TextMessage, res)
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

	client, err := span03.NewClient(
		"test-key",
		srv.URL,
		span03.WithPingInterval(80*time.Millisecond),
		span03.WithPongTimeout(200*time.Millisecond),
	)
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
	defer stream.Close(ctx)

	kf := SyntheticVP9Keyframe(640, 360, []byte{1})
	if _, err := stream.SendVP9(kf); err != nil {
		t.Fatalf("SendVP9(0): %v", err)
	}
	// First connection is silent -> keepalive read deadline fires -> reconnects -> gets result!
	res, err := stream.ReceiveResult(ctx)
	if err != nil || res.Seq != 0 {
		t.Fatalf("expected reconnect and result seq=0, got (%+v, %v)", res, err)
	}
	if attachCount.Load() < 2 {
		t.Fatalf("expected reconnect (attachCount >= 2), got %d", attachCount.Load())
	}
}

// TestGO4CustomHTTPClientAndDialer verifies WithHTTPClient and WithDialer options.
func TestGO4CustomHTTPClientAndDialer(t *testing.T) {
	srv := startMockV2Server(mockV2Options{})
	defer srv.close()

	var httpUsed atomic.Bool
	customRT := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		httpUsed.Store(true)
		return http.DefaultTransport.RoundTrip(req)
	})
	customHC := &http.Client{Transport: customRT, Timeout: 5 * time.Second}
	customDialer := &websocket.Dialer{HandshakeTimeout: 5 * time.Second}

	client, err := span03.NewClient(
		"test-key",
		srv.srv.URL,
		span03.WithHTTPClient(customHC),
		span03.WithDialer(customDialer),
	)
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
	if err := stream.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !httpUsed.Load() {
		t.Fatalf("custom HTTP client transport was not used")
	}
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestFilterOptionKeys(t *testing.T) {
	for _, raw := range []string{`{"throtle":5}`, `{"THROTTLE":1}`, `null`, `{"min_conf":0.2,"minConf":0.9}`,
		`{"hysteresis":[0.7,null]}`, `{"debounce":[null,0]}`} {
		var opts span03.FilterOptions
		if err := json.Unmarshal([]byte(raw), &opts); !errors.Is(err, span03.ErrInvalidConfig) {
			t.Errorf("expected invalid filter %s, got %v", raw, err)
		}
	}
	for _, key := range []string{"min_conf", "minConf"} {
		var opts span03.FilterOptions
		if err := json.Unmarshal([]byte(`{"`+key+`":0.25}`), &opts); err != nil || opts.MinConf == nil || *opts.MinConf != 0.25 {
			t.Fatalf("failed to decode %s: %v", key, err)
		}
	}
}

func TestInvalidStateFilters(t *testing.T) {
	q := span03.Question{ID: "door", Text: "Open?", Kind: span03.KindYesNo()}
	neg := -1.
	for _, opt := range []span03.FilterOptions{{Timeout: &neg}, {MinConf: &neg}} {
		if _, err := span03.NewFilterEngine([]span03.Question{q}, map[string]span03.FilterOptions{"door": opt}); err == nil {
			t.Fatalf("accepted %v", opt)
		}
	}
}
