package span03_test

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	span03 "github.com/respanai/respan/go-sdks/respan/span03"
)

func TestVP9SourceInvalid(t *testing.T) {
	if _, err := span03.NewVP9Source(context.Background(), "input", span03.VP9SourceOptions{FPS: -1}); err == nil {
		t.Fatal("negative fps accepted")
	}
}

// The encoder's own message must reach the caller, without the camera's password.
func TestVP9SourceReportsEncoderError(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a shell script as the encoder")
	}
	const input = "rtsp://admin:hunter2@camera.local/live?token=test-camera-token"
	for name, output := range map[string]string{"short": "", "longer than the tail": "head -c 9000 /dev/zero | tr '\\0' x >&2\n"} {
		t.Run(name, func(t *testing.T) {
			worker := filepath.Join(t.TempDir(), "worker")
			script := "#!/bin/sh\n" + output + "echo \"$4: 401 Unauthorized\" >&2\nexit 1\n"
			if err := os.WriteFile(worker, []byte(script), 0o755); err != nil {
				t.Fatal(err)
			}
			t.Setenv("RESPAN_MEDIA_BIN", worker)
			_, err := span03.NewVP9Source(context.Background(), input, span03.VP9SourceOptions{Backend: "gstreamer"})
			if err == nil {
				t.Fatal("expected an error")
			}
			if !strings.Contains(err.Error(), "401 Unauthorized") {
				t.Errorf("encoder message missing: %v", err)
			}
			if strings.Contains(err.Error(), "hunter2") || strings.Contains(err.Error(), "test-camera-token") {
				t.Error("error leaks camera credentials")
			}
		})
	}
}

func TestVP9SourceFile(t *testing.T) {
	path := os.Getenv("RESPAN_TEST_VIDEO")
	if path == "" {
		t.Skip("optional media integration fixture")
	}
	for _, mode := range []string{"auto", "gstreamer", "ffmpeg"} {
		t.Run(mode, func(t *testing.T) {
			s, err := span03.NewVP9Source(context.Background(), path, span03.VP9SourceOptions{Backend: mode})
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			if (mode == "ffmpeg") != (s.Backend() == "ffmpeg") {
				t.Fatal(s.Backend())
			}
			count := 0
			for {
				f, err := s.Next()
				if err == io.EOF {
					break
				}
				if err != nil {
					t.Fatal(err)
				}
				if count == 0 {
					if ok, _ := span03.IsVP9Keyframe(f); !ok {
						t.Fatal("expected keyframe")
					}
				}
				count++
			}
			if count != 10 {
				t.Fatalf("got %d frames", count)
			}
		})
	}
}
