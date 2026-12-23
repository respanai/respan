package span03

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func mediaFixture(t *testing.T, entry string) []byte {
	t.Helper()
	var content bytes.Buffer
	z := zip.NewWriter(&content)
	f, err := z.Create(entry)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.Write([]byte("fixture")); err != nil {
		t.Fatal(err)
	}
	if err = z.Close(); err != nil {
		t.Fatal(err)
	}
	return content.Bytes()
}

func TestInstallMedia(t *testing.T) {
	const asset = "openwatch-media-test-linux-x64.zip"
	zipBytes := mediaFixture(t, "bin/worker")
	digest := fmt.Sprintf("%x", sha256.Sum256(zipBytes))
	for _, tc := range []struct {
		label, sum string
		ok         bool
	}{
		{"verified", digest + "  " + asset, true},
		{"other-arch", digest + "  " + asset + ".other", false},
		{"mismatch", fmt.Sprintf("%064d  %s", 1, asset), false},
		{"duplicate", digest + "  " + asset + "\n" + digest + "  " + asset, false},
	} {
		t.Run(tc.label, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Authorization") != "" {
					t.Error("unexpected authorization")
				}
				switch r.URL.Path {
				case "/SHA256SUMS":
					fmt.Fprintln(w, tc.sum)
				case "/" + asset:
					w.Write(zipBytes)
				default:
					http.NotFound(w, r)
				}
			}))
			defer server.Close()
			root := filepath.Join(t.TempDir(), "runtime")
			path, err := installMedia(context.Background(), server.URL+"/", asset, root, "worker")
			if tc.ok {
				if err != nil || !executable(path) {
					t.Fatalf("worker=%q: %v", path, err)
				}
				if _, err = unpackMedia(zipBytes, root, "worker"); err != nil {
					t.Fatalf("concurrent install: %v", err)
				}
			} else if err == nil || executable(filepath.Join(root, "bin", "worker")) {
				t.Fatalf("unverified runtime installed: %v", err)
			}
		})
	}
}

func TestMediaZipTraversal(t *testing.T) {
	parent := t.TempDir()
	for _, entry := range []string{"bin/../../outside", "bin/../worker", "bin/..\\worker", "/bin/worker", "other/worker"} {
		if _, err := unpackMedia(mediaFixture(t, entry), filepath.Join(parent, "runtime"), "worker"); err == nil {
			t.Errorf("accepted %s", entry)
		}
	}
	if _, err := os.Stat(filepath.Join(parent, "outside")); !os.IsNotExist(err) {
		t.Error("escaped temporary directory")
	}
}

func TestMediaOffline(t *testing.T) {
	t.Setenv("RESPAN_MEDIA_OFFLINE", "1")
	t.Setenv("RESPAN_MEDIA_BIN", "")
	t.Setenv("PATH", t.TempDir())
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("LocalAppData", home)
	t.Setenv("XDG_CACHE_HOME", home)
	if _, err := mediaWorker(context.Background()); err == nil {
		t.Fatal("expected offline worker error")
	}
	t.Setenv("RESPAN_MEDIA_BIN", "/explicit/worker")
	if value, err := mediaWorker(context.Background()); err != nil || value != "/explicit/worker" {
		t.Fatalf("override %q: %v", value, err)
	}
}
