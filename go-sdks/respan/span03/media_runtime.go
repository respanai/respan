package span03

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

const (
	mediaRelease    = "https://github.com/respanai/openwatch/releases/download/v"
	mediaVersion    = "0.1.0-alpha.11"
	mediaExecutable = "openwatch-gst-vp9"
	maxArchive      = 128 << 20
	maxUnpacked     = 512 << 20
)

func mediaWorker(ctx context.Context) (string, error) {
	if value := os.Getenv("RESPAN_MEDIA_BIN"); value != "" {
		return value, nil
	}
	if value := os.Getenv("OPENWATCH_MEDIA_BIN"); value != "" {
		return value, nil
	}
	if path, err := exec.LookPath(mediaExecutable); err == nil {
		return path, nil
	}
	platform := map[string]string{"windows": "win32", "darwin": "darwin", "linux": "linux"}[runtime.GOOS]
	arch := map[string]string{"amd64": "x64", "arm64": "arm64"}[runtime.GOARCH]
	if platform == "" || arch == "" {
		return "", errors.New("unsupported media platform, set RESPAN_MEDIA_BIN")
	}
	cache, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	version := mediaVersion
	name := mediaExecutable
	if platform == "win32" {
		name += ".exe"
	}
	root := filepath.Join(cache, "respan", "media", version, platform+"-"+arch)
	worker := filepath.Join(root, "bin", name)
	if executable(worker) {
		return worker, nil
	}
	if os.Getenv("RESPAN_MEDIA_OFFLINE") == "1" || os.Getenv("OPENWATCH_MEDIA_OFFLINE") == "1" {
		return "", errors.New("media runtime unavailable offline, set RESPAN_MEDIA_BIN")
	}
	asset := "openwatch-media-" + version + "-" + platform + "-" + arch + ".zip"
	return installMedia(ctx, mediaRelease+version+"/", asset, root, name)
}

func executable(path string) bool {
	st, err := os.Lstat(path)
	return err == nil && st.Mode().IsRegular() && st.Size() > 0 && (runtime.GOOS == "windows" || st.Mode()&0111 != 0)
}

func installMedia(ctx context.Context, base, asset, root, name string) (string, error) {
	// Only release asset downloads follow redirects. No gateway credentials,
	// custom transports, or cookies are used for these requests.
	client := http.Client{Timeout: 2 * time.Minute, CheckRedirect: func(req *http.Request, via []*http.Request) error {
		if len(via) > 5 || req.URL.Scheme != "https" {
			return errors.New("unsafe media redirect")
		}
		return nil
	}}
	get := func(file string, limit int) ([]byte, error) {
		req, err := http.NewRequestWithContext(ctx, "GET", base+file, nil)
		if err != nil {
			return nil, err
		}
		resp, err := client.Do(req)
		if err != nil {
			return nil, errors.New("media download failed, set RESPAN_MEDIA_BIN to use a local worker")
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			return nil, fmt.Errorf("media download %s: HTTP %d", file, resp.StatusCode)
		}
		return readLimited(resp.Body, limit)
	}
	sums, err := get("SHA256SUMS", 1<<20)
	if err != nil {
		return "", err
	}
	var digest string
	for _, line := range strings.Split(string(sums), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 2 && strings.TrimPrefix(fields[1], "*") == asset {
			if digest != "" {
				return "", errors.New("duplicate media checksum")
			}
			digest = fields[0]
		}
	}
	if len(digest) != 64 {
		return "", errors.New("missing media checksum")
	}
	payload, err := get(asset, maxArchive)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(payload)
	if !strings.EqualFold(digest, hex.EncodeToString(sum[:])) {
		return "", errors.New("media checksum mismatch")
	}
	return unpackMedia(payload, root, name)
}

func unpackMedia(payload []byte, root, name string) (string, error) {
	archive, err := zip.NewReader(bytes.NewReader(payload), int64(len(payload)))
	if err != nil {
		return "", err
	}
	if len(archive.File) > 4096 {
		return "", errors.New("too many media files")
	}
	parent := filepath.Dir(root)
	if err := os.MkdirAll(parent, 0700); err != nil {
		return "", err
	}
	tmp, err := os.MkdirTemp(parent, ".install-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)
	remaining := int64(maxUnpacked)
	for _, entry := range archive.File {
		path := entry.Name
		if !entry.Mode().IsRegular() || !strings.HasPrefix(path, "bin/") || !fs.ValidPath(path) || !filepath.IsLocal(path) || strings.ContainsAny(path, "\\:") || entry.UncompressedSize64 > uint64(remaining) {
			return "", errors.New("invalid media archive entry")
		}
		target := filepath.Join(tmp, filepath.FromSlash(path))
		if err := os.MkdirAll(filepath.Dir(target), 0700); err != nil {
			return "", err
		}
		n, err := writeMediaFile(entry, target, remaining)
		if err != nil {
			return "", err
		}
		remaining -= n
	}
	worker := filepath.Join(root, "bin", name)
	if !executable(filepath.Join(tmp, "bin", name)) {
		return "", errors.New("missing media worker")
	}
	if err := os.Rename(tmp, root); err != nil && !executable(worker) {
		return "", err
	}
	return worker, nil
}

func writeMediaFile(entry *zip.File, path string, remaining int64) (int64, error) {
	src, err := entry.Open()
	if err != nil {
		return 0, err
	}
	defer src.Close()
	dest, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0700)
	if err != nil {
		return 0, err
	}
	n, err := io.Copy(dest, io.LimitReader(src, remaining+1))
	closeErr := dest.Close()
	if err != nil {
		return 0, err
	}
	if n > remaining || uint64(n) != entry.UncompressedSize64 {
		return 0, errors.New("invalid media entry size")
	}
	return n, closeErr
}
