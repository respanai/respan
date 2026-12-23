package span03

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// VP9SourceOptions configures a local file or RTSP encoder. Zero values select defaults.
type VP9SourceOptions struct {
	Backend string // auto (default), gstreamer, ffmpeg
	FPS     int    // 5
	Res     int    // maximum edge in pixels, 640
	Keyint  int    // two seconds
}

// VP9Source yields raw VP9 frames in order. Use one reader and defer Close.
// Cancel the context passed to NewVP9Source to interrupt a pending read.
type VP9Source struct {
	cmd      *exec.Cmd
	output   io.ReadCloser
	stderr   *stderrTail
	first    []byte
	backend  string
	encoding string
	pts      uint64
}

const (
	maxEncoderStderrBytes = 4096
	encoderWaitDelay      = 2 * time.Second
)

// stderrTail keeps the end of an encoder's stderr. Read it only after cmd.Wait.
type stderrTail struct {
	mu      sync.Mutex
	buf     []byte
	secrets []string
}

func (t *stderrTail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.buf = append(t.buf, p...)
	if extra := len(t.buf) - maxEncoderStderrBytes; extra > 0 {
		t.buf = append(t.buf[:0], t.buf[extra:]...)
	}
	return len(p), nil
}

// wrap adds the encoder's message to err.
func (t *stderrTail) wrap(err error) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	msg := string(t.buf)
	for _, secret := range t.secrets {
		// The diagnostic tail may start in the middle of the URL.
		if len(t.buf) == maxEncoderStderrBytes {
			for i := 0; i < len(secret); i++ {
				if strings.HasPrefix(msg, secret[i:]) {
					msg = "***" + msg[len(secret)-i:]
					break
				}
			}
		}
		msg = strings.ReplaceAll(msg, secret, "***")
	}
	if msg = strings.TrimSpace(msg); msg == "" {
		return err
	}
	return fmt.Errorf("%w: %s", err, msg)
}

// Avoid echoing camera credentials and signed query strings in diagnostics.
func urlSecrets(input string) []string {
	_, rest, ok := strings.Cut(input, "://")
	if !ok {
		return nil
	}
	var secrets []string
	if path, query, ok := strings.Cut(rest, "?"); ok && query != "" {
		secrets = append(secrets, query)
		rest = path
	}
	authority, _, _ := strings.Cut(rest, "/")
	if i := strings.LastIndexByte(authority, '@'); i > 0 {
		secrets = append(secrets, authority[:i])
	}
	return secrets
}

// NewVP9Source opens the encoder and checks its first frame before committing to it.
func NewVP9Source(ctx context.Context, input string, opts VP9SourceOptions) (*VP9Source, error) {
	if opts.FPS == 0 {
		opts.FPS = 5
	}
	if opts.Res == 0 {
		opts.Res = 640
	}
	if opts.Keyint == 0 {
		opts.Keyint = 2 * opts.FPS
	}
	if input == "" || strings.ContainsRune(input, 0) || opts.FPS < 1 || opts.FPS > 240 ||
		opts.Res < 64 || opts.Res > 8192 || opts.Keyint < 1 || opts.Keyint > 65535 {
		return nil, errors.New("invalid VP9 source or capture settings")
	}
	switch opts.Backend {
	case "", "auto", "gstreamer", "ffmpeg":
	default:
		return nil, errors.New("invalid VP9 source backend")
	}
	fps, res, gop := strconv.Itoa(opts.FPS), strconv.Itoa(opts.Res), strconv.Itoa(opts.Keyint)
	var gstErr error
	if opts.Backend != "ffmpeg" {
		worker, err := mediaWorker(ctx)
		var src *VP9Source
		if err == nil {
			cmd := exec.CommandContext(ctx, worker, fps, res, gop, input)
			src, err = startVP9Source(cmd, "gstreamer", input)
		}
		if err == nil || opts.Backend == "gstreamer" {
			return src, err
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		gstErr = err
	}
	args := []string{"-nostdin", "-v", "error"}
	if strings.HasPrefix(input, "rtsp://") || strings.HasPrefix(input, "rtsps://") {
		args = append(args, "-rtsp_transport", "tcp", "-timeout", "15000000", "-i", input)
	} else {
		args = append(args, "-i", "file:"+input)
	}
	scale := fmt.Sprintf("fps=%s,scale='min(%s,iw)':'min(%s,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2", fps, res, res)
	args = append(args, "-an", "-vf", scale, "-pix_fmt", "yuv420p", "-c:v", "libvpx-vp9", "-g", gop,
		"-deadline", "realtime", "-cpu-used", "8", "-lag-in-frames", "0", "-auto-alt-ref", "0", "-flush_packets", "1", "-f", "ivf", "pipe:1")
	src, err := startVP9Source(exec.CommandContext(ctx, "ffmpeg", args...), "ffmpeg", input)
	if err != nil {
		return nil, errors.Join(gstErr, err)
	}
	return src, nil
}

func startVP9Source(cmd *exec.Cmd, backend, input string) (*VP9Source, error) {
	stderr := &stderrTail{secrets: urlSecrets(input)}
	cmd.Stderr = stderr
	// A grandchild holding stderr open must not block Wait after a kill.
	cmd.WaitDelay = encoderWaitDelay
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err = cmd.Start(); err != nil {
		out.Close()
		return nil, fmt.Errorf("start %s: %w", backend, err)
	}
	src := &VP9Source{cmd: cmd, output: out, stderr: stderr, backend: backend}
	var header [32]byte
	if _, err = io.ReadFull(out, header[:]); err == nil {
		if backend == "copy" {
			src.encoding = strings.ToLower(string(header[8:12]))
			if string(header[:8]) != "DKIF\x00\x00\x20\x00" || (src.encoding != "h264" && src.encoding != "h265" && src.encoding != "mjpg") {
				err = errors.New("unsupported camera stream")
			} else if src.first, err = src.readFrame(false); err == nil {
				return src, nil
			}
		} else if string(header[:12]) != "DKIF\x00\x00\x20\x00VP90" {
			err = errors.New("output is not VP9 in IVF")
		} else if src.first, err = src.readFrame(true); err == nil {
			return src, nil
		}
	}
	src.Close()
	if backend == "copy" {
		return nil, fmt.Errorf("RTSP capture failed: %w", err)
	}
	return nil, fmt.Errorf("%s failed to produce an initial VP9 keyframe: %w", backend, stderr.wrap(err))
}

func (s *VP9Source) readFrame(first bool) ([]byte, error) {
	var packet [12]byte
	if _, err := io.ReadFull(s.output, packet[:]); err != nil {
		return nil, err
	}
	size := binary.LittleEndian.Uint32(packet[:4])
	s.pts = binary.LittleEndian.Uint64(packet[4:])
	limit := uint32(MaxVP9FrameBytes)
	if s.backend == "copy" {
		limit = maxSegment
	}
	if size == 0 || size > limit {
		return nil, errors.New("invalid media frame size")
	}
	frame := make([]byte, size)
	if _, err := io.ReadFull(s.output, frame); err != nil {
		return nil, io.ErrUnexpectedEOF
	}
	if !first {
		return frame, nil
	}
	info, err := ParseVP9Header(frame)
	if err != nil {
		return nil, err
	}
	if !info.IsKeyframe {
		return nil, errors.New("expected initial VP9 keyframe")
	}
	return frame, nil
}

// Backend reports which encoder produced the initial keyframe.
func (s *VP9Source) Backend() string { return s.backend }

// Next returns one frame, or io.EOF when a file ends normally.
func (s *VP9Source) Next() ([]byte, error) {
	if s.cmd == nil {
		return nil, io.EOF
	}
	if s.first != nil {
		frame := s.first
		s.first = nil
		return frame, nil
	}
	frame, err := s.readFrame(false)
	if err == io.EOF {
		cmd := s.cmd
		s.cmd = nil
		if exit := cmd.Wait(); exit != nil && !errors.Is(exit, exec.ErrWaitDelay) {
			return nil, fmt.Errorf("%s capture failed: %w", s.backend, s.stderr.wrap(exit))
		}
	} else if err != nil {
		s.Close()
		return nil, fmt.Errorf("%s capture failed: %w", s.backend, s.stderr.wrap(err))
	}
	return frame, err
}

// Close stops the local encoder and reaps it, including after early loop exit.
func (s *VP9Source) Close() error {
	if s.cmd != nil {
		_ = s.cmd.Process.Kill()
		_ = s.cmd.Wait()
		s.cmd = nil
	}
	return nil
}
