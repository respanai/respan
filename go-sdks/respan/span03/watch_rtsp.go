package span03

import (
	"context"
	"fmt"
	"os/exec"
	"strings"
	"time"
)

// WatchOptions controls where a source is encoded.
type WatchOptions struct {
	// EncodeLocally samples and encodes files and RTSP cameras as VP9 at 5 fps.
	// The default forwards original media and requires no local video encoder.
	EncodeLocally bool
}

// WatchWithOptions is Watch with optional local VP9 encoding.
func (c *Client) WatchWithOptions(ctx context.Context, input string, questions any, opts WatchOptions, cb func(*FrameResult) error) (err error) {
	if !opts.EncodeLocally {
		return c.Watch(ctx, input, questions, cb)
	}
	if cb == nil {
		return fmt.Errorf("%w: missing callback", ErrInvalidConfig)
	}
	cfg, err := watchConfig(questions)
	if err != nil {
		return err
	}
	live := strings.HasPrefix(input, "rtsp://") || strings.HasPrefix(input, "rtsps://")
	if strings.Contains(input, "://") && !live {
		return fmt.Errorf("%w: local encoding requires a file path or RTSP camera", ErrInvalidConfig)
	}
	sourceCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	source, err := NewVP9Source(sourceCtx, input, VP9SourceOptions{FPS: 5, Res: int(cfg.Res)})
	if err != nil {
		return err
	}
	defer source.Close()
	var nextSend time.Time
	return c.watchFrames(ctx, cfg, source.Next, func(stream *Stream, frame []byte, i uint64) error {
		var err error
		if live {
			_, err = stream.SendVP9(frame)
		} else {
			if wait := time.Until(nextSend); wait > 0 {
				select {
				case <-sourceCtx.Done():
					return sourceCtx.Err()
				case <-time.After(wait):
				}
			}
			nextSend = time.Now().Add(200 * time.Millisecond)
			_, err = stream.SendVP9At(frame, i*200)
		}
		return err
	}, cb, cancel)
}

// The worker depacketizes RTP on the camera's network. Its URI and
// credentials never enter the stream config or the gateway URL.
func (c *Client) watchRTSP(ctx context.Context, input string, cfg StreamConfig, cb func(*FrameResult) error) error {
	sourceCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	worker, err := mediaWorker(sourceCtx)
	if err != nil {
		return err
	}
	// #nosec G204 -- worker path is resolved by mediaWorker and exec does not invoke a shell
	source, err := startVP9Source(exec.CommandContext(sourceCtx, worker, "copy", "0", "0", input), "copy", input)
	if err != nil {
		return err
	}
	defer source.Close()
	if source.encoding == "mjpg" {
		return c.watchImages(ctx, source.Next, cfg, cb, cancel)
	}
	first := true
	next := func() (relayUnit, error) {
		data, err := source.Next()
		unit := relayUnit{data: data, pts: source.pts}
		if first {
			unit.flags = 1
			first = false
		}
		return unit, err
	}
	return c.watchCompressed(sourceCtx, source.encoding, next, cancel, cfg, cb)
}
