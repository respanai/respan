package span03

import (
	"context"
	"fmt"
	"io"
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
	source, err := NewVP9Source(ctx, input, VP9SourceOptions{FPS: 5, Res: int(cfg.Res)})
	if err != nil {
		return err
	}
	defer source.Close()
	stream, err := c.Connect(ctx, cfg, nil)
	if err != nil {
		return err
	}
	defer func() {
		if e := stream.Close(context.WithoutCancel(ctx)); err == nil {
			err = e
		}
	}()
	for i := uint64(0); ; i++ {
		frame, err := source.Next()
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if live {
			_, err = stream.SendVP9(frame)
		} else {
			_, err = stream.SendVP9At(frame, i*200)
		}
		if err != nil {
			return err
		}
		readCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
		result, err := stream.ReceiveResult(readCtx)
		cancel()
		if err != nil {
			return err
		}
		if err = cb(result); err != nil {
			return err
		}
	}
}

// The worker depacketizes RTP on the camera's network. Its URI and
// credentials never enter the stream config or the gateway URL.
func (c *Client) watchRTSP(ctx context.Context, input string, cfg StreamConfig, cb func(*FrameResult) error) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	worker, err := mediaWorker(ctx)
	if err != nil {
		return err
	}
	source, err := startVP9Source(exec.CommandContext(ctx, worker, "copy", "0", "0", input), "copy", input)
	if err != nil {
		return err
	}
	defer source.Close()
	if source.encoding == "mjpg" {
		return c.WatchImages(ctx, source.Next, cfg, cb)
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
	return c.watchCompressed(ctx, source.encoding, next, cancel, cfg, cb)
}
