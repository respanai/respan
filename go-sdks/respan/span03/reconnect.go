package span03

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/gorilla/websocket"
)

// A failed attempt retains the same hold deadline until an ack advances.
func (w *streamWorker) resume(ctx context.Context) (*websocket.Conn, uint64, error) {
	s := w.Stream
	ctx, cancel := context.WithDeadline(ctx, w.retryWindow.deadline)
	defer cancel()
	for ctx.Err() == nil {
		timer := time.NewTimer(w.retryWindow.nextDelay())
		select {
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
			return nil, 0, ctx.Err()
		}
		s.mu.Lock()
		clientAck := s.log.replay.ClientAck()
		imageBase := s.log.images.imageBase()
		s.mu.Unlock()
		url, err := buildWSAttachURL(s.created.WSURL, s.created.Token, s.res, clientAck, imageBase, s.log.elapsedMS())
		if err != nil {
			return nil, 0, err
		}
		conn, seq, err := connectAndAwaitAck(ctx, s.client, url, true)
		if err != nil {
			var api *APIError
			if errors.As(err, &api) {
				if !api.Retryable() {
					return nil, 0, err
				}
			} else if !errors.Is(err, ErrTransport) {
				return nil, 0, err
			}
			continue
		}
		if conn == nil {
			return nil, 0, nil
		}
		configureWSKeepalive(conn, s.client.pongTimeout)
		return conn, seq, nil
	}
	return nil, 0, ctx.Err()
}

// replayFrames writes the VP9 frames to replay, then the images with no result yet, from
// the image_base the attach named: the gateway skips those it already received.
func replayFrames(ctx context.Context, conn *websocket.Conn, frames []bufferedFrame, images [][]byte, deadline time.Time) error {
	payloads := make([][]byte, 0, len(frames)+len(images))
	for _, frame := range frames {
		payloads = append(payloads, packFrame(frame.Seq, frame.VP9, frame.TMS))
	}
	payloads = append(payloads, images...)
	for _, encoded := range payloads {
		if err := ctx.Err(); err != nil {
			return err
		}
		var err error
		writeDeadline := time.Now().Add(defaultWSWriteTimeout)
		if deadline.Before(writeDeadline) {
			writeDeadline = deadline
		}
		if err = conn.SetWriteDeadline(writeDeadline); err == nil {
			err = conn.WriteMessage(websocket.BinaryMessage, encoded)
		}
		if err != nil {
			return fmt.Errorf("%w: replay write: %w", ErrTransport, err)
		}
	}
	return nil
}

type reconnectWindow struct {
	hold, delay            time.Duration
	deadline, lastAttached time.Time
	server, client         uint64
}

func newReconnectWindow(seconds float64) reconnectWindow {
	if seconds == 0 {
		seconds = 1
	}
	const maxSeconds = float64(math.MaxInt64 / time.Second)
	hold := time.Duration(min(max(0, seconds), maxSeconds) * float64(time.Second))
	return reconnectWindow{hold: hold, lastAttached: time.Now()}
}

func (r *reconnectWindow) begin(replay *replayBuffer) {
	if r.deadline.IsZero() || (!r.lastAttached.IsZero() && time.Since(r.lastAttached) >= r.hold) {
		r.deadline = time.Now().Add(r.hold)
		r.delay = 200 * time.Millisecond
		r.client, r.server = replay.ClientAck(), replay.ServerAck()
	}
	r.lastAttached = time.Time{}
}

func (r *reconnectWindow) nextDelay() time.Duration {
	delay := r.delay
	r.delay = min(2*delay, 3*time.Second)
	return delay
}

func (r *reconnectWindow) attached(server uint64) {
	r.lastAttached = time.Now()
	r.progress(0, server)
}

func (r *reconnectWindow) progress(client, server uint64) {
	if client > r.client || server > r.server {
		r.deadline = time.Time{}
	}
}
