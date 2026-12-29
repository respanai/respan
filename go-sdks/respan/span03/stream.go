package span03

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"
)

// Stream represents an active Span-03 v2 live stream with background WebSocket loop,
// periodic bidirectional acks, keyframe-aligned VP9 replay buffer, reconnect/resume,
// and an integrated 8-Filter Engine.
type Stream struct {
	drainDeadline time.Time
	drainCanceled <-chan struct{}
	droppedFrames map[string]uint64
	client        *Client
	id            string
	created       CreateStreamResponse
	res           uint16
	mu            sync.Mutex
	log           sendLog
	engineMu      sync.RWMutex
	engine        *FilterEngine
	questionKinds map[string]KindType
	maxFPS        *float64
	lastPaced     time.Time
	hasLastPaced  bool
	state         StreamState
	streamErr     error
	closed        bool
	endReqClosed  bool

	outbound      chan outboundCmd
	writeProgress chan struct{}
	results       *boundedQueue[FrameResult]
	events        *boundedQueue[StreamEvent]
	endReqCh      chan struct{}
	workerDone    chan struct{}
	closeOnce     sync.Once
	closeDone     chan struct{}
	closeErr      error
}

// Only the immutable ID is safe to read while the worker is running.
func (s *Stream) String() string   { return fmt.Sprintf("span03.Stream{ID:%q}", s.id) }
func (s *Stream) GoString() string { return s.String() }

// ID returns the stream identifier assigned by the server.
func (s *Stream) ID() string { return s.id }

// State returns the current connection state machine state.
func (s *Stream) State() StreamState {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state
}

// Err returns the terminal stream error if the stream failed, or nil if open or cleanly closed.
func (s *Stream) Err() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.streamErr
}

func (s *Stream) transition(newState StreamState, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == StreamStateClosed || s.state == StreamStateFailed {
		return
	}
	// Once closing, never transition back to reconnecting or open.
	if s.state == StreamStateClosing && newState != StreamStateClosed && newState != StreamStateFailed {
		return
	}
	s.state = newState
	if err != nil && s.streamErr == nil {
		s.streamErr = err
	}
	if newState == StreamStateClosing || newState == StreamStateClosed || newState == StreamStateFailed {
		s.closed = true
	}
}

func (s *Stream) closedErrLocked() error {
	if s.state == StreamStateFailed && s.streamErr != nil {
		return fmt.Errorf("%w: %w", ErrClosed, s.streamErr)
	}
	return ErrClosed
}

// SetMaxFPS configures optional client-side frame pacing (advisory via ShouldSend).
// Pass nil to disable pacing.
func (s *Stream) SetMaxFPS(maxFPS *float64) error {
	if maxFPS != nil {
		v := *maxFPS
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
			return fmt.Errorf("%w: maxFPS must be finite and > 0, got %v", ErrInvalidConfig, v)
		}
	}
	s.mu.Lock()
	if maxFPS == nil {
		s.maxFPS = nil
	} else {
		v := *maxFPS
		s.maxFPS = &v
	}
	s.mu.Unlock()
	return nil
}

// ShouldSend reports whether a frame sent now would be admitted by maxFPS pacing.
// Callers should check ShouldSend BEFORE encoding a VP9 frame so already-encoded
// VP9 frames are never dropped mid-GOP.
func (s *Stream) ShouldSend() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.maxFPS == nil || !s.hasLastPaced {
		return true
	}
	return time.Since(s.lastPaced).Seconds() >= (1.0 / *s.maxFPS)-1e-6
}

// SendVP9 validates a raw VP9 frame (seq=0 must be a keyframe), buffers it for
// keyframe-aligned replay, and queues it for transmission.
// Already-encoded VP9 frames are never silently dropped by max_fps pacing.
// Sequence assignment and outbound enqueue happen under the same lock so concurrent
// senders never put frames on the wire out of order.
func (s *Stream) SendVP9(vp9 []byte) (uint64, error) {
	return s.sendVP9(vp9, nil)
}

// SendVP9At uses a strictly increasing timestamp in milliseconds since stream start.
func (s *Stream) SendVP9At(vp9 []byte, tMS uint64) (uint64, error) {
	return s.sendVP9(vp9, &tMS)
}

func (s *Stream) sendVP9(vp9 []byte, timestamp *uint64) (uint64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed || s.state == StreamStateClosing || s.state == StreamStateClosed || s.state == StreamStateFailed {
		return 0, s.closedErrLocked()
	}
	if len(s.outbound) == cap(s.outbound) {
		return 0, fmt.Errorf("%w: outbound queue reached capacity (%d)", ErrQueueFull, maxOutboundQueueSize)
	}
	frame, err := s.log.vp9(vp9, timestamp)
	if err != nil {
		return 0, err
	}
	s.lastPaced = time.Now()
	s.hasLastPaced = true

	s.outbound <- outboundCmd{vp9: &frame}
	return frame.Seq, nil
}

// SendImage queues a raw JPEG/PNG/WebP image frame for an ingress edge transcoder
// (such as span-ingress), skipping local VP9 header inspection.
func (s *Stream) SendImage(img []byte) (uint64, error) {
	if len(img) == 0 {
		return 0, fmt.Errorf("%w: image payload must not be empty", ErrInvalidConfig)
	}
	payload := make([]byte, len(img))
	copy(payload, img)

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed || s.state == StreamStateClosing || s.state == StreamStateClosed || s.state == StreamStateFailed {
		return 0, s.closedErrLocked()
	}
	if s.maxFPS != nil && s.hasLastPaced {
		if time.Since(s.lastPaced).Seconds() < (1.0 / *s.maxFPS)-1e-6 {
			return 0, ErrFrameSkipped
		}
	}
	if len(s.outbound) == cap(s.outbound) {
		return 0, fmt.Errorf("%w: outbound queue reached capacity (%d)", ErrQueueFull, maxOutboundQueueSize)
	}
	seq, err := s.log.image()
	if err != nil {
		return 0, err
	}
	s.lastPaced = time.Now()
	s.hasLastPaced = true

	s.outbound <- outboundCmd{image: payload}
	return seq, nil
}

// ReceiveResult waits for the next raw FrameResult from the stream.
// Returns (nil, io.EOF) once the stream has ended cleanly and all results have been read,
// (nil, ctx.Err()) if ctx expires, or (nil, err) on fatal stream error (preserved across calls).
// After ErrResultOverflow, read again for the retained results.
func (s *Stream) ReceiveResult(ctx context.Context) (*FrameResult, error) {
	return s.results.recv(ctx)
}

// ReceiveEvent waits for the next filtered StreamEvent from the 8-Filter Engine.
// Returns (nil, io.EOF) once cleanly closed and drained, (nil, ctx.Err()) if ctx expires,
// or (nil, err) if the stream failed (preserved across calls).
func (s *Stream) ReceiveEvent(ctx context.Context) (*StreamEvent, error) {
	return s.events.recv(ctx)
}

// Values returns a snapshot of the current filtered watch values.
func (s *Stream) Values() map[string]any {
	s.engineMu.RLock()
	defer s.engineMu.RUnlock()
	return s.engine.Values()
}

// Events returns a copy of all emitted semantic events recorded in timeline order (bounded at 10,000).
func (s *Stream) Events() []StreamEvent {
	s.engineMu.RLock()
	defer s.engineMu.RUnlock()
	return s.engine.Events()
}

// TimelineText returns a human- and LLM-readable timeline summary of emitted events.
func (s *Stream) TimelineText() string {
	s.engineMu.RLock()
	defer s.engineMu.RUnlock()
	return s.engine.TimelineText()
}

// ServerAck returns the latest server-to-client ack sequence number.
func (s *Stream) ServerAck() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.log.replay.ServerAck()
}

// DroppedFrames returns cumulative ingress image drops grouped by reason.
func (s *Stream) DroppedFrames() map[string]uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	result := make(map[string]uint64, len(s.droppedFrames))
	for reason, n := range s.droppedFrames {
		result[reason] = n
	}
	return result
}

// ClientAck returns the latest client-to-server ack sequence number.
func (s *Stream) ClientAck() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.log.replay.ClientAck()
}

// Close flushes accepted outbound frames, sends {"type":"end"}, drains final state_ended
// events, stops the background WebSocket goroutine, and always calls DELETE /v1/streams/{id}.
// Concurrent or subsequent Close calls wait for the first Close (including DELETE) to finish.
func (s *Stream) Close(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	isFirst := false
	var alreadyFailed bool
	s.closeOnce.Do(func() {
		isFirst = true
		s.mu.Lock()
		alreadyFailed = s.state == StreamStateFailed
		if s.state != StreamStateClosed && !alreadyFailed {
			s.state = StreamStateClosing
		}
		s.closed = true
		if !s.endReqClosed {
			s.endReqClosed = true
			s.drainDeadline = time.Now().Add(defaultEndDrainTimeout)
			s.drainCanceled = ctx.Done()
			if deadline, ok := ctx.Deadline(); ok && deadline.Before(s.drainDeadline) {
				s.drainDeadline = deadline
			}
			close(s.endReqCh)
		}
		s.mu.Unlock()
	})

	if !isFirst {
		select {
		case <-s.closeDone:
			return s.closeErr
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	defer close(s.closeDone)

	var waitErr error
	select {
	case <-s.workerDone:
	case <-ctx.Done():
		waitErr = ctx.Err()
		// watchDrain interrupts the socket. Finish publishing terminal events
		// and release the connection before deleting the remote stream.
		<-s.workerDone
	}

	// Always attempt a single fast best-effort DELETE (<= 5s, no retry loop)
	// even if the caller's drain ctx expired.
	delCtx, cancelDel := context.WithTimeout(context.WithoutCancel(ctx), defaultEndDrainTimeout)
	defer cancelDel()
	delErr := s.client.deleteStreamOnce(delCtx, s.id)
	var drainErr error
	if !alreadyFailed {
		drainErr = s.Err()
	}
	s.closeErr = errors.Join(drainErr, waitErr, delErr)
	return s.closeErr
}
