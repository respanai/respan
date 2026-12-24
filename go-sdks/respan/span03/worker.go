package span03

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"time"

	"github.com/gorilla/websocket"
)

// One worker owns the active socket, its reader and the replay buffer.
type streamWorker struct {
	*Stream
	conn             *websocket.Conn
	readerCancel     chan struct{}
	readCh           <-chan wsReadEvent
	readerDone       <-chan struct{}
	imageWriteFailed bool
	reconnecting     bool
	retryWindow      reconnectWindow
}

func (w *streamWorker) attach(conn *websocket.Conn) {
	w.conn = conn
	w.readerCancel = make(chan struct{})
	w.readCh, w.readerDone = startWSReader(conn, w.client.pongTimeout, w.readerCancel)
	go w.watchDrain(conn, w.readerCancel)
}

// Writes already in progress cannot observe a later Close. At the drain deadline
// interrupt the socket itself, which is safe concurrently with Gorilla's writer.
func (s *Stream) watchDrain(socket io.Closer, detached <-chan struct{}) {
	select {
	case <-detached:
		return
	case <-s.endReqCh:
	}
	timer := time.NewTimer(time.Until(s.drainDeadline))
	defer timer.Stop()
	select {
	case <-detached:
		return
	case <-s.drainCanceled:
	case <-timer.C:
	}
	_ = socket.Close()
}

func (w *streamWorker) detach() {
	if w.readerCancel != nil {
		close(w.readerCancel)
		w.readerCancel = nil
	}
	if w.conn != nil {
		_ = w.conn.Close()
		w.conn = nil
	}
	if w.readerDone != nil {
		<-w.readerDone
		w.readerDone = nil
	}
	w.readCh = nil
}

func (w *streamWorker) retry() {
	s := w.Stream
	w.reconnecting = true
	s.mu.Lock()
	w.retryWindow.begin(s.log.replay)
	s.mu.Unlock()
	s.transition(StreamStateReconnecting, nil)
}

func (w *streamWorker) reconnect(closeCtx context.Context) bool {
	s := w.Stream
	w.detach()
	deadline := w.retryWindow.deadline
	next, seq, err := w.resume(closeCtx)
	if errors.Is(err, ErrClosed) || closeCtx.Err() != nil {
		if next != nil {
			_ = next.Close()
		}
		return w.finish(true)
	}
	if next == nil && err == nil {
		return w.finish(false)
	}
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			err = fmt.Errorf("%w: failed to reconnect within hold_seconds (%s)", ErrTransport, w.retryWindow.hold)
		}
		s.transition(StreamStateFailed, err)
		return false
	}
	w.attach(next)
	w.reconnecting = false
	s.mu.Lock()
	frames, err := s.log.replay.Resume(seq)
	images := s.log.images.unanswered()
	s.mu.Unlock()
	if err != nil {
		s.transition(StreamStateFailed, err)
		return false
	}
	err = replayFrames(closeCtx, next, frames, images, deadline)
	if err != nil {
		return w.writeFailed(err, time.Time{})
	}
	w.imageWriteFailed = false
	w.retryWindow.attached(s.ServerAck())
	s.transition(StreamStateOpen, nil)
	return true
}

func (w *streamWorker) write(cmd outboundCmd, deadline time.Time) error {
	payload := cmd.image
	if f := cmd.vp9; f != nil {
		w.mu.Lock()
		w.log.replay.retain(*f)
		w.mu.Unlock()
		payload = packFrame(f.Seq, f.VP9, f.TMS)
	} else {
		w.mu.Lock()
		w.log.images.recordSent(cmd.image)
		w.mu.Unlock()
	}
	if deadline.IsZero() {
		deadline = time.Now().Add(defaultWSWriteTimeout)
	}
	if err := w.conn.SetWriteDeadline(deadline); err != nil {
		return err
	}
	return w.conn.WriteMessage(websocket.BinaryMessage, payload)
}

func (w *streamWorker) sendControl(msg clientMsg, deadline time.Time) error {
	if deadline.IsZero() {
		deadline = time.Now().Add(defaultWSWriteTimeout)
	}
	if err := w.conn.SetWriteDeadline(deadline); err != nil {
		return err
	}
	payload, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	return w.conn.WriteMessage(websocket.TextMessage, payload)
}

// A failed write may race the reader publishing a final result and Close.
// Give the reader a bounded chance to report the peer's reason before detach.
func (w *streamWorker) writeFailed(err error, deadline time.Time) bool {
	until := time.Now().Add(100 * time.Millisecond)
	ending := !deadline.IsZero()
	if ending && deadline.Before(until) {
		until = deadline
	}
	// Process the finite backlog already in memory even if the write used up the budget.
	for n := len(w.readCh); n > 0; n-- {
		ev := <-w.readCh
		if !w.receive(ev, true, ending, true) {
			return false
		}
		if w.reconnecting {
			return true
		}
	}
	wait := time.Until(until)
	timer := time.NewTimer(wait)
	defer timer.Stop()
	for {
		select {
		case ev, ok := <-w.readCh:
			if !w.receive(ev, ok, ending, true) {
				return false
			}
			if w.reconnecting {
				return true
			}
		case <-timer.C:
			if ending {
				w.transition(StreamStateFailed, fmt.Errorf("%w: write failed during drain: %v", ErrTransport, err))
				return false
			}
			w.retry()
			return true
		}
	}
}

func (s *Stream) runLoop(initialConn *websocket.Conn) {
	defer close(s.workerDone)
	w := streamWorker{Stream: s, retryWindow: newReconnectWindow(s.created.HoldSeconds)}
	w.attach(initialConn)
	defer func() {
		w.detach()
		s.mu.Lock()
		if s.state != StreamStateFailed {
			s.state = StreamStateClosed
		}
		s.closed = true
		s.outbound = nil
		s.log.finish()
		termErr := s.streamErr
		s.mu.Unlock()
		s.engineMu.Lock()
		finalEvents := s.engine.Finish("stream_ended")
		s.engineMu.Unlock()
		s.events.close(termErr, finalEvents...)
		s.results.close(termErr)
	}()

	var endTimer *time.Timer
	var endTimerC <-chan time.Time
	var drainDeadline time.Time
	ackTicker := time.NewTicker(defaultAckInterval)
	defer ackTicker.Stop()

	pingTicker := time.NewTicker(s.client.pingInterval)
	defer pingTicker.Stop()
	defer func() {
		if endTimer != nil {
			endTimer.Stop()
		}
	}()

	closeCtx, cancelClose := context.WithCancel(context.Background())
	defer cancelClose()
	go func() {
		select {
		case <-s.endReqCh:
			cancelClose()
		case <-closeCtx.Done():
		}
	}()

	var lastSentAck uint64
	acknowledge := func(force bool) error {
		seq := s.ClientAck()
		if seq <= lastSentAck || (!force && seq-lastSentAck < ackEveryResults) {
			return nil
		}
		if err := w.sendControl(newClientAck(seq), drainDeadline); err != nil {
			return err
		}
		lastSentAck = seq
		return nil
	}
	endCh := s.endReqCh
	outbound := s.outbound
	for {
		if w.reconnecting {
			if !w.reconnect(closeCtx) {
				return
			}
			continue
		}
		sendEnd := endTimer != nil && outbound != nil && len(outbound) == 0
		if err := acknowledge(sendEnd); err != nil {
			if !w.writeFailed(err, drainDeadline) {
				return
			}
			continue
		}
		if sendEnd {
			if err := w.sendControl(newClientEnd(), drainDeadline); err != nil {
				w.writeFailed(err, drainDeadline)
				return
			}
			outbound = nil
		}
		select {
		case <-endCh:
			endCh = nil
			drainDeadline = s.drainDeadline
			endTimer = time.NewTimer(time.Until(drainDeadline))
			endTimerC = endTimer.C
		case <-endTimerC:
			s.transition(StreamStateFailed, fmt.Errorf("%w: drain timed out", ErrTransport))
			return

		case <-ackTicker.C:
			if err := acknowledge(true); err != nil && !w.writeFailed(err, drainDeadline) {
				return
			}
		case <-pingTicker.C:
			if endTimer != nil {
				continue
			}
			if err := w.conn.WriteControl(websocket.PingMessage, nil, time.Now().Add(defaultWSWriteTimeout)); err != nil {
				if !w.writeFailed(err, drainDeadline) {
					return
				}
			}

		case cmd := <-outbound:
			select {
			case s.writeProgress <- struct{}{}:
			default:
			}
			if err := w.write(cmd, drainDeadline); err != nil {
				w.imageWriteFailed = cmd.vp9 == nil
				if !w.writeFailed(err, drainDeadline) {
					return
				}
			}
		case ev, ok := <-w.readCh:
			if !w.receive(ev, ok, endTimer != nil, false) {
				return
			}
		}
	}
}

func (w *streamWorker) finish(checkDelivery bool) bool {
	if checkDelivery {
		w.mu.Lock()
		pending := w.imageWriteFailed || w.log.hasPending(w.log.images.sent)
		w.mu.Unlock()
		if pending {
			w.transition(StreamStateFailed, fmt.Errorf("%w: closed with undelivered frames", ErrTransport))
			return false
		}
	}
	w.transition(StreamStateClosed, nil)
	return false
}

func (w *streamWorker) receive(ev wsReadEvent, ok, ending, failedWrite bool) bool {
	s := w.Stream
	if !ok {
		if ending {
			s.transition(StreamStateFailed, fmt.Errorf("%w: connection lost during drain", ErrTransport))
			return false
		}
		w.retry()
		return true
	}
	if ev.err != nil {
		var ce *websocket.CloseError
		if errors.As(ev.err, &ce) {
			action := classifyCloseCode(ce.Code)
			if action == closeActionCleanEnd {
				return w.finish(true)
			}
			if action.Retryable() && !ending {
				w.retry()
				return true
			}
			if !action.Retryable() {
				s.transition(StreamStateFailed, closeErrorToAPIError(ce))
				return false
			}
		}
		if ending {
			s.transition(StreamStateFailed, fmt.Errorf("%w: connection lost during drain: %v", ErrTransport, ev.err))
			return false
		}
		w.retry()
		return true
	}

	if ev.msgType != websocket.TextMessage {
		return true
	}
	// Strictly validate incoming server JSON; fail stream on malformed message.
	msg, err := parseServerMsg(ev.data)
	if err != nil {
		s.transition(StreamStateFailed, err)
		return false
	}
	switch msg.Type {
	case "ack":
		s.mu.Lock()
		s.log.replay.ApplyServerAck(msg.Seq)
		newServerAck := s.log.replay.ServerAck()
		s.mu.Unlock()
		w.retryWindow.progress(0, newServerAck)
	case "dropped":
		s.mu.Lock()
		if msg.HasDropSeq {
			if msg.Seq < s.log.replay.ClientAck() {
				s.mu.Unlock()
				return true
			}
			s.log.replay.RecordResultReceived(msg.Seq)
			w.retryWindow.progress(s.log.replay.ClientAck(), 0)
		}
		if s.droppedFrames == nil {
			s.droppedFrames = make(map[string]uint64)
		}
		total := s.droppedFrames[msg.Reason]
		s.droppedFrames[msg.Reason] = total + min(msg.Count, ^uint64(0)-total)
		s.mu.Unlock()
	case "result":
		if err := w.deliver(msg); err != nil {
			s.transition(StreamStateFailed, err)
			return false
		}
	case "ended":
		return w.finish(failedWrite)
	}
	return true
}

func (w *streamWorker) deliver(msg *serverMsg) error {
	s := w.Stream
	for _, ans := range msg.Answers {
		if err := validateAnswerKind(s.questionKinds[ans.Question], ans); err != nil {
			return err
		}
	}
	s.mu.Lock()
	if msg.Seq < s.log.replay.ClientAck() {
		s.mu.Unlock()
		return nil
	}
	input := msg.Seq
	if msg.ClientSeq != nil {
		input = *msg.ClientSeq
		if !s.log.images.answer(input) {
			// An image resent after a reconnect, answered twice by an older gateway.
			s.log.replay.RecordResultReceived(msg.Seq)
			newClientAck := s.log.replay.ClientAck()
			s.mu.Unlock()
			w.retryWindow.progress(newClientAck, 0)
			return nil
		}
	}
	t := s.log.resultTime(input)
	s.log.replay.RecordResultReceived(msg.Seq)
	newClientAck := s.log.replay.ClientAck()
	s.mu.Unlock()

	fr := msg.frameResult(t)
	s.engineMu.Lock()
	emitted := s.engine.ProcessFrame(fr)
	s.engineMu.Unlock()

	w.retryWindow.progress(newClientAck, 0)

	for _, sev := range emitted {
		s.events.push(&sev)
	}
	s.results.push(fr)
	return nil
}
