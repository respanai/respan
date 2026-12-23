package span03

import "fmt"

const (
	// defaultMaxBufferBytes is the default maximum replay buffer memory (~40 MiB).
	defaultMaxBufferBytes = 40 * 1024 * 1024
	// defaultMaxBufferFrames is the default maximum buffered frames (3,600 frames = 6 min @ 10fps).
	defaultMaxBufferFrames = 3600
	minBufferBytes         = 64 * 1024
)

// bufferedFrame holds one validated VP9 frame in the client replay buffer.
type bufferedFrame struct {
	TMS        uint64
	Seq        uint64
	IsKeyframe bool
	VP9        []byte
}

// replayBuffer retains VP9 frames unacked by the Span-03 v2 controller so reconnects
// can replay from a decodable keyframe boundary without frame loss.
type replayBuffer struct {
	frames           []bufferedFrame
	totalBytes       int
	maxBytes         int
	maxFrames        int
	nextSeq          uint64
	attempted        uint64
	serverAck        uint64
	clientAck        uint64
	awaitingKeyframe bool
}

// newReplayBuffer creates a replayBuffer with the given byte and frame capacity caps.
func newReplayBuffer(maxBytes, maxFrames int) *replayBuffer {
	if maxBytes < minBufferBytes {
		maxBytes = minBufferBytes
	}
	if maxFrames < 1 {
		maxFrames = 1
	}
	return &replayBuffer{
		maxBytes:  maxBytes,
		maxFrames: maxFrames,
	}
}

// newDefaultReplayBuffer creates a replayBuffer with defaultMaxBufferBytes and defaultMaxBufferFrames.
func newDefaultReplayBuffer() *replayBuffer {
	return newReplayBuffer(defaultMaxBufferBytes, defaultMaxBufferFrames)
}

// ServerAck returns the latest server-to-client ack sequence number.
func (b *replayBuffer) ServerAck() uint64 { return b.serverAck }

// ClientAck returns the latest client-to-server ack sequence number.
func (b *replayBuffer) ClientAck() uint64 { return b.clientAck }

// Len returns the number of currently buffered frames.
func (b *replayBuffer) Len() int { return len(b.frames) }

// IsEmpty reports whether the buffer holds no frames.
func (b *replayBuffer) IsEmpty() bool { return len(b.frames) == 0 }

// TotalBytes returns the total payload bytes currently buffered.
func (b *replayBuffer) TotalBytes() int { return b.totalBytes }

// Push validates and records a raw VP9 frame, enforcing that seq=0 is a keyframe.
func (b *replayBuffer) Push(vp9 []byte) (uint64, error) {
	frame, err := b.reserve(vp9, 0)
	if err != nil {
		return 0, err
	}
	b.retain(frame)
	return frame.Seq, nil
}

// Reserve in producer order, but only charge replay capacity when the writer
// takes the frame. Queued frames cannot evict an in-flight replay batch.
func (b *replayBuffer) reserve(vp9 []byte, tMS uint64) (bufferedFrame, error) {
	info, err := ParseVP9Header(vp9)
	if err != nil {
		return bufferedFrame{}, err
	}
	if b.nextSeq == 0 && !info.IsKeyframe {
		return bufferedFrame{}, fmt.Errorf("%w: the first VP9 frame (seq=0) must be a keyframe", ErrInvalidVP9)
	}
	frame := bufferedFrame{TMS: tMS, Seq: b.nextSeq, IsKeyframe: info.IsKeyframe, VP9: append([]byte(nil), vp9...)}
	b.nextSeq++
	return frame, nil
}

func (b *replayBuffer) Resume(ack uint64) ([]bufferedFrame, error) {
	b.ApplyServerAck(ack)
	first := b.attempted
	if len(b.frames) > 0 {
		first = b.frames[0].Seq
	}
	if first > ack {
		return nil, ErrReplayExhausted
	}
	return b.FramesFrom(ack), nil
}

func (b *replayBuffer) retain(frame bufferedFrame) {
	b.attempted = frame.Seq + 1
	if frame.IsKeyframe {
		b.awaitingKeyframe = false
	} else if b.awaitingKeyframe {
		return
	}
	b.totalBytes += len(frame.VP9)
	b.frames = append(b.frames, frame)
	b.enforceCaps()
}

// RecordResultReceived monotonically advances client_ack to max(client_ack, seq+1).
func (b *replayBuffer) RecordResultReceived(seq uint64) {
	candidate := seq + 1
	if candidate < seq { // uint64 overflow saturation
		candidate = ^uint64(0)
	}
	if candidate > b.clientAck {
		b.clientAck = candidate
	}
}

// ApplyServerAck updates server_ack and trims frames strictly below ackSeq,
// snapping back to the preceding keyframe if ackSeq falls mid-GOP.
func (b *replayBuffer) ApplyServerAck(ackSeq uint64) {
	if ackSeq > b.serverAck {
		b.serverAck = ackSeq
	}
	trimBefore := b.serverAck
	pos := -1
	for i := range b.frames {
		if b.frames[i].Seq >= b.serverAck {
			pos = i
			break
		}
	}
	if pos >= 0 && !b.frames[pos].IsKeyframe {
		for i := pos - 1; i >= 0; i-- {
			if b.frames[i].IsKeyframe {
				trimBefore = b.frames[i].Seq
				break
			}
		}
	}
	drop := 0
	for drop < len(b.frames) && b.frames[drop].Seq < trimBefore {
		b.totalBytes -= len(b.frames[drop].VP9)
		if b.totalBytes < 0 {
			b.totalBytes = 0
		}
		drop++
	}
	if drop > 0 {
		b.dropFront(drop)
	}
}

// FramesFrom returns a snapshot of all buffered frames starting at the keyframe
// at or before fromSeq (for keyframe-aligned reconnect replay).
func (b *replayBuffer) FramesFrom(fromSeq uint64) []bufferedFrame {
	if len(b.frames) == 0 {
		return nil
	}
	idx := -1
	for i := range b.frames {
		if b.frames[i].Seq >= fromSeq {
			idx = i
			break
		}
	}
	if idx < 0 {
		return nil
	}
	startIdx := idx
	if !b.frames[idx].IsKeyframe {
		for i := idx - 1; i >= 0; i-- {
			if b.frames[i].IsKeyframe {
				startIdx = i
				break
			}
		}
	}
	out := make([]bufferedFrame, len(b.frames)-startIdx)
	copy(out, b.frames[startIdx:])
	return out
}

func (b *replayBuffer) enforceCaps() {
	for (b.totalBytes > b.maxBytes || len(b.frames) > b.maxFrames) && len(b.frames) > 1 {
		// Drop the oldest whole GOP (up to the next keyframe) so the head of
		// the buffer always remains a decodable keyframe.
		nextKF := -1
		for i := 1; i < len(b.frames); i++ {
			if b.frames[i].IsKeyframe {
				nextKF = i
				break
			}
		}
		if nextKF > 0 {
			for i := 0; i < nextKF; i++ {
				b.totalBytes -= len(b.frames[i].VP9)
				if b.totalBytes < 0 {
					b.totalBytes = 0
				}
			}
			b.dropFront(nextKF)
			continue
		}
		// A single GOP exceeded the buffer cap with no later keyframe.
		// Dropping only the head keyframe would leave an undecodable delta frame
		// at head, so drop the entire oversized GOP instead.
		b.dropFront(len(b.frames))
		b.awaitingKeyframe = true
		return
	}
	// Evict an oversized single frame (e.g. a keyframe exceeding maxBytes)
	// so totalBytes never violates maxBytes.
	if len(b.frames) == 1 && b.totalBytes > b.maxBytes {
		b.dropFront(1)
		b.awaitingKeyframe = true
	}
}

func (b *replayBuffer) dropFront(n int) {
	if n <= 0 {
		return
	}
	if n >= len(b.frames) {
		b.frames = nil
		b.totalBytes = 0
		return
	}
	remaining := make([]bufferedFrame, len(b.frames)-n)
	copy(remaining, b.frames[n:])
	b.frames = remaining
}
