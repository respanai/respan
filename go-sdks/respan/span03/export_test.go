package span03

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"strings"
)

// QuestionFromWatch maps a canonical watch specification (type, id, text, options)
// into a Span-03 v2 Question.
func QuestionFromWatch(watchType, id, text string, options []string) (Question, error) {
	if strings.TrimSpace(id) == "" {
		id = "w"
	}
	if strings.TrimSpace(text) == "" {
		text = id
	}
	switch watchType {
	case "yes_no":
		return Question{ID: id, Text: text, Kind: KindYesNo()}, nil
	case "choice":
		opts := options
		if len(opts) < MinChoiceOptions {
			opts = []string{"a", "b"}
		}
		return Question{ID: id, Text: text, Kind: KindChoice(opts...)}, nil
	case "moment":
		return Question{ID: id, Text: text, Kind: KindMoment()}, nil
	case "count", "number":
		return Question{ID: id, Text: text, Kind: KindCount()}, nil
	case "point", "points":
		return Question{ID: id, Text: text, Kind: KindPoints(false)}, nil
	case "box", "boxes":
		return Question{ID: id, Text: text, Kind: KindBoxes(false)}, nil
	default:
		return Question{}, fmt.Errorf("%w: unsupported watch type %q", ErrInvalidConfig, watchType)
	}
}

// ValidateSignalForKind verifies that a requested semantic signal ("state", "event",
// "count", "location") is compatible with the question's Kind.
func ValidateSignalForKind(signal string, kind Kind) error {
	switch signal {
	case "state":
		if kind.Type != KindTypeYesNo && kind.Type != KindTypeChoice {
			return fmt.Errorf("%w: a state signal needs a yes_no or choice watch, got %q", ErrInvalidConfig, kind.Type)
		}
	case "event":
		if kind.Type != KindTypeMoment {
			return fmt.Errorf("%w: an event signal needs a moment watch, got %q", ErrInvalidConfig, kind.Type)
		}
	case "count":
		if kind.Type != KindTypeCount {
			return fmt.Errorf("%w: a count signal needs a count watch, got %q", ErrInvalidConfig, kind.Type)
		}
	case "location":
		if kind.Type != KindTypePoints && kind.Type != KindTypeBoxes {
			return fmt.Errorf("%w: a location signal needs a points or boxes watch, got %q", ErrInvalidConfig, kind.Type)
		}
	default:
		return fmt.Errorf("%w: unknown signal kind %q", ErrInvalidConfig, signal)
	}
	return nil
}

// NewFilterEngineForSignal validates that signal matches q.Kind and constructs a FilterEngine
// configured for q with opts.
func NewFilterEngineForSignal(q Question, signal string, opts FilterOptions) (*FilterEngine, error) {
	if err := ValidateSignalForKind(signal, q.Kind); err != nil {
		return nil, err
	}
	return NewFilterEngine([]Question{q}, map[string]FilterOptions{q.ID: opts})
}

// Translate normalized fixture geometry to a wire value. The live filter owns confidence and selection.
func (lm *locationMachine) fixtureValue(obs observation) Value {
	if lm.isPoints {
		if obs.Where == nil || obs.Where.Point == nil {
			return ValuePoints(nil)
		}
		p := obs.Where.Point
		return ValuePoints([]Point{{X: float32(p[0]), Y: float32(p[1])}})
	}
	if obs.Where == nil || obs.Where.Box == nil {
		return ValueBoxes(nil)
	}
	b := obs.Where.Box
	return ValueBoxes([]Rect{{X0: float32(b[0]), Y0: float32(b[1]), X1: float32(b[2]), Y1: float32(b[3])}})
}

// ProcessObservation feeds a normalized observation for questionID through its
// configured filter machine and records any emitted events.
func (fe *FilterEngine) ProcessObservation(questionID string, obs observation) []StreamEvent {
	slot, ok := fe.machines[questionID]
	if !ok {
		return nil
	}
	emitted := slot.filterMachine.(interface {
		UpdateObs(observation) []StreamEvent
	}).UpdateObs(obs)
	fe.recordEvents(emitted)
	return emitted
}

// FinalState returns the canonical final-state snapshot map for questionID matching
// the schema verified by spec/signals/*.json.
func (fe *FilterEngine) FinalState(questionID string) (map[string]any, error) {
	slot, ok := fe.machines[questionID]
	if !ok {
		return nil, fmt.Errorf("%w: unknown question id %q", ErrInvalidConfig, questionID)
	}
	return slot.filterMachine.(interface{ snapshot() map[string]any }).snapshot(), nil
}

func (sm *stateMachine) snapshot() map[string]any {
	return map[string]any{"value": sm.CurrentValue(), "active": sm.Active(), "since": sm.Since()}
}
func (em *eventMachine) snapshot() map[string]any {
	return map[string]any{"count": em.Count, "last_fired": em.LastFired}
}
func (cm *countMachine) snapshot() map[string]any { return map[string]any{"value": cm.Level} }
func (lm *locationMachine) UpdateObs(obs observation) []StreamEvent {
	lm.updateV2(lm.fixtureValue(obs), derefFloat(obs.Conf))
	return nil
}
func (lm *locationMachine) snapshot() map[string]any {
	out := map[string]any{"box": nil, "point": nil}
	if len(lm.points) > 0 {
		p := lm.points[0]
		out["point"] = [2]float64{float64(p.X), float64(p.Y)}
	} else if len(lm.boxes) > 0 {
		b := lm.boxes[0]
		box := [4]float64{float64(b.X0), float64(b.Y0), float64(b.X1), float64(b.Y1)}
		out["box"] = box
		out["point"] = [2]float64{(box[0] + box[2]) / 2, (box[1] + box[3]) / 2}
	}
	return out
}

// AllStreamStates lists all canonical states in spec/protocol/state_machine.json.
var AllStreamStates = []StreamState{
	StreamStateConnecting,
	StreamStateOpen,
	StreamStateReconnecting,
	StreamStateClosing,
	StreamStateClosed,
	StreamStateFailed,
}

// ValidStateTransition returns the canonical next StreamState for a (from, event) pair
// according to spec/protocol/state_machine.json.
func ValidStateTransition(from StreamState, event string) (StreamState, bool) {
	switch from {
	case StreamStateConnecting:
		switch event {
		case "ws_initial_ack":
			return StreamStateOpen, true
		case "http_or_ws_fatal":
			return StreamStateFailed, true
		}
	case StreamStateOpen:
		switch event {
		case "server_ended", "ws_close_1000":
			return StreamStateClosed, true
		case "ws_close_retryable":
			return StreamStateReconnecting, true
		case "ws_close_fatal", "malformed_server_message":
			return StreamStateFailed, true
		case "client_close":
			return StreamStateClosing, true
		}
	case StreamStateReconnecting:
		switch event {
		case "ws_reattach_ack":
			return StreamStateOpen, true
		case "ws_close_fatal", "hold_deadline_expired":
			return StreamStateFailed, true
		case "client_close":
			return StreamStateClosing, true
		}
	case StreamStateClosing:
		switch event {
		case "server_ended":
			return StreamStateClosed, true
		case "drain_timeout", "terminal_error", "undelivered_frames":
			return StreamStateFailed, true
		}
	}
	return "", false
}

// MarshalJSON encodes serverMsg ensuring seq is always included for "ack" and "result"
// (including seq=0) and omitted for "ended".
func (m serverMsg) MarshalJSON() ([]byte, error) {
	switch m.Type {
	case "ack":
		return json.Marshal(struct {
			Type string `json:"type"`
			Seq  uint64 `json:"seq"`
		}{
			Type: m.Type,
			Seq:  m.Seq,
		})
	case "ended":
		return json.Marshal(struct {
			Type      string  `json:"type"`
			Reason    string  `json:"reason,omitempty"`
			DurationS float64 `json:"duration_s,omitempty"`
		}{
			Type:      m.Type,
			Reason:    m.Reason,
			DurationS: m.DurationS,
		})
	default:
		type alias serverMsg
		return json.Marshal(alias(m))
	}
}

// Test-only access for black-box protocol vectors.
type SpecObservation = observation

var RoundHalfToEven = roundHalfToEven

type BufferedFrame = bufferedFrame

var NewReplayBuffer = newReplayBuffer

type ClientMsg = clientMsg

const ServerMsgTypeUnknown = serverMsgTypeUnknown

type ServerMsg = serverMsg

var ParseServerMsg = parseServerMsg
var ClassifyCloseCode = classifyCloseCode

const DefaultHTTPRequestTimeout = defaultHTTPRequestTimeout
const DefaultWSConnectTimeout = defaultWSConnectTimeout
const DefaultEndDrainTimeout = defaultEndDrainTimeout
const AckEveryResults = ackEveryResults
const DefaultAckInterval = defaultAckInterval
const MaxResultQueueSize = maxResultQueueSize
const MaxEventQueueSize = maxEventQueueSize
const MaxOutboundQueueSize = maxOutboundQueueSize
const DefaultHoldSeconds = defaultHoldSeconds

// EncodeV2FrameAt writes the original elapsed milliseconds, including on replay.
func EncodeV2FrameAt(seq uint64, vp9 []byte, tMS uint64) ([]byte, error) {
	if _, err := ParseVP9Header(vp9); err != nil {
		return nil, err
	}
	return packFrame(seq, vp9, tMS), nil
}

// v2Frame holds a decoded header and a view of the original payload.
type v2Frame struct {
	Seq uint64
	TMS uint64
	VP9 []byte
}

// DecodeV2Frame validates a complete binary message and retains its timestamp.
func DecodeV2Frame(payload []byte) (v2Frame, error) {
	if len(payload) <= frameHeaderBytes {
		return v2Frame{}, fmt.Errorf("%w: binary frame too short (%d bytes; expected > %d)", ErrInvalidVP9, len(payload), frameHeaderBytes)
	}
	vp9 := payload[frameHeaderBytes:]
	if _, err := ParseVP9Header(vp9); err != nil {
		return v2Frame{}, err
	}
	return v2Frame{Seq: binary.BigEndian.Uint64(payload[:8]), TMS: binary.BigEndian.Uint64(payload[8:16]), VP9: vp9}, nil
}

// Let external conformance tests call the same parsers and validation as the worker.
var ParseHTTPError = parseHTTPError

func (fe *FilterEngine) ValidateAnswerKind(ans Answer) error {
	return validateAnswerKind(fe.machines[ans.Question].kind, ans)
}

// ImageResend exposes the kept-image log to the shared image_resend.json cases.
type ImageResend struct{ r imageResend }

const (
	MaxResendImages = maxResendImages
	MaxResendBytes  = maxResendBytes
)

func NewImageResend(maxImages, maxBytes int) *ImageResend {
	return &ImageResend{r: newImageResend(maxImages, maxBytes)}
}
func (i *ImageResend) RecordSent(image []byte)      { i.r.recordSent(image) }
func (i *ImageResend) Answer(clientSeq uint64) bool { return i.r.answer(clientSeq) }
func (i *ImageResend) ImageBase() *uint64           { return i.r.imageBase() }
func (i *ImageResend) Unanswered() [][]byte         { return i.r.unanswered() }
func (i *ImageResend) Sent() uint64                 { return i.r.sent }
