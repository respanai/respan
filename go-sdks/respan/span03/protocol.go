package span03

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"
	"time"
)

const (
	// DefaultBaseURL is the default Span Span-03 v2 API gateway URL.
	DefaultBaseURL = "https://gateway.respan.ai"
	// DefaultModel is the default model name for Span-03 v2 streams.
	DefaultModel = "span-03"
	// DefaultRes is the default stream resolution.
	DefaultRes uint16 = 640
	// defaultHoldSeconds is the default reconnect hold window in seconds.
	defaultHoldSeconds uint64 = 60
	// MinChoiceOptions is the minimum number of options in a choice question.
	MinChoiceOptions = 2
	// MaxChoiceOptions is the maximum number of options in a choice question.
	MaxChoiceOptions = 32

	// Canonical Span-03 v2 timeouts and queue limits (spec/protocol/state_machine.json).
	defaultHTTPRequestTimeout = 30 * time.Second
	defaultWSConnectTimeout   = 15 * time.Second
	defaultEndDrainTimeout    = 5 * time.Second
	defaultAckInterval        = 1 * time.Second
	ackEveryResults           = 32
	defaultWSWriteTimeout     = 10 * time.Second
	defaultWSPingInterval     = 15 * time.Second
	defaultWSPongTimeout      = 30 * time.Second

	maxResultQueueSize   = 1024
	maxEventQueueSize    = 1024
	maxOutboundQueueSize = 1024
)

// StreamState represents the explicit Span-03 v2 client connection state machine
// defined in spec/protocol/state_machine.json.
type StreamState string

const (
	StreamStateConnecting   StreamState = "connecting"
	StreamStateOpen         StreamState = "open"
	StreamStateReconnecting StreamState = "reconnecting"
	StreamStateClosing      StreamState = "closing"
	StreamStateClosed       StreamState = "closed"
	StreamStateFailed       StreamState = "failed"
)

// KindType identifies the variant of a Span-03 v2 question Kind or answer Value.
type KindType string

const (
	KindTypeYesNo  KindType = "yes_no"
	KindTypeCount  KindType = "count"
	KindTypeChoice KindType = "choice"
	KindTypePoints KindType = "points"
	KindTypeBoxes  KindType = "boxes"
	KindTypeMoment KindType = "moment"
)

// Kind describes the answer shape requested for a Question.
// It marshals and unmarshals using Span-03 v2 externally-tagged JSON:
//   - "yes_no"
//   - "count"
//   - {"choice": ["opt1", "opt2"]}
//   - {"points": {"heatmap": false}}
//   - {"boxes": {"heatmap": false}}
//   - "moment"
type Kind struct {
	Type    KindType
	Choices []string
	Heatmap bool
}

// KindYesNo creates a yes_no question Kind.
func KindYesNo() Kind { return Kind{Type: KindTypeYesNo} }

// KindCount creates a count question Kind.
func KindCount() Kind { return Kind{Type: KindTypeCount} }

// KindChoice creates a choice question Kind with the given options.
func KindChoice(options ...string) Kind {
	opts := make([]string, len(options))
	copy(opts, options)
	return Kind{Type: KindTypeChoice, Choices: opts}
}

// KindPoints creates a points question Kind with optional heatmap output.
func KindPoints(heatmap bool) Kind { return Kind{Type: KindTypePoints, Heatmap: heatmap} }

// KindBoxes creates a boxes question Kind with optional heatmap output.
func KindBoxes(heatmap bool) Kind { return Kind{Type: KindTypeBoxes, Heatmap: heatmap} }

// KindMoment creates a moment question Kind.
func KindMoment() Kind { return Kind{Type: KindTypeMoment} }

// MarshalJSON encodes Kind in Span-03 v2 externally-tagged JSON format.
func (k Kind) MarshalJSON() ([]byte, error) {
	switch k.Type {
	case KindTypeYesNo:
		return json.Marshal("yes_no")
	case KindTypeCount:
		return json.Marshal("count")
	case KindTypeMoment:
		return json.Marshal("moment")
	case KindTypeChoice:
		choices := k.Choices
		if choices == nil {
			choices = []string{}
		}
		return json.Marshal(struct {
			Choice []string `json:"choice"`
		}{Choice: choices})
	case KindTypePoints:
		return json.Marshal(struct {
			Points struct {
				Heatmap bool `json:"heatmap"`
			} `json:"points"`
		}{
			Points: struct {
				Heatmap bool `json:"heatmap"`
			}{Heatmap: k.Heatmap},
		})
	case KindTypeBoxes:
		return json.Marshal(struct {
			Boxes struct {
				Heatmap bool `json:"heatmap"`
			} `json:"boxes"`
		}{
			Boxes: struct {
				Heatmap bool `json:"heatmap"`
			}{Heatmap: k.Heatmap},
		})
	default:
		return nil, fmt.Errorf("%w: unsupported question kind %q", ErrInvalidConfig, k.Type)
	}
}

// UnmarshalJSON decodes Kind from Span-03 v2 externally-tagged JSON format.
func (k *Kind) UnmarshalJSON(data []byte) error {
	var str string
	if err := json.Unmarshal(data, &str); err == nil {
		switch KindType(str) {
		case KindTypeYesNo:
			*k = KindYesNo()
			return nil
		case KindTypeCount:
			*k = KindCount()
			return nil
		case KindTypeMoment:
			*k = KindMoment()
			return nil
		case KindTypePoints:
			*k = KindPoints(false)
			return nil
		case KindTypeBoxes:
			*k = KindBoxes(false)
			return nil
		default:
			return fmt.Errorf("unknown question kind %q", str)
		}
	}

	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil {
		return fmt.Errorf("invalid question kind JSON: %w", err)
	}
	if len(obj) != 1 {
		return fmt.Errorf("question kind object must have exactly 1 key, got %d", len(obj))
	}
	for key, raw := range obj {
		switch KindType(key) {
		case KindTypeChoice:
			var opts []string
			if err := json.Unmarshal(raw, &opts); err != nil {
				return fmt.Errorf("invalid choice options: %w", err)
			}
			*k = Kind{Type: KindTypeChoice, Choices: opts}
			return nil
		case KindTypePoints, KindTypeBoxes:
			var cfg struct {
				Heatmap *bool `json:"heatmap"`
			}
			if err := json.Unmarshal(raw, &cfg); err != nil || cfg.Heatmap == nil {
				return fmt.Errorf("%w: %s requires a boolean heatmap", ErrInvalidConfig, key)
			}
			if KindType(key) == KindTypePoints {
				*k = KindPoints(*cfg.Heatmap)
			} else {
				*k = KindBoxes(*cfg.Heatmap)
			}
			return nil
		default:
			return fmt.Errorf("unknown question kind %q", key)
		}
	}
	return fmt.Errorf("empty question kind")
}

// Question represents one question declared in POST /v1/streams.
type Question struct {
	ID   string `json:"id"`
	Text string `json:"text"`
	Kind Kind   `json:"type"`
}

// Validate checks that the question has a non-empty ID, non-empty text, and valid Kind.
func (q Question) Validate() error {
	if strings.TrimSpace(q.ID) == "" {
		return fmt.Errorf("%w: question id must not be empty", ErrInvalidConfig)
	}
	if strings.TrimSpace(q.Text) == "" {
		return fmt.Errorf("%w: question %q text must not be empty", ErrInvalidConfig, q.ID)
	}
	switch q.Kind.Type {
	case KindTypeYesNo, KindTypeCount, KindTypePoints, KindTypeBoxes, KindTypeMoment:
	case KindTypeChoice:
		if len(q.Kind.Choices) < MinChoiceOptions || len(q.Kind.Choices) > MaxChoiceOptions {
			return fmt.Errorf("%w: choice question %q requires %d..%d non-empty options",
				ErrInvalidConfig, q.ID, MinChoiceOptions, MaxChoiceOptions)
		}
		seenOpts := make(map[string]struct{}, len(q.Kind.Choices))
		for _, opt := range q.Kind.Choices {
			if strings.TrimSpace(opt) == "" {
				return fmt.Errorf("%w: choice question %q requires non-empty options", ErrInvalidConfig, q.ID)
			}
			if _, dup := seenOpts[opt]; dup {
				return fmt.Errorf("%w: choice question %q contains duplicate option %q", ErrInvalidConfig, q.ID, opt)
			}
			seenOpts[opt] = struct{}{}
		}
	default:
		return fmt.Errorf("%w: question %q has invalid kind %q", ErrInvalidConfig, q.ID, q.Kind.Type)
	}
	return nil
}

// StreamConfig is the POST /v1/streams request payload.
type StreamConfig struct {
	Model       string           `json:"model"`
	Res         uint16           `json:"res"`
	Questions   []Question       `json:"questions"`
	AnswersPerS map[string]uint8 `json:"answers_per_s,omitempty"`
	Metadata    map[string]any   `json:"metadata,omitempty"`
}

// NewStreamConfig returns a StreamConfig populated with Span-03 v2 defaults
// (model="span-03", res=640).
func NewStreamConfig(questions ...Question) StreamConfig {
	return StreamConfig{
		Model:     DefaultModel,
		Res:       DefaultRes,
		Questions: questions,
	}
}

// UnmarshalJSON decodes StreamConfig applying Span-03 defaults for omitted model/res.
func (c *StreamConfig) UnmarshalJSON(data []byte) error {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil || fields == nil {
		return fmt.Errorf("%w: stream config must be an object", ErrInvalidConfig)
	}
	for key, val := range fields {
		// Match encoding/json's case folding for struct fields.
		if isJSONNull(val) && (strings.EqualFold(key, "model") || strings.EqualFold(key, "res") || strings.EqualFold(key, "metadata")) {
			return fmt.Errorf("%w: %s cannot be null", ErrInvalidConfig, key)
		}
	}
	type alias StreamConfig
	aux := alias{
		Model: DefaultModel,
		Res:   DefaultRes,
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	*c = StreamConfig(aux)
	return nil
}

// Validate checks that the stream configuration is valid for POST /v1/streams.
func (c StreamConfig) Validate() error {
	if strings.TrimSpace(c.Model) == "" {
		return fmt.Errorf("%w: model must not be empty", ErrInvalidConfig)
	}
	for kind := range c.AnswersPerS {
		switch kind {
		case "yes_no", "count", "choice", "points", "boxes", "moment":
		default:
			return fmt.Errorf("%w: unknown question kind %q", ErrInvalidConfig, kind)
		}
	}
	if c.Res == 0 {
		return fmt.Errorf("%w: res must be > 0", ErrInvalidConfig)
	}
	if len(c.Questions) == 0 {
		return fmt.Errorf("%w: at least one question is required", ErrInvalidConfig)
	}
	_, err := validateQuestions(c.Questions)
	return err
}

func validateQuestions(questions []Question) (map[string]KindType, error) {
	seen := make(map[string]KindType, len(questions))
	for _, q := range questions {
		if err := q.Validate(); err != nil {
			return nil, err
		}
		if _, dup := seen[q.ID]; dup {
			return nil, fmt.Errorf("%w: duplicate question id %q", ErrInvalidConfig, q.ID)
		}
		seen[q.ID] = q.Kind.Type
	}
	return seen, nil
}

func validateAnswerKind(expected KindType, ans Answer) error {
	if expected != "" && ans.Value.Type != expected {
		return fmt.Errorf("%w: answer for %q has value type %q, expected %q",
			ErrProtocol, ans.Question, ans.Value.Type, expected)
	}
	return nil
}

// CreateStreamResponse is the HTTP 201 response from POST /v1/streams.
type CreateStreamResponse struct {
	ID          string  `json:"id"`
	WSURL       string  `json:"ws_url"`
	Token       string  `json:"token"`
	HoldSeconds float64 `json:"hold_seconds"`
}

// Keep the token and signed URL out of diagnostic output without changing wire JSON.
func (r CreateStreamResponse) String() string {
	return fmt.Sprintf("span03.CreateStreamResponse{ID:%q, HoldSeconds:%g}", r.ID, r.HoldSeconds)
}

func (r CreateStreamResponse) GoString() string { return r.String() }
func (r CreateStreamResponse) LogValue() slog.Value {
	return slog.GroupValue(slog.String("id", r.ID), slog.Float64("hold_seconds", r.HoldSeconds))
}

// UnmarshalJSON decodes CreateStreamResponse defaulting HoldSeconds to 60 if omitted.
func (r *CreateStreamResponse) UnmarshalJSON(data []byte) error {
	type alias CreateStreamResponse
	var decoded alias
	input := struct {
		*alias
		Hold *float64 `json:"hold_seconds"`
	}{&decoded, new(float64)}
	*input.Hold = float64(defaultHoldSeconds)
	if err := json.Unmarshal(data, &input); err != nil {
		return err
	}
	if input.Hold == nil || *input.Hold < 0 {
		return fmt.Errorf("invalid hold_seconds")
	}
	decoded.HoldSeconds = *input.Hold
	*r = CreateStreamResponse(decoded)
	return nil
}

// StreamStatus is the response from GET /v1/streams/{id}.
type StreamStatus struct {
	ID            string   `json:"id"`
	Status        *string  `json:"status,omitempty"`
	LastSeqIn     *uint64  `json:"last_seq_in,omitempty"`
	LastResultOut *uint64  `json:"last_result_out,omitempty"`
	DelayMS       *float64 `json:"delay_ms,omitempty"`
	ElapsedS      *float64 `json:"elapsed_s,omitempty"`
}

// Point is a normalized [0..1] 2D point with a confidence score.
type Point struct {
	X     float32 `json:"x"`
	Y     float32 `json:"y"`
	Score float32 `json:"score"`
}

// Rect is a normalized [0..1] bounding box with a confidence score.
type Rect struct {
	X0    float32 `json:"x0"`
	Y0    float32 `json:"y0"`
	X1    float32 `json:"x1"`
	Y1    float32 `json:"y1"`
	Score float32 `json:"score"`
}

// Heatmap is a patch heatmap grid (W*H bytes, row-major, base64-encoded on the JSON wire).
type Heatmap struct {
	W     uint16
	H     uint16
	Cells []byte
}

// A JSON string is required even for an empty heatmap. A bare []byte field
// would encode nil as null and accept JSON arrays as input.
type wireHeatmap struct {
	W     uint16 `json:"w"`
	H     uint16 `json:"h"`
	Cells string `json:"cells"`
}

func (h Heatmap) MarshalJSON() ([]byte, error) {
	return json.Marshal(wireHeatmap{h.W, h.H, base64.StdEncoding.EncodeToString(h.Cells)})
}

func (h *Heatmap) UnmarshalJSON(data []byte) error {
	var wire wireHeatmap
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	cells, err := base64.StdEncoding.DecodeString(wire.Cells)
	if err != nil {
		return fmt.Errorf("invalid heatmap base64 cells: %w", err)
	}
	*h = Heatmap{wire.W, wire.H, cells}
	return nil
}

// Value is a tagged answer value matching Kind in Span-03 v2 JSON.
type Value struct {
	Type   KindType
	Bool   bool
	Count  float64
	Choice string
	Points []Point
	Boxes  []Rect
}

// ValueYesNo constructs a yes_no answer Value.
func ValueYesNo(v bool) Value { return Value{Type: KindTypeYesNo, Bool: v} }

// ValueCount constructs a count answer Value.
func ValueCount(v float64) Value { return Value{Type: KindTypeCount, Count: v} }

// ValueChoice constructs a choice answer Value.
func ValueChoice(v string) Value { return Value{Type: KindTypeChoice, Choice: v} }

// ValuePoints constructs a points answer Value.
func ValuePoints(pts []Point) Value { return Value{Type: KindTypePoints, Points: pts} }

// ValueBoxes constructs a boxes answer Value.
func ValueBoxes(rects []Rect) Value { return Value{Type: KindTypeBoxes, Boxes: rects} }

// ValueMoment constructs a moment answer Value.
func ValueMoment(fired bool) Value { return Value{Type: KindTypeMoment, Bool: fired} }

// MarshalJSON encodes Value in Span-03 v2 externally-tagged JSON format.
func (v Value) MarshalJSON() ([]byte, error) {
	switch v.Type {
	case KindTypeYesNo:
		return json.Marshal(struct {
			YesNo bool `json:"yes_no"`
		}{YesNo: v.Bool})
	case KindTypeCount:
		return json.Marshal(struct {
			Count float64 `json:"count"`
		}{Count: v.Count})
	case KindTypeChoice:
		return json.Marshal(struct {
			Choice string `json:"choice"`
		}{Choice: v.Choice})
	case KindTypePoints:
		pts := v.Points
		if pts == nil {
			pts = []Point{}
		}
		return json.Marshal(struct {
			Points []Point `json:"points"`
		}{Points: pts})
	case KindTypeBoxes:
		bxs := v.Boxes
		if bxs == nil {
			bxs = []Rect{}
		}
		return json.Marshal(struct {
			Boxes []Rect `json:"boxes"`
		}{Boxes: bxs})
	case KindTypeMoment:
		return json.Marshal(struct {
			Moment bool `json:"moment"`
		}{Moment: v.Bool})
	default:
		return nil, fmt.Errorf("unsupported answer value type %q", v.Type)
	}
}

// UnmarshalJSON decodes Value from Span-03 v2 externally-tagged JSON format.
func (v *Value) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return fmt.Errorf("answer value must not be null")
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &obj); err != nil {
		return fmt.Errorf("invalid value JSON: %w", err)
	}
	if len(obj) != 1 {
		return fmt.Errorf("value object must have exactly 1 key, got %d", len(obj))
	}
	for key, raw := range obj {
		rawTrimmed := bytes.TrimSpace(raw)
		if len(rawTrimmed) == 0 || bytes.Equal(rawTrimmed, []byte("null")) {
			return fmt.Errorf("answer value for %q must not be null", key)
		}
		switch KindType(key) {
		case KindTypeYesNo:
			var b bool
			if err := json.Unmarshal(rawTrimmed, &b); err != nil {
				return fmt.Errorf("invalid yes_no value: %w", err)
			}
			*v = ValueYesNo(b)
			return nil
		case KindTypeCount:
			var n float64
			if err := json.Unmarshal(rawTrimmed, &n); err != nil {
				return fmt.Errorf("invalid count value: %w", err)
			}
			*v = ValueCount(n)
			return nil
		case KindTypeChoice:
			var s string
			if err := json.Unmarshal(rawTrimmed, &s); err != nil {
				return fmt.Errorf("invalid choice value: %w", err)
			}
			*v = ValueChoice(s)
			return nil
		case KindTypePoints:
			var locations []struct {
				X     *float32 `json:"x"`
				Y     *float32 `json:"y"`
				Score float32  `json:"score"`
			}
			if err := json.Unmarshal(rawTrimmed, &locations); err != nil {
				return fmt.Errorf("invalid points value: %w", err)
			}
			pts := make([]Point, len(locations))
			for i, p := range locations {
				if p.X == nil || p.Y == nil {
					return fmt.Errorf("point %d requires x and y", i)
				}
				pts[i] = Point{X: *p.X, Y: *p.Y, Score: p.Score}
			}
			*v = ValuePoints(pts)
			return nil
		case KindTypeBoxes:
			var locations []struct {
				X0    *float32 `json:"x0"`
				Y0    *float32 `json:"y0"`
				X1    *float32 `json:"x1"`
				Y1    *float32 `json:"y1"`
				Score float32  `json:"score"`
			}
			if err := json.Unmarshal(rawTrimmed, &locations); err != nil {
				return fmt.Errorf("invalid boxes value: %w", err)
			}
			bxs := make([]Rect, len(locations))
			for i, b := range locations {
				if b.X0 == nil || b.Y0 == nil || b.X1 == nil || b.Y1 == nil {
					return fmt.Errorf("box %d requires x0, y0, x1 and y1", i)
				}
				bxs[i] = Rect{X0: *b.X0, Y0: *b.Y0, X1: *b.X1, Y1: *b.Y1, Score: b.Score}
			}
			*v = ValueBoxes(bxs)
			return nil
		case KindTypeMoment:
			var b bool
			if err := json.Unmarshal(rawTrimmed, &b); err != nil {
				return fmt.Errorf("invalid moment value: %w", err)
			}
			*v = ValueMoment(b)
			return nil
		default:
			return fmt.Errorf("unknown answer value key %q", key)
		}
	}
	return fmt.Errorf("empty value object")
}

// Answer represents one question's answer on a single frame.
type Answer struct {
	Question   string   `json:"question"`
	Value      Value    `json:"value"`
	Confidence float64  `json:"confidence"`
	Heatmap    *Heatmap `json:"heatmap,omitempty"`
}

// clientMsg represents a client-to-server JSON WebSocket control message.
type clientMsg struct {
	Type string  `json:"type"`
	Seq  *uint64 `json:"seq,omitempty"`
}

// newClientAck creates a {"type":"ack","seq":seq} message.
func newClientAck(seq uint64) clientMsg {
	return clientMsg{Type: "ack", Seq: &seq}
}

// newClientEnd creates a {"type":"end"} message.
func newClientEnd() clientMsg {
	return clientMsg{Type: "end"}
}

// serverMsgTypeUnknown is assigned by parseServerMsg to forward-compatible server
// JSON messages with a valid, non-empty, unrecognized string "type" field.
const serverMsgTypeUnknown = "unknown"

// serverMsg represents a server-to-client JSON WebSocket message.
type serverMsg struct {
	HasDropSeq bool            `json:"-"`
	ClientSeq  *uint64         `json:"client_seq,omitempty"`
	Count      uint64          `json:"count,omitempty"`
	Type       string          `json:"type"`
	Seq        uint64          `json:"seq"`
	Answers    []Answer        `json:"answers,omitempty"`
	Error      json.RawMessage `json:"error,omitempty"`
	LatencyMS  float64         `json:"latency_ms,omitempty"`
	Reason     string          `json:"reason,omitempty"`
	DurationS  float64         `json:"duration_s,omitempty"`
}

// FrameResult is one received frame result exposed to callers.
type FrameResult struct {
	ClientSeq *uint64  `json:"client_seq,omitempty"`
	Seq       uint64   `json:"seq"`
	T         float64  `json:"t"`
	Answers   []Answer `json:"answers"`
	Error     *string  `json:"error,omitempty"`
	LatencyMS float64  `json:"latency_ms"`
}

// frameResult normalizes the wire error without losing structured per-frame failures.
func (msg *serverMsg) frameResult(t float64) *FrameResult {
	frame := &FrameResult{ClientSeq: msg.ClientSeq, Seq: msg.Seq, T: t, Answers: msg.Answers, LatencyMS: msg.LatencyMS}
	if frame.Answers == nil {
		frame.Answers = []Answer{}
	}
	if len(msg.Error) != 0 && !isJSONNull(msg.Error) {
		var message string
		if json.Unmarshal(msg.Error, &message) != nil {
			message = string(msg.Error)
		}
		frame.Error = &message
	}
	return frame
}

func isJSONNull(raw json.RawMessage) bool {
	t := bytes.TrimSpace(raw)
	return len(t) == 0 || bytes.Equal(t, []byte("null"))
}

func parseStrictUint64(raw json.RawMessage, field string) (uint64, error) {
	if isJSONNull(raw) {
		return 0, fmt.Errorf("%w: %s must be an integer, got null", ErrProtocol, field)
	}
	var v uint64
	if err := json.Unmarshal(raw, &v); err != nil {
		return 0, fmt.Errorf("%w: invalid %s", ErrProtocol, field)
	}
	return v, nil
}

// UnmarshalJSON uses the same required fields for recorded and live answers.
func (a *Answer) UnmarshalJSON(data []byte) error {
	parsed, err := parseStrictAnswer(data)
	if err == nil {
		*a = parsed
	}
	return err
}

func parseStrictAnswer(raw json.RawMessage) (Answer, error) {
	if isJSONNull(raw) {
		return Answer{}, fmt.Errorf("%w: answer entry must not be null", ErrProtocol)
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		return Answer{}, fmt.Errorf("%w: answer must be a JSON object", ErrProtocol)
	}
	qRaw, ok := obj["question"]
	if !ok || isJSONNull(qRaw) {
		return Answer{}, fmt.Errorf("%w: answer missing question field", ErrProtocol)
	}
	var qID string
	if err := json.Unmarshal(qRaw, &qID); err != nil || strings.TrimSpace(qID) == "" {
		return Answer{}, fmt.Errorf("%w: answer question must be a non-empty string", ErrProtocol)
	}

	vRaw, ok := obj["value"]
	if !ok || isJSONNull(vRaw) {
		return Answer{}, fmt.Errorf("%w: answer missing or null value", ErrProtocol)
	}
	var val Value
	if err := json.Unmarshal(vRaw, &val); err != nil {
		return Answer{}, fmt.Errorf("%w: invalid answer value", ErrProtocol)
	}

	var conf float64
	if cRaw := obj["confidence"]; isJSONNull(cRaw) || json.Unmarshal(cRaw, &conf) != nil {
		return Answer{}, fmt.Errorf("%w: missing or invalid confidence", ErrProtocol)
	}

	var hm *Heatmap
	if hRaw, ok := obj["heatmap"]; ok && !isJSONNull(hRaw) {
		var parsed Heatmap
		if err := json.Unmarshal(hRaw, &parsed); err != nil {
			return Answer{}, fmt.Errorf("%w: invalid heatmap", ErrProtocol)
		}
		hm = &parsed
	}

	return Answer{
		Question:   qID,
		Value:      val,
		Confidence: conf,
		Heatmap:    hm,
	}, nil
}

// parseServerMsg strictly decodes and validates a server-to-client Span-03 v2 JSON message.
// Any structural or type violation returns an error wrapping ErrProtocol.
func parseServerMsg(data []byte) (*serverMsg, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, fmt.Errorf("%w: server message must be a JSON object", ErrProtocol)
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &obj); err != nil {
		return nil, fmt.Errorf("%w: invalid server JSON object", ErrProtocol)
	}
	typeRaw, ok := obj["type"]
	if !ok || isJSONNull(typeRaw) {
		return nil, fmt.Errorf("%w: server message missing type", ErrProtocol)
	}
	var msgType string
	if err := json.Unmarshal(typeRaw, &msgType); err != nil || strings.TrimSpace(msgType) == "" {
		return nil, fmt.Errorf("%w: server message type must be a non-empty string", ErrProtocol)
	}

	msg := &serverMsg{Type: msgType}
	switch msgType {
	case "ack":
		seqRaw, ok := obj["seq"]
		if !ok {
			return nil, fmt.Errorf("%w: ack message missing seq", ErrProtocol)
		}
		seq, err := parseStrictUint64(seqRaw, "seq")
		if err != nil {
			return nil, err
		}
		msg.Seq = seq
		return msg, nil

	case "error":
		var message string
		if json.Unmarshal(obj["message"], &message) != nil || message == "" {
			message = "server error"
		}
		var code string
		if json.Unmarshal(obj["code"], &code) == nil && code != "" && code != "protocol_error" {
			// A WS error message terminates the session even for transient HTTP categories.
			kind, _ := classifyHTTPError(0, code)
			return nil, &APIError{Code: errorCodeFromAPICode(code, 0), Type: kind, Message: message}
		}
		return nil, fmt.Errorf("%w: %s", ErrProtocol, message)
	case "dropped":
		n, err := parseStrictUint64(obj["count"], "count")
		if err != nil || n == 0 || json.Unmarshal(obj["reason"], &msg.Reason) != nil || msg.Reason == "" {
			return nil, fmt.Errorf("%w: invalid dropped notification", ErrProtocol)
		}
		if raw, ok := obj["seq"]; ok {
			seq, err := parseStrictUint64(raw, "seq")
			if err != nil || seq == ^uint64(0) || n != 1 {
				return nil, fmt.Errorf("%w: invalid sequenced drop", ErrProtocol)
			}
			msg.Seq, msg.HasDropSeq = seq, true
		}
		msg.Count = n
		return msg, nil
	case "result":
		if raw, ok := obj["client_seq"]; ok {
			input, err := parseStrictUint64(raw, "client_seq")
			if err != nil {
				return nil, err
			}
			msg.ClientSeq = &input
		}
		seqRaw, ok := obj["seq"]
		if !ok {
			return nil, fmt.Errorf("%w: result message missing seq", ErrProtocol)
		}
		seq, err := parseStrictUint64(seqRaw, "seq")
		if err != nil {
			return nil, err
		}
		msg.Seq = seq

		if ansRaw, ok := obj["answers"]; ok && !isJSONNull(ansRaw) {
			var rawAnswers []json.RawMessage
			if err := json.Unmarshal(ansRaw, &rawAnswers); err != nil {
				return nil, fmt.Errorf("%w: result answers must be an array", ErrProtocol)
			}
			answers := make([]Answer, 0, len(rawAnswers))
			for _, ra := range rawAnswers {
				ans, err := parseStrictAnswer(ra)
				if err != nil {
					return nil, err
				}
				answers = append(answers, ans)
			}
			msg.Answers = answers
		} else if isJSONNull(obj["error"]) {
			return nil, fmt.Errorf("%w: result requires answers or error", ErrProtocol)
		}

		if errRaw, ok := obj["error"]; ok {
			msg.Error = errRaw
		}

		if latRaw, ok := obj["latency_ms"]; ok && !isJSONNull(latRaw) {
			var lat float64
			if err := json.Unmarshal(latRaw, &lat); err != nil {
				return nil, fmt.Errorf("%w: invalid latency_ms", ErrProtocol)
			}
			msg.LatencyMS = lat
		}
		return msg, nil

	case "ended":
		if rRaw, ok := obj["reason"]; ok && !isJSONNull(rRaw) {
			var reason string
			if err := json.Unmarshal(rRaw, &reason); err != nil {
				return nil, fmt.Errorf("%w: invalid ended reason", ErrProtocol)
			}
			switch reason {
			case "out_of_credits", "invalid", "model_error", "server_error", "buffer_full":
				kind, _ := classifyHTTPError(0, reason)
				return nil, &APIError{Code: ErrorCode(reason), Type: kind, Message: "stream ended: " + reason}
			}
			msg.Reason = reason
		}
		if dRaw, ok := obj["duration_s"]; ok && !isJSONNull(dRaw) {
			var dur float64
			if err := json.Unmarshal(dRaw, &dur); err != nil {
				return nil, fmt.Errorf("%w: invalid ended duration_s", ErrProtocol)
			}
			msg.DurationS = dur
		}
		return msg, nil

	default:
		// Treat unrecognized string "type" values as forward-compatible unknown
		// messages so the reader loop can ignore them cleanly instead of failing.
		return &serverMsg{Type: serverMsgTypeUnknown}, nil
	}
}
