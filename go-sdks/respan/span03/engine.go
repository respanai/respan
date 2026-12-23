package span03

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

const (
	filterEpsilon     = 1e-6
	maxTimelineEvents = 10000
)

// DebounceSpec specifies a scalar or asymmetric (on, off) debounce duration in video seconds.
type DebounceSpec struct {
	On  float64
	Off float64
}

// DebounceScalar constructs a symmetric DebounceSpec where on == off == seconds.
func DebounceScalar(seconds float64) *DebounceSpec {
	return &DebounceSpec{On: seconds, Off: seconds}
}

// DebouncePair constructs an asymmetric (on, off) DebounceSpec.
func DebouncePair(on, off float64) *DebounceSpec {
	return &DebounceSpec{On: on, Off: off}
}

// MarshalJSON encodes DebounceSpec as [on, off] (or scalar when equal).
func (d DebounceSpec) MarshalJSON() ([]byte, error) {
	if d.On == d.Off {
		return json.Marshal(d.On)
	}
	return json.Marshal([2]float64{d.On, d.Off})
}

// UnmarshalJSON accepts either a single JSON number or a 2-element [on, off] array.
func (d *DebounceSpec) UnmarshalJSON(data []byte) error {
	var scalar *float64
	if err := json.Unmarshal(data, &scalar); err == nil && scalar != nil {
		d.On = *scalar
		d.Off = *scalar
		return nil
	}
	var arr []*float64
	if err := json.Unmarshal(data, &arr); err == nil {
		if len(arr) != 2 || arr[0] == nil || arr[1] == nil {
			return fmt.Errorf("%w: debounce requires one or two numbers", ErrInvalidConfig)
		}
		d.On = *arr[0]
		d.Off = *arr[1]
		return nil
	}
	return fmt.Errorf("%w: invalid debounce specification", ErrInvalidConfig)
}

// Hysteresis specifies (upper, lower) probability thresholds for yes_no state machines.
type Hysteresis struct {
	Upper float64
	Lower float64
}

// NewHysteresis constructs a Hysteresis pair.
func NewHysteresis(upper, lower float64) *Hysteresis {
	return &Hysteresis{Upper: upper, Lower: lower}
}

// MarshalJSON encodes Hysteresis as [upper, lower].
func (h Hysteresis) MarshalJSON() ([]byte, error) {
	return json.Marshal([2]float64{h.Upper, h.Lower})
}

// UnmarshalJSON accepts a 2-element [upper, lower] JSON array.
func (h *Hysteresis) UnmarshalJSON(data []byte) error {
	var arr []*float64
	if err := json.Unmarshal(data, &arr); err != nil {
		return fmt.Errorf("%w: hysteresis needs two values", ErrInvalidConfig)
	}
	if len(arr) != 2 || arr[0] == nil || arr[1] == nil {
		return fmt.Errorf("%w: hysteresis needs two numbers", ErrInvalidConfig)
	}
	h.Upper = *arr[0]
	h.Lower = *arr[1]
	return nil
}

// FilterOptions configures the 8 canonical client-side filter parameters for a question.
type FilterOptions struct {
	Debounce   *DebounceSpec `json:"debounce,omitempty"`
	Hysteresis *Hysteresis   `json:"hysteresis,omitempty"`
	Throttle   *float64      `json:"throttle,omitempty"`
	Timeout    *float64      `json:"timeout,omitempty"`
	Window     *float64      `json:"window,omitempty"`
	Deadband   *float64      `json:"deadband,omitempty"`
	Integer    *bool         `json:"integer,omitempty"`
	MinConf    *float64      `json:"min_conf,omitempty"`
}

// UnmarshalJSON rejects misspelled options instead of silently disabling a filter.
func (o *FilterOptions) UnmarshalJSON(data []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil || raw == nil {
		return fmt.Errorf("%w: filter options must be an object", ErrInvalidConfig)
	}
	if raw["minConf"] != nil && raw["min_conf"] != nil {
		return fmt.Errorf("%w: duplicate min_conf", ErrInvalidConfig)
	}
	var next FilterOptions
	fields := map[string]any{
		"debounce": &next.Debounce, "hysteresis": &next.Hysteresis,
		"throttle": &next.Throttle, "timeout": &next.Timeout,
		"window": &next.Window, "deadband": &next.Deadband, "integer": &next.Integer,
		"min_conf": &next.MinConf, "minConf": &next.MinConf,
	}
	for key, value := range raw {
		field, ok := fields[key]
		if !ok {
			return fmt.Errorf("%w: unknown filter option %q", ErrInvalidConfig, key)
		}
		if err := json.Unmarshal(value, field); err != nil {
			return fmt.Errorf("%w: %s: %v", ErrInvalidConfig, key, err)
		}
	}
	*o = next
	return nil
}

func (o FilterOptions) validate(kind KindType) error {
	for _, v := range []*float64{o.Throttle, o.Timeout, o.Window, o.Deadband, o.MinConf} {
		if v != nil && (math.IsNaN(*v) || math.IsInf(*v, 0) || *v < 0) {
			return fmt.Errorf("%w: filter values must be finite and >= 0", ErrInvalidConfig)
		}
	}
	if o.MinConf != nil && *o.MinConf > 1 {
		return fmt.Errorf("%w: min_conf must be <= 1", ErrInvalidConfig)
	}
	if d := o.Debounce; d != nil && (math.IsNaN(d.On) || math.IsNaN(d.Off) || math.IsInf(d.On, 0) || math.IsInf(d.Off, 0)) {
		return fmt.Errorf("%w: debounce must be finite", ErrInvalidConfig)
	}
	if (kind != KindTypeCount && (o.Window != nil || o.Deadband != nil || o.Integer != nil)) ||
		(kind != KindTypeMoment && o.Throttle != nil) ||
		(kind != KindTypeYesNo && kind != KindTypeChoice && (o.Timeout != nil || o.Debounce != nil || o.Hysteresis != nil)) {
		return fmt.Errorf("%w: incompatible filter for %s", ErrInvalidConfig, kind)
	}
	return nil
}

// WhereLoc holds optional spatial coordinates attached to an observation or event.
type WhereLoc struct {
	Point *[2]float64 `json:"point"`
	Box   *[4]float64 `json:"box"`
}

// observation normalizes model answers for the signal machines.
type observation struct {
	T      float64
	Source string
	Value  any
	Conf   *float64
	Probs  map[string]float64
	Fired  *bool
	Onset  *float64
	Where  *WhereLoc
}

// EventType identifies the kind of semantic StreamEvent emitted by FilterEngine.
type EventType string

const (
	EventStateStarted EventType = "state_started"
	EventStateEnded   EventType = "state_ended"
	EventFired        EventType = "event_fired"
	EventCountChanged EventType = "count_changed"
)

// StreamEvent is a typed semantic event emitted by FilterEngine and its state machines.
type StreamEvent struct {
	Type       EventType
	ID         string
	Name       string
	Source     string
	T          float64
	ConfirmedT *float64
	StartT     *float64
	Duration   *float64
	Value      any
	Previous   any
	Conf       *float64
	PeakConf   *float64
	Reason     string
	Where      *WhereLoc
}

// MarshalJSON emits the exact canonical JSON shape for each StreamEvent variant.
func (e StreamEvent) MarshalJSON() ([]byte, error) {
	switch e.Type {
	case EventStateStarted:
		return json.Marshal(struct {
			Type       EventType `json:"type"`
			T          float64   `json:"t"`
			Name       string    `json:"name"`
			Source     string    `json:"source"`
			ID         string    `json:"id"`
			Value      any       `json:"value"`
			Previous   any       `json:"previous"`
			ConfirmedT float64   `json:"confirmed_t"`
			Conf       float64   `json:"conf"`
		}{
			Type:       e.Type,
			T:          e.T,
			Name:       e.Name,
			Source:     e.Source,
			ID:         e.ID,
			Value:      e.Value,
			Previous:   e.Previous,
			ConfirmedT: derefFloat(e.ConfirmedT),
			Conf:       derefFloat(e.Conf),
		})
	case EventStateEnded:
		return json.Marshal(struct {
			Type     EventType `json:"type"`
			T        float64   `json:"t"`
			Name     string    `json:"name"`
			Source   string    `json:"source"`
			ID       string    `json:"id"`
			Value    any       `json:"value"`
			StartT   float64   `json:"start_t"`
			PeakConf float64   `json:"peak_conf"`
			Reason   string    `json:"reason"`
			Duration float64   `json:"duration"`
		}{
			Type:     e.Type,
			T:        e.T,
			Name:     e.Name,
			Source:   e.Source,
			ID:       e.ID,
			Value:    e.Value,
			StartT:   derefFloat(e.StartT),
			PeakConf: derefFloat(e.PeakConf),
			Reason:   e.Reason,
			Duration: derefFloat(e.Duration),
		})
	case EventFired:
		return json.Marshal(struct {
			Type   EventType `json:"type"`
			T      float64   `json:"t"`
			Name   string    `json:"name"`
			Source string    `json:"source"`
			Conf   float64   `json:"conf"`
			Where  *WhereLoc `json:"where"`
		}{
			Type:   e.Type,
			T:      e.T,
			Name:   e.Name,
			Source: e.Source,
			Conf:   derefFloat(e.Conf),
			Where:  e.Where,
		})
	case EventCountChanged:
		return json.Marshal(struct {
			Type     EventType `json:"type"`
			T        float64   `json:"t"`
			Name     string    `json:"name"`
			Source   string    `json:"source"`
			Value    any       `json:"value"`
			Previous any       `json:"previous"`
		}{
			Type:     e.Type,
			T:        e.T,
			Name:     e.Name,
			Source:   e.Source,
			Value:    e.Value,
			Previous: e.Previous,
		})
	default:
		return nil, fmt.Errorf("unknown event type %q", e.Type)
	}
}

func derefFloat(p *float64) float64 {
	if p == nil {
		return 0
	}
	return *p
}

func floatPtr(v float64) *float64 {
	return &v
}

// roundHalfToEven rounds x to the nearest integer with ties to even
// (matching Python's round() semantics pinned by spec/signals/).
func roundHalfToEven(x float64) float64 {
	if r := math.RoundToEven(x); r != 0 {
		return r
	}
	return 0
}

// eventMachine filters moment observations with throttle and min_conf.
type eventMachine struct {
	name          string
	throttle      float64
	minConf       *float64
	LastFired     *float64
	Count         uint64
	lastDelivered *float64
}

// newEventMachine creates and validates an eventMachine for a moment question.
func newEventMachine(name string, opts FilterOptions) (*eventMachine, error) {
	throttle := 0.0
	if opts.Throttle != nil {
		throttle = *opts.Throttle
	}
	if throttle < 0 {
		return nil, fmt.Errorf("%w: throttle must be >= 0", ErrInvalidConfig)
	}
	var minConf *float64
	if opts.MinConf != nil {
		v := *opts.MinConf
		minConf = &v
	}
	return &eventMachine{
		name:     name,
		throttle: throttle,
		minConf:  minConf,
	}, nil
}

func (em *eventMachine) UpdateObs(obs observation) []StreamEvent {
	if obs.Fired == nil || !*obs.Fired {
		return nil
	}
	conf := derefFloat(obs.Conf)
	if em.minConf != nil && conf < *em.minConf {
		return nil
	}
	onset := obs.T
	if obs.Onset != nil {
		onset = *obs.Onset
	}
	em.LastFired = floatPtr(onset)
	em.Count++
	if !em.admit(onset) {
		return nil
	}
	var whereCopy *WhereLoc
	if obs.Where != nil {
		w := *obs.Where
		whereCopy = &w
	}
	return []StreamEvent{
		{
			Type:   EventFired,
			Name:   em.name,
			Source: obs.Source,
			T:      onset,
			Conf:   floatPtr(conf),
			Where:  whereCopy,
		},
	}
}

// admit checks and updates the throttle gate for timestamp t.
func (em *eventMachine) admit(t float64) bool {
	if em.throttle <= 0 {
		return true
	}
	if em.lastDelivered != nil && t-*em.lastDelivered < em.throttle {
		return false
	}
	em.lastDelivered = floatPtr(t)
	return true
}

type countSample struct {
	t float64
	v float64
}

// countMachine filters count observations using a rolling median window, deadband,
// round-half-to-even integer quantization, and min_conf.
type countMachine struct {
	name     string
	window   float64
	deadband float64
	integer  bool
	minConf  *float64
	samples  []countSample
	Level    *float64
}

// newCountMachine creates and validates a countMachine for a count question.
func newCountMachine(name string, opts FilterOptions) (*countMachine, error) {
	window := 1.0
	if opts.Window != nil {
		window = *opts.Window
	}
	deadband := 0.6
	if opts.Deadband != nil {
		deadband = *opts.Deadband
	}
	if window < 0 || deadband < 0 {
		return nil, fmt.Errorf("%w: window and deadband must be >= 0", ErrInvalidConfig)
	}
	integer := true
	if opts.Integer != nil {
		integer = *opts.Integer
	}
	var minConf *float64
	if opts.MinConf != nil {
		v := *opts.MinConf
		minConf = &v
	}
	return &countMachine{
		name:     name,
		window:   window,
		deadband: deadband,
		integer:  integer,
		minConf:  minConf,
	}, nil
}

func coerceNumeric(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return 0, false
		}
		return x, true
	case float32:
		f := float64(x)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, false
		}
		return f, true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	case uint64:
		return float64(x), true
	case json.Number:
		f, err := x.Float64()
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, false
		}
		return f, true
	case bool:
		if x {
			return 1.0, true
		}
		return 0.0, true
	case string:
		if x == "" {
			return 0, false
		}
		f, err := strconv.ParseFloat(x, 64)
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, false
		}
		return f, true
	default:
		return 0, false
	}
}

// UpdateObs processes one numeric observation and emits CountChanged if the smoothed
// level moved past the deadband.
func (cm *countMachine) UpdateObs(obs observation) []StreamEvent {
	conf := derefFloat(obs.Conf)
	if cm.minConf != nil && conf < *cm.minConf {
		return nil
	}
	val, ok := coerceNumeric(obs.Value)
	if !ok {
		return nil
	}

	cm.samples = append(cm.samples, countSample{t: obs.T, v: val})
	drop := 0
	for drop < len(cm.samples) && obs.T-cm.samples[drop].t > cm.window {
		drop++
	}
	if drop > 0 {
		remaining := make([]countSample, len(cm.samples)-drop)
		copy(remaining, cm.samples[drop:])
		cm.samples = remaining
	}

	vals := make([]float64, len(cm.samples))
	for i, s := range cm.samples {
		vals[i] = s.v
	}
	sort.Float64s(vals)
	mid := len(vals) / 2
	var smoothed float64
	if len(vals)%2 == 1 {
		smoothed = vals[mid]
	} else {
		a, b := vals[mid-1], vals[mid]
		smoothed = (a + b) / 2
		if math.IsInf(smoothed, 0) {
			smoothed = a/2 + b/2
		}
	}

	if cm.Level != nil && math.Abs(smoothed-*cm.Level) < cm.deadband {
		return nil
	}
	level := smoothed
	if cm.integer {
		level = roundHalfToEven(smoothed)
	}
	if cm.Level != nil && *cm.Level == level {
		return nil
	}
	var prev any
	if cm.Level != nil {
		prev = *cm.Level
	}
	cm.Level = floatPtr(level)
	return []StreamEvent{
		{
			Type:     EventCountChanged,
			Name:     cm.name,
			Source:   obs.Source,
			T:        obs.T,
			Value:    level,
			Previous: prev,
		},
	}
}

// locationMachine tracks the latest confident point(s) or box(es).
type locationMachine struct {
	isPoints bool
	minConf  *float64
	points   []Point
	boxes    []Rect
}

// newLocationMachine creates a locationMachine for a points or boxes question.
func newLocationMachine(isPoints bool, opts FilterOptions) *locationMachine {
	var minConf *float64
	if opts.MinConf != nil {
		v := *opts.MinConf
		minConf = &v
	}
	return &locationMachine{
		isPoints: isPoints,
		minConf:  minConf,
		points:   []Point{},
		boxes:    []Rect{},
	}
}

func (lm *locationMachine) updateV2(value Value, conf float64) {
	if lm.minConf != nil && conf < *lm.minConf {
		return
	}
	switch value.Type {
	case KindTypePoints:
		pts := make([]Point, len(value.Points))
		copy(pts, value.Points)
		lm.points = pts
	case KindTypeBoxes:
		bxs := make([]Rect, len(value.Boxes))
		copy(bxs, value.Boxes)
		lm.boxes = bxs

	}
}

func (lm *locationMachine) currentValue() any {
	if lm.isPoints {
		out := make([]Point, len(lm.points))
		copy(out, lm.points)
		return out
	}
	out := make([]Rect, len(lm.boxes))
	copy(out, lm.boxes)
	return out
}

type filterMachine interface {
	answer(float64, Value, float64) []StreamEvent
	currentValue() any
}

func (sm *stateMachine) answer(t float64, v Value, conf float64) []StreamEvent {
	obs := observation{T: t, Source: DefaultModel, Conf: &conf, Value: v.Choice}
	if sm.isYesNo {
		obs.Value = v.Bool
	}
	return sm.UpdateObs(obs)
}

func (sm *stateMachine) currentValue() any { return sm.CurrentValue() }

func (em *eventMachine) answer(t float64, v Value, conf float64) []StreamEvent {
	return em.UpdateObs(observation{T: t, Source: DefaultModel, Conf: &conf, Fired: &v.Bool})
}

func (em *eventMachine) currentValue() any {
	if em.LastFired == nil {
		return nil
	}
	return *em.LastFired
}

func (cm *countMachine) answer(t float64, v Value, conf float64) []StreamEvent {
	return cm.UpdateObs(observation{T: t, Source: DefaultModel, Conf: &conf, Value: v.Count})
}

func (cm *countMachine) currentValue() any {
	if cm.Level == nil {
		return nil
	}
	return *cm.Level
}

func (lm *locationMachine) answer(_ float64, v Value, conf float64) []StreamEvent {
	lm.updateV2(v, conf)
	return nil
}

type registeredFilter struct {
	kind KindType
	filterMachine
}

// FilterEngine is the complete client-side perception state engine
// (8 canonical filters, semantic events, current values, and timeline).
type FilterEngine struct {
	order    []string
	machines map[string]registeredFilter
	events   []StreamEvent
	oldest   int
}

// NewFilterEngine constructs a FilterEngine for the declared stream questions and per-question filters.
func NewFilterEngine(questions []Question, filters map[string]FilterOptions) (*FilterEngine, error) {
	known, err := validateQuestions(questions)
	if err != nil {
		return nil, err
	}
	for key := range filters {
		if _, ok := known[key]; !ok {
			return nil, fmt.Errorf("%w: filter references unknown question id %q", ErrInvalidConfig, key)
		}
	}

	order := make([]string, 0, len(questions))
	machines := make(map[string]registeredFilter, len(questions))
	for _, q := range questions {
		opts := filters[q.ID]
		if err := opts.validate(q.Kind.Type); err != nil {
			return nil, err
		}
		slot := registeredFilter{kind: q.Kind.Type}
		switch q.Kind.Type {
		case KindTypeYesNo:
			sm, err := newStateMachine(q.ID, true, opts)
			if err != nil {
				return nil, err
			}
			slot.filterMachine = sm
		case KindTypeChoice:
			sm, err := newStateMachine(q.ID, false, opts)
			if err != nil {
				return nil, err
			}
			slot.filterMachine = sm
		case KindTypeMoment:
			em, err := newEventMachine(q.ID, opts)
			if err != nil {
				return nil, err
			}
			slot.filterMachine = em
		case KindTypeCount:
			cm, err := newCountMachine(q.ID, opts)
			if err != nil {
				return nil, err
			}
			slot.filterMachine = cm
		case KindTypePoints:
			slot.filterMachine = newLocationMachine(true, opts)
		case KindTypeBoxes:
			slot.filterMachine = newLocationMachine(false, opts)
		default:
			return nil, fmt.Errorf("%w: unsupported question kind %q", ErrInvalidConfig, q.Kind.Type)
		}
		order = append(order, q.ID)
		machines[q.ID] = slot
	}

	return &FilterEngine{
		order:    order,
		machines: machines,
	}, nil
}

func (fe *FilterEngine) recordEvents(emitted []StreamEvent) {
	for _, event := range emitted {
		if len(fe.events) < maxTimelineEvents {
			fe.events = append(fe.events, event)
			continue
		}
		fe.events[fe.oldest] = event
		fe.oldest = (fe.oldest + 1) % maxTimelineEvents
	}
}

// ProcessFrame feeds all answers in a FrameResult through the engine and returns
// any newly emitted semantic events.
func (fe *FilterEngine) ProcessFrame(frame *FrameResult) []StreamEvent {
	if len(fe.order) == 0 {
		return nil
	}
	var emitted []StreamEvent
	for _, ans := range frame.Answers {
		emitted = append(emitted, fe.processAnswer(frame.T, ans)...)
	}
	fe.recordEvents(emitted)
	return emitted
}

// processAnswer feeds a single Answer at video timestamp t through its question's machine.
func (fe *FilterEngine) processAnswer(t float64, ans Answer) []StreamEvent {
	slot, ok := fe.machines[ans.Question]
	if !ok || slot.kind != ans.Value.Type {
		return nil
	}
	return slot.answer(t, ans.Value, ans.Confidence)
}

// Finish closes all active state machines when a stream finishes.
func (fe *FilterEngine) Finish(reason string) []StreamEvent {
	var emitted []StreamEvent
	for _, name := range fe.order {
		if slot, ok := fe.machines[name].filterMachine.(interface{ Finish(string) []StreamEvent }); ok {
			emitted = append(emitted, slot.Finish(reason)...)
		}
	}
	fe.recordEvents(emitted)
	return emitted
}

// Values returns a snapshot of the current value for each filtered question.
func (fe *FilterEngine) Values() map[string]any {
	out := make(map[string]any, len(fe.order))
	for _, name := range fe.order {
		out[name] = fe.machines[name].currentValue()
	}
	return out
}

// Events returns a copy of all emitted events recorded in timeline order (bounded at 10,000).
func (fe *FilterEngine) Events() []StreamEvent {
	out := make([]StreamEvent, len(fe.events))
	n := copy(out, fe.events[fe.oldest:])
	copy(out[n:], fe.events[:fe.oldest])
	return out
}

// TimelineText renders a human- and LLM-readable timeline summary of recorded events.
func (fe *FilterEngine) TimelineText() string {
	lines := make([]string, 0, len(fe.events))
	for i := range fe.events {
		ev := fe.events[(i+fe.oldest)%len(fe.events)]
		switch ev.Type {
		case EventStateStarted:
			valBytes, _ := json.Marshal(ev.Value)
			lines = append(lines, fmt.Sprintf("%6.1fs  START  %s=%s (conf=%.2f)",
				ev.T, ev.Name, string(valBytes), derefFloat(ev.Conf)))
		case EventStateEnded:
			lines = append(lines, fmt.Sprintf("%6.1fs  END    %s (%.1fs, %s)",
				ev.T, ev.Name, derefFloat(ev.Duration), ev.Reason))
		case EventFired:
			lines = append(lines, fmt.Sprintf("%6.1fs  FIRED  %s (conf=%.2f)",
				ev.T, ev.Name, derefFloat(ev.Conf)))
		case EventCountChanged:
			prev := "none"
			if ev.Previous != nil {
				prev = fmt.Sprintf("%v", ev.Previous)
			}
			lines = append(lines, fmt.Sprintf("%6.1fs  COUNT  %s: %s -> %v",
				ev.T, ev.Name, prev, ev.Value))
		}
	}
	return strings.Join(lines, "\n")
}
