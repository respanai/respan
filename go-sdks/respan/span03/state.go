package span03

import (
	"encoding/json"
	"fmt"
)

// stateMachine filters yes_no and choice observations with debounce, hysteresis,
// timeout, and min_conf.
type stateMachine struct {
	stateOps
	isYesNo bool
}

type stateOps interface {
	Active() bool
	Since() *float64
	CurrentValue() any
	UpdateObs(observation) []StreamEvent
	Finish(string) []StreamEvent
}

type stateFilter[T bool | string] struct {
	classify func(observation, T) (T, bool)
	tracked  func(T) bool

	name string

	debounceOn  float64
	debounceOff float64

	timeout        float64
	minConf        *float64
	hasCurrent     bool
	current        T
	stateID        string
	startT         float64
	peakConf       float64
	hasCandidate   bool
	candidate      T
	candidateSince float64
	candidateConf  float64
	hasLastT       bool
	lastT          float64
	lastSource     string
	count          uint64
}

// newStateMachine creates and validates a stateMachine for a yes_no or choice question.
func newStateMachine(name string, isYesNo bool, opts FilterOptions) (*stateMachine, error) {
	debounceOn, debounceOff := 0.6, 1.0
	if opts.Debounce != nil {
		debounceOn = opts.Debounce.On
		debounceOff = opts.Debounce.Off
	}
	if debounceOn < 0 || debounceOff < 0 {
		return nil, fmt.Errorf("%w: debounce times must be >= 0", ErrInvalidConfig)
	}
	var hyst *Hysteresis
	if opts.Hysteresis != nil {
		if !isYesNo {
			return nil, fmt.Errorf("%w: hysteresis applies to yes_no watches only", ErrInvalidConfig)
		}
		u, l := opts.Hysteresis.Upper, opts.Hysteresis.Lower
		if !(0.0 <= l && l <= u && u <= 1.0) {
			return nil, fmt.Errorf("%w: hysteresis needs (upper, lower) with 0 <= lower <= upper <= 1", ErrInvalidConfig)
		}
		hCopy := *opts.Hysteresis
		hyst = &hCopy
	}
	timeout := 3.0
	if opts.Timeout != nil {
		timeout = *opts.Timeout
	}
	var minConf *float64
	if opts.MinConf != nil {
		v := *opts.MinConf
		minConf = &v
	}

	if !isYesNo {
		return &stateMachine{stateOps: &stateFilter[string]{
			name: name, debounceOn: debounceOn, debounceOff: debounceOff, timeout: timeout, minConf: minConf,
			tracked: func(string) bool { return true },
			classify: func(obs observation, _ string) (string, bool) {
				choice, ok := obs.Value.(string)
				return choice, ok
			},
		}}, nil
	}
	return &stateMachine{isYesNo: true, stateOps: &stateFilter[bool]{
		name: name, debounceOn: debounceOn, debounceOff: debounceOff, timeout: timeout, minConf: minConf,
		tracked: func(b bool) bool { return b },
		classify: func(obs observation, current bool) (bool, bool) {
			if _, ok := obs.Probs["yes"]; hyst != nil && !ok && (obs.Conf == nil || obs.Value == nil) {
				return false, false
			}
			return classifyYesNo(obs, current, hyst), true
		},
	}}, nil
}

// Active reports whether the state machine currently holds an active tracked state.
func (sm *stateFilter[T]) Active() bool {
	return sm.hasCurrent && sm.tracked(sm.current)
}

// Since returns the start timestamp of the currently active state, or nil if inactive.
func (sm *stateFilter[T]) Since() *float64 {
	if sm.Active() {
		v := sm.startT
		return &v
	}
	return nil
}

// CurrentValue returns the current filtered state value (nil if none).
func (sm *stateFilter[T]) CurrentValue() any {
	if !sm.hasCurrent {
		return nil
	}
	return sm.current
}

func (sm *stateFilter[T]) delayFor(val T) float64 {
	if sm.tracked(val) {
		return sm.debounceOn
	}
	if sm.Active() {
		return sm.debounceOff
	}
	return 0.0
}

func classifyYesNo(obs observation, current bool, hysteresis *Hysteresis) bool {
	conf := derefFloat(obs.Conf)
	rawTruthy := toTruthy(obs.Value)
	if hysteresis == nil {
		return rawTruthy
	}
	var pYes float64
	if p, ok := obs.Probs["yes"]; ok {
		pYes = p
	} else if rawTruthy {
		pYes = conf
	} else {
		pYes = 1.0 - conf
	}
	if current {
		return pYes > hysteresis.Lower
	}
	return pYes >= hysteresis.Upper
}

func toTruthy(v any) bool {
	if v == nil {
		return false
	}
	switch x := v.(type) {
	case bool:
		return x
	case float64:
		return x != 0
	case float32:
		return x != 0
	case int:
		return x != 0
	case int64:
		return x != 0
	case uint64:
		return x != 0
	case json.Number:
		f, err := x.Float64()
		return err == nil && f != 0
	case string:
		return len(x) > 0
	default:
		return true
	}
}

func (sm *stateFilter[T]) endState(t float64, reason, source string) []StreamEvent {
	if !sm.Active() || sm.stateID == "" {
		return nil
	}
	id := sm.stateID
	sm.stateID = ""
	dur := t - sm.startT
	if dur < 0 {
		dur = 0
	}
	val := sm.current
	return []StreamEvent{
		{
			Type:     EventStateEnded,
			ID:       id,
			Name:     sm.name,
			Source:   source,
			T:        t,
			StartT:   floatPtr(sm.startT),
			Duration: floatPtr(dur),
			Value:    val,
			PeakConf: floatPtr(sm.peakConf),
			Reason:   reason,
		},
	}
}

// UpdateObs processes one observation and returns any newly emitted state events.
func (sm *stateFilter[T]) UpdateObs(obs observation) []StreamEvent {
	var events []StreamEvent
	var zero T
	t := obs.T
	if sm.hasLastT && t-sm.lastT > sm.timeout {
		events = append(events, sm.endState(sm.lastT, "stale", obs.Source)...)
		sm.hasCurrent = false
		sm.current = zero
		sm.hasCandidate = false
		sm.candidate = zero
	}
	sm.hasLastT = true
	sm.lastT = t
	sm.lastSource = obs.Source

	if sm.minConf != nil && derefFloat(obs.Conf) < *sm.minConf {
		return events
	}
	val, ok := sm.classify(obs, sm.current)
	if !ok {
		return events
	}
	conf := derefFloat(obs.Conf)

	if sm.hasCurrent && val == sm.current {
		sm.hasCandidate = false
		sm.candidate = zero
		if sm.Active() && conf > sm.peakConf {
			sm.peakConf = conf
		}
		return events
	}

	if !sm.hasCandidate || val != sm.candidate {
		sm.hasCandidate = true
		sm.candidate = val
		sm.candidateSince = t
		sm.candidateConf = conf
	} else if conf > sm.candidateConf {
		sm.candidateConf = conf
	}

	if t-sm.candidateSince < sm.delayFor(val)-filterEpsilon {
		return events
	}

	begin := sm.candidateSince
	events = append(events, sm.endState(begin, "changed", obs.Source)...)
	var previous any
	if sm.hasCurrent {
		previous = sm.current
	}
	sm.hasCurrent = true
	sm.current = val
	sm.hasCandidate = false
	sm.candidate = zero

	if sm.tracked(val) {
		sm.count++
		id := fmt.Sprintf("%s-%d", sm.name, sm.count)
		sm.stateID = id
		sm.startT = begin
		sm.peakConf = sm.candidateConf
		events = append(events, StreamEvent{
			Type:       EventStateStarted,
			ID:         id,
			Name:       sm.name,
			Source:     obs.Source,
			T:          begin,
			ConfirmedT: floatPtr(t),
			Value:      val,
			Previous:   previous,
			Conf:       floatPtr(sm.candidateConf),
		})
	}
	return events
}

// Finish closes any active state with the given reason.
func (sm *stateFilter[T]) Finish(reason string) []StreamEvent {
	endT := sm.startT
	if sm.hasLastT {
		endT = sm.lastT
	}
	events := sm.endState(endT, reason, sm.lastSource)
	sm.hasCurrent, sm.hasCandidate, sm.hasLastT = false, false, false
	return events
}
