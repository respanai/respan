package span03_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	span03 "github.com/respanai/respan/go-sdks/respan/span03"
)

const signalTolerance = 1e-6

type signalSpecFile struct {
	Cases []signalSpecCase `json:"cases"`
}

type signalSpecCase struct {
	Description  string           `json:"description"`
	Signal       string           `json:"signal"`
	Watch        signalSpecWatch  `json:"watch"`
	Options      json.RawMessage  `json:"options"`
	Defaults     map[string]any   `json:"defaults"`
	Observations []map[string]any `json:"observations"`
	Finish       []string         `json:"finish"`
	Gate         bool             `json:"gate"`
	Raises       bool             `json:"raises"`
	Expected     *struct {
		Events json.RawMessage `json:"events"`
		Final  json.RawMessage `json:"final"`
	} `json:"expected"`
}

type signalSpecWatch struct {
	Type    string   `json:"type"`
	Text    string   `json:"text"`
	Name    string   `json:"name"`
	Options []string `json:"options"`
}

func parseSpecOptions(raw json.RawMessage) (span03.FilterOptions, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return span03.FilterOptions{}, nil
	}
	var opts span03.FilterOptions
	if err := json.Unmarshal(raw, &opts); err != nil {
		return span03.FilterOptions{}, err
	}
	return opts, nil
}

func parseSpecWhere(v any) *span03.WhereLoc {
	m, ok := v.(map[string]any)
	if !ok {
		return nil
	}
	var w span03.WhereLoc
	if ptRaw, ok := m["point"].([]any); ok && len(ptRaw) == 2 {
		x, ok0 := asFloat64(ptRaw[0])
		y, ok1 := asFloat64(ptRaw[1])
		if ok0 && ok1 {
			p := [2]float64{x, y}
			w.Point = &p
		}
	}
	if boxRaw, ok := m["box"].([]any); ok && len(boxRaw) == 4 {
		x0, ok0 := asFloat64(boxRaw[0])
		y0, ok1 := asFloat64(boxRaw[1])
		x1, ok2 := asFloat64(boxRaw[2])
		y1, ok3 := asFloat64(boxRaw[3])
		if ok0 && ok1 && ok2 && ok3 {
			b := [4]float64{x0, y0, x1, y1}
			w.Box = &b
		}
	}
	return &w
}

func asFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func parseSpecObs(defaults, raw map[string]any) span03.SpecObservation {
	merged := make(map[string]any, len(defaults)+len(raw))
	for k, v := range defaults {
		merged[k] = v
	}
	for k, v := range raw {
		merged[k] = v
	}

	obs := span03.SpecObservation{
		Source: "span-03-v14",
		Value:  merged["value"],
	}
	if t, ok := asFloat64(merged["t"]); ok {
		obs.T = t
	}
	if src, ok := merged["source"].(string); ok && src != "" {
		obs.Source = src
	}
	if c, ok := asFloat64(merged["conf"]); ok {
		obs.Conf = &c
	}
	if pm, ok := merged["probs"].(map[string]any); ok {
		obs.Probs = make(map[string]float64, len(pm))
		for k, v := range pm {
			if f, ok := asFloat64(v); ok {
				obs.Probs[k] = f
			}
		}
	}
	if b, ok := merged["fired"].(bool); ok {
		obs.Fired = &b
	}
	if o, ok := asFloat64(merged["onset"]); ok {
		obs.Onset = &o
	}
	if w, exists := merged["where"]; exists && w != nil {
		obs.Where = parseSpecWhere(w)
	}
	return obs
}

// runSignalCase executes every spec/signals/*.json case through the v2 FilterEngine
// (QuestionFromWatch -> NewFilterEngineForSignal -> ProcessObservation -> Finish -> FinalState),
// with zero test-harness-only shortcuts.
func runSignalCase(tc signalSpecCase) (map[string]any, error) {
	opts, err := parseSpecOptions(tc.Options)
	if err != nil {
		return nil, err
	}
	q, err := span03.QuestionFromWatch(tc.Watch.Type, tc.Watch.Name, tc.Watch.Text, tc.Watch.Options)
	if err != nil {
		return nil, err
	}
	// Ungated fixtures describe raw firings without a delivery throttle.
	if tc.Signal == "event" && !tc.Gate && opts.Throttle != nil && *opts.Throttle > 0 {
		opts.Throttle = nil
	}
	engine, err := span03.NewFilterEngineForSignal(q, tc.Signal, opts)
	if err != nil {
		return nil, err
	}

	events := make([]span03.StreamEvent, 0)
	for _, raw := range tc.Observations {
		emitted := engine.ProcessObservation(q.ID, parseSpecObs(tc.Defaults, raw))
		events = append(events, emitted...)
	}
	for _, reason := range tc.Finish {
		if reason == "" {
			reason = "session_ended"
		}
		events = append(events, engine.Finish(reason)...)
	}

	finalState, err := engine.FinalState(q.ID)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"events": events,
		"final":  finalState,
	}, nil
}

func sameJSONValue(actual, expected any) bool {
	if actual == nil && expected == nil {
		return true
	}
	if actual == nil || expected == nil {
		return false
	}
	if af, okA := asFloat64(actual); okA {
		if bf, okB := asFloat64(expected); okB {
			return math.Abs(af-bf) <= signalTolerance
		}
		return false
	}
	switch a := actual.(type) {
	case bool:
		b, ok := expected.(bool)
		return ok && a == b
	case string:
		b, ok := expected.(string)
		return ok && a == b
	case []any:
		b, ok := expected.([]any)
		if !ok || len(a) != len(b) {
			return false
		}
		for i := range a {
			if !sameJSONValue(a[i], b[i]) {
				return false
			}
		}
		return true
	case map[string]any:
		b, ok := expected.(map[string]any)
		if !ok || len(a) != len(b) {
			return false
		}
		for k, bv := range b {
			av, exists := a[k]
			if !exists || !sameJSONValue(av, bv) {
				return false
			}
		}
		return true
	default:
		return false
	}
}

func normalizeViaJSON(v any) (any, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	var out any
	if err := json.Unmarshal(b, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func TestSpecSignalsConformance(t *testing.T) {
	specDir := filepath.Join("..", "..", "..", "tests", "models", "spec", "signals")
	entries, err := os.ReadDir(specDir)
	if err != nil {
		t.Fatalf("read %s: %v", specDir, err)
	}
	var paths []string
	for _, entry := range entries {
		if !entry.IsDir() && filepath.Ext(entry.Name()) == ".json" {
			paths = append(paths, filepath.Join(specDir, entry.Name()))
		}
	}
	sort.Strings(paths)
	if len(paths) == 0 {
		t.Fatalf("no spec/signals/*.json files found in %s", specDir)
	}

	total := 0
	for _, path := range paths {
		stem := filepath.Base(path)
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
		var sf signalSpecFile
		if err := json.Unmarshal(raw, &sf); err != nil {
			t.Fatalf("parse %s: %v", path, err)
		}
		for _, tc := range sf.Cases {
			total++
			tc := tc
			t.Run(fmt.Sprintf("%s/%s", stem, tc.Description), func(t *testing.T) {
				if tc.Raises {
					res, err := runSignalCase(tc)
					if err == nil {
						t.Fatalf("expected error, got %+v", res)
					}
					return
				}
				actualRaw, err := runSignalCase(tc)
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				actualNorm, err := normalizeViaJSON(actualRaw)
				if err != nil {
					t.Fatalf("normalize actual: %v", err)
				}
				actualMap := actualNorm.(map[string]any)

				var expEvents any
				if err := json.Unmarshal(tc.Expected.Events, &expEvents); err != nil {
					t.Fatalf("parse expected events: %v", err)
				}
				if !sameJSONValue(actualMap["events"], expEvents) {
					aJSON, _ := json.Marshal(actualMap["events"])
					t.Fatalf("events mismatch:\n  actual:   %s\n  expected: %s", string(aJSON), string(tc.Expected.Events))
				}

				if len(tc.Expected.Final) > 0 {
					var expFinal any
					if err := json.Unmarshal(tc.Expected.Final, &expFinal); err != nil {
						t.Fatalf("parse expected final: %v", err)
					}
					if !sameJSONValue(actualMap["final"], expFinal) {
						aJSON, _ := json.Marshal(actualMap["final"])
						t.Fatalf("final mismatch:\n  actual:   %s\n  expected: %s", string(aJSON), string(tc.Expected.Final))
					}
				}
			})
		}
	}

	if total != 50 {
		t.Fatalf("expected 50 shared signal spec cases, ran %d", total)
	}
}

// TestFilterEngineV2AnswerDecodingPath exercises the full v2 wire JSON decoding ->
// ParseServerMsg -> ValidateAnswerKind -> FilterEngine.ProcessFrame path for all 6 kinds.
func TestFilterEngineV2AnswerDecodingPath(t *testing.T) {
	questions := []span03.Question{
		{ID: "door", Text: "is the door open?", Kind: span03.KindYesNo()},
		{ID: "light", Text: "traffic light?", Kind: span03.KindChoice("red", "green")},
		{ID: "people", Text: "how many?", Kind: span03.KindCount()},
		{ID: "fall", Text: "did someone fall?", Kind: span03.KindMoment()},
		{ID: "hand", Text: "where is the hand?", Kind: span03.KindPoints(false)},
		{ID: "car", Text: "where is the car?", Kind: span03.KindBoxes(false)},
	}
	engine, err := span03.NewFilterEngine(questions, map[string]span03.FilterOptions{
		"door":  {Debounce: span03.DebounceScalar(0.0)},
		"light": {Debounce: span03.DebounceScalar(0.0)},
	})
	if err != nil {
		t.Fatalf("NewFilterEngine: %v", err)
	}

	wire := `{
		"type": "result",
		"seq": 2,
		"latency_ms": 5.2,
		"answers": [
			{"question": "door", "value": {"yes_no": true}, "confidence": 0.95},
			{"question": "light", "value": {"choice": "green"}, "confidence": 0.9},
			{"question": "people", "value": {"count": 4}, "confidence": 0.88},
			{"question": "fall", "value": {"moment": true}, "confidence": 0.93},
			{"question": "hand", "value": {"points": [{"x": 0.25, "y": 0.75, "score": 0.9}]}, "confidence": 0.9},
			{"question": "car", "value": {"boxes": [{"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "score": 0.85}]}, "confidence": 0.85}
		]
	}`
	msg, err := span03.ParseServerMsg([]byte(wire))
	if err != nil {
		t.Fatalf("ParseServerMsg: %v", err)
	}
	for _, ans := range msg.Answers {
		if err := engine.ValidateAnswerKind(ans); err != nil {
			t.Fatalf("ValidateAnswerKind(%s): %v", ans.Question, err)
		}
	}
	emitted := engine.ProcessFrame(&span03.FrameResult{
		Seq:       msg.Seq,
		T:         0.4,
		Answers:   msg.Answers,
		LatencyMS: msg.LatencyMS,
	})
	if len(emitted) != 4 {
		t.Fatalf("expected 4 emitted events (door start, light start, people count, fall fired), got %d: %+v", len(emitted), emitted)
	}
	vals := engine.Values()
	if vals["door"] != true || vals["light"] != "green" || vals["people"] != float64(4) || vals["fall"] != 0.4 {
		t.Fatalf("unexpected Values(): %+v", vals)
	}
}

func TestRoundHalfToEven(t *testing.T) {
	for x, want := range map[float64]float64{
		0.5: 0, 1.5: 2, 2.5: 2, -2.5: -2, -0.3: 0,
		1.4999999999999: 1, 2.5000000000001: 3, // close to a tie is not a tie
	} {
		if got := span03.RoundHalfToEven(x); got != want || math.Signbit(got) != math.Signbit(want) {
			t.Errorf("RoundHalfToEven(%v) = %v, want %v", x, got, want)
		}
	}
}

func TestWireConfidenceBoundary(t *testing.T) {
	threshold := 0.9
	for _, tt := range []struct {
		value  string
		events int
	}{{"0.9", 1}, {"0.899999999", 0}, {"0.900000001", 1}} {
		engine, err := span03.NewFilterEngine([]span03.Question{
			{ID: "fall", Text: "fall?", Kind: span03.KindMoment()},
		}, map[string]span03.FilterOptions{"fall": {MinConf: &threshold}})
		if err != nil {
			t.Fatal(err)
		}
		msg, err := span03.ParseServerMsg([]byte(`{"type":"result","seq":0,"answers":[{"question":"fall","value":{"moment":true},"confidence":` + tt.value + `}]}`))
		if err != nil {
			t.Fatal(err)
		}
		if got := len(engine.ProcessFrame(&span03.FrameResult{Answers: msg.Answers})); got != tt.events {
			t.Errorf("confidence %s: got %d events, want %d", tt.value, got, tt.events)
		}
	}
}

func TestFiniteCountMedian(t *testing.T) {
	f, err := span03.NewFilterEngine([]span03.Question{{ID: "n", Text: "people?", Kind: span03.KindCount()}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range []float64{1e308, 1.5e308} {
		f.ProcessFrame(&span03.FrameResult{T: float64(i), Answers: []span03.Answer{{Question: "n", Value: span03.ValueCount(v), Confidence: 1}}})
	}
	if got := f.Values()["n"]; got != 1.25e308 {
		t.Fatalf("wrong median %v", got)
	}
}

func TestWireRequiresLocationCoordinates(t *testing.T) {
	for _, value := range []string{`{"points":[{}]}`, `{"points":[{"x":0,"y":null}]}`, `{"boxes":[{"x0":0,"y0":0,"x1":1}]}`, `{"boxes":[null]}`} {
		_, err := span03.ParseServerMsg([]byte(`{"type":"result","seq":0,"answers":[{"question":"q","confidence":0.9,"value":` + value + `}]}`))
		if !errors.Is(err, span03.ErrProtocol) {
			t.Errorf("expected protocol error for %s, got %v", value, err)
		}
	}
	for _, value := range []string{`{"points":[{"x":0,"y":0}]}`, `{"boxes":[{"x0":0,"y0":0,"x1":1,"y1":1}]}`} {
		if _, err := span03.ParseServerMsg([]byte(`{"type":"result","seq":0,"answers":[{"question":"q","confidence":0.9,"value":` + value + `}]}`)); err != nil {
			t.Fatal(err)
		}
	}
}

func TestEventHistoryWrap(t *testing.T) {
	f, err := span03.NewFilterEngine([]span03.Question{{ID: "fall", Text: "fall?", Kind: span03.KindMoment()}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 10003; i++ {
		f.ProcessFrame(&span03.FrameResult{T: float64(i), Answers: []span03.Answer{{Question: "fall", Value: span03.ValueMoment(true), Confidence: 1}}})
	}
	ev := f.Events()
	if len(ev) != 10000 || ev[0].T != 3 || ev[9999].T != 10002 {
		t.Fatalf("incorrect event order or limit")
	}
	if !strings.HasPrefix(strings.TrimSpace(f.TimelineText()), "3.0s") {
		t.Fatal("timeline is not chronological")
	}
}

func TestInvalidLocationConfig(t *testing.T) {
	for _, raw := range []string{`{"points":null}`, `{"boxes":{"heatmap":null}}`} {
		var k span03.Kind
		if err := json.Unmarshal([]byte(raw), &k); err == nil {
			t.Errorf("accepted %s", raw)
		}
	}
	for _, raw := range []string{`{"metadata":null}`, `{"res":null}`, `{"model":null}`, `{"Model":null}`, `{"Res":null}`, `{"Metadata":null}`, `{"re\u017f":null}`} {
		var cfg span03.StreamConfig
		if err := json.Unmarshal([]byte(raw), &cfg); err == nil {
			t.Errorf("accepted %s", raw)
		}
	}
}

func TestOfflineQuestionValidation(t *testing.T) {
	for _, q := range []span03.Question{
		{ID: "q", Text: " ", Kind: span03.KindYesNo()},
		{ID: "q", Text: "pick?", Kind: span03.KindChoice()},
		{ID: "q", Text: "pick?", Kind: span03.KindChoice("a", "a")},
	} {
		if _, err := span03.NewFilterEngine([]span03.Question{q}, nil); !errors.Is(err, span03.ErrInvalidConfig) {
			t.Errorf("expected invalid config for %+v, got %v", q, err)
		}
	}
}
