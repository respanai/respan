package span03

import (
	"fmt"
	"slices"
	"strconv"
)

// YesNo asks for a boolean answer. Watch assigns an ID unless WithID is used.
func YesNo(text string) Question { return Question{Text: text, Kind: KindYesNo()} }

// Count asks how many objects are visible.
func Count(text string) Question { return Question{Text: text, Kind: KindCount()} }

// Choice asks for one of the supplied options.
func Choice(text string, options ...string) Question {
	return Question{Text: text, Kind: KindChoice(options...)}
}

// Points asks for object locations without a heatmap.
func Points(text string) Question { return Question{Text: text, Kind: KindPoints(false)} }

// Boxes asks for bounding boxes without a heatmap.
func Boxes(text string) Question { return Question{Text: text, Kind: KindBoxes(false)} }

// Moment asks whether an event happened.
func Moment(text string) Question { return Question{Text: text, Kind: KindMoment()} }

// WithID returns a copy with the given answer identifier.
func (q Question) WithID(id string) Question {
	q.ID = id
	return q
}

// WithHeatmap enables heatmap output for Points and Boxes.
func (q Question) WithHeatmap() Question {
	if q.Kind.Type == KindTypePoints || q.Kind.Type == KindTypeBoxes {
		q.Kind.Heatmap = true
	}
	return q
}

func watchConfig(input any) (StreamConfig, error) {
	var questions []Question
	switch v := input.(type) {
	case StreamConfig:
		// A full wire config already declares its IDs and options.
		return v, v.Validate()
	case string:
		questions = []Question{YesNo(v)}
	case Question:
		questions = []Question{v}
	case []Question:
		questions = slices.Clone(v)
	case []string:
		for _, text := range v {
			questions = append(questions, YesNo(text))
		}
	default:
		return StreamConfig{}, fmt.Errorf("%w: expected a string, Question, []Question, []string or StreamConfig, got %T", ErrInvalidConfig, input)
	}

	// Reserve even IDs that appear after an anonymous question.
	reserved := make(map[string]bool)
	for _, q := range questions {
		if q.ID != "" {
			reserved[q.ID] = true
		}
	}
	next := 1
	for i := range questions {
		if questions[i].ID != "" {
			continue
		}
		for {
			id := "q" + strconv.Itoa(next)
			next++
			if !reserved[id] {
				questions[i].ID = id
				break
			}
		}
	}
	cfg := NewStreamConfig(questions...)
	return cfg, cfg.Validate()
}
