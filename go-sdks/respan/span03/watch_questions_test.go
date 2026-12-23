package span03

import (
	"context"
	"errors"
	"reflect"
	"testing"
)

func TestWatchQuestions(t *testing.T) {
	opts := []string{"red", "green"}
	qs := []Question{
		YesNo("Anyone?"), Count("How many?").WithID("people"),
		Choice("Color?", opts...), Points("Lights?").WithID("q1"),
		Boxes("Cars?").WithHeatmap(), Moment("Did it stop?").WithID("q3"),
	}
	opts[0] = "blue"
	cfg, err := watchConfig(qs)
	if err != nil {
		t.Fatal(err)
	}
	want := NewStreamConfig(
		Question{ID: "q2", Text: "Anyone?", Kind: KindYesNo()},
		Question{ID: "people", Text: "How many?", Kind: KindCount()},
		Question{ID: "q4", Text: "Color?", Kind: KindChoice("red", "green")},
		Question{ID: "q1", Text: "Lights?", Kind: KindPoints(false)},
		Question{ID: "q5", Text: "Cars?", Kind: KindBoxes(true)},
		Question{ID: "q3", Text: "Did it stop?", Kind: KindMoment()},
	)
	if !reflect.DeepEqual(cfg, want) || qs[0].ID != "" || qs[2].ID != "" || qs[4].ID != "" {
		t.Fatalf("unexpected config: %+v, input: %+v", cfg, qs)
	}
	if !Points("Lights?").WithHeatmap().Kind.Heatmap || Boxes("Cars?").Kind.Heatmap {
		t.Fatal("incorrect heatmap defaults or opt-in")
	}
	cfg, err = watchConfig([]string{"Open?", "Closed?"})
	if err != nil || !reflect.DeepEqual(cfg.Questions, []Question{YesNo("Open?").WithID("q1"), YesNo("Closed?").WithID("q2")}) {
		t.Fatalf("string questions: %+v, %v", cfg, err)
	}
}

func TestWatchInvalidQuestions(t *testing.T) {
	c, err := NewClient("test", "http://localhost")
	if err != nil {
		t.Fatal(err)
	}
	for _, input := range []any{
		nil, 42, "   ", []Question{}, Count(""), YesNo("?").WithID(" "),
		[]Question{Points("?").WithID("a"), Boxes("?").WithID("a")},
		Choice("?", "a"), Choice("?", "a", " "), Choice("?", "a", "a"),
		NewStreamConfig(YesNo("Explicit configs still require IDs")),
	} {
		err := c.Watch(context.Background(), "unused.mp4", input, func(*FrameResult) error { return nil })
		if !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("Watch(%+v): %v", input, err)
		}
	}
}
