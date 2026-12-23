package span03

import (
	"context"
	"io"
	"testing"
	"time"
)

func TestBoundedQueueDrainsAndBroadcasts(t *testing.T) {
	q := newBoundedQueue[int](2)
	for i := 0; i < 3; i++ {
		q.push(&i)
	}
	q.close(nil)
	if v, err := q.recv(context.Background()); err != ErrResultOverflow || v != nil {
		t.Fatalf("expected overflow before retained results, got %v %v", v, err)
	}
	for i := 1; i <= 2; i++ {
		v, err := q.recv(context.Background())
		if err != nil || *v != i {
			t.Fatalf("expected %d, got %v, %v", i, v, err)
		}
	}
	q = newBoundedQueue[int](2)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	errs := make(chan error, 8)
	for range 8 {
		go func() { _, err := q.recv(ctx); errs <- err }()
	}
	q.close(nil)
	q.close(context.Canceled)
	for range 8 {
		if err := <-errs; err != io.EOF {
			t.Fatal(err)
		}
	}
}

func TestEventQueuePreservesPendingEnds(t *testing.T) {
	q := newEventQueue(2)
	q.push(&StreamEvent{Type: EventStateEnded, ID: "a"})
	q.push(&StreamEvent{})
	q.push(&StreamEvent{Type: EventStateEnded, ID: "b"})
	q.push(&StreamEvent{})
	q.close(context.Canceled, StreamEvent{Type: EventStateEnded, ID: "final"})
	for _, id := range []string{"a", "b", "final"} {
		ev, err := q.recv(context.Background())
		if err != nil || ev.ID != id {
			t.Fatalf("want end %s, got %v, %v", id, ev, err)
		}
	}
	if _, err := q.recv(context.Background()); err != context.Canceled {
		t.Fatalf("terminal error: %v", err)
	}
}
