package span03

import (
	"context"
	"io"
	"sync"
)

type outboundCmd struct {
	vp9   *bufferedFrame
	image []byte
}

type boundedQueue[T any] struct {
	mu       sync.Mutex
	items    []*T
	cap      int
	closed   bool
	termErr  error
	overflow bool
	preserve func(*T) bool
	done     chan struct{}
	notify   chan struct{}
}

func newBoundedQueue[T any](capacity int) *boundedQueue[T] {
	if capacity < 1 {
		capacity = 1
	}
	return &boundedQueue[T]{
		cap:    capacity,
		done:   make(chan struct{}),
		notify: make(chan struct{}, 1),
	}
}

func newEventQueue(capacity int) *boundedQueue[StreamEvent] {
	q := newBoundedQueue[StreamEvent](capacity)
	q.preserve = func(e *StreamEvent) bool { return e.Type == EventStateEnded }
	return q
}

// At capacity evict the oldest non-terminal item first.
func (q *boundedQueue[T]) push(res *T) {
	q.mu.Lock()
	if q.closed {
		q.mu.Unlock()
		return
	}
	if len(q.items) >= q.cap {
		i := 0
		if q.preserve == nil {
			q.overflow = true
		} else {
			for i < len(q.items) && q.preserve(q.items[i]) {
				i++
			}
			if i == len(q.items) {
				if !q.preserve(res) {
					q.mu.Unlock()
					return
				}
				i = 0
			}
		}
		copy(q.items[i:], q.items[i+1:])
		q.items[len(q.items)-1] = res
	} else {
		q.items = append(q.items, res)
	}
	q.mu.Unlock()
	select {
	case q.notify <- struct{}{}:
	default:
	}
}

func (q *boundedQueue[T]) close(termErr error, final ...T) {
	q.mu.Lock()
	if !q.closed {
		// Final events are bounded by the active signals, outside the live limit.
		for i := range final {
			q.items = append(q.items, &final[i])
		}
		q.closed = true
		q.termErr = termErr
		close(q.done)
	}
	q.mu.Unlock()
}

func (q *boundedQueue[T]) recv(ctx context.Context) (*T, error) {
	for {
		q.mu.Lock()
		if q.overflow {
			q.overflow = false
			q.mu.Unlock()
			select {
			case q.notify <- struct{}{}:
			default:
			}
			return nil, ErrResultOverflow
		}
		if len(q.items) > 0 {
			res := q.items[0]
			q.items[0] = nil
			q.items = q.items[1:]
			if len(q.items) == 0 {
				q.items = nil
			}
			if len(q.items) > 0 {
				select {
				case q.notify <- struct{}{}:
				default:
				}
			}
			q.mu.Unlock()
			return res, nil
		}
		if q.closed {
			err := q.termErr
			q.mu.Unlock()
			if err != nil {
				return nil, err
			}
			return nil, io.EOF
		}
		q.mu.Unlock()

		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-q.done:
		case <-q.notify:
		}
	}
}
