package ai.respan.span03;

import java.util.ArrayDeque;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.TimeUnit;
import java.util.function.Predicate;

/** The live capacity excludes final events, which are bounded by the active signals. */
final class DeliveryQueue<T> {
    private final ArrayDeque<T> items = new ArrayDeque<>();
    private final int capacity;
    private final Predicate<T> preserve;
    private boolean closed;
    private boolean overflow;
    private SpanException failure;

    DeliveryQueue(int capacity) {
        this(capacity, null);
    }

    DeliveryQueue(int capacity, Predicate<T> preserve) {
        this.capacity = capacity;
        this.preserve = preserve;
    }

    synchronized void push(T item) {
        if (closed) return;
        if (items.size() == capacity && preserve == null) {
            items.removeFirst();
            overflow = true;
        } else if (items.size() == capacity) {
            var it = items.iterator();
            while (it.hasNext()) {
                if (!preserve.test(it.next())) {
                    it.remove();
                    break;
                }
            }
            if (items.size() == capacity) {
                if (!preserve.test(item)) return;
                items.removeFirst();
            }
        }
        items.addLast(item);
        notifyAll();
    }

    synchronized void close(SpanException error, List<T> finalItems) {
        if (closed) return;
        items.addAll(finalItems);
        failure = error;
        closed = true;
        notifyAll();
    }

    synchronized Optional<T> receive(long timeoutMs) {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs);
        try {
            while (items.isEmpty() && !closed) {
                if (timeoutMs < 0) {
                    wait();
                } else {
                    long remaining = deadline - System.nanoTime();
                    if (remaining <= 0) {
                        throw new SpanException(SpanException.ErrorCode.TIMEOUT, "receive timed out");
                    }
                    TimeUnit.NANOSECONDS.timedWait(this, remaining);
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new SpanException(SpanException.ErrorCode.TRANSPORT, "receive interrupted", e);
        }
        if (overflow) {
            overflow = false;
            throw new SpanException(SpanException.ErrorCode.RESULT_OVERFLOW, "unread results were evicted");
        }
        if (!items.isEmpty()) return Optional.of(items.removeFirst());
        if (failure != null) throw failure;
        return Optional.empty();
    }
}
