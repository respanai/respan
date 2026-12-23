import { SpanError } from "./error.js";

/** Bounded FIFO. Close wakes every reader and preserves previously queued items. */
export class BoundedQueue<T extends object> {
  private items: T[] = [];
  private overflow = false;
  private readonly readers = new Set<(value: T | null) => void>();
  private terminal: Error | null | undefined;

  constructor(
    private readonly capacity: number,
    private readonly preserve?: (item: T) => boolean,
  ) {}

  /** Final state endings may exceed the live limit by one event per active signal. */
  push(item: T, final = false): boolean {
    if (this.terminal !== undefined) return false;
    const reader = this.readers.values().next().value;
    if (reader) {
      reader(item);
      return true;
    }
    if (!final && this.items.length >= this.capacity) {
      if (!this.preserve) this.overflow = true;
      const index = this.preserve ? this.items.findIndex((x) => !this.preserve!(x)) : 0;
      if (index < 0 && !this.preserve?.(item)) return true;
      // If only state endings remain, retain the newest ones without stopping result delivery.
      this.items.splice(Math.max(0, index), 1);
    }
    this.items.push(item);
    return true;
  }

  close(terminal: Error | null = null, finalItems: Iterable<T> = []): void {
    if (this.terminal !== undefined) return;
    for (const item of finalItems) this.push(item, true);
    this.terminal = terminal;
    for (const reader of this.readers) reader(null);
  }

  async receive(timeoutMs?: number): Promise<T | null> {
    if (
      timeoutMs !== undefined &&
      timeoutMs !== Infinity &&
      (!Number.isFinite(timeoutMs) || timeoutMs < 0 || timeoutMs > 2_147_483_647)
    ) {
      throw new RangeError("receive timeout must be between 0 and 2147483647 ms or Infinity");
    }
    if (this.overflow) {
      this.overflow = false;
      throw new SpanError("unread results were evicted", "result_overflow");
    }
    if (this.items.length) return this.items.shift()!;
    if (this.terminal !== undefined) return this.end();
    if (timeoutMs === 0) throw this.timeout();
    const next = await new Promise<T | null>((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      const deliver = (item: T | null) => {
        clearTimeout(timer);
        this.readers.delete(deliver);
        resolve(item);
      };
      this.readers.add(deliver);
      if (timeoutMs !== undefined && timeoutMs !== Infinity) {
        timer = setTimeout(() => {
          this.readers.delete(deliver);
          reject(this.timeout());
        }, timeoutMs);
      }
    });
    return next ?? this.end();
  }

  private end(): null {
    if (this.terminal) throw this.terminal;
    return null;
  }

  private timeout(): SpanError {
    return new SpanError("receive timed out", "timeout", undefined, true);
  }
}
