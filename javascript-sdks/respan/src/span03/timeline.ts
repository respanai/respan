/**
 * The timeline: client-side memory of a session.
 *
 * The Span-03 server keeps only ~60 s of running memory and stores no answers,
 * so the timeline is the record of what a session saw. It is also what an agent
 * reads: {@link Timeline.toText} renders a compact, time-ordered log.
 */

import { SignalEvent, StateEnded, StateStarted, type EventClass } from "./events.js";

import type { Observation } from "./observations.js";

import { StateSignal, type Signal } from "./signals/index.js";

// Engine-owned timelines read active state from the signal, so reset and
// finish need no callbacks. Standalone timelines only have the event stream.
const sources = new WeakMap<Timeline, ReadonlyMap<string, Signal>>();

export function timelineForSignals(signals: ReadonlyMap<string, Signal>): Timeline {
  const timeline = new Timeline();
  sources.set(timeline, signals);
  return timeline;
}

export interface Segment {
  start: number;
  /** `null` while the state is still open. */
  end: number | null;
  value: unknown;
}

/** Observations and signal events in time order, trimmed to `maxSeconds` of video time. */
export class Timeline {
  private observations: Observation[] = [];
  private signalEvents: SignalEvent[] = [];
  // One active state per signal can outlive the retained event history.
  private readonly active = new Map<string, { id: string; start: number; value: unknown }>();

  constructor(readonly maxSeconds: number | null = 3600) {}

  get length(): number {
    return this.observations.length;
  }

  // Writing --------------------------------------------------------------------

  addObservation(observation: Observation): void {
    this.observations.push(observation);
    this.trim(observation.t);
  }

  addEvent(event: SignalEvent): void {
    this.signalEvents.push(event);
    if (sources.has(this)) return;
    if (event instanceof StateStarted) {
      this.active.set(event.name, { id: event.id, start: event.t, value: event.value });
    } else if (event instanceof StateEnded && this.active.get(event.name)?.id === event.id) {
      this.active.delete(event.name);
    }
  }

  private trim(now: number): void {
    if (this.maxSeconds === null) return;
    const horizon = now - this.maxSeconds;
    let i = 0;
    while (i < this.observations.length && this.observations[i]!.t < horizon) i += 1;
    if (i) this.observations.splice(0, i);
    let j = 0;
    while (j < this.signalEvents.length && (this.signalEvents[j]!.t || 0) < horizon) j += 1;
    if (j) this.signalEvents.splice(0, j);
  }

  // Reading --------------------------------------------------------------------

  /** `[oldest t, newest t]` of the observations held. */
  get span(): [number, number] | null {
    if (!this.observations.length) return null;
    return [this.observations[0]!.t, this.observations.at(-1)!.t];
  }

  latest(name: string): Observation | null {
    for (let i = this.observations.length - 1; i >= 0; i -= 1) {
      if (this.observations[i]!.name === name) return this.observations[i]!;
    }
    return null;
  }

  window(start: number, end: number, name?: string): Observation[] {
    return this.observations.filter(
      (o) => start <= o.t && o.t <= end && (name === undefined || o.name === name),
    );
  }

  /** `[t, value, conf]` for one watch. */
  series(name: string): [t: number, value: unknown, conf: number | null][] {
    return this.observations.filter((o) => o.name === name).map((o) => [o.t, o.value, o.conf]);
  }

  events<E extends SignalEvent = SignalEvent>(
    opts: { kind?: EventClass<E>; name?: string; since?: number } = {},
  ): E[] {
    const since = opts.since;
    const kind = opts.kind ?? (SignalEvent as unknown as EventClass<E>);
    return this.signalEvents.filter(
      (e): e is E =>
        e instanceof kind &&
        (opts.name === undefined || e.name === opts.name) &&
        (since === undefined || Number.isNaN(since) || (e.t || 0) >= since),
    );
  }

  /** State segments for a condition or category watch, oldest first. */
  segments(name: string): Segment[] {
    const out: Segment[] = this.events({ kind: StateEnded, name }).map((event) => ({
      start: event.startT,
      end: event.t,
      value: event.value,
    }));
    const signal = sources.get(this)?.get(name);
    const active =
      signal instanceof StateSignal && signal.since !== null
        ? { start: signal.since, value: signal.value }
        : this.active.get(name);
    if (active) out.push({ start: active.start, end: null, value: active.value });
    return out.sort((a, b) => a.start - b.start);
  }

  /** A compact log of what happened, oldest first, for people and LLMs. */
  toText(opts: { since?: number; maxLines?: number } = {}): string {
    const requested = Math.floor(opts.maxLines ?? 60);
    const maxLines = Number.isNaN(requested) ? 60 : Math.max(0, requested);
    const lines: [number, string][] = [];
    const events = this.events(opts.since === undefined ? {} : { since: opts.since });
    for (const event of events) {
      const t = event.t || 0;
      const at = `t=${t.toFixed(1)}s`;
      const label = event.format();
      if (label !== null) lines.push([t, at + "  " + label]);
    }
    if (!lines.length) return "(nothing has happened yet)";
    lines.sort((a, b) => a[0] - b[0]);
    let text = lines.map(([, line]) => line);
    const omitted = text.length - maxLines;
    if (omitted > 0) {
      text = [`... ${omitted} earlier lines omitted`, ...text.slice(omitted)];
    }
    return text.join("\n");
  }
}
