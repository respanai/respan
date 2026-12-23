import { repr } from "./internal/py.js";
import type { Where } from "./coordinates.js";

/** A second opinion on a signal event, from an application verifier. */
export interface Verification {
  passed: boolean;
  /** Who verified: `"span-03-v14 ask"`, a vision LLM, ... */
  source: string;
  answer?: unknown;
  conf?: number | null;
  detail?: string | null;
}

export interface SignalEventInit {
  at?: number;
  t: number;
  name: string;
  /** The model weight that produced the underlying answers. */
  source: string;
  verification?: Verification | null;
}

/** Base class for events derived from a question's answers over time. */
export class SignalEvent {
  readonly at: number;
  readonly type: string = "signal";
  /** Signal events always refer to a moment in the video. */
  readonly t: number;
  readonly name: string;
  readonly source: string;
  readonly verification: Verification | null;

  constructor(init: SignalEventInit) {
    this.t = init.t;
    this.at = init.at ?? Date.now() / 1000;
    this.name = init.name;
    this.source = init.source;
    this.verification = init.verification ?? null;
  }
  format(): string | null {
    return null;
  }
}

/** A moment fired. `t` is when it began (its onset). */
export class EventFired extends SignalEvent {
  override readonly type = "event_fired" as const;
  readonly conf: number;
  readonly where: Where | null;

  constructor(init: SignalEventInit & { conf: number; where?: Where | null }) {
    super(init);
    this.conf = init.conf;
    this.where = init.where ?? null;
  }
  override format(): string {
    return this.name + " happened (conf " + this.conf.toFixed(2) + ")";
  }
}

/**
 * A state began and held long enough to count. `t` is when it began.
 *
 * `id` is stable across the state's lifecycle and matches its {@link StateEnded}.
 * `confirmedT` is when the debounce completed.
 */
export class StateStarted extends SignalEvent {
  override readonly type = "state_started" as const;
  readonly id: string;
  readonly value: unknown;
  readonly previous: unknown;
  readonly confirmedT: number;
  readonly conf: number;

  constructor(
    init: SignalEventInit & {
      id: string;
      value: unknown;
      previous: unknown;
      confirmedT: number;
      conf: number;
    },
  ) {
    super(init);
    this.id = init.id;
    this.value = init.value;
    this.previous = init.previous;
    this.confirmedT = init.confirmedT;
    this.conf = init.conf;
  }
  override format(): string {
    return this.name + (this.value === true ? " began" : " became " + repr(this.value));
  }
}

export type StateEndReason = "changed" | "stale" | "session_ended" | (string & {});

/**
 * A state ended. `t` is the end time, `startT` when it began.
 *
 * `reason` is `"changed"` (another value took over), `"stale"` (no answers for
 * longer than `timeout`) or `"session_ended"`.
 */
export class StateEnded extends SignalEvent {
  override readonly type = "state_ended" as const;
  readonly id: string;
  readonly value: unknown;
  readonly startT: number;
  readonly peakConf: number;
  readonly reason: StateEndReason;

  constructor(
    init: SignalEventInit & {
      id: string;
      value: unknown;
      startT: number;
      peakConf: number;
      reason: StateEndReason;
    },
  ) {
    super(init);
    this.id = init.id;
    this.value = init.value;
    this.startT = init.startT;
    this.peakConf = init.peakConf;
    this.reason = init.reason;
  }

  get duration(): number {
    return (this.t || this.startT) - this.startT;
  }
  override format(): string {
    return this.name + " ended after " + this.duration.toFixed(1) + "s (" + this.reason + ")";
  }
}

/** A count moved to a new level (after smoothing and deadband). */
export class CountChanged extends SignalEvent {
  override readonly type = "count_changed" as const;
  readonly value: number;
  readonly previous: number | null;

  constructor(init: SignalEventInit & { value: number; previous: number | null }) {
    super(init);
    this.value = init.value;
    this.previous = init.previous;
  }
  override format(): string {
    return this.name + " = " + String(this.value);
  }
}

export type EventClass<E extends SignalEvent = SignalEvent> = abstract new (...args: never[]) => E;
