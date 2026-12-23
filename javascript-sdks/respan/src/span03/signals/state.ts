/** State signals: yes/no and choice questions with debounce and hysteresis. */

import { StateEnded, StateStarted, type SignalEvent } from "../events.js";
import { truthy } from "../internal/py.js";
import type { Observation } from "../observations.js";
import type { Question } from "../questions.js";
import { EventSelector, Signal, checkOptions, beginVerification, type Settlement } from "./base.js";

const EPSILON = 1e-6;

/** A value that is not known yet (distinct from every answer, `null` included). */
const UNKNOWN: unique symbol = Symbol("unknown");
/** An answer value, or {@link UNKNOWN}. */
type Value = unknown;

function pair(
  value: number | readonly number[],
  name: string,
  allowScalar = true,
): [number, number] {
  if (typeof value === "number") {
    if (!allowScalar) throw new RangeError(`${name} needs two values, e.g. [0.7, 0.4]`);
    return [value, value];
  }
  if (
    !Array.isArray(value) ||
    value.length !== 2 ||
    typeof value[0] !== "number" ||
    typeof value[1] !== "number"
  ) {
    throw new RangeError(`${name} needs a numeric pair`);
  }
  return [value[0], value[1]];
}

export interface StateSignalOptions {
  /**
   * Seconds a new value must persist before it counts: one value for both
   * directions, or `[on, off]`, e.g. `[1, 2]` to start after 1 s and end after 2 s.
   */
  debounce?: number | readonly [on: number, off: number];
  /** `[upper, lower]` thresholds on P(yes), e.g. `[0.7, 0.4]`. Yes/no questions only. */
  hysteresis?: readonly [upper: number, lower: number] | null;
  /** Ignore answers below this confidence. */
  minConf?: number | null;
  /** If no answer arrives for this many seconds, the state ends with reason `"stale"`. */
  timeout?: number;
}

/**
 * Turns per-frame yes/no or choice answers into states that start and end.
 *
 * Two standard filters keep states from flickering:
 *
 * - **debounce** (time): a new value must persist before it counts. For yes/no
 *   the tracked state is "yes": it starts after "yes" persists for the on time
 *   and ends after "no" persists for the off time (an initial "no" is accepted
 *   at once). For choices every option is a state and a change ends one state
 *   and starts the next, after the on time. A state's start is backdated to
 *   when its value first appeared.
 * - **hysteresis** (confidence), yes/no only: enter when P(yes) reaches the
 *   upper threshold, leave when it falls to the lower one. In between the
 *   current value is kept. Without it the model's yes/no answer is used.
 */
export class StateSignal extends Signal {
  readonly debounce: [on: number, off: number];
  readonly hysteresis: [upper: number, lower: number] | null;
  readonly minConf: number | null;
  readonly timeout: number;
  private count = 0;
  private proposed: StateStarted | null = null;
  private current: Value = UNKNOWN;
  private stateId: string | null = null;
  private startT = 0;
  private peak = 0;
  private candidate: Value = UNKNOWN;
  private candidateSince = 0;
  private candidateConf = 0;
  private lastT: number | null = null;

  constructor(question: Question, opts: StateSignalOptions = {}) {
    super(question);
    checkOptions("StateSignal", opts, ["debounce", "hysteresis", "minConf", "timeout"]);
    if (this.kind !== "yes_no" && this.kind !== "choice") {
      throw new TypeError(`StateSignal cannot handle ${this.kind} questions`);
    }
    const [onDelay, offDelay] = pair(opts.debounce ?? [0.6, 1.0], "debounce");
    if (![onDelay, offDelay].every((x) => Number.isFinite(x) && x >= 0))
      throw new RangeError("debounce times must be >= 0");
    let bounds: [number, number] | null = null;
    if (opts.hysteresis != null) {
      if (this.kind !== "yes_no")
        throw new RangeError("hysteresis applies to yes_no questions only");
      const [upper, lower] = pair(opts.hysteresis, "hysteresis", false);
      if (!(0 <= lower && lower <= upper && upper <= 1)) {
        throw new RangeError("hysteresis needs [upper, lower] with 0 <= lower <= upper <= 1");
      }
      bounds = [upper, lower];
    }
    this.debounce = [onDelay, offDelay];
    this.hysteresis = bounds;
    this.minConf = opts.minConf ?? null;
    this.timeout = opts.timeout ?? 3.0;
  }

  // Selectors ------------------------------------------------------------------

  get started(): EventSelector<StateStarted> {
    return new EventSelector(StateStarted, this.name);
  }

  get ended(): EventSelector<StateEnded> {
    return new EventSelector(StateEnded, this.name);
  }

  /** Selector for a specific value starting, e.g. `light.became("red")`. */
  became(value: unknown): EventSelector<StateStarted> {
    return this.started.where((e) => e.value === value);
  }

  // Current state --------------------------------------------------------------

  /** Current confirmed value, or `null` if unknown. */
  get value(): unknown {
    return this.current === UNKNOWN ? null : this.current;
  }

  /** Whether a tracked state is in progress (for yes/no: currently "yes"). */
  get active(): boolean {
    return this.tracked(this.current);
  }

  /** When the current state began. */
  get since(): number | null {
    return this.active ? this.startT : null;
  }

  // Logic ------------------------------------------------------------------------

  reset(): void {
    this.last = null;
    this.proposed = null;
    this.current = UNKNOWN;
    this.stateId = null;
    this.startT = 0;
    this.peak = 0;
    this.candidate = UNKNOWN;
    this.candidateSince = 0;
    this.candidateConf = 0;
    this.lastT = null;
  }

  private tracked(value: Value): boolean {
    if (value === UNKNOWN) return false;
    return this.kind === "yes_no" ? value === true : true;
  }

  private classify(observation: Observation): Value {
    const conf = observation.conf ?? 0;
    if (this.minConf !== null && conf < this.minConf) return UNKNOWN;
    if (this.kind === "choice") return observation.value;
    if (this.hysteresis === null) return truthy(observation.value);
    const [upper, lower] = this.hysteresis;
    let pYes = observation.probs.yes;
    if (pYes === undefined || pYes === null) {
      if (observation.conf == null || observation.value == null) return UNKNOWN;
      pYes = truthy(observation.value) ? conf : 1 - conf;
    }
    if (this.proposed?.value === true || (this.active && this.current === true))
      return pYes > lower;
    return pYes >= upper;
  }

  private delayFor(value: Value): number {
    const [onDelay, offDelay] = this.debounce;
    if (this.tracked(value)) return onDelay;
    // Untracked ("no"): leaving a "yes" state takes the off delay; establishing the
    // initial "no" emits nothing, so it is accepted immediately.
    return this.tracked(this.current) ? offDelay : 0;
  }

  private end(t: number, reason: string, source: string): SignalEvent[] {
    if (!this.active || this.stateId === null) return [];
    const event = new StateEnded({
      t,
      name: this.name,
      source,
      id: this.stateId,
      value: this.current,
      startT: this.startT,
      peakConf: this.peak,
      reason,
    });
    this.stateId = null;
    return [event];
  }

  override get currentValue() {
    return this.value;
  }
  update(observation: Observation): SignalEvent[] {
    const events: SignalEvent[] = [];
    const t = observation.t;
    if (this.lastT !== null && t - this.lastT > this.timeout) {
      events.push(...this.end(this.lastT, "stale", observation.source));
      this.clearState();
    }
    this.lastT = t;
    this.last = observation;

    const value = this.classify(observation);
    if (value === UNKNOWN) return events;
    const conf = observation.conf ?? 0;
    if (this.proposed && value === this.proposed.value) {
      this.candidate = UNKNOWN;
      return events;
    }
    const returning = value === this.current;
    if (this.proposed !== null || !returning) {
      if (this.candidate !== value) {
        this.candidate = value;
        this.candidateSince = t;
        this.candidateConf = conf;
      } else {
        this.candidateConf = Math.max(this.candidateConf, conf);
      }
      // A debounced alternative supersedes a pending or rejected onset.
      const delay =
        this.proposed && this.kind === "yes_no" ? this.debounce[1] : this.delayFor(value);
      if (t - this.candidateSince < delay - EPSILON) return events;
    }
    this.proposed = null;
    if (returning) {
      if (this.active)
        this.peak = Math.max(this.peak, value === this.candidate ? this.candidateConf : conf);
      this.candidate = UNKNOWN;
      return events;
    }

    const begin = this.candidateSince;
    this.candidate = UNKNOWN;
    if (!this.tracked(value)) {
      events.push(...this.end(begin, "changed", observation.source));
      this.current = value;
      return events;
    }
    const started = new StateStarted({
      t: begin,
      name: this.name,
      source: observation.source,
      id: this.name + "-" + ++this.count,
      value,
      previous: this.value,
      confirmedT: t,
      conf: this.candidateConf,
    });
    if (this.verifier) this.proposed = started;
    else events.push(...this.commitStart(started));
    events.push(started);
    return events;
  }

  override [beginVerification](event: SignalEvent): Settlement {
    return (action) => {
      if (!this.proposed || event !== this.proposed) return null;
      if (action === "abort") {
        this.proposed = null;
        return [];
      }
      return this.commitStart(this.proposed);
    };
  }

  private commitStart(event: StateStarted): SignalEvent[] {
    const ended = this.end(event.t, "changed", event.source);
    this.current = event.value;
    this.proposed = null;
    this.stateId = event.id;
    this.startT = event.t;
    this.peak = event.conf;
    return ended;
  }

  override finish(reason = "session_ended"): SignalEvent[] {
    const source = this.last ? this.last.source : "";
    const end = this.lastT !== null ? this.lastT : this.startT;
    const events = this.end(end, reason, source);
    this.clearState();
    return events;
  }

  private clearState(): void {
    this.proposed = null;
    this.current = UNKNOWN;
    this.candidate = UNKNOWN;
    this.stateId = null;
    this.lastT = null;
  }

  override options(): Record<string, unknown> {
    return {
      debounce: [...this.debounce],
      hysteresis: this.hysteresis ? [...this.hysteresis] : null,
      minConf: this.minConf,
      timeout: this.timeout,
    };
  }
}
