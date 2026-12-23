/** Event signals: things that happen at a moment, with a throttle. */

import { EventFired, type SignalEvent } from "../events.js";
import { truthy } from "../internal/py.js";
import type { Observation } from "../observations.js";
import type { Question } from "../questions.js";
import { EventSelector, Signal, checkOptions, beginVerification, type Settlement } from "./base.js";

export interface EventSignalOptions {
  /**
   * Notify at most once per this many seconds of video time (0, the default,
   * notifies every occurrence). Applied when an event is delivered, after any
   * verification, so a fire that verification rejects does not hold back the
   * next real one.
   */
  throttle?: number;
  /** Ignore fires below this confidence (uncalibrated; tune it per weight). */
  minConf?: number | null;
}

/**
 * Emits {@link EventFired} when the model reports the moment.
 *
 * Every occurrence the model reports becomes an `EventFired`; the server already
 * merges the frames of one occurrence into a single fire.
 */
export class EventSignal extends Signal {
  throttle: number;
  readonly minConf: number | null;
  /** Onset of the latest fire. */
  lastFired: number | null = null;
  /** Fires seen so far. */
  count = 0;
  private generation = 0;
  private lastDelivered: number | null = null;

  constructor(question: Question, opts: EventSignalOptions = {}) {
    super(question);
    checkOptions("EventSignal", opts, ["throttle", "minConf"]);
    if (this.kind !== "moment") {
      throw new TypeError(`EventSignal cannot handle ${this.kind} questions`);
    }
    const throttle = opts.throttle ?? 0;
    if (throttle < 0) throw new RangeError("throttle must be >= 0");
    this.throttle = throttle;
    this.minConf = opts.minConf ?? null;
  }

  get fired(): EventSelector<EventFired> {
    return new EventSelector(EventFired, this.name);
  }

  override get currentValue() {
    return this.lastFired;
  }
  update(observation: Observation): SignalEvent[] {
    this.last = observation;
    if (!truthy(observation.fired)) return [];
    const conf = observation.conf ?? 0;
    if (this.minConf !== null && conf < this.minConf) return [];
    const onset = Number(observation.meta.onset ?? observation.t);
    if (!this.requireVerification) {
      this.lastFired = onset;
      this.count += 1;
    }
    return [
      new EventFired({
        t: onset,
        name: this.name,
        source: observation.source,
        conf,
        where: observation.where,
      }),
    ];
  }

  override canDeliver(t: number): boolean {
    return (
      this.throttle <= 0 || this.lastDelivered === null || t - this.lastDelivered >= this.throttle
    );
  }

  /** Commit the throttle only for a delivered fire. */
  override admit(t: number): boolean {
    if (!this.canDeliver(t)) return false;
    if (this.requireVerification) {
      this.lastFired = t;
      this.count += 1;
    }
    this.lastDelivered = t;
    return true;
  }

  override [beginVerification](_event: SignalEvent): Settlement {
    const generation = this.generation;
    return () => (generation === this.generation ? [] : null);
  }

  reset(): void {
    this.generation++;
    this.last = null;
    this.lastFired = null;
    this.count = 0;
    this.lastDelivered = null;
  }

  override options(): Record<string, unknown> {
    return { throttle: this.throttle, minConf: this.minConf };
  }
}
