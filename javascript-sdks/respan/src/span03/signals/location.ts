/** Location signals: where something is, kept as current state. */

import { snapshotLocation, type Box, type Point } from "../coordinates.js";
import type { SignalEvent } from "../events.js";
import type { Observation } from "../observations.js";
import type { Question } from "../questions.js";
import { Signal, checkOptions } from "./base.js";

export interface LocationSignalOptions {
  /** Keep the previous location when an answer is below this confidence. */
  minConf?: number | null;
}

/**
 * Keeps the latest location from a points or boxes question.
 *
 * Locations are state, not events: read {@link box} / {@link point} when you
 * need them, for example to prompt a segmentation model when another watch fires.
 */
export class LocationSignal extends Signal {
  readonly minConf: number | null;

  constructor(question: Question, opts: LocationSignalOptions = {}) {
    super(question);
    checkOptions("LocationSignal", opts, ["minConf"]);
    if (this.kind !== "points" && this.kind !== "boxes") {
      throw new TypeError(`LocationSignal cannot handle ${this.kind} questions`);
    }
    this.minConf = opts.minConf ?? null;
  }

  get box(): Box | null {
    const box = this.last?.where?.box;
    return box ? [...box] : null;
  }

  get point(): Point | null {
    const point = this.last?.where?.point;
    if (point) return [...point];
    const box = this.box;
    return box ? [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] : null;
  }

  override get currentValue() {
    return snapshotLocation(this.last?.value ?? null);
  }
  update(observation: Observation): SignalEvent[] {
    if (this.minConf === null || (observation.conf ?? 0) >= this.minConf) this.last = observation;
    return [];
  }

  reset(): void {
    this.last = null;
  }

  override options(): Record<string, unknown> {
    return { minConf: this.minConf };
  }
}
