/**
 * Observations: model outputs on a shared timeline.
 *
 * Every model's output becomes an {@link Observation}: Span-03's per-frame
 * answers now, and on-demand perceivers (vision LLMs, SAM) later. Signals and
 * the timeline work on observations, so they do not care which model produced
 * them.
 */

import type { Where } from "./coordinates.js";

/**
 * One model output about one moment.
 *
 * `name` is the question ID it answers, `kind` its answer type,
 * `source` the model that produced it (`span-03-v14`, `sam3`, ...). `where` is
 * in frame fractions. `conf` is model-specific and uncalibrated.
 */
export interface Observation {
  t: number;
  name: string;
  kind: string;
  value: unknown;
  source: string;
  conf: number | null;
  where: Where | null;
  probs: Record<string, number>;
  fired: boolean | null;
  meta: Record<string, unknown>;
}

/** Build an observation, filling optional fields with their empty values. */
export function observation(
  init: Pick<Observation, "t" | "name" | "kind" | "value" | "source"> & Partial<Observation>,
): Observation {
  return {
    conf: null,
    where: null,
    probs: {},
    fired: null,
    meta: {},
    ...init,
  };
}
