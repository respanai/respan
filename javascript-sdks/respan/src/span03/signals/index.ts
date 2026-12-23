/** Signals: per-question time logic that turns answers into events. */

import { questionKind, type Question } from "../questions.js";
import type { Signal } from "./base.js";
import { CountSignal, type CountSignalOptions } from "./count.js";
import { EventSignal, type EventSignalOptions } from "./event.js";
import { LocationSignal, type LocationSignalOptions } from "./location.js";
import { StateSignal, type StateSignalOptions } from "./state.js";

export { EventSelector, Signal, type VerifierContext, type VerifyOptions } from "./base.js";
export { CountSignal, type CountSignalOptions } from "./count.js";
export { EventSignal, type EventSignalOptions } from "./event.js";
export { LocationSignal, type LocationSignalOptions } from "./location.js";
export { StateSignal, type StateSignalOptions } from "./state.js";
export { AskVerifier, type VerifierFn, type VerifierLike } from "./verify.js";

interface SnakeCaseSignalAliases {
  /** Snake-case alias for `minConf` (matches Python SDK filter configs). */
  min_conf?: number | null;
}

export type SignalOptions =
  | (EventSignalOptions & SnakeCaseSignalAliases)
  | (StateSignalOptions & SnakeCaseSignalAliases)
  | (CountSignalOptions & SnakeCaseSignalAliases)
  | (LocationSignalOptions & SnakeCaseSignalAliases);

const SNAKE_OPTION_ALIASES: Record<string, string> = {
  min_conf: "minConf",
};

/** Normalize snake_case filter aliases (`min_conf`) to camelCase signal options. */
function normalizeSignalOptions(options: SignalOptions): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(options)) {
    if (value === undefined) continue;
    const mapped = Object.hasOwn(SNAKE_OPTION_ALIASES, key) ? SNAKE_OPTION_ALIASES[key]! : key;
    if (
      mapped !== key &&
      Object.hasOwn(options, mapped) &&
      (options as Record<string, unknown>)[mapped] !== undefined
    ) {
      throw new TypeError(`pass either '${mapped}' or '${key}', not both`);
    }
    out[mapped] = value;
  }
  return out;
}

/** Build a signal directly from a v2 question. */
export function signalFor(question: Question, options: SignalOptions = {}): Signal {
  const opts = normalizeSignalOptions(options);
  switch (questionKind(question)) {
    case "moment":
      return new EventSignal(question, opts);
    case "yes_no":
    case "choice":
      return new StateSignal(question, opts);
    case "count":
      return new CountSignal(question, opts);
    case "points":
    case "boxes":
      return new LocationSignal(question, opts);
  }
}
