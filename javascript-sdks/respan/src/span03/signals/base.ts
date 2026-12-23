/** Signal base class and event selectors. */

import type { Answer } from "../protocol.js";
import { questionKind, validateQuestion, type Question } from "../questions.js";
import type { EventClass, SignalEvent, Verification } from "../events.js";
import type { Observation } from "../observations.js";
import { AskVerifier, type VerifierFn, type VerifierLike } from "./verify.js";

// Only the filter engine settles proposals. Keep this key out of the public barrel.
export type Settlement = (action: "abort" | "commit") => SignalEvent[] | null;
export const beginVerification = Symbol("beginVerification");

/** What a verifier may use from the session. */
export interface VerifierContext {
  ask(question: Question, opts?: { t?: number }): Promise<Answer>;
  /** Weight the current stream runs on (`null` before it opens). */
  readonly weight: string | null;
}

/**
 * Matches one kind of event from one signal, optionally filtered.
 *
 * Use `selector.matches(event)` while iterating stream events.
 */
export class EventSelector<S extends SignalEvent = SignalEvent> {
  constructor(
    readonly kind: EventClass<S>,
    readonly name: string,
    readonly predicate: ((event: S) => boolean) | null = null,
  ) {}

  matches(event: SignalEvent): event is S {
    if (!(event instanceof this.kind) || event.name !== this.name) return false;
    return this.predicate === null || this.predicate(event);
  }

  /** A narrower selector, e.g. `down.ended.where((e) => e.duration > 5)`. */
  where(predicate: (event: S) => boolean): EventSelector<S> {
    const previous = this.predicate;
    if (previous === null) return new EventSelector(this.kind, this.name, predicate);
    return new EventSelector(this.kind, this.name, (e) => previous(e) && predicate(e));
  }

  toString(): string {
    return `<${this.kind.name} from '${this.name}'${this.predicate ? " (filtered)" : ""}>`;
  }
}

export interface VerifyOptions {
  /** Suppress events that fail verification (otherwise they are delivered with the result). */
  require?: boolean;
  /** For question checks: whether an answer passes. Defaults to "yes" (or a truthy value). */
  accept?: (answer: Answer) => boolean;
  /** For question checks: fail answers below this confidence. */
  minConf?: number | null;
}

/** Checks that options are known to a signal, like Python keyword arguments. */
export function checkOptions(signal: string, options: object, allowed: readonly string[]): void {
  for (const [key, value] of Object.entries(options)) {
    if (value == null || key === "integer" || key === "hysteresis" || key === "debounce") continue;
    if (!Number.isFinite(value) || value < 0 || (key === "minConf" && value > 1)) {
      throw new RangeError(
        key + " must be finite and >= 0" + (key === "minConf" ? " and <= 1" : ""),
      );
    }
  }
  const unknown = Object.keys(options).filter((k) => !allowed.includes(k));
  if (unknown.length) {
    throw new TypeError(`${signal} got unexpected options: ${unknown.sort().join(", ")}`);
  }
}

/**
 * Turns one question's observations into lifecycle events.
 *
 * Signals are pure and synchronous: feed observations in time order through
 * {@link update}, call {@link finish} at the end.
 */
export abstract class Signal {
  readonly question: Question;
  readonly kind: ReturnType<typeof questionKind>;
  last: Observation | null = null;
  verifier: VerifierFn | null = null;
  requireVerification = false;

  constructor(question: Question) {
    this.question = validateQuestion(question);
    this.kind = questionKind(this.question);
  }

  /**
   * Get a second opinion before handlers see this signal's onset events.
   *
   * `check` is a question for the supplied verifier context or any verifier: a function `(event, session) => Verification` or an
   * object with a `verify` method. With `require: true` events that fail
   * verification are suppressed; otherwise they are delivered with
   * `event.verification` attached.
   */
  verify(check: Question | VerifierLike, opts: VerifyOptions = {}): this {
    if (!["yes_no", "choice", "moment"].includes(this.kind)) {
      throw new TypeError("verification requires a state or moment signal");
    }
    if (check && typeof check === "object" && "id" in check && "type" in check) {
      const verifier = new AskVerifier(check, {
        ...(opts.accept ? { accept: opts.accept } : {}),
        minConf: opts.minConf ?? null,
      });
      this.verifier = (event, ctx) => verifier.verify(event, ctx);
    } else {
      if (typeof check !== "function" && typeof check?.verify !== "function") {
        throw new TypeError("expected a v2 question or verifier");
      }
      if (opts.accept !== undefined || (opts.minConf !== undefined && opts.minConf !== null)) {
        throw new TypeError("accept/minConf apply to question checks only");
      }
      this.verifier =
        typeof check === "function" ? check : (event, ctx) => check.verify(event, ctx);
    }
    this.requireVerification = opts.require ?? false;
    return this;
  }

  get name(): string {
    return this.question.id;
  }

  /** Snapshot of this signal after filtering. */
  abstract get currentValue(): unknown;
  /** @internal Capture this onset. Settlement returns null for obsolete checks. */
  [beginVerification](_event: SignalEvent): Settlement {
    return () => [];
  }

  canDeliver(_t: number): boolean {
    return true;
  }
  admit(_t: number): boolean {
    return true;
  }

  /** Consume one observation and return the events it caused. */
  abstract update(observation: Observation): SignalEvent[];

  /** Close any open state when the stream ends. */
  finish(_reason = "session_ended"): SignalEvent[] {
    return [];
  }

  /** Forget all state (e.g. after the model's memory restarted). */
  abstract reset(): void;

  /** Configuration, for logs and reprs. */
  options(): Record<string, unknown> {
    return {};
  }

  toString(): string {
    const opts = Object.entries(this.options())
      .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
      .join(", ");
    return `${this.constructor.name}(${this.name}${opts ? `, ${opts}` : ""})`;
  }
}

export type { Verification };
