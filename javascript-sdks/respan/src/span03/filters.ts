import { snapshotLocation } from "./coordinates.js";
import { EventFired, StateStarted, type SignalEvent, type Verification } from "./events.js";
import { SpanError } from "./error.js";
import { validateQuestion, type Question } from "./questions.js";
import { beginVerification, type VerifierContext } from "./signals/base.js";
import { observation, type Observation } from "./observations.js";
import { signalFor, type Signal } from "./signals/index.js";
import { timelineForSignals } from "./timeline.js";
import {
  parseAnswer,
  type FilterOptions,
  type StreamConfig,
  type Answer,
  type FrameResult,
} from "./protocol.js";

/** Validate a Span-03 v2 stream configuration before sending any HTTP request. */
export function prepareFilters(config: StreamConfig): {
  engine: FilterEngine;
  questions: Question[];
} {
  if (!config || typeof config !== "object") {
    throw new SpanError("stream config must be an object", "invalid_config");
  }
  if (
    config.metadata !== undefined &&
    Object.prototype.toString.call(config.metadata) !== "[object Object]"
  ) {
    throw new SpanError("metadata must be an object", "invalid_config");
  }
  if (config.model !== undefined && (typeof config.model !== "string" || !config.model.trim())) {
    throw new SpanError("model must be a non-empty string", "invalid_config");
  }
  const rates = config.answers_per_s;
  if (
    rates !== undefined &&
    (!rates ||
      typeof rates !== "object" ||
      Array.isArray(rates) ||
      Object.entries(rates).some(
        ([k, v]) =>
          !["yes_no", "count", "choice", "points", "boxes", "moment"].includes(k) ||
          !Number.isInteger(v) ||
          v < 0 ||
          v > 255,
      ))
  ) {
    throw new SpanError("invalid per-kind rates", "invalid_config");
  }
  if (config.res !== undefined) {
    if (!Number.isInteger(config.res) || config.res < 1 || config.res > 65535) {
      throw new SpanError("res must be an integer in 1..65535", "invalid_config");
    }
  }
  if (!Array.isArray(config.questions) || config.questions.length === 0) {
    throw new SpanError("questions must be a non-empty array", "invalid_config");
  }
  const questions = validateQuestions(config.questions);
  const configured = questions.filter((q) => config.filters && Object.hasOwn(config.filters, q.id));
  return { engine: new FilterEngine(configured, config.filters), questions };
}

function validateQuestions(questions: Question[]): Question[] {
  const ids = new Set<string>();
  return questions.map((input) => {
    const q = validateQuestion(input);
    if (ids.has(q.id)) throw new SpanError("duplicate question id " + q.id, "invalid_config");
    ids.add(q.id);
    return q;
  });
}

const signalTypes = {
  yes_no: "state",
  choice: "state",
  moment: "event",
  count: "count",
  points: "location",
  boxes: "location",
} as const;

function answerToObservation(
  t: number,
  raw: Answer,
  signals: ReadonlyMap<string, Signal>,
): Observation | undefined {
  const parsed = parseAnswer(raw);
  if ("error" in parsed) return undefined;
  const { answer: ans, kind } = parsed;
  if (signals.get(ans.question)?.kind !== kind) return undefined;
  const v = ans.value;
  const base = { t, name: ans.question, source: "span-03", conf: ans.confidence };
  if (kind === "points" && v.points !== undefined) {
    const pt = v.points[0];
    return observation({
      ...base,
      kind: "points",
      value: snapshotLocation(v.points),
      where: pt ? { point: [pt.x, pt.y], box: null } : null,
    });
  }
  if (kind === "boxes" && v.boxes !== undefined) {
    const box = v.boxes[0];
    return observation({
      ...base,
      kind: "boxes",
      value: snapshotLocation(v.boxes),
      where: box ? { point: null, box: [box.x0, box.y0, box.x1, box.y1] } : null,
    });
  }
  return observation({ ...base, kind, value: v[kind], fired: kind === "moment" ? v.moment : null });
}

function snapshotVerification(check: Verification): Verification {
  const passed = check?.passed;
  if (typeof passed !== "boolean") throw new TypeError("invalid verification result");
  const snapshot: Verification = { passed, source: check.source };
  if ("answer" in check) snapshot.answer = check.answer;
  if ("conf" in check) snapshot.conf = check.conf;
  if ("detail" in check) snapshot.detail = check.detail;
  return snapshot;
}

// Stream delivery is internal. Offline callers receive the same events as a list.
export const deliverVerified = Symbol("deliverVerified");

/**
 * Integrated Span-03 v2 client-side filter & timeline engine.
 *
 * Maps v2 questions to signals, parses snake_case or camelCase filter options,
 * evaluates incoming v2 frame results (or raw observations), and tracks timeline & values.
 */
export class FilterEngine {
  private generation = 0;
  private readonly signals = new Map<string, Signal>();
  readonly timeline = timelineForSignals(this.signals);

  constructor(questions: Question[], filters?: Record<string, FilterOptions>) {
    if (
      filters !== undefined &&
      (!filters || typeof filters !== "object" || Array.isArray(filters))
    ) {
      throw new SpanError("filters must be an object", "invalid_config");
    }
    const validated = validateQuestions(questions);
    const knownIds = new Set(validated.map((q) => q.id));
    for (const key of Object.keys(filters ?? {})) {
      if (!knownIds.has(key)) {
        throw new SpanError(
          `filter references unknown question id '${key}'`,
          "invalid_config",
        );
      }
    }
    for (const q of validated) {
      const entry = filters && Object.hasOwn(filters, q.id) ? filters[q.id] : {};
      if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
        throw new SpanError("filter options must be an object", "invalid_config");
      }
      const { signal, ...options } = entry;
      try {
        const sig = signalFor(q, options);
        if (signal !== undefined && signal !== signalTypes[sig.kind]) {
          throw new TypeError("incompatible signal " + signal + " for " + sig.kind);
        }
        this.signals.set(q.id, sig);
      } catch (err) {
        if (err instanceof SpanError) {
          throw err;
        }
        throw new SpanError(
          err instanceof Error ? err.message : String(err),
          "invalid_config",
        );
      }
    }
  }

  getSignal(id: string): Signal | undefined {
    return this.signals.get(id);
  }

  get values(): Record<string, unknown> {
    return Object.fromEntries(
      Array.from(this.signals, ([name, signal]) => [name, signal.currentValue]),
    );
  }

  async processVerified(result: FrameResult, context: VerifierContext): Promise<SignalEvent[]> {
    const accepted: SignalEvent[] = [];
    await this[deliverVerified](result, context, (event) => accepted.push(event));
    return accepted;
  }

  async [deliverVerified](
    result: FrameResult,
    context: VerifierContext,
    emit: (event: SignalEvent) => void,
  ): Promise<void> {
    if (!this.signals.size) return;
    const generation = this.generation;
    const publish = (event: SignalEvent) => {
      this.timeline.addEvent(event);
      emit(event);
    };
    for (const answer of result.answers ?? []) {
      const observation = answerToObservation(result.t, answer, this.signals);
      if (!observation) continue;
      for (let event of this.observe(observation, { gate: false })) {
        const signal = this.signals.get(event.name);
        if (signal && !signal.canDeliver(event.t)) continue;
        if (signal?.verifier && (event instanceof StateStarted || event instanceof EventFired)) {
          const settle = signal[beginVerification](event);
          let verdict;
          try {
            const check = await signal.verifier(event, context);
            if (generation !== this.generation) return;
            verdict = snapshotVerification(check);
          } catch (err) {
            if (generation !== this.generation) return;
            if (settle("abort") === null) continue;
            throw new SpanError(
              "Verification failed for " + event.name + ": " + String(err),
              "verification_error",
            );
          }
          if (signal.requireVerification && !verdict.passed) {
            continue;
          }
          const prior = settle("commit");
          if (!prior) continue;
          for (const ended of prior) {
            publish(ended);
          }
          event =
            event instanceof StateStarted
              ? new StateStarted({ ...event, verification: verdict })
              : new EventFired({ ...event, verification: verdict });
        }
        if (
          (event instanceof StateStarted || event instanceof EventFired) &&
          signal &&
          !signal.admit(event.t)
        )
          continue;
        publish(event);
      }
    }
  }

  processObservation(obs: Observation, opts?: { gate?: boolean }): SignalEvent[] {
    const { where } = obs;
    return this.processUnverified(
      {
        ...obs,
        value: snapshotLocation(obs.value),
        where: where
          ? {
              point: where.point ? [...where.point] : null,
              box: where.box ? [...where.box] : null,
            }
          : null,
        probs: { ...obs.probs },
        meta: { ...obs.meta },
      },
      opts,
    );
  }

  private processUnverified(obs: Observation, opts?: { gate?: boolean }): SignalEvent[] {
    if (this.signals.get(obs.name)?.verifier)
      throw new SpanError(
        "use await processVerified(result, context) with verified signals",
        "invalid_config",
      );
    const events = this.observe(obs, opts);
    for (const event of events) this.timeline.addEvent(event);
    return events;
  }

  private observe(obs: Observation, opts?: { gate?: boolean }): SignalEvent[] {
    const applyGate = opts?.gate !== false;
    this.timeline.addObservation(obs);
    const signal = this.signals.get(obs.name);
    if (!signal) {
      return [];
    }
    const emitted: SignalEvent[] = [];
    for (const ev of signal.update(obs)) {
      if (applyGate && ev instanceof EventFired && !signal.admit(ev.t)) {
        continue;
      }
      emitted.push(ev);
    }
    return emitted;
  }

  processResult(result: FrameResult, opts?: { gate?: boolean }): SignalEvent[] {
    const emitted: SignalEvent[] = [];
    for (const ans of result.answers ?? []) {
      const obs = answerToObservation(result.t, ans, this.signals);
      if (!obs) continue;
      emitted.push(...this.processUnverified(obs, opts));
    }
    return emitted;
  }

  finish(reason = "stream_ended"): SignalEvent[] {
    this.generation++;
    const emitted: SignalEvent[] = [];
    for (const signal of this.signals.values()) {
      for (const ev of signal.finish(reason)) {
        this.timeline.addEvent(ev);
        emitted.push(ev);
      }
    }
    return emitted;
  }
}
