/**
 * Verifiers: second opinions on signal events.
 *
 * A signal proposes an event and a verifier confirms it before
 * handlers see it. {@link AskVerifier} calls the application-provided context.
 */

import { snapshotLocation } from "../coordinates.js";
import { parseAnswer, type Answer } from "../protocol.js";
import type { SignalEvent, Verification } from "../events.js";
import { truthy } from "../internal/py.js";
import { questionKind, validateQuestion, type Question } from "../questions.js";
import type { VerifierContext } from "./base.js";

/** Decides whether a signal event is real. */
export type VerifierFn = (event: SignalEvent, session: VerifierContext) => Promise<Verification>;

/** A verifier function, or an object with a `verify` method (like {@link AskVerifier}). */
export type VerifierLike = VerifierFn | { verify: VerifierFn };

function checkConfidence(value: number, name: string): void {
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new RangeError(name + " must be between 0 and 1");
  }
}

/**
 * Verify using the application's follow-up question provider.
 *
 * By default a yes/no question passes on "yes". Pass `accept` for other answer
 * types, e.g. `accept: (a) => a.value.choice === "visitor"`.
 */
export class AskVerifier {
  readonly question: Question;
  readonly accept: (answer: Answer) => boolean;
  readonly minConf: number | null;

  constructor(
    question: Question,
    opts: { accept?: (answer: Answer) => boolean; minConf?: number | null } = {},
  ) {
    this.question = validateQuestion(question);
    this.accept = opts.accept ?? ((answer) => truthy(answer.value[questionKind(this.question)]));
    this.minConf = opts.minConf ?? null;
    if (this.minConf !== null) checkConfidence(this.minConf, "minConf");
  }

  async verify(event: SignalEvent, session: VerifierContext): Promise<Verification> {
    const answer = await session.ask(validateQuestion(this.question), { t: event.t });
    const confidence = answer.confidence;
    checkConfidence(confidence, "confidence");
    const parsed = parseAnswer(answer);
    if ("error" in parsed) throw new TypeError(parsed.error);
    if (parsed.kind !== questionKind(this.question) || answer.question !== this.question.id) {
      throw new TypeError("verifier answer does not match the question");
    }
    const result = snapshotLocation(parsed.answer.value[parsed.kind]);
    let passed = this.accept(answer);
    if (this.minConf !== null && confidence < this.minConf) passed = false;
    return {
      passed,
      source: `${session.weight ?? "span-03"} ask`,
      answer: result,
      conf: confidence,
      detail: this.question.text,
    };
  }

  toString(): string {
    return `AskVerifier(${JSON.stringify(this.question.text)})`;
  }
}
