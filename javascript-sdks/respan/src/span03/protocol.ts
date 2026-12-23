import { SpanError } from "./error.js";
import { type Question } from "./questions.js";
import { type VerifierContext } from "./signals/base.js";
import { type SignalOptions } from "./signals/index.js";

export const DEFAULT_MODEL = "span-03";

/** Canonical Span-03 v2 client connection states (`spec/protocol/state_machine.json`). */
export const STREAM_STATES = [
  "connecting",
  "open",
  "reconnecting",
  "closing",
  "closed",
  "failed",
] as const;

export type StreamState = (typeof STREAM_STATES)[number];

/** Canonical Span-03 v2 timeouts in seconds (`spec/protocol/state_machine.json`). */
export const TIMEOUTS_S = {
  http_request: 30,
  ws_connect: 15,
  end_drain: 5,
  ack_interval: 1,
  default_hold_seconds: 60,
} as const;

/** Canonical Span-03 v2 queue bounds (`spec/protocol/state_machine.json`). */
export const LIMITS = {
  max_result_queue: 1024,
  max_event_queue: 1024,
  max_outbound_queue: 1024,
  /** Ack after this many new results even when `ack_interval` has not passed. */
  ack_every_results: 32,
} as const;

/** Canonical Span-03 v2 retryable HTTP statuses (`spec/protocol/state_machine.json`). */
export const HTTP_RETRY_STATUSES = [429, 500, 502, 503, 504] as const;

export type HttpErrorType =
  | "invalid_request"
  | "auth"
  | "out_of_credits"
  | "not_found"
  | "conflict"
  | "rate_limited"
  | "server_error";

export interface HttpErrorInfo {
  errorType: HttpErrorType;
  retryable: boolean;
}

/** Classify a Span-03 v2 HTTP status code into its canonical error type and retryability. */
export function classifyHttpError(status: number, bodyCode?: string): HttpErrorInfo {
  switch (status) {
    case 400:
    case 422:
      return { errorType: "invalid_request", retryable: false };
    case 401:
    case 403:
      return { errorType: "auth", retryable: false };
    case 402:
      return { errorType: "out_of_credits", retryable: false };
    case 404:
      return { errorType: "not_found", retryable: false };
    case 409:
      return { errorType: "conflict", retryable: false };
    case 429:
      return { errorType: "rate_limited", retryable: true };
    default:
      if (status >= 500) {
        return {
          errorType: "server_error",
          retryable: HTTP_RETRY_STATUSES.some((s) => s === status),
        };
      }
      if (bodyCode === "out_of_credits") {
        return { errorType: "out_of_credits", retryable: false };
      }
      return { errorType: "invalid_request", retryable: false };
  }
}

/** Canonical Span-03 v2 WebSocket close code policy shared across all six Span SDKs. */
export type CloseAction =
  | "clean_end"
  | "reconnect"
  | "fatal_auth"
  | "fatal_not_found"
  | "fatal_conflict"
  | "fatal_protocol"
  | "fatal_credits";

/** Classify a Span-03 v2 WebSocket close code into its canonical {@link CloseAction}. */
export function classifyCloseCode(code: number): CloseAction {
  switch (code) {
    case 1000:
      return "clean_end";
    case 4001:
      return "fatal_auth";
    case 4004:
      return "fatal_not_found";
    case 4009:
      return "fatal_conflict";
    case 4400:
    case 4408: // no ack for 60 s
    case 4413:
    case 4029:
    case 4503:
      return "fatal_protocol";
    case 4402:
      return "fatal_credits";
    default:
      // A newer server may add codes; reattach within the hold window.
      return "reconnect";
  }
}

export type FilterOptions = SignalOptions & {
  /** Optional explicit signal kind assertion (`event`, `state`, `count`, `location`). */
  signal?: "event" | "state" | "count" | "location";
  [key: string]: unknown;
};

export interface StreamConfig {
  verifierContext?: VerifierContext;
  model?: string;
  res?: number;
  questions: Question[];
  /** Only listed question IDs produce filtered values and events. Omit for raw results only. */
  filters?: Record<string, FilterOptions>;
  /** @internal */
  answers_per_s?: Partial<
    Record<"yes_no" | "count" | "choice" | "points" | "boxes" | "moment", number>
  >;
  metadata?: Record<string, unknown>;
}

export interface CreateStreamResponse {
  id: string;
  ws_url: string;
  token: string;
  hold_seconds?: number;
}

export interface Heatmap {
  w: number;
  h: number;
  cells: string;
}

interface AnswerFields {
  yes_no: boolean;
  count: number;
  choice: string;
  moment: boolean;
  points: Array<{ x: number; y: number; score?: number }>;
  boxes: Array<{ x0: number; y0: number; x1: number; y1: number; score?: number }>;
}

/** Each answer carries exactly one question kind. */
export type AnswerValue = {
  [K in keyof AnswerFields]: Pick<AnswerFields, K> &
    Partial<Record<Exclude<keyof AnswerFields, K>, never>>;
}[keyof AnswerFields];

export interface Answer {
  question: string;
  value: AnswerValue;
  confidence: number;
  heatmap?: Heatmap | null;
}

export interface FrameResult {
  type: "result";
  seq: number;
  client_seq?: number;
  t: number;
  answers?: Answer[];
  error?: unknown;
  latency_ms?: number;
}

export function raiseForHttpStatus(status: number, ok: boolean, text: string): void {
  if (ok) {
    return;
  }
  let bodyCode: string | undefined;
  let message = text.trim() || `HTTP ${status}`;
  try {
    const parsed = JSON.parse(text) as Record<string, unknown>;
    if (typeof parsed.error === "string") {
      bodyCode = parsed.error;
    } else if (parsed.error && typeof parsed.error === "object") {
      const nested = parsed.error as Record<string, unknown>;
      if (typeof nested.code === "string") bodyCode = nested.code;
      if (typeof nested.message === "string") message = nested.message;
    }
    if (typeof parsed.message === "string") {
      message = parsed.message;
    }
  } catch {
    // Plain-text error response.
  }
  const mapped = classifyHttpError(status, bodyCode);
  throw new SpanError(message, mapped.errorType, status, mapped.retryable, bodyCode);
}

const ANSWER_VALUE_KEYS = ["yes_no", "count", "choice", "moment", "points", "boxes"] as const;
export type AnswerValueKey = (typeof ANSWER_VALUE_KEYS)[number];

function payloadError(kind: AnswerValueKey, value: unknown): string | undefined {
  switch (kind) {
    case "moment":
    case "yes_no":
      return typeof value === "boolean" ? undefined : `${kind} must be boolean`;
    case "count":
      return Number.isFinite(value) ? undefined : "count must be a finite number";
    case "choice":
      return typeof value === "string" ? undefined : "choice must be string";
    case "points":
    case "boxes": {
      if (!Array.isArray(value)) return `${kind} must be array`;
      const fields = kind === "points" ? ["x", "y"] : ["x0", "y0", "x1", "y1"];
      for (const item of value) {
        const row = item as Record<string, unknown> | null;
        if (!row || typeof row !== "object" || !fields.every((k) => Number.isFinite(row[k]))) {
          return kind === "points" ? "invalid point entry" : "invalid box entry";
        }
        if (row.score != null && !Number.isFinite(row.score)) {
          return "location score must be a finite number";
        }
      }
      return undefined;
    }
  }
}

// Live streams reject malformed frames. Offline filters skip individual invalid answers.
export function parseAnswer(
  raw: unknown,
  questionKinds?: ReadonlyMap<string, AnswerValueKey>,
): { kind: AnswerValueKey; answer: Answer } | { error: string } {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { error: "malformed server answer: expected object" };
  }
  const { question, value, confidence, heatmap } = raw as Record<string, unknown>;
  if (typeof question !== "string" || !question) {
    return { error: "malformed server answer: missing question id" };
  }
  const invalid = (detail: string) => ({
    error: `malformed server answer for '${question}': ${detail}`,
  });
  if (heatmap != null && (typeof heatmap !== "object" || Array.isArray(heatmap))) {
    return invalid("heatmap must be an object");
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return invalid("value must be an object");
  }
  const v = value as Record<string, unknown>;
  const keys = ANSWER_VALUE_KEYS.filter((key) => Object.hasOwn(v, key) && v[key] !== undefined);
  const kind = keys[0];
  if (keys.length !== 1 || !kind) return invalid("unrecognized or ambiguous value payload");
  const expected = questionKinds?.get(question);
  if (expected !== undefined && kind !== expected) {
    return invalid(`expected '${expected}' value, got '${kind}'`);
  }
  const issue = payloadError(kind, v[kind]);
  if (issue) return invalid(issue);
  if (typeof confidence !== "number" || !Number.isFinite(confidence)) {
    return invalid("confidence must be a finite number");
  }
  return {
    kind,
    answer: {
      question,
      value: v as AnswerValue,
      confidence,
      heatmap: (heatmap as Heatmap | null | undefined) ?? null,
    },
  };
}

export function validateAndParseAnswer(
  raw: unknown,
  questionKinds?: ReadonlyMap<string, AnswerValueKey>,
): Answer {
  const parsed = parseAnswer(raw, questionKinds);
  if ("error" in parsed) throw new SpanError(parsed.error, "fatal_protocol");
  return parsed.answer;
}

export function parseServerMessage(raw: string): Record<string, unknown> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new SpanError("malformed server message: invalid JSON", "fatal_protocol");
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new SpanError("malformed server message: expected JSON object", "fatal_protocol");
  }
  const msg = parsed as Record<string, unknown>;
  if (typeof msg.type !== "string" || msg.type.trim().length === 0) {
    throw new SpanError(
      "malformed server message: missing or non-string type",
      "fatal_protocol",
    );
  }
  if (
    msg.type === "ended" &&
    ((msg.reason != null && typeof msg.reason !== "string") ||
      (msg.duration_s != null && !Number.isFinite(msg.duration_s)))
  ) {
    throw new SpanError("malformed server ended message", "fatal_protocol");
  }
  if (
    msg.type === "ended" &&
    typeof msg.reason === "string" &&
    ["out_of_credits", "invalid", "model_error", "server_error", "buffer_full"].includes(msg.reason)
  ) {
    throw new SpanError("stream ended: " + msg.reason, msg.reason);
  }
  return msg;
}

export function validateAckSeq(msg: Record<string, unknown>): number {
  if (typeof msg.seq !== "number" || !Number.isInteger(msg.seq) || msg.seq < 0) {
    throw new SpanError(
      "malformed server ack message: seq must be a non-negative integer",
      "fatal_protocol",
    );
  }
  return msg.seq;
}

type ServerMessage =
  | { type: "ack"; seq: number }
  | { type: "dropped"; reason: string; count: number; seq?: number }
  | { type: "ended" | "unknown" }
  | { type: "error"; code: string; message: string }
  | Omit<FrameResult, "t">;

export function decodeMessage(
  raw: string,
  kinds: ReadonlyMap<string, AnswerValueKey>,
): ServerMessage {
  const msg = parseServerMessage(raw);
  switch (msg.type) {
    case "ack":
      return { type: "ack", seq: validateAckSeq(msg) };
    case "dropped": {
      const { count, reason } = msg;
      if (
        typeof reason !== "string" ||
        typeof count !== "number" ||
        !Number.isSafeInteger(count) ||
        count <= 0
      ) {
        throw new SpanError("invalid dropped notification", "fatal_protocol");
      }

      const seq = msg.seq;
      if (
        seq !== undefined &&
        (typeof seq !== "number" ||
          !Number.isSafeInteger(seq) ||
          seq < 0 ||
          seq === Number.MAX_SAFE_INTEGER ||
          count !== 1)
      ) {
        throw new SpanError("invalid sequenced drop", "fatal_protocol");
      }
      return { type: "dropped", count, reason, seq };
    }
    case "result": {
      const input = msg.client_seq;
      if (
        input !== undefined &&
        (typeof input !== "number" || !Number.isSafeInteger(input) || input < 0)
      ) {
        throw new SpanError("invalid client_seq", "fatal_protocol");
      }
      if (typeof msg.seq !== "number" || !Number.isInteger(msg.seq) || msg.seq < 0) {
        throw new SpanError(
          "malformed server result: seq must be a non-negative integer",
          "fatal_protocol",
        );
      }
      const seq = msg.seq;
      let answers: Answer[] = [];
      if (msg.answers == null && msg.error == null) {
        throw new SpanError("result requires answers or error", "fatal_protocol");
      }
      if (msg.answers != null) {
        if (!Array.isArray(msg.answers)) {
          throw new SpanError(
            "malformed server result: answers must be an array",
            "fatal_protocol",
          );
        }
        answers = msg.answers.map((a) => validateAndParseAnswer(a, kinds));
      }
      if (
        msg.latency_ms !== undefined &&
        (typeof msg.latency_ms !== "number" || !Number.isFinite(msg.latency_ms))
      ) {
        throw new SpanError(
          "malformed server result: latency_ms must be a finite number",
          "fatal_protocol",
        );
      }

      return {
        type: "result",
        seq,
        client_seq: input,
        answers,
        error: msg.error,
        latency_ms: msg.latency_ms,
      };
    }
    case "error":
      return {
        type: "error",
        code: typeof msg.code === "string" ? msg.code : "fatal_protocol",
        message: typeof msg.message === "string" ? msg.message : "server error",
      };
    case "ended":
      return { type: "ended" };
    default:
      return { type: "unknown" };
  }
}
