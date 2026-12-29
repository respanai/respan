import { responseObject } from "./internal/response.js";
import { SpanError } from "./error.js";
import { env, resolveBaseUrl } from "./internal/gateway.js";
import {
  DEFAULT_MODEL,
  TIMEOUTS_S,
  HTTP_RETRY_STATUSES,
  type StreamConfig,
  type CreateStreamResponse,
  raiseForHttpStatus,
} from "./protocol.js";
import { prepareFilters } from "./filters.js";
import { resolveQuestions, type Questions } from "./questions.js";
import { attachWsUrl, backoffMs, openWebSocketAndAwaitAck } from "./transport.js";
import { Stream } from "./stream.js";
import { watchVideo, type WatchOptions, type WatchSource } from "./watch.js";

/** Safe retryable HTTP statuses for `POST /v1/streams` stream creation. */
const POST_CREATE_RETRY_STATUSES: readonly number[] = [429, 503];

function encodeStreamConfig(body: object): string {
  try {
    return JSON.stringify(body, (_, value: unknown) => {
      if (typeof value === "number" && !Number.isFinite(value)) {
        throw new TypeError("non-finite number");
      }
      return value;
    });
  } catch {
    // Serialization errors may include private metadata.
    throw new SpanError("stream config must be valid JSON", "invalid_config");
  }
}

function validStreamId(id: unknown): id is string {
  return typeof id === "string" && !!id.trim() && id !== "." && id !== "..";
}

function validWebSocketUrl(value: unknown): value is string {
  if (typeof value !== "string") return false;
  try {
    const url = new URL(value);
    return (url.protocol === "ws:" || url.protocol === "wss:") && !url.hash;
  } catch {
    return false;
  }
}

function parseRetryAfterMs(headerVal: string | null): number | null {
  if (!headerVal) return null;
  const sec = Number(headerVal);
  if (Number.isFinite(sec) && sec >= 0) {
    return Math.min(sec * 1000, 10_000);
  }
  const dateMs = Date.parse(headerVal);
  if (Number.isFinite(dateMs)) {
    return Math.min(Math.max(dateMs - Date.now(), 0), 10_000);
  }
  return null;
}

export interface SpanOptions {
  apiKey?: string;
  /** API root. Defaults to `RESPAN_GATEWAY_URL`, then the public gateway. */
  baseUrl?: string;
  httpTimeoutMs?: number;
  wsConnectTimeoutMs?: number;
  endDrainTimeoutMs?: number;
  maxHttpRetries?: number;
}

export type ConnectOptions = Omit<StreamConfig, "questions"> & { questions: Questions };

export class Span {
  readonly #apiKey: string;
  readonly #baseUrl: string;
  private readonly httpTimeoutMs: number;
  private readonly wsConnectTimeoutMs: number;
  private readonly endDrainTimeoutMs: number;
  private readonly maxHttpRetries: number;

  constructor(opts?: SpanOptions) {
    const gateway = resolveBaseUrl(opts?.baseUrl);
    this.#baseUrl = gateway.baseUrl;
    this.#apiKey = (
      opts?.apiKey ??
      (env("RESPAN_API_KEY")?.trim() ||
        env("SPAN03_API_KEY")?.trim() ||
        "")
    ).trim();
    if (this.#apiKey.startsWith("op://"))
      throw new SpanError("resolve the API key before connecting", "invalid_config");
    if (!this.#apiKey && !gateway.configured)
      throw new SpanError(
        "set RESPAN_API_KEY or configure an authenticating proxy",
        "invalid_config",
      );
    this.httpTimeoutMs = opts?.httpTimeoutMs ?? TIMEOUTS_S.http_request * 1000;
    this.wsConnectTimeoutMs = opts?.wsConnectTimeoutMs ?? TIMEOUTS_S.ws_connect * 1000;
    this.endDrainTimeoutMs = opts?.endDrainTimeoutMs ?? TIMEOUTS_S.end_drain * 1000;
    this.maxHttpRetries = opts?.maxHttpRetries ?? 3;
  }

  private headers(): Record<string, string> {
    const out: Record<string, string> = { "Content-Type": "application/json" };
    if (this.#apiKey) {
      out.Authorization = `Bearer ${this.#apiKey}`;
    }
    return out;
  }

  private async fetchWithTimeoutAndRetry(
    url: string,
    init: RequestInit,
    opts?: {
      allowRetry?: boolean;
      retryStatuses?: readonly number[];
      retryTransportErrors?: boolean;
      timeoutMs?: number;
    },
  ): Promise<string> {
    const allowRetry = opts?.allowRetry ?? true;
    const retryStatuses = opts?.retryStatuses ?? HTTP_RETRY_STATUSES;
    const retryTransportErrors = opts?.retryTransportErrors ?? true;
    const timeoutMs = opts?.timeoutMs ?? this.httpTimeoutMs;
    const maxAttempts = allowRetry ? this.maxHttpRetries + 1 : 1;
    let lastErr: unknown;

    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      let resp: Response;
      let text: string;
      try {
        // keep AbortController timer active through both headers AND body read.
        resp = await fetch(url, { ...init, redirect: "manual", signal: controller.signal });
        if (init.method === "DELETE" && (resp.ok || resp.status === 404)) {
          // Never retry a confirmed deletion because its unused body stalled.
          void resp.body?.cancel().catch(() => {});
          return "";
        }
        text = await resp.text();
      } catch (err) {
        const isAbort =
          err instanceof Error && (err.name === "AbortError" || err.name === "TimeoutError");
        lastErr = new SpanError(
          isAbort ? `HTTP request timed out after ${timeoutMs}ms` : "HTTP request failed",
          "transport_error",
          undefined,
          true,
        );
        if (allowRetry && retryTransportErrors && attempt < maxAttempts) {
          const backoff = backoffMs(attempt);
          await new Promise((r) => setTimeout(r, backoff));
          continue;
        }
        throw lastErr;
      } finally {
        clearTimeout(timer);
      }

      if (allowRetry && attempt < maxAttempts && retryStatuses.includes(resp.status)) {
        const retryAfter = parseRetryAfterMs(resp.headers.get("retry-after"));
        const delay = retryAfter ?? backoffMs(attempt);
        await new Promise((r) => setTimeout(r, delay));
        continue;
      }

      // Browser fetch hides the HTTP status of a manual redirect.
      if (resp.type === "opaqueredirect") {
        throw new SpanError("HTTP redirect blocked", "invalid_request");
      }
      raiseForHttpStatus(resp.status, resp.ok, text);
      return text;
    }

    throw lastErr instanceof Error
      ? lastErr
      : new SpanError("HTTP request failed", "transport_error");
  }

  async createStream(config: StreamConfig): Promise<CreateStreamResponse> {
    prepareFilters(config);
    return this.postStream(config);
  }

  private async postStream(config: StreamConfig): Promise<CreateStreamResponse> {
    const body = {
      model: config.model ?? DEFAULT_MODEL,
      res: config.res ?? 640,
      questions: config.questions,
      answers_per_s: config.answers_per_s,
      ...(config.metadata ? { metadata: config.metadata } : {}),
    };
    // attach UUID4 Idempotency-Key and only retry HTTP 429/503 (never 500/502/504 or timeouts).
    const text = await this.fetchWithTimeoutAndRetry(
      `${this.#baseUrl}/v1/streams`,
      {
        method: "POST",
        headers: {
          ...this.headers(),
          "Idempotency-Key": globalThis.crypto.randomUUID(),
        },
        body: encodeStreamConfig(body),
      },
      {
        allowRetry: true,
        retryStatuses: POST_CREATE_RETRY_STATUSES,
        retryTransportErrors: false,
      },
    );
    const created = responseObject(text, "createStream") as Partial<CreateStreamResponse>;
    const { id, ws_url, token } = created;
    if (!validStreamId(id)) {
      throw new SpanError("invalid createStream response id", "transport_error");
    }
    if (!validWebSocketUrl(ws_url) || typeof token !== "string" || !token.trim()) {
      await this.deleteStreamBestEffort(id).catch(() => {});
      throw new SpanError("invalid createStream ws_url or token", "transport_error");
    }
    const hold = created.hold_seconds;
    if (hold !== undefined && (!Number.isFinite(hold) || hold < 0)) {
      await this.deleteStreamBestEffort(id).catch(() => {});
      throw new SpanError("invalid hold_seconds", "fatal_protocol");
    }
    // Node's default inspection would expose both the token and signed URL.
    // The non-enumerable hook leaves JSON and object spread unchanged.
    return Object.defineProperty(
      { ...created, id, ws_url, token },
      Symbol.for("nodejs.util.inspect.custom"),
      {
        value: () => ({ id, credentials: "[redacted]" }),
      },
    );
  }

  private streamUrl(id: string): string {
    if (!validStreamId(id)) throw new SpanError("invalid stream id", "invalid_config");
    return `${this.#baseUrl}/v1/streams/${encodeURIComponent(id)}`;
  }

  async getStream(streamId: string): Promise<Record<string, unknown>> {
    const text = await this.fetchWithTimeoutAndRetry(this.streamUrl(streamId), {
      method: "GET",
      headers: this.headers(),
    });
    return responseObject(text, "getStream");
  }

  async deleteStream(
    streamId: string,
    opts?: { allowRetry?: boolean; timeoutMs?: number },
  ): Promise<void> {
    await this.fetchWithTimeoutAndRetry(
      this.streamUrl(streamId),
      {
        method: "DELETE",
        headers: this.headers(),
      },
      {
        allowRetry: opts?.allowRetry ?? true,
        timeoutMs: opts?.timeoutMs,
      },
    );
  }

  /** Ask one or more questions. A plain string asks a yes/no question. Break to close. */
  watch(
    source: WatchSource,
    input: Questions | WatchOptions,
    settings?: Omit<WatchOptions, "questions">,
  ) {
    const options =
      input && typeof input === "object" && "questions" in input ? input : { questions: input };
    return watchVideo(
      this,
      source,
      { ...options, ...settings },
      {
        base: this.#baseUrl,
        headers: this.headers(),
        retries: this.maxHttpRetries,
        timeout: this.httpTimeoutMs,
        handshake: this.wsConnectTimeoutMs,
        remove: (id) => this.deleteStreamBestEffort(id),
      },
    );
  }

  /** single best-effort DELETE with short timeout (<= 5s) and no retry loop. */
  private async deleteStreamBestEffort(streamId: string): Promise<void> {
    const shortTimeoutMs = Math.min(this.httpTimeoutMs, this.endDrainTimeoutMs, 5000);
    await this.deleteStream(streamId, { allowRetry: false, timeoutMs: shortTimeoutMs });
  }

  async connect(config: ConnectOptions): Promise<Stream> {
    // validate config & questions eagerly BEFORE POST /v1/streams.
    const { engine, questions } = prepareFilters({
      ...config,
      questions: resolveQuestions(config?.questions),
    });
    const { model, verifierContext } = config;
    const res = config.res ?? 640;
    const created = await this.postStream({ ...config, questions, res });
    try {
      const url = attachWsUrl(created.ws_url, created.token, res, 0);
      return await openWebSocketAndAwaitAck(
        url,
        this.wsConnectTimeoutMs,
        (ws, initialAck) =>
          new Stream(
            () => this.deleteStreamBestEffort(created.id),
            {
              id: created.id,
              wsUrl: created.ws_url,
              res,
              token: created.token,
              holdSeconds: created.hold_seconds ?? TIMEOUTS_S.default_hold_seconds,
              questions,
              engine,
              verifierContext,
              model,
              initialServerAck: initialAck,
              wsConnectTimeoutMs: this.wsConnectTimeoutMs,
              endDrainTimeoutMs: this.endDrainTimeoutMs,
            },
            ws,
          ),
      );
    } catch (err) {
      await this.deleteStreamBestEffort(created.id).catch(() => {});
      throw err;
    }
  }
}
