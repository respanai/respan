import { Tracing } from "./client-tracing.js";
import type { Span } from "./span03/index.js";

type Json = Record<string, unknown>;
type Input = Json & { model: string };
export type RespanOptions = { apiKey?: string; gatewayUrl?: string };
type CallOptions = { signal?: AbortSignal };

export class GatewayError extends Error {
  constructor(
    readonly status: number,
    readonly body: string,
  ) {
    super("Gateway HTTP " + status);
  }
}

async function* events(body: ReadableStream<Uint8Array>) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  const data: string[] = [];
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = pending.indexOf("\n")) >= 0) {
        const line = pending.slice(0, newline).replace(/\r$/, "");
        pending = pending.slice(newline + 1);
        if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
        if (!line && data.length) {
          const chunk = data.join("\n");
          data.length = 0;
          if (chunk === "[DONE]") return;
          if (chunk) yield JSON.parse(chunk) as Json;
        }
      }
    }
  } finally {
    await reader.cancel();
    reader.releaseLock();
  }
}

export class Respan {
  readonly #key: string;
  readonly #url: string;
  #span?: Promise<Span>;
  readonly tracing: Tracing;
  constructor(options: RespanOptions = {}) {
    const env = typeof process === "undefined" ? {} : process.env;
    this.#key = (options.apiKey ?? env.RESPAN_API_KEY ?? "").trim();
    if (!this.#key || /[\r\n]/.test(this.#key))
      throw new Error("Set RESPAN_API_KEY or pass apiKey");
    this.tracing = new Tracing(this.#key);
    this.#url = (
      options.gatewayUrl ||
      env.RESPAN_GATEWAY_URL ||
      "https://gateway.respan.ai"
    ).replace(/\/+$/, "");
  }
  async #post(path: string, body: Json, options?: CallOptions) {
    const res = await fetch(this.#url + path, {
      method: "POST",
      redirect: "error",
      signal: options?.signal ?? AbortSignal.timeout(120000),
      headers: {
        Authorization: "Bearer " + this.#key,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new GatewayError(res.status, await res.text());
    return res;
  }
  #endpoint(path: string) {
    const post = this.#post.bind(this);
    function create(
      body: Input & { stream: true },
      options?: CallOptions,
    ): Promise<AsyncGenerator<Json>>;
    function create(
      body: Input & { stream?: false },
      options?: CallOptions,
    ): Promise<Json>;
    async function create(body: Input, options?: CallOptions) {
      const res = await post(path, body, options);
      if (body.stream === true) return events(res.body!);
      return (await res.json()) as Json;
    }
    return { create };
  }
  readonly chat = { completions: this.#endpoint("/v1/chat/completions") };
  readonly responses = this.#endpoint("/v1/responses");
  readonly messages = this.#endpoint("/v1/messages");
  async #gemini(
    { model, ...body }: Input,
    stream: boolean,
    options?: CallOptions,
  ) {
    if (!model) throw new Error("model is required");
    const action = stream ? "streamGenerateContent?alt=sse" : "generateContent";
    return this.#post(
      "/v1beta/models/" + encodeURIComponent(model) + ":" + action,
      body,
      options,
    );
  }
  readonly models = {
    generateContent: async (input: Input, options?: CallOptions) =>
      (await this.#gemini(input, false, options)).json() as Promise<Json>,
    generateContentStream: async (input: Input, options?: CallOptions) =>
      events((await this.#gemini(input, true, options)).body!),
  };
  span03() {
    return (this.#span ??= import("./span03/index.js").then(
      ({ Span }) => new Span({ apiKey: this.#key, baseUrl: this.#url }),
    ));
  }
  async *watch(...args: Parameters<Span["watch"]>) {
    yield* (await this.span03()).watch(...args);
  }
  readonly streams = {
    create: async (...args: Parameters<Span["createStream"]>) =>
      (await this.span03()).createStream(...args),
    get: async (id: string) => (await this.span03()).getStream(id),
    delete: async (id: string) => (await this.span03()).deleteStream(id),
    connect: async (...args: Parameters<Span["connect"]>) =>
      (await this.span03()).connect(...args),
  };
}
