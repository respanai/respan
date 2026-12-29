import type { Respan as RespanTracing, RespanOptions } from "./_core.js";

export class Tracing {
  readonly #key: string;
  #active?: Promise<RespanTracing>;

  constructor(key: string) {
    this.#key = key;
  }

  /** Configure on the first call. Concurrent callers share initialization. */
  enable(options: RespanOptions = {}): Promise<RespanTracing> {
    if (this.#active) {
      if (Object.keys(options).length)
        return Promise.reject(new Error("Tracing is already enabled. Configure it on the first call."));
      return this.#active;
    }
    this.#active = this.#start(options).catch((error) => {
      this.#active = undefined;
      throw error;
    });
    return this.#active;
  }

  async #start(options: RespanOptions) {
    const { Respan } = await import("./_core.js");
    const tracing = new Respan({ ...options, apiKey: options.apiKey ?? this.#key });
    try {
      await tracing.initialize();
      return tracing;
    } catch (error) {
      await tracing.shutdown().catch(() => {});
      throw error;
    }
  }
}
