import { responseObject } from "./response.js";
import type { WatchOptions } from "../watch.js";
import { SpanError } from "../error.js";
import {
  DEFAULT_MODEL,
  decodeMessage,
  parseServerMessage,
  raiseForHttpStatus,
  type AnswerValueKey,
  type FrameResult,
} from "../protocol.js";
import { questionKind, type Question } from "../questions.js";
import { backoffMs } from "../transport.js";
import { MiB, chunks, pause, bounded } from "./input.js";

export interface Gateway {
  base: string;
  headers: Record<string, string>;
  timeout: number;
  retries: number;
  handshake: number;
  remove(id: string): Promise<void>;
}
export type Settings = Required<Omit<WatchOptions, "questions">> & { questions: Question[] };
export function invalid(message: string): never {
  throw new SpanError(message, "fatal_protocol");
}
export function resultsFor(settings: Settings) {
  const kinds = new Map<string, AnswerValueKey>(
    settings.questions.map((q) => [q.id, questionKind(q)]),
  );
  // A numbered drop advances the same cursor as a result, without yielding a frame.
  let next = 0;
  return (raw: string): FrameResult | number | "ended" | undefined => {
    const msg = decodeMessage(raw, kinds);
    if (msg.type === "error") throw new SpanError(msg.message, msg.code);
    if (msg.type === "ended") return "ended";
    if (msg.type !== "dropped" && msg.type !== "result") return;
    if (msg.seq === undefined) return;
    if (msg.seq !== next) invalid("Invalid video sequence");
    next++;
    if (msg.type === "dropped") return msg.seq;
    const ms = parseServerMessage(raw).video_ms ?? (msg.seq * 1000) / settings.fps;
    if (typeof ms !== "number" || !Number.isFinite(ms) || ms < 0) invalid("Invalid video_ms");
    return { ...msg, t: ms / 1000 };
  };
}

async function* ndjson(response: Response) {
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let tail = "";
  for await (const chunk of chunks(response)) {
    tail += decoder.decode(chunk, { stream: true });
    let end;
    while ((end = tail.indexOf("\n")) >= 0) {
      if (end > 8 * MiB) invalid("Result too large");
      const line = tail.slice(0, end).trim();
      tail = tail.slice(end + 1);
      if (line) yield line;
    }
    if (tail.length > 8 * MiB) invalid("Result too large");
  }
  tail += decoder.decode();
  if (tail.trim()) yield tail;
}

const partSize = 8 * MiB;
async function* parts(source: Blob | Response) {
  if (source instanceof Blob) {
    for (let i = 0; i < source.size; i += partSize) yield source.slice(i, i + partSize);
    return;
  }
  const part = new Uint8Array(partSize);
  let offset = 0;
  for await (const chunk of chunks(source)) {
    for (let i = 0; i < chunk.length;) {
      const n = Math.min(partSize - offset, chunk.length - i);
      part.set(chunk.subarray(i, i + n), offset);
      offset += n;
      i += n;
      if (offset === partSize) {
        yield new Blob([part]);
        offset = 0;
      }
    }
  }
  if (offset) yield new Blob([part.subarray(0, offset)]);
}

export async function* upload(source: Blob | Response, settings: Settings, gateway: Gateway) {
  const { model = DEFAULT_MODEL, questions, fps, res, signal } = settings;
  const decode = resultsFor(settings);
  const query =
    "?" +
    new URLSearchParams({
      model,
      res: String(res),
      fps: String(fps),
      questions: JSON.stringify(questions),
    }).toString();
  const endpoint = gateway.base + "/v1/streams/videos";
  // Only known-length Blob bodies are sent, so fetch computes Content-Length in browsers too.
  const request = async (path: string, method: string, body?: Blob) => {
    signal.throwIfAborted();
    const timeout = new AbortController();
    const timer = setTimeout(() => timeout.abort(), gateway.timeout);
    try {
      const response = await fetch(endpoint + path, {
        method,
        body,
        headers: { ...gateway.headers, "Content-Type": "application/octet-stream" },
        redirect: "manual",
        signal: AbortSignal.any([signal, timeout.signal]),
      });
      if (!response.ok) {
        if (response.type === "opaqueredirect")
          throw new SpanError("Video redirect blocked", "invalid_request");
        raiseForHttpStatus(
          response.status,
          false,
          response.body ? await (await bounded(response, MiB)).text() : "",
        );
      }
      if (!response.body) invalid("Missing video response");
      return response;
    } finally {
      clearTimeout(timer);
    }
  };
  const json = async (path: string, method = "GET", body?: Blob) => {
    for (let i = 0; ; i++) {
      try {
        const response = await request(path, method, body);
        const text = await (await bounded(response, 32 * MiB)).text();
        return responseObject(text, "video");
      } catch (error) {
        signal.throwIfAborted();
        if (
          path.startsWith("/uploads?") ||
          i >= gateway.retries ||
          (error instanceof SpanError && !error.retryable && error.bodyCode !== "part_failed")
        )
          throw error;
        await pause(backoffMs(i + 1), signal);
      }
    }
  };
  if (source instanceof Response) {
    const size = Number(source.headers.get("content-length"));
    if (size > 0 && size <= partSize && !source.headers.get("content-encoding"))
      source = await bounded(source, partSize);
  }
  if (source instanceof Blob) {
    if (!source.size) throw new SpanError("Empty video", "invalid_config");
    if (source.size <= 500_000_000) {
      let response: Response | undefined;
      try {
        response = await request(query, "POST", source);
      } catch (error) {
        if (!(error instanceof SpanError && error.status === 413)) throw error;
      }
      if (response) {
        for await (const line of ndjson(response)) {
          signal.throwIfAborted();
          const row = decode(line);
          if (row === "ended") return;
          if (typeof row === "object") yield row;
        }
        invalid("Video stream closed before ended");
      }
    }
  }
  const { id, min_part_bytes: min, max_parts: max } = await json("/uploads" + query, "POST");
  if (
    typeof id !== "string" ||
    !/^[a-z\d_-]{1,128}$/i.test(id) ||
    typeof min !== "number" ||
    min > partSize ||
    typeof max !== "number" ||
    !Number.isSafeInteger(max)
  )
    invalid("Invalid video upload session");
  const path = "/uploads/" + id;
  let count = 0;
  for await (const part of parts(source)) {
    if (++count > max) throw new SpanError("Too many upload parts", "invalid_config");
    const receipt = await json(path + "/parts/" + count, "PUT", part);
    if (receipt.part !== count) invalid("Unexpected upload part receipt");
  }
  if (!count) throw new SpanError("Empty video", "invalid_config");
  await json(path + ":complete", "POST");
  let after = 0;
  for (;;) {
    const job = await json("/" + id);
    if (job.status === "failed")
      throw new SpanError(
        typeof job.error === "string" ? job.error : "Video job failed",
        "video_failed",
      );
    if (job.status !== "done" && job.status !== "processing") invalid("Unknown video job state");
    for (;;) {
      const { data, has_more, next_after } = await json(
        "/" + id + "/results?after=" + after + "&limit=500",
      );
      if (
        !Array.isArray(data) ||
        typeof has_more !== "boolean" ||
        typeof next_after !== "number" ||
        !Number.isSafeInteger(next_after) ||
        next_after < after ||
        ((data.length || has_more) && next_after === after)
      )
        invalid("Invalid video results page");
      for (const entry of data) {
        signal.throwIfAborted();
        const row = decode(JSON.stringify(entry));
        const seq = typeof row === "object" ? row.seq : row;
        if (typeof seq !== "number" || seq < after || seq >= next_after)
          invalid("Unexpected video result");
        after = seq + 1;
        if (typeof row === "object") yield row;
      }
      after = next_after;
      if (!has_more) break;
    }
    if (job.status === "done") return;
    await pause(1000, signal);
  }
}
