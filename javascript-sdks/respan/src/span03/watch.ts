import type { Span } from "./api.js";
import { DEFAULT_MODEL, type StreamConfig, type FrameResult } from "./protocol.js";
import { SpanError } from "./error.js";
import { resolveQuestions, type Questions } from "./questions.js";

import { prepareFilters } from "./filters.js";
import { imageBytes, sniffImageType, type FrameData } from "./image.js";
import {
  interruptible,
  pause,
  bounded,
  maxImage,
  mjpeg,
  sourceRequest,
  type Packet,
} from "./internal/input.js";
import { upload, type Gateway, type Settings } from "./internal/upload.js";
import { hls, transportStream } from "./internal/hls.js";
import { relay } from "./internal/relay.js";

// Node-only typecheckers may not load lib.dom.
type BrowserSource<K extends string> =
  typeof globalThis extends Record<K, { prototype: infer T }> ? T : never;
export type WatchSource =
  | string
  | FrameData
  | Iterable<FrameData>
  | AsyncIterable<FrameData>
  | BrowserSource<"HTMLVideoElement">
  | BrowserSource<"HTMLCanvasElement">
  | BrowserSource<"MediaStream">;
export type WatchOptions = Pick<StreamConfig, "model" | "res"> & {
  questions: Questions;
  /** Use local VP9 instead of forwarding the source. Requires a file path or RTSP
   * URL in Node, or a playing video, canvas or MediaStream in a browser. */
  encodeLocally?: boolean;
  fps?: number;
  signal?: AbortSignal;
};

// An application's camera iterator may stay pending indefinitely. Request
// cleanup on cancellation but do not wait for that pending read to finish.
async function* interruptibleFrames(source: AsyncIterable<FrameData>, signal: AbortSignal) {
  const iterator = source[Symbol.asyncIterator]();
  try {
    for (;;) {
      signal.throwIfAborted();
      const item = await interruptible(iterator.next(), signal);
      if (item.done) return;
      yield item.value;
    }
  } finally {
    const release = iterator.return?.();
    if (signal.aborted) void release?.catch(() => {});
    else await release;
  }
}

type CaptureSettings = Settings & { controller: AbortController };

async function* sendFrames(
  client: Span,
  frames: AsyncIterable<FrameData> | Iterable<FrameData>,
  settings: CaptureSettings,
  fileClock = false,
) {
  const { signal, controller, questions, res, model, encodeLocally, fps } = settings;
  async function* validated() {
    for await (const frame of frames) {
      signal.throwIfAborted();
      if (frame instanceof Blob && frame.size > maxImage)
        throw new SpanError("Image too large", "invalid_config");
      const bytes = await interruptible(imageBytes(frame), signal);
      if (!encodeLocally) {
        if (bytes.length > maxImage) throw new SpanError("Image too large", "invalid_config");
        sniffImageType(bytes);
      }
      yield bytes;
    }
  }

  const input = validated();
  try {
    const first = await input.next();
    if (first.done) return;
    signal.throwIfAborted();
    const stream = await interruptible(client.connect({ questions, res, model }), signal, (session) =>
      session.close(),
    );
    let sent = 0;
    let eof = false;
    // Pace encoded files by media time, independently of model decisions.
    async function produce(bytes: Uint8Array) {
      let blockedSince: number | undefined;
      let nextSend = 0;
      for (;;) {
        signal.throwIfAborted();
        try {
          if (encodeLocally) {
            const delay = nextSend - performance.now();
            if (fileClock && delay > 0) await pause(delay, signal);
            stream.sendVp9(bytes, fileClock ? Math.floor((sent * 1000) / fps) : undefined);
            if (fileClock) nextSend = performance.now() + 1000 / fps;
          } else stream.sendImage(bytes);
        } catch (error) {
          if (!(error instanceof SpanError && error.code === "backpressure")) throw error;
          blockedSince ??= performance.now();
          if (performance.now() - blockedSince >= 30000) throw error;
          await pause(10, signal);
          continue;
        }
        blockedSince = undefined;
        // Synchronous iterables must let socket and cancellation callbacks run.
        if (++sent % 32 === 0) await pause(0, signal);
        const next = await input.next();
        if (next.done) break;
        bytes = next.value;
      }
      eof = true;
    }

    // Closing sends end and drains final results. The producer owns this even
    // when the consumer is suspended at yield and the camera is cancelled.
    const fail = (error: unknown) => controller.abort(error);
    const sending = produce(first.value)
      .catch(fail)
      .finally(() => stream.close())
      .catch(fail);
    try {
      for (;;) {
        const result = await interruptible(stream.receive(), signal);
        signal.throwIfAborted();
        if (!result) {
          if (!eof) throw new SpanError("Stream ended before source EOF", "transport_error");
          if (Object.values(stream.droppedFrames).some((n) => n > 0))
            throw new SpanError("Image dropped", "frame_dropped");
          return;
        }
        if (result.client_seq !== undefined && result.client_seq >= sent)
          throw new SpanError("Unmatched image result", "fatal_protocol");
        yield result;
      }
    } finally {
      controller.abort();
      await sending;
    }
  } finally {
    await input.return(undefined);
  }
}

async function* forward(
  client: Span,
  packets: AsyncGenerator<Packet>,
  settings: CaptureSettings,
  gateway: Gateway,
) {
  try {
    const first = await packets.next();
    if (first.done) return;
    settings.signal.throwIfAborted();
    if (first.value.encoding === "jpeg") {
      async function* frames(initial: Packet) {
        yield initial.bytes;
        for await (const packet of packets) yield packet.bytes;
      }
      yield* sendFrames(client, frames(first.value), settings);
    } else yield* relay(client, gateway, settings, first.value, packets);
  } finally {
    settings.controller.abort();
    await packets.return(undefined);
  }
}

export async function* watchVideo(
  client: Span,
  source: WatchSource,
  options: WatchOptions,
  gateway: Gateway,
): AsyncGenerator<FrameResult> {
  const { fps = 5, res = 640, model = DEFAULT_MODEL, encodeLocally = false } = options;
  options.signal?.throwIfAborted();
  if (
    typeof encodeLocally !== "boolean" ||
    !Number.isInteger(fps) ||
    fps < 1 ||
    fps > 240 ||
    !Number.isInteger(res) ||
    res < 64 ||
    res > 8192
  )
    throw new SpanError("Invalid video capture settings", "invalid_config");
  const { questions } = prepareFilters({
    questions: resolveQuestions(options.questions),
    res,
    model,
  });
  const controller = new AbortController();
  const signal = options.signal
    ? AbortSignal.any([controller.signal, options.signal])
    : controller.signal;
  const settings = { signal, controller, questions, model, fps, res, encodeLocally };
  try {
    if (encodeLocally) {
      const { encode } = await import("#respan-capture");
      const fileClock = typeof source === "string" && !/^rtsps?:\/\//i.test(source);
      yield* sendFrames(client, encode(source, fps, res, signal), settings, fileClock);
      return;
    }
    if (typeof source === "string") {
      if (/^rtsps?:\/\//i.test(source)) {
        const { rtsp } = await import("#respan-capture");
        yield* forward(client, rtsp(source, signal), settings, gateway);
        return;
      }
      if (/^https?:\/\//i.test(source)) {
        const response = await sourceRequest(source, signal);
        const type = response.headers.get("Content-Type") ?? "";
        if (/^multipart\/x-mixed-replace/i.test(type))
          yield* sendFrames(client, mjpeg(response, type), settings);
        else if (/mpegurl/i.test(type) || /\.m3u8$/i.test(new URL(source).pathname))
          yield* forward(client, hls(source, response, signal), settings, gateway);
        else if (/^video\/mp2t/i.test(type) && !response.headers.has("content-length"))
          yield* forward(client, transportStream(response), settings, gateway);
        else if (/^image\/(?!gif)/i.test(type))
          yield* sendFrames(client, [await bounded(response, maxImage)], settings);
        else yield* upload(response, settings, gateway);
        return;
      }
      const { openFile } = await import("#respan-capture");
      source = await openFile(source);
    }
    if (source instanceof Blob) {
      const header = new Uint8Array(await source.slice(0, 12).arrayBuffer());
      const kind = (() => {
        try {
          return sniffImageType(header);
        } catch {
          return null;
        }
      })();
      if (!kind || kind === "image/gif") yield* upload(source, settings, gateway);
      else yield* sendFrames(client, [source], settings);
    } else if (source instanceof ArrayBuffer || ArrayBuffer.isView(source) || "close" in source) {
      yield* sendFrames(client, [source], settings);
    } else if (Symbol.asyncIterator in source) {
      yield* sendFrames(client, interruptibleFrames(source, signal), settings);
    } else if (Symbol.iterator in source) {
      yield* sendFrames(client, source, settings);
    } else {
      const { capture } = await import("#respan-capture");
      yield* sendFrames(client, capture(source, fps, res, signal), settings);
    }
  } catch (error) {
    options.signal?.throwIfAborted();
    throw error;
  } finally {
    controller.abort();
  }
}
