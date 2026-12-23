import { WebCodecsVp9Encoder } from "./webcodecs.js";
import { imageBytes } from "./image.js";
import { pause } from "./internal/input.js";
import { SpanError } from "./error.js";

export function openFile(): Promise<Blob> {
  throw new SpanError("Pass a File or Blob in the browser", "invalid_config");
}

export function rtsp(): never {
  throw new SpanError("RTSP requires Node", "unsupported_runtime");
}

async function* sample(
  input: unknown,
  fps: number,
  res: number,
  signal?: AbortSignal,
): AsyncGenerator<HTMLCanvasElement | OffscreenCanvas> {
  if (typeof OffscreenCanvas !== "undefined" && input instanceof OffscreenCanvas) {
    for (;;) {
      signal?.throwIfAborted();
      yield input;
      await pause(1000 / fps, signal);
    }
  }
  if (typeof document === "undefined")
    throw new SpanError("Expected a browser video or canvas", "unsupported_runtime");
  const camera = typeof MediaStream !== "undefined" && input instanceof MediaStream ? input : null;
  const active = () => !camera || camera.getVideoTracks().some((t) => t.readyState === "live");
  const owned = camera && document.createElement("video");
  const source = owned ?? input;
  if (!(source instanceof HTMLVideoElement || source instanceof HTMLCanvasElement))
    throw new SpanError("Pass a MediaStream, playing video or canvas", "invalid_config");

  try {
    if (owned && camera) {
      if (!active()) throw new SpanError("No active video track", "invalid_config");
      owned.srcObject = camera;
      owned.muted = true;
      owned.playsInline = true;
      signal?.throwIfAborted();
      const stop = () => owned.pause();
      signal?.addEventListener("abort", stop, { once: true });
      let timedOut = false;
      const timer = setTimeout(() => {
        timedOut = true;
        stop();
      }, 20_000);
      try {
        await owned.play();
      } catch (error) {
        signal?.throwIfAborted();
        if (timedOut) throw new SpanError("Camera startup timed out", "capture_failed");
        throw error;
      } finally {
        clearTimeout(timer);
        signal?.removeEventListener("abort", stop);
      }
    }
    const video = source instanceof HTMLVideoElement ? source : null;
    const width = video ? video.videoWidth : source.width;
    const height = video ? video.videoHeight : source.height;
    if (!width || !height) throw new SpanError("Video source is not ready", "invalid_config");
    const scale = Math.min(1, res / Math.max(width, height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(2, Math.round((width * scale) / 2) * 2);
    canvas.height = Math.max(2, Math.round((height * scale) / 2) * 2);
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new SpanError("Canvas unavailable", "unsupported_runtime");
    let next = performance.now();
    let stalledAt: number | undefined;
    while (!video?.ended && active()) {
      await pause(Math.max(0, next - performance.now()), signal);
      if (video?.ended || !active()) break;
      if (video?.error) throw new SpanError("Video playback failed", "capture_failed");
      const now = performance.now();
      next = now + 1000 / fps;
      if (video && (video.paused || video.readyState < 2)) {
        stalledAt ??= now;
        if (now - stalledAt >= 20_000)
          throw new SpanError("Video playback stalled", "capture_failed");
        continue;
      }
      stalledAt = undefined;
      ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
      yield canvas;
    }
  } finally {
    if (owned) {
      owned.pause();
      owned.srcObject = null;
    }
  }
}

export async function* capture(input: unknown, fps: number, res: number, signal: AbortSignal) {
  for await (const canvas of sample(input, fps, res, signal)) yield await imageBytes(canvas);
}

export async function* encode(input: unknown, fps: number, res: number, signal: AbortSignal) {
  if (typeof VideoFrame === "undefined")
    throw new SpanError("Local encoding requires WebCodecs", "unsupported_runtime");
  let encoder: WebCodecsVp9Encoder | undefined;
  const output: Uint8Array[] = [];
  try {
    for await (const canvas of sample(input, fps, res, signal)) {
      encoder ??= new WebCodecsVp9Encoder({
        width: canvas.width,
        height: canvas.height,
        fps,
        onChunk: (chunk) => output.push(chunk),
      });
      const frame = new VideoFrame(canvas, { timestamp: Math.round(performance.now() * 1000) });
      try {
        encoder.encode(frame);
      } finally {
        frame.close();
      }
      await encoder.flush();
      if (output.length !== 1) throw new SpanError("Expected one VP9 frame", "encode_failed");
      yield output.pop()!;
    }
  } finally {
    encoder?.close();
  }
}
