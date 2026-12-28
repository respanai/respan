import { spawn } from "node:child_process";
import { Buffer } from "node:buffer";
import { createRequire } from "node:module";
import type { Readable } from "node:stream";
import { MAX_VP9_FRAME_BYTES, parseVp9Header } from "../vp9.js";
import { maxSegment, type Packet } from "./input.js";
import { SpanError } from "../error.js";

export function mediaWorker(): string {
  const override = process.env.RESPAN_MEDIA_BIN || process.env.OPENWATCH_MEDIA_BIN;
  if (override) return override;
  try {
    // Both the original combined package and the per-platform loader expose this path.
    const media = createRequire(import.meta.url)("openwatch-media") as { executable: string };
    return media.executable;
  } catch {
    return "openwatch-gst-vp9";
  }
}

async function* readIvf(stdout: Readable, copy: boolean) {
  const it = stdout[Symbol.asyncIterator]() as AsyncIterator<Buffer>;
  let tail: Uint8Array = new Uint8Array();
  async function read(size: number): Promise<Buffer> {
    const data = Buffer.allocUnsafe(size);
    let pos = 0;
    while (pos < size) {
      if (!tail.length) {
        const timeout = setTimeout(() => stdout.destroy(new Error("IVF read timed out")), 20_000);
        const chunk = await it.next().finally(() => clearTimeout(timeout));
        if (chunk.done) {
          if (pos === 0) return Buffer.alloc(0);
          throw new Error("Truncated IVF packet");
        }
        tail = chunk.value;
      }
      const n = Math.min(tail.length, size - pos);
      data.set(tail.subarray(0, n), pos);
      pos += n;
      tail = tail.subarray(n);
    }
    return data;
  }
  const header = await read(32);
  if (!header.subarray(0, 8).equals(Buffer.from("DKIF\0\0 \0")))
    throw new Error("Invalid IVF header");
  const codec = header.toString("ascii", 8, 12);
  const encoding =
    codec === "H264"
      ? "h264"
      : codec === "H265"
        ? "h265"
        : codec === "MJPG"
          ? "jpeg"
          : codec === "VP90"
            ? "vp9"
            : null;
  if (!encoding || (copy ? encoding === "vp9" : encoding !== "vp9"))
    throw new Error("Unexpected media worker codec");
  const limit = copy ? maxSegment : MAX_VP9_FRAME_BYTES;
  let first = true;
  for (;;) {
    const packet = await read(12);
    if (!packet.length && !first) return;
    if (!packet.length) throw new Error("Empty media stream");
    const size = packet.readUInt32LE(0);
    if (!size || size > limit) throw new Error("Invalid IVF frame size");
    const frame = await read(size);
    if (frame.length !== size) throw new Error("Truncated IVF packet");
    if (!copy && first && !parseVp9Header(frame).isKeyframe)
      throw new Error("Expected initial VP9 keyframe");
    const pts = copy ? Number(packet.readBigUInt64LE(4)) : 0;
    if (!Number.isSafeInteger(pts)) throw new Error("Invalid media timestamp");
    yield { bytes: frame, encoding, pts, flags: first ? 1 : 0 } as const;
    first = false;
  }
}

export async function* worker(bin: string, args: string[], copy: boolean, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const child = spawn(bin, args, { stdio: ["ignore", "pipe", "ignore"] });
  const stop = () => {
    child.kill("SIGKILL");
  };
  signal?.addEventListener("abort", stop, { once: true });
  const closed = new Promise<number | null>((resolve) => {
    child.once("error", () => resolve(null));
    child.once("close", resolve);
  });
  try {
    for await (const frame of readIvf(child.stdout, copy)) {
      signal?.throwIfAborted();
      yield frame;
    }
    if ((await closed) !== 0) throw new Error("Worker exited unsuccessfully");
  } finally {
    signal?.removeEventListener("abort", stop);
    stop();
    child.stdout.destroy();
    await closed;
  }
}

export async function* rtsp(source: string, signal: AbortSignal): AsyncGenerator<Packet> {
  try {
    for await (const frame of worker(mediaWorker(), ["copy", "0", "0", source], true, signal)) {
      if (frame.encoding === "vp9") throw new Error("Unexpected VP9 worker");
      yield { ...frame, encoding: frame.encoding };
    }
  } catch {
    signal.throwIfAborted();
    // Child-process errors can carry the signed URL in spawnargs.
    throw new SpanError(
      "RTSP capture failed. Check camera access and install a copy-capable openwatch-media worker.",
      "capture_failed",
    );
  }
}
