import { SpanError } from "../error.js";

export const MiB = 1024 * 1024;
export const maxImage = 4 * MiB;
export const maxSegment = 16 * MiB;
export type Encoding = "h264" | "h265" | "mpegts" | "fmp4" | "jpeg";
export type Packet = { encoding: Encoding; bytes: Uint8Array; pts: number; flags: number };

export function pause(ms: number, signal?: AbortSignal) {
  signal?.throwIfAborted();
  return new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", abort);
      resolve();
    }, ms);
    const abort = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    signal?.addEventListener("abort", abort, { once: true });
  });
}

export async function sourceRequest(url: string, signal: AbortSignal, range?: string) {
  if (!/^https?:\/\//i.test(url))
    throw new SpanError("Expected HTTP(S) URL", "invalid_config");
  try {
    const response = await fetch(url, {
      redirect: "error",
      credentials: "omit",
      referrerPolicy: "no-referrer",
      signal,
      headers: range ? { Range: range } : {},
    });
    if (response.ok && response.body && (!range || response.status === 206)) return response;
    await response.body?.cancel();
  } catch {
    signal.throwIfAborted();
  }
  throw new SpanError("Could not read media source", "capture_failed");
}

export async function* chunks(response: Response) {
  const reader = response.body!.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      if (value.length) yield value;
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export async function bounded(response: Response, limit: number) {
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let size = 0;
  for await (const chunk of chunks(response)) {
    if ((size += chunk.length) > limit)
      throw new SpanError("Media exceeds size limit", "capture_failed");
    parts.push(chunk);
  }
  return new Blob(parts);
}

// Parse multipart parts by MIME boundaries. Searching JPEG EOI alone truncates
// images containing embedded EXIF thumbnails. Bound both headers and frames.
export async function* mjpeg(response: Response, contentType: string) {
  const match = /boundary\s*=\s*(?:"([^"]+)"|([^;\s]+))/i.exec(contentType);
  const token = match?.[1] ?? match?.[2];
  if (!token || token.length > 200)
    throw new SpanError("Missing multipart boundary", "capture_failed");
  const mark = "--" + token;
  const decode = new TextDecoder("latin1");
  let data = new Uint8Array(8192),
    size = 0,
    start = -1,
    scan = 0;
  for await (const chunk of chunks(response)) {
    for (let i = 0; i < chunk.length; i++) {
      if (size === data.length) {
        if (size >= maxImage + 16384)
          throw new SpanError("MJPEG frame too large", "capture_failed");
        const next = new Uint8Array(Math.min(maxImage + 16384, 2 * size));
        next.set(data);
        data = next;
      }
      data[size++] = chunk[i]!;
      if (chunk[i] !== 10) continue;
      if (size - scan <= mark.length + 4) {
        const line = decode.decode(data.subarray(scan, size)).trimEnd();
        if (line === mark || line === mark + "--") {
          if (start >= 0) {
            const end = scan - (data[scan - 2] === 13 ? 2 : 1);
            if (end <= start || end - start > maxImage)
              throw new SpanError("Invalid MJPEG frame", "capture_failed");
            yield data.slice(start, end);
          }
          if (line === mark + "--") return;
          start = -2;
          size = 0;
        } else if (start === -2 && line === "") start = size;
      }
      scan = size;
      if (start < 0 && size > 8192)
        throw new SpanError("Invalid multipart headers", "capture_failed");
    }
  }
  if (start >= 0 || start === -1)
    throw new SpanError("Truncated multipart response", "capture_failed");
}

// Stream creation can finish after cancellation. Close that stream exactly once
// without making the caller keep its camera open through the HTTP retries.
export async function interruptible<T>(
  opening: Promise<T>,
  signal: AbortSignal,
  release?: (value: T) => Promise<void>,
): Promise<T> {
  let abort: () => void;
  const stopped = new Promise<never>((_, reject) => {
    abort = () => reject(signal.reason);
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) abort();
  });
  try {
    return await Promise.race([opening, stopped]);
  } catch (error) {
    if (signal.aborted && release) void opening.then(release).catch(() => {});
    throw error;
  } finally {
    signal.removeEventListener("abort", abort!);
  }
}
