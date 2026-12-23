import { SpanError } from "../error.js";
import { bounded, chunks, maxSegment, MiB, pause, sourceRequest, type Packet } from "./input.js";

function unsupported(reason: string): never {
  throw new SpanError(reason, "unsupported_source");
}

function resolve(reference: string, base: string) {
  const url = new URL(reference, base);
  if (
    url.username ||
    url.password ||
    !/^https?:$/.test(url.protocol) ||
    (base.startsWith("https:") && url.protocol !== "https:")
  )
    unsupported("Unsafe HLS resource");
  return url.href;
}

function range(spec: string, start: number) {
  const m = /^(\d+)(?:@(\d+))?$/.exec(spec);
  if (!m) unsupported("Invalid HLS byte range");
  const offset = Number(m[2] ?? start),
    length = Number(m[1]);
  if (!Number.isSafeInteger(offset + length) || !length || length > maxSegment)
    unsupported("Invalid HLS byte range");
  return { header: "bytes=" + offset + "-" + (offset + length - 1), next: offset + length };
}

export async function* hls(
  url: string,
  response: Response,
  signal: AbortSignal,
): AsyncGenerator<Packet> {
  let next = -1,
    init = "",
    depth = 0;
  const segment = async (src: string, header?: string) => {
    const body = await bounded(await sourceRequest(src, signal, header), maxSegment);
    if (!body.size) unsupported("Empty HLS segment");
    return new Uint8Array(await body.arrayBuffer());
  };
  for (;;) {
    const lines = (await (await bounded(response, MiB)).text())
      .split(/\r?\n/)
      .map((x) => x.trim())
      .filter(Boolean);
    if (lines[0] !== "#EXTM3U") unsupported("Invalid HLS playlist");
    if (lines.some((l) => /^#EXT-X-(?:SESSION-)?KEY:/.test(l) && !l.includes("METHOD=NONE")))
      unsupported("Encrypted HLS is unsupported");
    const variant = lines.findIndex((l) => l.startsWith("#EXT-X-STREAM-INF:"));
    if (variant !== -1) {
      if (++depth > 4 || !lines[variant + 1]) unsupported("Invalid HLS master playlist");
      url = resolve(lines[variant + 1]!, url);
      response = await sourceRequest(url, signal);
      continue;
    }
    let seq = 0,
      delay = 2000,
      flags = 0,
      offset = 0;
    let map: { url: string; range?: string } | undefined, header: string | undefined;
    for (const line of lines) {
      if (line.startsWith("#EXT-X-MEDIA-SEQUENCE:")) {
        seq = Number(line.split(":")[1]);
        if (!Number.isSafeInteger(seq) || seq < 0) unsupported("Invalid HLS sequence");
      } else if (line.startsWith("#EXT-X-TARGETDURATION:")) {
        const seconds = Number(line.split(":")[1]);
        if (Number.isFinite(seconds)) delay = Math.max(500, Math.min(30000, seconds * 500));
      } else if (line === "#EXT-X-DISCONTINUITY") flags = 4;
      else if (line.startsWith("#EXT-X-MAP:")) {
        const uri = /URI="([^"]+)"/.exec(line)?.[1];
        if (!uri) unsupported("Missing HLS init URI");
        const spec = /BYTERANGE="([^"]+)"/.exec(line)?.[1];
        map = { url: resolve(uri, url), range: spec ? range(spec, 0).header : undefined };
      } else if (line.startsWith("#EXT-X-BYTERANGE:")) {
        const r = range(line.slice(line.indexOf(":") + 1), offset);
        header = r.header;
        offset = r.next;
      } else if (!line.startsWith("#")) {
        if (seq >= next) {
          if (next >= 0 && seq > next) flags |= 4;
          if (map && (JSON.stringify(map) !== init || flags)) {
            init = JSON.stringify(map);
            yield {
              encoding: "fmp4",
              bytes: await segment(map.url, map.range),
              pts: 0,
              flags: flags | 2,
            };
            flags = 0;
          }
          const bytes = await segment(resolve(line, url), header);
          if (!map && bytes[0] !== 0x47) unsupported("Expected MPEG-TS or fMP4 with EXT-X-MAP");
          yield { encoding: map ? "fmp4" : "mpegts", bytes, pts: 0, flags };
          next = seq + 1;
        }
        flags = 0;
        header = undefined;
        seq++;
      }
    }
    if (lines.includes("#EXT-X-ENDLIST")) return;
    await pause(delay, signal);
    response = await sourceRequest(url, signal);
  }
}

export async function* transportStream(response: Response): AsyncGenerator<Packet> {
  const packet = new Uint8Array(188 * 128);
  let offset = 0;
  for await (const chunk of chunks(response)) {
    for (let i = 0; i < chunk.length;) {
      const n = Math.min(packet.length - offset, chunk.length - i);
      packet.set(chunk.subarray(i, i + n), offset);
      offset += n;
      i += n;
      const end = offset - (offset % 188);
      if (end) {
        for (let p = 0; p < end; p += 188)
          if (packet[p] !== 0x47) unsupported("Invalid MPEG-TS sync byte");
        yield { encoding: "mpegts", bytes: packet.slice(0, end), pts: 0, flags: 0 };
        packet.copyWithin(0, end);
        offset -= end;
      }
    }
  }
  if (offset) unsupported("Truncated MPEG-TS packet");
}
