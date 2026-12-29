import { cameraURL } from "./rtsp.mjs";
// Deterministic transport fixtures. Payloads exercise framing, not media decoding.
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";

const jobs = new Map();
export function resetVideos() {
  jobs.clear();
}
const jpeg = Buffer.from("ffd8ffe000044f57ffd9", "hex");

export function imageBytes(b) {
  return (
    (b[0] === 255 && b[1] === 216) ||
    (b[0] === 0x89 && b[1] === 0x50) ||
    /^(GIF8|RIFF|BM|II|MM)/.test(b.toString("ascii", 0, 4)) ||
    b.toString("ascii", 4, 8) === "ftyp"
  );
}

export function source(url, req, res) {
  if (req.headers.authorization?.startsWith("Bearer ")) {
    res.writeHead(403).end("gateway token leaked to source");
    return;
  }
  const send = (type, body) => {
    res.setHeader("Content-Type", type);
    res.end(body);
  };
  const name = url.pathname.split("/").pop();
  if (name === "rtsp") return send("text/plain", cameraURL());
  if (name === "live.ts" || name === "stalled.ts") {
    res.setHeader("Content-Type", "video/mp2t");
    const packet = Buffer.alloc(188, 0);
    packet[0] = 0x47;
    if (name === "stalled.ts") {
      // Cancellation can interrupt a transport packet mid-read.
      res.write(Buffer.concat([...Array(64).fill(packet), packet.subarray(0, 17)]));
      const timer = setTimeout(() => res.end(), 10000);
      res.once("close", () => clearTimeout(timer));
      return;
    }
    for (let i = 0; i < 128; i++) res.write(packet);
    return res.end();
  }
  if (name === "clip.mp4")
    return send(
      "video/mp4",
      readFileSync(new URL("./test.mp4", import.meta.url)),
    );
  if (name === "photo.jpg") return send("image/jpeg", jpeg);
  if (name === "camera.mjpg" || name === "thumbnail.mjpg") {
    const frame = name === "thumbnail.mjpg"
      ? Buffer.concat([Buffer.from("ffd8ffe1000c", "hex"), jpeg, jpeg.subarray(2)])
      : jpeg;
    res.setHeader("Content-Type", "multipart/x-mixed-replace; boundary=frame");
    for (let i = 0; i < 2; i++) {
      res.write(
        "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
          frame.length +
          "\r\n\r\n",
      );
      res.write(frame);
      res.write("\r\n");
    }
    return res.end("--frame--\r\n");
  }
  if (name === "master.m3u8")
    return send(
      "application/vnd.apple.mpegurl",
      "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=2200000\nlive.m3u8\n",
    );
  if (name === "live.m3u8" || name === "init.m3u8") {
    const init = name === "init.m3u8";
    const extension = init ? "m4s" : "ts";
    return send(
      "application/vnd.apple.mpegurl",
      [
        "#EXTM3U",
        "#EXT-X-VERSION:7",
        "#EXT-X-TARGETDURATION:1",
        "#EXT-X-MEDIA-SEQUENCE:1",
        ...(init ? ['#EXT-X-MAP:URI="init.mp4"'] : []),
        "#EXTINF:1,",
        "1." + extension,
        "#EXTINF:1,",
        "2." + extension,
        "#EXT-X-ENDLIST",
        "",
      ].join("\n"),
    );
  }
  if (name?.endsWith(".ts"))
    return send(
      "video/mp2t",
      Buffer.concat([Buffer.from([0x47]), Buffer.alloc(187, Number(name[0]))]),
    );
  if (name === "init.mp4" || name?.endsWith(".m4s"))
    return send(
      "video/mp4",
      Buffer.from(
        "\x00\x00\x00\x0c" + (name === "init.mp4" ? "ftyp" : "moof") + "test",
      ),
    );
  res.writeHead(404).end();
}

export async function video(url, req, res, answers) {
  const json = (status, data) => {
    res.writeHead(status, { "Content-Type": "application/json" });
    res.end(JSON.stringify(data));
  };
  const bad = () =>
    json(400, { error: "bad_request", message: "invalid video request" });
  const { pathname, searchParams: q } = url;
  // `mock:dropped` and `mock:large-dropped` drop frame 2: one numbered drop in its place.
  const next = (seq, questions, dropped) =>
    dropped && seq === 2
      ? { type: "dropped", seq, count: 1, reason: "overloaded", video_ms: seq * 200 }
      : {
          type: "result",
          seq,
          video_ms: seq * 200,
          latency_ms: 3.5,
          answers: answers(questions, seq, "normal"),
        };
  if (pathname === "/v1/streams/videos" || pathname === "/v1/streams/videos/uploads") {
    let questions;
    try {
      questions = JSON.parse(q.get("questions"));
    } catch {
      return bad();
    }
    if (
      req.method !== "POST" ||
      !q.get("model") ||
      !(Number(q.get("res")) > 0) ||
      !Array.isArray(questions) ||
      !questions.length
    )
      return bad();
    if (pathname.endsWith("/uploads")) {
      const id = randomUUID();
      jobs.set(id, {
        questions,
        dropped: q.get("model") === "mock:large-dropped",
        authorization: req.headers.authorization,
        parts: new Set(),
      });
      return json(201, {
        id,
        status: "uploading",
        min_part_bytes: 5242880,
        max_parts: 10000,
      });
    }
    let size = 0;
    for await (const chunk of req) size += chunk.length;
    if (!size || size !== Number(req.headers["content-length"])) return bad();
    const mode = q.get("model");
    if (mode === "mock:large" || mode === "mock:large-dropped")
      return json(413, { error: "too_large" });
    res.writeHead(200, { "Content-Type": "application/x-ndjson" });
    const line = (msg) => res.write(JSON.stringify(msg) + "\n");
    line({ type: "stream", id: "str_upload" });
    if (mode === "mock:bad-drop") line(next(2, questions, true));
    line({ type: "ack", seq: 0, next: 0 });
    for (let i = 0; i < 5; i++) {
      const row = JSON.stringify(next(i, questions, mode === "mock:dropped"));
      res.write(row.slice(0, 10));
      res.write(row.slice(10) + "\n");
    }
    if (mode === "mock:error")
      line({ type: "error", message: "upload failed" });
    else if (mode !== "mock:truncated")
      line({ type: "ended", reason: "client_end", duration_s: 1 });
    return res.end();
  }
  const m = /^\/v1\/streams\/videos\/(uploads\/)?([a-f0-9-]+)(.*)$/.exec(pathname);
  const job = m && jobs.get(m[2]);
  if (!job || job.authorization !== req.headers.authorization)
    return json(404, { error: "not_found" });
  const [, upload, id, suffix] = m;
  if (upload && req.method === "PUT" && /^\/parts\/\d+$/.test(suffix)) {
    const part = Number(suffix.split("/").pop());
    let size = 0;
    for await (const chunk of req) size += chunk.length;
    if (!part || !size || size !== Number(req.headers["content-length"]))
      return bad();
    job.parts.add(part);
    return json(200, { part, etag: "test-" + part });
  }
  if (
    upload &&
    suffix === ":complete" &&
    req.method === "POST" &&
    job.parts.has(1)
  ) {
    job.complete = true;
    return json(202, { id, status: "processing", stream_id: "str_job" });
  }
  if (upload || req.method !== "GET" || !job.complete) return bad();
  if (!suffix)
    return json(200, {
      id,
      status: "done",
      stream_id: "str_job",
      results: 5,
      video_ms_done: 800,
      error: null,
    });
  if (suffix !== "/results") return bad();
  const after = Number(q.get("after") || 0);
  const data = [];
  for (let i = after; i < 5 && data.length < 2; ++i)
    data.push(next(i, job.questions, job.dropped));
  return json(200, {
    data,
    has_more: after + data.length < 5,
    next_after: after + data.length,
  });
}

export function relayPacket(packet, encoding, rec, answers, send, reject) {
  const index = rec.inputNext ?? 0;
  if (
    packet.length <= 17 ||
    packet.length > 16777233 ||
    packet.readBigUInt64BE(0) !== BigInt(index) ||
    packet[16] > 7
  )
    return reject();
  const b = packet.subarray(17);
  const init = (packet[16] & 2) !== 0;
  if (encoding === "mpegts" && b[0] !== 0x47) return reject();
  if (encoding === "fmp4" && (index === 0) !== init) return reject();
  if (
    /^h26[45]$/.test(encoding) &&
    !(b[0] === 0 && b[1] === 0 && (b[2] === 1 || (b[2] === 0 && b[3] === 1)))
  )
    return reject();
  rec.inputNext = index + 1;
  if (!init) {
    const seq = rec.receivedSeqs.length;
    rec.receivedSeqs.push(seq);
    const result = {
      type: "result",
      seq,
      video_ms: seq * 200,
      answers: answers(rec.questions, seq, "normal"),
      latency_ms: 2,
    };
    if (rec.model === "mock:drop-first" && seq === 0)
      send({ type: "dropped", seq, count: 1, reason: "overloaded" });
    else if (rec.model === "mock:delayed") setTimeout(() => send(result), 30);
    else send(result);
  }
  // The two-segment test must send both units before receiving any credit.
  if (rec.model !== "mock:window" || rec.inputNext % 2 === 0)
    send({ type: "input_ack", next: rec.inputNext });
}
