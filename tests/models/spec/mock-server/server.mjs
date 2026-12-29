#!/usr/bin/env node
/**
 * Shared out-of-process Span-03 v2 scenario mock server for all six Span SDKs
 * (Python, TypeScript, Go, Java, Rust, C++).
 *
 * Zero external dependencies — requires only Node.js 20+.
 *
 * Usage:
 *   node spec/mock-server/server.mjs --port 0
 *   # Prints: READY {"url":"http://127.0.0.1:<port>","ws_base":"ws://127.0.0.1:<port>","port":<port>}
 *
 * Scenarios (selected via StreamConfig.metadata.scenario):
 *   - "normal" (default): Validates VP9 keyframe-first & monotonic seqs, answers every frame, advances server ack, handles end cleanly.
 *   - "send_image": Accepts raw JPEG/PNG binary payloads (simulating span-ingress) and answers every frame.
 *   - "image_drop_once": Drops after the first raw image, deferring its result until reattach.
 *   - "image_lost_in_transit": Answers image 0, then drops on receiving image 1 and discards what follows it.
 *     The reattach must name image_base=1 and resend images 1.. in order.
 *   Image scenarios number each input image_base + its index on the socket, skip the ones already
 *   received (as span-ingress does), and put client_seq on every image result.
 *   - "drop_1011_once": Drops the first WebSocket with close code 1011 after 2 frames, honours ?ack= on reattach, then answers all remaining frames.
 *   - "replay_duplicate_result": Drops first WS with 1011 after 2 frames, then intentionally re-sends result seq=0 on reattach to test client deduplication.
 *   - "ack_then_drop_loop": Sends initial ack on every attach, then closes 1011 immediately to test hold-deadline termination.
 *   - "fatal_on_connect_4001": Accepts WS upgrade, then immediately closes 4001 without sending initial ack.
 *   - "permanent_4001_on_reconnect": Drops first WS with 1011 after 1 frame, then closes reconnect with 4001 (bad token).
 *   - "clean_close_1000": Sends `ended` + close 1000 after 2 frames (verifies clients transition to closed and reject subsequent sends).
 *   - "bad_answer": Sends malformed answer values (stringified count, non-boolean yes_no, string confidence) to test strict answer validation.
 *   - "wrong_answer_kind": Replies to a yes_no question with a valid count.
 *   - "drop_every_replay": Closes every replay with a retryable error until the hold expires.
 *   - "retry_during_replay": Breaks the first replay on a retryable close, then accepts the next one.
 *   - "ambiguous_answer": Wraps two answer kinds in a single value.
 *   - "malformed_message": Sends a malformed server JSON frame (`{"type":"result","seq":0,"answers":[{"question":"q","value":null}]}`) to test message validation.
 *   - "cold_start_429": Returns HTTP 429 on first POST /v1/streams for a given cold_start_key, succeeds on second.
 *   - "one_time_token": Drops first WS with 1011 after 1 frame to force reconnect, then rejects reused token on second attach with 4001.
 *   - "ack_window_warning": Sends `{"type":"warning","reason":"ack_window_full",...}` after the first result, then continues as "normal".
 *   - "ack_burst": Coalesces 100 result messages to exercise ACK batching.
 *   - "close_4408": Closes 4408 (no ack for 60 s) after 2 frames; clients must fail without reconnecting.
 *   - "unknown_close_once": Drops the first WebSocket with an unknown close code (4777) after 2 frames; clients must reattach.
 *
 * `/_inspect` also reports `client_messages` (every client text message, in order) and
 * `attach_acks` (the `?ack=` of every attach).
 *
 * Endpoints:
 *   GET  /healthz
 *   POST /_reset
 *   GET  /_inspect/{stream_id}
 */

import { imageBytes, relayPacket, resetVideos, source, video } from "./watch.mjs";
import crypto from "node:crypto";
import http from "node:http";

const WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

function parseArgs(argv) {
  let port = 0;
  let host = "127.0.0.1";
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === "--port" && argv[i + 1]) {
      port = Number.parseInt(argv[i + 1], 10);
      i += 1;
    } else if (argv[i] === "--host" && argv[i + 1]) {
      host = argv[i + 1];
      i += 1;
    }
  }
  return { host, port };
}

function encodeWsFrame(opcode, payloadBuf) {
  const payload = Buffer.isBuffer(payloadBuf) ? payloadBuf : Buffer.from(payloadBuf);
  const len = payload.length;
  let header;
  if (len < 126) {
    header = Buffer.alloc(2);
    header[0] = 0x80 | (opcode & 0x0f);
    header[1] = len;
  } else if (len < 65536) {
    header = Buffer.alloc(4);
    header[0] = 0x80 | (opcode & 0x0f);
    header[1] = 126;
    header.writeUInt16BE(len, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = 0x80 | (opcode & 0x0f);
    header[1] = 127;
    header.writeBigUInt64BE(BigInt(len), 2);
  }
  return Buffer.concat([header, payload]);
}

function safeWrite(socket, conn, buf) {
  if (conn.closed || socket.destroyed || socket.writableEnded || !socket.writable) return false;
  try {
    socket.write(buf);
    return true;
  } catch {
    conn.closed = true;
    return false;
  }
}

function sendWsText(socket, conn, obj) {
  return safeWrite(socket, conn, encodeWsFrame(0x1, Buffer.from(JSON.stringify(obj), "utf8")));
}

function sendWsPong(socket, conn, payload) {
  return safeWrite(socket, conn, encodeWsFrame(0xa, payload));
}

function sendWsClose(socket, conn, code = 1000, reason = "") {
  if (conn.closed) return;
  conn.closed = true;
  if (socket.destroyed || socket.writableEnded || !socket.writable) return;
  const reasonBuf = Buffer.from(reason, "utf8");
  const payload = Buffer.alloc(2 + reasonBuf.length);
  payload.writeUInt16BE(code, 0);
  reasonBuf.copy(payload, 2);
  try {
    socket.write(encodeWsFrame(0x8, payload));
    socket.end();
  } catch {
    try {
      socket.destroy();
    } catch {
      // ignore
    }
  }
}

function parseWsFrames(state, chunk, isClosed, onFrame) {
  state.buf = Buffer.concat([state.buf, chunk]);
  while (!isClosed() && state.buf.length >= 2) {
    const b0 = state.buf[0];
    const b1 = state.buf[1];
    const fin = (b0 & 0x80) !== 0;
    const opcode = b0 & 0x0f;
    const masked = (b1 & 0x80) !== 0;
    let payloadLen = b1 & 0x7f;
    let offset = 2;
    if (payloadLen === 126) {
      if (state.buf.length < 4) return;
      payloadLen = state.buf.readUInt16BE(2);
      offset = 4;
    } else if (payloadLen === 127) {
      if (state.buf.length < 10) return;
      payloadLen = Number(state.buf.readBigUInt64BE(2));
      offset = 10;
    }
    const maskLen = masked ? 4 : 0;
    if (state.buf.length < offset + maskLen + payloadLen) return;
    let payload = state.buf.subarray(offset + maskLen, offset + maskLen + payloadLen);
    if (masked) {
      const mask = state.buf.subarray(offset, offset + 4);
      const unmasked = Buffer.allocUnsafe(payloadLen);
      for (let i = 0; i < payloadLen; i += 1) {
        unmasked[i] = payload[i] ^ mask[i & 3];
      }
      payload = unmasked;
    }
    state.buf = state.buf.subarray(offset + maskLen + payloadLen);

    if (opcode === 0x0) {
      state.fragChunks.push(payload);
      if (fin) {
        const full = Buffer.concat(state.fragChunks);
        const op = state.fragOp;
        state.fragChunks = [];
        state.fragOp = null;
        onFrame(op, full);
      }
    } else if (!fin && (opcode === 0x1 || opcode === 0x2)) {
      state.fragOp = opcode;
      state.fragChunks = [payload];
    } else {
      onFrame(opcode, payload);
    }
  }
}

/** Minimal VP9 uncompressed header check (frame_marker, profile, keyframe sync code). */
function inspectVp9(buf) {
  if (!buf || buf.length < 1) return { ok: false, isKeyframe: false };
  const b0 = buf[0];
  const frameMarker = (b0 >> 6) & 0x03;
  if (frameMarker !== 2) return { ok: false, isKeyframe: false };
  const profileLow = (b0 >> 5) & 0x01;
  const profileHigh = (b0 >> 4) & 0x01;
  const profile = (profileHigh << 1) | profileLow;
  let bitPos = 4;
  if (profile === 3) {
    const reserved = (b0 >> 3) & 0x01;
    if (reserved !== 0) return { ok: false, isKeyframe: false };
    bitPos = 5;
  }
  const readBit = (pos) => {
    const byteIdx = pos >> 3;
    if (byteIdx >= buf.length) return -1;
    return (buf[byteIdx] >> (7 - (pos & 7))) & 0x01;
  };
  const showExisting = readBit(bitPos);
  if (showExisting < 0) return { ok: false, isKeyframe: false };
  if (showExisting === 1) {
    return { ok: true, isKeyframe: false };
  }
  const frameType = readBit(bitPos + 1);
  if (frameType < 0) return { ok: false, isKeyframe: false };
  const isKeyframe = frameType === 0;
  if (isKeyframe) {
    // Profile 3 adds one reserved bit before show_existing_frame.
    const syncStart = bitPos + 4;
    if (buf.length * 8 < syncStart + 24 + 1) return { ok: false, isKeyframe: false };
    let sync = 0;
    for (let i = 0; i < 24; ++i) sync = (sync << 1) | readBit(syncStart + i);
    if (sync !== 0x498342) return { ok: false, isKeyframe: false };
  }
  return { ok: true, isKeyframe };
}

function buildAnswers(questions, seq, scenario) {
  return (questions || []).map((q) => {
    const kind = q.type;
    if (kind === "yes_no") {
      if (scenario === "ambiguous_answer" && seq === 0) {
        return { question: q.id, value: { yes_no: true, count: 3 }, confidence: 0.95, heatmap: null };
      }
      if (scenario === "missing_confidence") {
        return { question: q.id, value: { yes_no: false } };
      }
      if (scenario === "wrong_answer_kind" && seq === 0) {
        return { question: q.id, value: { count: 3 }, confidence: 0.95, heatmap: null };
      }
      if (scenario === "bad_answer" && seq === 0) {
        return { question: q.id, value: { yes_no: "not_a_bool" }, confidence: "high", heatmap: null };
      }
      return { question: q.id, value: { yes_no: seq >= 1 }, confidence: 0.95, heatmap: null };
    }
    if (kind === "count") {
      const countVal = scenario === "bad_answer" && seq === 0 ? "3" : Number(seq + 1);
      const confVal = scenario === "bad_answer" && seq === 0 ? "0.9" : 0.9;
      return { question: q.id, value: { count: countVal }, confidence: confVal, heatmap: null };
    }
    if (kind === "moment") {
      // A valid event before a malformed answer must not escape a rejected frame.
      const fired = seq === 1 || (seq === 0 && ["wrong_answer_kind", "ambiguous_answer"].includes(scenario));
      return { question: q.id, value: { moment: fired }, confidence: 0.92, heatmap: null };
    }
    if (kind && typeof kind === "object" && Array.isArray(kind.choice)) {
      const idx = seq % kind.choice.length;
      return { question: q.id, value: { choice: kind.choice[idx] }, confidence: 0.9, heatmap: null };
    }
    if (kind && typeof kind === "object" && kind.points) {
      return {
        question: q.id,
        value: { points: [{ x: 0.5, y: 0.5, score: 0.9 }] },
        confidence: 0.9,
        heatmap: null,
      };
    }
    if (kind && typeof kind === "object" && kind.boxes) {
      if (scenario === "two_boxes") {
        return {
          question: q.id,
          value: { boxes: [
            { x0: 0, y0: 0, x1: 0.5, y1: 0.5, score: 0.9 },
            { x0: 0.5, y0: 0.5, x1: 1, y1: 1, score: 0.8 },
          ] },
          confidence: 0.9,
          heatmap: null,
        };
      }
      return {
        question: q.id,
        value: { boxes: [{ x0: 0.1, y0: 0.1, x1: 0.6, y1: 0.6, score: 0.9 }] },
        confidence: 0.9,
        heatmap: null,
      };
    }
    return { question: q.id, value: { yes_no: true }, confidence: 0.9, heatmap: null };
  });
}

const malformedStatus = new Map([
  ["bad_null", "null"],
  ["bad_array", '["str_mock","open"]'],
  ["bad_string", '"marker-private"'],
  ["bad_json", '{"token":"marker-private'],
]);
const streams = new Map();
let nextId = 1;
const coldStartSeen = new Set();

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let settled = false;
    const done = (fn, val) => {
      if (settled) return;
      settled = true;
      fn(val);
    };
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => done(resolve, Buffer.concat(chunks).toString("utf8")));
    req.on("aborted", () => done(reject, new Error("request aborted")));
    req.on("close", () => {
      if (!req.complete) {
        done(reject, new Error("request closed before completion"));
      }
    });
    req.on("error", (err) => done(reject, err));
  });
}

function hasBearerAuth(req) {
  const auth = req.headers.authorization || "";
  return typeof auth === "string" && auth.startsWith("Bearer ") && auth.slice(7).trim().length > 0;
}

const { host, port } = parseArgs(process.argv.slice(2));
let boundPort = port;

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || "/", `http://${host}:${boundPort}`);
  const pathname = url.pathname;

  if (req.method === "GET" && pathname === "/healthz") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ ok: true, service: "respan-spec-mock-server" }));
    return;
  }

  if (req.method === "POST" && pathname === "/_reset") {
    resetVideos();
    streams.clear();
    coldStartSeen.clear();
    res.writeHead(204);
    res.end();
    return;
  }

  if (pathname.startsWith("/source/")) return source(url, req, res);
  if (pathname === "/v1/streams/videos" || pathname.startsWith("/v1/streams/videos/")) {
    if (!hasBearerAuth(req)) return res.writeHead(401).end();
    try { return await video(url, req, res, buildAnswers); }
    catch { res.destroy(); return; }
  }
  const inspectMatch = pathname.match(/^\/_inspect\/([^/]+)$/);
  if (req.method === "GET" && inspectMatch) {
    const rec = streams.get(inspectMatch[1]);
    if (!rec) {
      res.writeHead(404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "not_found" }));
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        id: rec.id,
        scenario: rec.scenario,
        attach_count: rec.attachCount,
        server_ack: rec.serverAck,
        client_ack: rec.clientAck,
        received_seqs: rec.receivedSeqs,
        duplicate_seqs: rec.duplicateSeqs,
        post_reconnect_duplicate_seqs: rec.postReconnectDuplicateSeqs,
        out_of_order_seqs: rec.outOfOrderSeqs,
        vp9_errors: rec.vp9Errors,
        image_count: rec.imageCount,
        client_messages: rec.clientMessages,
        attach_acks: rec.attachAcks,
        deleted: rec.deleted,
        delete_attempts: rec.deleteAttempts,
        status: rec.status,
      }),
    );
    return;
  }

  // Enforce Bearer auth on all /v1/streams endpoints.
  if (pathname.startsWith("/v1/streams") && !hasBearerAuth(req)) {
    res.writeHead(401, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "unauthorized", message: "missing or empty Bearer token" }));
    return;
  }

  if (req.method === "POST" && pathname === "/v1/streams") {
    let raw;
    try {
      raw = await readBody(req);
    } catch {
      if (!res.writableEnded && !res.destroyed) {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "invalid_request", message: "aborted request body" }));
      }
      return;
    }
    let body;
    try {
      body = JSON.parse(raw);
    } catch {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "invalid_request", message: "invalid JSON" }));
      return;
    }
    if (body === null || typeof body !== "object" || Array.isArray(body)) {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "invalid_request", message: "JSON body must be an object" }));
      return;
    }
    const rates = body.answers_per_s;
    if ("fps" in body || (rates !== undefined && (!rates || typeof rates !== "object" ||
        Array.isArray(rates) || Object.entries(rates).some(([kind, rate]) =>
          !["yes_no", "count", "choice", "points", "boxes", "moment"].includes(kind) ||
          !Number.isInteger(rate) || rate < 0 || rate > 255)))) {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "invalid_request", message: "invalid protocol v2 configuration" }));
      return;
    }
    const scenario = body?.metadata?.scenario || "normal";
    const holdSeconds =
      body?.metadata?.hold_seconds !== undefined ? Number(body.metadata.hold_seconds) : 60;
    if (scenario === "cold_start_429") {
      const key = String(body?.metadata?.cold_start_key || "default");
      if (!coldStartSeen.has(key)) {
        coldStartSeen.add(key);
        res.writeHead(429, { "Content-Type": "application/json", "Retry-After": "1" });
        res.end(JSON.stringify({ error: "capacity_exceeded", message: "no GPU slots available" }));
        return;
      }
    }
    if (scenario === "array_create") {
      res.writeHead(201, { "Content-Type": "application/json" });
      res.end(JSON.stringify(["other_stream", "ws://127.0.0.1/ws", "marker-private"]));
      return;
    }
    if (scenario === "truncated_create") {
      res.writeHead(201, { "Content-Type": "application/json" });
      res.end('{"token":"marker-secret');
      return;
    }
    const id = scenario === "malformed_create" ? "str_malformed" : `str_mock_${nextId++}`;
    const blankUrl = scenario === "malformed_create" && body.metadata.blank_url === true;
    const invalidScheme = scenario === "invalid_ws_scheme";
    // Reattach must replace stale session parameters without losing routing hints.
    const query = ["drop_1011_once", "image_drop_once", "image_lost_in_transit"].includes(scenario)
      ? "?res=111&r%65s=222&route=a%2Bb&opaque=%ff%2f+%20;v=2&flag&token=obsolete&to%6ben=duplicate&%61ck=999&ack=888&route=&image%5Fbase=10&image_elapsed_ms=obsolete"
      : "";
    const token = `wst_mock_${id}`;
    const record = {
      id,
      token,
      scenario,
      holdSeconds,
      model: body.model,
      res: body.res ?? 640,
      questions: body.questions || [],
      timestamps: new Map(),
      status: "open",
      attachCount: 0,
      serverAck: 0,
      clientAck: 0,
      receivedSeqs: [],
      seenSeqs: new Set(),
      duplicateSeqs: [],
      postReconnectDuplicateSeqs: [],
      outOfOrderSeqs: [],
      vp9Errors: [],
      imageCount: 0,
      clientMessages: [],
      attachAcks: [],
      deleted: false,
      deleteAttempts: 0,
      createdAt: Date.now(),
    };
    streams.set(id, record);
    res.writeHead(201, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        id,
        ws_url: invalidScheme ? "https://127.0.0.1/?token=marker-query" : blankUrl ? "   " : `ws://${host}:${boundPort}/v1/streams/${id}/ws${query}`,
        token: scenario === "malformed_create" && !blankUrl ? 1234506789 : token,
        hold_seconds: holdSeconds,
      }),
    );
    return;
  }

  const streamMatch = pathname.match(/^\/v1\/streams\/([^/]+)$/);
  if (streamMatch) {
    if (req.method === "GET" && malformedStatus.has(streamMatch[1])) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(malformedStatus.get(streamMatch[1]));
      return;
    }
    const rec = streams.get(streamMatch[1]);
    if (!rec) {
      res.writeHead(404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "not_found", message: "stream not found" }));
      return;
    }
    if (req.method === "GET") {
      const lastIn = rec.receivedSeqs.length ? rec.receivedSeqs[rec.receivedSeqs.length - 1] : null;
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          id: rec.id,
          status: rec.status,
          last_seq_in: lastIn,
          last_result_out: lastIn,
          delay_ms: 4.0,
          elapsed_s: (Date.now() - rec.createdAt) / 1000,
        }),
      );
      return;
    }
    if (req.method === "DELETE") {
      rec.deleteAttempts++;
      if (rec.scenario === "malformed_create") {
        res.writeHead(503);
        res.end();
        return;
      }
      if (["redirect_delete", "redirect_get"].includes(rec.scenario) && !url.searchParams.has("moved")) {
        res.writeHead(rec.scenario === "redirect_get" ? 303 : 307, { Location: `http://${host}:${boundPort}${pathname}?moved=1` });
        res.end();
        return;
      }
      rec.deleted = true;
      rec.status = "ended";
      if (rec.scenario === "stall_delete_body") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.write("{");
        // A partial response must not turn an accepted DELETE into a retry.
        const timer = setTimeout(() => res.destroy(), 3500);
        res.once("close", () => clearTimeout(timer));
        return;
      }
      res.writeHead(204);
      res.end();
      return;
    }
  }

  res.writeHead(404, { "Content-Type": "application/json" });
  res.end(JSON.stringify({ error: "not_found" }));
});

server.on("upgrade", (req, socket) => {
  const conn = { closed: false };
  socket.on("error", () => {
    conn.closed = true;
  });
  socket.on("close", () => {
    conn.closed = true;
  });

  const url = new URL(req.url || "/", `http://${host}:${boundPort}`);
  const wsMatch = url.pathname.match(/^\/v1\/streams\/([^/]+)\/ws$/);
  const key = req.headers["sec-websocket-key"];
  if (!wsMatch || !key) {
    try {
      socket.write("HTTP/1.1 400 Bad Request\r\n\r\n");
      socket.destroy();
    } catch {
      // ignore
    }
    return;
  }

  const rec = streams.get(wsMatch[1]);
  if (rec?.scenario === "reject_upgrade") {
    socket.end("HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n");
    return;
  }
  const accept = crypto.createHash("sha1").update(key + WS_MAGIC).digest("base64");
  safeWrite(
    socket,
    conn,
    Buffer.from(
      [
        "HTTP/1.1 101 Switching Protocols",
        "Upgrade: websocket",
        "Connection: Upgrade",
        `Sec-WebSocket-Accept: ${accept}`,
        "",
        "",
      ].join("\r\n"),
      "utf8",
    ),
  );

  const token = url.searchParams.get("token");
  const queryAckRaw = url.searchParams.get("ack");
  const queryAck = queryAckRaw !== null ? Number.parseInt(queryAckRaw, 10) : 0;
  if (Number.isFinite(queryAck) && queryAck > rec?.clientAck) {
    rec.clientAck = queryAck;
  }

  if (!rec || rec.deleted) {
    sendWsClose(socket, conn, 4004, rec?.deleted ? "stream deleted" : "no such stream");
    return;
  }
  if (token !== rec.token) {
    sendWsClose(socket, conn, 4001, "bad token");
    return;
  }

  // A function: "normal" turns into "send_image" at its first image.
  // Exercise watch without a one-input/one-decision assumption.
  const watchMode = rec.questions[0]?.text;
  const isImageScenario = () => ["send_image", "image_drop_once", "image_lost_in_transit"].includes(rec.scenario);
  const resumeImages = ["image_drop_once", "image_lost_in_transit"].includes(rec.scenario) && rec.attachCount > 0;
  // The oldest image with no result: image_drop_once got none, image_lost_in_transit answered 0.
  const expectedBase = rec.scenario === "image_lost_in_transit" ? "1" : "0";
  if (["drop_1011_once", "image_drop_once", "image_lost_in_transit"].includes(rec.scenario)) {
    const params = url.searchParams;
    const bases = params.getAll("image_base");
    const elapsed = params.getAll("image_elapsed_ms");
    const validImageParams = resumeImages
      ? bases.length === 1 && bases[0] === expectedBase && elapsed.length === 1 && /^[1-9][0-9]*$/.test(elapsed[0])
      : bases.length === 0 && elapsed.length === 0;
    const routes = params.getAll("route");
    const raw = url.search.slice(1).split("&");
    const expectedRes = rec.scenario === "image_drop_once" ? 854 : rec.res;
    if (rec.res !== expectedRes || params.getAll("res").length !== 1 ||
        params.get("res") !== String(expectedRes) || params.getAll("token").length !== 1 || params.getAll("ack").length !== 1 ||
        !["0", "1"].includes(queryAckRaw) || !validImageParams ||
        !raw.includes("opaque=%ff%2f+%20;v=2") || !raw.includes("flag") ||
        routes.length !== 2 || routes[0] !== "a+b" || routes[1] !== "") {
      sendWsClose(socket, conn, 4400, "invalid attach parameters");
      return;
    }
  }

  rec.attachCount += 1;
  rec.attachAcks.push(queryAckRaw === null ? null : queryAck);
  if ((rec.scenario === "credits_with_backlog" && rec.attachCount > 1) ||
      (rec.scenario === "credits_during_replay" && rec.attachCount > 2)) {
    sendWsClose(socket, conn, 4001, "unexpected reattach after fatal close");
    return;
  }
  if (rec.scenario === "unacked_reattach" && rec.attachCount > 1) {
    sendWsClose(socket, conn, 1000, "closed without confirmation");
    return;
  }
  if (rec.scenario === "stall_initial_ack" ||
      (rec.scenario === "stall_reattach" && rec.attachCount > 1)) {
    socket.once("data", () => sendWsClose(socket, conn, 1000, "cancelled"));
    return;
  }
  if (rec.scenario === "invalid_initial_seq") {
    sendWsText(socket, conn, { type: "ack", seq: -1234567890 });
    return;
  }
  if (rec.scenario === "error_before_ack" ||
      (rec.scenario === "error_on_resume" && rec.attachCount > 1)) {
    sendWsText(socket, conn, { type: "error", code: "out_of_credits", message: "no credits" });
    sendWsClose(socket, conn, 1000, "rejected");
    return;
  }
  if (rec.scenario === "fatal_on_connect_4001") {
    sendWsClose(socket, conn, 4001, "unauthorized on connect");
    return;
  }
  if (rec.scenario === "one_time_token" && rec.attachCount > 1) {
    sendWsClose(socket, conn, 4001, "token already used");
    return;
  }
  if (rec.scenario === "permanent_4001_on_reconnect" && rec.attachCount > 1) {
    sendWsClose(socket, conn, 4001, "revoked token");
    return;
  }

  // Exercise forward-compatible notifications while the SDK waits for the attach ack.
  if (rec.scenario === "server_error") {
    sendWsText(socket, conn, { type: "dropped", reason: "overload", count: 1 });
  }
  const encoding = url.searchParams.get("encoding");
  const relay = ["h264", "h265", "mpegts", "fmp4"].includes(encoding);
  const window = rec.model === "mock:single" ? {} : {
    input_window: rec.model === "mock:bad-window" ? 33 : 8,
    input_window_bytes: 16777216,
  };
  sendWsText(socket, conn, {
    type: "ack", seq: rec.serverAck,
    ...(relay && rec.model !== "mock:legacy" ? { encoding, input_next: rec.inputNext ?? 0, ...window } : {}),
  });

  if (resumeImages && rec.attachCount === 2) {
    // Only the second connection can deliver the result the drop withheld. No timing sleeps in the clients.
    const seq = rec.scenario === "image_lost_in_transit" ? 1 : 0;
    sendWsText(socket, conn, { type: "result", seq, client_seq: seq, answers: buildAnswers(rec.questions, seq, rec.scenario) });
  }
  // This socket's images are numbered from the client's image_base (else where the last left off).
  const imageBaseParam = url.searchParams.get("image_base");
  let nextClientSeq = imageBaseParam === null ? rec.imageCount : Number(imageBaseParam);

  if (["close_with_pending", "stall_reattach", "ack_then_drop_loop"].includes(rec.scenario)) {
    setTimeout(() => {
      sendWsClose(socket, conn, 1011, "repeated drop after ack");
    }, 30);
    return;
  }

  const state = { buf: Buffer.alloc(0), fragOp: null, fragChunks: [] };
  let lastAttachSeq = null;
  const attachSeen = new Set();

  socket.on("data", (chunk) => {
    if (conn.closed) return;
    parseWsFrames(
      state,
      chunk,
      () => conn.closed,
      (opcode, payload) => {
        if (conn.closed) return;
        if (opcode === 0x9) {
          sendWsPong(socket, conn, payload);
          return;
        }
        if (opcode === 0x8) {
          sendWsClose(socket, conn, 1000, "");
          return;
        }
        if (opcode === 0x1) {
          let msg;
          try {
            msg = JSON.parse(payload.toString("utf8"));
          } catch {
            sendWsClose(socket, conn, 4400, "invalid json");
            return;
          }
          rec.clientMessages.push(msg.type === "ack" ? { type: "ack", seq: msg.seq } : { type: msg.type });
          if (msg.type === "ack" && typeof msg.seq === "number") {
            rec.clientAck = Math.max(rec.clientAck, msg.seq);
          } else if (msg.type === "end") {
            if (rec.model === "mock:drop-first" &&
                !rec.clientMessages.some(m => m.type === "ack" && m.seq === 1)) {
              sendWsClose(socket, conn, 4400, "missing ACK for numbered drop");
              return;
            }
            if (watchMode === "sparse-watch" || watchMode === "silent-watch") {
              if (rec.receivedSeqs.length !== 3) {
                sendWsClose(socket, conn, 4400, "expected three inputs before end");
                return;
              }
              if (watchMode === "sparse-watch") {
                const result = { type: "result", seq: 0, answers: buildAnswers(rec.questions, 0, "normal") };
                if (isImageScenario()) result.client_seq = 2;
                sendWsText(socket, conn, result);
              }
            }
            if (rec.scenario === "credits_during_drain") {
              sendWsClose(socket, conn, 4402, "out of credits");
              return;
            }
            if (rec.scenario === "drop_during_drain") {
              socket.destroy();
              return;
            }
            if (rec.scenario === "stall_during_drain") return;
            rec.status = "ended";
            sendWsText(socket, conn, {
              type: "ended",
              reason: "client_ended",
              duration_s: (Date.now() - rec.createdAt) / 1000,
            });
            sendWsClose(socket, conn, 1000, "ended");
          }
          return;
        }
        if (opcode === 0x2) {
          if (relay) return relayPacket(payload, encoding, rec, buildAnswers,
            msg => sendWsText(socket,conn,msg), () => sendWsClose(socket,conn,4400,"bad compressed packet"));
          let seq;
          if (rec.scenario === "normal" && imageBytes(payload)) rec.scenario = "send_image";
          if (isImageScenario()) {
            const clientSeq = nextClientSeq;
            nextClientSeq += 1;
            // A resend of an image already received: its result comes from the first copy.
            if (clientSeq < rec.imageCount) return;
            if (clientSeq !== rec.imageCount || (rec.scenario !== "send_image" && payload[2] !== clientSeq)) {
              sendWsClose(socket, conn, 4400, "unexpected image order");
              return;
            }
            seq = rec.imageCount;
            rec.imageCount += 1;
            rec.receivedSeqs.push(seq);
            if (rec.scenario === "image_drop_once" && seq > 1) {
              sendWsClose(socket, conn, 4400, "unexpected image");
              return;
            }
            if (rec.scenario === "image_drop_once" && seq === 0) {
              sendWsClose(socket, conn, 1011, "drop before first image result");
              return;
            }
            if (rec.scenario === "image_lost_in_transit" && seq === 1 && rec.attachCount === 1) {
              // Whatever the client wrote after image 1 is lost with this socket.
              sendWsClose(socket, conn, 1011, "drop before image 1's result");
              return;
            }
          } else {
            if (payload.length <= 16 || payload.length > 16 + 1024 * 1024) {
              sendWsClose(socket, conn, 4400, "invalid frame size");
              return;
            }
            seq = Number(payload.readBigUInt64BE(0));
            const tMs = payload.readBigUInt64BE(8);
            const original = rec.timestamps.get(seq);
            if (original !== undefined ? original !== tMs :
                seq !== rec.timestamps.size || tMs <= (rec.timestamps.get(seq - 1) ?? -1n)) {
              sendWsClose(socket, conn, 4400, "invalid sequence or timestamp");
              return;
            }
            rec.timestamps.set(seq, tMs);
            const vp9Body = payload.subarray(16);
            const vp9 = inspectVp9(vp9Body);
            if (!vp9.ok) {
              rec.vp9Errors.push({ seq, reason: "invalid_vp9" });
              sendWsClose(socket, conn, 4400, "invalid vp9 header");
              return;
            }
            if (lastAttachSeq === null && !vp9.isKeyframe && (seq === 0 || seq !== rec.serverAck)) {
              rec.vp9Errors.push({ seq, reason: "first_frame_not_keyframe" });
              sendWsClose(socket, conn, 4400, "first frame on attach must be keyframe");
              return;
            }
            if (lastAttachSeq !== null && seq !== lastAttachSeq + 1) {
              rec.outOfOrderSeqs.push({ prev: lastAttachSeq, got: seq });
              sendWsClose(socket, conn, 4400, `non-monotonic seq ${seq} after ${lastAttachSeq}`);
              return;
            }
            lastAttachSeq = seq;
            rec.receivedSeqs.push(seq);
            if (rec.seenSeqs.has(seq)) {
              rec.duplicateSeqs.push(seq);
            } else {
              rec.seenSeqs.add(seq);
            }
            if (attachSeen.has(seq)) {
              rec.postReconnectDuplicateSeqs.push(seq);
            } else {
              attachSeen.add(seq);
            }
          }

          if (
            (rec.scenario === "drop_1011_once" || rec.scenario === "replay_duplicate_result") &&
            rec.attachCount === 1 &&
            rec.receivedSeqs.length >= 2
          ) {
            sendWsClose(socket, conn, 1011, "simulated gpu move");
            return;
          }
          if (rec.scenario === "unknown_close_once" && rec.attachCount === 1 && rec.receivedSeqs.length >= 2) {
            sendWsClose(socket, conn, 4777, "a close code this SDK does not know");
            return;
          }
          if (rec.scenario === "close_4408" && rec.receivedSeqs.length >= 2) {
            sendWsClose(socket, conn, 4408, 'no ack for 60 s; send {"type":"ack"} at least every 64 results');
            return;
          }
          if (
            ["permanent_4001_on_reconnect", "one_time_token", "error_on_resume", "unacked_reattach"].includes(rec.scenario) &&
            rec.attachCount === 1
          ) {
            sendWsClose(socket, conn, 1011, "drop to force reconnect");
            return;
          }

          // Withhold all acks until a full batch is buffered, then force replay.
          if (["credits_during_replay", "retry_during_replay", "drop_every_replay"].includes(rec.scenario) && rec.attachCount === 1) {
            if (seq === 64) sendWsClose(socket, conn, 1011, "replay batch");
            return;
          }
          if (rec.scenario === "drop_every_replay" ||
              (rec.scenario === "retry_during_replay" && rec.attachCount === 2)) {
            sendWsClose(socket, conn, 1011, "drop mid-replay");
            return;
          }
          if (rec.scenario === "server_error") {
            sendWsText(socket, conn, { type: "error", code: "protocol_error", message: "invalid stream" });
            return;
          }
          if (rec.scenario === "drop_then_failure") {
            const drop = { type: "dropped", seq, count: 1, reason: "overloaded" };
            sendWsText(socket, conn, drop);
            sendWsText(socket, conn, drop);
            sendWsText(socket, conn, { type: "ended", reason: "out_of_credits", duration_s: 1 });
            return;
          }
          if (rec.scenario === "missing_payload") {
            sendWsText(socket, conn, { type: "result", seq, latency_ms: 1 });
            return;
          }
          if (rec.scenario === "frame_error") {
            sendWsText(socket, conn, { type: "result", seq, error: "decode failed", latency_ms: 1 });
            return;
          }
          if (rec.scenario === "invalid_ack_seq") {
            sendWsText(socket, conn, { type: "ack", seq: -1234567890 });
            return;
          }
          if (rec.scenario === "malformed_message" && seq === 0) {
            sendWsText(socket, conn, {
              type: "result",
              seq: 0,
              answers: [{ question: rec.questions[0]?.id || "q", value: null }],
              latency_ms: 1.0,
            });
            return;
          }

          // Honour ?ack= on reattach unless scenario intentionally tests duplicate-result dedup.
          const shouldAnswer =
            rec.scenario === "replay_duplicate_result" ||
            rec.attachCount === 1 ||
            seq >= rec.clientAck;

          if (watchMode === "sparse-watch" || watchMode === "silent-watch") {
            if (!isImageScenario()) sendWsText(socket, conn, { type: "ack", seq: seq + 1 });
            return;
          }
          if (shouldAnswer) {
            const answers = buildAnswers(rec.questions, seq, rec.scenario);
            const result = { type: "result", seq, answers, latency_ms: 3.5 };
            if (isImageScenario()) result.client_seq = seq;
            if (rec.scenario === "ack_burst" || rec.scenario === "ack_split") {
              // Coalesce 100 replies into one write, or stop after 33 to leave a partial batch.
              if (seq === 0) sendWsText(socket, conn, { type: "warning", reason: "ack_window_full" });
              (rec.burst ??= []).push(encodeWsFrame(0x1, Buffer.from(JSON.stringify(result))));
              if (seq === 99 || (rec.scenario === "ack_split" && seq === 32)) {
                safeWrite(socket, conn, Buffer.concat(rec.burst));
                rec.burst = [];
              }
            } else {
              sendWsText(socket, conn, result);
            }
            if (rec.scenario === "ack_window_warning" && seq === 0) {
              sendWsText(socket, conn, { type: "warning", reason: "ack_window_full", acked: rec.clientAck, window: 64 });
            }
          }

          // Send the terminal close immediately behind the first result, while
          // the client still has queued writes. Leave the TCP read side open.
          if (rec.scenario === "credits_with_backlog" || rec.scenario === "credits_during_replay") {
            if (rec.scenario === "credits_during_replay") {
              socket.pause();
              setTimeout(() => socket.resume(), 250).unref();
            }
            conn.closed = true;
            const close = Buffer.alloc(2);
            close.writeUInt16BE(4402);
            socket.write(encodeWsFrame(0x8, close));
            socket.setTimeout(2000, () => socket.destroy());
            return;
          }

          if (rec.scenario === "result_only_resume" && seq === 1 && rec.attachCount === 1) {
            sendWsClose(socket, conn, 1011, "results without a frame checkpoint");
            return;
          }

          if (rec.scenario === "clean_close_1000" && rec.receivedSeqs.length >= 2) {
            rec.status = "ended";
            sendWsText(socket, conn, { type: "ended", reason: "server_closed", duration_s: 0.4 });
            sendWsClose(socket, conn, 1000, "normal");
            return;
          }

          if (seq > 0 && seq % 3 === 0) {
            rec.serverAck = Math.max(rec.serverAck, seq);
            sendWsText(socket, conn, { type: "ack", seq: rec.serverAck });
          }
        }
      },
    );
  });
});

if (process.argv.includes("--exit-on-stdin-eof")) {
  process.stdin.on("end", () => process.exit(0));
  process.stdin.resume();
}

import {startCamera} from "./rtsp.mjs";
await startCamera();
server.listen(port, host, () => {
  const addr = server.address();
  boundPort = typeof addr === "object" && addr ? addr.port : port;
  process.stdout.write(
    `READY ${JSON.stringify({
      url: `http://${host}:${boundPort}`,
      ws_base: `ws://${host}:${boundPort}`,
      port: boundPort,
    })}\n`,
  );
});

process.on("SIGTERM", () => server.close(() => process.exit(0)));
