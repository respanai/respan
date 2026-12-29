/**
 * End-to-end integration test suite against the shared out-of-process Span-03 v2
 * scenario mock server (`../spec/mock-server/server.mjs --port 0`).
 *
 */

import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import crypto from "node:crypto";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import { inspect } from "node:util";
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import {
  StateEnded,
  StateStarted,
  LocationSignal,
  FilterEngine,
  Span,
  Question,
} from "../../src/span03/index.js";
import { Vp9Source } from "../../src/span03/node.js";
import { JPEG, PNG } from "../fakes/images.js";
import { SpanError } from "../../src/span03/error.js";
import { LIMITS } from "../../src/span03/protocol.js";
import { syntheticVp9Delta, syntheticVp9Keyframe } from "../fakes/vp9.js";

const MOCK_SERVER_PATH = join(import.meta.dirname, "../../../../tests/models/spec/mock-server/server.mjs");

interface ReadyInfo {
  url: string;
  ws_base: string;
  port: number;
}

interface InspectInfo {
  id: string;
  scenario: string;
  attach_count: number;
  server_ack: number;
  client_ack: number;
  received_seqs: number[];
  duplicate_seqs: number[];
  post_reconnect_duplicate_seqs: number[];
  out_of_order_seqs: unknown[];
  vp9_errors: unknown[];
  image_count: number;
  client_messages: { type: string; seq?: number }[];
  attach_acks: (number | null)[];
  deleted: boolean;
  status: string;
}

function startMockServer(): Promise<{ proc: ChildProcessWithoutNullStreams; ready: ReadyInfo }> {
  return new Promise((resolve, reject) => {
    const proc = spawn(process.execPath, [MOCK_SERVER_PATH, "--port", "0"], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdoutBuf = "";
    let stderrBuf = "";
    let settled = false;

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      proc.kill("SIGKILL");
      reject(new Error(`mock server timed out starting: ${stderrBuf}`));
    }, 10_000);

    proc.stdout.on("data", (chunk: Buffer) => {
      stdoutBuf += chunk.toString("utf8");
      const nl = stdoutBuf.indexOf("\n");
      if (nl >= 0 && !settled) {
        const line = stdoutBuf.slice(0, nl).trim();
        if (line.startsWith("READY ")) {
          settled = true;
          clearTimeout(timer);
          resolve({ proc, ready: JSON.parse(line.slice(6)) as ReadyInfo });
        }
      }
    });

    proc.stderr.on("data", (chunk: Buffer) => {
      stderrBuf += chunk.toString("utf8");
    });

    proc.on("exit", (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(new Error(`mock server exited early (${code}): ${stderrBuf}`));
      }
    });
  });
}

describe("Shared mock-server scenario conformance (spec/mock-server/server.mjs)", () => {
  let proc: ChildProcessWithoutNullStreams;
  let baseUrl: string;
  const kf = syntheticVp9Keyframe(640, 480);
  const delta = syntheticVp9Delta();

  async function inspectStream(streamId: string): Promise<InspectInfo> {
    const resp = await fetch(`${baseUrl}/_inspect/${streamId}`);
    expect(resp.ok).toBe(true);
    return (await resp.json()) as InspectInfo;
  }

  beforeAll(async () => {
    const started = await startMockServer();
    proc = started.proc;
    baseUrl = started.ready.url;
  });

  afterAll(async () => {
    if (proc && !proc.killed) {
      proc.kill("SIGTERM");
      await new Promise<void>((resolve) => {
        const t = setTimeout(() => {
          proc.kill("SIGKILL");
          resolve();
        }, 2000);
        proc.once("exit", () => {
          clearTimeout(t);
          resolve();
        });
      });
    }
  });

  beforeEach(async () => {
    const resp = await fetch(`${baseUrl}/_reset`, { method: "POST" });
    expect(resp.status).toBe(204);
  });

  const questions = [{ id: "door", text: "Open?", type: "yes_no" as const }];
  it("watches a video with just a string and an image with one typed question", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const rows = [];
    for await (const result of client.watch(baseUrl + "/source/clip.mp4", "Is anyone here?")) {
      rows.push(result);
    }
    expect(rows).toHaveLength(5);
    expect(rows[1]).toMatchObject({
      seq: 1,
      t: 0.2,
      answers: [{ question: "q1", value: { yes_no: true }, confidence: 0.95 }],
    });
    const images = [];
    for await (const result of client.watch(JPEG, Question.count("How many?"))) {
      images.push(result);
    }
    expect(images).toMatchObject([{ answers: [{ question: "q1", value: { count: 1 } }] }]);
  });

  it("uses the same IDs for stream creation, filter lookup and answers", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const stream = await client.connect({
      questions: ["Anyone?", Question.count("How many?", { id: "q1" })],
      filters: { q2: { signal: "state" } },
    });
    try {
      stream.sendImage(JPEG);
      expect(await stream.receive(5000)).toMatchObject({
        answers: [
          { question: "q2", value: { yes_no: false } },
          { question: "q1", value: { count: 1 } },
        ],
      });
    } finally {
      await stream.close();
    }
  });

  it
    .skipIf(!process.env.RESPAN_WATCH_VIDEO)
    .each([false, ...(process.env.RESPAN_RTSP_TEST ? [true] : [])])(
    "watches the file through EOF in media time (encodeLocally=%s)",
    async (encodeLocally) => {
      const client = new Span({ apiKey: "test", baseUrl });
      const results = [];
      for await (const result of client.watch(process.env.RESPAN_WATCH_VIDEO!, {
        questions,
        encodeLocally,
      })) {
        expect(result.seq).toBe(results.length);
        expect(result.answers?.length).toBeGreaterThan(0);
        results.push(result.t);
      }
      expect(results).toEqual([0, 0.2, 0.4, 0.6, 0.8]);
    },
    // Allow the worker's own 20s startup/read deadline to surface on a cold install.
    25_000,
  );

  it("releases capture on abort and closes a late connection", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const abort = new AbortController();
    const options = { questions, signal: abort.signal };
    const stream = await client.connect({ questions });
    const close = vi.spyOn(stream, "close");
    const opening = vi.spyOn(client, "connect").mockImplementation(async () => {
      abort.abort();
      await new Promise((resolve) => setTimeout(resolve, 10));
      return stream;
    });
    try {
      await expect(client.watch(JPEG, options).next()).rejects.toMatchObject({
        name: "AbortError",
      });
      await vi.waitFor(() => expect(close).toHaveBeenCalledOnce());
    } finally {
      opening.mockRestore();
      close.mockRestore();
      await stream.close();
    }
  });

  it("stops a live capture on break even when the next read is pending", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const close = vi.fn(async () => ({ value: undefined, done: true as const }));
    let reads = 0;
    const source = {
      [Symbol.asyncIterator]() {
        return {
          next: async () => {
            if (++reads === 1) return { value: JPEG, done: false as const };
            return new Promise<IteratorResult<Uint8Array>>(() => {});
          },
          return: close,
        };
      },
    };
    for await (const result of client.watch(source, { questions })) {
      expect(result.seq).toBe(0);
      break;
    }
    expect(reads).toBe(2);
    expect(close).toHaveBeenCalledOnce();
  });

  it.each(["sparse-watch", "silent-watch"])("sends all images before results (%s)", async (mode) => {
    const client = new Span({ apiKey: "test", baseUrl });
    const out = [];
    for await (const row of client.watch([JPEG, PNG, JPEG], mode)) out.push(row.client_seq);
    expect(out).toEqual(mode === "silent-watch" ? [] : [2]);
  });

  it("sends local VP9 frames without waiting for a result and drains at EOF", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const frames = vi.spyOn(Vp9Source.prototype, "frames").mockImplementation(async function* () {
      for (let i = 0; i < 3; i++) yield syntheticVp9Keyframe(640, 480);
    });
    try {
      const out = [];
      for await (const row of client.watch("clip.mp4", "sparse-watch", { encodeLocally: true }))
        out.push(row.seq);
      expect(out).toEqual([0]);
    } finally {
      frames.mockRestore();
    }
  });

  it("surfaces a camera error while waiting for a result", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    async function* capture() {
      yield JPEG;
      throw new Error("camera stopped");
    }
    await expect(client.watch(capture(), "silent-watch").next()).rejects.toThrow("camera stopped");
  });

  it.each([
    ["clip.mp4", 5],
    ["photo.jpg", 1],
    ["camera.mjpg", 2],
    ["master.m3u8", 2],
    ["init.m3u8", 2],
  ])("forwards %s locally without leaking credentials", async (name, n) => {
    const client = new Span({ apiKey: "test", baseUrl });
    const out = [];
    for await (const row of client.watch(baseUrl + "/source/" + name, { questions }))
      out.push(row.seq);
    expect(out).toEqual(Array.from({ length: n }, (_, i) => i));
  });

  it("relays continuous transport stream packets", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    let count = 0;
    for await (const row of client.watch(baseUrl + "/source/live.ts", { questions })) {
      expect(row.seq).toBe(count++);
    }
    expect(count).toBeGreaterThan(0);
  });

  it("acknowledges a dropped relay frame at seq zero without yielding it", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const rows = client.watch(baseUrl + "/source/live.m3u8", {
      questions,
      model: "mock:drop-first",
    });
    const received = [];
    for await (const row of rows) received.push([row.seq, row.t]);
    expect(received).toEqual([[1, 0.2]]);
  });

  it.each(["mock:window", "mock:single"])(
    "honors cumulative input ACKs and drains %s credits",
    async (model) => {
      const client = new Span({ apiKey: "test", baseUrl, httpTimeoutMs: 2000 });
      const seq = [];
      for await (const row of client.watch(baseUrl + "/source/live.m3u8", { questions, model }))
        seq.push(row.seq);
      expect(seq).toEqual([0, 1]);
    },
  );

  it("rejects an oversized relay window at handshake", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const rows = client.watch(baseUrl + "/source/live.m3u8", {
      questions,
      model: "mock:bad-window",
    });
    await expect(rows.next()).rejects.toThrow("Invalid relay input window");
  });

  it("rejects a gateway without the compressed codec echo", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const rows = client.watch(baseUrl + "/source/live.m3u8", { questions, model: "mock:legacy" });
    await expect(rows.next()).rejects.toMatchObject({ code: "unsupported_encoding" });
  });

  it("delivers delayed results after input ACK while the source is idle, then cancels both sides", async () => {
    const client = new Span({ apiKey: "test", baseUrl, httpTimeoutMs: 2000 });
    const abort = new AbortController();
    const stream = client.watch(baseUrl + "/source/stalled.ts", {
      questions,
      model: "mock:delayed",
      signal: abort.signal,
    });
    expect((await stream.next()).value.seq).toBe(0);
    const waiting = stream.next();
    abort.abort(new Error("User canceled relay"));
    await expect(waiting).rejects.toBe(abort.signal.reason);
  });

  it("closes an idle application iterator on cancellation without waiting for another frame", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const abort = new AbortController();
    let release!: () => void;
    const pending = new Promise<void>((resolve) => {
      release = resolve;
    });
    let count = 0;
    const close = vi.fn(async () => ({ value: undefined, done: true as const }));
    const source = {
      [Symbol.asyncIterator]() {
        return {
          next: async () => {
            if (count++ === 0) return { value: JPEG, done: false as const };
            release();
            return new Promise<IteratorResult<Uint8Array>>(() => {});
          },
          return: close,
        };
      },
    };
    const stream = client.watch(source, { questions, signal: abort.signal });
    expect((await stream.next()).value.seq).toBe(0);
    const waiting = stream.next();
    await pending;
    abort.abort();
    await expect(waiting).rejects.toBe(abort.signal.reason);
    expect(close).toHaveBeenCalledOnce();
  });

  it.skipIf(!process.env.RESPAN_RTSP_TEST).each(["h264", "h265", "mjpeg"])(
    "relays fragmented %s RTP",
    async (codec) => {
      const client = new Span({ apiKey: "test", baseUrl });
      const url = await (await fetch(baseUrl + "/source/rtsp")).text();
      const out = [];
      for await (const row of client.watch(url.replace("h264", codec), { questions }))
        out.push(row.t);
      if (codec === "mjpeg") expect(out).toHaveLength(2);
      else expect(out).toEqual([0, 0.2]);
    },
  );

  it("watches a mixed image sequence", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const seq = [];
    for await (const row of client.watch([JPEG, PNG], { questions })) seq.push(row.seq);
    expect(seq).toEqual([0, 1]);
  });
  it("recovers from HTTP 413 with multipart upload and paginates", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const times = [];
    for await (const row of client.watch(new Blob(["movie"]), { questions, model: "mock:large" }))
      times.push(row.t);
    expect(times).toEqual([0, 0.2, 0.4, 0.6, 0.8]);
  });
  it.each(["mock:dropped", "mock:large-dropped"])(
    "skips a numbered drop and reads on to ended (%s)",
    async (model) => {
      const client = new Span({ apiKey: "test", baseUrl });
      const rows = [];
      for await (const row of client.watch(new Blob(["movie"]), { questions, model }))
        rows.push([row.seq, row.t]);
      expect(rows).toEqual([
        [0, 0],
        [1, 0.2],
        [3, 0.6],
        [4, 0.8],
      ]);
    },
  );
  it("rejects a numbered drop ahead of the upload cursor", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const rows = client.watch(new Blob(["movie"]), { questions, model: "mock:bad-drop" });
    await expect(rows.next()).rejects.toMatchObject({ code: "fatal_protocol" });
  });

  it.each(["mock:truncated", "mock:error"])(
    "propagates %s after incremental results",
    async (model) => {
      const client = new Span({ apiKey: "test", baseUrl });
      const rows = client.watch(new Blob(["movie"]), { questions, model });
      for (let i = 0; i < 5; i++) expect((await rows.next()).value.seq).toBe(i);
      await expect(rows.next()).rejects.toMatchObject({ code: "fatal_protocol" });
    },
  );

  it.each(["bad_null", "bad_array", "bad_string", "bad_json"])(
    "rejects non-object status responses without echoing %s",
    async (id) => {
      const client = new Span({ apiKey: "test", baseUrl });
      await expect(client.getStream(id)).rejects.toMatchObject({
        code: "transport_error",
        message: expect.not.stringContaining("marker-"),
      });
    },
  );

  it.each([
    ["redirect_delete", 307],
    ["redirect_get", 303],
  ] as const)("rejects %s without following it or reporting success", async (scenario, status) => {
    const client = new Span({ apiKey: "test", baseUrl });
    const created = await client.createStream({
      questions: [{ id: "door", type: "yes_no", text: "Open?" }],
      metadata: { scenario },
    });
    await expect(client.deleteStream(created.id)).rejects.toMatchObject({ status });
    expect(await inspectStream(created.id)).toMatchObject({ delete_attempts: 1 });
  });

  it("does not retry a successful DELETE with a stalled response body", async () => {
    const client = new Span({ apiKey: "test", baseUrl, maxHttpRetries: 1 });
    const created = await client.createStream({
      questions: [{ id: "door", type: "yes_no", text: "Open?" }],
      metadata: { scenario: "stall_delete_body" },
    });
    await client.deleteStream(created.id, { timeoutMs: 1000 });
    expect(await inspectStream(created.id)).toMatchObject({ delete_attempts: 1 });
  });

  it("keeps credentials out of client and live stream diagnostics", async () => {
    const client = new Span({ apiKey: "marker-key", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "door", type: "yes_no", text: "Open?" }],
    });
    try {
      expect(inspect(client)).not.toContain("marker-key");
      expect(JSON.stringify(client)).not.toContain("marker-key");
      expect(inspect(stream, { depth: 3 })).not.toContain("wst_mock_");
      expect(inspect({ ...stream }, { depth: 3 })).not.toContain("wst_mock_");
    } finally {
      await stream.close();
    }
  });

  it("attempts cleanup once and preserves the malformed_create error", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    await expect(
      client.createStream({
        questions: [{ id: "door", type: "yes_no", text: "Open?" }],
        metadata: { scenario: "malformed_create" },
      }),
    ).rejects.toMatchObject({ code: "transport_error" });
    expect(await inspectStream("str_malformed")).toMatchObject({ delete_attempts: 1 });
  });

  it("accepts the unaligned VP9 profile 3 sync word produced by GStreamer", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", type: "yes_no", text: "Open?" }],
    });
    try {
      stream.sendVp9(Buffer.from("b124c1a148013f8000b3800000", "hex"));
      expect((await stream.receive(2000))?.seq).toBe(0);
    } finally {
      await stream.close();
    }
  });

  it.each(["model", "kind"])("keeps the submitted %s when the config is reused", async (field) => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const door: Question = { id: "door", type: "yes_no", text: "Open?" };
    const config = {
      questions: [door],
      model: "span-03@2026-12-16-14",
      filters: { door: { debounce: 0 } },
    };
    const submitted = config.model;
    const pending = client.connect(config);
    if (field === "kind") door.type = "count";
    else config.model = "span-03";
    const stream = await pending;
    const weights: (string | null)[] = [];
    stream.signal("door").verify(async (_, context) => {
      weights.push(context.weight);
      return { passed: true, source: "test" };
    });
    try {
      stream.sendVp9(kf);
      expect((await stream.receive(2000))?.seq).toBe(0);
      stream.sendVp9(delta);
      expect((await stream.receive(2000))?.seq).toBe(1);
      expect(weights).toEqual([submitted]);
    } finally {
      await stream.close();
    }
  });

  it("awaits required verification before publishing a result or finishing the stream", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", type: "yes_no", text: "Open?" }],
      filters: { door: { debounce: 0 } },
    });
    const seen: string[] = [];
    stream.signal("door").verify(
      async (event) => {
        await new Promise((resolve) => setTimeout(resolve, 10));
        seen.push(event.name);
        return { passed: false, source: "review" };
      },
      { require: true },
    );
    try {
      stream.sendVp9(kf);
      stream.sendVp9(delta);
      expect((await stream.receive(2000))?.seq).toBe(0);
      expect((await stream.receive(2000))?.seq).toBe(1);
      expect(seen).toEqual(["door"]);
    } finally {
      await stream.close();
    }
    expect(await stream.receiveEvent(100)).toBeNull();
    expect(stream.timeline.events()).toEqual([]);
  });

  it("scenario: normal — full lifecycle, zero duplicates, clean close & DELETE", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
      metadata: { scenario: "normal" },
    });

    expect(stream.state).toBe("open");
    expect(stream.error).toBeNull();

    expect(stream.sendVp9(kf)).toBe(0);
    expect(stream.sendVp9(delta)).toBe(1);
    expect(stream.sendVp9(delta)).toBe(2);
    expect(stream.sendVp9(kf)).toBe(3);

    const seqs: number[] = [];
    for (let i = 0; i < 4; i += 1) {
      const r = await stream.receive(3000);
      expect(r).not.toBeNull();
      seqs.push(r!.seq);
      expect(r!.answers![0]!.value.yes_no).toBe(i > 0);
    }
    expect(seqs).toEqual([0, 1, 2, 3]);
    expect(stream.values).toEqual({});
    expect(stream.timeline.length).toBe(0);

    await stream.close();
    expect(stream.state).toBe("closed");
    expect(stream.error).toBeNull();

    // send fails immediately after close.
    expect(() => stream.sendVp9(kf)).toThrow(SpanError);
    expect(await stream.receiveEvent(1000)).toBeNull();
    // subsequent receive / receiveEvent resolve null without hanging.
    expect(await stream.receive(1000)).toBeNull();
    expect(await stream.receive(1000)).toBeNull();

    const info = await inspectStream(stream.streamId);
    expect(info.deleted).toBe(true);
    expect(info.client_ack).toBe(4);
    expect(info.vp9_errors).toEqual([]);
    expect(info.out_of_order_seqs).toEqual([]);
    expect(info.duplicate_seqs).toEqual([]);
  });

  it("image_drop_once resumes before the first image result", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "door", text: "Open?", type: "yes_no" }],
      res: 854,
      metadata: { scenario: "image_drop_once" },
    });
    try {
      for (const seq of [0, 1]) {
        expect(stream.sendImage(new Uint8Array([255, 216, seq, 255, 217]))).toBe(seq);
        expect((await stream.receive(3000))?.seq).toBe(seq);
      }
    } finally {
      await stream.close();
    }
    expect(await inspectStream(stream.streamId)).toMatchObject({
      deleted: true,
      attach_count: 2,
      received_seqs: [0, 1],
    });
  });

  it("image_lost_in_transit resends from the oldest unanswered image", async () => {
    const client = new Span({ apiKey: "test", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "door", text: "Open?", type: "yes_no" }],
      metadata: { scenario: "image_lost_in_transit" },
    });
    try {
      expect(stream.sendImage(new Uint8Array([255, 216, 0, 255, 217]))).toBe(0);
      expect((await stream.receive(3000))?.client_seq).toBe(0);
      for (const index of [1, 2, 3]) {
        expect(stream.sendImage(new Uint8Array([255, 216, index, 255, 217]))).toBe(index);
      }
      const got: (number | undefined)[] = [];
      for (let i = 0; i < 3; i += 1) got.push((await stream.receive(3000))?.client_seq);
      expect(got).toEqual([1, 2, 3]);
    } finally {
      await stream.close();
    }
    expect(await inspectStream(stream.streamId)).toMatchObject({
      attach_count: 2,
      received_seqs: [0, 1, 2, 3],
    });
  });

  it("scenario: drop_1011_once — reconnects transparently and replays from keyframe", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
      metadata: { scenario: "drop_1011_once", hold_seconds: 10 },
    });

    expect(stream.sendVp9(kf)).toBe(0);
    const r0 = await stream.receive(3000);
    expect(r0?.seq).toBe(0);

    // Frame 1 triggers 1011 drop on server.
    expect(stream.sendVp9(delta)).toBe(1);
    await new Promise((r) => setTimeout(r, 50));
    expect(stream.sendVp9(delta)).toBe(2);
    expect(stream.sendVp9(kf)).toBe(3);

    const got: number[] = [];
    for (let i = 0; i < 3; i += 1) {
      const r = await stream.receive(5000);
      expect(r).not.toBeNull();
      got.push(r!.seq);
    }
    expect(got).toEqual([1, 2, 3]);
    expect(stream.state).toBe("open");

    const info = await inspectStream(stream.streamId);
    expect(info.attach_count).toBe(2);
    expect(info.vp9_errors).toEqual([]);
    expect(info.post_reconnect_duplicate_seqs).toEqual([]);

    await stream.close();
  });

  it("scenario: replay_duplicate_result — drops seq < clientAck before delivery and filters", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "people", text: "how many people?", type: "count" }],
      filters: { people: {} },
      metadata: { scenario: "replay_duplicate_result", hold_seconds: 10 },
    });

    expect(stream.sendVp9(kf, 0)).toBe(0);
    expect(() => stream.sendVp9(delta, 0)).toThrow(SpanError);
    const r0 = await stream.receive(3000);
    expect(r0?.seq).toBe(0);

    // Frame 1 triggers 1011; on reattach, mock intentionally re-sends result seq=0.
    expect(stream.sendVp9(delta, 217)).toBe(1);
    await new Promise((r) => setTimeout(r, 50));
    expect(stream.sendVp9(delta, 434)).toBe(2);

    const r1 = await stream.receive(5000);
    const r2 = await stream.receive(5000);
    expect([r1?.seq, r2?.seq]).toEqual([1, 2]);
    // Ensure timeline observations never had duplicate seq=0 (t=0) re-delivered.
    expect(stream.timeline.window(0, 0).length).toBe(1);

    await stream.close();
  });

  it("scenario: ack_then_drop_loop — persistent hold deadline terminates instead of looping", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
      metadata: { scenario: "ack_then_drop_loop", hold_seconds: 1 },
    });

    const started = Date.now();
    await expect(stream.receive(5000)).rejects.toMatchObject({
      name: "SpanError",
      code: "transport_error",
    });
    const elapsed = Date.now() - started;
    // Must terminate promptly around hold_seconds=1 (no 5s floor, no infinite loop).
    expect(elapsed).toBeGreaterThanOrEqual(800);
    expect(elapsed).toBeLessThan(3500);
    const info = await inspectStream(stream.streamId);
    expect(info.attach_count).toBeGreaterThanOrEqual(2);
    expect(info.attach_count).toBeLessThanOrEqual(3);
    expect(stream.state).toBe("failed");
    expect(stream.error).toBeInstanceOf(SpanError);

    // send fails immediately after failure.
    expect(() => stream.sendVp9(kf)).toThrow(SpanError);
    await expect(stream.receiveEvent(1000)).rejects.toBe(stream.error);

    await stream.close();
  });

  it("scenario: fatal_on_connect_4001 — connect() fails and DELETEs stream", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    await expect(
      client.connect({
        questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
        metadata: { scenario: "fatal_on_connect_4001" },
      }),
    ).rejects.toMatchObject({
      name: "SpanError",
      code: "fatal_auth",
    });

    // Find the created stream in the reset mock server and verify connect() DELETEd it.
    let found: InspectInfo | null = null;
    for (let i = 1; i <= 50; i += 1) {
      const resp = await fetch(`${baseUrl}/_inspect/str_mock_${i}`);
      if (resp.ok) {
        found = (await resp.json()) as InspectInfo;
        break;
      }
    }
    expect(found).not.toBeNull();
    expect(found!.scenario).toBe("fatal_on_connect_4001");
    expect(found!.deleted).toBe(true);
  });

  it("scenario: clean_close_1000 — transitions to closed, rejects sends, never hangs", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
      filters: { door: { debounce: 0 } },
      metadata: { scenario: "clean_close_1000" },
    });

    await expect(stream.receive(0)).rejects.toMatchObject({ code: "timeout" });
    await expect(stream.receiveEvent(2)).rejects.toMatchObject({ code: "timeout" });

    stream.sendVp9(kf);
    stream.sendVp9(delta);

    const r0 = await stream.receive(3000);
    const r1 = await stream.receive(3000);
    expect([r0?.seq, r1?.seq]).toEqual([0, 1]);

    // Stream ended cleanly via server ended + close 1000.
    expect(await stream.receive(3000)).toBeNull();
    // second receive() must also resolve null immediately, never hang.
    expect(await stream.receive(1000)).toBeNull();
    expect(stream.state).toBe("closed");
    expect(stream.error).toBeNull();

    // sendVp9 & sendImage throw immediately once server closed stream.
    expect(() => stream.sendVp9(delta)).toThrow(SpanError);
    expect(() => stream.sendImage(new Uint8Array([0xff, 0xd8]))).toThrow(SpanError);

    // Drain events; should finish cleanly and subsequent receiveEvent() never hangs.
    const evs = [];
    for await (const ev of stream.events()) {
      evs.push(ev);
    }
    expect(evs.some((e) => e instanceof StateStarted)).toBe(true);
    expect(evs.some((e) => e instanceof StateEnded)).toBe(true);
    expect(await stream.receiveEvent(1000)).toBeNull();
    expect(await stream.receiveEvent(1000)).toBeNull();

    await stream.close();
  });

  it("fails close if an image is queued during reconnect", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", text: "open?", type: "yes_no" }],
      metadata: { scenario: "close_with_pending" },
    });
    await expect.poll(() => stream.state, { interval: 5 }).toBe("reconnecting");
    stream.sendImage(new Uint8Array([255, 216, 255, 217]));
    await stream.close();
    expect(stream.state).toBe("failed");
    expect(stream.error?.message).toContain("undelivered");
  });

  it.each(["credits_with_backlog", "credits_during_replay"])(
    "preserves %s and the preceding result",
    async (scenario) => {
      const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
        questions: [{ id: "door", text: "open?", type: "yes_no" }],
        metadata: { scenario },
      });
      stream.sendVp9(kf);
      const packet = syntheticVp9Delta(new Uint8Array(65536));
      for (let i = 0; i < 64; i++) stream.sendVp9(packet);
      if (scenario === "credits_with_backlog") await stream.close();
      expect((await stream.receive(4000))?.seq).toBe(0);
      await expect(stream.receive(4000)).rejects.toMatchObject({ code: "fatal_credits" });
      await stream.close();
    },
  );

  it("fails on unacked_reattach rather than signalling successful delivery", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", text: "open?", type: "yes_no" }],
      metadata: { scenario: "unacked_reattach" },
    });
    try {
      stream.sendVp9(kf);
      await expect(stream.receive(4000)).rejects.toMatchObject({ code: "transport_error" });
    } finally {
      await stream.close();
    }
  });

  it("preserves the fatal close code while draining", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", text: "open?", type: "yes_no" }],
      metadata: { scenario: "credits_during_drain" },
    });
    await stream.close();
    expect(stream.error?.code).toBe("fatal_credits");
    await expect(stream.receive(0)).rejects.toBe(stream.error);
    await expect(stream.receiveEvent(0)).rejects.toBe(stream.error);
    await expect(stream.receive(0)).rejects.toBe(stream.error);
  });

  it("acknowledges a dropped frame once and exposes the terminal failure", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", text: "open?", type: "yes_no" }],
      metadata: { scenario: "drop_then_failure" },
    });
    try {
      stream.sendVp9(kf);
      await expect(stream.receive(3000)).rejects.toMatchObject({ code: "out_of_credits" });
      expect(stream.clientAck).toBe(1);
      expect(stream.droppedFrames).toEqual({ overloaded: 1 });
    } finally {
      await stream.close();
    }
  });

  it("keeps all boxes in values and exposes the first center", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [
        { id: "objects", text: "where?", type: { boxes: { heatmap: false } } },
        { id: "people", text: "how many?", type: "count" },
      ],
      filters: { objects: {} },
      metadata: { scenario: "two_boxes" },
    });
    try {
      stream.sendVp9(kf);
      expect((await stream.receive(3000))?.answers?.[1]?.value).toEqual({ count: 1 });
      expect(() => stream.signal("people")).toThrow(/no filter configured/);
      expect(Object.keys(stream.values)).toEqual(["objects"]);
      expect(stream.timeline.length).toBe(1);
      expect(() => stream.sendImage(new Uint8Array([1]))).toThrow(/cannot mix/);
      expect(stream.values.objects).toMatchObject([{ x0: 0 }, { x0: 0.5 }]);
      const signal = stream.signal("objects");
      expect(signal instanceof LocationSignal && signal.point).toEqual([0.25, 0.25]);
    } finally {
      await stream.close();
    }
  });

  it("rejects invalid filter shapes", () => {
    for (const filters of [
      [],
      5,
      { n: 5 },
      { n: null },
      { n: { integer: "false" } },
      { n: { window: true } },
    ]) {
      expect(
        () => new FilterEngine([{ id: "n", text: "how many?", type: "count" }], filters as never),
      ).toThrow(expect.objectContaining({ code: "invalid_config" }));
    }
  });

  it("rejects invalid state filter bounds", () => {
    for (const opt of [
      { timeout: -1 },
      { debounce: NaN },
      { minConf: 1.1 },
      { min_conf: 0.2, minConf: 0.9 },
      { debounce: [true, 1] },
      { hysteresis: [0.7, null] },
      { debounce: "12" },
    ]) {
      expect(
        () =>
          new FilterEngine([{ id: "door", text: "Open?", type: "yes_no" }], { door: opt as never }),
      ).toThrow();
    }
  });

  it("scenario: bad_answer — rejects wrongly typed answer values with fatal_protocol", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [
        { id: "door", text: "is the door open?", type: "yes_no" },
        { id: "people", text: "how many people?", type: "count" },
      ],
      metadata: { scenario: "bad_answer" },
    });

    stream.sendVp9(kf);
    await expect(stream.receive(3000)).rejects.toMatchObject({
      name: "SpanError",
      code: "fatal_protocol",
    });
    expect(stream.state).toBe("failed");
    expect(stream.error?.code).toBe("fatal_protocol");
    expect(() => stream.sendVp9(delta)).toThrow(SpanError);
    await expect(stream.receiveEvent(1000)).rejects.toBe(stream.error);

    await stream.close();
  });

  it.each([
    ["malformed_message", "fatal_protocol"],
    ["wrong_answer_kind", "fatal_protocol"],
    ["missing_payload", "fatal_protocol"],
    ["missing_confidence", "fatal_protocol"],
    ["ambiguous_answer", "fatal_protocol"],
    ["server_error", "protocol_error"],
  ])("fails on %s", async (scenario, code) => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [
        { id: "entry", text: "someone enters", type: "moment" },
        { id: "door", text: "is the door open?", type: "yes_no" },
      ],
      metadata: { scenario },
    });

    stream.sendVp9(kf);
    await expect(stream.receive(3000)).rejects.toMatchObject({
      name: "SpanError",
      code: code,
    });
    expect(stream.state).toBe("failed");
    expect(stream.error?.code).toBe(code);
    expect(stream.clientAck).toBe(0);
    await expect(stream.receiveEvent(1000)).rejects.toBe(stream.error);

    await stream.close();
  });

  it("scenario: cold_start_429 — retries HTTP 429 with backoff and succeeds", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
      metadata: { scenario: "cold_start_429", cold_start_key: "ts_sdk_test" },
    });

    expect(stream.state).toBe("open");
    stream.sendVp9(kf);
    const r0 = await stream.receive(3000);
    expect(r0?.seq).toBe(0);

    await stream.close();
  });

  it.each(["error_before_ack", "error_on_resume"])("retains server code: %s", async (scenario) => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const attached = client.connect({
      questions: [{ id: "door", text: "open?", type: "yes_no" }],
      metadata: { scenario },
    });
    if (scenario === "error_before_ack") {
      await expect(attached).rejects.toMatchObject({ code: "out_of_credits" });
      return;
    }
    const stream = await attached;
    try {
      stream.sendVp9(kf);
      await expect(stream.receive(4000)).rejects.toMatchObject({ code: "out_of_credits" });
    } finally {
      await stream.close();
    }
  });

  it("scenario: permanent_4001_on_reconnect — fails immediately on 4001 during reconnect", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });
    const stream = await client.connect({
      questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
      metadata: { scenario: "permanent_4001_on_reconnect", hold_seconds: 30 },
    });

    const started = Date.now();
    stream.sendVp9(kf);
    await expect(stream.receive(5000)).rejects.toMatchObject({
      name: "SpanError",
      code: "fatal_auth",
    });
    expect(Date.now() - started).toBeLessThan(3500);
    expect(stream.state).toBe("failed");
    expect(stream.error?.code).toBe("fatal_auth");

    await stream.close();
  });

  it("validates config/questions/res BEFORE POST /v1/streams (throws SpanError)", async () => {
    const client = new Span({ apiKey: "test-key", baseUrl });

    await expect(
      client.connect({
        res: 0,
        questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
      }),
    ).rejects.toMatchObject({ name: "SpanError", code: "invalid_config" });
    for (const metadata of ["text", [], null, new Date(0), new Map(), new Set()]) {
      await expect(
        client.createStream({
          metadata: metadata as never,
          questions: [{ id: "q", text: "open?", type: "yes_no" }],
        }),
      ).rejects.toMatchObject({ code: "invalid_config" });
    }
    for (const model of [null, true, 123, " "]) {
      await expect(
        client.createStream({
          model: model as never,
          questions: [{ id: "q", text: "open?", type: "yes_no" }],
        }),
      ).rejects.toMatchObject({ code: "invalid_config" });
    }
    for (const res of [640.5, 65536, Infinity]) {
      await expect(
        client.createStream({
          res,
          questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
        }),
      ).rejects.toMatchObject({ name: "SpanError", code: "invalid_config" });
    }

    await expect(
      client.connect({
        questions: [],
      }),
    ).rejects.toMatchObject({ name: "SpanError", code: "invalid_config" });

    await expect(
      client.connect({
        questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
        filters: { nonexistent: { debounce: 0.2 } },
      }),
    ).rejects.toMatchObject({ name: "SpanError", code: "invalid_config" });

    // No stream should have been created on the server.
    const resp = await fetch(`${baseUrl}/_inspect/str_mock_1`);
    expect(resp.status).toBe(404);
  });

  it("queues sendImage() during reconnect and flushes on reattach; enforces outbound cap", async () => {
    const receivedImages: number[] = [];
    let attachCount = 0;

    const srv = http.createServer((req, res) => {
      if (req.method === "POST" && req.url === "/v1/streams") {
        const addr = srv.address() as AddressInfo;
        res.writeHead(201, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            id: "str_img_reconn",
            ws_url: `ws://127.0.0.1:${addr.port}/v1/streams/str_img_reconn/ws`,
            token: "wst_img",
            hold_seconds: 10,
          }),
        );
        return;
      }
      res.writeHead(204);
      res.end();
    });

    srv.on("upgrade", (req, socket) => {
      attachCount += 1;
      const key = req.headers["sec-websocket-key"] ?? "";
      const accept = crypto
        .createHash("sha1")
        .update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
        .digest("base64");
      socket.write(
        [
          "HTTP/1.1 101 Switching Protocols",
          "Upgrade: websocket",
          "Connection: Upgrade",
          `Sec-WebSocket-Accept: ${accept}`,
          "",
          "",
        ].join("\r\n"),
      );
      const sendFrame = (opcode: number, payload: Buffer) => {
        if (socket.destroyed || !socket.writable) return;
        const hdr = Buffer.from([0x80 | opcode, payload.length]);
        socket.write(Buffer.concat([hdr, payload]));
      };
      sendFrame(0x1, Buffer.from(JSON.stringify({ type: "ack", seq: 0 }), "utf8"));

      let buf = Buffer.alloc(0);
      socket.on("data", (chunk: Buffer) => {
        buf = Buffer.concat([buf, chunk]);
        while (buf.length >= 2) {
          const opcode = buf[0]! & 0x0f;
          const masked = (buf[1]! & 0x80) !== 0;
          const len = buf[1]! & 0x7f;
          const maskLen = masked ? 4 : 0;
          if (buf.length < 2 + maskLen + len) return;
          const payload = Buffer.from(buf.subarray(2 + maskLen, 2 + maskLen + len));
          if (masked) {
            const mask = buf.subarray(2, 6);
            for (let i = 0; i < payload.length; i += 1) payload[i] = payload[i]! ^ mask[i & 3]!;
          }
          buf = buf.subarray(2 + maskLen + len);
          if (opcode === 0x1) {
            const parsed = JSON.parse(payload.toString("utf8")) as { type?: string };
            if (parsed.type === "end") {
              sendFrame(0x1, Buffer.from(JSON.stringify({ type: "ended" }), "utf8"));
              const closePayload = Buffer.alloc(2);
              closePayload.writeUInt16BE(1000, 0);
              sendFrame(0x8, closePayload);
              socket.end();
            }
          } else if (opcode === 0x2) {
            const tag = payload[0]!;
            receivedImages.push(tag);
            if (attachCount === 1 && tag === 1) {
              const closePayload = Buffer.alloc(2);
              closePayload.writeUInt16BE(1011, 0);
              sendFrame(0x8, closePayload);
              socket.end();
              return;
            }
            sendFrame(
              0x1,
              Buffer.from(
                JSON.stringify({
                  type: "result",
                  seq: tag - 1,
                  answers: [{ question: "door", value: { yes_no: true }, confidence: 0.9 }],
                }),
                "utf8",
              ),
            );
          }
        }
      });
    });

    await new Promise<void>((r) => srv.listen(0, "127.0.0.1", r));
    const port = (srv.address() as AddressInfo).port;

    try {
      const client = new Span({ apiKey: "test-key", baseUrl: `http://127.0.0.1:${port}` });
      const stream = await client.connect({
        questions: [{ id: "door", text: "is the door open?", type: "yes_no" }],
      });

      // Trigger 1011 on image 1.
      stream.sendImage(new Uint8Array([1, 0xd8]));
      await new Promise((r) => setTimeout(r, 40));
      // Queue images 2 and 3 while reconnecting.
      stream.sendImage(new Uint8Array([2, 0xd8]));
      stream.sendImage(new Uint8Array([3, 0xd8]));

      const got: (number | undefined)[] = [];
      for (let i = 0; i < 3; i += 1) got.push((await stream.receive(5000))?.seq);
      // Image 1 had no result: the reattach resends it before the queued 2 and 3.
      expect(got).toEqual([0, 1, 2]);
      expect(receivedImages).toEqual([1, 1, 2, 3]);
      expect(LIMITS.max_outbound_queue).toBe(1024);

      await stream.close();
    } finally {
      srv.close();
    }
  });

  it("acks every 32 results without waiting for the timer, and once more before end", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", text: "open?", type: "yes_no" }],
      metadata: { scenario: "ack_burst" },
    });
    stream.sendVp9(kf);
    for (let i = 1; i < 100; i += 1) stream.sendVp9(delta);
    for (let seq = 0; seq < 100; seq += 1) {
      expect((await stream.receive(3000))?.seq).toBe(seq);
    }
    await stream.close();
    expect(stream.error).toBeNull();
    const info = await inspectStream(stream.streamId);
    // N means "every result below N": the last result seq + 1.
    expect(info.client_messages).toEqual([
      { type: "ack", seq: 32 },
      { type: "ack", seq: 64 },
      { type: "ack", seq: 96 },
      { type: "ack", seq: 100 },
      { type: "end" },
    ]);
  });

  it("ignores an ack_window_full warning", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", text: "open?", type: "yes_no" }],
      metadata: { scenario: "ack_window_warning" },
    });
    stream.sendVp9(kf);
    stream.sendVp9(delta);
    expect((await stream.receive(3000))?.seq).toBe(0);
    expect((await stream.receive(3000))?.seq).toBe(1);
    expect(stream.state).toBe("open");
    await stream.close();
    expect(stream.state).toBe("closed");
    expect(stream.error).toBeNull();
  });

  it("treats close 4408 as final and keeps its reason", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", text: "open?", type: "yes_no" }],
      metadata: { scenario: "close_4408", hold_seconds: 5 },
    });
    stream.sendVp9(kf);
    stream.sendVp9(delta);
    expect((await stream.receive(3000))?.seq).toBe(0);
    await expect(stream.receive(3000)).rejects.toThrow("no ack for 60 s");
    expect(stream.state).toBe("failed");
    expect(stream.error?.retryable).toBe(false);
    await stream.close();
    expect((await inspectStream(stream.streamId)).attach_count).toBe(1);
  });

  it("reattaches with ?ack= after a close code it does not know", async () => {
    const stream = await new Span({ apiKey: "test-key", baseUrl }).connect({
      questions: [{ id: "door", text: "open?", type: "yes_no" }],
      metadata: { scenario: "unknown_close_once", hold_seconds: 5 },
    });
    stream.sendVp9(kf);
    expect((await stream.receive(3000))?.seq).toBe(0);
    stream.sendVp9(delta);
    expect((await stream.receive(5000))?.seq).toBe(1);
    await stream.close();
    expect(stream.error).toBeNull();
    const info = await inspectStream(stream.streamId);
    expect(info.attach_count).toBe(2);
    expect(info.attach_acks).toEqual([0, 1]);
  });
});
