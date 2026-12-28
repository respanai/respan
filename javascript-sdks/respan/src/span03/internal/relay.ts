import { SpanError } from "../error.js";
import { parseServerMessage, LIMITS } from "../protocol.js";
import { attachWsUrl, openWebSocketAndAwaitAck } from "../transport.js";
import { BoundedQueue } from "../queue.js";
import { interruptible, maxSegment, type Packet } from "./input.js";
import { invalid, resultsFor, type Gateway, type Settings } from "./upload.js";
import type { Span } from "../api.js";

type RelayEvent = MessageEvent | { packet: Packet | undefined };

/** Retain only sizes, never payloads. Input credits are independent of result ACKs. */
export class InputWindow {
  readonly #units: number;
  readonly #bytes: number;
  readonly #sizes: number[] = [];
  #sent = 0;
  #used = 0;

  constructor({ input_window: units, input_window_bytes: bytes }: Record<string, unknown>) {
    if (units === undefined && bytes === undefined) {
      this.#units = 1;
      this.#bytes = maxSegment;
      return;
    }
    if (
      typeof units !== "number" ||
      !Number.isInteger(units) ||
      units < 1 ||
      units > 32 ||
      typeof bytes !== "number" ||
      !Number.isInteger(bytes) ||
      bytes < maxSegment ||
      bytes > 2 * maxSegment
    )
      invalid("Invalid relay input window");
    this.#units = units;
    this.#bytes = bytes;
  }
  get empty() {
    return !this.#sizes.length;
  }
  get full() {
    return this.#sizes.length === this.#units || this.#used === this.#bytes;
  }
  reserve(size: number) {
    if (!size || size > maxSegment) invalid("Invalid relay packet");
    if (this.full || this.#used + size > this.#bytes) return;
    this.#sizes.push(size);
    this.#used += size;
    return this.#sent++;
  }
  acknowledge(next: unknown) {
    const last = this.#sent - this.#sizes.length;
    if (
      typeof next !== "number" ||
      !Number.isSafeInteger(next) ||
      next <= last ||
      next > this.#sent
    )
      invalid("Invalid relay acknowledgement");
    for (const size of this.#sizes.splice(0, next - last)) this.#used -= size;
  }
}

function pack(packet: Packet, index: number) {
  const { bytes, pts, flags } = packet;

  const wire = new Uint8Array(17 + bytes.length);
  const header = new DataView(wire.buffer);
  header.setBigUint64(0, BigInt(index));
  header.setBigUint64(8, BigInt(pts));
  wire[16] = flags;
  wire.set(bytes, 17);
  return wire;
}

export async function* relay(
  client: Span,
  gateway: Gateway,
  settings: Settings,
  first: Packet,
  rest: AsyncGenerator<Packet>,
) {
  const { signal, model, res, questions, fps } = settings;
  const { encoding } = first;
  const decode = resultsFor(settings);
  const session = await interruptible(
    client.createStream({ questions, res, model }),
    signal,
    (created) => gateway.remove(created.id),
  );
  let ws: WebSocket | undefined;
  const inbox = new BoundedQueue<RelayEvent>(LIMITS.max_result_queue);
  let removed: Promise<void> | undefined;
  const stop = () => {
    inbox.close();
    ws?.close();
    removed ??= gateway.remove(session.id).catch(() => {});
  };
  signal.addEventListener("abort", stop, { once: true });
  try {
    signal.throwIfAborted();
    const url =
      attachWsUrl(session.ws_url, session.token, 0) +
      "&" +
      new URLSearchParams({ encoding, res: String(res), fps: String(fps) }).toString();
    const { socket, window } = await openWebSocketAndAwaitAck(
      url,
      gateway.handshake,
      (socket, ack, msg) => {
        if (ack !== 0 || msg.encoding !== encoding || msg.input_next !== 0)
          throw new SpanError("Gateway did not accept " + encoding, "unsupported_encoding");
        socket.addEventListener("message", (e) => inbox.push(e));
        socket.addEventListener("close", () =>
          inbox.close(new SpanError("Relay closed before ended", "transport_error")),
        );
        socket.addEventListener("error", () =>
          inbox.close(new SpanError("Relay transport error", "transport_error")),
        );
        return { socket, window: new InputWindow(msg) };
      },
      undefined,
      signal,
    );
    ws = socket;
    let pending: Packet | undefined = first;
    let reading = false,
      eof = false,
      endSent = false;
    for (;;) {
      signal.throwIfAborted();
      if (pending) {
        if (pending.encoding !== encoding) invalid("Source changed codec");
        const index = window.reserve(pending.bytes.length);
        if (index !== undefined) {
          ws.send(pack(pending, index));
          pending = undefined;
        }
      }
      // Keep at most one read ahead, including a packet waiting on byte credit.
      // The socket can still deliver results and errors while the camera stalls.
      if (!reading && !pending && !eof && !window.full) {
        reading = true;
        void rest.next().then(
          (part) => inbox.push({ packet: part.done ? undefined : part.value }),
          (error: unknown) =>
            inbox.close(
              error instanceof Error
                ? error
                : new SpanError("Source read failed", "capture_failed"),
            ),
        );
      }
      if (eof && window.empty && !endSent) {
        endSent = true;
        ws.send(JSON.stringify({ type: "end" }));
      }
      const event = await inbox.receive(gateway.timeout);
      signal.throwIfAborted();
      if (!event) return;
      if ("packet" in event) {
        reading = false;
        pending = event.packet;
        eof = !pending;
        continue;
      }
      if (typeof event.data !== "string") invalid("Expected a relay message");
      const msg = parseServerMessage(event.data);
      if (msg.type === "input_ack") {
        window.acknowledge(msg.next);
        continue;
      }
      const row = decode(event.data);
      if (row === "ended") {
        if (!endSent) invalid("Relay ended before source EOF");
        return;
      }
      if (row !== undefined) {
        ws.send(
          JSON.stringify({ type: "ack", seq: (typeof row === "object" ? row.seq : row) + 1 }),
        );
        if (typeof row === "object") yield row;
      }
    }
  } finally {
    signal.removeEventListener("abort", stop);
    stop();
    await removed;
  }
}
