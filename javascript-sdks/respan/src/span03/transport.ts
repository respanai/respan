import { SpanError } from "./error.js";
import { classifyCloseCode, parseServerMessage, validateAckSeq } from "./protocol.js";

export const MAX_WS_BUFFERED_BYTES = 16 * 1024 * 1024;
export function attachWsUrl(
  wsUrl: string,
  token: string,
  res: number,
  ack: number,
  imageBase?: number,
  imageElapsedMs = 0,
): string {
  const url = new URL(wsUrl);
  // Mutating url.searchParams would also re-encode opaque routing values.
  const routing = url.search
    .slice(1)
    .split("&")
    .filter((part) => {
      if (!part) return false;
      const raw = part.split("=", 1)[0]!;
      try {
        return !["res", "token", "ack", "image_base", "image_elapsed_ms"].includes(
          decodeURIComponent(raw),
        );
      } catch {
        return true;
      }
    });
  const session = new URLSearchParams({ token, ack: String(ack), res: String(res) });
  // An image stream always names its base, 0 included: the gateway then knows the images
  // that follow may be ones it already received.
  if (imageBase !== undefined) {
    session.set("image_base", String(imageBase));
    session.set("image_elapsed_ms", String(imageElapsedMs));
  }
  url.search = "?" + [...routing, session.toString()].join("&");
  return url.toString();
}

// Some WebSocket adapters expose HTTP status on upgrade failure.
// Standard browser events carry no status. Let their close code decide.
const fatalUpgradeCodes = new Map([
  [401, "fatal_auth"],
  [403, "fatal_auth"],
  [402, "fatal_credits"],
  [404, "fatal_not_found"],
  [409, "fatal_conflict"],
]);

function extractFatalHandshakeError(event: Event): SpanError | null {
  const messages: string[] = [];
  let status: number | undefined;
  const error: unknown = "error" in event ? event.error : null;
  const cause = error && typeof error === "object" && "cause" in error ? error.cause : null;
  for (const item of [event, error, cause]) {
    if (!item || typeof item !== "object") continue;
    const { status: value, statusCode, message, reason } = item as Record<string, unknown>;
    for (const n of [value, statusCode]) {
      if (typeof n === "number" && Number.isInteger(n)) status ??= n;
    }
    for (const text of [message, reason]) {
      if (typeof text === "string" && text.trim()) messages.push(text);
    }
  }
  const message = messages.join("; ");
  status ??= Number(
    /(?:^|HTTP(?:\/[\d.]+)?|status(?:\s+code)?|unexpected\s+server\s+response)\s*:?\s*(\d{3})\b/i.exec(
      message,
    )?.[1],
  );
  const code = fatalUpgradeCodes.get(status);
  return code ? new SpanError("WebSocket handshake HTTP " + status, code, status) : null;
}

export function backoffMs(attempt: number): number {
  return Math.min(200 * 2 ** (attempt - 1), 3000);
}

class PeerClosedBeforeAck extends SpanError {}

function createSocket(url: string): WebSocket {
  try {
    return new WebSocket(url);
  } catch {
    // Browser constructor errors can echo the signed attachment URL.
    throw new SpanError("WebSocket connect failed", "transport_error", undefined, true);
  }
}

export function openWebSocketAndAwaitAck<T>(
  url: string,
  timeoutMs: number,
  attach: (socket: WebSocket, ack: number, message: Record<string, unknown>) => T | Promise<T>,
  ws = createSocket(url),
  signal?: AbortSignal,
): Promise<T> {
  return new Promise((resolve, reject) => {
    let settled = false;

    const cleanup = () => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
      ws.removeEventListener("message", onMessage);
      ws.removeEventListener("close", onClose);
      ws.removeEventListener("error", onError);
    };

    const fail = (err: SpanError) => {
      if (settled) return;
      settled = true;
      cleanup();
      try {
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          ws.close(1000);
        }
      } catch {
        // ignore
      }
      reject(err);
    };

    const timer = setTimeout(
      () => {
        fail(new SpanError("WebSocket connect timed out", "transport_error", undefined, true));
      },
      Math.max(timeoutMs, 1),
    );

    const onMessage = (event: MessageEvent) => {
      if (typeof event.data !== "string") {
        return;
      }
      let msg: Record<string, unknown>;
      try {
        msg = parseServerMessage(event.data);
      } catch (err) {
        fail(
          err instanceof SpanError ? err : new SpanError(String(err), "fatal_protocol"),
        );
        return;
      }
      if (msg.type === "ack") {
        let initialAck: number;
        try {
          initialAck = validateAckSeq(msg);
        } catch (err) {
          fail(
            err instanceof SpanError ? err : new SpanError(String(err), "fatal_protocol"),
          );
          return;
        }
        if (settled) return;
        // Bind the stream synchronously. A second frame may arrive before the next microtask.
        cleanup();
        const rejectAttach = (err: unknown) =>
          fail(
            err instanceof SpanError
              ? err
              : new SpanError(String(err), "transport_error", undefined, true),
          );
        try {
          // Keep ownership until asynchronous replay has also succeeded.
          const attached = attach(ws, initialAck, msg);
          if (attached instanceof Promise) {
            attached.then(resolve, rejectAttach);
          } else {
            resolve(attached);
          }
        } catch (err) {
          rejectAttach(err);
        }
      } else if (msg.type === "ended") {
        fail(new SpanError("stream closed before initial ack", "closed"));
      } else if (msg.type === "error") {
        const errCode = typeof msg.code === "string" ? msg.code : "fatal_protocol";
        const errMsg = typeof msg.message === "string" ? msg.message : "server error";
        fail(new SpanError(errMsg, errCode));
      } else if (msg.type === "result") {
        fail(
          new SpanError(
            `expected initial ack from server, got '${String(msg.type)}'`,
            "fatal_protocol",
          ),
        );
      }
      // ignore unrecognized string message types while waiting for initial ack.
    };

    const onClose = (event: CloseEvent) => {
      const handshakeFatal = extractFatalHandshakeError(event);
      if (handshakeFatal !== null) {
        fail(handshakeFatal);
        return;
      }
      const action = classifyCloseCode(event.code);
      if (action === "clean_end") {
        fail(new PeerClosedBeforeAck(event.reason || "stream closed before initial ack", "closed"));
        return;
      }
      if (action === "reconnect") {
        fail(
          new SpanError(
            event.reason || `WebSocket closed with code ${event.code}`,
            "transport_error",
            undefined,
            true,
          ),
        );
        return;
      }
      fail(new SpanError(event.reason || `WebSocket closed with code ${event.code}`, action));
    };

    const onError = (event: Event) => {
      const handshakeFatal = extractFatalHandshakeError(event);
      if (handshakeFatal !== null) {
        fail(handshakeFatal);
      }
    };

    const onAbort = () => fail(new SpanError("Handshake canceled", "closed"));
    signal?.addEventListener("abort", onAbort, { once: true });
    if (signal?.aborted) return onAbort();
    ws.addEventListener("message", onMessage);
    ws.addEventListener("close", onClose);
    ws.addEventListener("error", onError);
  });
}

/** Retain the first drop's deadline until the stream advances or stays attached for a hold window. */
export class ReconnectController {
  private deadline: number | null = null;
  private attached = performance.now();
  private attempt = 0;
  private clientAck = 0;
  private serverAck = 0;
  #pending: WebSocket | null = null;
  private readonly abort = new AbortController();

  constructor(
    private readonly holdMs: number,
    private readonly timeoutMs: number,
  ) {}

  progress(client: number, server: number): void {
    if (client > this.clientAck || server > this.serverAck) this.deadline = null;
  }

  cancel(): void {
    this.abort.abort();
    try {
      this.#pending?.close(1000);
    } catch {
      /* Queue shutdown must still complete. */
    }
    this.#pending = null;
  }

  private delay(ms: number): Promise<void> {
    return new Promise((resolve) => {
      const done = () => {
        clearTimeout(timer);
        this.abort.signal.removeEventListener("abort", done);
        resolve();
      };
      const timer = setTimeout(done, Math.ceil(ms));
      this.abort.signal.addEventListener("abort", done, { once: true });
    });
  }

  deadlineFor(dropTime: number): number {
    return this.deadline === null || dropTime - this.attached >= this.holdMs
      ? dropTime + this.holdMs
      : this.deadline;
  }

  async resume(
    client: number,
    server: number,
    url: () => string,
    attach: (ws: WebSocket, ack: number) => void | Promise<void>,
    dropTime = performance.now(),
  ): Promise<boolean | "peer_closed"> {
    const deadline = this.deadlineFor(dropTime);
    if (this.deadline !== deadline) {
      this.deadline = deadline;
      this.attempt = 0;
      this.clientAck = client;
      this.serverAck = server;
    }
    while (!this.abort.signal.aborted && performance.now() < deadline) {
      this.attempt++;
      // Timers can wake before the monotonic clock reaches the scheduled instant.
      const retryAt = Math.min(deadline, performance.now() + backoffMs(this.attempt));
      while (!this.abort.signal.aborted) {
        const wait = retryAt - performance.now();
        if (wait <= 0) break;
        await this.delay(wait);
      }
      if (this.abort.signal.aborted) return false;
      const remaining = deadline - performance.now();
      if (remaining <= 0) break;
      const target = url();
      try {
        const socket = createSocket(target);
        this.#pending = socket;
        await openWebSocketAndAwaitAck(
          target,
          Math.min(this.timeoutMs, remaining),
          (ws, ack) => {
            if (this.abort.signal.aborted) {
              ws.close(1000);
              return;
            }
            return Promise.resolve(attach(ws, ack)).then(() => {
              this.attached = performance.now();
              this.progress(client, ack);
            });
          },
          socket,
        );
        return !this.abort.signal.aborted;
      } catch (err) {
        if (err instanceof SpanError) {
          if (err instanceof PeerClosedBeforeAck) return "peer_closed";
          if (err.code === "closed") return false;
          if (!err.retryable) throw err;
        }
      } finally {
        this.#pending = null;
      }
    }
    if (this.abort.signal.aborted) return false;
    throw new SpanError("failed to reconnect within hold_seconds", "transport_error");
  }
}
