import { StateEnded, type SignalEvent } from "./events.js";
import { SpanError } from "./error.js";
import { questionKind, type Question } from "./questions.js";
import { type VerifierContext } from "./signals/base.js";
import { type Signal } from "./signals/index.js";
import type { Timeline } from "./timeline.js";
import {
  DEFAULT_MODEL,
  type StreamState,
  TIMEOUTS_S,
  LIMITS,
  classifyCloseCode,
  type FrameResult,
  type AnswerValueKey,
  decodeMessage,
} from "./protocol.js";
import { packFrame } from "./vp9.js";
import { SendLog } from "./internal/send-log.js";
import { deliverVerified, type FilterEngine } from "./filters.js";
import { MAX_WS_BUFFERED_BYTES, attachWsUrl, ReconnectController } from "./transport.js";
import { BoundedQueue } from "./queue.js";

interface StreamMetadata {
  id: string;
  wsUrl: string;
  res: number;
  token: string;
  holdSeconds: number;
  questions?: Question[];
  verifierContext?: VerifierContext;
  model?: string;
  engine: FilterEngine;
  initialServerAck?: number;
  wsConnectTimeoutMs?: number;
  endDrainTimeoutMs?: number;
}

export class Stream {
  readonly streamId: string;
  private readonly filterEngine: FilterEngine;
  private readonly questionKinds = new Map<string, AnswerValueKey>();
  readonly #meta: StreamMetadata;
  #ws: WebSocket;
  private readonly log = new SendLog();
  private readonly results = new BoundedQueue<FrameResult>(LIMITS.max_result_queue);
  private readonly notifications = new BoundedQueue<SignalEvent>(
    LIMITS.max_event_queue,
    (event) => event instanceof StateEnded,
  );
  private readonly pendingImages: Uint8Array[] = [];
  private ackTimer: ReturnType<typeof setInterval> | null = null;
  private deliveryTimer: ReturnType<typeof setTimeout> | null = null;
  private lastSentAck = 0;
  private _state: StreamState = "open";
  private _error: SpanError | null = null;
  private readonly retry: ReconnectController;
  private drainResolve: (() => void) | null = null;
  private pendingFatal: SpanError | null = null;
  private closePromise: Promise<void> | null = null;
  private readonly endDrainTimeoutMs: number;

  constructor(
    private readonly cleanup: () => Promise<void>,
    meta: StreamMetadata,
    ws: WebSocket,
  ) {
    this.streamId = meta.id;
    this.#meta = meta;
    this.#ws = ws;

    this.retry = new ReconnectController(
      (meta.holdSeconds || 1) * 1000,
      meta.wsConnectTimeoutMs ?? TIMEOUTS_S.ws_connect * 1000,
    );
    this.endDrainTimeoutMs = meta.endDrainTimeoutMs ?? TIMEOUTS_S.end_drain * 1000;
    this.filterEngine = meta.engine;
    for (const q of meta.questions ?? []) {
      this.questionKinds.set(q.id, questionKind(q));
    }
    if (meta.initialServerAck !== undefined && meta.initialServerAck > 0) {
      this.log.replay.applyServerAck(meta.initialServerAck);
    }
    this.bindSocket(ws);
    this.ackTimer = setInterval(() => this.acknowledge(), TIMEOUTS_S.ack_interval * 1000);
    this.ackTimer.unref?.();
  }

  get state(): StreamState {
    return this._state;
  }

  get error(): SpanError | null {
    return this._error;
  }

  get timeline(): Timeline {
    return this.filterEngine.timeline;
  }

  get serverAck(): number {
    return this.log.replay.serverAck;
  }

  private readonly drops = new Map<string, number>();

  /** Cumulative image drops reported by ingress, grouped by reason. */
  get droppedFrames(): Readonly<Record<string, number>> {
    return Object.fromEntries(this.drops);
  }

  get clientAck(): number {
    return this.log.replay.clientAck;
  }

  /** Snapshot of current filtered values per question (`stream.values`). */
  get values(): Record<string, unknown> {
    return this.filterEngine.values;
  }

  private assertSendable(): void {
    if (this._state === "failed") {
      throw this._error ?? new SpanError("stream has failed", "transport_error");
    }
    if (this._state === "closed" || this._state === "closing") {
      throw new SpanError("stream is closed", "closed");
    }
    if (this.#ws.readyState === WebSocket.OPEN && this.#ws.bufferedAmount > MAX_WS_BUFFERED_BYTES) {
      throw new SpanError(
        "WebSocket send buffer full (backpressure)",
        "backpressure",
        undefined,
        true,
      );
    }
  }

  sendVp9(vp9: Uint8Array, tMs?: number): number {
    this.assertSendable();
    const live = this._state === "open" && this.#ws.readyState === WebSocket.OPEN;
    return this.log.vp9(
      vp9,
      live ? (seq, ms) => this.#ws.send(packFrame(seq, vp9, ms)) : "buffered",
      tMs,
    );
  }

  /**
   * Push one encoded image to an image-capable gateway.
   *
   * Skips local VP9 header validation so the edge container transcodes frames to VP9.
   * Frames sent during a reconnect are queued (bounded by `LIMITS.max_outbound_queue`)
   * and flushed in FIFO order upon reattach.
   */
  sendImage(imageBytes: Uint8Array): number {
    this.assertSendable();
    if (imageBytes.byteLength === 0) {
      throw new SpanError("image payload must not be empty", "invalid_config");
    }
    const live =
      this._state === "open" &&
      this.#ws.readyState === WebSocket.OPEN &&
      this.pendingImages.length === 0;
    if (!live && this.pendingImages.length >= LIMITS.max_outbound_queue) {
      throw new SpanError(
        "outbound image queue full (backpressure)",
        "backpressure",
        undefined,
        true,
      );
    }
    return this.log.image(() => {
      if (live) {
        // A copy: the caller may reuse its buffer before a resend needs it.
        const image = new Uint8Array(imageBytes);
        this.log.images.recordSent(image);
        this.#ws.send(image);
      } else this.pendingImages.push(new Uint8Array(imageBytes));
    });
  }

  receive(timeoutMs?: number): Promise<FrameResult | null> {
    return this.results.receive(timeoutMs);
  }

  receiveEvent(timeoutMs?: number): Promise<SignalEvent | null> {
    return this.notifications.receive(timeoutMs);
  }

  async *events(): AsyncGenerator<SignalEvent, void, void> {
    while (true) {
      const ev = await this.receiveEvent();
      if (ev === null) return;
      yield ev;
    }
  }

  async close(opts?: { drainTimeoutMs?: number }): Promise<void> {
    if (this.closePromise !== null) {
      return this.closePromise;
    }
    this.closePromise = this.doClose(opts?.drainTimeoutMs ?? this.endDrainTimeoutMs);
    return this.closePromise;
  }

  private async doClose(drainTimeoutMs: number): Promise<void> {
    this.clearDeliveryTimer();
    this.retry.cancel();

    if (
      this._state === "reconnecting" &&
      (this.pendingImages.length > 0 || this.log.replay.hasPending)
    ) {
      this.transitionFailed(
        new SpanError("closed with undelivered frames", "transport_error"),
      );
    }
    if (this._state === "open" || this._state === "reconnecting") {
      const attached = this._state === "open";
      this._state = "closing";
      if (attached) {
        await new Promise<void>((resolve) => {
          const done = () => {
            this.drainResolve = null;
            resolve();
          };
          this.drainResolve = done;
          let failure = "stream drain timed out";
          try {
            if (this.#ws.readyState === WebSocket.OPEN) {
              this.acknowledge();
              this.#ws.send(JSON.stringify({ type: "end" }));
            }
          } catch {
            // A failed send may race pending result and close events on this socket.
            drainTimeoutMs = Math.min(drainTimeoutMs, 100);
            failure = "failed to send end";
          }
          if (this.drainResolve === done) {
            const deadline = performance.now() + Math.max(0, drainTimeoutMs);
            this.watchDelivery(
              this.#ws,
              () => deadline,
              () => this.pendingFatal ?? new SpanError(failure, "transport_error"),
            );
          }
        });
      }
    }
    this.transitionClosed();
    await this.cleanup().catch(() => {});
  }

  private closeSocket(): void {
    try {
      if (this.#ws.readyState === WebSocket.OPEN || this.#ws.readyState === WebSocket.CONNECTING) {
        this.#ws.close(1000);
      }
    } catch {
      // The socket may have closed during shutdown.
    }
  }

  private acknowledge(): void {
    if (this._state !== "open" && this._state !== "closing") return;
    const seq = this.clientAck;
    if (seq <= this.lastSentAck || this.#ws.readyState !== WebSocket.OPEN) return;
    try {
      this.#ws.send(JSON.stringify({ type: "ack", seq }));
      this.lastSentAck = seq;
    } catch {
      // A peer close can race this write. Keep the cursor for the next tick or attach.
    }
  }

  private clearAckTimer(): void {
    if (this.ackTimer !== null) {
      clearInterval(this.ackTimer);
      this.ackTimer = null;
    }
  }

  private transitionClosed(): void {
    if (this._state === "closed" || this._state === "failed") {
      return;
    }
    if (this.pendingImages.length) {
      this.transitionFailed(
        new SpanError("closed with undelivered frames", "transport_error"),
      );
      return;
    }
    this._state = "closed";
    this.retry.cancel();
    this.closeSocket();
    this.finishDelivery(null);
  }

  private transitionFailed(err: SpanError): void {
    if (this._state === "closed" || this._state === "failed") return;
    this._state = "failed";
    this._error = err;
    this.retry.cancel();
    this.closeSocket();
    this.finishDelivery(err);
  }

  private finishDelivery(error: SpanError | null): void {
    this.clearAckTimer();
    this.clearDeliveryTimer();
    this.pendingImages.length = 0;
    this.log.finish();
    this.notifications.close(error, this.filterEngine.finish("stream_ended"));
    this.results.close(error);
    this.drainResolve?.();
  }

  signal(id: string): Signal {
    const signal = this.filterEngine.getSignal(id);
    if (!signal) {
      const message = this.questionKinds.has(id)
        ? "no filter configured for question "
        : "unknown question ";
      throw new SpanError(message + id, "invalid_config");
    }
    return signal;
  }

  private async handleServerText(raw: string): Promise<void> {
    try {
      const msg = decodeMessage(raw, this.questionKinds);
      if (msg.type === "ack") {
        this.log.replay.applyServerAck(msg.seq);
        this.retry.progress(this.log.replay.clientAck, this.log.replay.serverAck);
      } else if (msg.type === "dropped") {
        if (msg.seq !== undefined) {
          if (msg.seq < this.log.replay.clientAck) return;
          this.log.replay.recordResultReceived(msg.seq);
          this.retry.progress(this.log.replay.clientAck, this.log.replay.serverAck);
        }
        this.drops.set(msg.reason, (this.drops.get(msg.reason) ?? 0) + msg.count);
      } else if (msg.type === "result") {
        const { seq, client_seq: input } = msg;
        if (seq < this.log.replay.clientAck) return;
        if (input !== undefined && !this.log.images.answered(input)) {
          // An image resent after a reconnect, answered twice by an older gateway.
          this.log.replay.recordResultReceived(seq);
          this.retry.progress(this.log.replay.clientAck, this.log.replay.serverAck);
          return;
        }
        const result: FrameResult = {
          ...msg,
          t: this.log.resultTime(input ?? seq),
        };
        const context = this.#meta.verifierContext ?? {
          weight: this.#meta.model ?? DEFAULT_MODEL,
          ask: async () => {
            throw new SpanError(
              "question verification needs a verifierContext with ask()",
              "invalid_config",
            );
          },
        };
        // A stale end can commit before the replacement verifier suspends or fails.
        await this.filterEngine[deliverVerified](result, context, (event) =>
          this.notifications.push(event),
        );
        if (this._state === "failed" || this._state === "closed") return;
        this.log.replay.recordResultReceived(seq);
        this.retry.progress(this.log.replay.clientAck, this.log.replay.serverAck);
        this.results.push(result);
      } else if (msg.type === "ended") {
        this.transitionClosed();
      } else if (msg.type === "error") {
        this.transitionFailed(new SpanError(msg.message, msg.code));
      } else {
        // forward-compatible — ignore valid JSON objects with unrecognized string type.
        return;
      }
      if (this.clientAck - this.lastSentAck >= LIMITS.ack_every_results) this.acknowledge();
    } catch (err) {
      this.transitionFailed(
        err instanceof SpanError ? err : new SpanError(String(err), "fatal_protocol"),
      );
    }
  }

  private clearDeliveryTimer(): void {
    if (this.deliveryTimer !== null) clearTimeout(this.deliveryTimer);
    this.deliveryTimer = null;
  }

  private watchDelivery(
    ws: WebSocket,
    deadline: () => number,
    failure: () => SpanError,
  ): void {
    this.clearDeliveryTimer();
    const schedule = () => {
      // Browser timers can wake early or wrap delays larger than a signed 32-bit integer.
      const delay = Math.max(0, Math.ceil(deadline() - performance.now()));
      this.deliveryTimer = setTimeout(
        () => {
          if (ws !== this.#ws) return;
          if (performance.now() < deadline()) return schedule();
          this.transitionFailed(failure());
        },
        Math.min(delay, 2_147_483_647),
      );
    };
    schedule();
  }

  private bindSocket(ws: WebSocket): void {
    this.clearDeliveryTimer();
    // Keep messages and socket closure ordered while an async verifier is running.
    let pending = Promise.resolve();
    let backlog = 0;
    ws.addEventListener("message", (event) => {
      if (ws !== this.#ws || this._state === "failed" || this._state === "closed") return;
      if (backlog >= LIMITS.max_result_queue) {
        this.transitionFailed(new SpanError("verification backlog exceeded", "queue_full"));
        return;
      }
      backlog++;
      pending = pending.then(async () => {
        backlog--;
        if (ws !== this.#ws || this._state === "closed" || this._state === "failed") {
          return;
        }
        if (typeof event.data !== "string") {
          return;
        }
        await this.handleServerText(event.data);
      });
    });

    ws.addEventListener("close", (event) => {
      if (ws !== this.#ws || this._state === "failed" || this._state === "closed") return;
      const action = classifyCloseCode(event.code);
      const fatal =
        action === "reconnect" || action === "clean_end"
          ? null
          : new SpanError(event.reason || "WebSocket closed with code " + event.code, action);
      this.pendingFatal = fatal;
      // A verifier can still be pending when the socket drops. Delivery and
      // reattachment share the budget measured from the drop itself.
      const dropTime = performance.now();
      if (this._state !== "closing") {
        // A queued result can advance the ACK and retire an earlier retry window.
        const deadline =
          action === "reconnect"
            ? () => this.retry.deadlineFor(dropTime)
            : () => dropTime + this.endDrainTimeoutMs;
        this.watchDelivery(
          ws,
          deadline,
          () =>
            fatal ?? new SpanError("delivery stalled after socket close", "transport_error"),
        );
      }
      void pending.then(() => {
        if (ws !== this.#ws) {
          return;
        }
        this.clearDeliveryTimer();
        if (this._state === "closed" || this._state === "failed") {
          return;
        }
        if (action === "clean_end") {
          // An explicit ended message has already finalized the stream above.
          if (this.log.replay.hasPending) {
            this.transitionFailed(
              new SpanError("closed with undelivered frames", "transport_error"),
            );
            return;
          }
          this.transitionClosed();
          return;
        }
        if (action === "reconnect") {
          if (this._state === "closing") {
            this.transitionFailed(
              new SpanError("WebSocket closed during drain", "transport_error"),
            );
            return;
          }
          void this.reconnect(dropTime);
          return;
        }
        if (fatal) this.transitionFailed(fatal);
      });
    });
  }

  private async reconnect(dropTime: number): Promise<void> {
    if (this._state !== "open") return;
    this._state = "reconnecting";

    try {
      const attached = await this.retry.resume(
        this.log.replay.clientAck,
        this.log.replay.serverAck,
        () =>
          attachWsUrl(
            this.#meta.wsUrl,
            this.#meta.token,
            this.#meta.res,
            this.log.replay.clientAck,
            this.log.images.imageBase(),
            this.log.elapsedMs(),
          ),
        (ws, ack) => this.replayOn(ws, ack),
        dropTime,
      );
      if (attached === "peer_closed" && this.log.replay.hasPending) {
        this.transitionFailed(
          new SpanError("closed with undelivered frames", "transport_error"),
        );
      } else if (attached !== true && this._state === "reconnecting") {
        this.transitionClosed();
      }
    } catch (err) {
      this.transitionFailed(
        err instanceof SpanError ? err : new SpanError(String(err), "transport_error"),
      );
    }
  }

  private async replayOn(ws: WebSocket, initialAck: number): Promise<void> {
    const frames = this.log.replay.resume(initialAck);
    const previous = this.#ws;
    this.#ws = ws;
    this.bindSocket(ws);
    try {
      for (const frame of frames) {
        ws.send(packFrame(frame.seq, frame.vp9, frame.tMs));
      }
      // From the image_base the attach named: the gateway skips those it received.
      for (const image of this.log.images.unanswered()) ws.send(image);
      while (this.pendingImages.length) {
        // Kept before the write: one lost with this socket is resent on the next.
        const image = this.pendingImages.shift()!;
        this.log.images.recordSent(image);
        ws.send(image);
      }
    } catch (err) {
      // Keep the listener attached briefly for any result or fatal close racing this write.
      await new Promise((resolve) => setTimeout(resolve, 100));
      if (this._state !== "reconnecting") return;
      if (this.pendingFatal) {
        this.transitionFailed(this.pendingFatal);
        return;
      }
      this.#ws = previous;
      throw err;
    }

    this._state = "open";
  }
}
