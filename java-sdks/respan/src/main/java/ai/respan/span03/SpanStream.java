package ai.respan.span03;

import java.net.http.HttpClient;
import java.net.http.WebSocket;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;

import static ai.respan.span03.WebSocketTransport.*;

/**
 * Thread-safe Span-03 v2 live WebSocket stream with explicit connection state machine,
 * background event loop, bidirectional acks, keyframe-aligned VP9 replay buffer,
 * zero-duplicate reconnect replay, persistent {@code hold_seconds} deadline,
 * strict server message validation, bounded queues, and integrated {@link FilterEngine}.
 */
public final class SpanStream implements AutoCloseable {
    static final int MAX_RESULT_QUEUE = 1024;
    static final int MAX_EVENT_QUEUE = 1024;
    static final int MAX_OUTBOUND_QUEUE = 1024;
    private static final int WATCH_READ_AHEAD = 8;
    static final long ACK_INTERVAL_SECONDS = 1L;
    static final int ACK_EVERY_RESULTS = 32;
    static final long END_DRAIN_TIMEOUT_SECONDS = 5L;

    private static final long ACK_INTERVAL_NANOS = TimeUnit.SECONDS.toNanos(ACK_INTERVAL_SECONDS);

    /**
     * Canonical Span-03 v2 client connection state machine states ({@code spec/protocol/state_machine.json}).
     */
    public enum State {
        CONNECTING("connecting"),
        OPEN("open"),
        RECONNECTING("reconnecting"),
        CLOSING("closing"),
        CLOSED("closed"),
        FAILED("failed");

        private final String wireName;

        State(String wireName) {
            this.wireName = wireName;
        }

        public String wireName() {
            return wireName;
        }
    }

    private final SpanClient client;
    private final HttpClient http;
    private final Protocol.CreateStreamResponse created;
    private final int res;

    private final Object stateLock = new Object();
    private final Map<String, Long> droppedFrames = new java.util.HashMap<>();
    private final SendLog log = new SendLog();
    private final Map<String, Protocol.Kind> kinds = new java.util.HashMap<>();
    private final FilterEngine engine;
    private int outboundQueued;
    private Double maxFps;
    private Long lastPacedNanos;
    private volatile State state = State.OPEN;
    private volatile SpanException lastError;
    private final Writer writer = new Writer();
    private volatile long endDeadlineNanos;
    private volatile boolean closeInitiated;
    private boolean awaitingReattach; // Guarded by stateLock.
    private volatile boolean workerExited;

    private final Object closeMonitor = new Object();
    private final CountDownLatch closeCompleteLatch = new CountDownLatch(1);
    private final LinkedBlockingQueue<LoopEvent> loopQueue = new LinkedBlockingQueue<>();
    private final DeliveryQueue<Protocol.FrameResult> results = new DeliveryQueue<>(MAX_RESULT_QUEUE);
    private final DeliveryQueue<FilterEngine.StreamEvent> notifications =
            new DeliveryQueue<>(MAX_EVENT_QUEUE, FilterEngine.StreamEvent.StateEnded.class::isInstance);

    private final Thread workerThread;

    private void validateAnswerKinds(Protocol.FrameResult frame) {
        for (Protocol.Answer answer : frame.answers()) {
            Protocol.Kind expected = kinds.get(answer.question());
            if (expected != null && expected != answer.kind()) {
                throw new SpanException(SpanException.ErrorCode.PROTOCOL,
                        "unexpected answer kind for question " + answer.question());
            }
        }
    }

    private SpanStream(
            SpanClient client,
            HttpClient http,
            Protocol.CreateStreamResponse created,
            Protocol.StreamConfig config,
            FilterEngine engine,
            Attachment initial
    ) {
        this.client = client;
        this.http = http;
        this.created = created;
        this.res = config.res();
        this.engine = engine;
        for (var q : config.questions()) kinds.put(q.id(), q.kind());
        this.log.replay.applyServerAck(initial.ack());
        this.workerThread = new Thread(new WsSession(initial), "respan-ws-" + created.id());
        this.workerThread.setDaemon(true);
    }

    static SpanStream attach(
            SpanClient client,
            HttpClient http,
            Protocol.CreateStreamResponse created,
            Protocol.StreamConfig config,
            FilterEngine engine
    ) {
        String url = buildWsAttachUrl(created.wsUrl(), created.token(), config.res(), 0L, null, 0L);
        Attachment attachment = connectAndAwaitAck(http, url, System.nanoTime() + SpanClient.WS_CONNECT_TIMEOUT.toNanos(), false);
        return start(client, http, created, config, engine, attachment);
    }

    // Transfer a fully acknowledged connection to its worker, including staged callbacks.
    static SpanStream start(SpanClient client, HttpClient http, Protocol.CreateStreamResponse created,
                                 Protocol.StreamConfig config, FilterEngine engine, Attachment attachment) {
        try {
            SpanStream stream = new SpanStream(client, http, created, config, engine, attachment);
            attachment.listener().bindTarget(stream.loopQueue);
            stream.workerThread.start();
            return stream;
        } catch (RuntimeException | Error failure) {
            attachment.discard();
            throw failure;
        }
    }

    public String streamId() {
        return created.id();
    }

    /**
     * Current connection state machine state.
     */
    public State state() {
        return state;
    }

    /**
     * Terminal error if the stream entered {@link State#FAILED}, or empty otherwise.
     */
    public Optional<SpanException> lastError() {
        return Optional.ofNullable(lastError);
    }

    public void setMaxFps(Double maxFps) {
        if (maxFps != null && (!Double.isFinite(maxFps) || maxFps <= 0.0)) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                    "maxFps must be finite and > 0, got " + maxFps);
        }
        synchronized (stateLock) {
            this.maxFps = maxFps;
        }
    }

    public boolean shouldSend() {
        synchronized (stateLock) {
            return checkPacingLocked();
        }
    }

    /**
     * Push one raw VP9 frame (frame 0 must be a keyframe).
     *
     * <p>Never drops already-encoded VP9 frames due to {@code maxFps} pacing (call {@link #shouldSend()}
     * before encoding instead). Sequence assignment and outbound queueing occur atomically under the
     * same lock so concurrent callers never emit out-of-order frames on the wire.
     *
     * @return Assigned sequence number.
     */
    public long sendVp9(byte[] vp9Bytes) {
        synchronized (stateLock) {
            return sendVp9(vp9Bytes, log.nextTimestamp());
        }
    }

    public long sendVp9(byte[] vp9Bytes, long tMs) {
        synchronized (stateLock) {
            ensureSendableLocked();
            if (outboundQueued >= MAX_OUTBOUND_QUEUE) {
                throw new SpanException(
                        SpanException.ErrorCode.TRANSPORT,
                        "outbound queue full (max " + MAX_OUTBOUND_QUEUE + ")"
                );
            }
            var frame = log.vp9(vp9Bytes, tMs);
            lastPacedNanos = System.nanoTime();
            outboundQueued++;
            loopQueue.offer(new SendVp9(frame));
            return frame.seq();
        }
    }

    /**
     * Push one raw JPEG/PNG/WebP image frame to an ingress edge transcoder (e.g. {@code span-ingress}).
     *
     * <p>Skips local VP9 header validation and forwards raw image bytes directly.
     */
    public OptionalLong sendImage(byte[] imageBytes) {
        if (imageBytes == null || imageBytes.length == 0) {
            throw new SpanException(SpanException.ErrorCode.INVALID_CONFIG,
                    "image payload must not be empty");
        }
        byte[] copy = Arrays.copyOf(imageBytes, imageBytes.length);
        synchronized (stateLock) {
            ensureSendableLocked();
            if (!checkPacingLocked()) {
                return OptionalLong.empty();
            }
            if (outboundQueued >= MAX_OUTBOUND_QUEUE) {
                throw new SpanException(
                        SpanException.ErrorCode.TRANSPORT,
                        "outbound queue full (max " + MAX_OUTBOUND_QUEUE + ")"
                );
            }
            long seq = log.image();
            lastPacedNanos = System.nanoTime();
            outboundQueued++;
            loopQueue.offer(new SendImage(copy));
            return OptionalLong.of(seq);
        }
    }

    // A single watch producer may read ahead, but must not fill the low-level
    // queue with hundreds of potentially multi-megabyte images.
    void awaitWatchCapacity(java.util.function.BooleanSupplier stopped) throws java.io.InterruptedIOException {
        synchronized (stateLock) {
            while (outboundQueued >= WATCH_READ_AHEAD && !stopped.getAsBoolean()) {
                ensureSendableLocked();
                try { stateLock.wait(100); }
                catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new java.io.InterruptedIOException("watch interrupted");
                }
            }
        }
    }

    /**
     * Read a result. Zero polls, negative waits indefinitely. Empty means clean end.
     * @throws SpanException on timeout, terminal failure or RESULT_OVERFLOW (read again for retained results)
     */
    public Optional<Protocol.FrameResult> receiveResult(long timeoutMs) {
        return results.receive(timeoutMs);
    }

    /** Same timeout and end semantics as {@link #receiveResult(long)}. */
    public Optional<FilterEngine.StreamEvent> receiveEvent(long timeoutMs) {
        return notifications.receive(timeoutMs);
    }

    public Map<String, Object> values() {
        synchronized (engine) {
            return engine.values();
        }
    }

    public String valuesJson() {
        synchronized (engine) {
            return engine.valuesJson();
        }
    }

    public List<FilterEngine.StreamEvent> events() {
        synchronized (engine) {
            return engine.events();
        }
    }

    public String eventsJson() {
        synchronized (engine) {
            return engine.eventsJson();
        }
    }

    public String timelineText() {
        synchronized (engine) {
            return engine.timelineText();
        }
    }

    public long serverAck() {
        synchronized (stateLock) {
            return log.replay.serverAck();
        }
    }

    /** Cumulative ingress image drops by reason. */
    public Map<String, Long> droppedFrames() {
        synchronized (stateLock) {
            return Map.copyOf(droppedFrames);
        }
    }

    public long clientAck() {
        synchronized (stateLock) {
            return log.replay.clientAck();
        }
    }

    /**
     * Gracefully send {@code {"type":"end"}}, drain {@code ended}, finalize active states,
     * and delete the stream. Concurrent {@code close()} calls block until the first completes
     * its {@code DELETE /v1/streams/{id}}.
     */
    @Override
    public void close() {
        CountDownLatch done = new CountDownLatch(1);
        boolean initiator;
        synchronized (stateLock) {
            if (closeInitiated) {
                initiator = false;
            } else {
                endDeadlineNanos = System.nanoTime() + TimeUnit.SECONDS.toNanos(END_DRAIN_TIMEOUT_SECONDS);
                closeInitiated = true;
                writer.beginDrain(endDeadlineNanos - TimeUnit.MILLISECONDS.toNanos(200));
                if (awaitingReattach) workerThread.interrupt();
                initiator = true;
                if (state != State.CLOSED && state != State.FAILED) {
                    state = State.CLOSING;
                }
                synchronized (closeMonitor) {
                    if (!workerExited) {
                        loopQueue.offer(new SendEnd(done));
                        closeMonitor.notifyAll();
                    } else {
                        done.countDown();
                    }
                }
            }
        }
        boolean interrupted = Thread.interrupted();
        try {
            if (!initiator) {
                while (closeCompleteLatch.getCount() > 0) {
                    try {
                        closeCompleteLatch.await();
                    } catch (InterruptedException e) {
                        interrupted = true;
                    }
                }
                return;
            }
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(END_DRAIN_TIMEOUT_SECONDS + 1L);
            while (done.getCount() > 0) {
                try {
                    if (done.await(deadline - System.nanoTime(), TimeUnit.NANOSECONDS)) break;
                    failStream(new SpanException(SpanException.ErrorCode.TRANSPORT, "stream drain timed out"));
                    workerThread.interrupt();
                    break;
                } catch (InterruptedException e) {
                    interrupted = true;
                }
            }
            deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
            while (workerThread.isAlive() && deadline - System.nanoTime() > 0) {
                try {
                    TimeUnit.NANOSECONDS.timedJoin(workerThread, deadline - System.nanoTime());
                } catch (InterruptedException e) {
                    interrupted = true;
                }
            }
            if (workerThread.isAlive()) {
                failStream(new SpanException(SpanException.ErrorCode.TRANSPORT,
                        "worker did not exit during close"));
                results.close(lastError, List.of());
                notifications.close(lastError, List.of());
            }
            try {
                client.deleteStreamBestEffort(created.id());
            } catch (RuntimeException ignored) {
                // Best-effort cleanup on close.
            }
        } finally {
            if (initiator) {
                transitionClosed();
                closeCompleteLatch.countDown();
            }
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    private void ensureSendableLocked() {
        if (state == State.FAILED) {
            SpanException err = lastError;
            if (err != null) {
                throw err;
            }
            throw new SpanException(SpanException.ErrorCode.CLOSED, "stream has failed");
        }
        if (state == State.CLOSING || state == State.CLOSED || closeInitiated) {
            throw new SpanException(SpanException.ErrorCode.CLOSED, "stream is closed");
        }
    }

    private boolean isStopping() {
        State s = state;
        return closeInitiated || s == State.CLOSING || s == State.CLOSED || s == State.FAILED;
    }

    private boolean checkPacingLocked() {
        if (maxFps == null || lastPacedNanos == null) {
            return true;
        }
        double elapsedS = (System.nanoTime() - lastPacedNanos) / 1e9;
        return elapsedS >= (1.0 / maxFps) - 1e-6;
    }

    private void transitionClosed() {
        synchronized (stateLock) {
            if (state != State.FAILED) {
                state = State.CLOSED;
            }
        }
    }

    private void transitionState(State next) {
        synchronized (stateLock) {
            if (state != State.CLOSED && state != State.FAILED && !closeInitiated) {
                state = next;
            }
        }
    }

    private void failStream(SpanException err) {
        synchronized (stateLock) {
            if (state == State.FAILED) return;
            lastError = err;
            state = State.FAILED;
        }
    }

    /** Owns one active attachment and its reconnect budget on the worker thread. */
    private final class WsSession implements Runnable {
        private Attachment current;
        private long lastAckTickNanos = System.nanoTime();
        private long lastSentAck = 0L;
        private boolean imageWriteFailed;
        private CountDownLatch endingLatch = null;
        // Non-null while reconnecting. Keep the latest cause until replay succeeds.
        private SpanException retryCause;
        private final ReconnectWindow retry = new ReconnectWindow(created.holdSeconds());

        WsSession(Attachment initial) {
            current = initial;
        }

        private boolean resume() {
            if (isStopping() || endingLatch != null) {
                return false;
            }
            transitionState(State.RECONNECTING);
            long reconnectDeadlineNanos;
            synchronized (stateLock) {
                reconnectDeadlineNanos = retry.begin(log.replay);
            }
            current.discard();
            current = null;
            while (!isStopping()) {
                long remaining = reconnectDeadlineNanos - System.nanoTime();
                if (remaining <= 0) break;
                sleepInterruptible(Math.min(retry.nextDelayNanos(), remaining));
                if (isStopping() || reconnectDeadlineNanos - System.nanoTime() <= 0) {
                    break;
                }

                long clientAck;
                Long imageBase;
                synchronized (stateLock) {
                    clientAck = log.replay.clientAck();
                    imageBase = log.images.imageBase();
                }
                String reconnectUrl = buildWsAttachUrl(
                        created.wsUrl(), created.token(), res, clientAck, imageBase, log.elapsedMs());
                Attachment attachment;
                synchronized (stateLock) {
                    if (isStopping()) return false;
                    awaitingReattach = true;
                }
                try {
                    attachment = connectAndAwaitAck(http, reconnectUrl, reconnectDeadlineNanos, true);
                } catch (SpanException e) {
                    if (Integer.valueOf(1000).equals(e.wsCloseCode())) {
                        requireDelivered();
                        return false;
                    }
                    if (!e.isRetryable()) {
                        throw e;
                    }
                    if (isStopping()) return false;
                    retryCause = e;
                    if (Thread.currentThread().isInterrupted()) break;
                    continue;
                } finally {
                    synchronized (stateLock) {
                        awaitingReattach = false;
                    }
                }
                if (attachment == null) {
                    return false;
                }
                boolean accepted = false;
                try {
                    accepted = attachAndReplay(attachment, reconnectDeadlineNanos);
                    if (accepted) return true;
                    if (isStopping()) return false;
                } finally {
                    if (!accepted) attachment.discard();
                }
                synchronized (stateLock) {
                    reconnectDeadlineNanos = retry.begin(log.replay);
                }
            }
            if (isStopping()) return false;
            throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                    "failed to reconnect within hold_seconds (" + created.holdSeconds() + "s)", retryCause);
        }

        private boolean attachAndReplay(Attachment attachment, long deadline) {
            WebSocket newWs = attachment.socket();
            if (isStopping()) return false;
            List<ReplayBuffer.BufferedFrame> frames;
            List<byte[]> images;
            synchronized (stateLock) {
                frames = log.replay.resume(attachment.ack());
                images = log.images.unanswered();
            }
            for (ReplayBuffer.BufferedFrame frame : frames) {
                if (isStopping()) return false;
                if (!writer.binary(newWs,
                        Vp9.packFrame(frame.seq(), frame.vp9(), frame.tMs()), deadline)) {
                    writeFailed(attachment.listener(), deadline);
                    return false;
                }
            }
            // From the image_base the attach named: the gateway skips those it received.
            for (byte[] image : images) {
                if (isStopping()) return false;
                if (!writer.binary(newWs, image, deadline)) {
                    writeFailed(attachment.listener(), deadline);
                    return false;
                }
            }
            current = attachment;
            retryCause = null;
            current.listener().bindTarget(loopQueue);
            imageWriteFailed = false;
            retry.attached(attachment.ack());
            transitionState(State.OPEN);
            return true;
        }

        private void deliver(Protocol.FrameResult parsed) {
            validateAnswerKinds(parsed);
            long seq = parsed.seq();
            double roundedT;
            synchronized (stateLock) {
                long input = parsed.clientSeq() == null ? seq : parsed.clientSeq();
                roundedT = log.resultTime(input);
            }
            Protocol.FrameResult fr = new Protocol.FrameResult(
                    seq, roundedT, parsed.answers(), parsed.error(), parsed.latencyMs(), parsed.clientSeq()
            );

            List<FilterEngine.StreamEvent> emitted;
            synchronized (stateLock) {
                // Drop duplicate / already-acknowledged results before delivery and filtering.
                if (seq < log.replay.clientAck()) {
                    return;
                }
                if (parsed.clientSeq() != null && !log.images.answered(parsed.clientSeq())) {
                    // An image resent after a reconnect, answered twice by an older gateway.
                    log.replay.recordResultReceived(seq);
                    retry.progress(log.replay.clientAck(), 0);
                    return;
                }
                log.replay.recordResultReceived(seq);
                retry.progress(log.replay.clientAck(), 0);
            }
            synchronized (engine) {
                emitted = engine.processFrame(fr);
            }
            for (FilterEngine.StreamEvent se : emitted) {
                notifications.push(se);
            }
            results.push(fr);
        }

        private boolean onMessage(WsText wt, boolean failedWrite) {
            ServerMessage message = ServerMessage.parse(wt.text());
            Map<String, Object> msg = message.fields();
            String type = message.type();
            if ("ack".equals(type)) {
                long seq = message.requireAck();
                synchronized (stateLock) {
                    log.replay.applyServerAck(seq);
                }
                retry.progress(0, seq);
            } else if (message.drop() != null) {
                var drop = message.drop();
                synchronized (stateLock) {
                    if (drop.seq() != null) {
                        if (drop.seq() < log.replay.clientAck()) return true;
                        log.replay.recordResultReceived(drop.seq());
                        retry.progress(log.replay.clientAck(), 0);
                    }
                    droppedFrames.merge(drop.reason(), drop.count(), (a, b) -> a + Math.min(b, Long.MAX_VALUE - a));
                }
            } else if ("result".equals(type)) {
                deliver(Protocol.FrameResult.fromMap(msg));
            } else if ("ended".equals(type)) {
                if (failedWrite) requireDelivered();
                transitionClosed();
                return false;
            }
            return true;
        }

        // A write can fail before the listener posts the peer's close code.
        private boolean writeFailed() {
            return writeFailed(current.listener(), System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(100));
        }

        private boolean writeFailed(StreamListener source, long deadline) {
            retryCause = null;
            long now = System.nanoTime();
            long budget = Math.min(deadline - now, TimeUnit.MILLISECONDS.toNanos(100));
            if (closeInitiated) budget = Math.min(budget, endDeadlineNanos - now);
            try {
                source.drainAfterFailure(now + budget, event -> handleInbound(event, true) && retryCause == null);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new SpanException(SpanException.ErrorCode.TRANSPORT, "write interrupted", e);
            }
            if (state == State.CLOSED || state == State.FAILED) return false;
            if (endingLatch != null || isStopping()) {
                throw new SpanException(SpanException.ErrorCode.TRANSPORT, "write failed during drain");
            }
            if (retryCause == null) {
                retryCause = new SpanException(SpanException.ErrorCode.TRANSPORT,
                        current != null && source == current.listener() ? "WebSocket write failed" : "WebSocket write failed during replay");
            }
            return true;
        }

        private boolean handle(LoopEvent ev) {
            if (ev instanceof SendFrame sf) {
                synchronized (stateLock) {
                    outboundQueued = Math.max(0, outboundQueued - 1);
                    if (outboundQueued == WATCH_READ_AHEAD - 1) stateLock.notifyAll();
                    if (endingLatch != null) return true;
                    if (sf instanceof SendVp9 vp9) log.replay.retain(vp9.frame());
                }
                byte[] payload;
                if (sf instanceof SendVp9 vp9) {
                    var frame = vp9.frame();
                    payload = Vp9.packFrame(frame.seq(), frame.vp9(), frame.tMs());
                } else {
                    payload = ((SendImage) sf).bytes();
                    synchronized (stateLock) {
                        log.images.recordSent(payload);
                    }
                }
                if (!writer.binary(current.socket(), payload)) {
                    imageWriteFailed = sf instanceof SendImage;
                    return writeFailed();
                }
            } else if (ev instanceof SendEnd se) {
                endingLatch = se.done();
                if (!acknowledge(true) || !writer.text(current.socket(), Protocol.encodeClientEnd())) {
                    return writeFailed();
                }
            } else if (ev == current.listener()) {
                return handleInbound(current.listener().next(), false);
            }
            return true;
        }

        private void requireDelivered() {
            synchronized (stateLock) {
                if (imageWriteFailed || log.hasPending(log.images.sent())) {
                    throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                            "closed with undelivered frames");
                }
            }
        }

        private boolean handleInbound(Inbound ev, boolean failedWrite) {
            if (ev instanceof WsText wt) {
                return onMessage(wt, failedWrite);
            } else if (ev instanceof WsClosed wc) {
                CloseCodes.CloseAction action = CloseCodes.classify(wc.code());
                if ((endingLatch != null || isStopping()) && action.isRetryable()) {
                    throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                            "WebSocket closed during drain (" + wc.code() + ")");
                }
                if (action == CloseCodes.CloseAction.CLEAN_END) {
                    requireDelivered();
                    transitionClosed();
                    return false;
                }
                if (action.isRetryable()) {
                    retryCause = SpanException.fromWsClose(wc.code(), wc.reason());
                } else {
                    failStream(SpanException.fromWsClose(wc.code(), wc.reason()));
                    return false;
                }
            } else if (ev instanceof WsError failure) {
                if (endingLatch != null || isStopping()) {
                    throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                            "connection lost during drain", failure.error());
                }
                retryCause = new SpanException(SpanException.ErrorCode.TRANSPORT,
                        "WebSocket error", failure.error());
            }
            return true;
        }

        private boolean acknowledge(boolean force) {
            long seq = clientAck();
            if (seq <= lastSentAck || (!force && seq - lastSentAck < ACK_EVERY_RESULTS)) return true;
            if (!writer.text(current.socket(), Protocol.encodeClientAck(seq))) return false;
            lastSentAck = seq;
            return true;
        }

        @Override
        public void run() {
            try {
                while (true) {
                    if (retryCause != null && !resume()) {
                        synchronized (stateLock) {
                            if (closeInitiated && (imageWriteFailed || log.hasPending(log.images.sent()))) {
                                throw new SpanException(SpanException.ErrorCode.TRANSPORT,
                                        "closed with undelivered frames");
                            }
                        }
                        break;
                    }
                    long now = System.nanoTime();
                    if (endingLatch == null && !isStopping() && !current.listener().heartbeat(current.socket(), now, writer)) {
                        if (!writeFailed()) break;
                        continue;
                    }
                    boolean tick = now - lastAckTickNanos >= ACK_INTERVAL_NANOS;
                    if (tick) lastAckTickNanos = now;
                    if (!acknowledge(tick)) {
                        if (!writeFailed()) break;
                        continue;
                    }

                    if (closeInitiated && endDeadlineNanos - System.nanoTime() <= 0) {
                        throw new SpanException(SpanException.ErrorCode.TRANSPORT, "stream drain timed out");
                    }

                    LoopEvent ev;
                    try {
                        ev = loopQueue.poll(100, TimeUnit.MILLISECONDS);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        break;
                    }
                    if (ev == null) {
                        continue;
                    }
                    if (!handle(ev)) break;
                }
            } catch (SpanException e) {
                failStream(e);
            } catch (Exception e) {
                failStream(new SpanException(
                        SpanException.ErrorCode.PROTOCOL,
                        "stream worker failed: " + e.getMessage(),
                        e
                ));
            } finally {
                transitionClosed();
                if (current != null && state == State.FAILED) {
                    current.discard();
                    current = null;
                }
                List<FilterEngine.StreamEvent> finalEvents;
                synchronized (stateLock) {
                    outboundQueued = 0;
                    stateLock.notifyAll();
                    log.finish();
                }
                synchronized (engine) {
                    finalEvents = engine.finish("stream_ended");
                }
                notifications.close(lastError, finalEvents);
                results.close(lastError, List.of());
                // Once the peer ended the stream, readers should not wait for the close frame.
                if (current != null) current.close();
                synchronized (closeMonitor) {
                    workerExited = true;
                    if (endingLatch != null) {
                        endingLatch.countDown();
                    }
                    LoopEvent leftover;
                    while ((leftover = loopQueue.poll()) != null) {
                        if (leftover instanceof SendEnd se) {
                            se.done().countDown();
                        }
                    }
                    closeMonitor.notifyAll();
                }
            }
        }

    }

    private void sleepInterruptible(long nanos) {
        synchronized (closeMonitor) {
            if (isStopping()) return;
            try {
                long until = System.nanoTime() + nanos;
                while (nanos > 0 && !isStopping()) {
                    TimeUnit.NANOSECONDS.timedWait(closeMonitor, nanos);
                    nanos = until - System.nanoTime();
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
    }
}
