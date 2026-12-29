//! Async Span-03 v2 HTTP + WebSocket client with keyframe-aligned VP9 replay buffer,
//! bidirectional acks, reconnect/resume, bounded queues, and integrated [`FilterEngine`].

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::{Sink, SinkExt, StreamExt};
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::Message;
use url::Url;

use crate::span03::engine::{FilterEngine, FilterOptions, StreamEvent};
use crate::span03::error::{error_from_http, ErrorCode, SpanError, Result};
use crate::span03::protocol::{
    classify_close_code, response_object, ClientMsg, CloseAction, CreateStreamResponse,
    FrameResult, Kind, ServerMsg, StreamConfig, StreamState, StreamStatus, ACK_EVERY_RESULTS,
    ACK_INTERVAL_S, DEFAULT_BASE_URL, END_DRAIN_TIMEOUT_S, HTTP_REQUEST_TIMEOUT_S,
    HTTP_RETRY_STATUSES, MAX_EVENT_QUEUE, MAX_OUTBOUND_QUEUE, MAX_RESULT_QUEUE,
    WS_CONNECT_TIMEOUT_S, WS_PING_INTERVAL_S, WS_READ_TIMEOUT_S, WS_WRITE_TIMEOUT_S,
};
use crate::span03::replay_buffer::{BufferedFrame, ReplayBuffer};
use crate::span03::vp9::pack_vp9;

const PING_INTERVAL: Duration = Duration::from_secs(WS_PING_INTERVAL_S);
const READ_TIMEOUT: Duration = Duration::from_secs(WS_READ_TIMEOUT_S);
const WRITE_TIMEOUT: Duration = Duration::from_secs(WS_WRITE_TIMEOUT_S);

/// Send one message, reporting whether it was written within [`WRITE_TIMEOUT`].
/// The budget is the write's own: a quiet server must not shorten it.
async fn send_message<S>(ws: &mut S, message: Message) -> bool
where
    S: Sink<Message> + Unpin,
{
    matches!(
        tokio::time::timeout(WRITE_TIMEOUT, ws.send(message)).await,
        Ok(Ok(()))
    )
}

#[path = "watch.rs"]
mod inputs;
pub use inputs::WatchOptions;
mod delivery;
mod queue;
mod send_log;
use send_log::SendLog;
mod reconnect;
mod transport;
use queue::BoundedQueue;
use reconnect::ReconnectController;
use transport::{build_ws_attach_url, close_code_to_error, connect_and_await_ack, WsStream};
const MAX_HTTP_ATTEMPTS: usize = 4;
const CREATE_STREAM_RETRY_STATUSES: &[u16] = &[429, 503];
const DELETE_CLEANUP_TIMEOUT_S: u64 = 5;

fn next_idempotency_key() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("ow-{pid:x}-{nanos:x}-{seq:x}")
}

/// HTTP + WebSocket client for the Span-03 v2 API (`/v1/streams`).
#[derive(Clone)]
pub struct SpanClient {
    api_key: String,
    base_url: String,
    http: reqwest::Client,
}

impl std::fmt::Debug for SpanClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpanClient").finish_non_exhaustive()
    }
}

// Drop can run outside the original executor when a caller cancels connect().
struct PendingAttach<'a> {
    client: &'a SpanClient,
    runtime: tokio::runtime::Handle,
    id: Option<String>,
}

impl PendingAttach<'_> {
    fn rollback(&mut self) -> Option<tokio::task::JoinHandle<()>> {
        let id = self.id.take()?;
        let client = self.client.clone();
        Some(self.runtime.spawn(async move {
            client.delete_stream_best_effort(&id).await;
        }))
    }
}

impl Drop for PendingAttach<'_> {
    fn drop(&mut self) {
        drop(self.rollback());
    }
}

impl SpanClient {
    /// A missing or blank base URL uses `RESPAN_GATEWAY_URL`, then the public gateway.
    pub fn new(api_key: impl Into<String>, base_url: Option<&str>) -> Result<Self> {
        let key = api_key.into();
        let env_base = std::env::var("RESPAN_GATEWAY_URL").ok();
        let base = base_url
            .into_iter()
            .chain(env_base.as_deref())
            .map(str::trim)
            .find(|url| !url.is_empty())
            .unwrap_or(DEFAULT_BASE_URL)
            .trim_end_matches('/')
            .to_string();
        if !base.starts_with("http://") && !base.starts_with("https://") {
            return Err(SpanError::InvalidConfig(
                "base_url must start with http:// or https://".into(),
            ));
        }
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(HTTP_REQUEST_TIMEOUT_S))
            .build()
            .map_err(|e| SpanError::Transport(e.without_url().to_string()))?;
        Ok(Self {
            api_key: key,
            base_url: base,
            http,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn auth_header(&self) -> String {
        format!("Bearer {}", self.api_key)
    }

    async fn send_http_with_policy<F>(
        &self,
        method: reqwest::Method,
        mut build_req: F,
    ) -> Result<String>
    where
        F: FnMut() -> reqwest::RequestBuilder,
    {
        let create = method == reqwest::Method::POST;
        let retry_statuses = if create {
            CREATE_STREAM_RETRY_STATUSES
        } else {
            HTTP_RETRY_STATUSES
        };
        for attempt in 1..=MAX_HTTP_ATTEMPTS {
            let mut req = build_req();
            if !self.api_key.is_empty() {
                req = req.header("Authorization", self.auth_header());
            }
            match req.send().await {
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    if method == reqwest::Method::DELETE
                        && (resp.status().is_success() || status == 404)
                    {
                        return Ok(String::new());
                    }
                    let retry_after = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.trim().parse::<u64>().ok());
                    let text = resp
                        .text()
                        .await
                        .map_err(|e| SpanError::Transport(e.without_url().to_string()))?;
                    // The object store may reject a truncated part with 400.
                    // Only a numbered PUT can be safely replayed in this case.
                    let part_failed = method == reqwest::Method::PUT
                        && status == 400
                        && serde_json::from_str::<serde_json::Value>(&text)
                            .is_ok_and(|v| v["error"] == "part_failed");
                    if (retry_statuses.contains(&status) || part_failed)
                        && attempt < MAX_HTTP_ATTEMPTS
                    {
                        let delay = retry_after
                            .map(|s| Duration::from_secs(s.min(5)))
                            .unwrap_or_else(|| {
                                Duration::from_millis((200u64 * (1u64 << (attempt - 1))).min(2_000))
                            });
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    if !(200..300).contains(&status) {
                        return Err(error_from_http(status, &text));
                    }
                    return Ok(text);
                }
                Err(e) => {
                    if !create && attempt < MAX_HTTP_ATTEMPTS {
                        let delay =
                            Duration::from_millis((200u64 * (1u64 << (attempt - 1))).min(2_000));
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(SpanError::Transport(e.without_url().to_string()));
                }
            }
        }
        Err(SpanError::Transport(
            "HTTP request exhausted retries".to_string(),
        ))
    }

    fn valid_stream_id(id: &str) -> bool {
        !id.trim().is_empty() && !matches!(id, "." | "..")
    }

    fn stream_url(&self, id: &str) -> Result<String> {
        if !Self::valid_stream_id(id) {
            return Err(SpanError::InvalidConfig("invalid stream id".into()));
        }
        let mut url = Url::parse(&format!("{}/v1/streams", self.base_url))
            .map_err(|e| SpanError::InvalidConfig(e.to_string()))?;
        // PathSegmentsMut::push strips tabs and newlines before escaping.
        let segment = url::form_urlencoded::byte_serialize(id.as_bytes())
            .collect::<String>()
            .replace('+', "%20");
        url.set_path(&format!("{}/{segment}", url.path()));
        Ok(url.into())
    }

    /// Best-effort single-attempt `DELETE /v1/streams/{id}` with a short timeout (`<= 5s`)
    /// used during `close()` and failed-attach cleanup so teardown never stalls on retries.
    async fn delete_stream_best_effort(&self, stream_id: &str) {
        let Ok(url) = self.stream_url(stream_id) else {
            return;
        };
        let timeout = Duration::from_secs(DELETE_CLEANUP_TIMEOUT_S);
        let mut req = self.http.delete(&url).timeout(timeout);
        if !self.api_key.is_empty() {
            req = req.header("Authorization", self.auth_header());
        }
        let _ = tokio::time::timeout(timeout, req.send()).await;
    }

    /// `POST /v1/streams` — create a v2 stream and obtain its WebSocket URL and token.
    pub async fn create_stream(&self, config: &StreamConfig) -> Result<CreateStreamResponse> {
        config.validate()?;
        let url = format!("{}/v1/streams", self.base_url);
        let idempotency_key = next_idempotency_key();
        let text = self
            .send_http_with_policy(reqwest::Method::POST, || {
                self.http
                    .post(&url)
                    .header("Idempotency-Key", &idempotency_key)
                    .json(config)
            })
            .await?;
        match response_object::<CreateStreamResponse>(&text, "create_stream") {
            Ok(created) if !Self::valid_stream_id(&created.id) => Err(SpanError::Protocol(
                "invalid create_stream response id".into(),
            )),
            Ok(created) if created.token.trim().is_empty() => {
                self.delete_stream_best_effort(&created.id).await;
                Err(SpanError::Protocol(
                    "missing create_stream token".into(),
                ))
            }
            Ok(created) if created.ws_url.trim().is_empty() => {
                self.delete_stream_best_effort(&created.id).await;
                Err(SpanError::InvalidConfig("invalid ws_url".into()))
            }
            Ok(created) => Ok(created),
            Err(error) => {
                // Decode only the ID so a malformed token or URL cannot prevent cleanup.
                #[derive(serde::Deserialize)]
                struct CreatedId {
                    id: String,
                }
                if let Ok(created) = response_object::<CreatedId>(&text, "create_stream") {
                    if Self::valid_stream_id(&created.id) {
                        self.delete_stream_best_effort(&created.id).await;
                    }
                }
                Err(error)
            }
        }
    }

    /// `GET /v1/streams/{id}` — inspect stream status, last seq in/out, and delay.
    pub async fn get_stream(&self, stream_id: &str) -> Result<StreamStatus> {
        let url = self.stream_url(stream_id)?;
        let text = self
            .send_http_with_policy(reqwest::Method::GET, || self.http.get(&url))
            .await?;
        response_object(&text, "get_stream")
    }

    /// `DELETE /v1/streams/{id}` — end the stream.
    pub async fn delete_stream(&self, stream_id: &str) -> Result<()> {
        let url = self.stream_url(stream_id)?;
        self.send_http_with_policy(reqwest::Method::DELETE, || self.http.delete(&url))
            .await?;
        Ok(())
    }

    /// Create a stream via `POST /v1/streams` and attach to its v2 WebSocket.
    ///
    /// Waits for the server's initial `{"type":"ack","seq":...}` before returning. If attach
    /// fails, deletes the created stream and returns the error.
    pub async fn connect(
        &self,
        config: StreamConfig,
        filters: BTreeMap<String, FilterOptions>,
    ) -> Result<LiveStream> {
        config.validate()?;
        let configured: Vec<_> = config
            .questions
            .iter()
            .filter(|q| filters.contains_key(&q.id))
            .cloned()
            .collect();
        let engine = FilterEngine::new(&configured, &filters)?;
        let created = self.create_stream(&config).await?;
        let mut pending = PendingAttach {
            client: self,
            runtime: tokio::runtime::Handle::current(),
            id: Some(created.id.clone()),
        };
        let result = LiveStream::attach(self.clone(), config, created, engine).await;
        if result.is_ok() {
            pending.id = None;
        } else if let Some(cleanup) = pending.rollback() {
            let _ = cleanup.await;
        }
        result
    }
}

enum OutboundCmd {
    Vp9(BufferedFrame),
    Image(Vec<u8>),
}

struct SharedState {
    dropped_frames: BTreeMap<String, u64>,
    log: SendLog,
    max_fps: Option<f64>,
    last_paced: Option<Instant>,
    state: StreamState,
    last_error: Option<SpanError>,
    drain_error: Option<SpanError>,
}

impl SharedState {
    fn should_send(&self) -> bool {
        match (self.max_fps, self.last_paced) {
            (Some(fps), Some(last)) => last.elapsed().as_secs_f64() >= 1.0 / fps - 1e-6,
            _ => true,
        }
    }

    fn require_sendable(&self) -> Result<()> {
        match self.state {
            StreamState::Failed => {
                return Err(self.last_error.clone().unwrap_or(SpanError::Closed));
            }
            StreamState::Closing | StreamState::Closed => {
                return Err(SpanError::Closed);
            }
            StreamState::Connecting | StreamState::Open | StreamState::Reconnecting => {}
        }
        Ok(())
    }
}

struct Session {
    res: u16,
    shared: Mutex<SharedState>,
    engine: Mutex<FilterEngine>,
    results: BoundedQueue<FrameResult>,
    events: BoundedQueue<StreamEvent>,
    question_kinds: BTreeMap<String, Kind>,
}

/// An open Span-03 v2 live stream with background WS loop, bidirectional acks,
/// keyframe-aligned VP9 replay buffer, and client-side filters/events/values/timeline.
///
/// Await [`LiveStream::close`] before shutting down the runtime. Dropping the stream
/// only schedules best-effort cleanup on the runtime that opened it.
pub struct LiveStream {
    session: Arc<Session>,
    runtime: tokio::runtime::Handle,
    client: SpanClient,
    stream_id: String,
    cmd_tx: mpsc::Sender<OutboundCmd>,
    close_tx: watch::Sender<Option<tokio::time::Instant>>,
    tasks: tokio::sync::Mutex<StreamTasks>,
}

struct StreamTasks {
    worker: Option<tokio::task::JoinHandle<()>>,
    cleanup: Option<tokio::task::JoinHandle<()>>,
}

impl Drop for LiveStream {
    fn drop(&mut self) {
        // Taking the worker claims cleanup exactly once, even if close was cancelled.
        if let Some(worker) = self.tasks.get_mut().worker.take() {
            drop(self.start_cleanup(worker));
        }
    }
}

impl LiveStream {
    async fn attach(
        client: SpanClient,
        config: StreamConfig,
        created: CreateStreamResponse,
        engine: FilterEngine,
    ) -> Result<Self> {
        let initial_url = build_ws_attach_url(&created.ws_url, &created.token, config.res, 0, None)?;
        let connect_deadline = Instant::now() + Duration::from_secs(WS_CONNECT_TIMEOUT_S);

        let (ws, initial_ack) =
            connect_and_await_ack(initial_url.as_str(), connect_deadline, false)
                .await?
                .ok_or_else(|| {
                    SpanError::Protocol("stream ended before initial ack".into())
                })?;
        let mut replay = ReplayBuffer::with_defaults();
        replay.apply_server_ack(initial_ack);

        let question_kinds: BTreeMap<String, Kind> = config
            .questions
            .iter()
            .map(|q| (q.id.clone(), q.kind.clone()))
            .collect();

        let shared = Mutex::new(SharedState {
            dropped_frames: BTreeMap::new(),
            log: SendLog::new(replay),
            max_fps: None,
            last_paced: None,
            state: StreamState::Open,
            last_error: None,
            drain_error: None,
        });

        let (cmd_tx, cmd_rx) = mpsc::channel::<OutboundCmd>(MAX_OUTBOUND_QUEUE);
        let (close_tx, close_rx) = watch::channel(None);
        let session = Arc::new(Session {
            res: config.res,
            shared,
            engine: Mutex::new(engine),
            question_kinds,
            results: BoundedQueue::new(MAX_RESULT_QUEUE),
            events: BoundedQueue::new(MAX_EVENT_QUEUE),
        });
        let stream_id = created.id.clone();
        let handle = tokio::spawn(run_ws_loop(ws, created, session.clone(), cmd_rx, close_rx));
        Ok(Self {
            client,
            session,
            runtime: tokio::runtime::Handle::current(),
            stream_id,
            cmd_tx,
            close_tx,
            tasks: tokio::sync::Mutex::new(StreamTasks {
                worker: Some(handle),
                cleanup: None,
            }),
        })
    }

    pub fn stream_id(&self) -> &str {
        &self.stream_id
    }

    /// Current connection state (`connecting`, `open`, `reconnecting`, `closing`, `closed`, `failed`).
    pub fn state(&self) -> StreamState {
        self.session.shared.lock().unwrap().state
    }

    /// Last fatal error if the stream transitioned to [`StreamState::Failed`].
    pub fn last_error(&self) -> Option<SpanError> {
        self.session.shared.lock().unwrap().last_error.clone()
    }

    pub fn set_max_fps(&self, max_fps: Option<f64>) -> Result<()> {
        if let Some(v) = max_fps {
            if !v.is_finite() || v <= 0.0 {
                return Err(SpanError::InvalidConfig(format!(
                    "max_fps must be finite and > 0, got {v}"
                )));
            }
        }
        let mut st = self.session.shared.lock().unwrap();
        st.max_fps = max_fps;
        Ok(())
    }

    pub fn should_send(&self) -> bool {
        self.session.shared.lock().unwrap().should_send()
    }

    /// Push one raw VP9 frame (frame 0 must be a keyframe).
    ///
    /// Already-encoded VP9 frames are never silently dropped for `max_fps` pacing (use
    /// [`Self::should_send`] before encoding to pace). Sequence assignment and outbound
    /// enqueue occur atomically under the same lock so concurrent callers preserve wire order.
    pub fn send_vp9(&self, vp9_bytes: Vec<u8>) -> Result<u64> {
        self.send_timed(vp9_bytes, None)
    }

    /// Send a VP9 frame with its elapsed presentation time in milliseconds.
    pub fn send_vp9_at(&self, vp9_bytes: Vec<u8>, t_ms: u64) -> Result<u64> {
        self.send_timed(vp9_bytes, Some(t_ms))
    }

    fn reserve(&self) -> Result<mpsc::Permit<'_, OutboundCmd>> {
        self.cmd_tx.try_reserve().map_err(|e| match e {
            mpsc::error::TrySendError::Full(_) => {
                SpanError::Transport(format!("outbound queue full ({MAX_OUTBOUND_QUEUE})"))
            }
            mpsc::error::TrySendError::Closed(_) => SpanError::Closed,
        })
    }

    fn send_timed(&self, vp9_bytes: Vec<u8>, timestamp: Option<u64>) -> Result<u64> {
        let mut st = self.session.shared.lock().unwrap();
        st.require_sendable()?;

        let permit = self.reserve()?;

        let frame = st.log.vp9(vp9_bytes, timestamp)?;
        let seq = frame.seq;
        st.last_paced = Some(Instant::now());
        permit.send(OutboundCmd::Vp9(frame));
        Ok(seq)
    }

    /// Push one raw JPEG/PNG/WebP image frame to an ingress edge transcoder (e.g. `span-ingress`).
    ///
    /// Skips local VP9 header validation and forwards raw image bytes so the edge container
    /// transcodes them to VP9 and maintains the upstream replay buffer.
    pub fn send_image(&self, image_bytes: Vec<u8>) -> Result<Option<u64>> {
        if image_bytes.is_empty() {
            return Err(SpanError::InvalidConfig(
                "image payload must not be empty".to_string(),
            ));
        }
        let mut st = self.session.shared.lock().unwrap();
        st.require_sendable()?;
        if !st.should_send() {
            return Ok(None);
        }
        let permit = self.reserve()?;
        let seq = st.log.image()?;
        st.last_paced = Some(Instant::now());
        permit.send(OutboundCmd::Image(image_bytes));
        Ok(Some(seq))
    }

    /// After `SpanError::ResultOverflow`, read again for retained results.
    /// A deadline returns `SpanError::Timeout`. Only clean end returns `Ok(None)`.
    pub async fn receive_result(&self, timeout: Option<Duration>) -> Result<Option<FrameResult>> {
        self.session.results.receive(timeout).await
    }

    /// Same timeout and end semantics as `receive_result`. Final events precede any failure.
    pub async fn receive_event(&self, timeout: Option<Duration>) -> Result<Option<StreamEvent>> {
        self.session.events.receive(timeout).await
    }

    /// Snapshot of current filtered watch values (`stream.values`).
    pub fn values(&self) -> BTreeMap<String, serde_json::Value> {
        self.session.engine.lock().unwrap().values()
    }

    /// Formatted timeline summary (`stream.timeline.to_text()`).
    pub fn timeline_text(&self) -> String {
        self.session.engine.lock().unwrap().timeline_text()
    }

    /// Current server ack (frames below this seq have been durably committed and trimmed).
    pub fn server_ack(&self) -> u64 {
        self.session.shared.lock().unwrap().log.replay.server_ack()
    }

    /// Cumulative ingress image drops by reason.
    pub fn dropped_frames(&self) -> BTreeMap<String, u64> {
        self.session.shared.lock().unwrap().dropped_frames.clone()
    }

    /// Current client ack (results below this seq have been received).
    pub fn client_ack(&self) -> u64 {
        self.session.shared.lock().unwrap().log.replay.client_ack()
    }

    fn start_cleanup(&self, worker: tokio::task::JoinHandle<()>) -> tokio::task::JoinHandle<()> {
        // Both the clock and the cleanup task belong to the worker's runtime.
        // A caller may cancel close and shut down a separate executor.
        let _guard = self.runtime.enter();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(END_DRAIN_TIMEOUT_S);
        let _ = self.close_tx.send(Some(deadline - 2 * FAILED_WRITE_GRACE));
        let session = self.session.clone();
        let client = self.client.clone();
        let id = self.stream_id.clone();
        tokio::spawn(async move {
            session.drain(worker, deadline).await;
            client.delete_stream_best_effort(&id).await;
        })
    }

    /// Gracefully flush accepted frames, send `{"type":"end"}`, drain `ended`, cancel any active
    /// reconnect promptly, finalize active states, and delete the stream.
    pub async fn close(&self) -> Result<()> {
        // A cancelled caller releases the lock, but the same bounded cleanup
        // continues and concurrent callers can still join it.
        let mut tasks = self.tasks.lock().await;
        if let Some(worker) = tasks.worker.take() {
            {
                let mut st = self.session.shared.lock().unwrap();
                if !st.state.is_terminal() {
                    st.state = StreamState::Closing;
                }
            }
            tasks.cleanup = Some(self.start_cleanup(worker));
        }
        if let Some(task) = tasks.cleanup.as_mut() {
            let result = task.await;
            tasks.cleanup = None;
            if let Err(err) = result {
                self.session.fail(SpanError::Transport(format!(
                    "stream cleanup failed: {err}"
                )));
                self.session.finish();
            }
        }
        self.session
            .shared
            .lock()
            .unwrap()
            .drain_error
            .clone()
            .map_or(Ok(()), Err)
    }
}

impl Session {
    async fn drain(&self, mut worker: tokio::task::JoinHandle<()>, deadline: tokio::time::Instant) {
        let reason = match tokio::time::timeout_at(deadline, &mut worker).await {
            Ok(Ok(())) => return,
            Ok(Err(err)) => format!("worker failed during drain: {err}"),
            Err(_) => {
                worker.abort();
                let _ = worker.await;
                "stream drain timed out".into()
            }
        };
        self.fail(SpanError::Transport(reason));
        self.finish();
    }

    fn finish(&self) {
        let mut st = self.shared.lock().unwrap();
        if !st.state.is_terminal() {
            st.state = StreamState::Closed;
        }
        st.log.finish();
        let failure = st.last_error.clone();
        drop(st);
        let final_events = self.engine.lock().unwrap().finish("stream_ended");
        self.events.close(failure.clone(), final_events);
        self.results.close(failure, []);
    }

    fn fail(&self, err: SpanError) {
        let mut st = self.shared.lock().unwrap();
        if st.state == StreamState::Failed {
            return;
        }
        if st.state == StreamState::Closing {
            st.drain_error = Some(err.clone());
        }
        st.state = StreamState::Failed;
        st.last_error = Some(err);
    }
}

// Both an explicit close and dropping the last LiveStream cancel reconnect.
// A closed watch stays ready even when its last value was false.
type CloseSignal = watch::Receiver<Option<tokio::time::Instant>>;
const FAILED_WRITE_GRACE: Duration = Duration::from_millis(100);

fn close_requested(rx: &CloseSignal) -> bool {
    rx.has_changed().is_err() || rx.borrow().is_some()
}

async fn wait_for_close(rx: &mut CloseSignal) {
    let _ = rx.wait_for(Option::is_some).await;
}

async fn write_live<S>(ws: &mut S, message: Message, close: &mut CloseSignal) -> bool
where
    S: Sink<Message> + Unpin,
{
    let send = send_message(ws, message);
    tokio::pin!(send);
    tokio::select! {
        biased;
        _ = wait_for_close(close) => {
            let Some(deadline) = *close.borrow() else {return false;};
            if tokio::time::Instant::now() >= deadline {return false;}
            tokio::time::timeout_at(deadline, send).await.unwrap_or(false)
        }
        sent = &mut send => sent,
    }
}

async fn run_ws_loop(
    mut ws: WsStream,
    created: CreateStreamResponse,
    session: Arc<Session>,
    mut cmd_rx: mpsc::Receiver<OutboundCmd>,
    mut close_rx: CloseSignal,
) {
    let shared = &session.shared;
    let mut ack_interval = tokio::time::interval(Duration::from_secs(ACK_INTERVAL_S));
    ack_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut next_ping = tokio::time::Instant::now() + PING_INTERVAL;
    let mut read_deadline = tokio::time::Instant::now() + READ_TIMEOUT;
    let mut last_sent_ack: u64 = 0;
    let mut image_write_failed = false;
    let mut ending = false;
    let mut reconnecting = false;
    let mut reconnect = ReconnectController::new();

    loop {
        if reconnecting {
            if close_requested(&close_rx) || ending {
                break;
            }

            drop(ws); // Release the previous attachment before opening the next one.
            let resumed = tokio::select! {
                _ = wait_for_close(&mut close_rx) => break,
                res = reconnect.resume(&created, &session, image_write_failed) => res,
            };
            match resumed {
                Ok(Some(socket)) => {
                    ws = socket;
                    next_ping = tokio::time::Instant::now() + PING_INTERVAL;
                    read_deadline = tokio::time::Instant::now() + READ_TIMEOUT;
                    image_write_failed = false;
                    reconnecting = false;
                }
                Ok(None) => break,
                Err(err) => {
                    session.fail(err);
                    break;
                }
            }
        }

        let mut write_failed = false;
        let mut ack_due = false;
        let mut send_end = false;
        tokio::select! {
            _ = tokio::time::sleep_until(read_deadline), if !ending => {
                reconnecting = true;
            }
            _ = tokio::time::sleep_until(next_ping), if !ending => {
                next_ping = tokio::time::Instant::now() + PING_INTERVAL;
                write_failed = !write_live(&mut ws, Message::Ping(Default::default()), &mut close_rx).await;
            }
            _ = ack_interval.tick() => ack_due = true,
            _ = wait_for_close(&mut close_rx), if !ending && !cmd_rx.is_closed() => {
                // Drain every accepted frame before recv() reports end of input.
                cmd_rx.close();
            }
            cmd = cmd_rx.recv(), if !ending => {
                match cmd {
                    Some(OutboundCmd::Vp9(frame)) => {
                        let encoded = pack_vp9(frame.seq, &frame.vp9, frame.t_ms);
                        shared.lock().unwrap().log.replay.retain(frame);
                        write_failed = !write_live(&mut ws, Message::Binary(encoded.into()), &mut close_rx).await;
                    }
                    Some(OutboundCmd::Image(bytes)) => {
                        shared.lock().unwrap().log.images.record_sent(bytes.clone());
                        write_failed = !write_live(&mut ws, Message::Binary(bytes.into()), &mut close_rx).await;
                        image_write_failed = write_failed;
                    }
                    None if close_rx.borrow().is_some() => {
                        ending = true;
                        send_end = true;
                        ack_due = true;
                    }
                    None => break,
                }
            }
            incoming = ws.next() => {
                read_deadline = tokio::time::Instant::now() + READ_TIMEOUT;
                if let Some(Ok(Message::Ping(p))) = incoming {
                    write_failed = !write_live(&mut ws, Message::Pong(p), &mut close_rx).await;
                } else {
                    let peer_closed = matches!(incoming, Some(Ok(Message::Close(_))));
                    match session.on_message(incoming, &mut reconnect, ending || close_requested(&close_rx)) {
                        Ok(delivery::Action::Continue) => {
                            let ack = shared.lock().unwrap().log.replay.client_ack();
                            ack_due = ack.saturating_sub(last_sent_ack) >= ACK_EVERY_RESULTS;
                        }
                        Ok(delivery::Action::End) => {
                            if peer_closed && shared.lock().unwrap().log.has_pending(image_write_failed) {
                                session.fail(SpanError::Transport("closed with undelivered frames".into()));
                            }
                            break;
                        },
                        Ok(delivery::Action::Reconnect) => reconnecting = true,
                        Err(err) => { session.fail(err); break; }
                    }
                }
            }
        }
        if ack_due {
            let seq = shared.lock().unwrap().log.replay.client_ack();
            if seq > last_sent_ack {
                let text = serde_json::to_string(&ClientMsg::Ack { seq }).expect("numeric ack");
                write_failed =
                    !write_live(&mut ws, Message::Text(text.into()), &mut close_rx).await;
                if !write_failed {
                    last_sent_ack = seq;
                }
            }
        }
        if send_end && !write_failed {
            let text = serde_json::to_string(&ClientMsg::End).expect("end message");
            write_failed = !write_live(&mut ws, Message::Text(text.into()), &mut close_rx).await;
        }
        if write_failed {
            match session
                .after_write_failure(
                    &mut ws,
                    &mut reconnect,
                    ending || close_requested(&close_rx),
                )
                .await
            {
                Ok(true) => reconnecting = true,
                Ok(false) => {
                    if shared.lock().unwrap().log.has_pending(image_write_failed) {
                        session.fail(SpanError::Transport(
                            "closed with undelivered frames".into(),
                        ));
                    }
                    break;
                }
                Err(err) => {
                    session.fail(err);
                    break;
                }
            }
        }
    }

    if !ending
        && close_requested(&close_rx)
        && !shared.lock().unwrap().state.is_terminal()
        && reconnecting
        && shared.lock().unwrap().log.has_pending(image_write_failed)
    {
        session.fail(SpanError::Transport(
            "stream closed with undelivered frames".into(),
        ));
    }
    session.finish();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_reattach_preserves_opaque_routing() {
        let input = "wss://example.test/ws?tag=%2f&ack&to%6Ben=old&tag=x+y&image_base=7&image_elapsed%5fms=50";
        let url = build_ws_attach_url(input, "a+b &", 854, 4, Some((5, 100))).unwrap();
        assert_eq!(url.as_str(), "wss://example.test/ws?tag=%2f&tag=x+y&token=a%2Bb+%26&ack=4&res=854&image_base=5&image_elapsed_ms=100");
    }

    #[test]
    fn url_errors_omit_credentials() {
        let config = SpanClient::new("", Some("bad://marker-base")).unwrap_err();
        let attach = build_ws_attach_url("wss://[bad?token=marker-query", "marker-token", 854, 0, None)
            .unwrap_err();
        for error in [config, attach] {
            assert!(matches!(error, SpanError::InvalidConfig(_)));
            assert!(!format!("{error} {error:?}").contains("marker-"));
        }
    }

    #[test]
    fn debug_omits_credentials() {
        let client = SpanClient::new("secret-key", Some("https://example.com")).unwrap();
        let response = CreateStreamResponse {
            id: "test".into(),
            token: "secret-token".into(),
            ws_url: "wss://example.com/?token=secret-query".into(),
            hold_seconds: 60.0,
        };
        assert!(!format!("{client:?} {response:?}").contains("secret-"));
    }

    #[tokio::test]
    async fn reconnect_cancelled_when_stream_is_dropped_or_closed() {
        for explicit in [false, true] {
            let (tx, mut rx) = watch::channel(None);
            let cancel = wait_for_close(&mut rx);
            tokio::pin!(cancel);
            assert!(futures_util::poll!(&mut cancel).is_pending());
            if explicit {
                tx.send(Some(tokio::time::Instant::now())).unwrap();
            } else {
                drop(tx);
            }
            assert!(futures_util::poll!(&mut cancel).is_ready());
        }
    }
    use futures_util::sink;

    #[tokio::test(start_paused = true)]
    async fn close_shortens_an_in_flight_write_and_prevents_new_writes_after_deadline() {
        let (tx, mut rx) = watch::channel(None);
        let mut ws = Box::pin(sink::unfold((), |(), _: Message| async move {
            std::future::pending::<std::result::Result<(), std::convert::Infallible>>().await
        }));
        let now = tokio::time::Instant::now();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            tx.send(Some(now + Duration::from_secs(1))).unwrap();
        });
        assert!(!write_live(&mut ws, Message::Ping(Default::default()), &mut rx).await);
        assert_eq!(now.elapsed(), Duration::from_secs(1));
        assert!(
            !write_live(
                &mut sink::drain(),
                Message::Ping(Default::default()),
                &mut rx
            )
            .await
        );
    }
    #[test]
    fn stream_url_escapes_path_segments() {
        let client = SpanClient::new("key", Some("https://example.com/prefix")).unwrap();
        assert_eq!(
            client.stream_url("a/../b?#").unwrap(),
            "https://example.com/prefix/v1/streams/a%2F..%2Fb%3F%23"
        );
        for (id, encoded) in [
            ("a\tb", "a%09b"),
            (".\n.", ".%0A."),
            ("a\rb", "a%0Db"),
            ("a+ b%", "a%2B%20b%25"),
        ] {
            assert_eq!(
                client.stream_url(id).unwrap(),
                format!("https://example.com/prefix/v1/streams/{encoded}")
            );
        }
        for id in ["", " ", ".", ".."] {
            assert!(matches!(
                client.stream_url(id),
                Err(SpanError::InvalidConfig(_))
            ));
        }
    }
    #[tokio::test(start_paused = true)]
    async fn a_write_gets_its_full_budget_and_no_more() {
        for (write, sent) in [
            (WRITE_TIMEOUT - Duration::from_secs(1), true),
            (Duration::MAX, false),
        ] {
            let mut ws = Box::pin(sink::unfold((), |(), _: Message| async move {
                tokio::time::sleep(write).await;
                Ok::<_, std::convert::Infallible>(())
            }));
            let started = tokio::time::Instant::now();
            assert_eq!(send_message(&mut ws, Message::Text("x".into())).await, sent);
            assert!(started.elapsed() <= WRITE_TIMEOUT + Duration::from_millis(10));
        }
    }
}
