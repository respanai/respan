//! Lightweight in-process localhost Span-03 v2 HTTP + WebSocket mock controller
//! used for end-to-end Rust integration tests.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::Message;

use crate::span03::protocol::{
    Answer, ClientMsg, CreateStreamResponse, Heatmap, Kind, Point, Rect, StreamConfig,
    StreamStatus, Value,
};
use crate::span03::vp9::{decode_v2_frame, parse_vp9_header};

#[derive(Debug, Clone)]
struct StreamState {
    config: StreamConfig,
    token: String,
    last_seq_in: Option<u64>,
    last_result_out: Option<u64>,
    server_ack: u64,
    received_seqs: Vec<u64>,
}

/// Configuration knobs for [`MockV2Server`].
#[derive(Debug, Clone, Default)]
pub struct MockV2Options {
    pub hold_seconds: Option<u64>,
    /// If set, forcefully drops the WebSocket (close 1011) once right after receiving this seq,
    /// forcing the client to reconnect and replay from the server ack keyframe.
    pub drop_once_after_seq: Option<u64>,
    /// Optional server ack to send upon reconnect (simulates checkpoint at that keyframe).
    pub reconnect_ack_seq: u64,
    /// Optional close code sent immediately upon reconnect (e.g. 4001 or 4004) for testing fail-fast closes.
    pub close_on_reconnect_code: Option<u16>,
    pub reject_reconnect: Option<u16>,
    pub stall_on_ping: bool,
    pub raw_result: Option<&'static str>,
}

/// Running localhost Span-03 v2 mock server.
pub struct MockV2Server {
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    streams: Arc<Mutex<HashMap<String, StreamState>>>,
}

impl MockV2Server {
    pub async fn start(opts: MockV2Options) -> std::io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let streams: Arc<Mutex<HashMap<String, StreamState>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let dropped = Arc::new(AtomicBool::new(false));
        let counter = Arc::new(AtomicU64::new(1));
        let (tx, mut rx) = oneshot::channel::<()>();

        let streams_bg = Arc::clone(&streams);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut rx => break,
                    res = listener.accept() => {
                        let Ok((socket, _)) = res else { break };
                        let st = Arc::clone(&streams_bg);
                        let opts_c = opts.clone();
                        let dropped_c = Arc::clone(&dropped);
                        let counter_c = Arc::clone(&counter);
                        tokio::spawn(async move {
                            let _ = handle_conn(socket, addr, st, opts_c, dropped_c, counter_c).await;
                        });
                    }
                }
            }
        });

        Ok(Self {
            addr,
            shutdown: Some(tx),
            streams,
        })
    }

    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn received_seqs(&self, stream_id: &str) -> Vec<u64> {
        self.streams
            .lock()
            .unwrap()
            .get(stream_id)
            .map(|s| s.received_seqs.clone())
            .unwrap_or_default()
    }

    pub fn stop(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for MockV2Server {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

async fn handle_conn(
    mut socket: TcpStream,
    addr: SocketAddr,
    streams: Arc<Mutex<HashMap<String, StreamState>>>,
    opts: MockV2Options,
    dropped: Arc<AtomicBool>,
    counter: Arc<AtomicU64>,
) -> std::io::Result<()> {
    // Peek first chunk to distinguish WebSocket upgrade vs plain HTTP REST.
    let mut peek_buf = vec![0u8; 4096];
    let n = socket.peek(&mut peek_buf).await?;
    if n == 0 {
        return Ok(());
    }
    let head = String::from_utf8_lossy(&peek_buf[..n]).to_string();
    let lower = head.to_ascii_lowercase();
    if lower.contains("upgrade: websocket") {
        if dropped.load(Ordering::SeqCst) {
            if let Some(status) = opts.reject_reconnect {
                let _ = socket.read(&mut peek_buf).await?;
                let reply = format!(
                    "HTTP/1.1 {status} Rejected\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                socket.write_all(reply.as_bytes()).await?;
                return Ok(());
            }
        }
        handle_ws(socket, streams, opts, dropped).await;
        return Ok(());
    }

    // Plain HTTP/1.1 request (Content-Length body).
    let mut req_bytes = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let r = socket.read(&mut tmp).await?;
        if r == 0 {
            return Ok(());
        }
        req_bytes.extend_from_slice(&tmp[..r]);
        if let Some(pos) = find_subslice(&req_bytes, b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }
    let header_str = String::from_utf8_lossy(&req_bytes[..header_end]).to_string();
    let mut lines = header_str.lines();
    let req_line = lines.next().unwrap_or("");
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len: usize = 0;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    while req_bytes.len() < header_end + content_len {
        let r = socket.read(&mut tmp).await?;
        if r == 0 {
            break;
        }
        req_bytes.extend_from_slice(&tmp[..r]);
    }
    let body = &req_bytes[header_end..(header_end + content_len).min(req_bytes.len())];

    let (status, resp_body) = match (method, path) {
        ("POST", "/v1/streams") => match serde_json::from_slice::<StreamConfig>(body) {
            Ok(cfg) => {
                if let Err(e) = cfg.validate() {
                    (
                        400,
                        serde_json::json!({"error":"invalid_request","message":e.to_string()})
                            .to_string(),
                    )
                } else {
                    let n_id = counter.fetch_add(1, Ordering::SeqCst);
                    let id = format!("str_mock_{n_id:04}");
                    let token = format!("wst_mock_{n_id:04}");
                    let ws_url = format!("ws://{addr}/v1/streams/{id}/ws?res=111&r%65s=222");
                    let resp = CreateStreamResponse {
                        id: id.clone(),
                        ws_url,
                        token: token.clone(),
                        hold_seconds: opts.hold_seconds.unwrap_or(60) as f64,
                    };
                    streams.lock().unwrap().insert(
                        id,
                        StreamState {
                            config: cfg,
                            token,
                            last_seq_in: None,
                            last_result_out: None,
                            server_ack: 0,
                            received_seqs: Vec::new(),
                        },
                    );
                    (201, serde_json::to_string(&resp).unwrap())
                }
            }
            Err(e) => (
                422,
                serde_json::json!({"error":"invalid_request","message":e.to_string()}).to_string(),
            ),
        },
        ("GET", p) if p.starts_with("/v1/streams/") => {
            let id = p.trim_start_matches("/v1/streams/");
            if let Some(st) = streams.lock().unwrap().get(id) {
                let status_obj = StreamStatus {
                    id: id.to_string(),
                    status: Some("active".to_string()),
                    last_seq_in: st.last_seq_in,
                    last_result_out: st.last_result_out,
                    delay_ms: Some(12.0),
                    elapsed_s: Some(1.0),
                };
                (200, serde_json::to_string(&status_obj).unwrap())
            } else {
                (
                    404,
                    serde_json::json!({"error":"not_found","message":"no such stream"}).to_string(),
                )
            }
        }
        ("DELETE", p) if p.starts_with("/v1/streams/") => {
            let id = p.trim_start_matches("/v1/streams/");
            streams.lock().unwrap().remove(id);
            (200, "{}".to_string())
        }
        _ => (
            404,
            serde_json::json!({"error":"not_found","message":"unknown route"}).to_string(),
        ),
    };

    let reason = match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        404 => "Not Found",
        422 => "Unprocessable Entity",
        _ => "Error",
    };
    let http_resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        resp_body.len(),
        resp_body
    );
    socket.write_all(http_resp.as_bytes()).await?;
    Ok(())
}

async fn handle_ws(
    socket: TcpStream,
    streams: Arc<Mutex<HashMap<String, StreamState>>>,
    opts: MockV2Options,
    dropped: Arc<AtomicBool>,
) {
    let path_holder = Arc::new(Mutex::new(String::new()));
    let path_cb = Arc::clone(&path_holder);
    let Ok(mut ws) = tokio_tungstenite::accept_hdr_async(
        socket,
        move |req: &tokio_tungstenite::tungstenite::handshake::server::Request,
              resp: tokio_tungstenite::tungstenite::handshake::server::Response| {
            *path_cb.lock().unwrap() = req.uri().to_string();
            Ok(resp)
        },
    )
    .await
    else {
        return;
    };

    let uri = path_holder.lock().unwrap().clone();
    let (path, query) = uri.split_once('?').unwrap_or((&uri, ""));
    let stream_id = path
        .trim_start_matches("/v1/streams/")
        .trim_end_matches("/ws")
        .to_string();

    let mut token = String::new();
    let mut client_ack: u64 = 0;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == "token" {
                token = v.to_string();
            } else if k == "ack" {
                client_ack = v.parse().unwrap_or(0);
            }
        }
    }

    enum AuthCheck {
        Ok(StreamConfig, u64),
        NotFound,
        BadToken,
    }
    let check = {
        let guard = streams.lock().unwrap();
        match guard.get(&stream_id) {
            None => AuthCheck::NotFound,
            Some(st) if st.token != token => AuthCheck::BadToken,
            Some(st) => {
                let ack_to_send = if client_ack > 0 {
                    opts.reconnect_ack_seq
                } else {
                    st.server_ack
                };
                AuthCheck::Ok(st.config.clone(), ack_to_send)
            }
        }
    };
    let (config, initial_ack) = match check {
        AuthCheck::Ok(cfg, ack) => (cfg, ack),
        AuthCheck::NotFound => {
            let _ = ws
                .close(Some(CloseFrame {
                    code: CloseCode::Library(4004),
                    reason: "no such stream".into(),
                }))
                .await;
            return;
        }
        AuthCheck::BadToken => {
            let _ = ws
                .close(Some(CloseFrame {
                    code: CloseCode::Library(4001),
                    reason: "bad token".into(),
                }))
                .await;
            return;
        }
    };
    // Every initial handshake and replay must replace all stale resolution hints.
    let resolutions: Vec<_> = url::form_urlencoded::parse(query.as_bytes())
        .filter(|(key, _)| key == "res")
        .map(|(_, value)| value.into_owned())
        .collect();
    assert_eq!(resolutions, [config.res.to_string()]);

    // Optional permanent close on reconnect.
    if dropped.load(Ordering::SeqCst) {
        if let Some(code) = opts.close_on_reconnect_code {
            let _ = ws
                .close(Some(CloseFrame {
                    code: CloseCode::Library(code),
                    reason: format!("simulated permanent close {code}").into(),
                }))
                .await;
            return;
        }
    }

    // First message on every attach: server ack.
    let ack_msg = serde_json::json!({"type": "ack", "seq": initial_ack}).to_string();
    if ws.send(Message::Text(ack_msg.into())).await.is_err() {
        return;
    }

    while let Some(Ok(msg)) = ws.next().await {
        match msg {
            Message::Ping(_) if opts.stall_on_ping => {
                // Don't poll the socket again: tungstenite would flush an automatic pong.
                dropped.store(true, Ordering::SeqCst);
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                return;
            }
            Message::Binary(data) => {
                let Ok(crate::span03::V2Frame { seq, vp9, .. }) = decode_v2_frame(&data) else {
                    let _ = ws
                        .close(Some(CloseFrame {
                            code: CloseCode::Library(4400),
                            reason: "bad frame framing".into(),
                        }))
                        .await;
                    return;
                };
                if parse_vp9_header(vp9).is_err() {
                    let _ = ws
                        .close(Some(CloseFrame {
                            code: CloseCode::Library(4400),
                            reason: "bad vp9 header".into(),
                        }))
                        .await;
                    return;
                }
                {
                    let mut guard = streams.lock().unwrap();
                    if let Some(st) = guard.get_mut(&stream_id) {
                        st.last_seq_in = Some(seq);
                        st.received_seqs.push(seq);
                    }
                }

                // Optionally simulate an abrupt 1011 disconnect to test reconnect + replay.
                if let Some(drop_seq) = opts.drop_once_after_seq {
                    if seq == drop_seq && !dropped.swap(true, Ordering::SeqCst) {
                        let _ = ws
                            .close(Some(CloseFrame {
                                code: CloseCode::Error,
                                reason: "simulated GPU move reconnect".into(),
                            }))
                            .await;
                        return;
                    }
                }

                // Only emit results for seq >= client_ack (server never resends acked results).
                if seq < client_ack {
                    continue;
                }

                if let Some(raw) = opts.raw_result {
                    if ws.send(Message::Text(raw.into())).await.is_err() {
                        return;
                    }
                    continue;
                }
                let answers = synthesize_answers(&config, seq);
                {
                    let mut guard = streams.lock().unwrap();
                    if let Some(st) = guard.get_mut(&stream_id) {
                        st.last_result_out = Some(seq);
                    }
                }
                let res_msg = serde_json::json!({
                    "type": "result", "seq": seq, "answers": answers,
                    "error": null, "latency_ms": 12.5
                })
                .to_string();
                if ws.send(Message::Text(res_msg.into())).await.is_err() {
                    return;
                }
            }
            Message::Text(txt) => {
                if let Ok(parsed) = serde_json::from_str::<ClientMsg>(&txt) {
                    match parsed {
                        ClientMsg::Ack { seq } => {
                            let mut guard = streams.lock().unwrap();
                            if let Some(st) = guard.get_mut(&stream_id) {
                                st.server_ack = st.server_ack.max(seq);
                            }
                        }
                        ClientMsg::End => {
                            let ended = serde_json::json!({
                                "type": "ended", "reason": "client_ended", "duration_s": 1.0
                            })
                            .to_string();
                            let _ = ws.send(Message::Text(ended.into())).await;
                            let _ = ws
                                .close(Some(CloseFrame {
                                    code: CloseCode::Normal,
                                    reason: "ended".into(),
                                }))
                                .await;
                            return;
                        }
                    }
                }
            }
            Message::Close(_) => return,
            _ => {}
        }
    }
}

fn synthesize_answers(config: &StreamConfig, seq: u64) -> Vec<Answer> {
    config
        .questions
        .iter()
        .map(|q| match &q.kind {
            Kind::YesNo => Answer {
                question: q.id.clone(),
                value: Value::YesNo(seq >= 1),
                confidence: 0.94,
                heatmap: None,
            },
            Kind::Count => Answer {
                question: q.id.clone(),
                value: Value::Count((seq % 4) as f64 + 1.0),
                confidence: 0.91,
                heatmap: None,
            },
            Kind::Choice(opts) => Answer {
                question: q.id.clone(),
                value: Value::Choice(opts[(seq as usize) % opts.len()].clone()),
                confidence: 0.92,
                heatmap: None,
            },
            Kind::Moment => Answer {
                question: q.id.clone(),
                value: Value::Moment(seq == 2),
                confidence: 0.95,
                heatmap: None,
            },
            Kind::Points { heatmap } => Answer {
                question: q.id.clone(),
                value: Value::Points(vec![Point {
                    x: 0.5,
                    y: 0.4,
                    score: 0.9,
                }]),
                confidence: 0.9,
                heatmap: if *heatmap {
                    Some(Heatmap {
                        w: 2,
                        h: 2,
                        cells: vec![10, 200, 128, 255],
                    })
                } else {
                    None
                },
            },
            Kind::Boxes { heatmap } => Answer {
                question: q.id.clone(),
                value: Value::Boxes(vec![Rect {
                    x0: 0.1,
                    y0: 0.2,
                    x1: 0.5,
                    y1: 0.8,
                    score: 0.89,
                }]),
                confidence: 0.89,
                heatmap: if *heatmap {
                    Some(Heatmap {
                        w: 2,
                        h: 2,
                        cells: vec![1, 2, 3, 4],
                    })
                } else {
                    None
                },
            },
        })
        .collect()
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}
