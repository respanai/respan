use super::*;

fn handshake_error(error: tokio_tungstenite::tungstenite::Error) -> SpanError {
    if let tokio_tungstenite::tungstenite::Error::Http(response) = error {
        let body = response.body().as_deref().unwrap_or_default();
        return error_from_http(response.status().as_u16(), &String::from_utf8_lossy(body));
    }
    SpanError::Transport(format!("WebSocket connect failed: {error}"))
}

pub(super) fn build_ws_attach_url(
    ws_url: &str,
    token: &str,
    res: u16,
    ack: u64,
    image: Option<(u64, u64)>,
) -> Result<Url> {
    let mut url = Url::parse(ws_url)
        .map_err(|e| SpanError::InvalidConfig(format!("invalid ws_url: {e}")))?;
    // Parsing and serializing the entire query would rewrite opaque routing values.
    let routing = url
        .query()
        .unwrap_or_default()
        .split('&')
        .filter(|part| {
            let raw = part.split('=').next().unwrap_or_default();
            !part.is_empty()
                && !url::form_urlencoded::parse(raw.as_bytes()).any(|(key, _)| {
                    matches!(
                        key.as_ref(),
                        "res" | "token" | "ack" | "image_base" | "image_elapsed_ms"
                    )
                })
        })
        .collect::<Vec<_>>()
        .join("&");
    url.set_query(Some(&routing));
    {
        let mut pairs = url.query_pairs_mut();
        pairs
            .append_pair("token", token)
            .append_pair("ack", &ack.to_string())
            .append_pair("res", &res.to_string());
        if let Some((base, elapsed)) = image {
            pairs
                .append_pair("image_base", &base.to_string())
                .append_pair("image_elapsed_ms", &elapsed.to_string());
        }
    }
    Ok(url)
}

pub(super) fn close_code_to_error(code: u16, reason: String) -> SpanError {
    SpanError::Api {
        status: None,
        code: ErrorCode::from_ws_close(code),
        message: if reason.is_empty() {
            format!("WebSocket closed with code {code}")
        } else {
            reason
        },
    }
}

pub(super) type WsStream =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn await_ack(ws: &mut WsStream, deadline: Instant, resuming: bool) -> Result<Option<u64>> {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(SpanError::Transport(
                "timed out waiting for initial server ack".to_string(),
            ));
        }
        let next = tokio::time::timeout(remaining, ws.next())
            .await
            .map_err(|_| {
                SpanError::Transport("timed out waiting for initial server ack".to_string())
            })?;
        match next {
            Some(Ok(Message::Text(txt))) => {
                match ServerMsg::parse(&txt)? {
                    ServerMsg::Ack { seq } => return Ok(Some(seq)),
                    ServerMsg::Unknown { .. } | ServerMsg::Dropped { .. } => {
                        // Forward-compatible: ignore unrecognized server message types.
                    }
                    ServerMsg::Ended { .. } if resuming => return Ok(None),
                    ServerMsg::Ended { reason, .. } => {
                        return Err(SpanError::Protocol(format!(
                            "stream ended before initial ack: {reason}"
                        )));
                    }
                    ServerMsg::Error { code, message } => {
                        return Err(SpanError::from_server(&code, message))
                    }
                    ServerMsg::Result { .. } => {
                        return Err(SpanError::Protocol(
                            "expected initial server ack, received unexpected message".to_string(),
                        ));
                    }
                }
            }
            Some(Ok(Message::Ping(p))) => {
                if !send_message(ws, Message::Pong(p)).await {
                    return Err(SpanError::Transport("failed to send pong".into()));
                }
            }
            Some(Ok(Message::Pong(_))) => {}
            Some(Ok(Message::Close(frame))) => {
                let code = frame.as_ref().map(|c| c.code.into()).unwrap_or(1005u16);
                let reason = frame.map(|c| c.reason.to_string()).unwrap_or_default();
                if resuming {
                    match classify_close_code(code) {
                        CloseAction::CleanEnd => return Err(SpanError::Closed),
                        CloseAction::Reconnect => return Err(SpanError::Transport(reason)),
                        _ => {}
                    }
                }
                return Err(close_code_to_error(code, reason));
            }
            Some(Ok(_)) => {
                return Err(SpanError::Protocol(
                    "unexpected non-text frame before initial server ack".to_string(),
                ));
            }
            Some(Err(e)) => {
                return Err(SpanError::Transport(format!(
                    "WebSocket error before initial ack: {e}"
                )));
            }
            None => {
                return Err(SpanError::Transport(
                    "WebSocket closed before initial ack".to_string(),
                ));
            }
        }
    }
}

/// Apply a single deadline to the upgrade and initial ack, including ping writes.
/// A clean end on resume is terminal, while a new stream must first acknowledge.
pub(super) async fn connect_and_await_ack(
    url: &str,
    deadline: Instant,
    resuming: bool,
) -> Result<Option<(WsStream, u64)>> {
    let timeout = deadline
        .saturating_duration_since(Instant::now())
        .min(Duration::from_secs(WS_CONNECT_TIMEOUT_S));
    tokio::time::timeout(timeout, async {
        let (mut ws, _) = tokio_tungstenite::connect_async(url)
            .await
            .map_err(handshake_error)?;
        Ok(await_ack(&mut ws, deadline, resuming)
            .await?
            .map(|seq| (ws, seq)))
    })
    .await
    .map_err(|_| SpanError::Transport("WebSocket attach timed out".into()))?
}
