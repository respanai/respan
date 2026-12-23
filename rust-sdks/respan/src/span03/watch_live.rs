//! Original compressed video relay. The gateway must explicitly acknowledge
//! the encoding before any source data is transmitted.
use super::*;
use futures_util::stream::try_unfold;
use m3u8_rs::{MediaPlaylist, Playlist};
use tokio::time::{sleep, timeout};

struct Unit {
    data: Vec<u8>,
    pts: u64,
    flags: u8,
}

impl Unit {
    fn packet(self, index: u64) -> Message {
        let mut packet = Vec::with_capacity(self.data.len() + 17);
        packet.extend_from_slice(&index.to_be_bytes());
        packet.extend_from_slice(&self.pts.to_be_bytes());
        packet.push(self.flags);
        packet.extend_from_slice(&self.data);
        Message::Binary(packet.into())
    }
}

// Track only unacknowledged payload sizes. Inference results and input
// credits progress independently, and one ack can release several units.
struct Window {
    limit: usize,
    bytes_left: usize,
    sent: u64,
    sizes: std::collections::VecDeque<usize>,
}
impl Window {
    fn can_read(&self) -> bool {
        self.sizes.len() < self.limit && self.bytes_left > 0
    }
    fn reserve(&mut self, n: usize) -> Option<u64> {
        if !self.can_read() || n > self.bytes_left {
            return None;
        }
        let index = self.sent;
        self.sizes.push_back(n);
        self.sent += 1;
        self.bytes_left -= n;
        Some(index)
    }
    fn acknowledge(&mut self, next: u64) -> Result<()> {
        let previous = self.sent - self.sizes.len() as u64;
        if next <= previous || next > self.sent {
            return Err(protocol("invalid input acknowledgement"));
        }
        self.bytes_left += self
            .sizes
            .drain(..(next - previous) as usize)
            .sum::<usize>();
        Ok(())
    }
}

fn validate_hello(text: &str, encoding: &str) -> Result<Window> {
    #[derive(Deserialize)]
    struct Hello {
        encoding: String,
        input_next: u64,
        #[serde(default, deserialize_with = "present_integer")]
        input_window: Option<usize>,
        #[serde(default, deserialize_with = "present_integer")]
        input_window_bytes: Option<usize>,
    }
    // Missing both fields is legacy negotiation. Explicit null is invalid.
    fn present_integer<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<Option<usize>, D::Error> {
        <usize as serde::Deserialize>::deserialize(d).map(Some)
    }
    match ServerMsg::parse(text)? {
        ServerMsg::Error { code, message } => {
            return Err(SpanError::from_server(&code, message))
        }
        ServerMsg::Ack { seq: 0 } => {}
        _ => return Err(protocol("invalid initial acknowledgement")),
    }
    let hello: Hello = response_object(text, "compressed input ack")?;
    if hello.encoding != encoding || hello.input_next != 0 {
        return Err(protocol("gateway did not accept compressed input"));
    }
    let (limit, bytes_left) = match (hello.input_window, hello.input_window_bytes) {
        (None, None) => (1, MAX_UNIT),
        (Some(n @ 1..=32), Some(capacity)) if (MAX_UNIT..=2 * MAX_UNIT).contains(&capacity) => {
            (n, capacity)
        }
        _ => return Err(protocol("invalid compressed input window")),
    };
    Ok(Window {
        limit,
        bytes_left,
        sent: 0,
        sizes: std::collections::VecDeque::with_capacity(limit),
    })
}

type Incoming = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>;
async fn read_text(
    ws: &mut (impl futures_util::Stream<Item = Incoming> + Unpin),
) -> Result<String> {
    timeout(READ_TIMEOUT, async {
        loop {
            match ws.next().await {
                Some(Ok(Message::Text(text))) if text.len() > MAX_UNIT => {
                    return Err(protocol("compressed result too large"))
                }
                Some(Ok(Message::Text(text))) => return Ok(text.to_string()),
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
                _ => return Err(transport("compressed stream disconnected")),
            }
        }
    })
    .await
    .map_err(|_| transport("compressed stream timed out"))?
}

// Keep the current send pinned while receiving results. Cancelling a partial
// send and retrying it could duplicate a packet. One cumulative result ACK
// suffices even if multiple results arrive while the socket is backpressured.
async fn drive_relay(
    ws: impl Sink<Message> + futures_util::Stream<Item = Incoming> + Unpin,
    units: impl futures_util::Stream<Item = Result<Unit>>,
    mut window: Window,
    mut results: Results<impl FnMut(FrameResult) -> bool>,
) -> Result<()> {
    let (mut writer, mut reader) = ws.split();
    futures_util::pin_mut!(units);
    let mut staged: Option<Unit> = None;
    let mut ack = 0;
    let (mut eof, mut end_sent) = (false, false);
    loop {
        let outbound = if ack != 0 {
            let seq = std::mem::take(&mut ack);
            Some(Message::Text(
                serde_json::json!({"type":"ack","seq":seq})
                    .to_string()
                    .into(),
            ))
        } else if let Some(unit) = staged.take() {
            if let Some(index) = window.reserve(unit.data.len()) {
                Some(unit.packet(index))
            } else {
                staged = Some(unit);
                None
            }
        } else if eof && !end_sent && window.sizes.is_empty() {
            end_sent = true;
            Some(Message::Text(r#"{"type":"end"}"#.into()))
        } else {
            None
        };
        let writing = outbound.is_some();
        let write = async {
            if let Some(msg) = outbound {
                if !send_message(&mut writer, msg).await {
                    // Preserve a terminal error or clean end already in flight.
                    sleep(FAILED_WRITE_GRACE).await;
                    return Err(transport("compressed stream write failed"));
                }
            }
            Ok(())
        };
        tokio::pin!(write);
        loop {
            let text = tokio::select! {
                status = &mut write, if writing => {
                    status?;
                    break;
                }
                incoming = read_text(&mut reader) => incoming?,
                input = units.try_next(), if !writing && staged.is_none() && !eof && window.can_read() => {
                    staged = input?;
                    eof = staged.is_none();
                    if staged.as_ref().is_some_and(|unit|unit.data.is_empty() || unit.data.len() > MAX_UNIT) {
                        return Err(invalid("invalid compressed packet size"));
                    }
                    break;
                }
            };
            match results.deliver(&text)? {
                Delivery::End if !end_sent => return Err(protocol("premature stream end")),
                Delivery::End | Delivery::Stop => return Ok(()),
                Delivery::Ack(seq) => ack = ack.max(seq),
                Delivery::Continue => {
                    let msg: serde_json::Value = response_object(&text, "input ack")?;
                    if msg["type"] == "input_ack" {
                        let next = msg["next"]
                            .as_u64()
                            .ok_or_else(|| protocol("missing input cursor"))?;
                        window.acknowledge(next)?;
                    }
                }
            }
            if !writing {
                break;
            }
        }
    }
}

impl SpanClient {
    async fn relay(
        &self,
        encoding: &str,
        units: impl futures_util::Stream<Item = Result<Unit>>,
        config: StreamConfig,
        cb: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        let created = self.create_stream(&config).await?;
        let mut cleanup = PendingAttach {
            client: self,
            id: Some(created.id),
            runtime: tokio::runtime::Handle::current(),
        };
        let outcome = async {
            let mut url = build_ws_attach_url(&created.ws_url, &created.token, 0, None)?;
            url.query_pairs_mut()
                .append_pair("encoding", encoding)
                .append_pair("fps", "5")
                .append_pair("res", &config.res.to_string());
            let (mut ws, _) = timeout(
                Duration::from_secs(WS_CONNECT_TIMEOUT_S),
                tokio_tungstenite::connect_async(url.as_str()),
            )
            .await
            .map_err(|_| transport("attach timed out"))?
            .map_err(|_| transport("cannot attach compressed input"))?;
            let window = validate_hello(&read_text(&mut ws).await?, encoding)?;
            drive_relay(ws, units, window, Results::new(config, cb)).await
        }
        .await;
        if let Some(task) = cleanup.rollback() {
            let _ = task.await;
        }
        outcome
    }

    pub(super) async fn mpegts(
        &self,
        source: Reader,
        config: StreamConfig,
        cb: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        let chunks = try_unfold(source, |mut r| async move {
            let mut data = Vec::with_capacity(64 * 188);
            (&mut r)
                .take(64 * 188)
                .read_to_end(&mut data)
                .await
                .map_err(io_err)?;
            if data.is_empty() {
                return Ok(None);
            }
            if data.chunks(188).any(|p| p.len() != 188 || p[0] != 0x47) {
                return Err(protocol("invalid TS packet"));
            }
            Ok(Some((
                Unit {
                    data,
                    pts: 0,
                    flags: 0,
                },
                r,
            )))
        });
        self.relay("mpegts", chunks, config, cb).await
    }

    pub(super) async fn rtsp(
        &self,
        url: Url,
        config: StreamConfig,
        cb: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        let camera = crate::span03::Vp9Source::camera(url.as_str())
            .await
            .map_err(|e| transport(&format!("camera capture failed: {e}")))?;
        let codec = camera.codec;
        let units = try_unfold((camera, true), |(mut camera, first)| async move {
            let Some(data) = camera.next_frame().await.map_err(io_err)? else {
                return Ok(None);
            };
            let unit = Unit {
                data,
                flags: u8::from(first),
                pts: camera.pts,
            };
            Ok(Some((unit, (camera, false))))
        });
        if codec == "mjpg" {
            return self.images(units.map_ok(|u| u.data), config, cb).await;
        }
        self.relay(codec, units, config, cb).await
    }

    pub(super) async fn hls(
        &self,
        http: &Client,
        mut url: Url,
        data: Vec<u8>,
        config: StreamConfig,
        cb: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        let list = match m3u8_rs::parse_playlist_res(&data)
            .map_err(|_| protocol("invalid HLS playlist"))?
        {
            Playlist::MasterPlaylist(master) => {
                if !master.session_key.is_empty() {
                    return Err(invalid("encrypted HLS is unsupported"));
                }
                let variant = master
                    .variants
                    .iter()
                    .find(|v| !v.is_i_frame)
                    .ok_or_else(|| protocol("missing HLS variant"))?;
                url = resolve(&url, &variant.uri)?;
                playlist(http, &url).await?
            }
            Playlist::MediaPlaylist(list) => list,
        };
        let fmp4 = validate_playlist(&list)?;
        let state = Hls {
            http,
            url,
            seq: list.media_sequence,
            list,
            init: None,
            fmp4,
        };
        let units = try_unfold(state, |mut state| async move {
            Ok(state.next().await?.map(|u| (u, state)))
        });
        self.relay(if fmp4 { "fmp4" } else { "mpegts" }, units, config, cb)
            .await
    }
}

fn validate_playlist(list: &MediaPlaylist) -> Result<bool> {
    let first = list
        .segments
        .first()
        .ok_or_else(|| protocol("empty HLS playlist"))?;
    for seg in &list.segments {
        if seg
            .key
            .as_ref()
            .is_some_and(|key| key.method != m3u8_rs::KeyMethod::None)
        {
            return Err(invalid("encrypted HLS is unsupported"));
        }
        if seg.byte_range.is_some()
            || seg.map.as_ref().is_some_and(|m| m.byte_range.is_some())
            || seg.unknown_tags.iter().any(|t| t.tag == "EXT-X-GAP")
        {
            return Err(invalid("unsupported HLS segment"));
        }
    }
    Ok(first.map.is_some())
}

fn resolve(base: &Url, reference: &str) -> Result<Url> {
    let url = base
        .join(reference)
        .map_err(|_| invalid("invalid HLS link"))?;
    if base.scheme() == "https" && url.scheme() != "https" {
        return Err(invalid("insecure HLS link"));
    }
    Ok(url)
}

async fn playlist(http: &Client, url: &Url) -> Result<MediaPlaylist> {
    let data = read_limited(reader(fetch(http, url.clone()).await?), 1 << 20).await?;
    m3u8_rs::parse_media_playlist_res(&data).map_err(|_| protocol("invalid HLS playlist"))
}

struct Hls<'a> {
    http: &'a Client,
    url: Url,
    seq: u64,
    list: MediaPlaylist,
    init: Option<String>,
    fmp4: bool,
}
impl Hls<'_> {
    async fn next(&mut self) -> Result<Option<Unit>> {
        loop {
            let i = self
                .seq
                .checked_sub(self.list.media_sequence)
                .ok_or_else(|| protocol("HLS segment gap"))?;
            if let Some(segment) = self.list.segments.get(i as usize) {
                let map = segment
                    .map
                    .as_ref()
                    .filter(|m| self.init.as_ref() != Some(&m.uri));
                let (uri, flags) = if let Some(m) = map {
                    self.init = Some(m.uri.clone());
                    (&m.uri, 2)
                } else {
                    self.seq = self
                        .seq
                        .checked_add(1)
                        .ok_or_else(|| protocol("HLS sequence overflow"))?;
                    (&segment.uri, if segment.discontinuity { 4 } else { 0 })
                };
                let response = fetch(self.http, resolve(&self.url, uri)?).await?;
                return Ok(Some(Unit {
                    data: read_limited(reader(response), MAX_UNIT).await?,
                    pts: 0,
                    flags,
                }));
            }
            if self.list.end_list {
                return Ok(None);
            }
            sleep(Duration::from_millis(
                self.list.target_duration.clamp(1, 30) * 500,
            ))
            .await;
            self.list = playlist(self.http, &self.url).await?;
            if validate_playlist(&self.list)? != self.fmp4 {
                return Err(protocol("HLS encoding changed"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_explicit_encoding_and_initial_cursor() {
        let valid = r#"{"type":"ack","seq":0,"encoding":"h264","input_next":0}"#;
        assert!(validate_hello(valid, "h264").is_ok());
        assert!(validate_hello(valid, "h265").is_err());
        for cursor in ["null", "1", "false", "-1"] {
            assert!(validate_hello(
                &valid.replace("next\":0", &format!("next\":{cursor}")),
                "h264"
            )
            .is_err());
        }
        assert!(validate_hello(r#"{"type":"ack","seq":0,"encoding":"h264"}"#, "h264").is_err());
    }
}

#[cfg(test)]
mod window_tests {
    use super::*;
    fn hello(fields: &str) -> Result<Window> {
        let input = format!(r#"{{"type":"ack","seq":0,"encoding":"h265","input_next":0{fields}}}"#);
        validate_hello(&input, "h265")
    }
    #[tokio::test]
    async fn reads_during_blocked_send() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio_tungstenite::{tungstenite::protocol::Role, WebSocketStream};
        for failure in [false, true] {
            let (client, mut peer) = tokio::io::duplex(64);
            let ws = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
            // A single byte proves the write started, but the packet cannot
            // fit in the pipe. Keep the read half open until the callback runs.
            let task = tokio::spawn(async move {
                peer.read_u8().await.unwrap();
                let msg = if failure {
                    r#"{"type":"error","message":"camera rejected"}"#
                } else {
                    r#"{"type":"result","seq":0,"answers":[]}"#
                };
                peer.write_all(&[0x81, msg.len() as u8]).await.unwrap();
                peer.write_all(msg.as_bytes()).await.unwrap();
                peer
            });
            let units = futures_util::stream::iter([Ok(Unit {
                data: vec![0; 1024],
                pts: 0,
                flags: 1,
            })]);
            let results = Results::new(StreamConfig::default(), |_| false);
            let result = timeout(
                Duration::from_secs(2),
                drive_relay(ws, units, hello("").unwrap(), results),
            )
            .await
            .expect("result blocked behind a pending send");
            if failure {
                assert!(result.unwrap_err().to_string().contains("camera rejected"));
            } else {
                result.unwrap()
            }
            drop(task.await.unwrap());
        }
    }
    #[test]
    fn window_handshake() {
        let mut legacy = hello("").unwrap();
        assert_eq!(legacy.reserve(1), Some(0));
        assert!(!legacy.can_read());
        for fields in [
            r#","input_window":8"#,
            r#","input_window_bytes":16777216"#,
            r#","input_window":null,"input_window_bytes":null"#,
            r#","input_window":8.0,"input_window_bytes":16777216"#,
            r#","input_window":8,"input_window_bytes":"16777216""#,
            r#","input_window":0,"input_window_bytes":16777216"#,
            r#","input_window":33,"input_window_bytes":16777216"#,
            r#","input_window":8,"input_window_bytes":16777215"#,
            r#","input_window":8,"input_window_bytes":33554433"#,
        ] {
            assert!(hello(fields).is_err(), "accepted {fields}");
        }
    }
    #[test]
    fn credit_tracks_count_and_payload_only() {
        let mut w = hello(r#","input_window":8,"input_window_bytes":16777216"#).unwrap();
        assert_eq!(w.reserve(MAX_UNIT - 17), Some(0));
        assert_eq!(w.reserve(18), None);
        assert_eq!(w.reserve(17), Some(1));
        assert!(!w.can_read());
        assert!(w.acknowledge(3).is_err());
        w.acknowledge(1).unwrap();
        assert_eq!(w.bytes_left, MAX_UNIT - 17);
        assert!(w.acknowledge(1).is_err());
        assert_eq!(w.reserve(5), Some(2));
        w.acknowledge(3).unwrap();
        assert_eq!(w.bytes_left, MAX_UNIT);
        assert!(w.acknowledge(2).is_err());
        let mut w = hello(r#","input_window":32,"input_window_bytes":33554432"#).unwrap();
        for cycle in 1..=3 {
            for i in 1..=32 {
                assert_eq!(w.reserve(i), Some((cycle - 1) * 32 + i as u64 - 1))
            }
            assert_eq!(w.reserve(1), None);
            w.acknowledge(32 * cycle).unwrap();
            assert_eq!(w.bytes_left, 2 * MAX_UNIT);
        }
    }
}
