//! Source routing, image backpressure, and video result handling.
use super::*;
use futures_util::TryStreamExt;
use reqwest::{Client, Response};
use serde::Deserialize;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio_util::{
    codec::{FramedRead, LinesCodec},
    io::{ReaderStream, StreamReader},
};

#[path = "watch_live.rs"]
mod live;
#[path = "watch_upload.rs"]
mod upload;

const MAX_IMAGE: usize = 4 << 20;
const MAX_UNIT: usize = 16 << 20;
const MAX_VIDEO: u64 = 500_000_000;
type Reader = Box<dyn AsyncRead + Unpin + Send>;

fn protocol(message: &str) -> SpanError {
    SpanError::Protocol(message.into())
}
fn invalid(message: &str) -> SpanError {
    SpanError::InvalidConfig(message.into())
}
fn transport(message: &str) -> SpanError {
    SpanError::Transport(message.into())
}
fn http_err(e: reqwest::Error) -> SpanError {
    transport(&e.without_url().to_string())
}
fn io_err(_: std::io::Error) -> SpanError {
    transport("reading source failed")
}

fn reader(response: Response) -> Reader {
    Box::new(StreamReader::new(
        response
            .bytes_stream()
            .map_err(|_| std::io::Error::other("source disconnected")),
    ))
}

async fn read_limited(source: impl AsyncRead + Unpin, limit: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    source
        .take(limit as u64 + 1)
        .read_to_end(&mut data)
        .await
        .map_err(io_err)?;
    if data.len() > limit {
        return Err(invalid("source unit too large"));
    }
    Ok(data)
}

async fn fetch(http: &Client, url: Url) -> Result<Response> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(invalid("expected HTTP(S) source"));
    }
    let response = http.get(url).send().await.map_err(http_err)?;
    if response.status() != 200 {
        return Err(transport(&format!("source HTTP {}", response.status())));
    }
    Ok(response)
}

fn image(data: &[u8]) -> bool {
    let signatures: &[&[u8]] = &[
        b"\xff\xd8\xff",
        b"\x89PNG\r\n\x1a\n",
        b"GIF87a",
        b"GIF89a",
        b"BM",
        b"II*\0",
        b"MM\0*",
    ];
    signatures.iter().any(|s| data.starts_with(s))
        || (data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP"))
        || (data.get(4..8) == Some(b"ftyp")
            && matches!(
                data.get(8..12),
                Some(b"avif" | b"avis" | b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1" | b"msf1")
            ))
}

/// Options for the high-level watch API.
#[derive(Debug, Clone, Copy, Default)]
pub struct WatchOptions {
    /// Encode local files and RTSP sources to VP9 at 5 fps instead of forwarding the original media.
    pub encode_locally: bool,
}

impl SpanClient {
    /// Watch a file or RTSP camera with optional local VP9 encoding.
    pub async fn watch_with_options(
        &self,
        input: &str,
        config: impl Into<StreamConfig>,
        options: WatchOptions,
        on_result: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        if !options.encode_locally {
            return self.watch(input, config, on_result).await;
        }
        let config = config.into();
        config.validate()?;
        let live = input.starts_with("rtsp://") || input.starts_with("rtsps://");
        if input.contains("://") && !live {
            return Err(invalid(
                "local encoding requires a file path or RTSP camera",
            ));
        }
        let mut source = crate::span03::Vp9Source::open(
            input,
            crate::span03::Vp9SourceOptions {
                res: config.res.into(),
                ..Default::default()
            },
        )
        .await
        .map_err(|e| transport(&format!("VP9 capture failed: {e}")))?;
        let stream = self.connect(config, Default::default()).await?;
        let send = async {
            let mut t = 0;
            let mut next_send = tokio::time::Instant::now();
            while let Some(frame) = source.next_frame().await.map_err(io_err)? {
                stream.watch_capacity().await?;
                if live {
                    stream.send_vp9(frame)?;
                } else {
                    tokio::time::sleep_until(next_send).await;
                    next_send = tokio::time::Instant::now() + std::time::Duration::from_millis(200);
                    stream.send_vp9_at(frame, t)?;
                    t += 200;
                }
            }
            Ok(())
        };
        stream.drive_watch(send, on_result).await
    }

    /// Read a local image/video, HTTP(S) source or RTSP camera without a local
    /// encoder. Return false from the callback to stop.
    /// Pass a string for yes/no, a [`crate::span03::Question`], a vector of questions,
    /// or a complete [`StreamConfig`]. Shorthand questions get q1, q2, ...
    /// skipping explicit IDs.
    pub async fn watch(
        &self,
        input: &str,
        config: impl Into<StreamConfig>,
        mut on_result: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        let config = config.into();
        config.validate()?;
        let url = if input.contains("://") {
            Some(Url::parse(input).map_err(|_| invalid("invalid source URL"))?)
        } else {
            None
        };
        let http = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(60))
            .build()
            .map_err(http_err)?;
        let (mut source, size): (Reader, Option<u64>) = if let Some(ref address) = url {
            if matches!(address.scheme(), "rtsp" | "rtsps") {
                return self.rtsp(address.clone(), config, on_result).await;
            }
            let response = fetch(&http, address.clone()).await?;
            let media = response
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if response.content_length().is_none()
                && media
                    .split(';')
                    .next()
                    .is_some_and(|m| m.trim().eq_ignore_ascii_case("video/mp2t"))
            {
                return self.mpegts(reader(response), config, on_result).await;
            }
            if media
                .to_ascii_lowercase()
                .starts_with("multipart/x-mixed-replace")
            {
                let mime = media
                    .parse::<mime::Mime>()
                    .map_err(|_| protocol("invalid MJPEG content type"))?;
                let boundary = mime
                    .get_param(mime::BOUNDARY)
                    .map(|s| s.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| protocol("missing MJPEG boundary"))?;
                return self.mjpeg(response, boundary, config, on_result).await;
            }
            let size = response.content_length();
            (reader(response), size)
        } else {
            let file = tokio::fs::File::open(input).await.map_err(io_err)?;
            let meta = file.metadata().await.map_err(io_err)?;
            if !meta.is_file() {
                return Err(invalid("expected regular file"));
            }
            (Box::new(file), Some(meta.len()))
        };
        let mut prefix = Vec::new();
        (&mut source)
            .take(12)
            .read_to_end(&mut prefix)
            .await
            .map_err(io_err)?;
        if prefix.is_empty() {
            return Err(invalid("empty input"));
        }
        // Preserve animation for GIF files. watch_images explicitly selects a still.
        let still = image(&prefix) && !prefix.starts_with(b"GIF8");
        let hls = prefix.starts_with(b"#EXTM3U");
        let source: Reader = Box::new(std::io::Cursor::new(prefix).chain(source));
        if still {
            return self
                .watch_images([read_limited(source, MAX_IMAGE).await?], config, on_result)
                .await;
        }
        if hls {
            let url = url.ok_or_else(|| invalid("HLS requires HTTP(S) URL"))?;
            return self
                .hls(
                    &http,
                    url,
                    read_limited(source, 1 << 20).await?,
                    config,
                    on_result,
                )
                .await;
        }
        let query = video_query(&config)?;
        let mut results = Results::new(config, &mut on_result);
        let Some(size) = size.filter(|n| *n <= MAX_VIDEO) else {
            return self.upload_video(source, &query, &mut results).await;
        };
        let response = self.post_recording(&http, source, size, &query).await?;
        if response.status() == 413 {
            // Retry only an explicit rejection, never an ambiguous upload failure.
            drop(response);
            let replay: Reader = if let Some(url) = url {
                let response = fetch(&http, url).await?;
                if response.content_length() != Some(size) {
                    return Err(transport("source changed during upload"));
                }
                reader(response)
            } else {
                Box::new(tokio::fs::File::open(input).await.map_err(io_err)?)
            };
            return self.upload_video(replay, &query, &mut results).await;
        }
        results.read_recording(response).await
    }

    async fn post_recording(
        &self,
        http: &Client,
        source: Reader,
        size: u64,
        query: &str,
    ) -> Result<Response> {
        let mut request = http
            .post(format!("{}/v1/streams/videos?{query}", self.base_url))
            .header("Content-Length", size)
            .header("Content-Type", "application/octet-stream")
            .body(reqwest::Body::wrap_stream(ReaderStream::new(source)));
        if !self.api_key.is_empty() {
            request = request.header("Authorization", self.auth_header())
        }
        request.send().await.map_err(http_err)
    }

    async fn mjpeg(
        &self,
        response: Response,
        boundary: &str,
        config: StreamConfig,
        on_result: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        let limits = multer::Constraints::new()
            .size_limit(multer::SizeLimit::new().per_field(MAX_IMAGE as u64));
        let mut parts = multer::Multipart::with_constraints(
            response.bytes_stream(),
            boundary.trim_start_matches("--"),
            limits,
        );
        let images = futures_util::stream::try_unfold(&mut parts, |p| async move {
            let Some(field) = p
                .next_field()
                .await
                .map_err(|_| protocol("malformed MJPEG stream"))?
            else {
                return Ok(None);
            };
            let data = field
                .bytes()
                .await
                .map_err(|_| protocol("invalid MJPEG image"))?;
            Ok(Some((data.to_vec(), p)))
        });
        self.images(images, config, on_result).await
    }

    /// Forward images independently of model results, with bounded read-ahead.
    pub async fn watch_images(
        &self,
        images: impl IntoIterator<Item = Vec<u8>>,
        config: impl Into<StreamConfig>,
        on_result: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        self.images(
            futures_util::stream::iter(images.into_iter().map(Ok)),
            config.into(),
            on_result,
        )
        .await
    }
    async fn images(
        &self,
        images: impl futures_util::Stream<Item = Result<Vec<u8>>>,
        config: StreamConfig,
        cb: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        config.validate()?;
        futures_util::pin_mut!(images);
        let Some(first) = images.try_next().await? else {
            return Ok(());
        };
        validate_image(&first)?;
        let stream = self.connect(config, Default::default()).await?;
        let send = async {
            stream.send_image(first)?;
            while let Some(data) = images.try_next().await? {
                validate_image(&data)?;
                stream.watch_capacity().await?;
                stream.send_image(data)?;
            }
            Ok(())
        };
        stream.drive_watch(send, cb).await
    }
}

fn validate_image(data: &[u8]) -> Result<()> {
    if data.len() > MAX_IMAGE || !image(data) {
        return Err(invalid("unsupported or oversized image"));
    }
    Ok(())
}

impl LiveStream {
    // This watch owns the sole sender. Wait until fewer than eight commands
    // are queued, then release the permits for send_image or send_vp9.
    async fn watch_capacity(&self) -> Result<()> {
        const WINDOW: usize = 8;
        let _capacity = self
            .cmd_tx
            .reserve_many(MAX_OUTBOUND_QUEUE - WINDOW + 1)
            .await
            .map_err(|_| self.last_error().unwrap_or(SpanError::Closed))?;
        Ok(())
    }

    async fn drive_watch(
        &self,
        send: impl std::future::Future<Output = Result<()>>,
        mut cb: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        let receive = async {
            while let Some(result) = self.receive_result(None).await? {
                if !cb(result) {
                    break;
                }
            }
            Ok(())
        };
        tokio::pin!(receive);
        // A callback stop or receive error cancels even a pending source read.
        // At EOF close flushes queued frames while results continue to drain.
        let outcome = tokio::select! {
            received = &mut receive => received,
            sent = send => match sent {
                Ok(()) => {
                    let (closed, received) = tokio::join!(self.close(), receive);
                    return received.and(closed);
                }
                Err(err) => Err(err),
            }
        };
        outcome.and(self.close().await)
    }
}

fn video_query(cfg: &StreamConfig) -> Result<String> {
    let mut query = url::form_urlencoded::Serializer::new(String::new());
    query
        .append_pair("model", &cfg.model)
        .append_pair("fps", "5")
        .append_pair("res", &cfg.res.to_string())
        .append_pair(
            "questions",
            &serde_json::to_string(&cfg.questions).map_err(|_| invalid("invalid questions"))?,
        );
    if !cfg.answers_per_s.is_empty() {
        query.append_pair(
            "answers_per_s",
            &serde_json::to_string(&cfg.answers_per_s).map_err(|_| invalid("invalid rates"))?,
        );
    }
    Ok(query.finish())
}

enum Delivery {
    End,
    Stop,
    Ack(u64),
    Continue,
}
struct Results<F> {
    kinds: BTreeMap<String, Kind>,
    cb: F,
}
impl<F: FnMut(FrameResult) -> bool> Results<F> {
    fn new(cfg: StreamConfig, cb: F) -> Self {
        Self {
            kinds: cfg.questions.into_iter().map(|q| (q.id, q.kind)).collect(),
            cb,
        }
    }
    async fn read_recording(&mut self, response: Response) -> Result<()> {
        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body = read_limited(reader(response), 64 << 10).await?;
            return Err(error_from_http(status, &String::from_utf8_lossy(&body)));
        }
        let mut lines =
            FramedRead::new(reader(response), LinesCodec::new_with_max_length(MAX_UNIT));
        while let Some(line) = lines.next().await {
            let line = line.map_err(|_| protocol("unreadable video response"))?;
            if !line.trim().is_empty()
                && matches!(self.deliver(&line)?, Delivery::Stop | Delivery::End)
            {
                return Ok(());
            }
        }
        Err(protocol("video ended without terminal message"))
    }

    fn deliver(&mut self, text: &str) -> Result<Delivery> {
        match ServerMsg::parse(text)? {
            ServerMsg::Error { code, message } => Err(SpanError::from_server(&code, message)),
            ServerMsg::Ended { .. } => Ok(Delivery::End),
            ServerMsg::Dropped { seq: Some(seq), .. } => Ok(Delivery::Ack(seq + 1)),
            ServerMsg::Result {
                seq,
                client_seq,
                answers,
                error,
                latency_ms,
            } => {
                #[derive(Deserialize)]
                struct Stamp {
                    #[serde(default)]
                    video_ms: f64,
                }
                let stamp: Stamp = response_object(text, "video timestamp")?;
                if stamp.video_ms < 0.0 {
                    return Err(protocol("negative video timestamp"));
                }
                let answers = answers.unwrap_or_default();
                delivery::validate_answers(&answers, &self.kinds)?;
                let frame = FrameResult {
                    seq,
                    client_seq,
                    t: stamp.video_ms / 1000.0,
                    answers,
                    latency_ms,
                    error: error.map(|e| match e {
                        serde_json::Value::String(s) => s,
                        other => other.to_string(),
                    }),
                };
                if !(self.cb)(frame) {
                    return Ok(Delivery::Stop);
                }
                Ok(Delivery::Ack(
                    seq.checked_add(1)
                        .ok_or_else(|| protocol("invalid result sequence"))?,
                ))
            }
            _ => Ok(Delivery::Continue),
        }
    }
}
