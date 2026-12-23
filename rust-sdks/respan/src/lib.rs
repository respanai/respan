//! Native Gateway clients and Span-03. No automatic instrumentation.
use futures_util::StreamExt;
pub mod span03;
use reqwest::{Client, Response, Url};
use serde_json::Value;
use span03::SpanClient;
pub use span03::{FrameResult, LiveStream, StreamConfig};
use std::{env, time::Duration};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Invalid gateway URL, API key or request body")]
    Invalid,
    #[error("Gateway HTTP {status}")]
    Gateway { status: u16, body: String },
    #[error(transparent)]
    Http(#[from] reqwest::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Span(#[from] span03::SpanError),
}
pub type Result<T> = std::result::Result<T, Error>;

pub struct Respan {
    http: Client,
    base: Url,
    key: String,
    span: SpanClient,
}

impl Respan {
    pub fn from_env() -> Result<Self> {
        Self::new(
            env::var("RESPAN_API_KEY").unwrap_or_default(),
            env::var("RESPAN_GATEWAY_URL").ok().as_deref(),
        )
    }
    pub fn new(key: impl Into<String>, gateway_url: Option<&str>) -> Result<Self> {
        let key = key.into();
        if key.trim().is_empty() || key.contains(['\r', '\n']) {
            return Err(Error::Invalid);
        }
        let root = gateway_url
            .filter(|s| !s.is_empty())
            .unwrap_or("https://gateway.respan.ai")
            .trim_end_matches('/');
        let base = Url::parse(&format!("{root}/")).map_err(|_| Error::Invalid)?;
        let http = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(120))
            .build()?;
        let span = SpanClient::new(&key, Some(root))?;
        Ok(Self {
            http,
            base,
            key,
            span,
        })
    }
    pub async fn watch(
        &self,
        input: &str,
        questions: impl Into<StreamConfig>,
        callback: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        Ok(self.span.watch(input, questions, callback).await?)
    }
    pub async fn watch_with_options(
        &self,
        input: &str,
        questions: impl Into<StreamConfig>,
        options: span03::WatchOptions,
        callback: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        Ok(self
            .span
            .watch_with_options(input, questions, options, callback)
            .await?)
    }
    pub async fn watch_images(
        &self,
        images: impl IntoIterator<Item = Vec<u8>>,
        questions: impl Into<StreamConfig>,
        callback: impl FnMut(FrameResult) -> bool,
    ) -> Result<()> {
        Ok(self.span.watch_images(images, questions, callback).await?)
    }
    pub fn span03(&self) -> &SpanClient {
        &self.span
    }
    pub fn streams(&self) -> Streams<'_> {
        Streams(&self.span)
    }
    pub fn chat(&self) -> Chat<'_> {
        Chat(self)
    }
    pub fn messages(&self) -> Endpoint<'_> {
        Endpoint(self, Some("v1/messages"))
    }
    pub fn responses(&self) -> Endpoint<'_> {
        Endpoint(self, Some("v1/responses"))
    }
    pub fn models(&self) -> Models<'_> {
        Models(Endpoint(self, None))
    }
}

pub struct Streams<'a>(&'a SpanClient);
impl Streams<'_> {
    pub async fn create(&self, config: &StreamConfig) -> Result<span03::CreateStreamResponse> {
        Ok(self.0.create_stream(config).await?)
    }
    pub async fn get(&self, id: &str) -> Result<span03::StreamStatus> {
        Ok(self.0.get_stream(id).await?)
    }
    pub async fn delete(&self, id: &str) -> Result<()> {
        Ok(self.0.delete_stream(id).await?)
    }
    pub async fn connect(&self, config: StreamConfig) -> Result<LiveStream> {
        self.connect_with_filters(config, Default::default()).await
    }
    pub async fn connect_with_filters(
        &self,
        config: StreamConfig,
        filters: std::collections::BTreeMap<String, span03::FilterOptions>,
    ) -> Result<LiveStream> {
        Ok(self.0.connect(config, filters).await?)
    }
}
pub struct Chat<'a>(&'a Respan);
impl<'a> Chat<'a> {
    pub fn completions(&self) -> Endpoint<'a> {
        Endpoint(self.0, Some("v1/chat/completions"))
    }
}
pub struct Models<'a>(Endpoint<'a>);
impl Models<'_> {
    pub async fn generate_content(&self, body: Value) -> Result<Value> {
        self.0.create(body).await
    }
    pub async fn generate_content_stream(
        &self,
        body: Value,
        callback: impl FnMut(Value) -> bool,
    ) -> Result<()> {
        self.0.stream(body, callback).await
    }
}
pub struct Endpoint<'a>(&'a Respan, Option<&'static str>);
impl Endpoint<'_> {
    async fn post(&self, mut input: Value, stream: bool) -> Result<Response> {
        let body = input.as_object_mut().ok_or(Error::Invalid)?;
        let client = self.0;
        let url = if let Some(path) = self.1 {
            if stream {
                body.insert("stream".into(), Value::Bool(true));
            } else if body.get("stream") == Some(&Value::Bool(true)) {
                return Err(Error::Invalid);
            }
            client.base.join(path).map_err(|_| Error::Invalid)?
        } else {
            let model = body.remove("model").ok_or(Error::Invalid)?;
            let model = model
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or(Error::Invalid)?;
            let mut url = client
                .base
                .join("v1beta/models")
                .map_err(|_| Error::Invalid)?;
            let action = if stream {
                "streamGenerateContent"
            } else {
                "generateContent"
            };
            url.path_segments_mut()
                .map_err(|_| Error::Invalid)?
                .push(&format!("{model}:{action}"));
            if stream {
                url.set_query(Some("alt=sse"))
            }
            url
        };
        let response = client
            .http
            .post(url)
            .bearer_auth(&client.key)
            .json(&body)
            .send()
            .await?;
        if !response.status().is_success() {
            return Err(Error::Gateway {
                status: response.status().as_u16(),
                body: response.text().await?,
            });
        }
        Ok(response)
    }
    pub async fn create(&self, input: Value) -> Result<Value> {
        Ok(self.post(input, false).await?.json().await?)
    }
    /// Return false from the callback to close the response early.
    pub async fn stream(
        &self,
        input: Value,
        mut callback: impl FnMut(Value) -> bool,
    ) -> Result<()> {
        let mut chunks = self.post(input, true).await?.bytes_stream();
        let mut pending = Vec::new();
        let mut data = Vec::new();
        while let Some(chunk) = chunks.next().await {
            pending.extend_from_slice(&chunk?);
            let mut start = 0;
            for (i, &b) in pending.iter().enumerate() {
                if b != b'\n' {
                    continue;
                }
                let raw = &pending[start..i];
                start = i + 1;
                let line = raw.strip_suffix(b"\r").unwrap_or(raw);
                if let Some(value) = line.strip_prefix(b"data:") {
                    if !data.is_empty() {
                        data.push(b'\n')
                    }
                    data.extend_from_slice(value.trim_ascii_start());
                } else if line.is_empty() && !data.is_empty() {
                    if data == b"[DONE]" || !callback(serde_json::from_slice(&data)?) {
                        return Ok(());
                    }
                    data.clear();
                }
            }
            pending.drain(..start);
        }
        Ok(())
    }
}
