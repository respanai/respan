//! Span-03 protocol v2 HTTP & WebSocket wire protocol types.
//!
//! Protocol v2 uses per-frame elapsed time on the existing streams endpoint.

use std::collections::BTreeMap;

use base64::Engine as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::span03::error::{SpanError, Result};

pub const DEFAULT_BASE_URL: &str = "https://gateway.respan.ai";
pub const DEFAULT_MODEL: &str = "span-03";
pub const MIN_CHOICE_OPTIONS: usize = 2;
pub const MAX_CHOICE_OPTIONS: usize = 32;

// Canonical timeouts, queue limits, and HTTP retry statuses from `spec/protocol/state_machine.json`.
pub const HTTP_REQUEST_TIMEOUT_S: u64 = 30;
pub const WS_CONNECT_TIMEOUT_S: u64 = 15;
pub const WS_PING_INTERVAL_S: u64 = 15;
pub const WS_READ_TIMEOUT_S: u64 = 30;
pub const WS_WRITE_TIMEOUT_S: u64 = 10;
pub const END_DRAIN_TIMEOUT_S: u64 = 5;
pub const ACK_INTERVAL_S: u64 = 1;
pub(crate) const ACK_EVERY_RESULTS: u64 = 32;
pub const DEFAULT_HOLD_SECONDS: u64 = 60;
pub const MAX_RESULT_QUEUE: usize = 1024;
pub const MAX_EVENT_QUEUE: usize = 1024;
pub const MAX_OUTBOUND_QUEUE: usize = 1024;
pub const HTTP_RETRY_STATUSES: &[u16] = &[429, 500, 502, 503, 504];

/// Canonical Span-03 protocol v2 client connection state (`spec/protocol/state_machine.json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamState {
    Connecting,
    Open,
    Reconnecting,
    Closing,
    Closed,
    Failed,
}

impl StreamState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Connecting => "connecting",
            Self::Open => "open",
            Self::Reconnecting => "reconnecting",
            Self::Closing => "closing",
            Self::Closed => "closed",
            Self::Failed => "failed",
        }
    }

    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Closed | Self::Failed)
    }
}

// Derived structs accept both maps and positional arrays. Require a map
// first, then let Serde check fields, defaults and duplicates in one pass.
struct ObjectVisitor<T>(std::marker::PhantomData<T>);

impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for ObjectVisitor<T> {
    type Value = T;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> std::result::Result<T, A::Error> {
        T::deserialize(serde::de::value::MapAccessDeserializer::new(map))
    }
}

// Keep one field declaration for the public record and its private decoder.
macro_rules! wire_object {
    ($(#[$attr:meta])* pub struct $name:ident {
        $($(#[$field_attr:meta])* pub $field:ident: $ty:ty),+ $(,)?
    }) => {
        $(#[$attr])*
        pub struct $name {
            $($(#[$field_attr])* pub $field: $ty,)+
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(decoder: D) -> std::result::Result<Self, D::Error> {
                #[derive(Deserialize)]
                struct Fields {
                    $($(#[$field_attr])* $field: $ty,)+
                }
                let Fields { $($field,)+ } = decoder.deserialize_map(ObjectVisitor(std::marker::PhantomData))?;
                Ok(Self { $($field,)+ })
            }
        }
    };
}

fn finite_coordinate<'de, D: Deserializer<'de>>(decoder: D) -> std::result::Result<f32, D::Error> {
    let value = f32::deserialize(decoder)?;
    if !value.is_finite() {
        return Err(serde::de::Error::custom("expected finite location field"));
    }
    Ok(value)
}

wire_object! {
    /// One question declared in `POST /v1/streams`.
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct Question {
        pub id: String,
        pub text: String,
        #[serde(rename = "type")]
        pub kind: Kind,
    }
}

/// Answer shape requested for a [`Question`] (externally-tagged enum matching `span03-protocol`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    YesNo,
    Count,
    Choice(Vec<String>),
    #[serde(deserialize_with = "location_options")]
    Points {
        heatmap: bool,
    },
    #[serde(deserialize_with = "location_options")]
    Boxes {
        heatmap: bool,
    },
    Moment,
}

fn location_options<'de, D: Deserializer<'de>>(decoder: D) -> std::result::Result<bool, D::Error> {
    #[derive(Deserialize)]
    struct Options {
        #[serde(default)]
        heatmap: bool,
    }
    let Options { heatmap } = decoder.deserialize_map(ObjectVisitor(std::marker::PhantomData))?;
    Ok(heatmap)
}

impl Question {
    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            return Err(SpanError::InvalidConfig(
                "question id must not be empty".to_string(),
            ));
        }
        if self.text.trim().is_empty() {
            return Err(SpanError::InvalidConfig(format!(
                "question '{}' text must not be empty",
                self.id
            )));
        }
        if let Kind::Choice(ref opts) = self.kind {
            if opts.len() < MIN_CHOICE_OPTIONS
                || opts.len() > MAX_CHOICE_OPTIONS
                || opts.iter().any(|o| o.trim().is_empty())
            {
                return Err(SpanError::InvalidConfig(format!(
                    "choice question '{}' requires {}..={} non-empty options",
                    self.id, MIN_CHOICE_OPTIONS, MAX_CHOICE_OPTIONS
                )));
            }
            let mut seen = std::collections::HashSet::new();
            for opt in opts {
                if !seen.insert(opt.as_str()) {
                    return Err(SpanError::InvalidConfig(format!(
                        "choice question '{}' contains duplicate option '{opt}'",
                        self.id
                    )));
                }
            }
        }
        Ok(())
    }
}

wire_object! {
    /// `POST /v1/streams` request payload.
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct StreamConfig {
        #[serde(default = "default_model")]
        pub model: String,
        #[serde(default = "default_res")]
        pub res: u16,
        pub questions: Vec<Question>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        #[doc(hidden)]
        pub answers_per_s: BTreeMap<String, u8>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        pub metadata: BTreeMap<String, serde_json::Value>,
    }
}

fn default_model() -> String {
    DEFAULT_MODEL.to_string()
}

fn default_res() -> u16 {
    640
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            model: default_model(),
            res: default_res(),
            questions: Vec::new(),
            answers_per_s: Default::default(),
            metadata: BTreeMap::new(),
        }
    }
}

impl StreamConfig {
    pub fn validate(&self) -> Result<()> {
        if self.model.trim().is_empty() {
            return Err(SpanError::InvalidConfig(
                "model must not be empty".to_string(),
            ));
        }
        if self.answers_per_s.keys().any(|key| {
            !matches!(
                key.as_str(),
                "yes_no" | "count" | "choice" | "points" | "boxes" | "moment"
            )
        }) {
            return Err(SpanError::InvalidConfig("invalid rate kind".into()));
        }
        if self.res == 0 {
            return Err(SpanError::InvalidConfig("res must be > 0".to_string()));
        }
        if self.questions.is_empty() {
            return Err(SpanError::InvalidConfig(
                "at least one question is required".to_string(),
            ));
        }
        validate_questions(&self.questions)?;
        Ok(())
    }
}

pub(crate) fn validate_questions(
    questions: &[Question],
) -> Result<std::collections::HashSet<&str>> {
    let mut seen = std::collections::HashSet::new();
    for q in questions {
        q.validate()?;
        if !seen.insert(q.id.as_str()) {
            return Err(SpanError::InvalidConfig(format!(
                "duplicate question id '{}'",
                q.id
            )));
        }
    }
    Ok(seen)
}

wire_object! {
    /// `POST /v1/streams` HTTP 201 response.
    #[derive(Clone, PartialEq, Serialize)]
    pub struct CreateStreamResponse {
        pub id: String,
        pub ws_url: String,
        pub token: String,
        #[serde(default = "default_hold_seconds", deserialize_with = "hold_seconds")]
        pub hold_seconds: f64,
    }
}

impl std::fmt::Debug for CreateStreamResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CreateStreamResponse")
            .field("id", &self.id)
            .field("hold_seconds", &self.hold_seconds)
            .finish_non_exhaustive()
    }
}

fn hold_seconds<'de, D: Deserializer<'de>>(decoder: D) -> std::result::Result<f64, D::Error> {
    let seconds = f64::deserialize(decoder)?;
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(serde::de::Error::custom("invalid hold_seconds"));
    }
    Ok(seconds)
}

fn default_hold_seconds() -> f64 {
    DEFAULT_HOLD_SECONDS as f64
}

wire_object! {
    /// `GET /v1/streams/{id}` response.
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct StreamStatus {
        pub id: String,
        #[serde(default)]
        pub status: Option<String>,
        #[serde(default)]
        pub last_seq_in: Option<u64>,
        #[serde(default)]
        pub last_result_out: Option<u64>,
        #[serde(default)]
        pub delay_ms: Option<f64>,
        #[serde(default)]
        pub elapsed_s: Option<f64>,
    }
}

wire_object! {
    /// Normalized `[0..1]` 2D point with confidence score.
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct Point {
        #[serde(deserialize_with = "finite_coordinate")]
        pub x: f32,
        #[serde(deserialize_with = "finite_coordinate")]
        pub y: f32,
        #[serde(deserialize_with = "finite_coordinate")]
        pub score: f32,
    }
}

wire_object! {
    /// Normalized `[0..1]` bounding box with confidence score.
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct Rect {
        #[serde(deserialize_with = "finite_coordinate")]
        pub x0: f32,
        #[serde(deserialize_with = "finite_coordinate")]
        pub y0: f32,
        #[serde(deserialize_with = "finite_coordinate")]
        pub x1: f32,
        #[serde(deserialize_with = "finite_coordinate")]
        pub y1: f32,
        #[serde(deserialize_with = "finite_coordinate")]
        pub score: f32,
    }
}

wire_object! {
    /// Patch heatmap grid (`w * h` bytes, row-major, base64-encoded on the JSON wire).
    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    pub struct Heatmap {
        pub w: u16,
        pub h: u16,
        #[serde(serialize_with = "serialize_base64", deserialize_with = "deserialize_base64")]
        pub cells: Vec<u8>,
    }
}

fn serialize_base64<S: Serializer>(
    bytes: &[u8],
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    serializer.serialize_str(&encoded)
}

fn deserialize_base64<'de, D: Deserializer<'de>>(
    decoder: D,
) -> std::result::Result<Vec<u8>, D::Error> {
    base64::engine::general_purpose::STANDARD
        .decode(String::deserialize(decoder)?)
        .map_err(serde::de::Error::custom)
}

/// Tagged answer value matching [`Kind`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Value {
    YesNo(bool),
    Count(f64),
    Choice(String),
    Points(Vec<Point>),
    Boxes(Vec<Rect>),
    Moment(bool),
}

impl Value {
    /// Returns `true` when this answer value variant matches the declared [`Kind`].
    pub fn matches_kind(&self, kind: &Kind) -> bool {
        matches!(
            (self, kind),
            (Self::YesNo(_), Kind::YesNo)
                | (Self::Count(_), Kind::Count)
                | (Self::Choice(_), Kind::Choice(_))
                | (Self::Points(_), Kind::Points { .. })
                | (Self::Boxes(_), Kind::Boxes { .. })
                | (Self::Moment(_), Kind::Moment)
        )
    }
}

wire_object! {
    /// One question's answer on a single frame.
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct Answer {
        pub question: String,
        pub value: Value,
        pub confidence: f64,
        pub heatmap: Option<Heatmap>,
    }
}

/// Client-to-server JSON WebSocket control message.
#[derive(Serialize)]
#[cfg_attr(test, derive(Deserialize))]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ClientMsg {
    Ack { seq: u64 },
    End,
}

pub(crate) fn response_object<T: serde::de::DeserializeOwned>(
    text: &str,
    operation: &str,
) -> Result<T> {
    // HTTP and WebSocket envelopes must be objects. Serde structs also accept arrays.
    if !text.trim_start().starts_with('{') {
        return Err(SpanError::Protocol("expected JSON object".into()));
    }
    serde_json::from_str(text).map_err(|e| {
        SpanError::Protocol(format!(
            "invalid {operation} JSON at line {}, column {}",
            e.line(),
            e.column()
        ))
    })
}

/// Server-to-client JSON WebSocket message.
#[derive(Debug, PartialEq)]
pub(crate) enum ServerMsg {
    Error {
        code: String,
        message: String,
    },
    Ack {
        seq: u64,
    },
    Dropped {
        seq: Option<u64>,
        count: u64,
        reason: String,
    },
    Result {
        seq: u64,
        client_seq: Option<u64>,
        answers: Option<Vec<Answer>>,
        error: Option<serde_json::Value>,
        latency_ms: f64,
    },
    Ended {
        reason: String,
        duration_s: f64,
    },
    /// Forward-compatible catch-all for unrecognized server message types (e.g. `"stats"`, `"status"`).
    Unknown {
        msg_type: String,
    },
}

fn client_sequence<'de, D: Deserializer<'de>>(
    decoder: D,
) -> std::result::Result<Option<u64>, D::Error> {
    u64::deserialize(decoder).map(Some)
}

impl ServerMsg {
    pub(crate) fn parse(text: &str) -> Result<Self> {
        #[derive(Deserialize)]
        struct Tag {
            #[serde(rename = "type")]
            name: String,
        }
        #[derive(Deserialize)]
        struct ErrorPayload {
            #[serde(default)]
            code: serde_json::Value,
            #[serde(default)]
            message: serde_json::Value,
        }
        fn present_seq<'de, D: Deserializer<'de>>(
            d: D,
        ) -> std::result::Result<Option<u64>, D::Error> {
            u64::deserialize(d).map(Some)
        }
        #[derive(Deserialize)]
        struct DroppedPayload {
            #[serde(default, deserialize_with = "present_seq")]
            seq: Option<u64>,
            count: std::num::NonZeroU64,
            reason: String,
        }
        #[derive(Deserialize)]
        struct AckPayload {
            seq: u64,
        }
        #[derive(Deserialize)]
        struct ResultPayload {
            seq: u64,
            #[serde(default, deserialize_with = "client_sequence")]
            client_seq: Option<u64>,
            #[serde(default)]
            answers: Option<Vec<Answer>>,
            #[serde(default)]
            error: Option<serde_json::Value>,
            #[serde(default)]
            latency_ms: f64,
        }
        #[derive(Deserialize)]
        struct EndedPayload {
            #[serde(default)]
            reason: String,
            #[serde(default)]
            duration_s: f64,
        }

        // Decode the typed fields from the original text to catch duplicate keys.
        // An extension message may use unrelated shapes for known field names.
        let tag: Tag = response_object(text, "server message")?;
        match tag.name.as_str() {
            "" => Err(SpanError::Protocol("empty server message type".into())),
            "error" => {
                let p: ErrorPayload = response_object(text, "error")?;
                Ok(Self::Error {
                    code: p.code.as_str().unwrap_or("protocol_error").to_owned(),
                    message: p.message.as_str().unwrap_or("server error").to_owned(),
                })
            }
            "ack" => {
                let p: AckPayload = response_object(text, "ack")?;
                Ok(Self::Ack { seq: p.seq })
            }
            "dropped" => {
                let p: DroppedPayload = response_object(text, "dropped")?;
                if p.seq.is_some() && (p.count.get() != 1 || p.seq == Some(u64::MAX)) {
                    return Err(SpanError::Protocol("invalid sequenced drop".into()));
                }
                Ok(Self::Dropped {
                    seq: p.seq,
                    count: p.count.get(),
                    reason: p.reason,
                })
            }
            "result" => {
                let p: ResultPayload = response_object(text, "result")?;
                if p.answers.is_none() && p.error.is_none() {
                    return Err(SpanError::Protocol(
                        "result requires answers or error".into(),
                    ));
                }
                Ok(Self::Result {
                    seq: p.seq,
                    client_seq: p.client_seq,
                    answers: p.answers,
                    error: p.error,
                    latency_ms: p.latency_ms,
                })
            }
            "ended" => {
                let p: EndedPayload = response_object(text, "ended")?;
                if matches!(
                    p.reason.as_str(),
                    "out_of_credits" | "invalid" | "model_error" | "server_error" | "buffer_full"
                ) {
                    return Err(SpanError::from_server(
                        &p.reason,
                        format!("stream ended: {}", p.reason),
                    ));
                }
                Ok(Self::Ended {
                    reason: p.reason,
                    duration_s: p.duration_s,
                })
            }
            _ => Ok(Self::Unknown { msg_type: tag.name }),
        }
    }
}

wire_object! {
    /// One received frame result exposed to callers.
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct FrameResult {
        pub seq: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub client_seq: Option<u64>,
        pub t: f64,
        pub answers: Vec<Answer>,
        pub error: Option<String>,
        pub latency_ms: f64,
    }
}

/// Canonical Span-03 protocol v2 WebSocket close code policy shared across all six Span SDKs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CloseAction {
    CleanEnd,
    Reconnect,
    FatalAuth,
    FatalNotFound,
    FatalConflict,
    FatalProtocol,
    FatalCredits,
}

#[cfg(test)]
impl CloseAction {
    /// Returns `true` when the client should automatically reconnect and replay unacked frames.
    pub const fn is_retryable(self) -> bool {
        matches!(self, Self::Reconnect)
    }

    /// Canonical snake_case action string matching `spec/protocol/close_codes.json`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CleanEnd => "clean_end",
            Self::Reconnect => "reconnect",
            Self::FatalAuth => "fatal_auth",
            Self::FatalNotFound => "fatal_not_found",
            Self::FatalConflict => "fatal_conflict",
            Self::FatalProtocol => "fatal_protocol",
            Self::FatalCredits => "fatal_credits",
        }
    }
}

/// Classify a Span-03 protocol v2 WebSocket close code into a [`CloseAction`].
pub const fn classify_close_code(code: u16) -> CloseAction {
    match code {
        1000 => CloseAction::CleanEnd,
        4001 => CloseAction::FatalAuth,
        4004 => CloseAction::FatalNotFound,
        4009 => CloseAction::FatalConflict,
        4029 | 4400 | 4408 | 4413 | 4503 => CloseAction::FatalProtocol,
        4402 => CloseAction::FatalCredits,
        _ => CloseAction::Reconnect,
    }
}
