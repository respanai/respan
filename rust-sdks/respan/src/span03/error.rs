//! Error types for Span v2 HTTP, WebSocket, and codec operations.

use serde::Deserialize;
use thiserror::Error;

/// Canonical error codes returned by the Span-03 v2 controller or client transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorCode {
    Unauthorized,
    NotFound,
    NoRoom,
    UnknownModel,
    OutOfCredits,
    AlreadyAttached,
    BadFrame,
    Protocol,
    BadRequest,
    Transport,
    Server,
    Other(String),
}

impl ErrorCode {
    pub(crate) fn from_api_code(code: &str, status: Option<u16>) -> Self {
        match code {
            "unauthorized" | "forbidden" => Self::Unauthorized,
            "not_found" | "no_such_stream" | "unknown_stream" => Self::NotFound,
            "no_room" | "too_many_streams" | "capacity_exceeded" | "rate_limited" => Self::NoRoom,
            "unknown_model" => Self::UnknownModel,
            "out_of_credits" => Self::OutOfCredits,
            "already_attached" | "conflict" => Self::AlreadyAttached,
            "bad_frame" | "seq_gap" => Self::BadFrame,
            "protocol_error" => Self::Protocol,
            "bad_request" | "invalid_request" | "validation_error" => Self::BadRequest,
            "internal_error"
            | "bad_gateway"
            | "service_unavailable"
            | "gateway_timeout"
            | "server_error" => Self::Server,
            other => match status {
                Some(401) | Some(403) => Self::Unauthorized,
                Some(404) => Self::NotFound,
                Some(409) => Self::AlreadyAttached,
                Some(429) => Self::NoRoom,
                Some(402) => Self::OutOfCredits,
                Some(400) | Some(422) => Self::BadRequest,
                Some(s) if s >= 500 => Self::Server,
                _ if other.is_empty() => Self::Other("unknown".to_string()),
                _ => Self::Other(other.to_string()),
            },
        }
    }

    pub(crate) fn from_ws_close(code: u16) -> Self {
        use crate::span03::protocol::{classify_close_code, CloseAction};
        match classify_close_code(code) {
            CloseAction::FatalAuth => Self::Unauthorized,
            CloseAction::FatalNotFound => Self::NotFound,
            CloseAction::FatalConflict => Self::AlreadyAttached,
            CloseAction::FatalCredits => Self::OutOfCredits,
            CloseAction::FatalProtocol if code == 4400 => Self::BadFrame,
            CloseAction::FatalProtocol => Self::Protocol,
            CloseAction::Reconnect => Self::Transport,
            CloseAction::CleanEnd => Self::Other(format!("ws_{code}")),
        }
    }

    /// Canonical snake_case error type matching `spec/protocol/http_errors.json`.
    pub fn error_type(&self) -> &'static str {
        match self {
            Self::Unauthorized => "auth",
            Self::OutOfCredits => "out_of_credits",
            Self::NotFound => "not_found",
            Self::AlreadyAttached => "conflict",
            Self::BadRequest | Self::UnknownModel => "invalid_request",
            Self::NoRoom => "rate_limited",
            Self::Server => "server_error",
            Self::BadFrame | Self::Protocol => "protocol_error",
            Self::Transport => "transport",
            Self::Other(_) => "unknown",
        }
    }

    /// Whether errors of this code are transient and safe to retry with backoff.
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::NoRoom | Self::Server | Self::Transport)
    }
}

#[derive(Debug, Clone, Error)]
#[non_exhaustive]
pub enum SpanError {
    #[error("[{status:?} {code:?}] {message}")]
    Api {
        status: Option<u16>,
        code: ErrorCode,
        message: String,
    },

    #[error("invalid VP9 frame: {0}")]
    InvalidVp9(String),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("protocol error: {0}")]
    Protocol(String),

    #[error("transport error: {0}")]
    Transport(String),

    #[error("receive timed out")]
    Timeout,

    #[error("VP9 replay history exhausted")]
    ReplayExhausted,

    #[error("unread results were evicted")]
    ResultOverflow,

    #[error("stream closed")]
    Closed,
}

impl SpanError {
    pub(crate) fn from_server(code: &str, message: String) -> Self {
        match ErrorCode::from_api_code(code, None) {
            ErrorCode::Protocol => Self::Protocol(message),
            code => Self::Api {
                status: None,
                code,
                message,
            },
        }
    }

    /// Returns `true` when this error is transient and retryable (e.g. HTTP 429/5xx or transport).
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Api { status, code, .. } => match status {
                Some(status) => matches!(status, 429 | 500 | 502 | 503 | 504),
                None => code.is_retryable(),
            },
            Self::Transport(_) | Self::Timeout => true,
            Self::InvalidVp9(_)
            | Self::InvalidConfig(_)
            | Self::Protocol(_)
            | Self::ReplayExhausted
            | Self::ResultOverflow
            | Self::Closed => false,
        }
    }

    /// Canonical snake_case error type matching `spec/protocol/http_errors.json`.
    pub fn error_type(&self) -> &'static str {
        match self {
            Self::Api { code, .. } => code.error_type(),
            Self::InvalidVp9(_) | Self::InvalidConfig(_) => "invalid_request",
            Self::Protocol(_) => "protocol_error",
            Self::Transport(_) | Self::ReplayExhausted => "transport",
            Self::Timeout => "timeout",
            Self::ResultOverflow => "result_overflow",
            Self::Closed => "closed",
        }
    }
}

pub type Result<T> = std::result::Result<T, SpanError>;

#[derive(Debug, Deserialize)]
struct FlatErrorBody {
    error: Option<serde_json::Value>,
    message: Option<String>,
}

/// Parse both v2 flat error bodies (`{"error":"no_room","message":"..."}`) and nested
/// legacy error envelopes (`{"error":{"code":"...","message":"..."}}`).
pub fn error_from_http(status: u16, body: &str) -> SpanError {
    if let Ok(parsed) = serde_json::from_str::<FlatErrorBody>(body) {
        if let Some(err_val) = parsed.error {
            if let Some(code_str) = err_val.as_str() {
                let msg = parsed.message.unwrap_or_else(|| code_str.to_string());
                return SpanError::Api {
                    status: Some(status),
                    code: ErrorCode::from_api_code(code_str, Some(status)),
                    message: msg,
                };
            }
            if let Some(obj) = err_val.as_object() {
                let code_str = obj.get("code").and_then(|v| v.as_str()).unwrap_or("");
                let msg = obj
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or(body)
                    .to_string();
                return SpanError::Api {
                    status: Some(status),
                    code: ErrorCode::from_api_code(code_str, Some(status)),
                    message: msg,
                };
            }
        }
    }
    let trimmed = body.trim();
    SpanError::Api {
        status: Some(status),
        code: ErrorCode::from_api_code("", Some(status)),
        message: if trimmed.is_empty() {
            format!("HTTP {status}")
        } else {
            trimmed.chars().take(300).collect()
        },
    }
}
