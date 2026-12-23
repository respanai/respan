from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    FiniteFloat,
    StrictBool,
    StrictStr,
    TypeAdapter,
    ValidationError,
)

from .errors import SpanError
from .observations import Where
from .questions import Questions, expand_questions, snapshot_question

__all__ = ["FrameResult", "StreamState"]

HTTP_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
DEFAULT_MODEL = "span-03"
StreamState = Literal["connecting", "open", "reconnecting", "closing", "closed", "failed"]
CloseAction = Literal[
    "clean_end",
    "reconnect",
    "fatal_auth",
    "fatal_not_found",
    "fatal_conflict",
    "fatal_protocol",
    "fatal_credits",
]


@dataclass(frozen=True, slots=True)
class CloseDisposition:
    """Canonical handling policy for a Span-03 protocol v2 WebSocket close code."""

    code: int
    action: CloseAction
    retryable: bool
    error_code: str


_CLOSE_CODES: dict[int, tuple[CloseAction, str]] = {
    1000: ("clean_end", "closed"),
    4001: ("fatal_auth", "unauthorized"),
    4004: ("fatal_not_found", "not_found"),
    4009: ("fatal_conflict", "already_attached"),
    4400: ("fatal_protocol", "bad_frame"),
    4402: ("fatal_credits", "out_of_credits"),
    4408: ("fatal_protocol", "ack_timeout"),
    4413: ("fatal_protocol", "buffer_full"),
    4029: ("fatal_protocol", "protocol_error"),
    4503: ("fatal_protocol", "protocol_error"),
}


def classify_close_code(code: int) -> CloseDisposition:
    """Classify a WebSocket close code using the shared protocol policy.

    A code this SDK does not know reconnects, so a newer server can add codes.
    """
    action, error_code = _CLOSE_CODES.get(code, ("reconnect", "transport"))
    return CloseDisposition(code, action, action == "reconnect", error_code)


def _http_error_type(status: int) -> tuple[str, bool]:
    """Return canonical ``(error_type, retryable)`` per ``spec/protocol/http_errors.json``."""
    if status in (400, 422):
        return "invalid_request", False
    if status in (401, 403):
        return "auth", False
    if status == 402:
        return "out_of_credits", False
    if status == 404:
        return "not_found", False
    if status == 409:
        return "conflict", False
    if status == 429:
        return "rate_limited", True
    if status >= 500:
        return "server_error", status in HTTP_RETRY_STATUSES
    return "unknown", False


def _canonical_api_code(raw_code: str, status: int | None) -> str:
    mapping = {
        "unauthorized": "unauthorized",
        "forbidden": "forbidden",
        "not_found": "not_found",
        "no_such_stream": "not_found",
        "unknown_stream": "not_found",
        "no_room": "no_room",
        "too_many_streams": "no_room",
        "capacity_exceeded": "rate_limited",
        "unknown_model": "unknown_model",
        "out_of_credits": "out_of_credits",
        "already_attached": "already_attached",
        "bad_frame": "bad_frame",
        "seq_gap": "bad_frame",
        "bad_request": "bad_request",
        "invalid_request": "invalid_request",
        "validation_error": "invalid_request",
        "internal_error": "server_error",
        "bad_gateway": "server_error",
        "service_unavailable": "server_error",
        "gateway_timeout": "server_error",
    }
    if raw_code:
        return mapping.get(raw_code, raw_code)
    if status is not None:
        error_type, _ = _http_error_type(status)
        if status == 401:
            return "unauthorized"
        return error_type
    return "unknown"


def classify_http_error(
    status: int,
    body: str = "",
    *,
    retry_after: float | None = None,
) -> SpanError:
    """Map an HTTP status + response body to a :class:`SpanError` per ``http_errors.json``."""
    error_type, retryable = _http_error_type(status)
    try:
        parsed: Any = json.loads(body) if body else None
    except ValueError:
        parsed = None

    if isinstance(parsed, dict):
        parsed_dict = cast("dict[str, Any]", parsed)
        err_val: Any = parsed_dict.get("error")
        if isinstance(err_val, str):
            msg = str(parsed_dict.get("message") or err_val)
            return SpanError(
                msg,
                code=_canonical_api_code(err_val, status),
                status=status,
                retryable=retryable,
                error_type=error_type,
                retry_after=retry_after,
            )
        if isinstance(err_val, dict):
            err_dict = cast("dict[str, Any]", err_val)
            raw_code = str(err_dict.get("code") or "")
            msg = str(err_dict.get("message") or body)
            return SpanError(
                msg,
                code=_canonical_api_code(raw_code, status),
                status=status,
                retryable=retryable,
                error_type=error_type,
                retry_after=retry_after,
            )

    trimmed = body.strip()
    message = trimmed[:300] if trimmed else f"HTTP {status}"
    return SpanError(
        message,
        code=_canonical_api_code("", status),
        status=status,
        retryable=retryable,
        error_type=error_type,
        retry_after=retry_after,
    )


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    if math.isfinite(val) and val >= 0.0:
        return val
    return None


def build_stream_config(
    config: Mapping[str, Any] | None,
    *,
    questions: Questions | None,
    model: str,
    res: int,
    answers_per_s: Mapping[str, int] | None,
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    payload = dict(config or {})
    payload.setdefault("model", model)
    payload.pop("fps", None)
    payload.setdefault("res", res)
    payload.setdefault("answers_per_s", answers_per_s)
    if questions is not None:
        payload["questions"] = expand_questions(questions)
    if metadata is not None:
        payload["metadata"] = metadata
    if "metadata" in payload:
        if not isinstance(payload["metadata"], Mapping):
            raise SpanError("metadata must be a mapping", code="invalid_config")
        payload["metadata"] = dict(cast(Mapping[str, Any], payload["metadata"]))

    model_str = payload.get("model")
    if not isinstance(model_str, str) or not model_str.strip():
        raise SpanError("model must not be empty", code="invalid_config")
    payload["model"] = model_str.strip()

    rates = payload.get("answers_per_s")
    if rates is None:
        payload.pop("answers_per_s", None)
    elif not isinstance(rates, Mapping) or any(
        kind not in {"yes_no", "count", "choice", "points", "boxes", "moment"}
        or type(rate) is not int
        or not 0 <= rate <= 255
        for kind, rate in cast(Mapping[str, Any], rates).items()
    ):
        raise SpanError("invalid per-kind rates", code="invalid_config")
    else:
        payload["answers_per_s"] = dict(cast(Mapping[str, int], rates))

    res_val = payload["res"]
    if type(res_val) is not int or not 1 <= res_val <= 65535:
        raise SpanError("res must be an integer in 1..65535", code="invalid_config")

    raw_questions = payload.get("questions")
    if (
        not isinstance(raw_questions, Sequence)
        or isinstance(raw_questions, str | bytes)
        or not raw_questions
    ):
        raise SpanError("at least one question is required", code="invalid_config")

    seen: set[str] = set()
    validated_questions: list[dict[str, Any]] = []
    for raw_q in cast("Sequence[Any]", raw_questions):
        if not isinstance(raw_q, Mapping):
            raise SpanError("each question must be a mapping", code="invalid_config")
        try:
            _, q = snapshot_question(cast("Mapping[str, Any]", raw_q))
        except ValueError as exc:
            raise SpanError(str(exc), code="invalid_config") from exc
        qid = q["id"]
        if qid in seen:
            raise SpanError(f"duplicate question id {qid!r}", code="invalid_config")
        seen.add(qid)
        validated_questions.append(q)
    payload["questions"] = validated_questions
    return payload


def is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, int | float):
        return False
    try:
        return math.isfinite(val)
    except OverflowError:
        return False


def _is_non_neg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


class _Coordinates(Where):
    model_config = ConfigDict(allow_inf_nan=False)


class AnswerFields(BaseModel):
    # Keep the original wire object for consumers, including extension fields.
    model_config = ConfigDict(strict=True)
    question: str
    value: Any
    confidence: FiniteFloat | None = None
    onset: FiniteFloat | None = None
    probs: dict[str, FiniteFloat] | None = None
    where: _Coordinates | None = None
    heatmap: dict[str, Any] | None = None


class _Point(BaseModel):
    x: FiniteFloat
    y: FiniteFloat
    score: FiniteFloat | None = None


class _Box(BaseModel):
    x0: FiniteFloat
    y0: FiniteFloat
    x1: FiniteFloat
    y1: FiniteFloat
    score: FiniteFloat | None = None


_VALUE_TYPES: dict[str, TypeAdapter[Any]] = {
    "yes_no": TypeAdapter(StrictBool),
    "moment": TypeAdapter(StrictBool),
    "choice": TypeAdapter(StrictStr),
    "count": TypeAdapter(FiniteFloat),
    "points": TypeAdapter(list[_Point]),
    "boxes": TypeAdapter(list[_Box]),
}


def validate_answer_value(kind: str, value: object) -> None:
    adapter = _VALUE_TYPES.get(kind)
    if adapter is not None:
        adapter.validate_python(value, strict=True)


def _validate_answer(raw: object, question_kinds: Mapping[str, str]) -> None:
    try:
        answer = AnswerFields.model_validate(raw)
        if not answer.question.strip() or answer.value is None:
            raise SpanError("missing question id or answer value", code="protocol_error")
        if answer.confidence is None:
            raise SpanError("missing answer confidence", code="protocol_error")
        kind = question_kinds.get(answer.question)
        if kind is None:
            return
        # Both raw values and values wrapped in a single kind key occur on the wire.
        value = answer.value
        if isinstance(value, dict):
            wrapped = cast("dict[str, Any]", value)
            if len(wrapped) != 1 or kind not in wrapped:
                raise SpanError(
                    "expected a single matching answer kind", code="protocol_error"
                )
            value = wrapped[kind]
        validate_answer_value(kind, value)
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_url=False)[0]
        raise SpanError(
            f"invalid server answer at {error['loc']}: {error['msg']}", code="protocol_error"
        ) from exc


def validate_server_message(
    raw_in: str | bytes,
    question_kinds: Mapping[str, str],
) -> tuple[str, dict[str, Any]]:
    """Strictly validate an incoming server WebSocket JSON message."""
    if not isinstance(raw_in, str):
        raise SpanError("expected JSON text message from server", code="protocol_error")
    try:
        parsed: Any = json.loads(raw_in)
    except (ValueError, RecursionError) as exc:
        raise SpanError(f"malformed server JSON: {exc}", code="protocol_error") from exc
    if not isinstance(parsed, dict):
        raise SpanError("server message must be a JSON object", code="protocol_error")
    payload = cast("dict[str, Any]", parsed)
    mtype = payload.get("type")
    if not isinstance(mtype, str) or not mtype.strip():
        raise SpanError(
            f"missing or invalid server message type: {mtype!r}", code="protocol_error"
        )
    if mtype == "ack":
        if "seq" not in payload or not _is_non_neg_int(payload["seq"]):
            raise SpanError(f"invalid ack seq: {payload.get('seq')!r}", code="protocol_error")
        return "ack", payload
    if mtype == "ended":
        reason, duration = payload.get("reason"), payload.get("duration_s")
        if (reason is not None and not isinstance(reason, str)) or (
            duration is not None and not is_finite_number(duration)
        ):
            raise SpanError("malformed server ended message", code="protocol_error")
        if reason in ("out_of_credits", "invalid", "model_error", "server_error", "buffer_full"):
            raise SpanError(f"stream ended: {reason}", code=reason)
        return "ended", payload
    if mtype == "error":
        message = payload.get("message")
        code = payload.get("code")
        raise SpanError(
            message if isinstance(message, str) else "server error",
            code=code if isinstance(code, str) else "protocol_error",
        )
    if mtype == "dropped":
        count = payload.get("count")
        if not _is_non_neg_int(count) or not count or not isinstance(payload.get("reason"), str):
            raise SpanError("invalid dropped notification", code="protocol_error")
        if "seq" in payload and (not _is_non_neg_int(payload["seq"]) or count != 1):
            raise SpanError("invalid sequenced drop", code="protocol_error")
        return "dropped", payload
    if mtype != "result":
        # forward-compatible — ignore valid JSON objects with unrecognized string type.
        return "ignored", payload
    if "client_seq" in payload and not _is_non_neg_int(payload["client_seq"]):
        raise SpanError("invalid client_seq", code="protocol_error")
    # mtype == "result"
    if "seq" not in payload or not _is_non_neg_int(payload["seq"]):
        raise SpanError(
            f"result message missing or invalid 'seq': {payload.get('seq')!r}",
            code="protocol_error",
        )
    raw_answers = payload.get("answers")
    if raw_answers is None and payload.get("error") is not None:
        raw_answers = []
        payload["answers"] = raw_answers
    if not isinstance(raw_answers, list):
        raise SpanError("result message 'answers' must be a list", code="protocol_error")
    if (
        "latency_ms" in payload
        and payload["latency_ms"] is not None
        and not is_finite_number(payload["latency_ms"])
    ):
        raise SpanError(
            f"invalid latency_ms: {payload['latency_ms']!r}",
            code="protocol_error",
        )
    for ans in cast("list[Any]", raw_answers):
        _validate_answer(ans, question_kinds)
    return "result", payload


class FrameResult(dict[str, Any]):
    """One frame's answers. Attribute and mapping access share the same data."""

    @property
    def t(self) -> float:
        """Elapsed seconds on the video timeline."""
        return self["t"]

    @property
    def answers(self) -> list[dict[str, Any]]:
        return self["answers"]

    @property
    def seq(self) -> int:
        return self["seq"]

    @property
    def client_seq(self) -> int | None:
        return self.get("client_seq")

    @property
    def latency_ms(self) -> float:
        return self["latency_ms"]

    @property
    def error(self) -> str | None:
        return self["error"]


def frame_result(message: Mapping[str, Any], t: float) -> FrameResult:
    error = message.get("error")
    result = FrameResult(
        seq=message["seq"],
        t=t,
        answers=message["answers"],
        error=error if error is None or isinstance(error, str) else json.dumps(error),
        latency_ms=float(message.get("latency_ms") or 0.0),
    )
    if "client_seq" in message:
        result["client_seq"] = message["client_seq"]
    return result
