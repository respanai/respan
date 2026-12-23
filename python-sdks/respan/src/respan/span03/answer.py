"""Translate raw or wrapped v2 answers into signal observations for live and offline use."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from .observations import Observation, Where
from .protocol import AnswerFields, validate_answer_value


def observation_from_answer(
    t: float, qid: str, kind: str, answer: Mapping[str, Any]
) -> Observation | None:
    # Offline results may bypass the socket validator. Keep the last valid
    # observation if any field or any point in the new answer is malformed.
    try:
        fields = AnswerFields.model_validate(dict(answer))
    except (ValueError, OverflowError):
        return None
    conf = fields.confidence
    source = str(answer.get("source") or "span-03")
    probs = fields.probs or {}
    meta: dict[str, Any] = {"onset": fields.onset} if fields.onset is not None else {}
    explicit_where: Where | None = fields.where
    value = fields.value
    if isinstance(value, Mapping):
        wrapped = cast("Mapping[str, Any]", value)
        if len(wrapped) != 1 or kind not in wrapped:
            return None
        value = wrapped[kind]
    if kind in ("yes_no", "choice"):
        expected = bool if kind == "yes_no" else str
        if value is not None and not isinstance(value, expected):
            return None
        return Observation(
            t=t, name=qid, kind=kind, value=value, source=source, conf=conf, probs=probs
        )
    if kind == "moment":
        if not isinstance(value, bool):
            return None
        return Observation(
            t=t,
            name=qid,
            kind=kind,
            value=value,
            source=source,
            conf=conf,
            where=explicit_where,
            fired=value,
            meta=meta,
        )
    if kind == "count":
        return Observation(t=t, name=qid, kind=kind, value=value, source=source, conf=conf)
    if kind not in ("points", "boxes") or (value is not None and not isinstance(value, list)):
        return None
    locations = cast("list[dict[str, Any]]", value or [])
    try:
        validate_answer_value(kind, locations)
    except (ValueError, OverflowError):
        return None
    items = [dict(item) for item in locations]
    where = explicit_where
    if where is None and items:
        first = items[0]
        if kind == "points":
            where = Where(point=(float(first["x"]), float(first["y"])))
        else:
            x0, y0, x1, y1 = (float(first[key]) for key in ("x0", "y0", "x1", "y1"))
            where = Where(box=(x0, y0, x1, y1), point=((x0 + x1) / 2, (y0 + y1) / 2))
    return Observation(t=t, name=qid, kind=kind, value=items, source=source, conf=conf, where=where)
