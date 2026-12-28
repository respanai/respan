"""Upload and relay result lines: a numbered drop takes the place of its frame's result."""

from __future__ import annotations

import json

import pytest

from respan.span03 import FrameResult
from respan.span03._uploads import Results
from respan.span03.errors import SpanError

CONFIG = {"questions": [{"id": "door", "text": "is the door open?", "type": "yes_no"}]}


def _result(seq: int) -> str:
    return json.dumps({"type": "result", "seq": seq, "answers": []})


def _drop(seq: int | None = None) -> str:
    msg: dict[str, object] = {"type": "dropped", "count": 1, "reason": "overloaded"}
    if seq is not None:
        msg["seq"] = seq
    return json.dumps(msg)


def test_numbered_drop_advances_seq_and_yields_nothing() -> None:
    results = Results(CONFIG, fps=5)
    assert isinstance(results.accept(_result(0))[1], FrameResult)
    kind, msg = results.accept(_drop(1))
    assert kind == "dropped"
    assert not isinstance(msg, FrameResult)
    assert results.next == 2
    _, row = results.accept(_result(2))
    assert isinstance(row, FrameResult)
    assert row["t"] == 0.4


def test_unnumbered_drop_keeps_position() -> None:
    results = Results(CONFIG, fps=5)
    assert results.accept(_drop())[0] == "dropped"
    assert results.next == 0


def test_numbered_drop_out_of_order_is_a_protocol_error() -> None:
    results = Results(CONFIG, fps=5)
    with pytest.raises(SpanError, match="sequence"):
        results.accept(_drop(1))
