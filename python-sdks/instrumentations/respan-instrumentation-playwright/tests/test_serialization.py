from __future__ import annotations

import json
import math
import pathlib
import re

from respan_instrumentation_playwright._constants import MASKED_TEXT
from respan_instrumentation_playwright._serialization import (
    _MAX_DEPTH,
    json_string,
    jsonable,
)


def test_primitives_and_special_values():
    assert jsonable(None) is None
    assert jsonable(True) is True
    assert jsonable(42) == 42
    assert jsonable(1.5) == 1.5
    assert jsonable(math.nan) == "nan"
    assert jsonable(math.inf) == "inf"
    assert jsonable(b"abc") == {"type": "bytes", "length": 3}
    assert jsonable(bytearray(b"ab")) == {"type": "bytes", "length": 2}
    assert jsonable(memoryview(b"abcd")) == {"type": "bytes", "length": 4}
    assert jsonable(re.compile(r"foo\d+")) == r"foo\d+"
    assert jsonable(pathlib.PurePosixPath("/tmp/a.png")) == "/tmp/a.png"


def test_circular_dict_and_list_are_bounded():
    d: dict[str, object] = {}
    d["self"] = d
    assert jsonable(d) == {"self": {"type": "dict", "circular": True}}

    lst: list[object] = []
    lst.append(lst)
    assert jsonable(lst) == [{"type": "list", "circular": True}]

    # Shared (non-circular) references still serialize fully.
    shared = {"x": 1}
    assert jsonable([shared, shared]) == [{"x": 1}, {"x": 1}]
    assert json.loads(json_string(d)) == {"self": {"type": "dict", "circular": True}}


def test_deep_nesting_truncates_at_max_depth():
    node: object = "leaf"
    for _ in range(_MAX_DEPTH + 3):
        node = {"child": node}
    out = jsonable(node)
    cursor = out
    for _ in range(_MAX_DEPTH):
        assert isinstance(cursor, dict)
        cursor = cursor["child"]
    assert cursor == {"type": "dict", "truncated": True}


def test_large_collections_truncate_at_max_items():
    mapping = {f"k{i}": i for i in range(10)}
    out_map = jsonable(mapping, max_items=3)
    assert len(out_map) == 4
    assert out_map["__truncated_items__"] is True

    seq = list(range(10))
    out_seq = jsonable(seq, max_items=3)
    assert out_seq == [0, 1, 2, {"type": "truncated", "max_items": 3}]


def test_sensitive_keys_redacted_preserving_placeholders():
    payload = {
        "headers": {
            "Authorization": "Bearer super-secret",
            "api_key": "sk-123456",
            "x-api-key": "raw-key",
            "accept": "application/json",
            "password": MASKED_TEXT,
            "token": "<secret>api_token</secret>",
        }
    }
    out = jsonable(payload)
    assert out == {
        "headers": {
            "Authorization": "[REDACTED]",
            "api_key": "[REDACTED]",
            "x-api-key": "[REDACTED]",
            "accept": "application/json",
            "password": MASKED_TEXT,
            "token": "<secret>api_token</secret>",
        }
    }
    encoded = json_string(payload)
    assert "super-secret" not in encoded
    assert "sk-123456" not in encoded
    assert "raw-key" not in encoded


def test_hostile_object_does_not_leak_or_trigger_getattr():
    class HostileObject:
        def __init__(self) -> None:
            self.api_key = "sk-should-not-leak"

        @property
        def _impl_obj(self):
            raise AssertionError("descriptor _impl_obj must not run")

        def __getattr__(self, name: str):
            raise AssertionError(f"__getattr__({name!r}) must not run")

        def __str__(self) -> str:
            raise AssertionError("__str__ must not run")

    obj = HostileObject()
    assert jsonable(obj) == {"type": "HostileObject"}
    assert jsonable({obj: "v"}) == {"<HostileObject>": "v"}
    assert json_string({"obj": obj}) == '{"obj": {"type": "HostileObject"}}'


def test_playwright_wrapper_impl_obj_still_described():
    class FakeImpl:
        _selector = "#submit"

        @property
        def url(self) -> str:
            return "https://example.com"

    class FakeWrapper:
        def __init__(self) -> None:
            self._impl_obj = FakeImpl()

    assert jsonable(FakeWrapper()) == {
        "type": "FakeImpl",
        "selector": "#submit",
        "url": "https://example.com",
    }
