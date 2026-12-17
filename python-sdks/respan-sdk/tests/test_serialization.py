from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
import json
from pathlib import Path
import threading
from uuid import UUID

from pydantic import BaseModel, ConfigDict
import pytest

from respan_sdk.utils.serialization import serialize_value


class ArrayLike:
    def tolist(self):
        return [[0.1, 0.2], [0.3, 0.4]]


class ModelLike:
    def model_dump(self):
        return {"name": "record", "vectors": ArrayLike()}


@dataclass
class Container:
    created_on: date
    result: ModelLike


class FakeClient:
    def __init__(self, api_key: str = "sk-proj-SECRETKEY123"):
        self.api_key = api_key
        self._secret = "internal-token"


class Assistant:
    def __init__(self, client=None):
        self.client = client or FakeClient()
        self.model = "gpt-4o"


class Color(Enum):
    RED = "red"
    ONE = 1


class SensitiveMapping(Mapping):
    def __init__(self, data):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


@dataclass
class ServiceConfig:
    name: str
    client: FakeClient
    lock: threading.RLock = field(default_factory=threading.RLock)


class RuntimeModel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    label: str
    client: FakeClient


def test_serialize_value_normalizes_sdk_containers_and_array_values():
    assert serialize_value(
        Container(created_on=date(2026, 8, 17), result=ModelLike())
    ) == {
        "created_on": "2026-08-17",
        "result": {
            "name": "record",
            "vectors": [[0.1, 0.2], [0.3, 0.4]],
        },
    }


def test_serialize_value_bounds_arbitrary_objects_and_wrappers():
    assistant = Assistant()
    serialized = serialize_value(assistant)
    assert serialized == "<Assistant>"
    assert "sk-proj-SECRETKEY123" not in json.dumps(serialized)

    nested = serialize_value({"assistant": assistant, "items": [FakeClient()]})
    assert nested == {"assistant": "<Assistant>", "items": ["<FakeClient>"]}
    assert "sk-proj-SECRETKEY123" not in json.dumps(nested)


def test_serialize_value_bounds_real_openai_client():
    openai = pytest.importorskip("openai")
    client = openai.OpenAI(api_key="sk-proj-SECRETKEY123")
    serialized = serialize_value(Assistant(client=client))
    assert serialized == "<Assistant>"
    assert "sk-proj-SECRETKEY123" not in json.dumps(serialized)


def test_serialize_value_handles_dataclass_with_non_deepcopyable_fields():
    cfg = ServiceConfig(name="worker", client=FakeClient())
    serialized = serialize_value(cfg)
    assert serialized == {
        "name": "worker",
        "client": "<FakeClient>",
        "lock": "<RLock>",
    }
    assert "sk-proj-SECRETKEY123" not in json.dumps(serialized)


def test_serialize_value_bounds_client_inside_pydantic_model():
    model = RuntimeModel(label="ok", client=FakeClient())
    serialized = serialize_value(model)
    assert serialized == {"label": "ok", "client": "<FakeClient>"}
    assert "sk-proj-SECRETKEY123" not in json.dumps(serialized)


def test_serialize_value_handles_cycles_shared_refs_and_depth_limit():
    cyclic_dict = {"name": "root"}
    cyclic_dict["self"] = cyclic_dict
    assert serialize_value(cyclic_dict) == {
        "name": "root",
        "self": "<Circular dict>",
    }

    cyclic_list = [1]
    cyclic_list.append(cyclic_list)
    assert serialize_value(cyclic_list) == [1, "<Circular list>"]

    shared = {"x": 42}
    dag = {"first": shared, "second": shared}
    assert serialize_value(dag) == {"first": {"x": 42}, "second": {"x": 42}}

    deep = "leaf"
    for _ in range(40):
        deep = {"child": deep}
    serialized_deep = serialize_value(deep)
    encoded = json.dumps(serialized_deep)
    assert "<dict>" in encoded


def test_serialize_value_handles_stdlib_scalars_types_and_non_dict_mappings():
    uid = UUID("12345678-1234-5678-1234-567812345678")
    ts = datetime(2026, 8, 17, 12, 0, tzinfo=timezone.utc)
    headers = SensitiveMapping({"authorization": "Bearer sk-secret"})

    result = serialize_value(
        {
            "bool": True,
            "int": 7,
            "nan": float("nan"),
            "inf": float("inf"),
            "enum": Color.RED,
            "enum_int": Color.ONE,
            "ts": ts,
            "uuid": uid,
            "decimal": Decimal("12.34"),
            "path": Path("/tmp/file.txt"),
            "bytes": b"abc",
            "cls": ServiceConfig,
            "mapping": headers,
        }
    )

    assert result["bool"] is True
    assert result["int"] == 7
    assert result["nan"] == "nan"
    assert result["inf"] == "inf"
    assert result["enum"] == "red"
    assert result["enum_int"] == 1
    assert result["ts"] == "2026-08-17T12:00:00+00:00"
    assert result["uuid"] == str(uid)
    assert result["decimal"] == "12.34"
    assert result["path"] == str(Path("/tmp/file.txt"))
    assert result["bytes"] == "<bytes: 3 bytes>"
    assert result["cls"] == "<type>"
    assert result["mapping"] == "<SensitiveMapping>"
    assert "sk-secret" not in json.dumps(result)


def test_serialize_value_rejects_descriptors_and_getattr_hooks_on_clients():
    class HostileClient:
        def __init__(self):
            self.api_key = "sk-secret-must-not-leak"

        @property
        def model_dump(self):
            raise AssertionError("descriptor model_dump must not be invoked")

        def __getattr__(self, name):
            raise AssertionError(f"__getattr__({name!r}) must not be invoked")

    class HostileKey:
        def __str__(self):
            raise AssertionError("__str__ on arbitrary key must not be invoked")

    client = HostileClient()
    assert serialize_value(client) == "<HostileClient>"
    payload = serialize_value({"client": client, HostileKey(): "ok"})
    assert payload == {"client": "<HostileClient>", "<HostileKey>": "ok"}
    assert "sk-secret-must-not-leak" not in json.dumps(payload)


def test_serialize_value_enforces_explicit_depth_and_item_bounds():
    nested = {"a": {"b": {"c": {"d": 1}}}}
    bounded_depth = serialize_value(nested, max_depth=2)
    assert bounded_depth == {"a": {"b": "<dict>"}}

    bounded_list = serialize_value(list(range(10)), max_items=3)
    assert bounded_list == [0, 1, 2, "<... truncated at 3 items>"]

    bounded_dict = serialize_value({f"k{i}": i for i in range(10)}, max_items=3)
    assert bounded_dict == {"k0": 0, "k1": 1, "k2": 2, "__truncated_items__": True}


def test_serialize_value_redacts_credentials_scrubs_urls_and_truncates_utf8():
    payload = {
        "api_key": "sk-secret-123",
        "authorization": "Bearer secret-jwt",
        "nested": {"password": "hunter2", "prompt_tokens": 42, "session_id": "sess-1"},
        "endpoint": "https://alice:s3cr3t@api.example.com/v1/chat?api_key=sk-q&model=gpt-4#access_token=frag-tok",
        "tool_schema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string", "default": "sk-default-secret"}
            },
        },
    }
    serialized = serialize_value(payload)
    encoded = json.dumps(serialized)
    for secret in ("sk-secret-123", "secret-jwt", "hunter2", "alice", "s3cr3t", "sk-q", "frag-tok", "sk-default-secret"):
        assert secret not in encoded
    assert serialized["api_key"] == "[REDACTED]"
    assert serialized["nested"]["password"] == "[REDACTED]"
    assert serialized["nested"]["prompt_tokens"] == 42
    assert serialized["nested"]["session_id"] == "sess-1"
    assert serialized["endpoint"] == "https://api.example.com/v1/chat?api_key=%5BREDACTED%5D&model=gpt-4#access_token=[REDACTED]" or serialized["endpoint"] == "https://api.example.com/v1/chat?api_key=[REDACTED]&model=gpt-4#access_token=[REDACTED]"
    assert serialized["tool_schema"]["properties"]["api_key"]["type"] == "string"
    assert serialized["tool_schema"]["properties"]["api_key"]["default"] == "[REDACTED]"

    emoji_text = "😀" * 30
    truncated = serialize_value(emoji_text, max_string_bytes=32)
    assert len(truncated.encode("utf-8")) <= 32
    assert truncated.endswith("...[truncated]")
    truncated.encode("utf-8").decode("utf-8")


def test_log_params_stringify_input_bounds_arbitrary_objects():
    from respan_sdk.respan_types.log_types import RespanFullLogParams

    params = RespanFullLogParams(input={"client": FakeClient(api_key="sk-secret-999")})
    assert "sk-secret-999" not in params.input
    assert json.loads(params.input) == {"client": "<FakeClient>"}
