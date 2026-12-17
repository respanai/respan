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
