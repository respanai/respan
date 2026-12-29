"""The model client must remain usable without the tracing stack."""

import subprocess
import sys


def test_models_import_without_tracing():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from respan.models import AsyncRespan, Respan
from respan.span03 import Span
assert "respan_tracing" not in sys.modules
import respan
assert respan.Respan is Respan and respan.AsyncRespan is AsyncRespan
with Respan(api_key="test"):
    assert "respan_tracing" not in sys.modules
""",
        ],
        check=True,
    )


def test_opt_in_tracing(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from unittest.mock import Mock

    import pytest
    from respan import Respan

    if sys.version_info >= (3, 14):
        pytest.skip("tracing requires Python <3.14")
    engine = Mock()
    monkeypatch.setitem(sys.modules, "respan._core", SimpleNamespace(Respan=engine))
    with Respan(api_key="test", gateway_url="http://localhost:8080") as client:
        engine.assert_not_called()
        with ThreadPoolExecutor(max_workers=4) as pool:
            instances = list(pool.map(lambda _: client.tracing.enable(), range(8)))
        assert all(item is engine.return_value for item in instances)
        engine.assert_called_once_with(api_key="test")
        with pytest.raises(ValueError, match="already enabled"):
            client.tracing.enable(app_name="other")
    engine.return_value.shutdown.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        client.tracing.enable()
