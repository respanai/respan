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
if sys.version_info >= (3, 14):
    try:
        from respan import Respan as Tracing
    except ImportError as error:
        assert "respan.models" in str(error)
    else:
        raise AssertionError("expected a tracing compatibility message")
""",
        ],
        check=True,
    )
