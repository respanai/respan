"""Tracing is initialized explicitly, independently of the model gateway."""

import asyncio
import sys
from threading import Lock
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._core import Respan as RespanTracing


class Tracing:
    def __init__(self, key: str):
        self._key = key
        self._lock = Lock()
        self._active: "RespanTracing | None" = None
        self._closed = False

    def enable(self, **options: Any) -> "RespanTracing":
        """Enable the existing tracing engine once. Configure it on the first call."""
        if sys.version_info >= (3, 14):
            raise RuntimeError("Respan tracing requires Python 3.11–3.13.")
        with self._lock:
            if self._closed:
                raise RuntimeError("Respan client is closed")
            if self._active is not None:
                if options:
                    raise ValueError("Tracing is already enabled. Configure it on the first call.")
                return self._active
            from ._core import Respan as RespanTracing

            options.setdefault("api_key", self._key)
            self._active = RespanTracing(**options)
            return self._active

    def _close(self) -> None:
        with self._lock:
            self._closed = True
            active, self._active = self._active, None
        if active is not None:
            active.shutdown()

    async def _aclose(self) -> None:
        with self._lock:
            self._closed = True
            if self._active is None:
                return
        await asyncio.to_thread(self._close)
