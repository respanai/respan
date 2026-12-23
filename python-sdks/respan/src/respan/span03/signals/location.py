"""Location signals: where something is, kept as current state."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from typing import Any

from ..events import SignalEvent
from ..observations import Observation
from .base import Signal, checked_confidence

__all__ = ["LocationSignal"]


class LocationSignal(Signal):
    """Keeps the latest location from a points or boxes question.

    Locations are state, not events: read :attr:`box` / :attr:`point` when you
    need them, for example to prompt a segmentation model at the moment another
    watch fires.
    """

    def __init__(self, question: Mapping[str, Any], *, min_conf: float | None = None) -> None:
        super().__init__(question)
        if self.kind not in ("points", "boxes"):
            raise TypeError(f"{type(self).__name__} cannot handle {self.kind!r} questions")
        self.min_conf = checked_confidence(min_conf)

    @property
    def box(self) -> tuple[float, float, float, float] | None:
        return self.last.where.box if self.last and self.last.where else None

    @property
    def point(self) -> tuple[float, float] | None:
        return self.last.where.point if self.last and self.last.where else None

    @property
    def current_value(self) -> Any:
        if not self.last or not self.last.value:
            return []
        return [copy(row) for row in self.last.value]

    def update(self, observation: Observation) -> list[SignalEvent]:
        if self.min_conf is None or (observation.conf or 0.0) >= self.min_conf:
            self.last = observation
        return []

    def reset(self) -> None:
        self.last = None

    def options(self) -> dict[str, Any]:
        return {"min_conf": self.min_conf}
