"""Count signals: smoothed counts with a deadband."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from typing import Any

from ..events import CountChanged, SignalEvent
from ..observations import Observation
from ..protocol import is_finite_number
from .base import EventSelector, Signal, checked_confidence

__all__ = ["CountSignal"]


class CountSignal(Signal):
    """Emits :class:`CountChanged` when a count settles on a new level.

    The level is the median of the answers in the last ``window`` seconds. A
    change is reported when the median moves at least ``deadband`` away from
    the last reported level. With ``integer=True`` (counts) levels are rounded.
    """

    def __init__(
        self,
        question: Mapping[str, Any],
        *,
        window: float = 1.0,
        deadband: float = 0.6,
        integer: bool = True,
        min_conf: float | None = None,
    ) -> None:
        super().__init__(question)
        if self.kind != "count":
            raise TypeError(f"{type(self).__name__} cannot handle {self.kind!r} questions")
        if not all(is_finite_number(x) and x >= 0 for x in (window, deadband)):
            raise ValueError("window and deadband must be >= 0")
        self.window = window
        self.deadband = deadband
        if type(integer) is not bool:
            raise TypeError("integer must be a boolean")
        self.integer = integer
        self.min_conf = checked_confidence(min_conf)
        self.reset()

    @property
    def changed(self) -> EventSelector[CountChanged]:
        return EventSelector(CountChanged, self.name)

    @property
    def value(self) -> float | None:
        """Last reported level."""
        return self._level

    def reset(self) -> None:
        self.last = None
        self._samples: deque[tuple[float, float]] = deque()
        self._level: float | None = None

    @property
    def current_value(self) -> Any:
        return self.value

    def update(self, observation: Observation) -> list[SignalEvent]:
        self.last = observation
        if self.min_conf is not None and (observation.conf or 0.0) < self.min_conf:
            return []
        try:
            value = float(observation.value)
        except (TypeError, ValueError, OverflowError):
            return []
        if not math.isfinite(value):
            return []
        self._samples.append((observation.t, value))
        while self._samples and observation.t - self._samples[0][0] > self.window:
            self._samples.popleft()
        values = sorted(v for _, v in self._samples)
        mid = len(values) // 2
        smoothed = values[mid]
        if len(values) % 2 == 0:
            a, b = values[mid - 1], values[mid]
            total = a + b
            smoothed = total / 2 if math.isfinite(total) else a / 2 + b / 2
        if self._level is not None and abs(smoothed - self._level) < self.deadband:
            return []
        level = float(round(smoothed)) if self.integer else smoothed
        if level == self._level:
            return []
        previous, self._level = self._level, level
        return [
            CountChanged(
                t=observation.t,
                name=self.name,
                source=observation.source,
                value=level,
                previous=previous,
            )
        ]

    def options(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "deadband": self.deadband,
            "integer": self.integer,
            "min_conf": self.min_conf,
        }
