"""Event signals: things that happen at a moment, with a throttle."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from ..events import EventFired, SignalEvent
from ..observations import Observation
from ..protocol import is_finite_number
from .base import EventSelector, Settlement, Signal, checked_confidence

__all__ = ["EventSignal"]


class EventSignal(Signal):
    """Emits :class:`EventFired` when the model reports the moment.

    Every occurrence the model reports becomes an :class:`EventFired`; the
    server already merges the frames of one occurrence into a single fire.

    Args:
        throttle: notify at most once per this many seconds of video time (0, the
            default, notifies every occurrence). It is applied when an event is
            delivered, after any verification, so a fire that verification
            rejects does not hold back the next real one.
        min_conf: ignore fires below this confidence. Tune it for each model build.
    """

    def __init__(
        self, question: Mapping[str, Any], *, throttle: float = 0.0, min_conf: float | None = None
    ):
        super().__init__(question)
        if self.kind != "moment":
            raise TypeError(f"{type(self).__name__} cannot handle {self.kind!r} questions")
        if not is_finite_number(throttle) or throttle < 0:
            raise ValueError("throttle must be >= 0")
        self.throttle = throttle
        self.min_conf = checked_confidence(min_conf)
        self.last_fired: float | None = None
        self.count = 0
        self._last_delivered: float | None = None
        self._generation = 0

    @property
    def fired(self) -> EventSelector[EventFired]:
        return EventSelector(EventFired, self.name)

    @property
    def current_value(self) -> Any:
        return self.last_fired

    def update(self, observation: Observation) -> list[SignalEvent]:
        self.last = observation
        if not observation.fired:
            return []
        conf = observation.conf or 0.0
        if self.min_conf is not None and conf < self.min_conf:
            return []
        onset = float(observation.meta.get("onset", observation.t))
        if not self.require_verification:
            self.last_fired = onset
            self.count += 1
        return [
            EventFired(
                t=onset,
                name=self.name,
                source=observation.source,
                conf=conf,
                where=observation.where,
            )
        ]

    def can_deliver(self, t: float) -> bool:
        """Check the throttle without reserving a delivery before verification."""
        return (
            self.throttle <= 0
            or self._last_delivered is None
            or t - self._last_delivered >= self.throttle
        )

    def admit(self, t: float) -> bool:
        """Commit the throttle only for a delivered fire."""
        if not self.can_deliver(t):
            return False
        if self.require_verification:
            self.last_fired = t
            self.count += 1
        self._last_delivered = t
        return True

    def begin_verification(self, event: SignalEvent) -> Settlement:
        generation = self._generation

        def settle(action: Literal["commit", "abort"]) -> list[SignalEvent] | None:
            return [] if generation == self._generation else None

        return settle

    def reset(self) -> None:
        self._generation += 1
        self.last = None
        self.last_fired = None
        self.count = 0
        self._last_delivered = None

    def options(self) -> dict[str, Any]:
        return {"throttle": self.throttle, "min_conf": self.min_conf}
