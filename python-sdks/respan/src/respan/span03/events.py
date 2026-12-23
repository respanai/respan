"""Events emitted by the streaming filter engine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

from .observations import Where

__all__ = [
    "CountChanged",
    "EventFired",
    "SignalEvent",
    "StateEnded",
    "StateStarted",
    "Verification",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class Verification:
    """A second opinion on a signal event, from an application verifier."""

    passed: bool
    source: str  # who verified: "span-03-v14 ask", a vision LLM, ...
    answer: Any = None
    conf: float | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SignalEvent:
    """Base class for events derived from a question's answers over time."""

    kind: ClassVar[str] = "signal"

    t: float
    at: float = field(default_factory=time.time)
    name: str
    source: str  # the model weight that produced the underlying answers
    verification: Verification | None = None

    def format(self) -> str | None:
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class EventFired(SignalEvent):
    """A moment fired. ``t`` is when it began (its onset)."""

    kind: ClassVar[str] = "fired"

    conf: float
    where: Where | None = None

    def format(self) -> str | None:
        return f"{self.name} happened (conf {self.conf:.2f})"


@dataclass(frozen=True, slots=True, kw_only=True)
class StateStarted(SignalEvent):
    """A state began and held long enough to count. ``t`` is when it began.

    ``id`` is stable across the state's lifecycle and matches its
    :class:`StateEnded`. ``confirmed_t`` is when the debounce completed.
    """

    kind: ClassVar[str] = "started"

    id: str
    value: Any
    previous: Any
    confirmed_t: float
    conf: float

    def format(self) -> str | None:
        label = "began" if self.value is True else f"became {self.value!r}"
        return f"{self.name} {label}"


@dataclass(frozen=True, slots=True, kw_only=True)
class StateEnded(SignalEvent):
    """A state ended. ``t`` is the end time, ``start_t`` when it began.

    ``reason`` is ``"changed"`` (another value took over), ``"stale"`` (no answers
    for longer than ``timeout``) or ``"session_ended"``.
    """

    kind: ClassVar[str] = "ended"

    id: str
    value: Any
    start_t: float
    peak_conf: float
    reason: str

    @property
    def duration(self) -> float:
        return (self.t or self.start_t) - self.start_t

    def format(self) -> str | None:
        return f"{self.name} ended after {self.duration:.1f}s ({self.reason})"


@dataclass(frozen=True, slots=True, kw_only=True)
class CountChanged(SignalEvent):
    """A count moved to a new level (after smoothing and deadband)."""

    kind: ClassVar[str] = "level"

    value: float
    previous: float | None

    def format(self) -> str | None:
        label = str(self.value).removesuffix(".0")
        return f"{self.name} = {label}"
