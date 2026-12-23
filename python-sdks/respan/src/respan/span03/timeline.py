"""The timeline: client-side memory of a session.

The Span-03 server keeps only ~60 s of running memory and stores no answers,
so the timeline is the record of what a session saw. It is also what an agent
reads: :meth:`Timeline.to_text` renders a compact, time-ordered log.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any, TypeVar

from .events import SignalEvent, StateEnded, StateStarted
from .observations import Observation
from .signals import Signal, StateSignal

__all__ = ["Timeline"]

E = TypeVar("E", bound=SignalEvent)


class Timeline:
    """Observations and signal events in time order, trimmed to ``max_seconds``."""

    def __init__(self, max_seconds: float | None = 3600.0) -> None:
        self.max_seconds = max_seconds
        self._observations: deque[Observation] = deque()
        self._events: deque[SignalEvent] = deque()
        # Standalone timelines derive active state from events. Engine-owned
        # timelines read it from the signal, including direct resets and finishes.
        self._signals: Mapping[str, Signal] | None = None
        self._active: dict[str, tuple[str, float, Any]] = {}

    def __len__(self) -> int:
        return len(self._observations)

    # Writing --------------------------------------------------------------------

    def add_observation(self, observation: Observation) -> None:
        self._observations.append(observation)
        self._trim(observation.t)

    def add_event(self, event: SignalEvent) -> None:
        self._events.append(event)
        if self._signals is not None:
            return
        if isinstance(event, StateStarted):
            self._active[event.name] = (event.id, event.t, event.value)
        elif isinstance(event, StateEnded):
            active = self._active.get(event.name)
            if active is not None and active[0] == event.id:
                del self._active[event.name]

    def _trim(self, now: float) -> None:
        if self.max_seconds is None:
            return
        horizon = now - self.max_seconds
        while self._observations and self._observations[0].t < horizon:
            self._observations.popleft()
        while self._events and (self._events[0].t or 0.0) < horizon:
            self._events.popleft()

    # Reading --------------------------------------------------------------------

    @property
    def span(self) -> tuple[float, float] | None:
        if not self._observations:
            return None
        return self._observations[0].t, self._observations[-1].t

    def latest(self, name: str) -> Observation | None:
        return next((o for o in reversed(self._observations) if o.name == name), None)

    def window(self, start: float, end: float, name: str | None = None) -> list[Observation]:
        return [
            o
            for o in self._observations
            if start <= o.t <= end and (name is None or o.name == name)
        ]

    def series(self, name: str) -> list[tuple[float, Any, float | None]]:
        """``[(t, value, conf), ...]`` for one watch."""
        return [(o.t, o.value, o.conf) for o in self._observations if o.name == name]

    def events(
        self,
        kind: type[E] = SignalEvent,  # type: ignore[assignment]
        *,
        name: str | None = None,
        since: float | None = None,
    ) -> list[E]:
        return [
            e
            for e in self._events
            if isinstance(e, kind)
            and (name is None or e.name == name)
            and (since is None or (e.t or 0.0) >= since)
        ]

    def segments(self, name: str) -> list[tuple[float, float | None, Any]]:
        """``[(start, end, value), ...]`` for a state watch; ``end`` is ``None`` while open."""
        out: list[tuple[float, float | None, Any]] = [
            (e.start_t, e.t, e.value) for e in self.events(StateEnded, name=name)
        ]
        if self._signals is not None:
            signal = self._signals.get(name)
            if isinstance(signal, StateSignal) and signal.since is not None:
                out.append((signal.since, None, signal.value))
        elif name in self._active:
            _, start, value = self._active[name]
            out.append((start, None, value))
        return sorted(out, key=lambda s: s[0])

    def to_text(self, *, since: float | None = None, max_lines: int = 60) -> str:
        """A compact log of what happened, oldest first, for people and LLMs."""
        lines: list[tuple[float, str]] = []
        for event in self.events(since=since):
            t = event.t or 0.0
            if (label := event.format()) is not None:
                lines.append((t, f"t={t:.1f}s  {label}"))
        if not lines:
            return "(nothing has happened yet)"
        lines.sort(key=lambda line: line[0])
        text = [line for _, line in lines]
        omitted = len(text) - max(0, max_lines)
        if omitted > 0:
            text = [f"... {omitted} earlier lines omitted", *text[omitted:]]
        return "\n".join(text)


class SignalTimeline(Timeline):
    def __init__(self, max_seconds: float | None, signals: Mapping[str, Signal]) -> None:
        super().__init__(max_seconds)
        self._signals = signals
