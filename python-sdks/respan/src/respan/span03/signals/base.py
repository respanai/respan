"""Signal base class and event selectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, Self, TypeVar

from ..events import SignalEvent
from ..observations import Observation
from ..protocol import is_finite_number
from ..questions import snapshot_question

if TYPE_CHECKING:
    from .verify import Verifier

__all__ = ["EventSelector", "Signal"]

Settlement = Callable[[Literal["commit", "abort"]], list[SignalEvent] | None]

S = TypeVar("S", bound=SignalEvent)


@dataclass(frozen=True, slots=True)
class EventSelector(Generic[S]):
    """Matches one kind of event from one signal, optionally filtered.

    Use ``selector.matches(event)`` while iterating stream events.
    """

    kind: type[S]
    name: str
    predicate: Callable[[S], bool] | None = None

    def matches(self, event: SignalEvent) -> bool:
        if not isinstance(event, self.kind) or event.name != self.name:
            return False
        return self.predicate is None or self.predicate(event)

    def where(self, predicate: Callable[[S], bool]) -> EventSelector[S]:
        """A narrower selector, e.g. ``down.ended.where(lambda e: e.duration > 5)``."""
        previous = self.predicate
        if previous is None:
            return EventSelector(self.kind, self.name, predicate)
        return EventSelector(self.kind, self.name, lambda e: previous(e) and predicate(e))

    def __repr__(self) -> str:
        suffix = " (filtered)" if self.predicate else ""
        return f"<{self.kind.__name__} from {self.name!r}{suffix}>"


def checked_confidence(value: float | None, name: str = "min_conf") -> float | None:
    if value is not None and (not is_finite_number(value) or not 0 <= value <= 1):
        raise ValueError(f"{name} must be between 0 and 1")
    return value


class Signal(ABC):
    """Turns one question's observations into lifecycle events.

    Signals are pure and synchronous: feed observations in time order through
    :meth:`update`, call :meth:`finish` at the end.
    """

    def __init__(self, question: Mapping[str, Any]) -> None:
        self.kind, self.question = snapshot_question(question)
        self._name: str = self.question["id"]
        self.last: Observation | None = None
        self.verifier: Verifier | None = None
        self.require_verification = False

    def verify(
        self,
        check: Mapping[str, Any] | Verifier,
        *,
        require: bool = False,
        accept: Callable[[Mapping[str, Any]], bool] | None = None,
        min_conf: float | None = None,
    ) -> Self:
        """Get a second opinion before handlers see this signal's onset events.

        ``check`` is a question for the supplied verifier context or any
        :class:`~respan.span03.signals.verify.Verifier`.
        With ``require=True`` events that fail verification are suppressed;
        otherwise they are delivered with ``event.verification`` attached.
        """
        from .verify import AskVerifier

        if self.kind not in ("yes_no", "choice", "moment"):
            raise TypeError("verification requires a state or moment signal")

        if isinstance(check, Mapping):
            self.verifier = AskVerifier(check, accept=accept, min_conf=min_conf)
        elif callable(check):
            if accept is not None or min_conf is not None:
                raise TypeError("accept/min_conf apply to question checks only")
            self.verifier = check
        else:
            raise TypeError("expected a v2 question or verifier")
        self.require_verification = require
        return self

    @property
    def name(self) -> str:
        return self._name

    @property
    @abstractmethod
    def current_value(self) -> Any:
        """Snapshot of the current filtered value."""

    def begin_verification(self, event: SignalEvent) -> Settlement:
        """Capture this onset. Settlement returns None if the check became obsolete."""
        return lambda action: []

    def can_deliver(self, t: float) -> bool:
        """Check delivery eligibility without consuming a rate-limit slot."""
        return True

    def admit(self, t: float) -> bool:
        """Commit delivery after verification."""
        return True

    @abstractmethod
    def update(self, observation: Observation) -> list[SignalEvent]:
        """Consume one observation and return the events it caused."""

    def finish(self, reason: str = "session_ended") -> list[SignalEvent]:
        """Close any open state when the stream ends."""
        return []

    @abstractmethod
    def reset(self) -> None:
        """Forget all state (e.g. after the model's memory restarted)."""

    def options(self) -> dict[str, Any]:
        """Configuration used by the signal representation."""
        return {}

    def __repr__(self) -> str:
        opts = ", ".join(f"{k}={v!r}" for k, v in self.options().items())
        return f"{type(self).__name__}({self.question!r}{', ' + opts if opts else ''})"
