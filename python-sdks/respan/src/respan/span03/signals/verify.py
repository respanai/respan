"""Verifiers: second opinions on signal events.

A signal proposes an event and a verifier confirms it before
handlers see it. :class:`AskVerifier` calls the application-provided context.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol, cast

from ..events import SignalEvent, Verification
from ..protocol import validate_answer_value
from ..questions import snapshot_question
from .base import checked_confidence

__all__ = ["AskVerifier", "Verifier", "VerifierContext"]


class VerifierContext(Protocol):
    """Minimal surface required by a verifier."""

    @property
    def model(self) -> str: ...

    async def ask(self, question: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the question ID, a single kind-wrapped value and confidence in [0, 1]."""
        ...


class Verifier(Protocol):
    """Decides whether a signal event is real."""

    async def __call__(self, event: SignalEvent, context: VerifierContext) -> Verification: ...


class AskVerifier:
    """Verify using the application's follow-up question provider.

    By default a yes/no question passes on "yes". Pass ``accept`` for other
    answer types, e.g. ``accept=lambda a: a["value"]["choice"] == "visitor"``.
    """

    def __init__(
        self,
        question: Mapping[str, Any],
        *,
        accept: Callable[[Mapping[str, Any]], bool] | None = None,
        min_conf: float | None = None,
    ) -> None:
        self.kind, self.question = snapshot_question(question)
        self.accept = accept if accept is not None else self._default_accept
        self.min_conf = checked_confidence(min_conf)

    def _default_accept(self, answer: Mapping[str, Any]) -> bool:
        return bool(answer["value"][self.kind])

    async def __call__(self, event: SignalEvent, context: VerifierContext) -> Verification:
        _, question = snapshot_question(self.question)
        answer = await context.ask(question)
        raw = answer.get("value")
        if answer.get("question") != self.question["id"] or not isinstance(raw, Mapping):
            raise ValueError("verifier answer does not match the question")
        value = cast(Mapping[str, Any], raw)
        if len(value) != 1 or self.kind not in value:
            raise ValueError("verifier answer does not match the question")
        result = value[self.kind]
        try:
            validate_answer_value(self.kind, result)
        except ValueError:
            raise ValueError(f"invalid verifier answer for {self.kind}") from None
        confidence = checked_confidence(answer.get("confidence"), "confidence")
        if confidence is None:
            raise ValueError("verifier answer requires confidence")
        # A provider may reuse its coordinate buffer after verification.
        if self.kind in ("points", "boxes"):
            result = [dict(row) for row in result]
        passed = self.accept(answer)
        if self.min_conf is not None and confidence < self.min_conf:
            passed = False
        return Verification(
            passed=passed,
            source=f"{context.model or 'span-03'} ask",
            answer=result,
            conf=confidence,
            detail=self.question["text"],
        )

    def __repr__(self) -> str:
        return f"AskVerifier({self.question['text']!r})"
