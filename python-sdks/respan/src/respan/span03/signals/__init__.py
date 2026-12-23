"""Signals: per-question time logic that turns answers into events (layer 2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..questions import question_kind
from .base import EventSelector, Signal
from .count import CountSignal
from .event import EventSignal
from .location import LocationSignal
from .state import StateSignal

__all__ = [
    "CountSignal",
    "EventSelector",
    "EventSignal",
    "LocationSignal",
    "Signal",
    "StateSignal",
    "signal_for",
]

_DEFAULTS: dict[str, type[Signal]] = {
    "moment": EventSignal,
    "yes_no": StateSignal,
    "choice": StateSignal,
    "count": CountSignal,
    "points": LocationSignal,
    "boxes": LocationSignal,
}


def signal_for(question: Mapping[str, Any], **options: Any) -> Signal:
    """The default signal for a v2 question, configured with ``options``."""
    return _DEFAULTS[question_kind(question)](question, **options)
