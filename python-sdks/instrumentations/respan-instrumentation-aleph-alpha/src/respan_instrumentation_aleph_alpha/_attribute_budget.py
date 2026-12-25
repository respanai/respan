"""Fit flattened message copies into a span's attribute limit.

When a span's attribute dict is full, OpenTelemetry SDK 1.46 drops the new key,
while 1.45 and older evict the oldest one. The canonical attributes (full
request/response JSON, model, log type) must survive either way, so the
flattened ``gen_ai.prompt.N.*`` / ``gen_ai.completion.N.*`` copies get only the
room left after them: whole messages, completions first, then prompts newest
first, and copies already on the span that rank lower are evicted to make room.
Spans without the SDK's bounded attribute dict get everything.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from opentelemetry.semconv_ai import SpanAttributes

_PROMPT_PREFIX = f"{SpanAttributes.LLM_PROMPTS}."
_COMPLETION_PREFIX = f"{SpanAttributes.LLM_COMPLETIONS}."


def is_message_copy(key: str) -> bool:
    return key.startswith((_PROMPT_PREFIX, _COMPLETION_PREFIX))


def _rank(key: str) -> tuple[bool, int]:
    is_prompt = key.startswith(_PROMPT_PREFIX)
    rest = key[len(_PROMPT_PREFIX if is_prompt else _COMPLETION_PREFIX) :]
    index = rest.split(".", 1)[0]
    number = int(index) if index.isdigit() else 0
    return is_prompt, -number if is_prompt else number


def fit_message_copies(
    span: Any, canonical: Iterable[str], copies: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the copies to write after ``canonical``, evicting outranked ones.

    Call before writing ``canonical`` and the returned copies, in that order.
    """
    current = getattr(span, "_attributes", None)
    maxlen = getattr(current, "maxlen", None)
    if current is None or not isinstance(maxlen, int):
        return dict(copies)
    present = [key for key in tuple(current) if is_message_copy(key)]
    fixed = len(current) - len(present)
    fixed += sum(1 for key in set(canonical) if key not in current)
    budget = maxlen - fixed
    groups: dict[tuple[bool, int], set[str]] = {}
    for key in (*present, *copies):
        groups.setdefault(_rank(key), set()).add(key)
    kept: set[str] = set()
    for group in sorted(groups):
        keys = groups[group]
        if len(keys) > budget:
            break
        kept |= keys
        budget -= len(keys)
    for key in present:
        if key not in kept:
            current.pop(key, None)
    return {key: value for key, value in copies.items() if key in kept}
