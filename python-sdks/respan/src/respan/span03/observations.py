"""Observations: model outputs on a shared timeline.

Every model's output becomes an :class:`Observation`: Span-03's per-frame
answers now, and on-demand perceivers (vision LLMs, SAM) later. Signals and the
timeline work on observations, so they do not care which model produced them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel


class Where(BaseModel):
    """A location as fractions of the frame: x grows right, y grows down, both in [0, 1]."""

    point: tuple[float, float] | None = None
    box: tuple[float, float, float, float] | None = None

    def box_pixels(self, width: int, height: int) -> tuple[int, int, int, int] | None:
        """The box in pixels of a ``width`` x ``height`` image."""
        if self.box is None:
            return None
        x0, y0, x1, y1 = self.box
        return round(x0 * width), round(y0 * height), round(x1 * width), round(y1 * height)

    def point_pixels(self, width: int, height: int) -> tuple[int, int] | None:
        """The point in pixels of a ``width`` x ``height`` image."""
        if self.point is None:
            return None
        return round(self.point[0] * width), round(self.point[1] * height)


__all__ = ["Observation", "Where"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Observation:
    """One model output about one moment.

    ``name`` is the question ID it answers, ``kind`` its answer
    type, ``source`` the model that produced it (``span-03-v14``, ``sam3``, ...).
    ``where`` is in frame fractions. ``conf`` is model-specific and uncalibrated.
    """

    t: float
    name: str
    kind: str
    value: Any
    source: str
    conf: float | None = None
    where: Where | None = None
    probs: Mapping[str, float] = field(default_factory=lambda: dict[str, float]())
    fired: bool | None = None
    meta: Mapping[str, Any] = field(default_factory=lambda: dict[str, Any]())
