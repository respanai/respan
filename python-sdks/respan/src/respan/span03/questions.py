"""Question validation shared by the v2 client, signals and verifiers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias, cast

from .errors import SpanError


@dataclass(frozen=True, slots=True)
class Question:
    """An optional ID is assigned when the question joins a request."""

    text: str
    type: str | Mapping[str, Any] = "yes_no"
    id: str | None = None

    @staticmethod
    def yes_no(text: str, *, id: str | None = None) -> "Question":
        return Question(text, "yes_no", id)

    @staticmethod
    def count(text: str, *, id: str | None = None) -> "Question":
        return Question(text, "count", id)

    @staticmethod
    def moment(text: str, *, id: str | None = None) -> "Question":
        return Question(text, "moment", id)

    @staticmethod
    def choice(text: str, options: Sequence[str], *, id: str | None = None) -> "Question":
        if isinstance(options, str | bytes):
            raise SpanError("choice requires a sequence of labels", code="invalid_config")
        return Question(text, {"choice": tuple(options)}, id)

    @staticmethod
    def points(text: str, *, heatmap: bool = False, id: str | None = None) -> "Question":
        return Question(text, {"points": {"heatmap": heatmap}}, id)

    @staticmethod
    def boxes(text: str, *, heatmap: bool = False, id: str | None = None) -> "Question":
        return Question(text, {"boxes": {"heatmap": heatmap}}, id)


QuestionInput: TypeAlias = str | Question | Mapping[str, Any]
Questions: TypeAlias = QuestionInput | Sequence[QuestionInput]


def expand_questions(questions: object) -> list[Mapping[str, Any]]:
    """Reserve explicit IDs before numbering shorthand. Raw wire mappings stay strict."""
    if isinstance(questions, str | Question | Mapping):
        questions = [cast(QuestionInput, questions)]
    if not isinstance(questions, Sequence) or isinstance(questions, bytes):
        raise SpanError(
            "expected a question or a sequence of questions", code="invalid_config"
        )

    items = [Question(q) if isinstance(q, str) else q for q in cast(Sequence[object], questions)]
    reserved: set[str] = set()
    for q in items:
        if not isinstance(q, Question | Mapping):
            raise SpanError("invalid question", code="invalid_config")
        qid = q.id if isinstance(q, Question) else cast(Mapping[str, Any], q).get("id")
        if isinstance(qid, str):
            reserved.add(qid.strip())

    result: list[Mapping[str, Any]] = []
    index = 1
    for q in items:
        if isinstance(q, Question):
            qid = q.id
            if qid is None:
                while f"q{index}" in reserved:
                    index += 1
                qid = f"q{index}"
                index += 1
            result.append({"id": qid, "text": q.text, "type": q.type})
        else:
            result.append(cast(Mapping[str, Any], q))
    return result


def question_kind(question: Mapping[str, Any]) -> str:
    qid = question.get("id")
    text = question.get("text")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError("question id must not be empty")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"question {qid!r} text must not be empty")
    raw = question.get("type")
    if isinstance(raw, str) and raw in ("yes_no", "moment", "count"):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"unsupported question type {raw!r} for question {qid!r}")
    spec = cast(Mapping[str, Any], raw)
    if len(spec) != 1:
        raise ValueError(f"question {qid!r} needs exactly one type")
    kind, options = next(iter(spec.items()))
    if kind in ("points", "boxes"):
        if not isinstance(options, Mapping) or not isinstance(
            cast(Mapping[str, Any], options).get("heatmap"), bool
        ):
            raise ValueError(f"{kind} question {qid!r} requires a boolean heatmap flag")
        return kind
    if kind == "choice":
        if not isinstance(options, Sequence) or isinstance(options, str | bytes):
            raise ValueError(f"choice question {qid!r} requires a list of options")
        choices = cast(Sequence[Any], options)
        if (
            not 2 <= len(choices) <= 32
            or not all(isinstance(o, str) and o.strip() for o in choices)
            or len(set(choices)) != len(choices)
        ):
            raise ValueError(f"choice question {qid!r} requires 2..=32 unique non-empty options")
        return kind
    raise ValueError(f"unsupported question type {raw!r} for question {qid!r}")


def snapshot_question(question: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Detach validated options from the caller's mutable question."""
    owned = dict(question)
    kind = question_kind(owned)
    owned["id"] = owned["id"].strip()
    owned["text"] = owned["text"].strip()
    if kind == "choice":
        owned["type"] = {kind: list(owned["type"][kind])}
    elif kind in ("points", "boxes"):
        owned["type"] = {kind: dict(owned["type"][kind])}
    return kind, owned
