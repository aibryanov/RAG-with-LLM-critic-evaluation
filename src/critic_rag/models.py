"""Data boundaries: gold annotations never enter a model request."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional, Protocol


@dataclass(frozen=True)
class Fragment:
    title: str
    sentences: tuple[str, ...]
    # Original sentence positions, including when a paragraph was shortened.
    sentence_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("Fragment title must be a nonempty string")
        if not self.sentences or len(self.sentences) != len(self.sentence_ids):
            raise ValueError("Sentences and original sentence_ids must be nonempty and aligned")
        if any(not isinstance(s, str) or not s.strip() for s in self.sentences):
            raise ValueError("Every selected sentence must contain text")
        if any(type(i) is not int or i < 0 for i in self.sentence_ids):
            raise ValueError("Sentence IDs must be nonnegative integers")
        if len(set(self.sentence_ids)) != len(self.sentence_ids):
            raise ValueError("Duplicate sentence IDs within a fragment")


@dataclass(frozen=True)
class SupportingFact:
    title: str
    sentence_id: int

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("Supporting fact title must be nonempty")
        if type(self.sentence_id) is not int or self.sentence_id < 0:
            raise ValueError("Supporting fact sentence_id must be a nonnegative integer")


@dataclass(frozen=True)
class ModelInput:
    question: str
    fragments: tuple[Fragment, ...]


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    fragments: tuple[Fragment, ...]
    answer: str
    supporting_facts: tuple[SupportingFact, ...]

    def __post_init__(self) -> None:
        for name in ("id", "question", "answer"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Example {name} must be a nonempty string")
        if not self.fragments or not self.supporting_facts:
            raise ValueError("Context and supporting facts must be nonempty")

    @property
    def model_input(self) -> ModelInput:
        return ModelInput(self.question, self.fragments)


@dataclass(frozen=True)
class GenerationSettings:
    temperature: float = 0.0
    max_tokens: int = 256
    seed: int = 42


class TextModel(Protocol):
    """An adapter must send only this prompt and these settings to its model.

    Calls are independent: no chat history, hidden retries, or answer truncation.
    """

    def complete(self, prompt: str, settings: GenerationSettings) -> str:
        ...


@dataclass(frozen=True)
class JudgeResult:
    verdict: Literal["correct", "incorrect"]
    explanation: str


@dataclass(frozen=True)
class AnswerMetrics:
    em: float
    f1: float


@dataclass
class RunResult:
    id: str
    demonstration: bool
    status: Literal["ok", "error"] = "error"
    draft: Optional[str] = None
    judge_raw: Optional[str] = None
    verdict: Optional[str] = None
    explanation: Optional[str] = None
    answers: dict[str, Optional[str]] = field(
        default_factory=lambda: dict.fromkeys(("A", "B", "C"))
    )
    metrics: dict[str, AnswerMetrics] = field(default_factory=dict)
    calls: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(("draft", "judge", "B", "C"), 0)
    )
    # Exact requests, settings, and raw judge output make the comparison auditable.
    prompts: dict[str, str] = field(default_factory=dict)
    generation_settings: Optional[GenerationSettings] = None
    judge_settings: Optional[GenerationSettings] = None
    error: Optional[dict[str, str]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
