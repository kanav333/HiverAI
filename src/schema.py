"""Shared data structures for the email dataset, generator, and evaluator."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class EmailExample:
    id: str
    category: str
    incoming_subject: str
    incoming_body: str
    reply_body: str
    agent_persona: str
    tags: list[str] = field(default_factory=list)
    customer_context: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EmailExample":
        return cls(
            id=d["id"],
            category=d["category"],
            incoming_subject=d["incoming_subject"],
            incoming_body=d["incoming_body"],
            reply_body=d["reply_body"],
            agent_persona=d.get("agent_persona", "formal"),
            tags=d.get("tags", []),
            customer_context=d.get("customer_context"),
        )

    def full_incoming_text(self) -> str:
        return f"{self.incoming_subject}\n\n{self.incoming_body}"


@dataclass
class GeneratedReply:
    example_id: str
    generated_body: str
    retrieved_example_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DimensionScore:
    name: str
    score: int  # 1-5
    rationale: str


@dataclass
class EvalResult:
    example_id: str
    generated_body: str
    reference_body: str
    dimension_scores: list[DimensionScore]
    overall_score: float  # 0-100, weighted
    groundedness_flags: list[str]
    rouge_l: float
    tfidf_cosine: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d
