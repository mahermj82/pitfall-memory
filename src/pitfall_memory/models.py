"""Data objects shared by the store, the core logic and the integrations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

SERVED = "served"
REJECTED = "rejected"


@dataclass
class AnswerRecord:
    """One answer served by the agent, and what users thought of it."""

    id: str
    question: str
    answer: str
    embedding: list[float]
    created_at: datetime
    scope: str = "global"
    status: str = SERVED
    reason: str | None = None
    # Ids of the rejected answers that were shown to the LLM as warnings
    # when this answer was produced.
    warned_by: list[str] = field(default_factory=list)
    positive_votes: int = 0
    negative_votes: int = 0
    # Only set while the answer is rejected: after this time the
    # rejection is ignored (the world may have changed).
    expires_at: datetime | None = None

    def is_active_rejection(self, now: datetime) -> bool:
        return (
            self.status == REJECTED
            and self.expires_at is not None
            and self.expires_at > now
        )


@dataclass
class CheckResult:
    """What the memory knows about a new question before the LLM is called."""

    question: str
    scope: str
    embedding: list[float]
    # Rejected answers to similar questions, closest first.
    rejections: list[AnswerRecord]
    # Text to add to the prompt, or None when there is nothing to warn about.
    warning: str | None
    # True when too many answers to this question were rejected:
    # hand over to a human instead of trying again.
    escalate: bool

    @property
    def warned_ids(self) -> list[str]:
        return [r.id for r in self.rejections]
