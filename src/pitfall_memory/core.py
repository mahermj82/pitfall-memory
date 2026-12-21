"""The error memory itself: check before the LLM call, record after, vote later."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable

from .config import Settings
from .embeddings import Embedder
from .models import REJECTED, SERVED, AnswerRecord, CheckResult
from .prompt import build_warning
from .stores.base import Store
from .stores.memory import cosine_distance


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class PitfallMemory:
    """
    1. check(question)  -> before calling the LLM: known bad answers to similar questions
    2. record(...)      -> after the LLM answered: keep the answer so users can vote on it
    3. vote(id, ...)    -> thumbs up / down from the user
    """

    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        settings: Settings | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ):
        self.store = store
        self.embedder = embedder
        self.settings = settings or Settings()
        self.clock = clock

    async def setup(self) -> None:
        await self.store.setup()

    async def close(self) -> None:
        await self.store.close()

    @property
    def _ttl(self) -> timedelta:
        return timedelta(days=self.settings.ttl_days)

    async def check(self, question: str, scope: str = "global") -> CheckResult:
        s = self.settings
        embedding = await self.embedder.embed(question)
        limit = max(s.max_warnings, s.escalate_after, 1)
        matches = await self.store.find_rejections(
            embedding, scope, s.max_distance, self.clock(), limit
        )
        rejections = [record for record, _ in matches]
        shown = rejections[: s.max_warnings] if s.max_warnings > 0 else []
        return CheckResult(
            question=question,
            scope=scope,
            embedding=embedding,
            rejections=shown,
            warning=build_warning(shown, s) if shown else None,
            escalate=s.escalate_after > 0 and len(rejections) >= s.escalate_after,
        )

    async def record(
        self,
        question: str,
        answer: str,
        scope: str = "global",
        answer_id: str | None = None,
        warned_by: Iterable[str] = (),
        embedding: list[float] | None = None,
    ) -> str:
        """Keep an answer the agent served. Returns its id (needed to vote)."""
        if embedding is None:
            embedding = await self.embedder.embed(question)
        record = AnswerRecord(
            id=answer_id or str(uuid.uuid4()),
            question=question,
            answer=answer,
            embedding=embedding,
            created_at=self.clock(),
            scope=scope,
            warned_by=list(warned_by),
        )
        await self.store.add(record)
        return record.id

    async def is_repeat(self, answer: str, rejections: list[AnswerRecord]) -> bool:
        """True when the answer is too close to one of the rejected answers.

        The prompt only asks the LLM not to repeat them; this checks that it
        actually did not.
        """
        if not rejections:
            return False
        answer_vector = await self.embedder.embed(answer)
        for rejected in rejections:
            rejected_vector = await self.embedder.embed(rejected.answer)
            distance = cosine_distance(answer_vector, rejected_vector)
            if distance <= self.settings.max_answer_distance:
                return True
        return False

    async def vote(self, answer_id: str, positive: bool, reason: str | None = None) -> AnswerRecord:
        """Apply a thumbs up or down. Raises KeyError if the answer is unknown.

        - Thumbs down: the answer becomes a rejection for ttl_days.
        - Thumbs up on an answer that was produced with warnings: those
          warnings were useful, so their rejections are kept longer.
        - An answer stays rejected while it has more downs than ups.
        """
        record = await self.store.get(answer_id)
        if record is None:
            raise KeyError(answer_id)
        now = self.clock()

        if positive:
            record.positive_votes += 1
            for rejected_id in record.warned_by:
                await self._confirm(rejected_id, now)
        else:
            record.negative_votes += 1
            if reason:
                record.reason = reason.strip()[:200]

        if record.negative_votes > record.positive_votes:
            if not positive or record.status != REJECTED:
                record.expires_at = now + self._ttl
            record.status = REJECTED
        else:
            record.status = SERVED
            record.expires_at = None

        await self.store.update(record)
        return record

    async def _confirm(self, rejected_id: str, now: datetime) -> None:
        rejected = await self.store.get(rejected_id)
        if rejected is None or not rejected.is_active_rejection(now):
            return
        new_expiry = now + self._ttl
        if rejected.expires_at is None or new_expiry > rejected.expires_at:
            rejected.expires_at = new_expiry
            await self.store.update(rejected)

    async def stats(self, scope: str | None = None, days: int = 30) -> dict:
        now = self.clock()
        return await self.store.stats(scope, now - timedelta(days=days), now)
