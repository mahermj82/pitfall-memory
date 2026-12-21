from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from ..models import AnswerRecord


class Store(ABC):
    """Where answers and rejections are kept."""

    async def setup(self) -> None:
        """Create tables, open connections. Called once before use."""

    async def close(self) -> None:
        """Release connections."""

    @abstractmethod
    async def add(self, record: AnswerRecord) -> None: ...

    @abstractmethod
    async def get(self, answer_id: str) -> AnswerRecord | None: ...

    @abstractmethod
    async def update(self, record: AnswerRecord) -> None:
        """Save status, reason, votes and expiry of an existing record."""

    @abstractmethod
    async def find_rejections(
        self,
        embedding: list[float],
        scope: str,
        max_distance: float,
        now: datetime,
        limit: int,
    ) -> list[tuple[AnswerRecord, float]]:
        """Active rejections in this scope, closest first, with their distance."""

    @abstractmethod
    async def stats(self, scope: str | None, since: datetime, now: datetime) -> dict:
        """Counts for a dashboard: answers, rejections, reasons, per day."""
