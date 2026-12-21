"""In-process store. Lost on restart and not shared between processes:
use it for tests, notebooks and single-process demos."""

from __future__ import annotations

import copy
import math
from collections import Counter, defaultdict
from datetime import datetime

from ..models import REJECTED, AnswerRecord
from .base import Store


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - dot / (na * nb)


class InMemoryStore(Store):
    def __init__(self) -> None:
        self._records: dict[str, AnswerRecord] = {}

    async def add(self, record: AnswerRecord) -> None:
        if record.id in self._records:
            raise ValueError(f"answer {record.id!r} already exists")
        self._records[record.id] = copy.deepcopy(record)

    async def get(self, answer_id: str) -> AnswerRecord | None:
        record = self._records.get(answer_id)
        return copy.deepcopy(record) if record else None

    async def update(self, record: AnswerRecord) -> None:
        if record.id not in self._records:
            raise KeyError(record.id)
        self._records[record.id] = copy.deepcopy(record)

    async def find_rejections(self, embedding, scope, max_distance, now, limit):
        found = []
        for r in self._records.values():
            if r.scope != scope or not r.is_active_rejection(now):
                continue
            distance = cosine_distance(embedding, r.embedding)
            if distance <= max_distance:
                found.append((copy.deepcopy(r), distance))
        found.sort(key=lambda pair: pair[1])
        return found[:limit]

    async def stats(self, scope: str | None, since: datetime, now: datetime) -> dict:
        records = [
            r for r in self._records.values()
            if r.created_at >= since and (scope is None or r.scope == scope)
        ]
        per_day: dict[str, dict[str, int]] = defaultdict(lambda: {"answers": 0, "rejections": 0})
        reasons: Counter[str] = Counter()
        for r in records:
            day = r.created_at.date().isoformat()
            per_day[day]["answers"] += 1
            if r.status == REJECTED:
                per_day[day]["rejections"] += 1
                reasons[r.reason or "unspecified"] += 1
        answers = len(records)
        rejections = sum(1 for r in records if r.status == REJECTED)
        active = sum(
            1 for r in self._records.values()
            if (scope is None or r.scope == scope) and r.is_active_rejection(now)
        )
        return {
            "answers": answers,
            "rejections": rejections,
            "rejection_rate": rejections / answers if answers else 0.0,
            "active_rejections": active,
            "by_reason": dict(reasons),
            "by_day": [{"day": d, **v} for d, v in sorted(per_day.items())],
        }
