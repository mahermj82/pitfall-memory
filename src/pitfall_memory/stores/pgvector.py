"""Postgres + pgvector store: shared between processes and kept across restarts."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from ..models import REJECTED, AnswerRecord
from .base import Store

_TABLE_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,50}$")


def _to_list(vector: Any) -> list[float]:
    if hasattr(vector, "to_list"):
        return [float(x) for x in vector.to_list()]
    return [float(x) for x in vector]


class PgVectorStore(Store):
    """
    dsn: a Postgres URL, e.g. postgresql://user:pass@host:5432/db
    dimensions: size of the vectors your embedding model returns.
    """

    def __init__(self, dsn: str, dimensions: int, table: str = "pitfall_answers"):
        if not _TABLE_NAME.match(table):
            raise ValueError("table must be a plain lowercase identifier")
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dsn = dsn
        self.dimensions = dimensions
        self.table = table
        self._pool = None

    async def setup(self) -> None:
        import asyncpg
        from pgvector.asyncpg import register_vector

        t, dim = self.table, self.dimensions
        conn = await asyncpg.connect(self.dsn)
        try:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {t} (
                    id              text PRIMARY KEY,
                    question        text NOT NULL,
                    answer          text NOT NULL,
                    embedding       vector({dim}) NOT NULL,
                    scope           text NOT NULL DEFAULT 'global',
                    status          text NOT NULL DEFAULT 'served',
                    reason          text,
                    warned_by       text[] NOT NULL DEFAULT '{{}}',
                    positive_votes  integer NOT NULL DEFAULT 0,
                    negative_votes  integer NOT NULL DEFAULT 0,
                    created_at      timestamptz NOT NULL,
                    expires_at      timestamptz
                )""")
            # Only rejected answers are ever searched, and they are a small
            # share of all answers, so the vector index covers them alone.
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS {t}_rejected_hnsw
                ON {t} USING hnsw (embedding vector_cosine_ops)
                WHERE status = 'rejected'""")
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS {t}_created_idx ON {t} (created_at)""")
        finally:
            await conn.close()
        self._pool = await asyncpg.create_pool(self.dsn, init=register_vector)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    def _row(self, row) -> AnswerRecord:
        return AnswerRecord(
            id=row["id"],
            question=row["question"],
            answer=row["answer"],
            embedding=_to_list(row["embedding"]),
            created_at=row["created_at"],
            scope=row["scope"],
            status=row["status"],
            reason=row["reason"],
            warned_by=list(row["warned_by"] or []),
            positive_votes=row["positive_votes"],
            negative_votes=row["negative_votes"],
            expires_at=row["expires_at"],
        )

    def _check_dimensions(self, embedding: list[float]) -> None:
        if len(embedding) != self.dimensions:
            raise ValueError(
                f"embedding has {len(embedding)} dimensions, the table expects {self.dimensions}"
            )

    async def add(self, record: AnswerRecord) -> None:
        import asyncpg

        self._check_dimensions(record.embedding)
        try:
            await self._insert(record)
        except asyncpg.UniqueViolationError:
            raise ValueError(f"answer {record.id!r} already exists") from None

    async def _insert(self, record: AnswerRecord) -> None:
        await self._pool.execute(
            f"""INSERT INTO {self.table}
                (id, question, answer, embedding, scope, status, reason, warned_by,
                 positive_votes, negative_votes, created_at, expires_at)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)""",
            record.id, record.question, record.answer, record.embedding, record.scope,
            record.status, record.reason, record.warned_by, record.positive_votes,
            record.negative_votes, record.created_at, record.expires_at,
        )

    async def get(self, answer_id: str) -> AnswerRecord | None:
        row = await self._pool.fetchrow(f"SELECT * FROM {self.table} WHERE id = $1", answer_id)
        return self._row(row) if row else None

    async def update(self, record: AnswerRecord) -> None:
        result = await self._pool.execute(
            f"""UPDATE {self.table}
                SET status = $2, reason = $3, positive_votes = $4,
                    negative_votes = $5, expires_at = $6
                WHERE id = $1""",
            record.id, record.status, record.reason, record.positive_votes,
            record.negative_votes, record.expires_at,
        )
        if result.endswith(" 0"):
            raise KeyError(record.id)

    async def find_rejections(self, embedding, scope, max_distance, now, limit):
        self._check_dimensions(embedding)
        rows = await self._pool.fetch(
            f"""SELECT *, embedding <=> $1 AS distance FROM {self.table}
                WHERE status = 'rejected' AND scope = $2 AND expires_at > $3
                ORDER BY embedding <=> $1
                LIMIT $4""",
            embedding, scope, now, limit,
        )
        return [
            (self._row(r), float(r["distance"]))
            for r in rows
            if float(r["distance"]) <= max_distance
        ]

    async def stats(self, scope: str | None, since: datetime, now: datetime) -> dict:
        t = self.table
        scope_sql = "AND scope = $2" if scope is not None else ""
        args: list[Any] = [since] + ([scope] if scope is not None else [])
        days = await self._pool.fetch(
            f"""SELECT to_char(date_trunc('day', created_at AT TIME ZONE 'UTC'), 'YYYY-MM-DD') AS day,
                       count(*) AS answers,
                       count(*) FILTER (WHERE status = '{REJECTED}') AS rejections
                FROM {t} WHERE created_at >= $1 {scope_sql}
                GROUP BY 1 ORDER BY 1""",
            *args,
        )
        reasons = await self._pool.fetch(
            f"""SELECT coalesce(reason, 'unspecified') AS reason, count(*) AS n
                FROM {t} WHERE status = '{REJECTED}' AND created_at >= $1 {scope_sql}
                GROUP BY 1""",
            *args,
        )
        active_scope_sql = "AND scope = $2" if scope is not None else ""
        active = await self._pool.fetchval(
            f"""SELECT count(*) FROM {t}
                WHERE status = '{REJECTED}' AND expires_at > $1 {active_scope_sql}""",
            now, *([scope] if scope is not None else []),
        )
        answers = sum(r["answers"] for r in days)
        rejections = sum(r["rejections"] for r in days)
        return {
            "answers": answers,
            "rejections": rejections,
            "rejection_rate": rejections / answers if answers else 0.0,
            "active_rejections": active,
            "by_reason": {r["reason"]: r["n"] for r in reasons},
            "by_day": [
                {"day": r["day"], "answers": r["answers"], "rejections": r["rejections"]}
                for r in days
            ],
        }
