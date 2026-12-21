"""HTTP API: votes, plus check/record for applications that do not use LiteLLM."""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from typing import Awaitable, Callable

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .core import PitfallMemory


class CheckIn(BaseModel):
    question: str = Field(min_length=1)
    scope: str = "global"


class CheckOut(BaseModel):
    warning: str | None
    warned_by: list[str]
    escalate: bool


class RecordIn(BaseModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    scope: str = "global"
    answer_id: str | None = None
    warned_by: list[str] = []


class RecordOut(BaseModel):
    answer_id: str


class VoteIn(BaseModel):
    answer_id: str
    positive: bool
    reason: str | None = Field(default=None, max_length=200)


class VoteOut(BaseModel):
    answer_id: str
    status: str
    positive_votes: int
    negative_votes: int


def create_app(
    memory: PitfallMemory | None = None,
    memory_factory: Callable[[], Awaitable[PitfallMemory]] | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """Give either a ready memory, or a factory called at startup.

    With api_key set, every call must send it in the X-API-Key header.
    """
    state: dict = {"memory": memory}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        created = False
        if state["memory"] is None:
            if memory_factory is None:
                raise RuntimeError("create_app needs a memory or a memory_factory")
            state["memory"] = await memory_factory()
            created = True
        yield
        if created:
            await state["memory"].close()

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if api_key and not (x_api_key and hmac.compare_digest(x_api_key, api_key)):
            raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

    app = FastAPI(title="pitfall-memory", version=__version__, lifespan=lifespan)
    secured = [Depends(require_key)]

    def mem() -> PitfallMemory:
        return state["memory"]

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/check", response_model=CheckOut, dependencies=secured)
    async def check(body: CheckIn):
        result = await mem().check(body.question, body.scope)
        return CheckOut(warning=result.warning, warned_by=result.warned_ids, escalate=result.escalate)

    @app.post("/record", response_model=RecordOut, dependencies=secured)
    async def record(body: RecordIn):
        try:
            answer_id = await mem().record(
                body.question, body.answer, body.scope, body.answer_id, body.warned_by
            )
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        return RecordOut(answer_id=answer_id)

    @app.post("/vote", response_model=VoteOut, dependencies=secured)
    async def vote(body: VoteIn):
        try:
            record = await mem().vote(body.answer_id, body.positive, body.reason)
        except KeyError:
            raise HTTPException(status_code=404, detail="unknown answer_id")
        return VoteOut(
            answer_id=record.id,
            status=record.status,
            positive_votes=record.positive_votes,
            negative_votes=record.negative_votes,
        )

    @app.get("/stats", dependencies=secured)
    async def stats(scope: str | None = None, days: int = 30):
        return await mem().stats(scope, days)

    return app
