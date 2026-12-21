import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from pitfall_memory import HashingEmbedder, InMemoryStore, PitfallMemory, Settings

# Set this to run every store test against a real Postgres with pgvector too:
#   PITFALL_TEST_DATABASE_URL=postgresql://postgres@localhost:5432/test pytest
PG_URL = os.environ.get("PITFALL_TEST_DATABASE_URL")


class Clock:
    def __init__(self):
        self.now = datetime(2027, 1, 4, 9, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def advance(self, **kwargs):
        self.now += timedelta(**kwargs)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture(params=["memory", "pgvector"])
async def store(request):
    if request.param == "memory":
        yield InMemoryStore()
        return
    if not PG_URL:
        pytest.skip("PITFALL_TEST_DATABASE_URL not set")
    from pitfall_memory.stores.pgvector import PgVectorStore

    table = "t_" + uuid.uuid4().hex[:12]
    s = PgVectorStore(PG_URL, dimensions=256, table=table)
    yield s
    if s._pool is not None:
        await s._pool.execute(f"DROP TABLE IF EXISTS {table}")
    await s.close()


@pytest.fixture
async def memory(store, clock):
    m = PitfallMemory(store, HashingEmbedder(256), Settings(), clock=clock)
    await m.setup()
    return m
