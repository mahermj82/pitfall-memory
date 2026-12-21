from .base import Store
from .memory import InMemoryStore

__all__ = ["Store", "InMemoryStore", "PgVectorStore"]


def __getattr__(name):
    # Imported lazily so the core works without asyncpg installed.
    if name == "PgVectorStore":
        from .pgvector import PgVectorStore

        return PgVectorStore
    raise AttributeError(name)
