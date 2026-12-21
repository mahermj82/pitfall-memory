"""Build a PitfallMemory from environment variables.

Used by the LiteLLM hook and the HTTP API so both can be configured
without writing Python.

    PITFALL_DATABASE_URL     postgresql://... (no value: in-memory store, single process only)
    PITFALL_TABLE            table name (default: pitfall_answers)
    PITFALL_EMBEDDER         litellm (default) | sentence-transformers | hashing
    PITFALL_EMBEDDING_MODEL  model name for the embedder, e.g. ollama/bge-m3
    PITFALL_EMBEDDING_API_BASE / PITFALL_EMBEDDING_API_KEY  for the litellm embedder,
                             e.g. http://ollama:11434 for a local Ollama
    PITFALL_EMBEDDING_DIM    vector size; detected with one call if not set
    + every setting of config.Settings, e.g. PITFALL_MAX_DISTANCE, PITFALL_TTL_DAYS
"""

from __future__ import annotations

import logging
import os

from .config import Settings
from .core import PitfallMemory
from .embeddings import Embedder, HashingEmbedder, LiteLLMEmbedder, SentenceTransformerEmbedder
from .stores import InMemoryStore

log = logging.getLogger("pitfall_memory")


def embedder_from_env() -> Embedder:
    kind = os.environ.get("PITFALL_EMBEDDER", "litellm").lower()
    model = os.environ.get("PITFALL_EMBEDDING_MODEL")
    if kind == "litellm":
        kwargs = {}
        if os.environ.get("PITFALL_EMBEDDING_API_BASE"):
            kwargs["api_base"] = os.environ["PITFALL_EMBEDDING_API_BASE"]
        if os.environ.get("PITFALL_EMBEDDING_API_KEY"):
            kwargs["api_key"] = os.environ["PITFALL_EMBEDDING_API_KEY"]
        return LiteLLMEmbedder(model or "text-embedding-3-small", **kwargs)
    if kind in ("sentence-transformers", "sentence_transformers", "local"):
        return SentenceTransformerEmbedder(model or "intfloat/multilingual-e5-small")
    if kind == "hashing":
        return HashingEmbedder(int(os.environ.get("PITFALL_EMBEDDING_DIM", "256")))
    raise ValueError(f"unknown PITFALL_EMBEDDER: {kind}")


async def memory_from_env() -> PitfallMemory:
    """Create the memory and run setup()."""
    embedder = embedder_from_env()
    dsn = os.environ.get("PITFALL_DATABASE_URL")
    if dsn:
        from .stores.pgvector import PgVectorStore

        dim = os.environ.get("PITFALL_EMBEDDING_DIM")
        dimensions = int(dim) if dim else len(await embedder.embed("dimension probe"))
        store = PgVectorStore(dsn, dimensions, os.environ.get("PITFALL_TABLE", "pitfall_answers"))
    else:
        log.warning(
            "PITFALL_DATABASE_URL is not set: using an in-memory store. "
            "It is lost on restart and not shared between processes."
        )
        store = InMemoryStore()
    memory = PitfallMemory(store, embedder, Settings.from_env())
    await memory.setup()
    return memory
