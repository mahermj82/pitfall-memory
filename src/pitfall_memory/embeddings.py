"""Turning a question into a vector.

Only the user's question is embedded, never the whole prompt: system
prompts, history and RAG context would make every question look alike.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import Any


class Embedder(ABC):
    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Return the embedding of one text."""


class LiteLLMEmbedder(Embedder):
    """Any embedding model LiteLLM can call (OpenAI, Azure, Mistral, Cohere, OCI...)."""

    def __init__(self, model: str = "text-embedding-3-small", **kwargs: Any):
        self.model = model
        self.kwargs = kwargs

    async def embed(self, text: str) -> list[float]:
        import litellm  # optional dependency

        response = await litellm.aembedding(model=self.model, input=[text], **self.kwargs)
        item = response.data[0]
        vector = item["embedding"] if isinstance(item, dict) else item.embedding
        return [float(x) for x in vector]


class SentenceTransformerEmbedder(Embedder):
    """A local model, no API call. The default is small and multilingual."""

    def __init__(self, model: str = "intfloat/multilingual-e5-small", prefix: str = "query: "):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._model = SentenceTransformer(model)
        self.prefix = prefix

    async def embed(self, text: str) -> list[float]:
        vector = await asyncio.to_thread(
            self._model.encode, self.prefix + text, normalize_embeddings=True
        )
        return [float(x) for x in vector]


class HashingEmbedder(Embedder):
    """Bag-of-words hashing. No model, no network: for tests and offline demos only.

    It only matches questions that share words, so it does not understand
    paraphrases. Use a real embedding model for anything else.
    """

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    async def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[index] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]
