"""pitfall-memory: turns users' thumbs-down into rules enforced by your LLM gateway.

A rejected answer is never served again for the same question, however it is
rephrased: the answer is checked after the call, and replaced or flagged.
"""

from .config import Settings
from .core import PitfallMemory
from .embeddings import Embedder, HashingEmbedder, LiteLLMEmbedder, SentenceTransformerEmbedder
from .models import AnswerRecord, CheckResult
from .prompt import extract_question, inject_warning
from .stores import InMemoryStore, Store

__version__ = "0.4.0"

__all__ = [
    "PitfallMemory",
    "Settings",
    "AnswerRecord",
    "CheckResult",
    "Store",
    "InMemoryStore",
    "Embedder",
    "LiteLLMEmbedder",
    "SentenceTransformerEmbedder",
    "HashingEmbedder",
    "extract_question",
    "inject_warning",
]
