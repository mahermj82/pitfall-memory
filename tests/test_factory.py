from pitfall_memory.embeddings import HashingEmbedder, LiteLLMEmbedder
from pitfall_memory.factory import embedder_from_env, memory_from_env
from pitfall_memory.stores import InMemoryStore


def test_litellm_embedder_with_local_ollama(monkeypatch):
    monkeypatch.setenv("PITFALL_EMBEDDER", "litellm")
    monkeypatch.setenv("PITFALL_EMBEDDING_MODEL", "ollama/bge-m3")
    monkeypatch.setenv("PITFALL_EMBEDDING_API_BASE", "http://ollama.ia-serving.svc.cluster.local:11434")
    e = embedder_from_env()
    assert isinstance(e, LiteLLMEmbedder)
    assert e.model == "ollama/bge-m3"
    assert e.kwargs == {"api_base": "http://ollama.ia-serving.svc.cluster.local:11434"}


async def test_memory_from_env_without_database(monkeypatch):
    monkeypatch.delenv("PITFALL_DATABASE_URL", raising=False)
    monkeypatch.setenv("PITFALL_EMBEDDER", "hashing")
    monkeypatch.setenv("PITFALL_TTL_DAYS", "7")
    memory = await memory_from_env()
    assert isinstance(memory.store, InMemoryStore)
    assert isinstance(memory.embedder, HashingEmbedder)
    assert memory.settings.ttl_days == 7.0
