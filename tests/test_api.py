from fastapi.testclient import TestClient

from pitfall_memory import HashingEmbedder, InMemoryStore, PitfallMemory
from pitfall_memory.api import create_app


def client(api_key=None):
    memory = PitfallMemory(InMemoryStore(), HashingEmbedder())
    return TestClient(create_app(memory=memory, api_key=api_key))


def test_record_vote_check():
    with client() as c:
        r = c.post("/record", json={"question": "plafond carte", "answer": "faux"})
        answer_id = r.json()["answer_id"]
        r = c.post("/vote", json={"answer_id": answer_id, "positive": False, "reason": "information fausse"})
        assert r.json()["status"] == "rejected"
        r = c.post("/check", json={"question": "plafond carte"})
        body = r.json()
        assert body["warned_by"] == [answer_id]
        assert "information fausse" in body["warning"]
        assert c.get("/stats").json()["rejections"] == 1


def test_vote_on_unknown_answer():
    with client() as c:
        assert c.post("/vote", json={"answer_id": "nope", "positive": True}).status_code == 404


def test_duplicate_answer_id():
    with client() as c:
        body = {"question": "q", "answer": "a", "answer_id": "same"}
        assert c.post("/record", json=body).status_code == 200
        assert c.post("/record", json=body).status_code == 409


def test_api_key():
    with client(api_key="secret") as c:
        assert c.get("/health").status_code == 200
        assert c.post("/check", json={"question": "q"}).status_code == 401
        assert c.post("/check", json={"question": "q"}, headers={"X-API-Key": "bad"}).status_code == 401
        assert c.post("/check", json={"question": "q"}, headers={"X-API-Key": "secret"}).status_code == 200
