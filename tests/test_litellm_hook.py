from types import SimpleNamespace

import litellm
import pytest

from pitfall_memory import HashingEmbedder, InMemoryStore, PitfallMemory, Settings
from pitfall_memory.litellm_hook import PitfallMemoryHandler

KEY_A = SimpleNamespace(team_id="a", user_id="u1", token="tok")
KEY_B = SimpleNamespace(team_id="b", user_id="u2", token="tok2")


def request(question):
    return {
        "model": "gpt-x",
        "messages": [
            {"role": "system", "content": "You are a bank assistant."},
            {"role": "user", "content": question},
        ],
    }


def response(text, rid):
    r = litellm.ModelResponse(id=rid)
    r.choices[0].message.content = text
    return r


@pytest.fixture
def handler():
    memory = PitfallMemory(InMemoryStore(), HashingEmbedder(), Settings())
    return PitfallMemoryHandler(memory=memory)


async def ask(handler, key, question, answer, rid):
    data = await handler.async_pre_call_hook(key, None, request(question), "completion")
    if "mock_response" in data:
        return data, None
    await handler.async_post_call_success_hook(data, key, response(answer, rid))
    return data, rid


async def test_full_loop(handler):
    memory = await handler.get_memory()

    data, rid = await ask(handler, KEY_A, "Quel est le plafond de ma carte ?", "10 000 € par jour.", "chatcmpl-1")
    assert data["messages"][0]["content"] == "You are a bank assistant."  # nothing to warn about
    await memory.vote(rid, positive=False, reason="information fausse")

    data, _ = await ask(handler, KEY_A, "Quel est le plafond de ma carte ?", "Ça dépend de votre contrat.", "chatcmpl-2")
    system = data["messages"][0]["content"]
    assert system.startswith("You are a bank assistant.")
    assert "information fausse" in system          # the reason is given
    assert "10 000 € par jour." not in system      # the rejected text is not (hint mode)

    stored = await memory.store.get("chatcmpl-2")
    assert stored.warned_by == ["chatcmpl-1"]


async def test_other_team_gets_no_warning(handler):
    memory = await handler.get_memory()
    _, rid = await ask(handler, KEY_A, "plafond carte", "mauvais", "chatcmpl-1")
    await memory.vote(rid, positive=False)
    data, _ = await ask(handler, KEY_B, "plafond carte", "x", "chatcmpl-2")
    assert data["messages"][0]["content"] == "You are a bank assistant."


async def test_escalation_returns_a_message(handler):
    memory = await handler.get_memory()
    for i in range(3):
        _, rid = await ask(handler, KEY_A, "plafond carte", f"mauvais {i}", f"chatcmpl-{i}")
        await memory.vote(rid, positive=False)
    result = await handler.async_pre_call_hook(KEY_A, None, request("plafond carte"), "completion")
    assert result["mock_response"] == memory.settings.escalation_message
    assert "pitfall_memory_call" not in result.get("metadata", {})  # not recorded


async def test_memory_failure_lets_the_request_through():
    async def broken_factory():
        raise RuntimeError("database down")

    h = PitfallMemoryHandler(memory_factory=broken_factory)
    data = request("plafond carte")
    assert await h.async_pre_call_hook(KEY_A, None, data, "completion") is data


async def test_non_chat_calls_are_ignored(handler):
    data = {"input": ["x"]}
    assert await handler.async_pre_call_hook(KEY_A, None, data, "embedding") is data


# --- the three levels after the LLM call ---------------------------------------------

def make_handler(**settings):
    return PitfallMemoryHandler(memory=PitfallMemory(InMemoryStore(), HashingEmbedder(), Settings(**settings)))


async def reject_once(handler, question="plafond carte", answer="10 000 euros par jour"):
    memory = await handler.get_memory()
    _, rid = await ask(handler, KEY_A, question, answer, "chatcmpl-bad")
    await memory.vote(rid, positive=False, reason="information fausse")


async def test_new_answer_after_warning_gets_the_notice():
    h = make_handler()
    await reject_once(h)
    data = await h.async_pre_call_hook(KEY_A, None, request("plafond carte"), "completion")
    resp = await h.async_post_call_success_hook(data, KEY_A, response("Je ne suis pas sûr, vérifiez votre contrat.", "chatcmpl-new"))
    memory = await h.get_memory()
    assert resp.choices[0].message.content.startswith(memory.settings.uncertain_notice)
    stored = await memory.store.get("chatcmpl-new")
    assert stored.answer == "Je ne suis pas sûr, vérifiez votre contrat."  # recorded without the notice
    assert stored.warned_by == ["chatcmpl-bad"]


async def test_repeated_wrong_answer_is_blocked():
    h = make_handler()
    await reject_once(h)
    data = await h.async_pre_call_hook(KEY_A, None, request("plafond carte"), "completion")
    resp = await h.async_post_call_success_hook(data, KEY_A, response("Environ 10 000 euros par jour", "chatcmpl-repeat"))
    memory = await h.get_memory()
    assert resp.choices[0].message.content == memory.settings.escalation_message
    assert await memory.store.get("chatcmpl-repeat") is None  # not served, not recorded


async def test_flag_policy_serves_the_repeat_with_the_notice():
    h = make_handler(repeat_policy="flag")
    await reject_once(h)
    data = await h.async_pre_call_hook(KEY_A, None, request("plafond carte"), "completion")
    resp = await h.async_post_call_success_hook(data, KEY_A, response("Environ 10 000 euros par jour", "chatcmpl-repeat"))
    memory = await h.get_memory()
    content = resp.choices[0].message.content
    assert content.startswith(memory.settings.uncertain_notice)
    assert content.endswith("Environ 10 000 euros par jour")
    assert await memory.store.get("chatcmpl-repeat") is not None


async def test_no_warning_no_notice_and_cache_untouched():
    h = make_handler()
    data = await h.async_pre_call_hook(KEY_A, None, request("plafond carte"), "completion")
    assert "cache" not in data
    resp = await h.async_post_call_success_hook(data, KEY_A, response("10 000 euros par jour", "chatcmpl-1"))
    assert resp.choices[0].message.content == "10 000 euros par jour"


async def test_warning_skips_the_cache():
    h = make_handler()
    await reject_once(h)
    req = request("plafond carte")
    req["cache"] = {"ttl": 60}
    data = await h.async_pre_call_hook(KEY_A, None, req, "completion")
    assert data["cache"] == {"ttl": 60, "no-cache": True}


async def test_empty_notice_disables_it():
    h = make_handler(uncertain_notice="")
    await reject_once(h)
    data = await h.async_pre_call_hook(KEY_A, None, request("plafond carte"), "completion")
    resp = await h.async_post_call_success_hook(data, KEY_A, response("Je ne sais pas.", "chatcmpl-new"))
    assert resp.choices[0].message.content == "Je ne sais pas."


# --- second attempt before blocking -------------------------------------------------

class FakeLLM:
    """Records the calls of the second attempt and answers with the given texts."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    async def __call__(self, model, messages, **params):
        self.calls.append({"model": model, "messages": messages, **params})
        if isinstance(self.answers[0], Exception):
            raise self.answers.pop(0)
        return response(self.answers.pop(0), "chatcmpl-retry")


def handler_with(fake, **settings):
    memory = PitfallMemory(InMemoryStore(), HashingEmbedder(), Settings(**settings))
    return PitfallMemoryHandler(memory=memory, complete=fake)


async def warned_repeat(h):
    """Reject an answer, then get the same answer again: returns the post-call response."""
    await reject_once(h)
    data = await h.async_pre_call_hook(KEY_A, None, request("plafond carte"), "completion")
    return await h.async_post_call_success_hook(data, KEY_A, response("Environ 10 000 euros par jour", "chatcmpl-repeat"))


async def test_second_attempt_rescues_a_blocked_answer():
    fake = FakeLLM("Je ne suis pas sûr : vérifiez votre contrat ou votre espace client.")
    h = handler_with(fake)
    resp = await warned_repeat(h)
    memory = await h.get_memory()
    content = resp.choices[0].message.content
    assert content.startswith(memory.settings.uncertain_notice)
    assert content.endswith("vérifiez votre contrat ou votre espace client.")
    # recorded under the id the client got, with the new text and its warnings
    stored = await memory.store.get("chatcmpl-repeat")
    assert stored.answer.startswith("Je ne suis pas sûr")
    assert stored.warned_by == ["chatcmpl-bad"]
    # the second attempt: same model, more variety, extra instruction, never the rejected text
    call = fake.calls[0]
    assert call["model"] == "gpt-x" and call["temperature"] == 1.0
    prompt = " ".join(m["content"] for m in call["messages"])
    assert memory.settings.retry_note in prompt
    assert "10 000 euros par jour" not in prompt


async def test_second_attempt_that_repeats_again_is_blocked():
    fake = FakeLLM("Environ 10 000 euros par jour")
    h = handler_with(fake)
    resp = await warned_repeat(h)
    memory = await h.get_memory()
    assert resp.choices[0].message.content == memory.settings.escalation_message
    assert await memory.store.get("chatcmpl-repeat") is None


async def test_second_attempt_can_use_another_model():
    fake = FakeLLM("Je ne sais pas, consultez votre contrat.")
    h = handler_with(fake, retry_model="llm-frontier", retry_temperature=0.7)
    await warned_repeat(h)
    assert fake.calls[0]["model"] == "llm-frontier"
    assert fake.calls[0]["temperature"] == 0.7


async def test_no_second_attempt_when_disabled():
    fake = FakeLLM("autre réponse")
    h = handler_with(fake, retry_attempts=0)
    resp = await warned_repeat(h)
    memory = await h.get_memory()
    assert resp.choices[0].message.content == memory.settings.escalation_message
    assert fake.calls == []


async def test_second_attempt_failure_falls_back_to_blocking():
    fake = FakeLLM(RuntimeError("model down"))
    h = handler_with(fake)
    resp = await warned_repeat(h)
    memory = await h.get_memory()
    assert resp.choices[0].message.content == memory.settings.escalation_message


async def test_no_second_attempt_in_flag_mode():
    fake = FakeLLM("autre réponse")
    h = handler_with(fake, repeat_policy="flag")
    await warned_repeat(h)
    assert fake.calls == []


async def test_second_attempt_without_temperature_when_empty():
    fake = FakeLLM("Je ne sais pas, consultez votre contrat.")
    h = handler_with(fake, retry_temperature=None)
    await warned_repeat(h)
    assert "temperature" not in fake.calls[0]


async def test_second_attempt_retries_without_temperature_if_refused():
    fake = FakeLLM(RuntimeError("temperature is deprecated for this model"), "Je ne sais pas, consultez votre contrat.")
    h = handler_with(fake)
    resp = await warned_repeat(h)
    assert fake.calls[0]["temperature"] == 1.0
    assert "temperature" not in fake.calls[1]
    assert resp.choices[0].message.content.endswith("consultez votre contrat.")


def test_empty_retry_temperature_from_env(monkeypatch):
    monkeypatch.setenv("PITFALL_RETRY_TEMPERATURE", "")
    assert Settings.from_env().retry_temperature is None
    monkeypatch.setenv("PITFALL_RETRY_TEMPERATURE", "0.8")
    assert Settings.from_env().retry_temperature == 0.8
