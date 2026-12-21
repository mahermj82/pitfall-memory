from types import SimpleNamespace

import litellm

from pitfall_memory import HashingEmbedder, InMemoryStore, PitfallMemory, Settings
from pitfall_memory.litellm_guardrail import PitfallMemoryGuardrail

KEY = SimpleNamespace(team_id="a", user_id="u1", token="tok")


def request(question, **extra):
    return {"model": "gpt-x", "messages": [{"role": "user", "content": question}], **extra}


def response(text, rid):
    r = litellm.ModelResponse(id=rid)
    r.choices[0].message.content = text
    return r


def guardrail(**kwargs):
    memory = PitfallMemory(InMemoryStore(), HashingEmbedder(), Settings())
    return PitfallMemoryGuardrail(
        memory=memory, guardrail_name="pitfall-memory",
        event_hook=["pre_call", "post_call"], **kwargs,
    )


async def test_full_loop_when_default_on():
    g = guardrail(default_on=True)
    memory = await g.get_memory()
    data = await g.async_pre_call_hook(KEY, None, request("plafond carte"), "completion")
    await g.async_post_call_success_hook(data, KEY, response("10 000 euros par jour", "chatcmpl-1"))
    await memory.vote("chatcmpl-1", positive=False, reason="information fausse")

    data = await g.async_pre_call_hook(KEY, None, request("plafond carte"), "completion")
    assert "information fausse" in data["messages"][0]["content"]
    resp = await g.async_post_call_success_hook(data, KEY, response("Environ 10 000 euros par jour", "chatcmpl-2"))
    assert resp.choices[0].message.content == memory.settings.escalation_message


async def test_off_by_default_unless_requested():
    g = guardrail(default_on=False)
    memory = await g.get_memory()
    data = await g.async_pre_call_hook(KEY, None, request("plafond carte"), "completion")
    await g.async_post_call_success_hook(data, KEY, response("10 000 euros", "chatcmpl-1"))
    assert await memory.store.get("chatcmpl-1") is None  # guardrail did not run

    data = await g.async_pre_call_hook(KEY, None, request("plafond carte", guardrails=["pitfall-memory"]), "completion")
    await g.async_post_call_success_hook(data, KEY, response("10 000 euros", "chatcmpl-2"))
    assert await memory.store.get("chatcmpl-2") is not None  # requested by name: it ran


async def test_extra_config_params_are_accepted():
    g = guardrail(default_on=True, scope_from="user")
    assert g._handler.scope_from == "user"
