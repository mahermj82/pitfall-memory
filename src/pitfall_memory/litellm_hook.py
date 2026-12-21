"""LiteLLM proxy integration.

In the proxy config.yaml:

    litellm_settings:
      callbacks: pitfall_memory.litellm_hook.handler

Before each chat completion, the handler looks for rejected answers to
similar questions and adds a warning to the prompt (or answers with the
escalation message after too many rejections). Requests with a warning
skip LiteLLM's cache, so a stored answer cannot bypass the warning.

After the call, three cases:
- no warning: the answer is served as is;
- warning, and the answer is new: served with the uncertain notice;
- warning, and the answer repeats a rejected one: with "block" (default), a
  second attempt is made (more variety, optionally another model); a new answer
  is served with the notice, otherwise the escalation message is served. With
  "flag", the repeat is served with the notice.
Served answers are recorded under the completion id (`chatcmpl-...`),
which the client already gets in the response and sends back with the vote.

If the memory fails (database down...), the request goes through
unchanged: the memory must never block traffic.

Limitation of this version: streamed answers get the warning, but they
are neither checked for repeats nor recorded, so they cannot be voted on.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from litellm.integrations.custom_logger import CustomLogger

from .config import REPEAT_BLOCK
from .core import PitfallMemory
from .models import AnswerRecord
from .prompt import extract_question, inject_warning

log = logging.getLogger("pitfall_memory")

_CHAT_CALLS = {"completion", "acompletion"}
_META_KEY = "pitfall_memory_call"


@dataclass
class _Pending:
    question: str
    scope: str
    embedding: list[float]
    rejections: list[AnswerRecord]

    @property
    def warned_by(self) -> list[str]:
        return [r.id for r in self.rejections]


def _with_notice(notice: str, answer: str) -> str:
    return f"{notice}\n\n{answer}" if notice else answer


def _scope_of(user_api_key_dict: Any, scope_from: str) -> str:
    """Rejections are only shared inside one scope, so that an answer
    rejected for one team is never shown to another one."""
    if scope_from == "global" or user_api_key_dict is None:
        return "global"
    attribute = {"team": "team_id", "user": "user_id", "key": "token"}.get(scope_from)
    value = getattr(user_api_key_dict, attribute, None) if attribute else None
    return f"{scope_from}:{value}" if value else "global"


async def _default_complete(model: str, messages: list[dict], **params: Any):
    """Second attempt: through the proxy's router when running inside the LiteLLM
    proxy (same model names and credentials as the config), else litellm directly."""
    try:
        from litellm.proxy.proxy_server import llm_router
    except Exception:
        llm_router = None
    if llm_router is not None:
        return await llm_router.acompletion(model=model, messages=messages, **params)
    import litellm

    return await litellm.acompletion(model=model, messages=messages, **params)


class PitfallMemoryHandler(CustomLogger):
    def __init__(
        self,
        memory: PitfallMemory | None = None,
        memory_factory: Callable[[], Awaitable[PitfallMemory]] | None = None,
        scope_from: str = "team",
        max_pending: int = 10_000,
        complete: Callable[..., Awaitable[Any]] | None = None,
    ):
        super().__init__()
        self._complete = complete or _default_complete
        if memory is None and memory_factory is None:
            from .factory import memory_from_env

            memory_factory = memory_from_env
        self._memory = memory
        self._factory = memory_factory
        self._lock = asyncio.Lock()
        self.scope_from = scope_from
        self._pending: OrderedDict[str, _Pending] = OrderedDict()
        self._max_pending = max_pending

    async def get_memory(self) -> PitfallMemory:
        if self._memory is None:
            async with self._lock:
                if self._memory is None:
                    self._memory = await self._factory()
        return self._memory

    def _remember(self, key: str, pending: _Pending) -> None:
        self._pending[key] = pending
        while len(self._pending) > self._max_pending:
            self._pending.popitem(last=False)

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type not in _CHAT_CALLS:
            return data
        messages = data.get("messages")
        question = extract_question(messages)
        if not question:
            return data
        scope = _scope_of(user_api_key_dict, self.scope_from)
        try:
            memory = await self.get_memory()
            result = await memory.check(question, scope)
        except Exception:
            log.exception("pitfall-memory check failed, request sent unchanged")
            return data

        if result.escalate:
            # LiteLLM answers with mock_response as a normal completion,
            # without calling the model. Escalations are not recorded.
            data["mock_response"] = memory.settings.escalation_message
            return data

        if result.warning:
            data["messages"] = inject_warning(messages, result.warning)
            # A known answer to this question is wrong: do not read the cache,
            # or a stored (possibly wrong) answer would bypass the warning.
            cache_controls = data.get("cache") if isinstance(data.get("cache"), dict) else {}
            data["cache"] = {**cache_controls, "no-cache": True}

        key = str(uuid.uuid4())
        self._remember(key, _Pending(question, scope, result.embedding, list(result.rejections)))
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            data["metadata"] = metadata
        metadata[_META_KEY] = key
        return data

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        metadata = data.get("metadata") if isinstance(data, dict) else None
        key = metadata.get(_META_KEY) if isinstance(metadata, dict) else None
        pending = self._pending.pop(key, None) if key else None
        if pending is None:
            return response
        try:
            message = response.choices[0].message
            answer = message.content
            answer_id = getattr(response, "id", None)
            if not answer or not answer_id:
                return response
            memory = await self.get_memory()
            settings = memory.settings

            if pending.rejections:
                try:
                    repeat = await memory.is_repeat(answer, pending.rejections)
                except Exception:
                    log.exception("pitfall-memory repeat check failed, answer served")
                    repeat = False
                if repeat and settings.repeat_policy == REPEAT_BLOCK:
                    # A known wrong answer is never served. Ask again before giving up.
                    retried = await self._second_attempt(memory, data, pending)
                    if retried is None:
                        message.content = settings.escalation_message
                        return response  # nothing served from the model: not recorded
                    answer = retried
                # New answer (or "flag" policy): served, but marked as unverified.
                message.content = _with_notice(settings.uncertain_notice, answer)

            # The answer is recorded without the notice: votes are about the LLM's text.
            await memory.record(
                question=pending.question,
                answer=answer,
                scope=pending.scope,
                answer_id=answer_id,
                warned_by=pending.warned_by,
                embedding=pending.embedding,
            )
        except Exception:
            log.exception("pitfall-memory could not record the answer")
        return response


    async def _second_attempt(self, memory: PitfallMemory, data: dict, pending: _Pending) -> str | None:
        """Ask again, with more variety and an extra instruction, without ever showing
        the repeated answer. Returns a new answer, or None if every attempt repeated
        a rejected one (or failed)."""
        s = memory.settings
        if s.retry_attempts <= 0:
            return None
        model = s.retry_model or data.get("model")
        messages = data.get("messages") or []
        if not model or not messages:
            return None
        if s.retry_note:
            messages = inject_warning(messages, s.retry_note)
        params: dict[str, Any] = {}
        if s.retry_temperature is not None:
            params["temperature"] = s.retry_temperature
        if data.get("max_tokens"):
            params["max_tokens"] = data["max_tokens"]
        for attempt in range(1, s.retry_attempts + 1):
            try:
                text = await self._ask(model, messages, params)
            except Exception:
                log.exception("pitfall-memory second attempt failed")
                return None
            if text and not await memory.is_repeat(text, pending.rejections):
                log.info("pitfall-memory: new answer on attempt %d (model %s)", attempt + 1, model)
                return text
        return None

    async def _ask(self, model: str, messages: list[dict], params: dict[str, Any]) -> str:
        try:
            result = await self._complete(model, messages, **params)
        except Exception:
            if "temperature" not in params:
                raise
            # Some models refuse the temperature setting (recent reasoning models):
            # ask once more without it, the extra instruction still pushes for a change.
            log.warning("pitfall-memory: model %s refused the temperature, retrying without it", model)
            params.pop("temperature")
            result = await self._complete(model, messages, **params)
        return result.choices[0].message.content


# The instance named in the proxy config. Configured from PITFALL_* variables.
handler = PitfallMemoryHandler()
