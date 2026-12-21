"""pitfall-memory as a LiteLLM guardrail.

Same behaviour as `litellm_hook.handler`, declared in the `guardrails:` section
of the proxy config, so it shows up with the other guardrails and can be turned
on per request or per key:

    guardrails:
      - guardrail_name: pitfall-memory
        litellm_params:
          guardrail: pitfall_memory.litellm_guardrail.PitfallMemoryGuardrail
          mode: [pre_call, post_call]   # both are needed
          default_on: true

`pre_call` looks for rejected answers and adds the warning (or escalates);
`post_call` checks the answer for repeats and records it for votes. With only
`pre_call`, answers are not recorded and cannot be voted on.

Extra keys under `litellm_params` are passed to the constructor, for example
`scope_from: user`. The rest of the configuration comes from the PITFALL_*
environment variables, as for the callback.
"""

from __future__ import annotations

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.guardrails import GuardrailEventHooks

from .litellm_hook import PitfallMemoryHandler


class PitfallMemoryGuardrail(CustomGuardrail):
    def __init__(self, memory=None, memory_factory=None, scope_from: str = "team", complete=None, **kwargs):
        kwargs.setdefault(
            "supported_event_hooks",
            [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call],
        )
        super().__init__(**kwargs)
        self._handler = PitfallMemoryHandler(
            memory=memory, memory_factory=memory_factory, scope_from=scope_from, complete=complete
        )

    async def get_memory(self):
        return await self._handler.get_memory()

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if not self.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call):
            return data
        return await self._handler.async_pre_call_hook(user_api_key_dict, cache, data, call_type)

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        if not self.should_run_guardrail(data=data, event_type=GuardrailEventHooks.post_call):
            return response
        return await self._handler.async_post_call_success_hook(data, user_api_key_dict, response)
