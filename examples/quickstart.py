"""Runs offline: in-memory store, hashing embedder and a fake LLM.

    python examples/quickstart.py
"""

import asyncio

from pitfall_memory import HashingEmbedder, InMemoryStore, PitfallMemory, inject_warning


async def fake_llm(messages):
    warned = any(m["role"] == "system" for m in messages)  # a warning was added
    return "I am not sure: please check your contract." if warned else "Article L.999-1 sets it."


async def main():
    memory = PitfallMemory(InMemoryStore(), HashingEmbedder())
    await memory.setup()
    question = "Which article sets the daily card limit?"

    async def turn():
        messages = [{"role": "user", "content": question}]
        check = await memory.check(question)
        if check.escalate:
            return None, "(handed over to a human)"
        if check.warning:
            messages = inject_warning(messages, check.warning)
        answer = await fake_llm(messages)
        if check.rejections and await memory.is_repeat(answer, check.rejections):
            return None, "(repeat of a rejected answer: blocked)"
        answer_id = await memory.record(question, answer, warned_by=check.warned_ids,
                                        embedding=check.embedding)
        return answer_id, answer

    answer_id, answer = await turn()
    print("1st answer:", answer)
    await memory.vote(answer_id, positive=False, reason="invented article")
    print("   -> thumbs down")

    answer_id, answer = await turn()
    print("2nd answer:", answer)
    await memory.vote(answer_id, positive=True)
    print("   -> thumbs up (the warning is confirmed and kept longer)")
    print("stats:", await memory.stats())


asyncio.run(main())
