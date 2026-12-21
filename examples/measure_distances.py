"""Measure distances between a reference question and others, with the
embedding model configured by the PITFALL_* variables. Use it to choose
PITFALL_MAX_DISTANCE before going live.

    python examples/measure_distances.py "Quel est le plafond de ma carte ?" \
        "Combien je peux dépenser par jour avec ma carte ?" \
        "Comment bloquer ma carte ?"

Put the threshold between the rephrasings you want to match and the
different questions you do not want to match.
"""

import asyncio
import sys

from pitfall_memory.factory import embedder_from_env
from pitfall_memory.stores.memory import cosine_distance


async def main(reference: str, others: list[str]) -> None:
    embedder = embedder_from_env()
    ref = await embedder.embed(reference)
    print(f"reference: {reference}")
    rows = [(cosine_distance(ref, await embedder.embed(q)), q) for q in others]
    for distance, question in sorted(rows):
        print(f"{distance:.3f}  {question}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    asyncio.run(main(sys.argv[1], sys.argv[2:]))
