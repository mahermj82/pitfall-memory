"""Run the API from environment variables (see factory.py):

    pitfall-memory-api            # listens on 0.0.0.0:8001
    PITFALL_API_KEY=secret pitfall-memory-api
"""

from __future__ import annotations

import os

from .api import create_app
from .factory import memory_from_env

app = create_app(memory_factory=memory_from_env, api_key=os.environ.get("PITFALL_API_KEY"))


def main() -> None:
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("PITFALL_HOST", "0.0.0.0"),
        port=int(os.environ.get("PITFALL_PORT", "8001")),
    )


if __name__ == "__main__":
    main()
