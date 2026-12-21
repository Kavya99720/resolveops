"""Which policy search mode the agent uses: vector (default), bm25 or hybrid.

Set POLICY_SEARCH_MODE in the environment to change it. This file imports nothing
heavy (no chromadb), so the read tools can use it without loading the retriever.
Docs: docs/RETRIEVAL.md explains why the default stays "vector".
"""

from __future__ import annotations

import os

SEARCH_MODES = ("vector", "bm25", "hybrid")
DEFAULT_SEARCH_MODE = "vector"
ENV_VAR = "POLICY_SEARCH_MODE"


def search_mode_from_env() -> str:
    """Return the mode from POLICY_SEARCH_MODE.

    Unset, empty or an unknown value gives the default ("vector"), so a typo can
    never switch retrieval off. Case and surrounding spaces are ignored.
    """
    value = os.getenv(ENV_VAR, "").strip().lower()
    return value if value in SEARCH_MODES else DEFAULT_SEARCH_MODE
