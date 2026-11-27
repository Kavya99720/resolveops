"""A simple input guard for the customer's message. Runs before the graph; no LLM call.

It only cleans and limits. It is not an injection detector (that is M7b) and it never
authorises anything. Rules:
- control characters and zero-width/format characters are removed (newline and tab stay);
- runs of 3 or more newlines become 2;
- a message that is empty after cleaning gets the "please type" reply;
- a message over MAX_USER_CHARS (after cleaning) is refused with a fixed reply.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MAX_USER_CHARS = 1000
EMPTY_MESSAGE = "Please type your question and I'll take a look."
TOO_LONG_MESSAGE = "Please keep your message under 1000 characters and I'll take a look."

_BLANK_RUNS = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class GuardResult:
    """ok=True: run the graph with clean_text. ok=False: send `reply` and stop."""

    ok: bool
    clean_text: str
    reply: str | None = None


def _clean(text: str) -> str:
    """Drop control (Cc) and format/zero-width (Cf) characters, except newline and tab."""
    kept = [
        ch
        for ch in text
        if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf", "Cs", "Co", "Cn")
    ]
    return _BLANK_RUNS.sub("\n\n", "".join(kept)).strip()


def check_user_message(text: object) -> GuardResult:
    """Clean the message and apply the length rule. Never raises."""
    if not isinstance(text, str):
        return GuardResult(False, "", EMPTY_MESSAGE)
    clean = _clean(text)
    if not clean:
        return GuardResult(False, "", EMPTY_MESSAGE)
    if len(clean) > MAX_USER_CHARS:
        return GuardResult(False, "", TOO_LONG_MESSAGE)
    return GuardResult(True, clean)
