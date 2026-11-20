"""The server-side session. This is where customer identity lives.

Only server code creates a Session (when the customer picks a demo customer).
The LLM never sees it and can never set or change customer_id: tools receive the
session from our code, not from model arguments.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Session:
    """Who is chatting. Immutable, so nothing can swap the customer mid-conversation."""

    session_id: str
    customer_id: int
