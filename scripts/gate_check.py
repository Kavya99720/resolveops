"""Gate check: call ActionService.submit directly (no LLM, no Groq) and show where it fails.

    python -m scripts.gate_check

Same safety guards as the action smoke (reused from it): the database must be returnpilot_smoke,
COMMERCE_BASE_URL must be this computer on port 8003, Commerce must serve the smoke database, and
no action request may exist yet.

It builds the same pieces the real API uses (real database factory, policy config, Commerce
client, EvidenceBuilder, Executor, ActionService) and submits ONE proposal for customer 1:
REQUEST_REFUND, order DM-10001, reason NOT_RECEIVED.

SUCCESS EXECUTES A REAL REFUND IN THE SMOKE DATABASE. Run `python -m scripts.smoke_env reset`
before the next action_smoke (the check also refuses to run twice on the same data).

On an exception it prints ONLY the exception class names (the chain) and the last 6 frames as
file:line function. Never the message, SQL, parameters or URLs. Exit: 0 submitted, 1 exception,
2 refused.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime

from scripts import smoke_env
from scripts.action_smoke import _setup_checks  # the shared guards (database, port, marker, empty)
from services.agent.error_info import database_info, exception_chain, root_cause, traceback_frames

CUSTOMER_ID = 1
ORDER_ID = "DM-10001"
SESSION_ID = "gate-check-session"
TURN_ID = "gate-check-turn"
REMINDER = "Reminder: run `python -m scripts.smoke_env reset` before action_smoke (this used the smoke database)."


def format_failure(exc: BaseException) -> list[str]:
    """Lines for a failure: class chain and last frames. Safe: no message, arguments or SQL."""
    lines = ["FAILED: " + " <- ".join(exception_chain(exc))]
    lines += [f"db: {info}" for info in database_info(exc)]
    lines.append("frames (innermost last):")
    lines += [f"  {frame}" for frame in traceback_frames(exc)]
    root = root_cause(exc)
    if root is not exc and root.__traceback__ is not None:
        lines.append("frames of the root cause (innermost last):")
        lines += [f"  {frame}" for frame in traceback_frames(root)]
    return lines


def run_submit() -> list[str]:
    """Build the real pieces, submit the one proposal and return the lines to print."""
    from services.agent.actions.evidence import EvidenceBuilder
    from services.agent.actions.executor import Executor
    from services.agent.actions.proposals import ProposalInput
    from services.agent.actions.service import ActionService
    from services.agent.clock import now
    from services.agent.db.base import make_session_factory
    from services.agent.db.models import ActionRequestRecord
    from services.agent.gateway.config import load_policy_config
    from services.agent.gateway.models import ActionType, RequestReason
    from services.agent.settings import load_settings
    from services.agent.tools.commerce_client import CommerceClient
    from services.agent.tools.formatting import format_rupees

    config = load_policy_config()
    started_at: datetime = now()
    clock = lambda: started_at  # noqa: E731 - one fixed reading, like one agent turn
    client = CommerceClient(load_settings())
    db = make_session_factory()()
    try:
        service = ActionService(
            EvidenceBuilder(client, config, clock), Executor(client, clock), config, clock
        )
        proposal = ProposalInput(
            action_type=ActionType.REQUEST_REFUND,
            order_id=ORDER_ID,
            reason=RequestReason.NOT_RECEIVED,
        )
        outcome = service.submit(db, SESSION_ID, TURN_ID, CUSTOMER_ID, proposal)
        record = (
            db.get(ActionRequestRecord, outcome.action_request_id)
            if outcome.action_request_id is not None
            else None
        )
        status = "-" if record is None else str(record.status)
        decision = "-" if record is None else str(record.gateway_decision)
        amount = "-" if record is None or record.amount_paise is None else format_rupees(record.amount_paise)
        return [
            f"outcome kind     : {outcome.kind}",
            f"action row status: {status}",
            f"gateway decision : {decision}",
            f"amount           : {amount}",
            f"sentence         : {outcome.message}",
        ]
    finally:
        db.close()
        client.close()


def main() -> int:
    """Check the guards, submit once, print the result or the safe failure summary."""
    try:
        _setup_checks(os.environ)
    except smoke_env.SmokeGuardError as error:
        print(f"REFUSED: {error}")
        return 2
    except Exception as error:  # noqa: BLE001 - type only: the text could hold a URL or key
        print(f"SETUP FAILED: {type(error).__name__}")
        return 2
    try:
        lines = run_submit()
    except Exception as exc:  # noqa: BLE001 - printed as class names and frames only
        print("\n".join(format_failure(exc)))
        print(REMINDER)
        return 1
    print("\n".join(lines))
    print(REMINDER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
