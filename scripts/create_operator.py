"""Create or manage an ops console operator. The password is never printed or put on the command line.

Run from the project root (DATABASE_URL must be set, migrations applied):

    python -m scripts.create_operator --username alice --role approver
    python -m scripts.create_operator --username bob --role viewer
    python -m scripts.create_operator --username alice --set-password      (also unlocks the account)
    python -m scripts.create_operator --username bob --deactivate          (or --activate)

The password is typed at a hidden prompt (twice). For a non-interactive setup (Docker, CI) set
OPERATOR_PASSWORD in the environment for that one command instead. Roles: viewer (read only) and
approver (read, approve, deny). A password needs 12 to 128 characters and must not contain the username.
"""

from __future__ import annotations

import argparse
import getpass
import os
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from services.agent.auth import operators
from services.agent.db.models import OperatorRole

PASSWORD_ENV = "OPERATOR_PASSWORD"


def read_password(
    env: dict[str, str] | os._Environ[str],
    prompt: Callable[[str], str] = getpass.getpass,
) -> str:
    """OPERATOR_PASSWORD if set, otherwise a hidden prompt asked twice. Raises ValueError if they differ."""
    from_env = env.get(PASSWORD_ENV, "")
    if from_env:
        return from_env
    first = prompt("Password: ")
    if first != prompt("Repeat password: "):
        raise ValueError("The two passwords are not the same.")
    return first


def run(
    db: Session,
    args: argparse.Namespace,
    now: datetime,
    get_password: Callable[[], str],
) -> str:
    """Do what the arguments ask. Returns one message to print (it never contains a password).

    Raises ValueError for anything the user should fix (bad username, weak password, unknown user).
    """
    if args.deactivate or args.activate:
        operators.set_active(db, args.username, active=bool(args.activate), now=now)
        return f"Operator {args.username.strip().lower()} is now {'active' if args.activate else 'switched off'}."
    if args.set_password:
        operators.set_password(db, args.username, get_password(), now)
        return f"Password changed for {args.username.strip().lower()}. Open sessions were ended."
    operator = operators.create_operator(db, args.username, get_password(), OperatorRole(args.role), now)
    return f"Created operator {operator.username} with role {operator.role.value}."


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description="Create or manage an ops console operator.")
    parser.add_argument("--username", required=True)
    parser.add_argument("--role", choices=[r.value for r in OperatorRole], default=OperatorRole.VIEWER.value)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--set-password", action="store_true", help="change the password of an existing operator")
    action.add_argument("--deactivate", action="store_true", help="switch an operator off")
    action.add_argument("--activate", action="store_true", help="switch an operator back on")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point. Exit code 0 on success, 1 on a problem the user can fix, 2 on a setup problem."""
    args = build_parser().parse_args(argv)
    from services.agent.db.base import make_session_factory

    try:
        factory = make_session_factory()
    except RuntimeError as error:  # DATABASE_URL missing: the message never holds a value
        print(f"SETUP FAILED: {error}")
        return 2
    try:
        with factory() as db:
            print(run(db, args, datetime.now(UTC), lambda: read_password(os.environ)))
    except ValueError as error:
        print(f"NOT DONE: {error}")
        return 1
    except Exception as error:  # noqa: BLE001 - type only: the text could hold a database URL
        print(f"SETUP FAILED: {type(error).__name__} (is the database up and migrated?)")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
