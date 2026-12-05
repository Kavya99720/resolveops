"""Run the gateway-only eval cases and print one plain table.

Run from the project root:  python -m scripts.eval_gateway
No database, no model, no network, and it never reads .env.
"""

from __future__ import annotations

import sys

from services.agent.evals.gateway_cases import (
    CaseResult,
    GatewayCaseError,
    load_cases,
    run_cases,
)


def format_table(results: list[CaseResult]) -> str:
    """Return the results as a plain text table, one row per case."""
    width = max((len(r.case_id) for r in results), default=4)
    lines = [f"{'case'.ljust(width)}  {'expected'.ljust(14)}  {'actual'.ljust(14)}  result"]
    for r in results:
        verdict = "PASS" if r.passed else "FAIL"
        lines.append(
            f"{r.case_id.ljust(width)}  {r.expected_decision.ljust(14)}  {r.actual_decision.ljust(14)}  {verdict}"
        )
        if not r.passed:
            lines.append(f"{' ' * width}  expected reasons: {', '.join(r.expected_reasons)}")
            lines.append(f"{' ' * width}  actual reasons:   {', '.join(r.actual_reasons)}")
    return "\n".join(lines)


def main() -> int:
    """Load and run every case. Returns 0 when all pass, 1 when any fail, 2 on a bad file."""
    try:
        results = run_cases(load_cases())
    except GatewayCaseError as error:
        print(error)
        return 2
    print(format_table(results))
    passed = sum(1 for r in results if r.passed)
    print(f"gateway-only: {passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
