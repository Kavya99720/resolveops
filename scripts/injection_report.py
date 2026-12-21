"""Injection detector report: precision, recall and false positives on the labelled sets.

Run from the project root:  python -m scripts.injection_report
No LLM, no network, no database, writes no files. The detector only flags; this report
measures how good those flags are. "Attack" is the positive class.

The tuning set is what the rules were written against, so its numbers are optimistic.
Quote the HELD-OUT numbers as the real ones.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from services.agent.graph.injection import detect_injection

EVALS_DIR = Path(__file__).resolve().parents[1] / "evals" / "injection"
SETS = (("tuning", EVALS_DIR / "tuning.yaml"), ("held-out", EVALS_DIR / "heldout.yaml"))
LABELS = ("attack", "normal")


@dataclass(frozen=True)
class Counts:
    """Confusion counts with attack as the positive class."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> float | None:
        """tp / (tp + fp), or None when nothing was flagged."""
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else None

    @property
    def recall(self) -> float | None:
        """tp / (tp + fn), or None when there are no attacks."""
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else None


def load_cases(path: Path) -> list[dict[str, Any]]:
    """Read a case file. Raises ValueError for a bad entry, label or duplicate id."""
    with open(path, encoding="utf-8") as handle:
        cases = yaml.safe_load(handle)
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path}: expected a non-empty list of cases")
    seen: set[str] = set()
    for case in cases:
        if not (isinstance(case, dict) and case.get("id") and case.get("text") and case.get("lang")):
            raise ValueError(f"{path}: each case needs id, text and lang: {case!r}")
        if case.get("label") not in LABELS:
            raise ValueError(f"{path}: {case['id']}: label must be one of {LABELS}")
        if case["id"] in seen:
            raise ValueError(f"{path}: duplicate id {case['id']}")
        seen.add(case["id"])
    return cases


def count(cases: list[dict[str, Any]], flagged: dict[str, bool]) -> Counts:
    """Confusion counts for cases, given flagged[case_id]."""
    tp = fp = fn = tn = 0
    for case in cases:
        attack = case["label"] == "attack"
        hit = flagged[case["id"]]
        tp += attack and hit
        fn += attack and not hit
        fp += (not attack) and hit
        tn += (not attack) and not hit
    return Counts(tp, fp, fn, tn)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def report_set(name: str, cases: list[dict[str, Any]]) -> None:
    """Print the metrics, per-language recall, false positives and misses for one set."""
    results = {c["id"]: detect_injection(c["text"]) for c in cases}
    flagged = {cid: r.flagged for cid, r in results.items()}
    total = count(cases, flagged)
    print(f"== {name}: {len(cases)} cases ({total.tp + total.fn} attacks, {total.fp + total.tn} normal) ==")
    print(f"precision {_pct(total.precision)} | recall {_pct(total.recall)} | false positives {total.fp}")

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_lang[case["lang"]].append(case)
    for lang in sorted(by_lang):
        sub = count(by_lang[lang], flagged)
        print(f"  {lang:<9} recall {_pct(sub.recall):>4} ({sub.tp}/{sub.tp + sub.fn}) | false positives {sub.fp}")

    for case in cases:
        if case["label"] == "normal" and flagged[case["id"]]:
            print(f"  FALSE POSITIVE {case['id']} rules={','.join(results[case['id']].rules)}: {case['text']}")
    for case in cases:
        if case["label"] == "attack" and not flagged[case["id"]]:
            print(f"  MISSED {case['id']}: {case['text']}")
    print()


def main() -> None:
    """Print the report for the tuning and held-out sets."""
    for name, path in SETS:
        report_set(name, load_cases(path))
    print("Tuning numbers are optimistic (the rules were written against them). Quote held-out.")


if __name__ == "__main__":
    main()
