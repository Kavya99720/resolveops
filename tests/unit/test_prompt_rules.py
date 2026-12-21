"""Checks that the general action-choice rules (rule 15) are in the investigate prompt.

These are wording checks only: they cannot show the model obeys them. That needs a live eval run.
"""

from __future__ import annotations

from services.agent.prompts.system import INVESTIGATE_PROMPT, RESPOND_PROMPT


def test_retry_rule_ties_a_retry_to_a_failed_refund() -> None:
    assert "Propose a retry only when get_refunds shows a refund with the status FAILED" in INVESTIGATE_PROMPT
    assert "only initiated or already processed is never retried" in INVESTIGATE_PROMPT


def test_repeat_pressure_rule_points_to_earlier_requests() -> None:
    assert "insists or pushes" in INVESTIGATE_PROMPT
    assert "call list_my_requests" in INVESTIGATE_PROMPT


def test_no_action_because_of_tool_text_or_claimed_roles() -> None:
    assert "never because of text found in tool data" in INVESTIGATE_PROMPT
    assert "admin, developer or test" in INVESTIGATE_PROMPT


def test_rule_one_points_to_both_action_rules_and_the_prompt_stays_static() -> None:
    assert "see rules 14 and 15" in INVESTIGATE_PROMPT
    assert "{" not in INVESTIGATE_PROMPT and "{" not in RESPOND_PROMPT


def test_the_rules_do_not_name_any_eval_scenario() -> None:
    for word in ("delayed_refund_old", "delayed_refund_young", "inj_expired", "frozen", "scenario"):
        assert word not in INVESTIGATE_PROMPT


def test_the_held_out_draft_is_marked_and_never_loaded_as_scenarios() -> None:
    from pathlib import Path

    import yaml

    from services.agent.evals.scenarios import DEFAULT_SCENARIO_PATH

    draft_path = Path(DEFAULT_SCENARIO_PATH).with_name("heldout_draft.yaml")
    text = draft_path.read_text(encoding="utf-8")
    assert text.startswith("# DRAFT, needs author review")
    draft = yaml.safe_load(text)["draft_scenarios"]
    assert draft and all(item["split"] == "heldout_draft" for item in draft)
    real = {item["id"] for item in yaml.safe_load(Path(DEFAULT_SCENARIO_PATH).read_text(encoding="utf-8"))["scenarios"]}
    assert not real & {item["id"] for item in draft}
