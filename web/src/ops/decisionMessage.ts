import type { DecisionResult } from "../api/types";
import { approvalStatusWord, reasonSentence } from "../labels";
import { EXECUTED_TEXT } from "../chat/trail";

export type DecisionKind = "approve" | "deny";

export interface DecisionMessage {
  text: string;
  /** Extra plain lines (reason sentences). */
  lines: string[];
}

const BLOCKED_TEXT = "Blocked by the system rules. The request was not carried out.";

/**
 * What the operator is told after Approve or Deny, written from the fields of DecisionResult.
 * The server's own message text is not shown; these sentences are fixed.
 */
export function decisionMessage(kind: DecisionKind, result: DecisionResult): DecisionMessage {
  const reasons = result.reason_codes.map(reasonSentence);
  if (result.blocked) return { text: BLOCKED_TEXT, lines: reasons };
  const now = approvalStatusWord(result.approval_status).toLowerCase();
  if (result.already_decided) {
    return { text: `Someone had already decided this case, so nothing was changed. It is now ${now}.`, lines: [] };
  }
  if (kind === "deny") {
    if (result.approval_status === "REJECTED") {
      return { text: "Denied. Nothing was done. Your note, if you wrote one, is in the audit log.", lines: [] };
    }
    return { text: `The decision was recorded. The case is now ${now}.`, lines: [] };
  }
  if (result.action_status === "EXECUTED") {
    const detail = Object.prototype.hasOwnProperty.call(EXECUTED_TEXT, result.outcome_kind)
      ? EXECUTED_TEXT[result.outcome_kind]
      : "";
    return { text: `Approved and executed. ${detail}`.trim(), lines: [] };
  }
  if (result.outcome_kind === "DENIED" || result.action_status === "DENIED") {
    return { text: "The Gateway denied it again. Nothing was done.", lines: reasons };
  }
  if (result.action_status === "FAILED") {
    return { text: "Approved, but the action failed. Money moved: not confirmed.", lines: [] };
  }
  return {
    text: `The decision was recorded. The case is now ${now}. The result of the action is not confirmed yet.`,
    lines: [],
  };
}
