import type { Trace } from "../api/types";
import { actionLabel, decisionWord, lookupStatusWord, reasonSentence, toolLabel } from "../labels";
import { formatRupees } from "../money";
import type { ChatMessage } from "./chatState";
import { visibleEvidence } from "./EvidenceChips";

/**
 * Turns the trace of one reply into plain, ready-to-show words (pure, so it is easy to test).
 * Every sentence here is fixed text chosen by code from trace fields. Nothing the model wrote is shown,
 * and no raw tool name or reason code is ever put in a sentence.
 */

export const STRIP_STEPS = ["Model proposes", "Code decides", "Humans approve"] as const;

/** Always true when shown: the outcome sentences are written by code on every turn. */
export const REPLY_CHECKED_TEXT =
  "The outcome wording in this reply was written by code from the system's records, not by the model.";

const NO_ACTION_CAPTION = "No action was proposed this turn, so nothing was decided.";
const NOT_CONFIRMED = "Money moved: not confirmed.";
const MONEY_ZERO = "Money moved: Rs 0.";
const PROPOSE_TOOL = "propose_action"; // shown as the proposal step, never as a lookup chip
const HUMAN_STEP_STATUSES = new Set(["PENDING_APPROVAL", "APPROVED", "REJECTED"]);

export type TrailStatus =
  | { kind: "none" } // no agent reply with a trace yet (only the greeting)
  | { kind: "off" } // the latest reply came with trace = null: the server flag is off
  | { kind: "ready"; messageId: number; trace: Trace; evidenceCount: number };

/**
 * Which reply the panel is about: the latest agent message that went through a turn.
 * The greeting has trace === undefined and is skipped; a reply with trace === null means the flag is off.
 */
export function latestTrace(messages: ChatMessage[]): TrailStatus {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i];
    if (message.role !== "agent" || message.trace === undefined) continue;
    if (message.trace === null) return { kind: "off" };
    return {
      kind: "ready",
      messageId: message.id,
      trace: message.trace,
      evidenceCount: visibleEvidence(message.evidence).length,
    };
  }
  return { kind: "none" };
}

export interface LookupChip {
  /** Friendly label, plus a plain phrase when the lookup did not work. */
  text: string;
}

export interface ProposalView {
  summary: string;
  note: string;
}

export interface GatewayView {
  /** True when the Gateway gave a verdict. */
  decided: boolean;
  badge: string;
  spoken: string;
  /** Shown instead of the badge when there was no verdict. */
  undecidedText: string | null;
  sentences: string[];
  ruleLine: string | null;
}

export interface ResultView {
  title: string;
  text: string;
}

export interface TrailView {
  currentStep: 1 | 2 | 3 | null;
  caption: string | null;
  lookupsText: string;
  lookups: LookupChip[];
  proposal: ProposalView | null;
  gateway: GatewayView | null;
  result: ResultView | null;
  replyChecked: boolean;
  auditWritten: boolean;
  summary: string;
  evidenceNote: string | null;
  endedNote: string | null;
  money: string;
}

const plural = (n: number, one: string, many: string): string => `${n} ${n === 1 ? one : many}`;

function currentStep(trace: Trace): 1 | 2 | 3 | null {
  const gateway = trace.gateway;
  if (gateway !== null && gateway.decision !== null) {
    return HUMAN_STEP_STATUSES.has(gateway.action_status ?? "") ? 3 : 2;
  }
  return trace.proposal !== null ? 1 : null;
}

function proposalView(trace: Trace): ProposalView | null {
  const proposal = trace.proposal;
  if (proposal === null) return null;
  const amount = proposal.amount_paise === null ? null : formatRupees(proposal.amount_paise);
  const parts = [actionLabel(proposal.action_type)];
  if (proposal.order_id) parts.push(`for ${proposal.order_id}`);
  if (amount !== null) parts.push(`· ${amount}`);
  return { summary: parts.join(" "), note: "A proposal only. The model cannot move money." };
}

function gatewayView(trace: Trace): GatewayView | null {
  const gateway = trace.gateway;
  if (gateway === null) return null;
  const word = decisionWord(gateway.decision);
  const decided = gateway.decision !== null;
  const amount = trace.proposal?.amount_paise;
  const request = amount === undefined || amount === null ? null : formatRupees(amount);
  const limit = gateway.auto_limit_paise === null ? null : formatRupees(gateway.auto_limit_paise);
  let undecidedText: string | null = null;
  if (!decided) {
    undecidedText =
      gateway.outcome_kind === "UNAVAILABLE"
        ? "The Gateway could not decide this time."
        : "No decision was recorded.";
  }
  return {
    decided,
    badge: word.badge,
    spoken: word.spoken,
    undecidedText,
    sentences: gateway.reason_codes.map(reasonSentence),
    ruleLine: request !== null && limit !== null ? `Request ${request} · automatic limit ${limit}` : null,
  };
}

export const EXECUTED_TEXT: Record<string, string> = {
  REFUND_PROCESSED: "The refund was processed.",
  REFUND_INITIATED: "The refund was started. It is not completed yet.",
  RESHIPMENT_CREATED: "A replacement shipment was set up.",
  TICKET_CREATED: "A courier ticket was raised.",
  ESCALATED: "The case was handed to the DemoMart team.",
};

/** The step after the verdict, chosen by action_status. Only exists when the Gateway gave a verdict. */
function resultView(trace: Trace): ResultView | null {
  const gateway = trace.gateway;
  if (gateway === null || gateway.decision === null) return null;
  switch (gateway.action_status) {
    case "PENDING_APPROVAL":
      return { title: "Waiting for a human", text: "A person at DemoMart must approve this before anything is done." };
    case "EXECUTED":
      return {
        title: "Executed",
        text: Object.prototype.hasOwnProperty.call(EXECUTED_TEXT, gateway.outcome_kind)
          ? EXECUTED_TEXT[gateway.outcome_kind]
          : "The action was carried out.",
      };
    case "DENIED":
      return { title: "Denied", text: "Nothing was done." };
    case "REJECTED":
      return { title: "Rejected by a person", text: "A person reviewed this and did not approve it. Nothing was done." };
    case "FAILED":
      return { title: "Failed", text: "The action could not be completed." };
    default:
      return { title: "In progress", text: "This is not finished, so the result is not confirmed yet." };
  }
}

/**
 * "Money moved" for this turn only, from gateway.action_status and gateway.outcome_kind.
 * Only an executed refund can move money; when the fields do not prove an answer it says "not confirmed".
 */
export function moneyRow(trace: Trace): string {
  const gateway = trace.gateway;
  if (gateway === null) return trace.proposal === null ? "No action, no money moved." : NOT_CONFIRMED;
  switch (gateway.action_status) {
    case "PENDING_APPROVAL":
    case "DENIED":
    case "REJECTED":
      return MONEY_ZERO;
    case "EXECUTED": {
      const paise = trace.proposal?.amount_paise;
      const amount = paise === undefined || paise === null ? null : formatRupees(paise);
      switch (gateway.outcome_kind) {
        case "RESHIPMENT_CREATED":
        case "TICKET_CREATED":
        case "ESCALATED":
          return MONEY_ZERO; // not money actions
        case "REFUND_PROCESSED":
          return amount === null ? "Refund processed." : `Refund of ${amount} processed.`;
        case "REFUND_INITIATED":
          return amount === null ? "Refund started, not completed yet." : `Refund of ${amount} started, not completed yet.`;
        default:
          return NOT_CONFIRMED;
      }
    }
    default:
      return NOT_CONFIRMED;
  }
}

function latencyText(ms: number): string | null {
  if (!Number.isFinite(ms) || ms < 0) return null;
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

const ENDED_NOTES: Record<string, string> = {
  clarify: "The agent asked a follow-up question instead of looking anything up.",
  step_cap: "The agent reached its limit of lookups for one message.",
  llm_cap: "The agent reached its time or model-call limit for one message.",
  llm_down: "The model could not be reached.",
};

/** Everything the panel shows for one reply's trace. `evidenceCount` is how many proof lines sit under the reply. */
export function buildTrail(trace: Trace, evidenceCount: number): TrailView {
  const time = latencyText(trace.latency_ms);
  const summary = [plural(trace.llm_calls, "model call", "model calls"), plural(trace.tool_steps, "step", "steps")];
  if (time !== null) summary.push(time);
  const lookups = trace.lookups
    .filter((lookup) => lookup.tool !== PROPOSE_TOOL)
    .map((lookup) => {
      const note = lookupStatusWord(lookup.status);
      return { text: note === null ? toolLabel(lookup.tool) : `${toolLabel(lookup.tool)} · ${note}` };
    });
  return {
    currentStep: currentStep(trace),
    caption: trace.proposal === null && trace.gateway === null ? NO_ACTION_CAPTION : null,
    lookupsText: lookups.length === 0 ? "No records were needed." : "The agent read these records.",
    lookups,
    proposal: proposalView(trace),
    gateway: gatewayView(trace),
    result: resultView(trace),
    replyChecked: trace.promise_replaced,
    auditWritten: trace.audit_written,
    summary: summary.join(" · "),
    evidenceNote:
      evidenceCount > 0
        ? `${plural(evidenceCount, "proof line", "proof lines")} from your records ${evidenceCount === 1 ? "is" : "are"} shown under the reply.`
        : null,
    endedNote: Object.prototype.hasOwnProperty.call(ENDED_NOTES, trace.ended_reason) ? ENDED_NOTES[trace.ended_reason] : null,
    money: moneyRow(trace),
  };
}
