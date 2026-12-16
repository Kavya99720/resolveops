/** Friendly words for the UI. The UI never shows a raw function name or a raw reason code as the explanation. */

export const TOOL_LABELS: Record<string, string> = {
  get_order: "Order",
  get_payments: "Payments",
  get_refunds: "Refunds",
  get_shipment_timeline: "Shipment",
  search_policy: "Policy",
  propose_action: "Proposal",
};

const UNKNOWN_TOOL_LABEL = "Lookup";

/** The plain word for a tool. An unknown tool gets a neutral word, never the raw name. */
export function toolLabel(tool: string): string {
  return Object.prototype.hasOwnProperty.call(TOOL_LABELS, tool) ? TOOL_LABELS[tool] : UNKNOWN_TOOL_LABEL;
}

/** The raw tool name, for a tooltip or the ops/debug view only. */
export function toolTooltip(tool: string): string {
  return tool;
}

/** Plain words for the five actions the agent may propose (mirror of ActionType in gateway/models.py). */
export const ACTION_LABELS: Record<string, string> = {
  REQUEST_REFUND: "Refund request",
  RETRY_FAILED_REFUND: "Refund retry",
  REQUEST_RESHIPMENT: "Replacement shipment request",
  CREATE_COURIER_TICKET: "Courier ticket",
  ESCALATE_TO_HUMAN: "Hand-over to a person",
};

const UNKNOWN_ACTION_LABEL = "Action";

/** The plain words for an action type. An unknown type gets a neutral word, never the raw name. */
export function actionLabel(actionType: string): string {
  return Object.prototype.hasOwnProperty.call(ACTION_LABELS, actionType)
    ? ACTION_LABELS[actionType]
    : UNKNOWN_ACTION_LABEL;
}

/** Plain words for a lookup that did not end "ok" (mirror of ToolStatus in tools/results.py). */
const LOOKUP_STATUS_WORDS: Record<string, string> = {
  order_not_found: "order not found",
  service_unavailable: "service unavailable",
  invalid_input: "could not be read",
  policy_search_unavailable: "unavailable",
};

/** null for a lookup that worked, otherwise a short plain phrase. An unknown status is never echoed. */
export function lookupStatusWord(status: string): string | null {
  if (status === "ok") return null;
  return Object.prototype.hasOwnProperty.call(LOOKUP_STATUS_WORDS, status)
    ? LOOKUP_STATUS_WORDS[status]
    : "did not complete";
}

export interface DecisionWord {
  /** The word printed in the badge. */
  badge: string;
  /** The same verdict in plain words, for a screen reader. */
  spoken: string;
}

const DECISION_WORDS: Record<string, DecisionWord> = {
  EXECUTE: { badge: "EXECUTE", spoken: "execute" },
  NEEDS_APPROVAL: { badge: "NEEDS_APPROVAL", spoken: "needs approval" },
  DENY: { badge: "DENY", spoken: "deny" },
};

/** The verdict word for a Gateway decision (null or unknown gives a neutral word, not the raw value). */
export function decisionWord(decision: string | null): DecisionWord {
  if (decision !== null && Object.prototype.hasOwnProperty.call(DECISION_WORDS, decision)) {
    return DECISION_WORDS[decision];
  }
  return decision === null ? { badge: "NO DECISION", spoken: "no decision" } : { badge: "UNKNOWN", spoken: "unknown" };
}

/**
 * The Gateway reason codes (mirror of ReasonCode in services/agent/gateway/models.py).
 * If a code is added there, add it here too: the Record type below then forces a sentence.
 */
export const REASON_CODES = [
  "OK",
  "INVALID_REQUEST",
  "ORDER_NOT_FOUND",
  "DUPLICATE_ACTION",
  "REFUND_EXCEEDS_CAPTURED",
  "COD_NOT_PAID",
  "NOT_A_DUPLICATE_CHARGE",
  "AMOUNT_EXCEEDS_DUPLICATE",
  "NO_DELIVERY_EVENT",
  "CLAIM_WINDOW_EXPIRED",
  "NOT_PARTIAL_DELIVERY",
  "AMOUNT_EXCEEDS_UNDELIVERED",
  "RETRY_NOT_FAILED",
  "ALREADY_REFUNDED",
  "RETRY_NEW_DESTINATION",
  "OTP_VERIFIED_DELIVERY",
  "PRIOR_CLAIMS",
  "OVER_ACTION_LIMIT",
  "OVER_CUSTOMER_LIMIT_30D",
  "REASON_NEEDS_REVIEW",
  "AGENT_ESCALATION",
  "NOT_RETURNED_TO_ORIGIN",
  "GPS_MISMATCH",
  "REMEDY_ALREADY_EXISTS",
] as const;

export type ReasonCode = (typeof REASON_CODES)[number];

/** The rule line under the Gateway verdict: one plain sentence per code. */
export const REASON_SENTENCES: Record<ReasonCode, string> = {
  OK: "All checks passed.",
  INVALID_REQUEST: "The request was not valid, so the system did not act on it.",
  ORDER_NOT_FOUND: "The order was not found on this customer's account.",
  DUPLICATE_ACTION: "The same request already exists, so nothing new was created.",
  REFUND_EXCEEDS_CAPTURED: "The amount is more than was paid for this order.",
  COD_NOT_PAID: "This was a cash-on-delivery order and no payment was collected.",
  NOT_A_DUPLICATE_CHARGE: "The records do not show a duplicate charge.",
  AMOUNT_EXCEEDS_DUPLICATE: "The amount is more than the duplicate charge.",
  NO_DELIVERY_EVENT: "The records show no delivery for this order.",
  CLAIM_WINDOW_EXPIRED: "The claim was made after the time limit in the policy.",
  NOT_PARTIAL_DELIVERY: "The records do not show a partial delivery.",
  AMOUNT_EXCEEDS_UNDELIVERED: "The amount is more than the items that were not delivered.",
  RETRY_NOT_FAILED: "The refund has not failed, so it cannot be retried.",
  ALREADY_REFUNDED: "A refund for this order has already been started or completed.",
  RETRY_NEW_DESTINATION: "A retry to a new destination needs a person to check it.",
  OTP_VERIFIED_DELIVERY: "The delivery was confirmed with the customer's one-time code.",
  PRIOR_CLAIMS: "There are earlier claims on this account, so a person must review it.",
  OVER_ACTION_LIMIT: "The amount is above the automatic limit, so a person must review it.",
  OVER_CUSTOMER_LIMIT_30D: "The customer's 30-day total is above the automatic limit, so a person must review it.",
  REASON_NEEDS_REVIEW: "This kind of request always needs a person to review it.",
  AGENT_ESCALATION: "The assistant asked a person to look at this case.",
  NOT_RETURNED_TO_ORIGIN: "The records do not show the package returned to the seller.",
  GPS_MISMATCH: "The delivery location did not match the address, so a person must review it.",
  REMEDY_ALREADY_EXISTS: "A remedy for this order already exists.",
};

const UNKNOWN_REASON_SENTENCE = "The system applied one of its rules to this request.";

/** The rule line for a Gateway reason code. An unknown code gets a generic sentence. */
export function reasonSentence(code: string): string {
  return Object.prototype.hasOwnProperty.call(REASON_SENTENCES, code)
    ? REASON_SENTENCES[code as ReasonCode]
    : UNKNOWN_REASON_SENTENCE;
}

/** Plain words for why a refund or reshipment was requested (mirror of RequestReason in gateway/models.py). */
const REQUEST_REASON_LABELS: Record<string, string> = {
  NOT_RECEIVED: "Not received",
  DUPLICATE_CHARGE: "Duplicate charge",
  PARTIAL_DELIVERY: "Partial delivery",
  RETURNED_TO_ORIGIN: "Returned to the seller",
  OTHER: "Other",
};

/** The plain words for a request reason. An unknown or missing one gets a neutral word, never the raw value. */
export function requestReasonLabel(reason: string | null): string {
  if (reason !== null && Object.prototype.hasOwnProperty.call(REQUEST_REASON_LABELS, reason)) {
    return REQUEST_REASON_LABELS[reason];
  }
  return "Not stated";
}

/** The printed word for an approval status (PENDING, APPROVED, REJECTED). Never colour only. */
export function approvalStatusWord(status: string): string {
  if (status === "PENDING") return "WAITING";
  if (status === "APPROVED") return "APPROVED";
  if (status === "REJECTED") return "REJECTED";
  return "UNKNOWN";
}

export type EvidenceWordKind = "order" | "payment" | "refund" | "shipment" | "method";

const EVIDENCE_WORDS: Record<EvidenceWordKind, Record<string, string>> = {
  order: {
    PLACED: "placed",
    SHIPPED: "shipped",
    PARTIALLY_DELIVERED: "partly delivered",
    DELIVERED: "delivered",
    CANCELLED: "cancelled",
    RTO: "returned to the seller",
  },
  payment: { AUTHORIZED: "authorised", CAPTURED: "captured", FAILED: "failed", AUTO_REVERSED: "auto-reversed" },
  refund: { INITIATED: "started", PROCESSED: "processed", FAILED: "failed" },
  shipment: {
    CREATED: "created",
    IN_TRANSIT: "in transit",
    OUT_FOR_DELIVERY: "out for delivery",
    DELIVERED: "delivered",
    RTO: "returned to the seller",
  },
  method: { UPI: "UPI", CARD: "card", COD: "cash on delivery" },
};

const ORDER_STATUS_LABELS: Record<string, string> = {
  PLACED: "Placed",
  CONFIRMED: "Confirmed",
  SHIPPED: "Shipped",
  PARTIALLY_DELIVERED: "Partly delivered",
  DELIVERED: "Delivered",
  CANCELLED: "Cancelled",
  RTO: "Returned to seller",
};

/** A friendly status for the order list. An unknown status is never echoed raw. */
export function orderStatusLabel(status: string): string {
  return Object.prototype.hasOwnProperty.call(ORDER_STATUS_LABELS, status)
    ? ORDER_STATUS_LABELS[status]
    : "Status not recognised";
}

/** Plain words for a status or payment method stored in the evidence. An unknown value is never echoed. */
export function evidenceWord(kind: EvidenceWordKind, value: unknown): string {
  const words = EVIDENCE_WORDS[kind];
  return typeof value === "string" && Object.prototype.hasOwnProperty.call(words, value)
    ? words[value]
    : "not recognised";
}

const AUDIT_EVENT_LABELS: Record<string, string> = {
  PROPOSAL_RECEIVED: "Proposal received",
  PROPOSAL_REFUSED: "Proposal refused",
  GATEWAY_DECIDED: "Gateway decided",
  ACTION_DENIED: "Gateway denied the action",
  APPROVAL_REQUESTED: "Approval requested",
  APPROVAL_APPROVED: "Approved by a person",
  APPROVAL_REJECTED: "Denied by a person",
  APPROVAL_BLOCKED: "Approval blocked by the system rules",
  APPROVAL_REPEAT_IGNORED: "Repeated decision ignored",
  EXECUTION_QUEUED: "Execution queued",
  EXECUTION_SUCCEEDED: "Executed",
  EXECUTION_FAILED: "Execution failed",
  EXECUTION_SKIPPED: "Execution skipped",
  EXECUTION_UNKNOWN: "Execution result unknown",
  DUPLICATE_RETURNED: "Repeated request, earlier result returned",
  EVIDENCE_UNAVAILABLE: "Records could not be read",
};

/** A plain name for an audit event. An unknown event gets a neutral phrase, never the raw name. */
export function auditEventLabel(event: string): string {
  return Object.prototype.hasOwnProperty.call(AUDIT_EVENT_LABELS, event)
    ? AUDIT_EVENT_LABELS[event]
    : "Another recorded event";
}

const AUDIT_ACTORS: Record<string, string> = {
  agent: "Agent",
  gateway: "Gateway",
  executor: "Executor",
  ops: "Operator",
  system: "System",
};

/** Who caused an audit event, in plain words. */
export function auditActorWord(actor: string): string {
  return Object.prototype.hasOwnProperty.call(AUDIT_ACTORS, actor) ? AUDIT_ACTORS[actor] : "System";
}
