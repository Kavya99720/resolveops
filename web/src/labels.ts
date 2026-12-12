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
