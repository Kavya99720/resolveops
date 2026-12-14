import type { ApprovalDetail, ApprovalSummary, DecisionResult } from "../api/types";

/** Fictional test data for the operator screen tests (not imported by the app). */

export const KEY = "SENTINEL-OPS-KEY-8f3a91";

export function summary(overrides: Partial<ApprovalSummary> = {}): ApprovalSummary {
  return {
    approval_id: 12,
    status: "PENDING",
    requested_at: "2026-11-20T12:00:00Z",
    decided_at: null,
    decided_by: null,
    action_request_id: 7,
    customer_id: 3,
    action_type: "REQUEST_REFUND",
    order_id: "DM-60112",
    amount_paise: 249900,
    amount: "Rs 2,499",
    reason: "DUPLICATE_CHARGE",
    reason_codes: ["OVER_ACTION_LIMIT"],
    action_status: "PENDING_APPROVAL",
    ...overrides,
  };
}

export function detail(overrides: Partial<ApprovalDetail> = {}): ApprovalDetail {
  return {
    ...summary(),
    case_summary: "The customer reports a double charge.",
    note: null,
    evidence: {
      order: { id: "DM-60112", customer_id: 3, payment_method: "UPI", total_paise: 249900, status: "DELIVERED" },
      items: [{ sku: "SKU-EARBUDS", qty: 1, unit_price_paise: 249900, shipment_status: "DELIVERED" }],
      payments: [
        { id: 1, amount_paise: 249900, status: "CAPTURED", at: "2026-11-20T10:02:00Z" },
        { id: 2, amount_paise: 249900, status: "CAPTURED", at: "2026-11-20T10:03:00Z" },
      ],
      refunds: [],
      shipment_events: [{ type: "DELIVERED", at: "2026-11-19T09:00:00Z" }],
      auto_executed_refund_total_30d_paise: 0,
      prior_not_received_claims_90d: 0,
      existing_idempotency_keys: ["SECRET-IDEMPOTENCY-KEY"],
      active_remedies: [],
    },
    audit: [
      {
        id: 1,
        ts: "2026-11-20T12:00:00Z",
        actor: "gateway",
        event: "GATEWAY_DECIDED",
        entity: "action_request:7",
        action_request_id: 7,
        session_id: "sess-hidden-123",
        turn_id: null,
        customer_id: 3,
        payload: { reason_codes: ["OVER_ACTION_LIMIT"], internal_detail: "HIDDEN-PAYLOAD" },
      },
    ],
    ...overrides,
  };
}

export function decisionResult(overrides: Partial<DecisionResult> = {}): DecisionResult {
  return {
    approval_id: 12,
    approval_status: "APPROVED",
    action_status: "EXECUTED",
    already_decided: false,
    blocked: false,
    outcome_kind: "REFUND_INITIATED",
    reason_codes: ["OK"],
    message: "SERVER-TEXT-MUST-NOT-SHOW",
    ...overrides,
  };
}
