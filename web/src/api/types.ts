/** Types that mirror the Agent API responses (services/agent/api/schemas.py). Money is integer paise. */

export interface Session {
  session_id: string;
  customer_id: number;
}

export interface TraceLookup {
  /** The raw tool name. Show it through toolLabel(); the raw name may only be a tooltip. */
  tool: string;
  status: string;
}

export interface TraceProposal {
  action_type: string;
  reason: string | null;
  order_id: string | null;
  amount_paise: number | null;
}

export interface TraceGateway {
  decision: string | null;
  reason_codes: string[];
  outcome_kind: string;
  action_status: string | null;
  auto_limit_paise: number | null;
}

export interface Trace {
  ended_reason: string;
  llm_calls: number;
  tool_steps: number;
  latency_ms: number;
  promise_replaced: boolean;
  lookups: TraceLookup[];
  proposal: TraceProposal | null;
  gateway: TraceGateway | null;
  audit_written: boolean;
}

export interface MessageReply {
  reply: string;
  ended_reason: string;
  /** Code-written lines from the customer's own records. The model writes none of it. */
  evidence: string[];
  /** null when the server has AGENT_TRACE_ENABLED switched off. */
  trace: Trace | null;
}

/** One of the customer's own orders (GET /api/sessions/{id}/orders). Code-written, no model text. */
export interface OrderRow {
  order_id: string;
  status: string;
  placed_on: string;
  /** Rupee text, for example "Rs 1,299". */
  total: string;
  /** What was ordered, or null when the order's detail could not be read. */
  summary: string | null;
  /** The first item's name, or null when the detail could not be read. */
  item_name: string | null;
}

export type ApprovalStatusFilter = "pending" | "approved" | "rejected" | "all";

export interface ApprovalSummary {
  approval_id: number;
  status: string;
  requested_at: string;
  decided_at: string | null;
  decided_by: string | null;
  action_request_id: number;
  customer_id: number;
  action_type: string;
  order_id: string | null;
  amount_paise: number | null;
  amount: string | null;
  reason: string | null;
  reason_codes: string[];
  action_status: string;
}

export interface AuditEntry {
  id: number;
  ts: string;
  actor: string;
  event: string;
  entity: string;
  action_request_id: number | null;
  session_id: string | null;
  turn_id: string | null;
  customer_id: number | null;
  payload: Record<string, unknown>;
}

export interface ApprovalDetail extends ApprovalSummary {
  case_summary: string | null;
  note: string | null;
  evidence: Record<string, unknown> | null;
  audit: AuditEntry[];
}

export interface DecisionResult {
  approval_id: number;
  approval_status: string;
  action_status: string;
  already_decided: boolean;
  blocked: boolean;
  outcome_kind: string;
  reason_codes: string[];
  message: string;
}

export type OperatorRole = "viewer" | "approver";

/**
 * The signed-in operator: the session token, the username and the role the server reported. The screen keeps
 * it in memory only (never storage, never a cookie) and passes it in on every ops call.
 */
export interface OpsAuth {
  token: string;
  user: string;
  role: OperatorRole;
  /** When the server will end this sign-in (ISO time). */
  expiresAt: string;
}
