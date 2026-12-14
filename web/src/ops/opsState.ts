import type { ApiError } from "../api/errors";
import type { ApprovalDetail, ApprovalStatusFilter, ApprovalSummary, DecisionResult } from "../api/types";
import type { DecisionKind } from "./decisionMessage";

export const MAX_NOTE_LENGTH = 500;

export type ListState =
  | { phase: "loading" }
  | { phase: "ready"; items: ApprovalSummary[]; refreshing: boolean }
  | { phase: "error"; error: ApiError };

export type DetailState =
  | { phase: "none" }
  | { phase: "loading" }
  | { phase: "ready"; detail: ApprovalDetail }
  | { phase: "error"; error: ApiError };

export type DecisionState =
  | { phase: "idle" }
  | { phase: "confirming" } // Approve was clicked; waiting for "Yes, approve" or "Cancel"
  | { phase: "running"; kind: DecisionKind }
  | { phase: "done"; kind: DecisionKind; result: DecisionResult }
  | { phase: "error"; kind: DecisionKind; error: ApiError };

export interface OpsState {
  filter: ApprovalStatusFilter;
  list: ListState;
  /** Answers that carry an older number are dropped (the operator clicked on, or refreshed, in the meantime). */
  listSeq: number;
  selectedId: number | null;
  detail: DetailState;
  detailSeq: number;
  note: string;
  decision: DecisionState;
}

export type OpsAction =
  | { type: "filter"; filter: ApprovalStatusFilter; seq: number }
  | { type: "listLoading"; seq: number }
  | { type: "listLoaded"; seq: number; items: ApprovalSummary[] }
  | { type: "listFailed"; seq: number; error: ApiError }
  | { type: "select"; id: number; seq: number }
  | { type: "detailRefresh"; seq: number }
  | { type: "detailLoaded"; seq: number; detail: ApprovalDetail }
  | { type: "detailFailed"; seq: number; error: ApiError }
  | { type: "note"; text: string }
  | { type: "askApprove" }
  | { type: "cancelConfirm" }
  | { type: "decide"; kind: DecisionKind }
  | { type: "decided"; result: DecisionResult }
  | { type: "decideFailed"; error: ApiError };

export function initialOpsState(): OpsState {
  return {
    filter: "pending",
    list: { phase: "loading" },
    listSeq: 0,
    selectedId: null,
    detail: { phase: "none" },
    detailSeq: 0,
    note: "",
    decision: { phase: "idle" },
  };
}

function pendingDetail(state: OpsState): boolean {
  return state.detail.phase === "ready" && state.detail.detail.status === "PENDING";
}

/**
 * Whether a decision may start now. Deny needs a waiting case and no running request.
 * Approve also needs the confirmation step first. The reducer and the click handler both use this,
 * so a second click while a request runs can never start a second request.
 */
export function canDecide(state: OpsState, kind: DecisionKind): boolean {
  if (!pendingDetail(state)) return false;
  const phase = state.decision.phase;
  if (kind === "approve") return phase === "confirming";
  return phase === "idle" || phase === "error";
}

/** The operator screen state machine (pure, so it is easy to test). */
export function opsReducer(state: OpsState, action: OpsAction): OpsState {
  switch (action.type) {
    case "filter":
      return {
        ...state,
        filter: action.filter,
        list: { phase: "loading" },
        listSeq: action.seq,
        selectedId: null,
        detail: { phase: "none" },
        note: "",
        decision: { phase: "idle" },
      };
    case "listLoading":
      return {
        ...state,
        listSeq: action.seq,
        list: state.list.phase === "ready" ? { ...state.list, refreshing: true } : { phase: "loading" },
      };
    case "listLoaded":
      if (action.seq !== state.listSeq) return state;
      return { ...state, list: { phase: "ready", items: action.items, refreshing: false } };
    case "listFailed":
      if (action.seq !== state.listSeq) return state;
      return { ...state, list: { phase: "error", error: action.error } };
    case "select":
      return {
        ...state,
        selectedId: action.id,
        detail: { phase: "loading" },
        detailSeq: action.seq,
        note: "",
        decision: { phase: "idle" },
      };
    case "detailRefresh":
      return { ...state, detailSeq: action.seq };
    case "detailLoaded":
      if (action.seq !== state.detailSeq) return state;
      return { ...state, detail: { phase: "ready", detail: action.detail } };
    case "detailFailed":
      if (action.seq !== state.detailSeq) return state;
      return { ...state, detail: { phase: "error", error: action.error } };
    case "note":
      if (state.decision.phase === "running") return state;
      return { ...state, note: action.text.slice(0, MAX_NOTE_LENGTH) };
    case "askApprove":
      if (!pendingDetail(state)) return state;
      if (state.decision.phase !== "idle" && state.decision.phase !== "error") return state;
      return { ...state, decision: { phase: "confirming" } };
    case "cancelConfirm":
      if (state.decision.phase !== "confirming") return state;
      return { ...state, decision: { phase: "idle" } };
    case "decide":
      if (!canDecide(state, action.kind)) return state;
      return { ...state, decision: { phase: "running", kind: action.kind } };
    case "decided":
      if (state.decision.phase !== "running") return state;
      return { ...state, decision: { phase: "done", kind: state.decision.kind, result: action.result } };
    case "decideFailed":
      if (state.decision.phase !== "running") return state;
      return { ...state, decision: { phase: "error", kind: state.decision.kind, error: action.error } };
  }
}
