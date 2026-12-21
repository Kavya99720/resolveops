import { useEffect, useReducer, useRef } from "react";
import type { ApprovalStatusFilter, OpsAuth } from "../api/types";
import { opsErrorMessage } from "./opsErrors";
import { AuditPanel, CaseSummary, EvidencePanel } from "./CasePanels";
import { DecisionPanel } from "./DecisionPanel";
import type { DecisionKind } from "./decisionMessage";
import { loadDetail, loadQueue, submitDecision } from "./opsActions";
import type { OpsClient } from "./opsActions";
import { canDecide, initialOpsState, opsReducer } from "./opsState";
import { QueuePanel } from "./QueuePanel";

export interface OpsConsoleProps {
  client: OpsClient;
  auth: OpsAuth;
  onSignOut: () => void;
  /** The server rejected the key: the owner of the key clears it and shows the sign-in form again. */
  onAuthLost: () => void;
}

/**
 * The signed-in operator screen: queue on the left, then the case summary, the evidence with the audit
 * history, and the decision. The key is only handed to the client; it is never shown.
 */
export function OpsConsole({ client, auth, onSignOut, onAuthLost }: OpsConsoleProps) {
  const [state, dispatch] = useReducer(opsReducer, undefined, initialOpsState);
  const seqs = useRef({ list: 0, detail: 0 });
  const decisionInFlight = useRef(false);
  const focusSummary = useRef(false);
  const summaryRef = useRef<HTMLHeadingElement | null>(null);
  const resultRef = useRef<HTMLDivElement | null>(null);
  const cancelRef = useRef<HTMLButtonElement | null>(null);
  const callbacks = { dispatch, onAuthLost };

  function refreshList(filter: ApprovalStatusFilter) {
    seqs.current.list += 1;
    const seq = seqs.current.list;
    dispatch({ type: "listLoading", seq });
    void loadQueue(client, auth, filter, seq, callbacks);
  }

  function refreshDetail(approvalId: number, resetToLoading: boolean) {
    seqs.current.detail += 1;
    const seq = seqs.current.detail;
    dispatch(resetToLoading ? { type: "select", id: approvalId, seq } : { type: "detailRefresh", seq });
    void loadDetail(client, auth, approvalId, seq, callbacks);
  }

  useEffect(() => {
    refreshList("pending");
  }, []);

  useEffect(() => {
    if (state.detail.phase === "ready" && focusSummary.current) {
      focusSummary.current = false;
      summaryRef.current?.focus(); // after picking a case, land on its summary
    }
  }, [state.detail]);

  useEffect(() => {
    const phase = state.decision.phase;
    if (phase === "done" || phase === "error") resultRef.current?.focus();
    if (phase === "confirming") cancelRef.current?.focus(); // the safer button first
  }, [state.decision.phase]);

  function onFilter(filter: ApprovalStatusFilter) {
    seqs.current.list += 1;
    const seq = seqs.current.list;
    dispatch({ type: "filter", filter, seq });
    void loadQueue(client, auth, filter, seq, callbacks);
  }

  function onSelect(approvalId: number) {
    focusSummary.current = true;
    refreshDetail(approvalId, true);
  }

  async function runDecision(kind: DecisionKind) {
    if (decisionInFlight.current || state.detail.phase !== "ready" || !canDecide(state, kind)) return;
    decisionInFlight.current = true;
    const approvalId = state.detail.detail.approval_id;
    dispatch({ type: "decide", kind });
    const answered = await submitDecision(client, auth, approvalId, kind, state.note, callbacks);
    decisionInFlight.current = false;
    if (answered) {
      refreshList(state.filter);
      refreshDetail(approvalId, false);
    }
  }

  const waitingCount =
    state.filter === "pending" && state.list.phase === "ready" ? ` (${state.list.items.length} waiting)` : "";

  return (
    <div className="ops">
      <div className="ops-bar">
        <span className="ops-bar-title">{`Operator console · approval queue${waitingCount}`}</span>
        <span className="ops-bar-user">{`Signed in as operator: ${auth.user} (${auth.role})`}</span>
        <button type="button" className="btn-secondary btn-small" onClick={onSignOut}>
          Sign out
        </button>
      </div>
      <div className="ops-layout">
        <QueuePanel
          filter={state.filter}
          list={state.list}
          selectedId={state.selectedId}
          onFilter={onFilter}
          onRefresh={() => refreshList(state.filter)}
          onSelect={onSelect}
        />
        <div className="ops-case">
          {state.detail.phase === "none" ? <p className="ops-note">Select a case from the queue.</p> : null}
          {state.detail.phase === "loading" ? (
            <p className="ops-note" role="status">
              Loading the case…
            </p>
          ) : null}
          {state.detail.phase === "error" ? (
            <div className="ops-error-box" role="alert">
              <p className="ops-error">{opsErrorMessage(state.detail.error, "detail")}</p>
              {state.selectedId !== null ? (
                <button
                  type="button"
                  className="btn-secondary btn-small"
                  onClick={() => state.selectedId !== null && refreshDetail(state.selectedId, true)}
                >
                  Try again
                </button>
              ) : null}
            </div>
          ) : null}
          {state.detail.phase === "ready" ? (
            <div className="ops-panels">
              <CaseSummary detail={state.detail.detail} headingRef={summaryRef} />
              <div className="ops-mid">
                <EvidencePanel evidence={state.detail.detail.evidence} />
                <AuditPanel audit={state.detail.detail.audit} />
              </div>
              <DecisionPanel
                detail={state.detail.detail}
                decision={state.decision}
                note={state.note}
                operator={auth.user}
                canDecide={auth.role === "approver"}
                onNote={(text) => dispatch({ type: "note", text })}
                onAskApprove={() => dispatch({ type: "askApprove" })}
                onCancel={() => dispatch({ type: "cancelConfirm" })}
                onConfirmApprove={() => void runDecision("approve")}
                onDeny={() => void runDecision("deny")}
                resultRef={resultRef}
                cancelRef={cancelRef}
              />
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
