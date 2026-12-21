import type { RefObject } from "react";
import type { ApprovalDetail } from "../api/types";
import { approvalStatusWord } from "../labels";
import { formatRupees } from "../money";
import { decisionMessage } from "./decisionMessage";
import { opsErrorMessage } from "./opsErrors";
import { formatUtc } from "./opsFormat";
import { MAX_NOTE_LENGTH } from "./opsState";
import type { DecisionState } from "./opsState";

export interface DecisionPanelProps {
  detail: ApprovalDetail;
  decision: DecisionState;
  note: string;
  operator: string;
  /** False for a viewer: the case is shown but the decision controls are not. Defaults to true. */
  canDecide?: boolean;
  onNote: (text: string) => void;
  onAskApprove: () => void;
  onCancel: () => void;
  onConfirmApprove: () => void;
  onDeny: () => void;
  resultRef: RefObject<HTMLDivElement | null>;
  cancelRef: RefObject<HTMLButtonElement | null>;
}

/** Panel 3: the operator's decision. Approve needs a second click; every control is off while a request runs. */
export function DecisionPanel(props: DecisionPanelProps) {
  const { detail, decision, note, operator, resultRef, cancelRef } = props;
  const canDecide = props.canDecide ?? true;
  const running = decision.phase === "running";
  const locked = running || decision.phase === "done"; // a finished decision waits for the reloaded case
  const waiting = detail.status === "PENDING";
  const amount = detail.amount_paise === null ? null : formatRupees(detail.amount_paise);
  const result = decision.phase === "done" ? decisionMessage(decision.kind, decision.result) : null;

  return (
    <section className="ops-panel" aria-labelledby="ops-decision-title">
      <h2 id="ops-decision-title" className="ops-panel-title">
        Your decision
      </h2>
      <div>
        <span className="verdict-badge">{approvalStatusWord(detail.status)}</span>
      </div>

      {result ? (
        <div className="ops-result" role="status" tabIndex={-1} ref={resultRef}>
          <p>{result.text}</p>
          {result.lines.map((line, index) => (
            <p key={index}>{line}</p>
          ))}
        </div>
      ) : null}
      {decision.phase === "error" ? (
        <div className="ops-result ops-result-error" role="alert" tabIndex={-1} ref={resultRef}>
          <p>{opsErrorMessage(decision.error, "decision")}</p>
        </div>
      ) : null}

      {waiting && !canDecide ? (
        <p className="ops-note" role="status">
          Your role is viewer: you can read this case but not approve or deny it.
        </p>
      ) : waiting ? (
        <>
          <p className="ops-note">
            Approving sends this through the Gateway again with the same idempotency key. This screen cannot move money by
            itself, and approving twice cannot pay twice.
          </p>
          <label htmlFor="ops-note">Note for the audit log</label>
          <input
            id="ops-note"
            type="text"
            value={note}
            maxLength={MAX_NOTE_LENGTH}
            placeholder="Reason for your decision"
            disabled={running}
            onChange={(event) => props.onNote(event.target.value)}
          />
          {decision.phase === "confirming" ? (
            <div className="ops-confirm" role="group" aria-label="Confirm approval">
              <p>
                {`Approve ${amount ?? "this request"}${detail.order_id ? ` for order ${detail.order_id}` : ""}? This runs the Gateway again and can move money.`}
              </p>
              <div className="ops-buttons">
                <button type="button" className="btn-primary" onClick={props.onConfirmApprove}>
                  Yes, approve
                </button>
                <button type="button" className="btn-secondary" ref={cancelRef} onClick={props.onCancel}>
                  Cancel
                </button>
              </div>
            </div>
          ) : (
            <div className="ops-buttons">
              <button type="button" className="btn-primary" disabled={locked} onClick={props.onAskApprove}>
                {amount ? `Approve ${amount}` : "Approve"}
              </button>
              <button type="button" className="btn-secondary" disabled={locked} onClick={props.onDeny}>
                Deny
              </button>
            </div>
          )}
          {running ? (
            <p className="ops-note" role="status">
              Sending your decision…
            </p>
          ) : null}
        </>
      ) : (
        <>
          <p className="ops-text">This case is already decided.</p>
          {detail.decided_by ? (
            <p className="ops-note">{`By ${detail.decided_by}${detail.decided_at ? ` on ${formatUtc(detail.decided_at) ?? "an unknown time"}` : ""}.`}</p>
          ) : null}
          {detail.note ? <p className="ops-note">{`Note: ${detail.note}`}</p> : null}
        </>
      )}
      <p className="ops-note">{`Signed in as operator: ${operator}. Your name is written into the audit log.`}</p>
    </section>
  );
}
