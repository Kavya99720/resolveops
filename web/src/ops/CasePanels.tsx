import type { RefObject } from "react";
import type { ApprovalDetail } from "../api/types";
import { actionLabel, approvalStatusWord, reasonSentence, requestReasonLabel } from "../labels";
import { formatRupees } from "../money";
import { auditRows, formatUtc, readEvidence } from "./opsFormat";

function Fact({ label, children }: { label: string; children: string }) {
  return (
    <div className="ops-fact">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

/** Panel 1: what the case is. Only fields the API returns; nothing is invented. */
export function CaseSummary({
  detail,
  headingRef,
}: {
  detail: ApprovalDetail;
  headingRef: RefObject<HTMLHeadingElement | null>;
}) {
  const amount = detail.amount_paise === null ? null : formatRupees(detail.amount_paise);
  return (
    <section className="ops-panel" aria-labelledby="ops-summary-title">
      <h2 id="ops-summary-title" className="ops-panel-title" ref={headingRef} tabIndex={-1}>
        Case summary
      </h2>
      <dl className="ops-facts">
        <Fact label="Case">{`#${detail.approval_id}`}</Fact>
        <Fact label="Customer id">{String(detail.customer_id)}</Fact>
        <Fact label="Order">{detail.order_id ?? "No order"}</Fact>
        <Fact label="Requested action">{actionLabel(detail.action_type)}</Fact>
        <Fact label="Amount">{amount ?? "No amount"}</Fact>
        <Fact label="Reason">{requestReasonLabel(detail.reason)}</Fact>
        <Fact label="Requested">{formatUtc(detail.requested_at) ?? "Unknown time"}</Fact>
        <Fact label="Status">{approvalStatusWord(detail.status)}</Fact>
        {detail.decided_by ? <Fact label="Decided by">{detail.decided_by}</Fact> : null}
        {detail.decided_at ? <Fact label="Decided">{formatUtc(detail.decided_at) ?? "Unknown time"}</Fact> : null}
      </dl>
      <h3 className="ops-subtitle">Flagged because</h3>
      {detail.reason_codes.length === 0 ? (
        <p className="ops-note">No reason was recorded.</p>
      ) : (
        <ul className="ops-list">
          {detail.reason_codes.map((code, index) => (
            <li key={index}>{reasonSentence(code)}</li>
          ))}
        </ul>
      )}
      {detail.case_summary ? <p className="ops-text">{detail.case_summary}</p> : null}
    </section>
  );
}

/** Panel 2a: the stored evidence, as plain rows. */
export function EvidencePanel({ evidence }: { evidence: Record<string, unknown> | null }) {
  const rows = readEvidence(evidence);
  return (
    <section className="ops-panel" aria-labelledby="ops-evidence-title">
      <h2 id="ops-evidence-title" className="ops-panel-title">
        Evidence from the records
      </h2>
      {rows.length === 0 ? (
        <p className="ops-note">No evidence was stored for this case.</p>
      ) : (
        <dl className="ops-facts">
          {rows.map((row, index) => (
            <Fact key={index} label={row.label}>
              {row.value}
            </Fact>
          ))}
        </dl>
      )}
    </section>
  );
}

/** Panel 2b: the audit history so far. */
export function AuditPanel({ audit }: { audit: ApprovalDetail["audit"] }) {
  const rows = auditRows(audit);
  return (
    <section className="ops-panel" aria-labelledby="ops-audit-title">
      <h2 id="ops-audit-title" className="ops-panel-title">
        Audit trail so far
      </h2>
      {rows.length === 0 ? (
        <p className="ops-note">No audit entries yet.</p>
      ) : (
        <ol className="ops-audit">
          {rows.map((row) => (
            <li key={row.id} className="ops-audit-row">
              <span className="ops-audit-time">{row.time ?? "Unknown time"}</span>
              <span className="ops-audit-text">
                {`${row.actor}: ${row.text}`}
                {row.details.map((line, index) => (
                  <span className="ops-audit-detail" key={index}>
                    {line}
                  </span>
                ))}
              </span>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
