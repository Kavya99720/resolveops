import type { ApiError } from "../api/errors";
import type { ApprovalStatusFilter } from "../api/types";
import { actionLabel, approvalStatusWord, reasonSentence } from "../labels";
import { formatRupees } from "../money";
import { opsErrorMessage } from "./opsErrors";
import { formatUtc } from "./opsFormat";
import type { ListState } from "./opsState";

const FILTERS: { value: ApprovalStatusFilter; label: string }[] = [
  { value: "pending", label: "Waiting" },
  { value: "approved", label: "Approved" },
  { value: "rejected", label: "Rejected" },
  { value: "all", label: "All" },
];

export interface QueuePanelProps {
  filter: ApprovalStatusFilter;
  list: ListState;
  selectedId: number | null;
  onFilter: (filter: ApprovalStatusFilter) => void;
  onRefresh: () => void;
  onSelect: (approvalId: number) => void;
}

/** The approval queue. It is only reloaded by the Refresh button, a filter change or a decision (no polling). */
export function QueuePanel({ filter, list, selectedId, onFilter, onRefresh, onSelect }: QueuePanelProps) {
  const busy = list.phase === "loading" || (list.phase === "ready" && list.refreshing);
  return (
    <section className="ops-queue" aria-labelledby="ops-queue-title">
      <h2 id="ops-queue-title" className="ops-panel-title">
        Approval queue
      </h2>
      <div className="ops-queue-controls">
        <label htmlFor="ops-filter">Show</label>
        <select
          id="ops-filter"
          value={filter}
          onChange={(event) => onFilter(event.target.value as ApprovalStatusFilter)}
        >
          {FILTERS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
        <button type="button" className="btn-secondary btn-small" onClick={onRefresh} disabled={busy}>
          Refresh
        </button>
      </div>
      {list.phase === "loading" ? (
        <p className="ops-note" role="status">
          Loading the queue…
        </p>
      ) : null}
      {list.phase === "error" ? <QueueError error={list.error} onRetry={onRefresh} /> : null}
      {list.phase === "ready" && list.items.length === 0 ? (
        <p className="ops-note">{filter === "pending" ? "No cases are waiting." : "No cases found."}</p>
      ) : null}
      {list.phase === "ready" && list.items.length > 0 ? (
        <ul className="ops-queue-list">
          {list.items.map((item) => {
            const amount = item.amount_paise === null ? null : formatRupees(item.amount_paise);
            const selected = item.approval_id === selectedId;
            return (
              <li key={item.approval_id}>
                <button
                  type="button"
                  className="queue-row"
                  aria-current={selected ? "true" : undefined}
                  onClick={() => onSelect(item.approval_id)}
                >
                  <span className="queue-row-title">{`Case #${item.approval_id} · ${actionLabel(item.action_type)}`}</span>
                  <span className="queue-row-meta">
                    {`${item.order_id ?? "No order"}${amount === null ? "" : ` · ${amount}`}`}
                  </span>
                  {item.reason_codes.map((code, index) => (
                    <span className="queue-row-reason" key={index}>
                      {reasonSentence(code)}
                    </span>
                  ))}
                  <span className="queue-row-meta">{`Requested ${formatUtc(item.requested_at) ?? "at an unknown time"}`}</span>
                  {filter !== "pending" ? (
                    <span className="queue-row-status">{approvalStatusWord(item.status)}</span>
                  ) : null}
                </button>
              </li>
            );
          })}
        </ul>
      ) : null}
    </section>
  );
}

function QueueError({ error, onRetry }: { error: ApiError; onRetry: () => void }) {
  return (
    <div className="ops-error-box" role="alert">
      <p className="ops-error">{opsErrorMessage(error, "queue")}</p>
      <button type="button" className="btn-secondary btn-small" onClick={onRetry}>
        Try again
      </button>
    </div>
  );
}
