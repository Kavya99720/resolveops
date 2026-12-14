import type { AuditEntry } from "../api/types";
import {
  actionLabel,
  auditActorWord,
  auditEventLabel,
  evidenceWord,
  reasonSentence,
  requestReasonLabel,
} from "../labels";
import { formatRupees } from "../money";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const HAS_ZONE = /(?:Z|[+-]\d{2}:?\d{2})$/i;

/**
 * A stored time as an absolute date and time in UTC, for example "20 Nov 2026, 12:00 UTC".
 * There is no relative age on purpose: the demo server runs on a fixed clock, so "5 min ago" would be wrong.
 * A time without a zone is read as UTC. Anything that is not a time gives null.
 */
export function formatUtc(value: unknown): string | null {
  if (typeof value !== "string" || value.trim() === "") return null;
  const text = value.trim();
  const date = new Date(HAS_ZONE.test(text) ? text : `${text}Z`);
  if (Number.isNaN(date.getTime())) return null;
  const hours = String(date.getUTCHours()).padStart(2, "0");
  const minutes = String(date.getUTCMinutes()).padStart(2, "0");
  return `${date.getUTCDate()} ${MONTHS[date.getUTCMonth()]} ${date.getUTCFullYear()}, ${hours}:${minutes} UTC`;
}

type Rec = Record<string, unknown>;

const isRec = (value: unknown): value is Rec => typeof value === "object" && value !== null && !Array.isArray(value);
const text = (value: unknown): string | null => (typeof value === "string" && value.trim() !== "" ? value : null);
const whole = (value: unknown): number | null =>
  typeof value === "number" && Number.isSafeInteger(value) ? value : null;
const rupees = (value: unknown): string | null => {
  const paise = whole(value);
  return paise === null ? null : formatRupees(paise);
};
const present = (parts: Array<string | null>): string[] => parts.filter((part): part is string => part !== null);

export interface EvidenceRow {
  label: string;
  value: string;
}

/** An earlier remedy arrives as a pair [action, reason] (a tuple on the server) or as an object. */
function remedyText(item: unknown): string | null {
  let action: string | null = null;
  let reason: string | null = null;
  if (Array.isArray(item)) {
    action = text(item[0]);
    reason = text(item[1]);
  } else if (isRec(item)) {
    action = text(item.action_type);
    reason = text(item.reason);
  }
  if (action === null) return null;
  return reason === null ? actionLabel(action) : `${actionLabel(action)} (${requestReasonLabel(reason).toLowerCase()})`;
}

/**
 * The stored evidence as plain rows. The evidence is a free-form dictionary, so this picks only the keys it
 * knows, checks their types, and ignores everything else (for example the idempotency keys). It never throws.
 */
export function readEvidence(input: unknown): EvidenceRow[] {
  if (!isRec(input)) return [];
  const raw: Rec = input;
  const rows: EvidenceRow[] = [];

  if (isRec(raw.order)) {
    const order = raw.order;
    const parts = present([
      text(order.id),
      order.status === undefined ? null : evidenceWord("order", order.status),
      order.payment_method === undefined ? null : evidenceWord("method", order.payment_method),
      rupees(order.total_paise),
    ]);
    if (parts.length > 0) rows.push({ label: "Order", value: parts.join(" · ") });
  }

  if (Array.isArray(raw.items)) {
    raw.items.forEach((item, index) => {
      if (!isRec(item)) return;
      const sku = text(item.sku);
      const qty = whole(item.qty);
      const price = rupees(item.unit_price_paise);
      const shipment = item.shipment_status === null ? "not shipped yet" : item.shipment_status === undefined ? null : evidenceWord("shipment", item.shipment_status);
      const parts = present([
        sku === null ? null : qty === null ? sku : `${sku} × ${qty}`,
        price === null ? null : `${price} each`,
        shipment,
      ]);
      if (parts.length > 0) rows.push({ label: `Item ${index + 1}`, value: parts.join(" · ") });
    });
  }

  const moneyList = (key: "payments" | "refunds", noun: string, kind: "payment" | "refund", timeKey: string, none: string) => {
    const entries = raw[key];
    if (!Array.isArray(entries)) return;
    if (entries.length === 0) {
      rows.push({ label: none, value: "none" });
      return;
    }
    entries.forEach((entry, index) => {
      if (!isRec(entry)) return;
      const parts = present([
        rupees(entry.amount_paise),
        entry.status === undefined ? null : evidenceWord(kind, entry.status),
        formatUtc(entry[timeKey]),
      ]);
      if (parts.length > 0) rows.push({ label: `${noun} ${index + 1}`, value: parts.join(" · ") });
    });
  };
  moneyList("payments", "Payment", "payment", "at", "Payments");
  moneyList("refunds", "Refund", "refund", "initiated_at", "Refunds so far");

  if (Array.isArray(raw.shipment_events)) {
    rows.push({ label: "Shipment events", value: `${raw.shipment_events.length} recorded` });
  }
  const autoTotal = rupees(raw.auto_executed_refund_total_30d_paise);
  if (autoTotal !== null) rows.push({ label: "Refunded automatically, last 30 days", value: autoTotal });
  const priorClaims = whole(raw.prior_not_received_claims_90d);
  if (priorClaims !== null) rows.push({ label: "Earlier not-received claims, 90 days", value: String(priorClaims) });

  if (Array.isArray(raw.active_remedies)) {
    const remedies = raw.active_remedies.map(remedyText).filter((value): value is string => value !== null);
    if (remedies.length === 0) rows.push({ label: "Earlier remedies on this order", value: "none" });
    remedies.forEach((value, index) => rows.push({ label: `Earlier remedy ${index + 1}`, value }));
  }
  return rows;
}

export interface AuditRow {
  id: number;
  time: string | null;
  actor: string;
  text: string;
  details: string[];
}

/** Only these payload keys are read: reason_codes (as sentences), amount_paise and decided_by. The rest is ignored. */
function auditDetails(payload: unknown): string[] {
  if (!isRec(payload)) return [];
  const details: string[] = [];
  if (Array.isArray(payload.reason_codes)) {
    for (const code of payload.reason_codes) {
      if (typeof code === "string") details.push(reasonSentence(code));
    }
  }
  const amount = rupees(payload.amount_paise);
  if (amount !== null) details.push(`Amount ${amount}`);
  const by = text(payload.decided_by);
  if (by !== null && by.length <= 60) details.push(`By ${by}`);
  return details;
}

/** The audit history as plain rows, in the order the server sent them. */
export function auditRows(entries: AuditEntry[]): AuditRow[] {
  return entries.map((entry) => ({
    id: entry.id,
    time: formatUtc(entry.ts),
    actor: auditActorWord(entry.actor),
    text: auditEventLabel(entry.event),
    details: auditDetails(entry.payload),
  }));
}
