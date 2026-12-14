import { describe, expect, it } from "vitest";
import type { AuditEntry } from "../api/types";
import {
  actionLabel,
  approvalStatusWord,
  auditActorWord,
  auditEventLabel,
  evidenceWord,
  reasonSentence,
  requestReasonLabel,
} from "../labels";
import { detail } from "./fixtures";
import { auditRows, formatUtc, readEvidence } from "./opsFormat";

describe("formatUtc", () => {
  it("writes the stored time as an absolute date and time with UTC, never as an age", () => {
    expect(formatUtc("2026-11-20T12:00:00Z")).toBe("20 Nov 2026, 12:00 UTC");
    expect(formatUtc("2026-11-05T09:05:00+00:00")).toBe("5 Nov 2026, 09:05 UTC");
  });

  it("reads a time without a zone as UTC, and converts an offset to UTC", () => {
    expect(formatUtc("2026-11-20T12:00:00")).toBe("20 Nov 2026, 12:00 UTC");
    expect(formatUtc("2026-11-20T17:30:00+05:30")).toBe("20 Nov 2026, 12:00 UTC");
    expect(formatUtc("2026-11-20T12:00:00.123456")).toBe("20 Nov 2026, 12:00 UTC");
  });

  it("does not depend on the real date (no 'ago' text ever)", () => {
    expect(formatUtc("2020-01-01T00:00:00Z")).toBe("1 Jan 2020, 00:00 UTC");
    expect(formatUtc("2026-11-20T12:00:00Z")).not.toMatch(/ago|now|yesterday/i);
  });

  it("gives null for anything that is not a time", () => {
    for (const bad of ["", "   ", "tomorrow", "2026-13-45", null, undefined, 12, {}]) {
      expect(formatUtc(bad)).toBeNull();
    }
  });
});

describe("readEvidence", () => {
  it("turns the stored evidence into plain rows with friendly words and Rs amounts", () => {
    const rows = readEvidence(detail().evidence);
    expect(rows).toContainEqual({ label: "Order", value: "DM-60112 · delivered · UPI · Rs 2,499" });
    expect(rows).toContainEqual({ label: "Item 1", value: "SKU-EARBUDS × 1 · Rs 2,499 each · delivered" });
    expect(rows).toContainEqual({ label: "Payment 1", value: "Rs 2,499 · captured · 20 Nov 2026, 10:02 UTC" });
    expect(rows).toContainEqual({ label: "Payment 2", value: "Rs 2,499 · captured · 20 Nov 2026, 10:03 UTC" });
    expect(rows).toContainEqual({ label: "Refunds so far", value: "none" });
    expect(rows).toContainEqual({ label: "Shipment events", value: "1 recorded" });
    expect(rows).toContainEqual({ label: "Refunded automatically, last 30 days", value: "Rs 0" });
    expect(rows).toContainEqual({ label: "Earlier not-received claims, 90 days", value: "0" });
    expect(rows).toContainEqual({ label: "Earlier remedies on this order", value: "none" });
  });

  it("ignores keys it does not know (such as the idempotency keys)", () => {
    expect(JSON.stringify(readEvidence(detail().evidence))).not.toContain("SECRET-IDEMPOTENCY-KEY");
  });

  it("reads an earlier remedy that arrives as a pair, and as an object", () => {
    const rows = readEvidence({
      active_remedies: [["REQUEST_REFUND", "DUPLICATE_CHARGE"], { action_type: "REQUEST_RESHIPMENT", reason: null }],
    });
    expect(rows).toEqual([
      { label: "Earlier remedy 1", value: "Refund request (duplicate charge)" },
      { label: "Earlier remedy 2", value: "Replacement shipment request" },
    ]);
  });

  it("never echoes an unknown status", () => {
    const rows = readEvidence({ order: { id: "DM-1", status: "SOMETHING_NEW", payment_method: "BARTER" } });
    expect(rows).toEqual([{ label: "Order", value: "DM-1 · not recognised · not recognised" }]);
  });

  it("shows an item that is not shipped yet", () => {
    const rows = readEvidence({ items: [{ sku: "SKU-1", qty: 2, unit_price_paise: 1000, shipment_status: null }] });
    expect(rows).toEqual([{ label: "Item 1", value: "SKU-1 × 2 · Rs 10 each · not shipped yet" }]);
  });

  it("gives no rows, and does not throw, for missing or odd input", () => {
    for (const odd of [null, undefined, "text", 5, [], {}, { order: 5, items: "x", payments: [1, null], refunds: {} }]) {
      expect(readEvidence(odd)).toEqual([]);
    }
  });

  it("skips amounts that are not whole paise", () => {
    expect(readEvidence({ auto_executed_refund_total_30d_paise: 12.5, prior_not_received_claims_90d: "2" })).toEqual([]);
  });
});

describe("auditRows", () => {
  it("shows time, who, a friendly event name and only the known payload keys", () => {
    const rows = auditRows(detail().audit);
    expect(rows).toEqual([
      {
        id: 1,
        time: "20 Nov 2026, 12:00 UTC",
        actor: "Gateway",
        text: "Gateway decided",
        details: [reasonSentence("OVER_ACTION_LIMIT")],
      },
    ]);
    expect(JSON.stringify(rows)).not.toContain("HIDDEN-PAYLOAD");
    expect(JSON.stringify(rows)).not.toContain("sess-hidden-123");
  });

  it("reads the amount and the operator name, and ignores a name that is too long", () => {
    const base: AuditEntry = { ...detail().audit[0], payload: {} };
    const rows = auditRows([
      { ...base, id: 2, actor: "ops", event: "APPROVAL_APPROVED", payload: { amount_paise: 249900, decided_by: "priya" } },
      { ...base, id: 3, payload: { decided_by: "x".repeat(61) } },
    ]);
    expect(rows[0].details).toEqual(["Amount Rs 2,499", "By priya"]);
    expect(rows[0].actor).toBe("Operator");
    expect(rows[1].details).toEqual([]);
  });

  it("uses a neutral name for an unknown event, and survives an odd payload", () => {
    const base: AuditEntry = detail().audit[0];
    const rows = auditRows([
      { ...base, event: "SOMETHING_NEW", payload: null as unknown as Record<string, unknown> },
      { ...base, id: 9, payload: { reason_codes: "oops" } },
    ]);
    expect(rows[0].text).toBe("Another recorded event");
    expect(rows[0].details).toEqual([]);
    expect(rows[1].details).toEqual([]);
  });

  it("gives an unknown time a null", () => {
    expect(auditRows([{ ...detail().audit[0], ts: "not a time" }])[0].time).toBeNull();
  });
});

describe("ops labels", () => {
  it("prints the approval status as a word", () => {
    expect(approvalStatusWord("PENDING")).toBe("WAITING");
    expect(approvalStatusWord("APPROVED")).toBe("APPROVED");
    expect(approvalStatusWord("REJECTED")).toBe("REJECTED");
    expect(approvalStatusWord("toString")).toBe("UNKNOWN");
  });

  it("names request reasons and never echoes an unknown one", () => {
    expect(requestReasonLabel("DUPLICATE_CHARGE")).toBe("Duplicate charge");
    expect(requestReasonLabel("RETURNED_TO_ORIGIN")).toBe("Returned to the seller");
    expect(requestReasonLabel(null)).toBe("Not stated");
    expect(requestReasonLabel("SOMETHING_NEW")).toBe("Not stated");
    expect(requestReasonLabel("constructor")).toBe("Not stated");
  });

  it("names audit events and actors, with neutral fallbacks", () => {
    expect(auditEventLabel("APPROVAL_BLOCKED")).toBe("Approval blocked by the system rules");
    expect(auditEventLabel("nope")).toBe("Another recorded event");
    expect(auditEventLabel("toString")).toBe("Another recorded event");
    expect(auditActorWord("ops")).toBe("Operator");
    expect(auditActorWord("somebody")).toBe("System");
  });

  it("names evidence statuses and never echoes an unknown one", () => {
    expect(evidenceWord("payment", "AUTO_REVERSED")).toBe("auto-reversed");
    expect(evidenceWord("refund", "INITIATED")).toBe("started");
    expect(evidenceWord("method", "COD")).toBe("cash on delivery");
    expect(evidenceWord("order", "NEW_THING")).toBe("not recognised");
    expect(evidenceWord("order", 5)).toBe("not recognised");
    expect(actionLabel("REQUEST_REFUND")).toBe("Refund request");
  });
});
