import { describe, expect, it } from "vitest";
import { REASON_CODES, REASON_SENTENCES, reasonSentence, toolLabel, toolTooltip } from "./labels";

// An independent copy of ReasonCode (services/agent/gateway/models.py). If Python gets a new code,
// this list AND labels.ts need updating; this test then keeps the two in step.
const PYTHON_REASON_CODES = [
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
];

describe("tool labels", () => {
  it("maps the six tools to plain words", () => {
    expect(toolLabel("get_order")).toBe("Order");
    expect(toolLabel("get_payments")).toBe("Payments");
    expect(toolLabel("get_refunds")).toBe("Refunds");
    expect(toolLabel("get_shipment_timeline")).toBe("Shipment");
    expect(toolLabel("search_policy")).toBe("Policy");
    expect(toolLabel("propose_action")).toBe("Proposal");
  });

  it("never shows a raw or unknown name, even odd ones", () => {
    for (const name of ["list_my_orders", "", "constructor", "__proto__", "toString"]) {
      expect(toolLabel(name)).toBe("Lookup");
    }
  });

  it("keeps the raw name available for a tooltip", () => {
    expect(toolTooltip("get_refunds")).toBe("get_refunds");
  });
});

describe("reason sentences", () => {
  it("covers exactly the Gateway reason codes", () => {
    expect([...REASON_CODES].sort()).toEqual([...PYTHON_REASON_CODES].sort());
    expect(Object.keys(REASON_SENTENCES).sort()).toEqual([...PYTHON_REASON_CODES].sort());
    expect(PYTHON_REASON_CODES).toHaveLength(24);
  });

  it("gives a plain sentence for every code (not the raw code)", () => {
    for (const code of PYTHON_REASON_CODES) {
      const sentence = reasonSentence(code);
      expect(sentence.endsWith(".")).toBe(true);
      expect(sentence).not.toContain("_");
      expect(sentence).not.toBe(code);
    }
  });

  it("uses one generic sentence for an unknown code", () => {
    const generic = reasonSentence("SOME_NEW_CODE");
    expect(generic.length).toBeGreaterThan(10);
    expect(reasonSentence("toString")).toBe(generic);
    expect(reasonSentence("")).toBe(generic);
  });
});
