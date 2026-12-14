import { describe, expect, it } from "vitest";
import type { Trace, TraceGateway } from "../api/types";
import type { ChatMessage } from "./chatState";
import { REPLY_CHECKED_TEXT, buildTrail, latestTrace, moneyRow } from "./trail";

function gateway(overrides: Partial<TraceGateway> = {}): TraceGateway {
  return {
    decision: "NEEDS_APPROVAL",
    reason_codes: ["OVER_ACTION_LIMIT"],
    outcome_kind: "SENT_FOR_APPROVAL",
    action_status: "PENDING_APPROVAL",
    auto_limit_paise: 200000,
    ...overrides,
  };
}

function trace(overrides: Partial<Trace> = {}): Trace {
  return {
    ended_reason: "answered",
    llm_calls: 3,
    tool_steps: 2,
    latency_ms: 1840,
    promise_replaced: false,
    lookups: [{ tool: "get_order", status: "ok" }],
    proposal: { action_type: "REQUEST_REFUND", reason: null, order_id: "DM-60112", amount_paise: 249900 },
    gateway: gateway(),
    audit_written: true,
    ...overrides,
  };
}

/** A plain question: no proposal, no Gateway decision, nothing written. */
const INFO = trace({ proposal: null, gateway: null, audit_written: false });

describe("latestTrace", () => {
  const greeting: ChatMessage = { id: 1, role: "agent", text: "Hello" };

  it("is none while there is only the greeting", () => {
    expect(latestTrace([greeting])).toEqual({ kind: "none" });
  });

  it("uses the latest agent reply that has a trace, and counts its own proof lines", () => {
    const first: ChatMessage = { id: 2, role: "agent", text: "a", trace: trace({ llm_calls: 1 }), evidence: ["x"] };
    const customer: ChatMessage = { id: 3, role: "customer", text: "q" };
    const second: ChatMessage = { id: 4, role: "agent", text: "b", trace: trace({ llm_calls: 7 }), evidence: ["x", " ", "y"] };
    const status = latestTrace([greeting, first, customer, second]);
    expect(status.kind).toBe("ready");
    if (status.kind === "ready") {
      expect(status.messageId).toBe(4);
      expect(status.trace.llm_calls).toBe(7);
      expect(status.evidenceCount).toBe(2); // the blank line is not shown, so not counted
    }
  });

  it("is off when the latest reply came with trace null, and recovers if a later reply has one", () => {
    const off: ChatMessage = { id: 2, role: "agent", text: "a", trace: null };
    expect(latestTrace([greeting, off])).toEqual({ kind: "off" });
    const back: ChatMessage = { id: 3, role: "agent", text: "b", trace: trace() };
    expect(latestTrace([greeting, off, back]).kind).toBe("ready");
  });
});

describe("strip: the current step", () => {
  it("is none for a plain question, with a caption", () => {
    const view = buildTrail(INFO, 0);
    expect(view.currentStep).toBeNull();
    expect(view.caption).toBe("No action was proposed this turn, so nothing was decided.");
    expect(view.gateway).toBeNull();
    expect(view.result).toBeNull();
    expect(view.proposal).toBeNull();
  });

  it("is 1 when there is a proposal but no verdict", () => {
    expect(buildTrail(trace({ gateway: null }), 0).currentStep).toBe(1);
    expect(buildTrail(trace({ gateway: gateway({ decision: null, action_status: null, outcome_kind: "UNAVAILABLE" }) }), 0).currentStep).toBe(1);
  });

  it("is 2 for DENY and EXECUTE, and 3 when a human is involved", () => {
    expect(buildTrail(trace({ gateway: gateway({ decision: "DENY", action_status: "DENIED" }) }), 0).currentStep).toBe(2);
    expect(buildTrail(trace({ gateway: gateway({ decision: "EXECUTE", action_status: "EXECUTED" }) }), 0).currentStep).toBe(2);
    expect(buildTrail(trace(), 0).currentStep).toBe(3);
    expect(buildTrail(trace({ gateway: gateway({ action_status: "REJECTED" }) }), 0).currentStep).toBe(3);
  });
});

describe("timeline steps", () => {
  it("shows lookups with friendly labels, hides the proposal tool, and never echoes odd names", () => {
    const view = buildTrail(
      trace({
        lookups: [
          { tool: "get_order", status: "ok" },
          { tool: "get_payments", status: "service_unavailable" },
          { tool: "propose_action", status: "ok" },
          { tool: "secret_internal_tool", status: "weird_status" },
        ],
      }),
      0,
    );
    expect(view.lookups.map((l) => l.text)).toEqual([
      "Order",
      "Payments · service unavailable",
      "Lookup · did not complete",
    ]);
  });

  it("says no records were needed when there are no lookups", () => {
    const noLookups = buildTrail(trace({ lookups: [] }), 0);
    expect(noLookups.lookupsText).toBe("No records were needed.");
    expect(noLookups.lookups).toEqual([]);
    // INFO is a plain question that still read one record (get_order), so it gets the other sentence.
    expect(buildTrail(INFO, 0).lookupsText).toBe("The agent read these records.");
  });

  it("describes the proposal with a friendly action name, the order and the amount in Rs", () => {
    expect(buildTrail(trace(), 0).proposal?.summary).toBe("Refund request for DM-60112 · Rs 2,499");
    const noAmount = trace({ proposal: { action_type: "ESCALATE_TO_HUMAN", reason: null, order_id: null, amount_paise: null } });
    expect(buildTrail(noAmount, 0).proposal?.summary).toBe("Hand-over to a person");
  });

  it("turns reason codes into sentences and writes the rule line from the amount and the limit", () => {
    const view = buildTrail(trace(), 0);
    expect(view.gateway?.decided).toBe(true);
    expect(view.gateway?.badge).toBe("NEEDS_APPROVAL");
    expect(view.gateway?.sentences).toEqual(["The amount is above the automatic limit, so a person must review it."]);
    expect(view.gateway?.ruleLine).toBe("Request Rs 2,499 · automatic limit Rs 2,000");
  });

  it("leaves the rule line out when the limit or the amount is missing", () => {
    expect(buildTrail(trace({ gateway: gateway({ auto_limit_paise: null }) }), 0).gateway?.ruleLine).toBeNull();
    const noAmount = trace({ proposal: { action_type: "REQUEST_REFUND", reason: null, order_id: null, amount_paise: null } });
    expect(buildTrail(noAmount, 0).gateway?.ruleLine).toBeNull();
  });

  it("says plainly when the Gateway gave no verdict", () => {
    const down = buildTrail(trace({ gateway: gateway({ decision: null, action_status: null, outcome_kind: "UNAVAILABLE", reason_codes: [] }) }), 0);
    expect(down.gateway?.decided).toBe(false);
    expect(down.gateway?.undecidedText).toBe("The Gateway could not decide this time.");
    expect(down.result).toBeNull();
    const other = buildTrail(trace({ gateway: gateway({ decision: null, action_status: null, outcome_kind: "IN_PROGRESS", reason_codes: [] }) }), 0);
    expect(other.gateway?.undecidedText).toBe("No decision was recorded.");
  });

  it.each([
    ["PENDING_APPROVAL", "SENT_FOR_APPROVAL", "Waiting for a human"],
    ["DENIED", "DENIED", "Denied"],
    ["REJECTED", "REJECTED", "Rejected by a person"],
    ["FAILED", "FAILED", "Failed"],
    ["EXECUTED", "REFUND_INITIATED", "Executed"],
    ["EXECUTING", "IN_PROGRESS", "In progress"],
    ["APPROVED", "IN_PROGRESS", "In progress"],
  ])("result step for action_status %s is titled the same way every time", (status, kind, title) => {
    const view = buildTrail(trace({ gateway: gateway({ action_status: status, outcome_kind: kind }) }), 0);
    expect(view.result?.title).toBe(title);
  });

  it("says what an executed action did, from outcome_kind", () => {
    const view = buildTrail(trace({ gateway: gateway({ decision: "EXECUTE", action_status: "EXECUTED", outcome_kind: "REFUND_INITIATED" }) }), 0);
    expect(view.result?.text).toBe("The refund was started. It is not completed yet.");
  });

  it("shows the audit step only when audit_written is true", () => {
    expect(buildTrail(trace(), 0).auditWritten).toBe(true);
    expect(buildTrail(trace({ audit_written: false }), 0).auditWritten).toBe(false);
  });
});

describe("the reply-checked step", () => {
  it("is shown only when promise_replaced is true, and its wording is always true", () => {
    expect(buildTrail(trace({ promise_replaced: true }), 0).replyChecked).toBe(true);
    expect(buildTrail(trace({ promise_replaced: false }), 0).replyChecked).toBe(false);
    expect(REPLY_CHECKED_TEXT).toBe(
      "The outcome wording in this reply was written by code from the system's records, not by the model.",
    );
    expect(REPLY_CHECKED_TEXT).not.toMatch(/wrong|unsupported|promise|violation|draft/i);
  });
});

describe("money moved (this turn)", () => {
  const withGateway = (overrides: Partial<TraceGateway>) => trace({ gateway: gateway(overrides) });

  it("says no action, no money, for a plain question", () => {
    expect(moneyRow(INFO)).toBe("No action, no money moved.");
  });

  it("says Rs 0 when nothing was executed", () => {
    expect(moneyRow(trace())).toBe("Money moved: Rs 0."); // waiting for a human
    expect(moneyRow(withGateway({ decision: "DENY", action_status: "DENIED", outcome_kind: "DENIED" }))).toBe("Money moved: Rs 0.");
    expect(moneyRow(withGateway({ action_status: "REJECTED", outcome_kind: "REJECTED" }))).toBe("Money moved: Rs 0.");
  });

  it("says Rs 0 for an executed action that is not a money action", () => {
    for (const kind of ["RESHIPMENT_CREATED", "TICKET_CREATED", "ESCALATED"]) {
      expect(moneyRow(withGateway({ decision: "EXECUTE", action_status: "EXECUTED", outcome_kind: kind }))).toBe("Money moved: Rs 0.");
    }
  });

  it("says processed only for REFUND_PROCESSED, and started for REFUND_INITIATED", () => {
    expect(moneyRow(withGateway({ decision: "EXECUTE", action_status: "EXECUTED", outcome_kind: "REFUND_PROCESSED" }))).toBe("Refund of Rs 2,499 processed.");
    expect(moneyRow(withGateway({ decision: "EXECUTE", action_status: "EXECUTED", outcome_kind: "REFUND_INITIATED" }))).toBe(
      "Refund of Rs 2,499 started, not completed yet.",
    );
  });

  it("does not guess in any other case", () => {
    const notConfirmed = "Money moved: not confirmed.";
    expect(moneyRow(withGateway({ action_status: "FAILED", outcome_kind: "FAILED" }))).toBe(notConfirmed);
    expect(moneyRow(withGateway({ action_status: "EXECUTING", outcome_kind: "IN_PROGRESS" }))).toBe(notConfirmed);
    expect(moneyRow(withGateway({ action_status: "APPROVED", outcome_kind: "IN_PROGRESS" }))).toBe(notConfirmed);
    expect(moneyRow(withGateway({ decision: null, action_status: null, outcome_kind: "UNAVAILABLE" }))).toBe(notConfirmed);
    expect(moneyRow(withGateway({ decision: "EXECUTE", action_status: "EXECUTED", outcome_kind: "SOMETHING_NEW" }))).toBe(notConfirmed);
    expect(moneyRow(trace({ gateway: null }))).toBe(notConfirmed); // a proposal but no gateway block
  });
});

describe("turn summary and notes", () => {
  it("writes the counts and the time in plain words", () => {
    expect(buildTrail(trace(), 0).summary).toBe("3 model calls · 2 steps · 1.8 s");
    expect(buildTrail(trace({ llm_calls: 1, tool_steps: 1, latency_ms: 850 }), 0).summary).toBe("1 model call · 1 step · 850 ms");
  });

  it("mentions the proof lines by count, without repeating them", () => {
    expect(buildTrail(trace(), 0).evidenceNote).toBeNull();
    expect(buildTrail(trace(), 1).evidenceNote).toBe("1 proof line from your records is shown under the reply.");
    expect(buildTrail(trace(), 3).evidenceNote).toBe("3 proof lines from your records are shown under the reply.");
  });

  it("explains only the unusual ways a turn ended", () => {
    expect(buildTrail(trace(), 0).endedNote).toBeNull();
    expect(buildTrail(trace({ ended_reason: "step_cap" }), 0).endedNote).toContain("limit");
    expect(buildTrail(trace({ ended_reason: "llm_down" }), 0).endedNote).toBe("The model could not be reached.");
    expect(buildTrail(trace({ ended_reason: "something_new" }), 0).endedNote).toBeNull();
  });
});
