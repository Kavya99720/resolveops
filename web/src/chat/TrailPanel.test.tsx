import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { Trace, TraceGateway } from "../api/types";
import type { Phase } from "./chatState";
import { TrailPanel } from "./TrailPanel";
import { REPLY_CHECKED_TEXT } from "./trail";
import type { TrailStatus } from "./trail";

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
    lookups: [
      { tool: "get_order", status: "ok" },
      { tool: "get_payments", status: "ok" },
      { tool: "search_policy", status: "ok" },
    ],
    proposal: { action_type: "REQUEST_REFUND", reason: null, order_id: "DM-60112", amount_paise: 249900 },
    gateway: gateway(),
    audit_written: true,
    ...overrides,
  };
}

const ready = (t: Trace, evidenceCount = 3): TrailStatus => ({ kind: "ready", messageId: 2, trace: t, evidenceCount });

/** renderToString puts invisible <!-- --> comments between text pieces; remove them before comparing text. */
function render(status: TrailStatus, phase: Phase = "idle"): string {
  return renderToString(<TrailPanel status={status} phase={phase} customerName="Asha" />).replace(/<!--.*?-->/g, "");
}

const count = (html: string, text: string) => html.split(text).length - 1;

describe("trail panel: states", () => {
  it("renders nothing at all when the trace is switched off", () => {
    expect(render({ kind: "off" })).toBe("");
  });

  it("shows the idle note before the first reply", () => {
    const html = render({ kind: "none" });
    expect(html).toContain("Behind the scenes: decision trail");
    expect(html).toContain("Send a message. Every step the system takes is listed here.");
    expect(html).not.toContain("Gateway decided");
  });

  it("shows a working state while a turn runs, not the old trail", () => {
    const html = render(ready(trace()), "sending");
    expect(html).toContain("Working on this message. The trail appears when the reply arrives.");
    expect(html).toContain("Message received");
    expect(html).toContain('aria-busy="true"');
    expect(html).not.toContain("Gateway decided");
    expect(html).not.toContain("NEEDS_APPROVAL");
    expect(html).not.toContain('aria-current="step"');
  });

  it("keeps the last successful trail, with a caption, after a failed turn", () => {
    const html = render(ready(trace()), "error");
    expect(html).toContain("Showing the last successful reply.");
    expect(html).toContain("Gateway decided");
    expect(render(ready(trace()), "idle")).not.toContain("Showing the last successful reply.");
  });

  it("shows the idle note after a failed turn when there is no earlier reply", () => {
    expect(render({ kind: "none" }, "error")).toContain("Send a message.");
  });
});

describe("trail panel: verdicts", () => {
  it("NEEDS_APPROVAL: verdict word, spoken form, sentence, rule line, waiting step, current step 3", () => {
    const html = render(ready(trace()));
    expect(html).toContain("NEEDS_APPROVAL");
    expect(html).toContain("Verdict: needs approval");
    expect(html).toContain("The amount is above the automatic limit, so a person must review it.");
    expect(html).toContain("Request Rs 2,499 · automatic limit Rs 2,000");
    expect(html).toContain("Refund request for DM-60112 · Rs 2,499");
    expect(html).toContain("Waiting for a human");
    expect(html).toContain("Money moved: Rs 0.");
    expect(html).toContain("A permanent record of this decision was saved.");
    expect(html).toContain("3 model calls · 2 steps · 1.8 s");
    expect(count(html, 'aria-current="step"')).toBe(1);
    expect(html.indexOf('aria-current="step"')).toBeGreaterThan(html.indexOf("2 · Code decides"));
    expect(html.indexOf('aria-current="step"')).toBeLessThan(html.indexOf("3 · Humans approve"));
  });

  it("DENY: verdict word, denied step, current step 2", () => {
    const html = render(
      ready(
        trace({
          gateway: gateway({
            decision: "DENY",
            reason_codes: ["NOT_A_DUPLICATE_CHARGE"],
            outcome_kind: "DENIED",
            action_status: "DENIED",
          }),
        }),
      ),
    );
    expect(html).toContain("DENY");
    expect(html).toContain("Verdict: deny");
    expect(html).toContain("The records do not show a duplicate charge.");
    expect(html).toContain("Denied");
    expect(html).toContain("Nothing was done.");
    expect(html).not.toContain("Waiting for a human");
    expect(html.indexOf('aria-current="step"')).toBeGreaterThan(html.indexOf("1 · Model proposes"));
    expect(html.indexOf('aria-current="step"')).toBeLessThan(html.indexOf("2 · Code decides"));
  });

  it("EXECUTE: verdict word, executed step, refund started wording", () => {
    const html = render(
      ready(
        trace({
          gateway: gateway({
            decision: "EXECUTE",
            reason_codes: ["OK"],
            outcome_kind: "REFUND_INITIATED",
            action_status: "EXECUTED",
          }),
        }),
      ),
    );
    expect(html).toContain("EXECUTE");
    expect(html).toContain("Verdict: execute");
    expect(html).toContain("All checks passed.");
    expect(html).toContain("Executed");
    expect(html).toContain("The refund was started. It is not completed yet.");
    expect(html).toContain("Refund of Rs 2,499 started, not completed yet.");
  });

  it("prints the verdict as a word with a spoken form, so it is not colour only", () => {
    const html = render(ready(trace()));
    expect(html).toContain('<span aria-hidden="true">NEEDS_APPROVAL</span>');
    expect(html).toContain('<span class="visually-hidden">Verdict: needs approval</span>');
    expect(html).toContain("(current step)");
    expect(html).toContain("■");
  });
});

describe("trail panel: a plain information question", () => {
  const info = trace({ proposal: null, gateway: null, audit_written: false, lookups: [{ tool: "search_policy", status: "ok" }] });

  it("shows no proposal, no Gateway, no result and no audit step, and says nothing was decided", () => {
    const html = render(ready(info, 0));
    expect(html).toContain("Message received");
    expect(html).toContain("Records looked up");
    expect(html).toContain("No action was proposed this turn, so nothing was decided.");
    expect(html).toContain("No action, no money moved.");
    expect(html).not.toContain("Model proposed");
    expect(html).not.toContain("Gateway decided");
    expect(html).not.toContain("Audit written");
    expect(html).not.toContain("NEEDS_APPROVAL");
    expect(html).not.toContain('aria-current="step"');
  });
});

describe("trail panel: the reply-checked step", () => {
  it("shows the always-true wording only when promise_replaced is true", () => {
    const shown = render(ready(trace({ promise_replaced: true })));
    expect(shown).toContain("Reply checked by code");
    expect(shown).toContain("The outcome wording in this reply was written by code from the system&#x27;s records, not by the model.");
    expect(REPLY_CHECKED_TEXT).toContain("not by the model");
    expect(render(ready(trace({ promise_replaced: false })))).not.toContain("Reply checked by code");
  });

  it("never says the model was wrong or unsupported", () => {
    const html = render(ready(trace({ promise_replaced: true })));
    expect(html).not.toMatch(/unsupported|did not support|was wrong|promise|violation/i);
  });
});

describe("trail panel: safety", () => {
  it("shows friendly labels and never a raw tool name", () => {
    const html = render(
      ready(
        trace({
          lookups: [
            { tool: "get_order", status: "ok" },
            { tool: "get_payments", status: "ok" },
            { tool: "get_refunds", status: "ok" },
            { tool: "get_shipment_timeline", status: "ok" },
            { tool: "search_policy", status: "ok" },
            { tool: "secret_internal_tool", status: "ok" },
          ],
        }),
      ),
    );
    for (const label of ["Order", "Payments", "Refunds", "Shipment", "Policy", "Lookup"]) {
      expect(html).toContain(`>${label}</li>`);
    }
    expect(html).not.toMatch(/get_order|get_payments|get_refunds|get_shipment_timeline|search_policy|secret_internal_tool|propose_action/);
  });

  it("never shows a raw reason code or outcome code as text", () => {
    const html = render(ready(trace()));
    expect(html).not.toContain("OVER_ACTION_LIMIT");
    expect(html).not.toContain("SENT_FOR_APPROVAL");
    expect(html).not.toContain("PENDING_APPROVAL");
    expect(html).not.toContain("REQUEST_REFUND");
  });

  it("escapes HTML in the order id", () => {
    const html = render(
      ready(
        trace({
          proposal: { action_type: "REQUEST_REFUND", reason: null, order_id: "<img src=x onerror=alert(1)>", amount_paise: 100 },
        }),
      ),
    );
    expect(html).toContain("&lt;img src=x onerror=alert(1)&gt;");
    expect(html).not.toContain("<img");
  });

  it("escapes HTML in the customer name", () => {
    const html = renderToString(
      <TrailPanel status={{ kind: "none" }} phase="sending" customerName="<script>x</script>" />,
    );
    expect(html).not.toContain("<script");
  });
});

describe("trail panel: structure and accessibility", () => {
  it("is a labelled complementary region with a title, ordered lists and a labelled steps area", () => {
    const html = render(ready(trace()));
    expect(html).toContain('<aside class="trail" aria-label="Decision trail"');
    expect(html).toContain("<h2");
    expect(html).toContain('aria-label="Where the decision is"');
    expect(html).toContain('<ol class="trail-timeline">');
    expect(html).toContain('role="region" aria-label="Decision trail steps"');
  });

  it("has a real toggle button, collapsed to start, that names the body it controls", () => {
    const html = render(ready(trace()));
    expect(html).toContain('<button type="button" class="trail-toggle" aria-expanded="false" aria-controls="trail-body">');
    expect(html).toContain('id="trail-body"');
    expect(html).toContain('data-open="false"');
  });

  it("shows the verdict word in the collapsed toggle, and not while a turn is running", () => {
    expect(count(render(ready(trace())), "NEEDS_APPROVAL")).toBe(2); // toggle + Gateway step
    const sending = render(ready(trace()), "sending");
    expect(sending).not.toContain("NEEDS_APPROVAL");
  });

  it("mentions the proof lines by count only, and prints the Rs 0 line for this turn", () => {
    const html = render(ready(trace(), 3));
    expect(html).toContain("3 proof lines from your records are shown under the reply.");
    expect(html).toContain("THIS TURN");
  });

  it("has no clickable chips: the lookup chips are plain list items", () => {
    const html = render(ready(trace()));
    expect(count(html, "<button")).toBe(1); // only the phone toggle
  });
});
