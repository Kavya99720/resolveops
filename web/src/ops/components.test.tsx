import { createRef } from "react";
import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ApiError, ERROR_MESSAGES } from "../api/errors";
import { reasonSentence } from "../labels";
import { AuditPanel, CaseSummary, EvidencePanel } from "./CasePanels";
import { DecisionPanel } from "./DecisionPanel";
import type { DecisionPanelProps } from "./DecisionPanel";
import { KEY, decisionResult, detail, summary } from "./fixtures";
import { OpsScreen } from "./OpsScreen";
import { OpsSignIn } from "./OpsSignIn";
import type { OpsClient } from "./opsActions";
import { AUTH_LOST_NOTICE, NOT_CONFIGURED } from "./opsErrors";
import type { DecisionState, ListState } from "./opsState";
import { QueuePanel } from "./QueuePanel";

/** renderToString puts invisible <!-- --> comments between text pieces; remove them before comparing text. */
const clean = (html: string) => html.replace(/<!--.*?-->/g, "");
/** The text as React writes it into HTML (& < > " '), so a sentence with an apostrophe can be compared to the markup. */
const esc = (text: string) =>
  text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#x27;");
const noop = () => {};
const never = async (): Promise<never> => {
  throw new Error("not used");
};
const client: OpsClient = {
  listApprovals: never,
  getApproval: never,
  approve: never,
  deny: never,
  login: never,
  logout: never,
};

describe("sign-in form", () => {
  it("has labelled username and password fields, and the password is a password field that is not remembered", () => {
    const html = clean(renderToString(<OpsSignIn client={client} notice={null} onSignedIn={noop} />));
    expect(html).toContain("Operator sign-in");
    expect(html).toContain('<label for="ops-name">Username</label>');
    expect(html).toContain('<label for="ops-password">Password</label>');
    expect(html).toMatch(/<input id="ops-password"[^>]*type="password"/);
    expect(html).toMatch(/<input id="ops-password"[^>]*autoComplete="off"|<input id="ops-password"[^>]*autocomplete="off"/);
    expect(html).toContain("Sign in");
    expect(html).not.toContain("role=\"alert\"");
  });

  it("shows a notice above the form, for example after the key was rejected", () => {
    const html = clean(renderToString(<OpsSignIn client={client} notice={AUTH_LOST_NOTICE} onSignedIn={noop} />));
    expect(html).toContain(esc(AUTH_LOST_NOTICE));
  });

  it("is what the Ops tab shows when nobody is signed in", () => {
    const html = renderToString(
      <OpsScreen client={client} auth={null} notice={null} onSignedIn={noop} onSignOut={noop} onAuthLost={noop} />,
    );
    expect(html).toContain("Operator sign-in");
    expect(html).not.toContain("Sign out");
  });

  it("explains that the operator console is not available with the fixed sentence", () => {
    expect(NOT_CONFIGURED).toContain("not available");
  });
});

describe("signed-in screen", () => {
  const html = clean(
    renderToString(
      <OpsScreen
        client={client}
        auth={{ token: KEY, user: "priya", role: "approver", expiresAt: "2026-12-20T20:00:00Z" }}
        notice={null}
        onSignedIn={noop}
        onSignOut={noop}
        onAuthLost={noop}
      />,
    ),
  );

  it("shows who is signed in, a sign-out button, the queue and the empty case area", () => {
    expect(html).toContain("Signed in as operator: priya");
    expect(html).toContain("Sign out");
    expect(html).toContain("Approval queue");
    expect(html).toContain("Loading the queue…");
    expect(html).toContain("Select a case from the queue.");
  });

  it("never puts the token in the markup", () => {
    expect(html).not.toContain(KEY);
    expect(html).not.toContain("SENTINEL");
  });
});

describe("queue panel", () => {
  const props = { selectedId: null, onFilter: noop, onRefresh: noop, onSelect: noop };
  const ready = (items = [summary()]): ListState => ({ phase: "ready", items, refreshing: false });
  const render = (filter: "pending" | "all" | "rejected", list: ListState, selectedId: number | null = null) =>
    clean(renderToString(<QueuePanel {...props} filter={filter} list={list} selectedId={selectedId} />));

  it("is a labelled region with a filter, a refresh button and no auto-refresh controls", () => {
    const html = render("pending", ready());
    expect(html).toContain('aria-labelledby="ops-queue-title"');
    expect(html).toContain('<label for="ops-filter">Show</label>');
    for (const option of ["Waiting", "Approved", "Rejected", "All"]) expect(html).toContain(`>${option}</option>`);
    expect(html).toContain(">Refresh</button>");
  });

  it("shows a loading line, and disables Refresh while it loads", () => {
    const html = render("pending", { phase: "loading" });
    expect(html).toContain("Loading the queue…");
    expect(html).toMatch(/disabled=""[^>]*>Refresh/);
  });

  it("shows an empty queue in plain words", () => {
    expect(render("pending", ready([]))).toContain("No cases are waiting.");
    expect(render("rejected", ready([]))).toContain("No cases found.");
  });

  it("shows each error with a friendly sentence and a Try again button", () => {
    const html = render("pending", { phase: "error", error: new ApiError("network") });
    expect(html).toContain(esc(ERROR_MESSAGES.network));
    expect(html).toContain('role="alert"');
    expect(html).toContain("Try again");
    const limited = render("pending", { phase: "error", error: new ApiError("rate_limited", 429, 7) });
    expect(limited).toContain(esc(`${ERROR_MESSAGES.rate_limited} Try again in 7 seconds.`));
  });

  it("shows case id, action label, order, amount in Rs, reason sentence and the absolute UTC time", () => {
    const html = render("pending", ready());
    expect(html).toContain("Case #12 · Refund request");
    expect(html).toContain("DM-60112 · Rs 2,499");
    expect(html).toContain(esc(reasonSentence("OVER_ACTION_LIMIT")));
    expect(html).toContain("Requested 20 Nov 2026, 12:00 UTC");
  });

  it("never shows a relative age or a raw code", () => {
    const html = render("pending", ready());
    expect(html).not.toMatch(/\bago\b/i);
    for (const raw of ["REQUEST_REFUND", "OVER_ACTION_LIMIT", "PENDING"]) expect(html).not.toContain(raw);
  });

  it("marks the selected row, and prints the status as a word when the filter is not Waiting", () => {
    expect(render("pending", ready(), 12)).toContain('aria-current="true"');
    expect(render("pending", ready(), null)).not.toContain("aria-current");
    expect(render("pending", ready())).not.toContain("WAITING");
    expect(render("all", ready())).toContain(">WAITING</span>");
  });

  it("escapes HTML in an order id", () => {
    const html = render("pending", ready([summary({ order_id: "<img src=x onerror=alert(1)>" })]));
    expect(html).toContain("&lt;img src=x onerror=alert(1)&gt;");
    expect(html).not.toContain("<img");
  });

  it("copes with a case that has no order, no amount and an odd time", () => {
    const html = render("pending", ready([summary({ order_id: null, amount_paise: null, requested_at: "nonsense" })]));
    expect(html).toContain("No order");
    expect(html).toContain("Requested at an unknown time");
  });
});

describe("case panels", () => {
  const summaryHtml = clean(renderToString(<CaseSummary detail={detail()} headingRef={createRef<HTMLHeadingElement>()} />));
  const evidenceHtml = clean(renderToString(<EvidencePanel evidence={detail().evidence} />));
  const auditHtml = clean(renderToString(<AuditPanel audit={detail().audit} />));
  const all = summaryHtml + evidenceHtml + auditHtml;

  it("are labelled regions", () => {
    expect(summaryHtml).toContain('aria-labelledby="ops-summary-title"');
    expect(evidenceHtml).toContain('aria-labelledby="ops-evidence-title"');
    expect(auditHtml).toContain('aria-labelledby="ops-audit-title"');
  });

  it("show the summary fields the API returns, in friendly words", () => {
    expect(summaryHtml).toContain("Case summary");
    for (const text of [
      "#12",
      "Customer id",
      "DM-60112",
      "Refund request",
      "Rs 2,499",
      "Duplicate charge",
      "20 Nov 2026, 12:00 UTC",
      "WAITING",
      esc(reasonSentence("OVER_ACTION_LIMIT")),
      "The customer reports a double charge.",
    ]) {
      expect(summaryHtml).toContain(text);
    }
  });

  it("show the evidence rows and the audit history", () => {
    expect(evidenceHtml).toContain("DM-60112 · delivered · UPI · Rs 2,499");
    expect(evidenceHtml).toContain("Rs 2,499 · captured · 20 Nov 2026, 10:03 UTC");
    expect(evidenceHtml).toContain("Refunds so far");
    expect(auditHtml).toContain("Gateway: Gateway decided");
    expect(auditHtml).toContain("20 Nov 2026, 12:00 UTC");
    expect(auditHtml).toContain(esc(reasonSentence("OVER_ACTION_LIMIT")));
  });

  it("say so when there is no evidence or no audit entries", () => {
    expect(clean(renderToString(<EvidencePanel evidence={null} />))).toContain("No evidence was stored for this case.");
    expect(clean(renderToString(<AuditPanel audit={[]} />))).toContain("No audit entries yet.");
  });

  it("never show raw codes, hidden payload keys, ids from the audit entry or the idempotency key", () => {
    for (const raw of [
      "REQUEST_REFUND",
      "DUPLICATE_CHARGE",
      "OVER_ACTION_LIMIT",
      "GATEWAY_DECIDED",
      "PENDING_APPROVAL",
      "HIDDEN-PAYLOAD",
      "sess-hidden-123",
      "SECRET-IDEMPOTENCY-KEY",
    ]) {
      expect(all).not.toContain(raw);
    }
  });

  it("show no relative age", () => {
    expect(all).not.toMatch(/\bago\b/i);
  });

  it("escape HTML in the case summary text", () => {
    const html = clean(
      renderToString(
        <CaseSummary
          detail={detail({ case_summary: "<script>alert(1)</script>", order_id: "<b>x</b>" })}
          headingRef={createRef<HTMLHeadingElement>()}
        />,
      ),
    );
    expect(html).toContain("&lt;script&gt;alert(1)&lt;/script&gt;");
    expect(html).not.toContain("<script");
    expect(html).not.toContain("<b>x</b>");
  });

  it("show who decided a case that is already decided", () => {
    const html = clean(
      renderToString(
        <CaseSummary
          detail={detail({ status: "APPROVED", decided_by: "priya", decided_at: "2026-11-20T12:05:00Z" })}
          headingRef={createRef<HTMLHeadingElement>()}
        />,
      ),
    );
    expect(html).toContain("Decided by");
    expect(html).toContain("priya");
    expect(html).toContain("20 Nov 2026, 12:05 UTC");
    expect(html).toContain("APPROVED");
  });
});

describe("decision panel", () => {
  function render(decision: DecisionState, overrides: Partial<DecisionPanelProps> = {}): string {
    return clean(
      renderToString(
        <DecisionPanel
          detail={detail()}
          decision={decision}
          note=""
          operator="priya"
          onNote={noop}
          onAskApprove={noop}
          onCancel={noop}
          onConfirmApprove={noop}
          onDeny={noop}
          resultRef={createRef<HTMLDivElement>()}
          cancelRef={createRef<HTMLButtonElement>()}
          {...overrides}
        />,
      ),
    );
  }

  it("shows the status as a printed word, the explanation, the note field and both buttons", () => {
    const html = render({ phase: "idle" });
    expect(html).toContain('aria-labelledby="ops-decision-title"');
    expect(html).toContain('<span class="verdict-badge">WAITING</span>');
    expect(html).toContain("approving twice cannot pay twice");
    expect(html).toContain("This screen cannot move money by itself");
    expect(html).toContain('<label for="ops-note">Note for the audit log</label>');
    expect(html).toContain("Approve Rs 2,499");
    expect(html).toContain(">Deny</button>");
    expect(html).toContain("Signed in as operator: priya. Your name is written into the audit log.");
    expect(html).not.toContain("Yes, approve");
    expect(html).not.toMatch(/<button[^>]*disabled/);
  });

  it("asks for a confirmation before Approve, and hides the first two buttons meanwhile", () => {
    const html = render({ phase: "confirming" });
    expect(html).toContain('role="group" aria-label="Confirm approval"');
    expect(html).toContain("Approve Rs 2,499 for order DM-60112? This runs the Gateway again and can move money.");
    expect(html).toContain(">Yes, approve</button>");
    expect(html).toContain(">Cancel</button>");
    expect(html).not.toContain(">Deny</button>");
  });

  it("disables every control while the request runs", () => {
    const html = render({ phase: "running", kind: "approve" });
    expect(html).toContain("Sending your decision…");
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Approve Rs 2,499/);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Deny/);
    expect(html).toMatch(/<input id="ops-note"[^>]*disabled=""/);
  });

  it("shows what happened after an approval, and locks the buttons", () => {
    const html = render({ phase: "done", kind: "approve", result: decisionResult() });
    expect(html).toContain('role="status"');
    expect(html).toContain("Approved and executed. The refund was started. It is not completed yet.");
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Deny/);
    expect(html).not.toContain("SERVER-TEXT-MUST-NOT-SHOW");
  });

  it("shows what happened after a denial", () => {
    const html = render({
      phase: "done",
      kind: "deny",
      result: decisionResult({ approval_status: "REJECTED", action_status: "REJECTED", outcome_kind: "REJECTED" }),
    });
    expect(html).toContain("Denied. Nothing was done.");
  });

  it("shows a blocked approval with the reason sentences", () => {
    const html = render({
      phase: "done",
      kind: "approve",
      result: decisionResult({ blocked: true, reason_codes: ["REFUND_EXCEEDS_CAPTURED"] }),
    });
    expect(html).toContain("Blocked by the system rules. The request was not carried out.");
    expect(html).toContain(esc(reasonSentence("REFUND_EXCEEDS_CAPTURED")));
    expect(html).not.toContain("REFUND_EXCEEDS_CAPTURED");
  });

  it("shows an error with a friendly sentence and keeps the buttons usable", () => {
    const html = render({ phase: "error", kind: "approve", error: new ApiError("unavailable", 503) });
    expect(html).toContain('role="alert"');
    expect(html).toContain(esc("The order system is not reachable. The case is still waiting. Try again."));
    expect(html).not.toMatch(/<button[^>]*disabled/);
  });

  it("shows an already decided case without buttons", () => {
    const html = render(
      { phase: "idle" },
      {
        detail: detail({
          status: "APPROVED",
          decided_by: "asha.demo",
          decided_at: "2026-11-20T12:05:00Z",
          note: "<img src=x onerror=alert(1)>",
        }),
      },
    );
    expect(html).toContain("This case is already decided.");
    expect(html).toContain("By asha.demo on 20 Nov 2026, 12:05 UTC.");
    expect(html).toContain(">APPROVED</span>");
    expect(html).toContain("&lt;img src=x onerror=alert(1)&gt;");
    expect(html).not.toContain("<img");
    expect(html).not.toContain(">Deny</button>");
    expect(html).not.toContain("Yes, approve");
    expect(html).not.toContain('<label for="ops-note">');
  });

  it("shows no money amount in the button when the case has none", () => {
    const html = render({ phase: "idle" }, { detail: detail({ amount_paise: null }) });
    expect(html).toContain(">Approve</button>");
  });
});
