import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { chatReducer, initialChatState } from "./chatState";
import type { ChatMessage } from "./chatState";
import { EvidenceChips } from "./EvidenceChips";
import { MessageList } from "./MessageList";

const LONG = "Order DM-10001 · Wireless Earbuds · DELIVERED · paid by UPI · Rs 1,499";

/** renderToString puts invisible <!-- --> comments between text pieces; remove them before comparing text. */
const render = (messages: ChatMessage[]) =>
  renderToString(<MessageList messages={messages} sending={false} />).replace(/<!--.*?-->/g, "");

describe("evidence chips", () => {
  it("show a labelled group with every line, unchanged, when evidence exists", () => {
    const html = renderToString(<EvidenceChips evidence={[LONG, "Refund: none yet"]} />).replace(/<!--.*?-->/g, "");
    expect(html).toContain('role="group"');
    expect(html).toContain('aria-label="Proof from your records, written by code"');
    expect(html).toContain("PROOF FROM YOUR RECORDS, WRITTEN BY CODE");
    expect(html).toContain(LONG);
    expect(html).toContain("Refund: none yet");
  });

  it("are plain list items, not buttons", () => {
    const html = renderToString(<EvidenceChips evidence={[LONG]} />);
    expect(html).toContain("<li");
    expect(html).not.toContain("<button");
    expect(html).not.toContain("tabindex");
  });

  it("show nothing (no label, no group) without evidence", () => {
    for (const evidence of [undefined, [], ["", "   "]]) {
      const html = renderToString(<EvidenceChips evidence={evidence} />);
      expect(html).toBe("");
    }
  });

  it("escape HTML in an evidence line", () => {
    const html = renderToString(<EvidenceChips evidence={["<img src=x onerror=alert(1)><script>x</script>"]} />);
    expect(html).toContain("&lt;img src=x onerror=alert(1)&gt;");
    expect(html).not.toContain("<img");
    expect(html).not.toContain("<script");
  });
});

describe("evidence in the message list", () => {
  it("shows each agent message its own evidence, under its own bubble", () => {
    const html = render([
      { id: 1, role: "agent", text: "First reply", evidence: ["EVIDENCE-ONE"] },
      { id: 2, role: "customer", text: "A question" },
      { id: 3, role: "agent", text: "Second reply", evidence: ["EVIDENCE-TWO"] },
    ]);
    const [one, two, first, second] = ["EVIDENCE-ONE", "EVIDENCE-TWO", "First reply", "Second reply"].map((s) =>
      html_index(html, s),
    );
    expect(html.split("EVIDENCE-ONE").length - 1).toBe(1);
    expect(html.split("EVIDENCE-TWO").length - 1).toBe(1);
    expect(first).toBeLessThan(one);
    expect(one).toBeLessThan(second); // the first message's chips come before the second bubble
    expect(second).toBeLessThan(two);
  });

  it("shows nothing for the greeting and for an agent message without evidence", () => {
    const state = initialChatState("Hello! How can I help?");
    const html = render(state.messages);
    expect(html).toContain("Hello! How can I help?");
    expect(html).not.toContain("evidence");
    expect(html).not.toContain("PROOF FROM YOUR RECORDS");
  });

  it("never shows chips under a customer message", () => {
    const html = render([{ id: 1, role: "customer", text: "hi", evidence: ["SHOULD-NOT-SHOW"] }]);
    expect(html).not.toContain("SHOULD-NOT-SHOW");
  });

  it("keeps older evidence when a newer reply has none", () => {
    let state = initialChatState("Hello");
    state = chatReducer(state, { type: "send", text: "one" });
    state = chatReducer(state, {
      type: "reply",
      reply: { reply: "r1", ended_reason: "done", evidence: ["KEEP-ME"], trace: null },
    });
    state = chatReducer(state, { type: "send", text: "two" });
    state = chatReducer(state, {
      type: "reply",
      reply: { reply: "r2", ended_reason: "done", evidence: [], trace: null },
    });
    const html = render(state.messages);
    expect(html.split("KEEP-ME").length - 1).toBe(1);
    expect(html.split("PROOF FROM YOUR RECORDS").length - 1).toBe(1);
  });
});

function html_index(html: string, text: string): number {
  const index = html.indexOf(text);
  if (index < 0) throw new Error(`${text} not found in the rendered HTML`);
  return index;
}
