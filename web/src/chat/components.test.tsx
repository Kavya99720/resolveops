import type { ReactElement } from "react";
import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ApiError } from "../api/errors";
import { ChatScreen } from "./ChatScreen";
import { Composer } from "./Composer";
import { CustomerPicker } from "./CustomerPicker";
import { DEMO_CUSTOMERS } from "./demoCustomers";
import { ErrorNotice, errorNoticeLines } from "./ErrorNotice";
import { ExampleButtons } from "./ExampleButtons";
import { MessageBubble, MessageList } from "./MessageList";

const noop = () => {};
const fakeClient = {
  sendMessage: async () => {
    throw new Error("not used");
  },
  listOrders: async () => [],
  createSession: async () => {
    throw new Error("not used");
  },
};

describe("message bubbles", () => {
  it("render a reply as plain text: HTML in it comes out escaped", () => {
    const html = renderToString(
      <MessageBubble message={{ id: 1, role: "agent", text: "<img src=x onerror=alert(1)><script>x</script>" }} />,
    );
    expect(html).toContain("&lt;img src=x onerror=alert(1)&gt;");
    expect(html).not.toContain("<img");
    expect(html).not.toContain("<script");
  });

  it("tell a screen reader who spoke, and use the customer and agent styles", () => {
    const customer = renderToString(<MessageBubble message={{ id: 1, role: "customer", text: "hi" }} />);
    const agent = renderToString(<MessageBubble message={{ id: 2, role: "agent", text: "hello" }} />);
    expect(customer).toContain("bubble-customer");
    expect(customer).toContain("You said: ");
    expect(agent).toContain("bubble-agent");
    expect(agent).toContain("Support said: ");
  });
});

describe("message list", () => {
  it("is a polite live log with a name", () => {
    const html = renderToString(<MessageList messages={[]} sending={false} />);
    expect(html).toContain('role="log"');
    expect(html).toContain('aria-live="polite"');
    expect(html).toContain('aria-label="Conversation"');
    expect(html).not.toContain("Working on it");
  });

  it("shows a calm working line while a turn runs", () => {
    const html = renderToString(<MessageList messages={[]} sending />);
    expect(html).toContain('role="status"');
    expect(html).toContain("Working on it…");
  });
});

describe("composer", () => {
  it("has a real label for the input and a Send button", () => {
    const html = renderToString(<Composer disabled={false} value="" onChange={noop} onSend={noop} />);
    expect(html).toContain('for="chat-input"');
    expect(html).toContain("Message to support");
    expect(html).toMatch(/maxlength="1000"/i);
    expect(html).toContain(">Send</button>");
  });

  it("disables the input and the button while a turn runs", () => {
    const html = renderToString(<Composer disabled value="" onChange={noop} onSend={noop} />);
    expect(html).toMatch(/<input[^>]*disabled/);
    expect(html).toMatch(/<button[^>]*disabled/);
    expect(html).toContain('aria-busy="true"');
  });
});

describe("example buttons", () => {
  it("render one real button per example, and disable them while sending", () => {
    const examples = DEMO_CUSTOMERS[0].examples;
    const html = renderToString(<ExampleButtons examples={examples} disabled={false} onPick={noop} />);
    for (const example of examples) expect(html).toContain(example.label);
    expect(html.match(/<button/g)).toHaveLength(examples.length);
    const disabled = renderToString(<ExampleButtons examples={examples} disabled onPick={noop} />);
    expect(disabled.match(/disabled/g)?.length).toBe(examples.length);
  });
});

describe("error notice", () => {
  it("shows the friendly sentence and a Try again button for a busy server", () => {
    const html = renderToString(<ErrorNotice error={new ApiError("busy", 409)} onRetry={noop} />);
    expect(html).toContain('role="alert"');
    expect(html).toContain("Your previous message is still being processed.");
    expect(html).toContain("Try again");
  });

  it("adds a hint for a timeout and the wait time for a rate limit", () => {
    expect(errorNoticeLines(new ApiError("timeout"))[1]).toContain("wait a few seconds");
    expect(errorNoticeLines(new ApiError("rate_limited", 429, 30))[1]).toContain("30 seconds");
    expect(errorNoticeLines(new ApiError("rate_limited", 429))).toHaveLength(1);
  });

  it("offers Dismiss, not Try again, for an error that a retry cannot fix", () => {
    const html = renderToString(<ErrorNotice error={new ApiError("invalid", 422)} onRetry={noop} onDismiss={noop} />);
    expect(html).toContain("Dismiss");
    expect(html).not.toContain("Try again");
  });
});

describe("customer picker", () => {
  it("lists the demo customers by name only", () => {
    const html = renderToString(<CustomerPicker client={fakeClient} onPicked={noop} />);
    for (const customer of DEMO_CUSTOMERS) expect(html).toContain(customer.name);
    expect(html).not.toContain("<input"); // the visitor types no id
  });
});

/** renderToString puts invisible <!-- --> comments between text pieces; remove them before comparing text. */
const renderText = (node: ReactElement) => renderToString(node).replace(/<!--.*?-->/g, "");

describe("chat screen", () => {
  it("greets the customer, names the session and offers that customer's own examples", () => {
    for (const customer of DEMO_CUSTOMERS) {
      const html = renderText(
        <ChatScreen client={fakeClient} session={{ sessionId: "s1", customer }} onChangeCustomer={noop} />,
      );
      expect(html).toContain(`Hello ${customer.firstName}, how can I help with your DemoMart order today?`);
      expect(html).toContain(`Demo session · customer ${customer.firstName}`);
      for (const example of customer.examples) expect(html).toContain(example.label);
      expect(html).toContain("Change customer");
      expect(html).toContain("Message to support");
    }
  });

  it("does not show another customer's examples", () => {
    const ravi = DEMO_CUSTOMERS[1];
    const html = renderToString(
      <ChatScreen client={fakeClient} session={{ sessionId: "s1", customer: ravi }} onChangeCustomer={noop} />,
    );
    expect(html).not.toContain(DEMO_CUSTOMERS[0].examples[0].label);
  });
});
