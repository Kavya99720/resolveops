import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { createApiClient } from "../api/client";
import type { OrderRow } from "../api/types";
import { orderStatusLabel } from "../labels";
import { Composer } from "./Composer";
import { OrderPicker } from "./OrderPicker";
import { fillTextFor, orderLabel } from "./orders";

const KETTLE: OrderRow = {
  order_id: "DM-10007",
  status: "CONFIRMED",
  placed_on: "10 Nov 2026",
  total: "Rs 1,299",
  summary: "Steel Kettle",
  item_name: "Steel Kettle",
};
const NO_DETAIL: OrderRow = { ...KETTLE, order_id: "DM-10008", summary: null, item_name: null };

describe("fill-in text", () => {
  it("names the item and the order, and ends with a colon and a space", () => {
    expect(fillTextFor(KETTLE)).toBe("My Steel Kettle order DM-10007: ");
  });

  it("leaves the item out when there is no item name", () => {
    expect(fillTextFor(NO_DETAIL)).toBe("My order DM-10008: ");
  });
});

describe("order label", () => {
  it("shows id, item summary, status, date and total", () => {
    expect(orderLabel(KETTLE)).toBe("DM-10007 · Steel Kettle · Confirmed · 10 Nov 2026 · Rs 1,299");
  });

  it("skips the summary when it is null", () => {
    expect(orderLabel(NO_DETAIL)).toBe("DM-10008 · Confirmed · 10 Nov 2026 · Rs 1,299");
  });

  it("uses friendly status words and a safe fallback", () => {
    expect(orderStatusLabel("PARTIALLY_DELIVERED")).toBe("Partly delivered");
    expect(orderStatusLabel("RTO")).toBe("Returned to seller");
    expect(orderStatusLabel("SHIPPED")).toBe("Shipped");
    expect(orderStatusLabel("DELIVERED")).toBe("Delivered");
    expect(orderStatusLabel("<b>weird</b>")).toBe("Status not recognised");
    expect(orderStatusLabel("toString")).toBe("Status not recognised");
  });
});

describe("the message box (the path that was broken in the browser)", () => {
  it("shows exactly the value its parent gives it, so a pick can fill it", () => {
    // ChatScreen owns the text and passes fillTextFor(order) down; the input must render it.
    const html = renderToString(
      <Composer disabled={false} value={fillTextFor(KETTLE)} onChange={() => {}} onSend={() => {}} />,
    );
    expect(html).toContain('value="My Steel Kettle order DM-10007: "');
  });
});

describe("order picker", () => {
  it("is a collapsed details with a counted title, and disables the buttons while sending", () => {
    // renderToString puts invisible <!-- --> comments between text pieces; remove them before comparing text.
    const html = renderToString(<OrderPicker orders={[KETTLE, NO_DETAIL]} disabled onPick={() => {}} />).replace(
      /<!--.*?-->/g,
      "",
    );
    expect(html).toContain("<details");
    expect(html).not.toMatch(/<details[^>]*open/);
    expect(html).toContain("Your recent orders (2)");
    expect(html).toContain("DM-10007 · Steel Kettle");
    expect(html).toContain("DM-10008");
    expect(html.match(/<button[^>]*disabled/g)).toHaveLength(2);
  });

  it("renders nothing when there are no orders", () => {
    expect(renderToString(<OrderPicker orders={[]} disabled={false} onPick={() => {}} />)).toBe("");
  });

  it("escapes HTML in a summary", () => {
    const evil = { ...KETTLE, summary: "<img src=x onerror=alert(1)>" };
    const html = renderToString(<OrderPicker orders={[evil]} disabled={false} onPick={() => {}} />);
    expect(html).not.toContain("<img");
  });
});

describe("listOrders", () => {
  it("GETs /api/sessions/{id}/orders with no body and no custom headers", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    const fetchFn = (async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({ url: String(input), init: init ?? {} });
      return new Response(JSON.stringify([KETTLE]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as typeof fetch;
    const rows = await createApiClient({ baseUrl: "http://api.test", fetchFn }).listOrders("s 1");
    expect(rows).toEqual([KETTLE]);
    expect(calls[0].url).toBe("http://api.test/api/sessions/s%201/orders");
    expect(calls[0].init.method).toBe("GET");
    expect(calls[0].init.body).toBeUndefined();
    expect(calls[0].init.headers).toEqual({});
  });
});
