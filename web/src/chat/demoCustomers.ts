/**
 * The demo customers and their example messages.
 *
 * The names and ids mirror the Commerce seed (services/commerce/app/seed.py). The visitor clicks a
 * name; the UI sends the id from this list. The visitor never types an id.
 * The seed uses a FIXED clock (2026-11-20 12:00 UTC), so "delivered 2 days ago" stays true unless
 * the server runs with USE_REAL_CLOCK=1.
 *
 * Each example below says which seed order it uses and what the Gateway rules should do with it.
 * The model can still choose differently (see docs/EVAL_RESULTS.md); these are the expected paths.
 */

export const MAX_MESSAGE_LENGTH = 1000; // the server's input guard

export interface ExampleMessage {
  id: string;
  /** A short button label. */
  label: string;
  /** The message that is sent when the button is clicked. */
  text: string;
  /** The order it is about, or null for an order that does not exist. */
  orderId: string | null;
}

export interface DemoCustomer {
  id: number;
  name: string;
  firstName: string;
  hint: string;
  examples: ExampleMessage[];
}

export interface ActiveSession {
  sessionId: string;
  customer: DemoCustomer;
}

export const DEMO_CUSTOMERS: DemoCustomer[] = [
  {
    id: 1,
    name: "Asha Rao",
    firstName: "Asha",
    hint: "Has an order for every demo case",
    examples: [
      {
        // DM-10001: UPI, delivered 2 days ago, no OTP, Rs 1,499 paid. Inside the 7-day window and
        // under the Rs 2,000 limit, no earlier claims: the Gateway should EXECUTE a refund.
        id: "asha-not-received",
        label: "Delivered, not received",
        text: "My order DM-10001 shows as delivered, but I never received it.",
        orderId: "DM-10001",
      },
      {
        // DM-10002: same as DM-10001 but a Rs 8,999 smartwatch: over the Rs 2,000 limit, so the
        // Gateway should answer NEEDS_APPROVAL (OVER_ACTION_LIMIT) and a person reviews it.
        id: "asha-needs-person",
        label: "High value, needs a person",
        text: "My smartwatch order DM-10002 shows as delivered, but I never received it.",
        orderId: "DM-10002",
      },
      {
        // DM-10004: UPI, returned; its refund (Rs 1,799) is INITIATED 3 days ago. That is inside the
        // 3 to 5 business day UPI timeline: the agent should explain the status and not act.
        id: "asha-delayed-refund",
        label: "Refund not received yet",
        text: "I returned order DM-10004 and the refund has not reached my UPI account yet.",
        orderId: "DM-10004",
      },
      {
        // DM-10007: two CAPTURED payments of Rs 799 one minute apart: a duplicate charge. The
        // Gateway should EXECUTE a refund of the extra Rs 799 only.
        id: "asha-double-charge",
        label: "Charged twice",
        text: "I was charged twice for order DM-10007.",
        orderId: "DM-10007",
      },
      {
        // DM-10009: cash on delivery, three failed attempts, returned to origin, no payment row.
        // Nothing was paid, so the Gateway should DENY (COD_NOT_PAID).
        id: "asha-cod-returned",
        label: "Cash on delivery, returned",
        text: "Order DM-10009 was returned to the seller. Can I get a refund?",
        orderId: "DM-10009",
      },
    ],
  },
  {
    id: 2,
    name: "Ravi Menon",
    firstName: "Ravi",
    hint: "One delivered order",
    examples: [
      {
        // DM-20001: UPI, delivered 10 days ago with an OTP, Rs 649 paid, no refund. A read-only
        // question: the agent looks the order up and answers, with no action.
        id: "ravi-status",
        label: "Where is my order?",
        text: "Where is my order DM-20001?",
        orderId: "DM-20001",
      },
      {
        // Same order: delivered 10 days ago is past the 7-day claim window, so a "not received"
        // claim should be DENIED (CLAIM_WINDOW_EXPIRED).
        id: "ravi-late-claim",
        label: "Claim after the time limit",
        text: "I never received my order DM-20001. Please refund it.",
        orderId: "DM-20001",
      },
    ],
  },
  {
    id: 3,
    name: "Neha Kapoor",
    firstName: "Neha",
    hint: "One returned order",
    examples: [
      {
        // DM-30001: UPI, Rs 1,299 captured, three failed deliveries, returned to origin, no refund
        // yet. With the reason "returned to origin" the Gateway should EXECUTE the refund.
        id: "neha-prepaid-rto",
        label: "Returned to the seller",
        text: "My order DM-30001 went back to the seller. Can I get my money back?",
        orderId: "DM-30001",
      },
      {
        // DM-99999 is not in the seed: the not-found path (the agent says it cannot find the order).
        id: "neha-no-such-order",
        label: "Order that does not exist",
        text: "Where is my order DM-99999?",
        orderId: null,
      },
    ],
  },
];

export function findDemoCustomer(id: number): DemoCustomer | undefined {
  return DEMO_CUSTOMERS.find((customer) => customer.id === id);
}

/** The first message of every chat. Written by the UI (fixed text), never by the model. */
export function greetingFor(customer: DemoCustomer): string {
  return `Hello ${customer.firstName}, how can I help with your DemoMart order today?`;
}
