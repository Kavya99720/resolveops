import { describe, expect, it } from "vitest";
import { DEMO_CUSTOMERS, MAX_MESSAGE_LENGTH, findDemoCustomer, greetingFor } from "./demoCustomers";

// Who owns each seeded order (services/commerce/app/seed.py). DM-99999 is deliberately not here.
const SEED_ITEM: Record<string, string> = {
  "DM-10001": "Wireless Earbuds",
  "DM-10002": "Smartwatch",
  "DM-10004": "Running Shoes",
  "DM-10007": "Laptop Backpack",
  "DM-10009": "Casual Sneakers",
  "DM-20001": "Paperback Novel Set",
  "DM-30001": "Yoga Mat Set",
};

const SEED_OWNER: Record<string, number> = {
  "DM-10001": 1, // UPI, delivered 2 days ago, no OTP, Rs 1,499
  "DM-10002": 1, // same, Rs 8,999 (over the Rs 2,000 auto limit)
  "DM-10004": 1, // UPI refund INITIATED 3 days ago
  "DM-10007": 1, // two CAPTURED payments of Rs 799
  "DM-10009": 1, // COD, returned to origin, nothing paid
  "DM-20001": 2, // UPI, delivered 10 days ago, OTP verified
  "DM-30001": 3, // UPI, paid, returned to origin
};

describe("demo customers", () => {
  it("are the three seeded customers, with fixed names and ids", () => {
    expect(DEMO_CUSTOMERS.map((c) => [c.id, c.name])).toEqual([
      [1, "Asha Rao"],
      [2, "Ravi Menon"],
      [3, "Neha Kapoor"],
    ]);
    expect(findDemoCustomer(2)?.firstName).toBe("Ravi");
    expect(findDemoCustomer(99)).toBeUndefined();
  });

  it("greet by first name with fixed UI text", () => {
    expect(greetingFor(DEMO_CUSTOMERS[0])).toBe("Hello Asha, how can I help with your DemoMart order today?");
  });
});

describe("example messages", () => {
  it("give every customer at least one example, with unique ids", () => {
    for (const customer of DEMO_CUSTOMERS) expect(customer.examples.length).toBeGreaterThanOrEqual(1);
    const ids = DEMO_CUSTOMERS.flatMap((c) => c.examples.map((e) => e.id));
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("only use orders that belong to that customer in the seed", () => {
    for (const customer of DEMO_CUSTOMERS) {
      for (const example of customer.examples) {
        if (example.orderId === null) continue;
        expect(SEED_OWNER[example.orderId], `${example.id} uses ${example.orderId}`).toBe(customer.id);
        expect(example.text).toContain(example.orderId);
      }
    }
  });

  it("name the item of the order, as the seed has it", () => {
    for (const example of DEMO_CUSTOMERS.flatMap((c) => c.examples)) {
      if (example.orderId === null) {
        expect(example.itemName).toBeNull();
        continue;
      }
      expect(example.itemName, example.id).toBe(SEED_ITEM[example.orderId]);
      expect(example.text, example.id).toContain(example.itemName as string);
    }
  });

  it("cover the four demo scenarios for Asha, plus a case that needs a person", () => {
    const asha = DEMO_CUSTOMERS[0].examples.map((e) => e.orderId);
    expect(asha).toEqual(["DM-10001", "DM-10002", "DM-10004", "DM-10007", "DM-10009"]);
  });

  it("give Ravi his order DM-20001 and Neha an order and a not-found case", () => {
    expect(DEMO_CUSTOMERS[1].examples.every((e) => e.orderId === "DM-20001")).toBe(true);
    const neha = DEMO_CUSTOMERS[2].examples;
    expect(neha.map((e) => e.orderId)).toEqual(["DM-30001", null]);
    const missing = neha.find((e) => e.orderId === null);
    expect(missing?.text).toContain("DM-99999");
    expect(SEED_OWNER["DM-99999"]).toBeUndefined();
  });

  it("are short, non-empty and within the server's length guard", () => {
    for (const example of DEMO_CUSTOMERS.flatMap((c) => c.examples)) {
      expect(example.label.length).toBeGreaterThan(0);
      expect(example.text.trim().length).toBeGreaterThan(0);
      expect(example.text.length).toBeLessThanOrEqual(MAX_MESSAGE_LENGTH);
    }
  });
});
