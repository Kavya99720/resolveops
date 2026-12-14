import { describe, expect, it } from "vitest";
import { formatRupees } from "./money";

describe("formatRupees", () => {
  it("formats integer paise with Indian grouping", () => {
    expect(formatRupees(0)).toBe("Rs 0");
    expect(formatRupees(99900)).toBe("Rs 999");
    expect(formatRupees(249900)).toBe("Rs 2,499");
    expect(formatRupees(150000000)).toBe("Rs 15,00,000");
    expect(formatRupees(1234567800)).toBe("Rs 1,23,45,678");
  });

  it("shows paise only when there are some", () => {
    expect(formatRupees(249950)).toBe("Rs 2,499.50");
    expect(formatRupees(5)).toBe("Rs 0.05");
  });

  it("gives null for anything that is not a non-negative integer", () => {
    for (const bad of [1.5, -100, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 60]) {
      expect(formatRupees(bad)).toBeNull();
    }
  });
});
