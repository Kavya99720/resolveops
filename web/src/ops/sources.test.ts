import { describe, expect, it } from "vitest";

const sources = import.meta.glob("./*.{ts,tsx}", { query: "?raw", import: "default", eager: true }) as Record<
  string,
  string
>;
const files = Object.entries(sources).filter(([name]) => !name.includes(".test.") && !name.endsWith("fixtures.ts"));

describe("operator screen sources", () => {
  it("find the ops files (so this check cannot pass by scanning nothing)", () => {
    expect(files.length).toBeGreaterThanOrEqual(10);
  });

  it("never use raw HTML, browser storage, cookies or logging", () => {
    for (const [name, source] of files) {
      expect(source, name).not.toMatch(
        /dangerouslySetInnerHTML|\.innerHTML|localStorage|sessionStorage|indexedDB|document\.cookie|console\./,
      );
    }
  });

  it("never read the token out of the sign-in data to show or send it anywhere", () => {
    for (const [name, source] of files) {
      expect(source, name).not.toMatch(/\bauth\.token\b|\bopsAuth\.token\b/);
    }
  });
});
