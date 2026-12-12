import { describe, expect, it } from "vitest";
import appSource from "../App.tsx?raw";

const chatSources = import.meta.glob("./*.{ts,tsx}", { query: "?raw", import: "default", eager: true }) as Record<
  string,
  string
>;
const files = Object.entries(chatSources).filter(([name]) => !name.includes(".test."));

describe("chat sources", () => {
  it("find the chat files (so this check cannot pass by scanning nothing)", () => {
    expect(files.length).toBeGreaterThanOrEqual(10);
  });

  it("never use dangerouslySetInnerHTML, innerHTML or browser storage", () => {
    for (const [name, source] of [...files, ["App.tsx", appSource] as [string, string]]) {
      expect(source, name).not.toMatch(/dangerouslySetInnerHTML|\.innerHTML|localStorage|sessionStorage/);
    }
  });
});
