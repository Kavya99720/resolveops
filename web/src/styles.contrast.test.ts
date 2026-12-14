import { describe, expect, it } from "vitest";
import css from "./styles.css?raw";

/** The solid colour of a CSS variable, read from styles.css. Only plain 6-digit hex values count. */
function color(name: string): string {
  if (css.length === 0) throw new Error("styles.css was read as an empty string (see css.include in vite.config.ts)");
  const match = new RegExp(`--${name}:\\s*(#[0-9a-fA-F]{6})\\s*;`).exec(css);
  if (!match) throw new Error(`--${name} is not a plain 6-digit hex colour in styles.css`);
  return match[1];
}

function luminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
  const lin = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

function ratio(foreground: string, background: string): number {
  const [a, b] = [luminance(color(foreground)), luminance(color(background))];
  return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
}

describe("contrast (WCAG AA)", () => {
  it("reads the real styles.css (not an empty file)", () => {
    expect(css).toContain(":root");
    expect(color("bg")).toMatch(/^#[0-9a-f]{6}$/i);
  });

  it.each([
    ["text", "bg"],
    ["muted", "bg"],
    ["text", "panel-solid"],
    ["muted", "panel-solid"],
    ["customer-text", "customer-bg"],
    ["on-accent", "accent"],
    ["ok", "panel-solid"],
    ["accent", "panel-solid"], // the current step in the decision trail strip
  ])("text %s on %s is at least 4.5:1", (foreground, background) => {
    expect(ratio(foreground, background)).toBeGreaterThanOrEqual(4.5);
  });

  it.each([
    ["accent", "bg"], // the focus ring
    ["accent", "panel-solid"],
    ["line", "bg"], // borders of buttons and inputs
    ["line", "panel-solid"],
  ])("non-text %s on %s is at least 3:1", (foreground, background) => {
    expect(ratio(foreground, background)).toBeGreaterThanOrEqual(3);
  });
});
