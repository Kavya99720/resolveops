import { describe, expect, it } from "vitest";
import { ApiError, ERROR_MESSAGES } from "../api/errors";
import type { ApiErrorKind } from "../api/errors";
import { AUTH_LOST_NOTICE, NOT_CONFIGURED, OPERATOR_NAME_PATTERN, opsErrorMessage } from "./opsErrors";
import type { OpsContext } from "./opsErrors";

const KINDS: ApiErrorKind[] = [
  "busy",
  "rate_limited",
  "network",
  "timeout",
  "unauthorized",
  "unavailable",
  "not_found",
  "invalid",
  "server",
];
const CONTEXTS: OpsContext[] = ["signin", "queue", "detail", "decision"];

describe("opsErrorMessage", () => {
  it("gives a plain sentence for every kind in every place", () => {
    for (const kind of KINDS) {
      for (const context of CONTEXTS) {
        const sentence = opsErrorMessage(new ApiError(kind), context);
        expect(sentence.length).toBeGreaterThan(10);
        expect(sentence.endsWith(".")).toBe(true);
      }
    }
  });

  it("asks for a new sign-in when the key is not accepted, in every place", () => {
    for (const context of CONTEXTS) {
      expect(opsErrorMessage(new ApiError("unauthorized", 401), context)).toBe(AUTH_LOST_NOTICE);
      expect(opsErrorMessage(new ApiError("unauthorized", 403), context)).toBe(AUTH_LOST_NOTICE);
    }
    expect(AUTH_LOST_NOTICE).toContain("sign in again");
  });

  it("says the operator console is not available on a 503 at sign-in", () => {
    expect(opsErrorMessage(new ApiError("unavailable", 503), "signin")).toBe(NOT_CONFIGURED);
    expect(NOT_CONFIGURED).toContain("not available");
  });

  it("says the order system is unreachable, and the case still waits, on a 503 during a decision", () => {
    const sentence = opsErrorMessage(new ApiError("unavailable", 503), "decision");
    expect(sentence).toContain("order system is not reachable");
    expect(sentence).toContain("still waiting");
    expect(opsErrorMessage(new ApiError("unavailable", 503), "queue")).toBe(ERROR_MESSAGES.unavailable);
  });

  it("says the case is gone on a 404, and already decided on a 409 (not the chat 'busy' sentence)", () => {
    expect(opsErrorMessage(new ApiError("not_found", 404), "detail")).toContain("no longer there");
    const conflict = opsErrorMessage(new ApiError("busy", 409), "decision");
    expect(conflict).toContain("already decided");
    expect(conflict).not.toContain("message");
  });

  it("adds the wait time to a 429 only when the server gave one", () => {
    expect(opsErrorMessage(new ApiError("rate_limited", 429, 12), "queue")).toBe(
      `${ERROR_MESSAGES.rate_limited} Try again in 12 seconds.`,
    );
    expect(opsErrorMessage(new ApiError("rate_limited", 429), "queue")).toBe(ERROR_MESSAGES.rate_limited);
  });

  it("uses the shared sentences for network and timeout", () => {
    expect(opsErrorMessage(new ApiError("network"), "queue")).toBe(ERROR_MESSAGES.network);
    expect(opsErrorMessage(new ApiError("timeout"), "detail")).toBe(ERROR_MESSAGES.timeout);
  });

  it("explains a rejected name at sign-in and a rejected note at a decision", () => {
    expect(opsErrorMessage(new ApiError("invalid", 400), "signin")).toContain("name");
    expect(opsErrorMessage(new ApiError("invalid", 422), "decision")).toContain("500 characters");
  });
});

describe("operator name pattern", () => {
  it("matches what the server accepts", () => {
    for (const ok of ["priya", "abc", "p.sharma@demo", "a-b_c", "Priya", "x".repeat(60)]) {
      expect(OPERATOR_NAME_PATTERN.test(ok)).toBe(true);
    }
    for (const bad of ["", "ab", "x".repeat(61), "priya demo", "priya!", "<b>", "a/b", "é"]) {
      expect(OPERATOR_NAME_PATTERN.test(bad)).toBe(false);
    }
  });
});
