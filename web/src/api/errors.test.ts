import { describe, expect, it } from "vitest";
import { ApiError, ERROR_MESSAGES, kindForStatus, parseRetryAfter } from "./errors";

describe("parseRetryAfter", () => {
  it.each([
    ["30", 30],
    [" 5 ", 5],
    ["0", 0],
    [null, null],
    ["", null],
    ["-3", null],
    ["1.5", null],
    ["Wed, 21 Oct 2026 07:28:00 GMT", null],
  ])("reads %j as %j", (input, expected) => {
    expect(parseRetryAfter(input)).toBe(expected);
  });
});

describe("kindForStatus", () => {
  it("sends every other status to 'server'", () => {
    expect(kindForStatus(418)).toBe("server");
    expect(kindForStatus(504)).toBe("server");
  });
});

describe("ApiError", () => {
  it("carries a fixed friendly sentence for each kind", () => {
    const error = new ApiError("busy", 409);
    expect(error.message).toBe(ERROR_MESSAGES.busy);
    expect(error).toBeInstanceOf(Error);
    expect(error.status).toBe(409);
    expect(error.retryAfterSeconds).toBeNull();
  });

  it("has a non-empty sentence for every kind", () => {
    for (const message of Object.values(ERROR_MESSAGES)) expect(message.length).toBeGreaterThan(10);
  });
});
