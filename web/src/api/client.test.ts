import { afterEach, describe, expect, it, vi } from "vitest";
import { API_URL } from "../config";
import { createApiClient } from "./client";
import { ApiError } from "./errors";
import type { OpsAuth } from "./types";

interface Call {
  url: string;
  init: RequestInit;
}

/** A fake fetch: records every call and answers with whatever `responder` returns or throws. */
function fakeFetch(responder: (call: Call) => Response | Promise<Response>) {
  const calls: Call[] = [];
  const fn = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const call = { url: String(input), init: init ?? {} };
    calls.push(call);
    return responder(call);
  }) as typeof fetch;
  return { fn, calls };
}

function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

const BASE = "http://api.test";
const AUTH: OpsAuth = { token: "secret-ops-token-123", user: "ops-user-1", role: "approver", expiresAt: "2026-12-20T20:00:00Z" };
const REPLY = { reply: "Hello", ended_reason: "answered", evidence: [], trace: null };

const headersOf = (call: Call) => (call.init.headers ?? {}) as Record<string, string>;
const bodyOf = (call: Call) => JSON.parse(String(call.init.body));

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("URLs, methods and bodies", () => {
  it("trims the trailing slash of the base URL and posts the customer id once, to create the session", async () => {
    const { fn, calls } = fakeFetch(() => json({ session_id: "s1", customer_id: 2 }, 201));
    const session = await createApiClient({ baseUrl: `${BASE}///`, fetchFn: fn }).createSession(2);
    expect(session).toEqual({ session_id: "s1", customer_id: 2 });
    expect(calls[0].url).toBe(`${BASE}/api/sessions`);
    expect(calls[0].init.method).toBe("POST");
    expect(bodyOf(calls[0])).toEqual({ customer_id: 2 });
  });

  it("uses VITE_API_URL (through config) when no base URL is given", async () => {
    const { fn, calls } = fakeFetch(() => json({ session_id: "s1", customer_id: 1 }, 201));
    await createApiClient({ fetchFn: fn }).createSession(1);
    expect(calls[0].url).toBe(`${API_URL}/api/sessions`);
  });

  it("sends a message with only the text (no customer id) and returns evidence and trace", async () => {
    const reply = {
      reply: "Your refund is processed.",
      ended_reason: "answered",
      evidence: ["Refund Rs 799 · PROCESSED · order DM-10001"],
      trace: null,
    };
    const { fn, calls } = fakeFetch(() => json(reply));
    const result = await createApiClient({ baseUrl: BASE, fetchFn: fn }).sendMessage("a/b", "where is my refund?");
    expect(result).toEqual(reply);
    expect(calls[0].url).toBe(`${BASE}/api/sessions/a%2Fb/messages`);
    expect(bodyOf(calls[0])).toEqual({ text: "where is my refund?" });
  });

  it("lists approvals with the status filter and limit in the query", async () => {
    const { fn, calls } = fakeFetch(() => json([]));
    const client = createApiClient({ baseUrl: BASE, fetchFn: fn });
    await client.listApprovals(AUTH);
    await client.listApprovals(AUTH, "all", 10);
    expect(calls[0].url).toBe(`${BASE}/api/ops/approvals?status=pending&limit=50`);
    expect(calls[1].url).toBe(`${BASE}/api/ops/approvals?status=all&limit=10`);
    expect(calls[0].init.method).toBe("GET");
  });

  it("reads one approval, and approves and denies with an optional note", async () => {
    const { fn, calls } = fakeFetch(() => json({ approval_id: 7 }));
    const client = createApiClient({ baseUrl: BASE, fetchFn: fn });
    await client.getApproval(AUTH, 7);
    await client.approve(AUTH, 7);
    await client.deny(AUTH, 7, "wrong order");
    expect(calls.map((c) => [c.init.method, c.url])).toEqual([
      ["GET", `${BASE}/api/ops/approvals/7`],
      ["POST", `${BASE}/api/ops/approvals/7/approve`],
      ["POST", `${BASE}/api/ops/approvals/7/deny`],
    ]);
    expect(calls[1].init.body).toBeUndefined();
    expect(bodyOf(calls[2])).toEqual({ note: "wrong order" });
  });
});

describe("the ops token", () => {
  it("is sent only as a Bearer header on ops calls, never in a URL, and never on chat calls", async () => {
    const { fn, calls } = fakeFetch(() => json([]));
    const client = createApiClient({ baseUrl: BASE, fetchFn: fn });
    await client.listApprovals(AUTH);
    await client.getApproval(AUTH, 1);
    await client.approve(AUTH, 1, "ok");
    await client.deny(AUTH, 1);
    for (const call of calls) {
      expect(headersOf(call)["Authorization"]).toBe(`Bearer ${AUTH.token}`);
      expect(headersOf(call)["X-Ops-Key"]).toBeUndefined();
      expect(call.url).not.toContain(AUTH.token);
      expect(call.url).not.toContain(AUTH.user);
    }
    await client.createSession(1);
    await client.sendMessage("s1", "hi");
    for (const call of calls.slice(4)) {
      expect(headersOf(call)["Authorization"]).toBeUndefined();
    }
  });

  it("logs in with a JSON body, maps the reply, and sends no Authorization header", async () => {
    const { fn, calls } = fakeFetch(() =>
      json({ token: "tok-1", username: "priya", role: "viewer", expires_at: "2026-12-20T20:00:00Z" }),
    );
    const client = createApiClient({ baseUrl: BASE, fetchFn: fn });
    const auth = await client.login("priya", "a-long-passphrase");
    expect(auth).toEqual({ token: "tok-1", user: "priya", role: "viewer", expiresAt: "2026-12-20T20:00:00Z" });
    expect(calls[0].url).toBe(`${BASE}/api/ops/auth/login`);
    expect(bodyOf(calls[0])).toEqual({ username: "priya", password: "a-long-passphrase" });
    expect(headersOf(calls[0])["Authorization"]).toBeUndefined();
    expect(calls[0].url).not.toContain("a-long-passphrase");
  });

  it("logs out with the Bearer token and accepts the empty 204 answer", async () => {
    const { fn, calls } = fakeFetch(() => new Response(null, { status: 204 }));
    const client = createApiClient({ baseUrl: BASE, fetchFn: fn });
    await expect(client.logout(AUTH)).resolves.toBeUndefined();
    expect(calls[0].url).toBe(`${BASE}/api/ops/auth/logout`);
    expect(headersOf(calls[0])["Authorization"]).toBe(`Bearer ${AUTH.token}`);
  });

  it("does not send an ops call at all without a token", async () => {
    const { fn, calls } = fakeFetch(() => json([]));
    const client = createApiClient({ baseUrl: BASE, fetchFn: fn });
    await expect(client.listApprovals({ ...AUTH, token: "" })).rejects.toMatchObject({ kind: "unauthorized" });
    expect(calls).toEqual([]);
  });

  it("never touches localStorage or sessionStorage", async () => {
    const trap = new Proxy({}, { get: () => { throw new Error("storage was touched"); } });
    vi.stubGlobal("localStorage", trap);
    vi.stubGlobal("sessionStorage", trap);
    const { fn } = fakeFetch(() => json(REPLY));
    const client = createApiClient({ baseUrl: BASE, fetchFn: fn });
    await client.sendMessage("s1", "hi");
    await client.listApprovals(AUTH);
  });

  it("refuses an empty token before any request is made", async () => {
    const { fn, calls } = fakeFetch(() => json([]));
    const client = createApiClient({ baseUrl: BASE, fetchFn: fn });
    await expect(client.listApprovals({ ...AUTH, token: "" })).rejects.toMatchObject({ kind: "unauthorized" });
    await expect(client.approve({ ...AUTH, token: "", user: "" }, 1)).rejects.toMatchObject({ kind: "unauthorized" });
    expect(calls).toHaveLength(0);
  });
});

describe("errors", () => {
  it.each([
    [409, "busy"],
    [429, "rate_limited"],
    [401, "unauthorized"],
    [403, "unauthorized"],
    [404, "not_found"],
    [400, "invalid"],
    [422, "invalid"],
    [503, "unavailable"],
    [500, "server"],
    [502, "server"],
  ])("maps HTTP %i to %s", async (status, kind) => {
    const { fn } = fakeFetch(() => json({ detail: "server text that must not be shown" }, status));
    const error = await createApiClient({ baseUrl: BASE, fetchFn: fn })
      .sendMessage("s1", "hi")
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ kind, status });
    expect((error as ApiError).message).not.toContain("server text");
  });

  it("reads Retry-After on a 429 when it is a plain number of seconds", async () => {
    const responses = [
      json({}, 429, { "Retry-After": "30" }),
      json({}, 429, { "Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT" }),
      json({}, 429),
    ];
    const { fn } = fakeFetch(() => responses.shift() as Response);
    const client = createApiClient({ baseUrl: BASE, fetchFn: fn });
    const wait = async () => ((await client.sendMessage("s", "x").catch((e: unknown) => e)) as ApiError).retryAfterSeconds;
    expect(await wait()).toBe(30);
    expect(await wait()).toBeNull();
    expect(await wait()).toBeNull();
  });

  it("gives 'network' when fetch itself fails", async () => {
    const { fn } = fakeFetch(() => {
      throw new TypeError("fetch failed");
    });
    await expect(createApiClient({ baseUrl: BASE, fetchFn: fn }).createSession(1)).rejects.toMatchObject({
      kind: "network",
    });
  });

  it("gives 'server' when a good status carries a body that is not JSON", async () => {
    const { fn } = fakeFetch(() => new Response("<html>oops</html>", { status: 200 }));
    await expect(createApiClient({ baseUrl: BASE, fetchFn: fn }).sendMessage("s", "x")).rejects.toMatchObject({
      kind: "server",
    });
  });

  it("gives 'timeout' when the server does not answer in time, using the chat timeout for messages", async () => {
    vi.useFakeTimers();
    const hanging = (_input: RequestInfo | URL, init?: RequestInit) =>
      new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      });
    const client = createApiClient({
      baseUrl: BASE,
      fetchFn: hanging as typeof fetch,
      messageTimeoutMs: 5_000,
      defaultTimeoutMs: 1_000,
    });

    let chatDone = false;
    const chat = client.sendMessage("s", "x").catch((e: unknown) => {
      chatDone = true;
      return e;
    });
    await vi.advanceTimersByTimeAsync(1_500); // past the short timeout, before the chat one
    expect(chatDone).toBe(false);
    await vi.advanceTimersByTimeAsync(4_000);
    expect(await chat).toMatchObject({ kind: "timeout" });

    const other = client.createSession(1).catch((e: unknown) => e);
    await vi.advanceTimersByTimeAsync(1_100);
    expect(await other).toMatchObject({ kind: "timeout" });
  });

  it("uses a 90 second chat timeout by default", async () => {
    const { MESSAGE_TIMEOUT_MS } = await import("./client");
    expect(MESSAGE_TIMEOUT_MS).toBe(90_000);
  });
});
