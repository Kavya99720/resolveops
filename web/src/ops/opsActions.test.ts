import { describe, expect, it } from "vitest";
import { createApiClient } from "../api/client";
import { ApiError } from "../api/errors";
import type { OpsAuth } from "../api/types";
import { AUTH_LOST_NOTICE, NOT_CONFIGURED } from "./opsErrors";
import { KEY, decisionResult, detail, summary } from "./fixtures";
import { loadDetail, loadQueue, signIn, submitDecision } from "./opsActions";
import type { OpsClient } from "./opsActions";
import type { OpsAction } from "./opsState";

const AUTH: OpsAuth = { token: KEY, user: "priya", role: "approver", expiresAt: "2026-12-20T20:00:00Z" };

function makeClient(overrides: Partial<OpsClient> = {}) {
  const calls: string[] = [];
  const client: OpsClient = {
    listApprovals: async (_auth, status, limit) => {
      calls.push(`list:${status}:${limit ?? ""}`);
      return [summary()];
    },
    getApproval: async (_auth, id) => {
      calls.push(`get:${id}`);
      return detail();
    },
    approve: async (_auth, id, note) => {
      calls.push(`approve:${id}:${note ?? ""}`);
      return decisionResult();
    },
    deny: async (_auth, id, note) => {
      calls.push(`deny:${id}:${note ?? ""}`);
      return decisionResult({ approval_status: "REJECTED", action_status: "REJECTED" });
    },
    login: async (username, password) => {
      calls.push(`login:${username}:${password === "" ? "" : "pw"}`);
      return AUTH;
    },
    logout: async () => {
      calls.push("logout");
    },
    ...overrides,
  };
  return { client, calls };
}

function makeCallbacks() {
  const actions: OpsAction[] = [];
  let authLost = 0;
  return {
    callbacks: { dispatch: (action: OpsAction) => actions.push(action), onAuthLost: () => (authLost += 1) },
    actions,
    authLost: () => authLost,
  };
}

const failing = (error: unknown) => async () => {
  throw error;
};

describe("loadQueue and loadDetail", () => {
  it("load the queue for the chosen filter and report it with its sequence number", async () => {
    const { client, calls } = makeClient();
    const { callbacks, actions } = makeCallbacks();
    await loadQueue(client, AUTH, "all", 4, callbacks);
    expect(calls).toEqual(["list:all:"]);
    expect(actions).toEqual([{ type: "listLoaded", seq: 4, items: [summary()] }]);
  });

  it("load one case", async () => {
    const { client, calls } = makeClient();
    const { callbacks, actions } = makeCallbacks();
    await loadDetail(client, AUTH, 12, 2, callbacks);
    expect(calls).toEqual(["get:12"]);
    expect(actions).toEqual([{ type: "detailLoaded", seq: 2, detail: detail() }]);
  });

  it("report a failure as an action, and turn an odd error into a server error", async () => {
    const { client } = makeClient({ listApprovals: failing(new Error("boom")), getApproval: failing(new ApiError("not_found", 404)) });
    const { callbacks, actions, authLost } = makeCallbacks();
    await loadQueue(client, AUTH, "pending", 1, callbacks);
    await loadDetail(client, AUTH, 12, 2, callbacks);
    expect(actions).toHaveLength(2);
    expect(actions[0]).toMatchObject({ type: "listFailed", seq: 1 });
    expect(actions[1]).toMatchObject({ type: "detailFailed", seq: 2 });
    const first = actions[0];
    expect(first.type === "listFailed" && first.error.kind).toBe("server");
    expect(authLost()).toBe(0);
  });

  it("call onAuthLost, and dispatch nothing, when the key is rejected", async () => {
    const rejected = failing(new ApiError("unauthorized", 401));
    const { client } = makeClient({ listApprovals: rejected, getApproval: failing(new ApiError("unauthorized", 403)) });
    const { callbacks, actions, authLost } = makeCallbacks();
    await loadQueue(client, AUTH, "pending", 1, callbacks);
    await loadDetail(client, AUTH, 12, 2, callbacks);
    expect(actions).toEqual([]);
    expect(authLost()).toBe(2);
  });
});

describe("submitDecision", () => {
  it("approves with a trimmed note and reports the result", async () => {
    const { client, calls } = makeClient();
    const { callbacks, actions } = makeCallbacks();
    expect(await submitDecision(client, AUTH, 12, "approve", "  checked the bank  ", callbacks)).toBe(true);
    expect(calls).toEqual(["approve:12:checked the bank"]);
    expect(actions).toEqual([{ type: "decided", result: decisionResult() }]);
  });

  it("denies, and sends no note when the note is blank", async () => {
    const { client, calls } = makeClient();
    const { callbacks, actions } = makeCallbacks();
    expect(await submitDecision(client, AUTH, 12, "deny", "   ", callbacks)).toBe(true);
    expect(calls).toEqual(["deny:12:"]);
    expect(actions[0].type).toBe("decided");
  });

  it("reports a failure and returns false, so the screen does not reload as if it had worked", async () => {
    const error = new ApiError("unavailable", 503);
    const { client } = makeClient({ approve: failing(error) });
    const { callbacks, actions } = makeCallbacks();
    expect(await submitDecision(client, AUTH, 12, "approve", "", callbacks)).toBe(false);
    expect(actions).toEqual([{ type: "decideFailed", error }]);
  });

  it("signs the operator out when the key is rejected during a decision", async () => {
    const { client } = makeClient({ deny: failing(new ApiError("unauthorized", 401)) });
    const { callbacks, actions, authLost } = makeCallbacks();
    expect(await submitDecision(client, AUTH, 12, "deny", "", callbacks)).toBe(false);
    expect(actions).toEqual([]);
    expect(authLost()).toBe(1);
  });
});

describe("signIn", () => {
  it("rejects a bad username or an empty password without calling the server", async () => {
    const { client, calls } = makeClient();
    expect((await signIn(client, "", KEY)).ok).toBe(false);
    expect((await signIn(client, "ab", KEY)).ok).toBe(false);
    expect((await signIn(client, "bad<name>", KEY)).ok).toBe(false);
    const noPassword = await signIn(client, "priya", "");
    expect(noPassword).toEqual({ ok: false, message: "Enter your password." });
    expect(calls).toEqual([]);
  });

  it("logs in with the trimmed username and returns what the server reported", async () => {
    const { client, calls } = makeClient();
    const result = await signIn(client, "  priya  ", KEY);
    expect(result).toEqual({ ok: true, auth: AUTH });
    expect(calls).toEqual(["login:priya:pw"]);
  });

  it("gives one sentence for every refusal (wrong password, unknown user, locked)", async () => {
    const { client } = makeClient({ login: failing(new ApiError("unauthorized", 401)) });
    expect(await signIn(client, "priya", KEY)).toEqual({ ok: false, message: AUTH_LOST_NOTICE });
  });

  it("says the console is not available on a 503", async () => {
    const { client } = makeClient({ login: failing(new ApiError("unavailable", 503)) });
    expect(await signIn(client, "priya", KEY)).toEqual({ ok: false, message: NOT_CONFIGURED });
  });

  it("never puts the password into the failure message", async () => {
    for (const error of [new ApiError("network"), new ApiError("server", 500), new Error(KEY)]) {
      const { client } = makeClient({ login: failing(error) });
      const result = await signIn(client, "priya", KEY);
      expect(JSON.stringify(result)).not.toContain(KEY);
    }
  });
});

describe("the token and the real client", () => {
  function recordingClient(status: number) {
    const urls: string[] = [];
    const headers: Array<Record<string, string>> = [];
    const client = createApiClient({
      baseUrl: "http://agent.test",
      fetchFn: async (input, init) => {
        urls.push(String(input));
        headers.push((init?.headers ?? {}) as Record<string, string>);
        return new Response(status === 200 ? "[]" : "{}", { status });
      },
    });
    return { client, urls, headers };
  }

  it("sends the token only as a Bearer header, never in the URL", async () => {
    const { client, urls, headers } = recordingClient(200);
    await loadQueue(client, AUTH, "pending", 1, makeCallbacks().callbacks);
    await submitDecision(client, AUTH, 12, "deny", "note", makeCallbacks().callbacks);
    expect(urls.length).toBe(2);
    for (const url of urls) expect(url).not.toContain(KEY);
    for (const sent of headers) expect(sent["Authorization"]).toBe(`Bearer ${KEY}`);
  });

  it("turns a real 503 into the not-available message, and a real 401 or 403 into the sign-in notice", async () => {
    expect(await signIn(recordingClient(503).client, "priya", "pw-123456789")).toEqual({
      ok: false,
      message: NOT_CONFIGURED,
    });
    expect(await signIn(recordingClient(401).client, "priya", "pw-123456789")).toEqual({
      ok: false,
      message: AUTH_LOST_NOTICE,
    });
    expect(await signIn(recordingClient(403).client, "priya", "pw-123456789")).toEqual({
      ok: false,
      message: AUTH_LOST_NOTICE,
    });
  });
});
