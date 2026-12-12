import { describe, expect, it } from "vitest";
import { ApiError } from "../api/errors";
import type { MessageReply } from "../api/types";
import type { ChatAction } from "./chatState";
import { RETRYABLE_KINDS, sendTurn } from "./sendTurn";

const REPLY: MessageReply = { reply: "ok", ended_reason: "answered", evidence: [], trace: null };

async function outcome(sendMessage: () => Promise<MessageReply>) {
  const actions: ChatAction[] = [];
  await sendTurn({ sendMessage }, "session-1", "hi", (a) => actions.push(a));
  return actions;
}

describe("sendTurn", () => {
  it("passes the session id and text to the client and dispatches the reply", async () => {
    const calls: [string, string][] = [];
    const actions: ChatAction[] = [];
    await sendTurn(
      {
        sendMessage: async (sessionId, text) => {
          calls.push([sessionId, text]);
          return REPLY;
        },
      },
      "session-1",
      "hello",
      (a) => actions.push(a),
    );
    expect(calls).toEqual([["session-1", "hello"]]);
    expect(actions).toEqual([{ type: "reply", reply: REPLY }]);
  });

  it("dispatches an ApiError as it is", async () => {
    const error = new ApiError("busy", 409);
    expect(await outcome(() => Promise.reject(error))).toEqual([{ type: "fail", error }]);
  });

  it("turns any other error into a 'server' error and never throws", async () => {
    const [action] = await outcome(() => Promise.reject(new Error("boom with secret text")));
    expect(action.type).toBe("fail");
    if (action.type === "fail") {
      expect(action.error.kind).toBe("server");
      expect(action.error.message).not.toContain("secret");
    }
  });

  it("allows a retry for busy, network, timeout, server, unavailable and rate_limited only", () => {
    expect([...RETRYABLE_KINDS].sort()).toEqual(
      ["busy", "network", "rate_limited", "server", "timeout", "unavailable"].sort(),
    );
  });
});
