import { describe, expect, it } from "vitest";
import { ApiError } from "../api/errors";
import type { MessageReply } from "../api/types";
import { chatReducer, initialChatState } from "./chatState";
import type { ChatAction, ChatState } from "./chatState";

const REPLY: MessageReply = {
  reply: "Your refund is initiated.",
  ended_reason: "answered",
  evidence: ["Order DM-10001 · DELIVERED"],
  trace: null,
};

const run = (state: ChatState, ...actions: ChatAction[]) => actions.reduce(chatReducer, state);
const start = () => initialChatState("Hello Asha");

describe("chat state", () => {
  it("starts with the greeting as an agent message", () => {
    const state = start();
    expect(state.messages).toEqual([{ id: 1, role: "agent", text: "Hello Asha" }]);
    expect(state.phase).toBe("idle");
  });

  it("send adds the customer bubble and starts a turn", () => {
    const state = run(start(), { type: "send", text: "  hi there  " });
    expect(state.phase).toBe("sending");
    expect(state.messages.at(-1)).toMatchObject({ role: "customer", text: "hi there" });
    expect(state.pendingText).toBe("hi there");
  });

  it("ignores empty text and a second send while a turn is running", () => {
    expect(run(start(), { type: "send", text: "   " })).toEqual(start());
    const sending = run(start(), { type: "send", text: "one" });
    expect(chatReducer(sending, { type: "send", text: "two" })).toBe(sending);
  });

  it("reply adds the agent bubble (keeping evidence and trace for later) and ends the turn", () => {
    const state = run(start(), { type: "send", text: "hi" }, { type: "reply", reply: REPLY });
    expect(state.phase).toBe("idle");
    expect(state.pendingText).toBeNull();
    expect(state.messages.at(-1)).toMatchObject({
      role: "agent",
      text: REPLY.reply,
      evidence: REPLY.evidence,
      trace: null,
    });
  });

  it("ignores a reply or a failure when no turn is running", () => {
    expect(chatReducer(start(), { type: "reply", reply: REPLY })).toEqual(start());
    expect(chatReducer(start(), { type: "fail", error: new ApiError("network") })).toEqual(start());
  });

  it("a failure keeps the customer's text and shows the error", () => {
    const error = new ApiError("busy", 409);
    const state = run(start(), { type: "send", text: "hi" }, { type: "fail", error });
    expect(state.phase).toBe("error");
    expect(state.error).toBe(error);
    expect(state.pendingText).toBe("hi");
    expect(state.messages).toHaveLength(2); // greeting and the customer's bubble
  });

  it("retry sends the same turn again without a second customer bubble", () => {
    const failed = run(start(), { type: "send", text: "hi" }, { type: "fail", error: new ApiError("timeout") });
    const retrying = chatReducer(failed, { type: "retry" });
    expect(retrying.phase).toBe("sending");
    expect(retrying.error).toBeNull();
    expect(retrying.messages).toHaveLength(2);
    const done = chatReducer(retrying, { type: "reply", reply: REPLY });
    expect(done.messages.map((m) => m.role)).toEqual(["agent", "customer", "agent"]);
  });

  it("retry does nothing unless the chat is in the error state", () => {
    const idle = start();
    expect(chatReducer(idle, { type: "retry" })).toBe(idle);
    const sending = run(start(), { type: "send", text: "hi" });
    expect(chatReducer(sending, { type: "retry" })).toBe(sending);
  });

  it("dismiss closes an error that cannot be retried", () => {
    const failed = run(start(), { type: "send", text: "hi" }, { type: "fail", error: new ApiError("invalid", 422) });
    const state = chatReducer(failed, { type: "dismiss" });
    expect(state).toMatchObject({ phase: "idle", error: null, pendingText: null });
    expect(state.messages).toHaveLength(2);
  });

  it("gives every message a unique id", () => {
    const state = run(
      start(),
      { type: "send", text: "a" },
      { type: "reply", reply: REPLY },
      { type: "send", text: "b" },
      { type: "reply", reply: REPLY },
    );
    const ids = state.messages.map((m) => m.id);
    expect(new Set(ids).size).toBe(ids.length);
  });
});
