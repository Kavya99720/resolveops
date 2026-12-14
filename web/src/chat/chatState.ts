import type { ApiError } from "../api/errors";
import type { MessageReply, Trace } from "../api/types";

export type Role = "customer" | "agent";

export interface ChatMessage {
  id: number;
  role: Role;
  /** Shown as plain text only. */
  text: string;
  /** This reply's own evidence lines, shown as chips under its bubble (EvidenceChips). */
  evidence?: string[];
  /** Kept for the trace panel (a later step); not shown yet. */
  trace?: Trace | null;
}

export type Phase = "idle" | "sending" | "error";

export interface ChatState {
  messages: ChatMessage[];
  phase: Phase;
  error: ApiError | null;
  /** The customer text of the turn that is running or failed; used for "Try again". */
  pendingText: string | null;
  nextId: number;
}

export type ChatAction =
  | { type: "send"; text: string }
  | { type: "reply"; reply: MessageReply }
  | { type: "fail"; error: ApiError }
  | { type: "retry" }
  | { type: "dismiss" };

export function initialChatState(greeting: string): ChatState {
  return {
    messages: [{ id: 1, role: "agent", text: greeting }],
    phase: "idle",
    error: null,
    pendingText: null,
    nextId: 2,
  };
}

/**
 * The chat state machine (pure, so it is easy to test).
 * - send: adds the customer's bubble and starts a turn. Ignored while a turn runs or for empty text.
 * - reply: adds the agent's bubble and ends the turn.
 * - fail: keeps the customer's text so "Try again" can re-send it.
 * - retry: starts the same turn again WITHOUT a second customer bubble.
 * - dismiss: closes a notice for an error that cannot be retried.
 */
export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  switch (action.type) {
    case "send": {
      const text = action.text.trim();
      if (state.phase === "sending" || text === "") return state;
      return {
        ...state,
        messages: [...state.messages, { id: state.nextId, role: "customer", text }],
        phase: "sending",
        error: null,
        pendingText: text,
        nextId: state.nextId + 1,
      };
    }
    case "reply": {
      if (state.phase !== "sending") return state;
      return {
        ...state,
        messages: [
          ...state.messages,
          {
            id: state.nextId,
            role: "agent",
            text: action.reply.reply,
            evidence: action.reply.evidence,
            trace: action.reply.trace,
          },
        ],
        phase: "idle",
        error: null,
        pendingText: null,
        nextId: state.nextId + 1,
      };
    }
    case "fail": {
      if (state.phase !== "sending") return state;
      return { ...state, phase: "error", error: action.error };
    }
    case "retry": {
      if (state.phase !== "error" || state.pendingText === null) return state;
      return { ...state, phase: "sending", error: null };
    }
    case "dismiss": {
      if (state.phase !== "error") return state;
      return { ...state, phase: "idle", error: null, pendingText: null };
    }
  }
}
