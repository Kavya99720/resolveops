import type { ApiClient } from "../api/client";
import { ApiError } from "../api/errors";
import type { ChatAction } from "./chatState";

/** The kinds of error where sending the same text again can work. */
export const RETRYABLE_KINDS: ReadonlySet<string> = new Set([
  "busy",
  "network",
  "timeout",
  "server",
  "unavailable",
  "rate_limited",
]);

/**
 * Send one message and report the result as a reducer action. It never throws.
 * The caller dispatches "send" (or "retry") first.
 */
export async function sendTurn(
  client: Pick<ApiClient, "sendMessage">,
  sessionId: string,
  text: string,
  dispatch: (action: ChatAction) => void,
): Promise<void> {
  try {
    const reply = await client.sendMessage(sessionId, text);
    dispatch({ type: "reply", reply });
  } catch (error) {
    dispatch({ type: "fail", error: error instanceof ApiError ? error : new ApiError("server") });
  }
}
