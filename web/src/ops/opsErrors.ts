import { ERROR_MESSAGES } from "../api/errors";
import type { ApiError } from "../api/errors";

/** Where the failed call happened. The same status can need a different sentence in each place. */
export type OpsContext = "signin" | "queue" | "detail" | "decision";

export const AUTH_LOST_NOTICE = "The operator key was not accepted. Please sign in again.";
export const NOT_CONFIGURED = "The operator console is not configured on this server (no operator key is set).";
const ORDER_UNREACHABLE = "The order system is not reachable. The case is still waiting. Try again.";
const CASE_GONE = "This case is no longer there. Refresh the queue.";
const ALREADY_DECIDED = "Someone else already decided this case. Refresh the queue.";
const NOTE_REJECTED = "The note was not accepted. Keep it under 500 characters.";
const NAME_REJECTED = "That operator name was not accepted.";

/** The operator name pattern the server accepts (X-Ops-User): 1 to 60 of letters, digits, space . _ @ -. */
export const OPERATOR_NAME_PATTERN = /^[A-Za-z0-9 ._@-]{1,60}$/;

/**
 * The sentence for a failed ops call. Server text is never shown.
 * The chat sentences in api/errors.ts are reused where they fit; a few are replaced because they talk about
 * chat messages (for example the 409 "busy" one).
 */
export function opsErrorMessage(error: ApiError, context: OpsContext): string {
  switch (error.kind) {
    case "unauthorized":
      return AUTH_LOST_NOTICE;
    case "unavailable":
      if (context === "signin") return NOT_CONFIGURED;
      return context === "decision" ? ORDER_UNREACHABLE : ERROR_MESSAGES.unavailable;
    case "not_found":
      return CASE_GONE;
    case "busy":
      return ALREADY_DECIDED;
    case "invalid":
      if (context === "signin") return NAME_REJECTED;
      return context === "decision" ? NOTE_REJECTED : ERROR_MESSAGES.invalid;
    case "rate_limited":
      return error.retryAfterSeconds === null
        ? ERROR_MESSAGES.rate_limited
        : `${ERROR_MESSAGES.rate_limited} Try again in ${error.retryAfterSeconds} seconds.`;
    default:
      return ERROR_MESSAGES[error.kind];
  }
}
