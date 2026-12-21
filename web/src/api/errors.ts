/** One error type for every failed API call. The UI switches on `kind` and shows our own sentence. */

export type ApiErrorKind =
  | "busy" // 409: a message is already running for this session
  | "rate_limited" // 429: too many requests (the server side arrives in a later step)
  | "network" // the request never got an answer
  | "timeout" // no answer in time
  | "unauthorized" // 401 or 403: not signed in, wrong sign-in, or the sign-in has ended
  | "unavailable" // 503: ops switched off, or a backend system is down
  | "not_found" // 404
  | "invalid" // 400 or 422
  | "server"; // 500, or an answer that is not the JSON we expect

/** Fixed, friendly sentences. Server error text is never shown. */
export const ERROR_MESSAGES: Record<ApiErrorKind, string> = {
  busy: "Your previous message is still being processed. Please wait a moment.",
  rate_limited: "Too many requests right now. Please wait a little and try again.",
  network: "Can't reach the server. Check your connection and try again.",
  timeout: "The server took too long to answer. Please try again.",
  unauthorized: "Your sign-in was not accepted or has ended.",
  unavailable: "This service is not available right now. Please try again later.",
  not_found: "That item was not found.",
  invalid: "That request was not valid.",
  server: "Something went wrong on the server. Please try again.",
};

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;
  /** From the Retry-After header of a 429, in seconds; null when absent or not a plain number. */
  readonly retryAfterSeconds: number | null;

  constructor(kind: ApiErrorKind, status: number | null = null, retryAfterSeconds: number | null = null) {
    super(ERROR_MESSAGES[kind]);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

/** Read Retry-After as whole seconds. A date or any other text gives null. */
export function parseRetryAfter(value: string | null): number | null {
  if (value === null || !/^\d{1,6}$/.test(value.trim())) return null;
  return Number(value.trim());
}

/** The error kind for an HTTP status that was not OK. */
export function kindForStatus(status: number): ApiErrorKind {
  if (status === 409) return "busy";
  if (status === 429) return "rate_limited";
  if (status === 401 || status === 403) return "unauthorized";
  if (status === 404) return "not_found";
  if (status === 400 || status === 422) return "invalid";
  if (status === 503) return "unavailable";
  return "server";
}
