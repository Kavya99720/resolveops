import type { ApiError } from "../api/errors";
import { RETRYABLE_KINDS } from "./sendTurn";

/** The lines of a notice: the friendly sentence from api/errors.ts, plus a hint for some kinds. */
export function errorNoticeLines(error: ApiError): string[] {
  const lines = [error.message];
  if (error.kind === "timeout") {
    lines.push("It may still be working. If it says busy, wait a few seconds and try again.");
  }
  if (error.kind === "rate_limited" && error.retryAfterSeconds !== null) {
    lines.push(`Try again in about ${error.retryAfterSeconds} seconds.`);
  }
  return lines;
}

export interface ErrorNoticeProps {
  error: ApiError;
  onRetry: () => void;
  onDismiss?: () => void;
}

/** An inline notice. "Try again" only for errors where trying again can work. */
export function ErrorNotice({ error, onRetry, onDismiss }: ErrorNoticeProps) {
  const retryable = RETRYABLE_KINDS.has(error.kind);
  return (
    <div className="notice" role="alert">
      <div className="notice-text">
        {errorNoticeLines(error).map((line) => (
          <p key={line}>{line}</p>
        ))}
      </div>
      {retryable ? (
        <button type="button" className="btn-secondary" onClick={onRetry}>
          Try again
        </button>
      ) : onDismiss ? (
        <button type="button" className="btn-secondary" onClick={onDismiss}>
          Dismiss
        </button>
      ) : null}
    </div>
  );
}
