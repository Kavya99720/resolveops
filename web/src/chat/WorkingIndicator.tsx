import { useEffect, useState } from "react";

export const SLOW_AFTER_MS = 20_000;

/** A calm "working on it" line. After 20 s it explains why it is slow. Announced politely. */
export function WorkingIndicator() {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), SLOW_AFTER_MS);
    return () => clearTimeout(timer);
  }, []);
  return (
    <div className="working" role="status">
      <span className="working-dots" aria-hidden="true">
        <span />
        <span />
        <span />
      </span>
      <span>{slow ? "Still working. The free AI models can be slow." : "Working on it…"}</span>
    </div>
  );
}
