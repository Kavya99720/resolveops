/** The lines that can be shown: blank ones are dropped, the others are kept exactly as written by the server. */
export function visibleEvidence(evidence: string[] | undefined): string[] {
  return (evidence ?? []).filter((line) => line.trim() !== "");
}

const LABEL = "PROOF FROM YOUR RECORDS, WRITTEN BY CODE";

/**
 * The evidence lines under one agent reply. Shows nothing when there are none.
 * The lines are written by code on the server; they are shown as plain text, never split or reformatted.
 * The chips are list items, not buttons: they are not focusable and do nothing when clicked.
 */
export function EvidenceChips({ evidence }: { evidence?: string[] }) {
  const lines = visibleEvidence(evidence);
  if (lines.length === 0) return null;
  return (
    <div className="evidence" role="group" aria-label="Proof from your records, written by code">
      {/* The group already has this name for a screen reader; hide the visible copy so it is not read twice. */}
      <div className="evidence-label" aria-hidden="true">
        {LABEL}
      </div>
      <ul className="evidence-chips">
        {lines.map((line, index) => (
          <li className="evidence-chip" key={index}>
            {line}
          </li>
        ))}
      </ul>
    </div>
  );
}
