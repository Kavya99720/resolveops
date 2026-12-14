import { useState } from "react";
import type { ReactNode } from "react";
import type { Phase } from "./chatState";
import { buildTrail, REPLY_CHECKED_TEXT, STRIP_STEPS } from "./trail";
import type { GatewayView, TrailStatus } from "./trail";

const TITLE = "Behind the scenes: decision trail";
const BODY_ID = "trail-body";

/** The verdict as a printed word (never colour only), plus plain words for a screen reader. */
function Verdict({ gateway, small }: { gateway: GatewayView; small?: boolean }) {
  return (
    <span className={small ? "verdict-badge verdict-badge-small" : "verdict-badge"}>
      <span aria-hidden="true">{gateway.badge}</span>
      <span className="visually-hidden">Verdict: {gateway.spoken}</span>
    </span>
  );
}

/** The three-step strip. The current step is marked with a word and a symbol, not only yellow. */
function Strip({ current }: { current: 1 | 2 | 3 | null }) {
  return (
    <ol className="trail-strip" aria-label="Where the decision is">
      {STRIP_STEPS.map((label, index) => {
        const number = index + 1;
        const isCurrent = current === number;
        return (
          <li
            key={label}
            className={isCurrent ? "trail-strip-step is-current" : "trail-strip-step"}
            aria-current={isCurrent ? "step" : undefined}
          >
            {isCurrent ? <span aria-hidden="true">■ </span> : null}
            {`${number} · ${label}`}
            {isCurrent ? <span className="visually-hidden"> (current step)</span> : null}
          </li>
        );
      })}
    </ol>
  );
}

function Step({ title, active, children }: { title: string; active?: boolean; children?: ReactNode }) {
  return (
    <li className={active ? "trail-step is-active" : "trail-step"}>
      <span className="trail-node" aria-hidden="true" />
      <div className="trail-step-title">{title}</div>
      {children}
    </li>
  );
}

function Received({ customerName }: { customerName: string }) {
  const who = customerName === "" ? "Demo session" : `Demo session · customer ${customerName}`;
  return (
    <Step title="Message received">
      <p className="trail-text">{who}. The customer id comes from the session, not from the model.</p>
    </Step>
  );
}

export interface TrailPanelProps {
  status: TrailStatus;
  phase: Phase;
  customerName: string;
}

/**
 * "Behind the scenes: decision trail" for the latest reply. Everything shown comes from the trace
 * (codes and statuses written by the server), turned into fixed sentences by trail.ts.
 * Renders nothing when the server has the trace switched off.
 */
export function TrailPanel({ status, phase, customerName }: TrailPanelProps) {
  const [open, setOpen] = useState(false);
  if (status.kind === "off") return null;

  const sending = phase === "sending";
  const view = status.kind === "ready" ? buildTrail(status.trace, status.evidenceCount) : null;
  const verdict = !sending && view?.gateway?.decided ? view.gateway : null;

  return (
    <aside className="trail" aria-label="Decision trail" data-open={open ? "true" : "false"}>
      <h2 className="trail-title">{TITLE}</h2>
      <button
        type="button"
        className="trail-toggle"
        aria-expanded={open}
        aria-controls={BODY_ID}
        onClick={() => setOpen((value) => !value)}
      >
        <span className="trail-toggle-title">{TITLE}</span>
        {verdict ? <Verdict gateway={verdict} small /> : null}
        <span aria-hidden="true">{open ? "−" : "+"}</span>
      </button>
      <div id={BODY_ID} className="trail-body" role="region" aria-label="Decision trail steps" tabIndex={0} aria-busy={sending}>
        {sending ? (
          <>
            <Strip current={null} />
            <ol className="trail-timeline">
              <Received customerName={customerName} />
            </ol>
            <p className="trail-caption">Working on this message. The trail appears when the reply arrives.</p>
          </>
        ) : view === null ? (
          <>
            <Strip current={null} />
            <p className="trail-caption">Send a message. Every step the system takes is listed here.</p>
          </>
        ) : (
          <>
            {phase === "error" ? <p className="trail-caption">Showing the last successful reply.</p> : null}
            <Strip current={view.currentStep} />
            {view.caption ? <p className="trail-caption">{view.caption}</p> : null}
            <ol className="trail-timeline">
              <Received customerName={customerName} />
              <Step title="Records looked up">
                <p className="trail-text">{view.lookupsText}</p>
                {view.lookups.length > 0 ? (
                  <ul className="trail-chips">
                    {view.lookups.map((lookup, index) => (
                      <li className="evidence-chip" key={index}>
                        {lookup.text}
                      </li>
                    ))}
                  </ul>
                ) : null}
              </Step>
              {view.proposal ? (
                <Step title="Model proposed">
                  <p className="trail-text">{view.proposal.summary}</p>
                  <p className="trail-text">{view.proposal.note}</p>
                </Step>
              ) : null}
              {view.gateway ? (
                <Step title="Gateway decided" active>
                  <p className="trail-text">Fixed rules in code, not the model.</p>
                  {view.gateway.decided ? <Verdict gateway={view.gateway} /> : null}
                  {view.gateway.undecidedText ? <p className="trail-text">{view.gateway.undecidedText}</p> : null}
                  {view.gateway.sentences.map((sentence, index) => (
                    <p className="trail-text" key={index}>
                      {sentence}
                    </p>
                  ))}
                  {view.gateway.ruleLine ? <p className="trail-rule">{view.gateway.ruleLine}</p> : null}
                </Step>
              ) : null}
              {view.result ? (
                <Step title={view.result.title}>
                  <p className="trail-text">{view.result.text}</p>
                </Step>
              ) : null}
              {view.replyChecked ? (
                <Step title="Reply checked by code">
                  <p className="trail-text">{REPLY_CHECKED_TEXT}</p>
                </Step>
              ) : null}
              {view.auditWritten ? (
                <Step title="Audit written">
                  <p className="trail-text">A permanent record of this decision was saved.</p>
                </Step>
              ) : null}
            </ol>
            <div className="trail-footer">
              <p className="trail-text">{view.summary}</p>
              {view.evidenceNote ? <p className="trail-text">{view.evidenceNote}</p> : null}
              {view.endedNote ? <p className="trail-text">{view.endedNote}</p> : null}
              <p className="trail-money">
                <span className="trail-money-label">THIS TURN</span> {view.money}
              </p>
            </div>
          </>
        )}
      </div>
    </aside>
  );
}
