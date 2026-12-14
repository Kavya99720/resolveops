import { useRef, useState } from "react";
import type { FormEvent } from "react";
import type { OpsAuth } from "../api/types";
import { signIn } from "./opsActions";
import type { OpsClient } from "./opsActions";

export interface OpsSignInProps {
  client: OpsClient;
  /** Shown above the form, for example after the key was rejected. */
  notice: string | null;
  onSignedIn: (auth: OpsAuth) => void;
}

/**
 * The operator sign-in form. The key is typed into a password field, passed on once as a header
 * by the client, and the field is emptied straight after. The key is never shown again.
 */
export function OpsSignIn({ client, notice, onSignedIn }: OpsSignInProps) {
  const [name, setName] = useState("");
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inFlight = useRef(false);
  const keyRef = useRef<HTMLInputElement | null>(null);

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setError(null);
    const result = await signIn(client, name, key);
    inFlight.current = false;
    setBusy(false);
    setKey(""); // the key is not kept in the form, whatever the result
    if (result.ok) {
      onSignedIn(result.auth);
    } else {
      setError(result.message);
      keyRef.current?.focus();
    }
  }

  return (
    <form className="ops-signin" onSubmit={onSubmit} aria-labelledby="ops-signin-title">
      <h1 id="ops-signin-title">Operator sign-in</h1>
      <p className="ops-note">
        Review and decide requests that need a person. Your name is written into the audit log. The key stays in this
        tab's memory only and is cleared when you sign out.
      </p>
      {notice ? (
        <p className="ops-error" role="status">
          {notice}
        </p>
      ) : null}
      <label htmlFor="ops-name">Operator name</label>
      <input
        id="ops-name"
        type="text"
        value={name}
        onChange={(event) => setName(event.target.value)}
        maxLength={60}
        autoComplete="off"
        spellCheck={false}
        disabled={busy}
      />
      <label htmlFor="ops-key">Operator key</label>
      <input
        id="ops-key"
        ref={keyRef}
        type="password"
        value={key}
        onChange={(event) => setKey(event.target.value)}
        autoComplete="off"
        spellCheck={false}
        disabled={busy}
      />
      {error ? (
        <p className="ops-error" role="alert">
          {error}
        </p>
      ) : null}
      <button type="submit" className="btn-primary" disabled={busy}>
        {busy ? "Checking…" : "Sign in"}
      </button>
    </form>
  );
}
