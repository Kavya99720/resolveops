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
 * The operator sign-in form. The password is typed into a password field, sent once in the login request,
 * and the field is emptied straight after. It is never shown again.
 */
export function OpsSignIn({ client, notice, onSignedIn }: OpsSignInProps) {
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inFlight = useRef(false);
  const passwordRef = useRef<HTMLInputElement | null>(null);

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setError(null);
    const result = await signIn(client, name, password);
    inFlight.current = false;
    setBusy(false);
    setPassword(""); // the password is not kept in the form, whatever the result
    if (result.ok) {
      onSignedIn(result.auth);
    } else {
      setError(result.message);
      passwordRef.current?.focus();
    }
  }

  return (
    <form className="ops-signin" onSubmit={onSubmit} aria-labelledby="ops-signin-title">
      <h1 id="ops-signin-title">Operator sign-in</h1>
      <p className="ops-note">
        Review and decide requests that need a person. Your username is written into the audit log. Your sign-in stays
        in this tab's memory only, ends after a while, and is cleared when you sign out.
      </p>
      {notice ? (
        <p className="ops-error" role="status">
          {notice}
        </p>
      ) : null}
      <label htmlFor="ops-name">Username</label>
      <input
        id="ops-name"
        type="text"
        value={name}
        onChange={(event) => setName(event.target.value)}
        maxLength={60}
        autoComplete="username"
        spellCheck={false}
        disabled={busy}
      />
      <label htmlFor="ops-password">Password</label>
      <input
        id="ops-password"
        ref={passwordRef}
        type="password"
        value={password}
        onChange={(event) => setPassword(event.target.value)}
        maxLength={200}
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
