import type { OpsAuth } from "../api/types";
import { OpsConsole } from "./OpsConsole";
import { OpsSignIn } from "./OpsSignIn";
import type { OpsClient } from "./opsActions";

export interface OpsScreenProps {
  client: OpsClient;
  /** The operator's name and key, kept in memory by the parent (null when signed out). */
  auth: OpsAuth | null;
  /** A line shown on the sign-in form, for example after the key was rejected. */
  notice: string | null;
  onSignedIn: (auth: OpsAuth) => void;
  onSignOut: () => void;
  onAuthLost: () => void;
}

/** The Ops tab: the sign-in form when signed out, the operator screen when signed in. */
export function OpsScreen({ client, auth, notice, onSignedIn, onSignOut, onAuthLost }: OpsScreenProps) {
  if (auth === null) return <OpsSignIn client={client} notice={notice} onSignedIn={onSignedIn} />;
  return <OpsConsole client={client} auth={auth} onSignOut={onSignOut} onAuthLost={onAuthLost} />;
}
