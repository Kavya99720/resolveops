import type { ApiClient } from "../api/client";
import { ApiError } from "../api/errors";
import type { ApprovalStatusFilter, OpsAuth } from "../api/types";
import type { DecisionKind } from "./decisionMessage";
import { OPERATOR_NAME_PATTERN, opsErrorMessage } from "./opsErrors";
import type { OpsAction } from "./opsState";

export type OpsClient = Pick<ApiClient, "listApprovals" | "getApproval" | "approve" | "deny" | "login" | "logout">;

export interface OpsCallbacks {
  dispatch: (action: OpsAction) => void;
  /** Called when the server says the key is not accepted (401 or 403). The caller signs the operator out. */
  onAuthLost: () => void;
}

function asApiError(error: unknown): ApiError {
  return error instanceof ApiError ? error : new ApiError("server");
}

/** Load the queue for one filter. Never throws. */
export async function loadQueue(
  client: OpsClient,
  auth: OpsAuth,
  filter: ApprovalStatusFilter,
  seq: number,
  callbacks: OpsCallbacks,
): Promise<void> {
  try {
    const items = await client.listApprovals(auth, filter);
    callbacks.dispatch({ type: "listLoaded", seq, items });
  } catch (error) {
    const failure = asApiError(error);
    if (failure.kind === "unauthorized") callbacks.onAuthLost();
    else callbacks.dispatch({ type: "listFailed", seq, error: failure });
  }
}

/** Load one case. Never throws. */
export async function loadDetail(
  client: OpsClient,
  auth: OpsAuth,
  approvalId: number,
  seq: number,
  callbacks: OpsCallbacks,
): Promise<void> {
  try {
    const detail = await client.getApproval(auth, approvalId);
    callbacks.dispatch({ type: "detailLoaded", seq, detail });
  } catch (error) {
    const failure = asApiError(error);
    if (failure.kind === "unauthorized") callbacks.onAuthLost();
    else callbacks.dispatch({ type: "detailFailed", seq, error: failure });
  }
}

/**
 * Send one decision and report the result as a reducer action. Never throws.
 * Returns true when the server answered (so the caller should reload the queue and the case).
 * The caller dispatches "decide" first, and only calls this when canDecide() said yes.
 */
export async function submitDecision(
  client: OpsClient,
  auth: OpsAuth,
  approvalId: number,
  kind: DecisionKind,
  note: string,
  callbacks: OpsCallbacks,
): Promise<boolean> {
  const cleaned = note.trim();
  const text = cleaned === "" ? undefined : cleaned;
  try {
    const result =
      kind === "approve"
        ? await client.approve(auth, approvalId, text)
        : await client.deny(auth, approvalId, text);
    callbacks.dispatch({ type: "decided", result });
    return true;
  } catch (error) {
    const failure = asApiError(error);
    if (failure.kind === "unauthorized") callbacks.onAuthLost();
    else callbacks.dispatch({ type: "decideFailed", error: failure });
    return false;
  }
}

export type SignInResult = { ok: true; auth: OpsAuth } | { ok: false; message: string };

/**
 * Sign in with a username and password. The server answers with a session token and the operator's role.
 * Never throws. The password is only passed on in the request body; it is not kept or put in any message.
 */
export async function signIn(client: OpsClient, name: string, password: string): Promise<SignInResult> {
  const user = name.trim();
  if (!OPERATOR_NAME_PATTERN.test(user)) {
    return { ok: false, message: "Enter your username using letters, numbers and . _ @ - (3 to 60 characters)." };
  }
  if (password === "") return { ok: false, message: "Enter your password." };
  try {
    const auth: OpsAuth = await client.login(user, password);
    return { ok: true, auth };
  } catch (error) {
    return { ok: false, message: opsErrorMessage(asApiError(error), "signin") };
  }
}
