import { API_URL } from "../config";
import { ApiError, kindForStatus, parseRetryAfter } from "./errors";
import type {
  ApprovalDetail,
  ApprovalStatusFilter,
  ApprovalSummary,
  DecisionResult,
  MessageReply,
  OperatorRole,
  OpsAuth,
  OrderRow,
  Session,
} from "./types";

/** A chat turn can take a while on free-tier models (p95 was about 50 s in the evals). */
export const MESSAGE_TIMEOUT_MS = 90_000;
export const DEFAULT_TIMEOUT_MS = 15_000;

export interface ClientOptions {
  baseUrl?: string;
  fetchFn?: typeof fetch;
  messageTimeoutMs?: number;
  defaultTimeoutMs?: number;
}

export interface ApiClient {
  createSession(customerId: number): Promise<Session>;
  sendMessage(sessionId: string, text: string): Promise<MessageReply>;
  listOrders(sessionId: string): Promise<OrderRow[]>;
  listApprovals(auth: OpsAuth, status?: ApprovalStatusFilter, limit?: number): Promise<ApprovalSummary[]>;
  getApproval(auth: OpsAuth, approvalId: number): Promise<ApprovalDetail>;
  approve(auth: OpsAuth, approvalId: number, note?: string): Promise<DecisionResult>;
  deny(auth: OpsAuth, approvalId: number, note?: string): Promise<DecisionResult>;
  login(username: string, password: string): Promise<OpsAuth>;
  logout(auth: OpsAuth): Promise<void>;
}

interface LoginReply {
  token: string;
  username: string;
  role: OperatorRole;
  expires_at: string;
}

interface RequestOptions {
  body?: unknown;
  auth?: OpsAuth;
  timeoutMs: number;
}

function isAbort(error: unknown): boolean {
  return typeof error === "object" && error !== null && (error as { name?: string }).name === "AbortError";
}

/**
 * Build the API client. It has no state: the operator's session token is passed in on every ops call,
 * sent only as an Authorization header, and never stored (no localStorage, no cookie, no Vite variable, no log).
 * The customer id is sent once, to create the session; messages carry only the text.
 */
export function createApiClient(options: ClientOptions = {}): ApiClient {
  const baseUrl = (options.baseUrl ?? API_URL).replace(/\/+$/, "");
  const fetchFn: typeof fetch = options.fetchFn ?? ((input, init) => globalThis.fetch(input, init));
  const messageTimeout = options.messageTimeoutMs ?? MESSAGE_TIMEOUT_MS;
  const defaultTimeout = options.defaultTimeoutMs ?? DEFAULT_TIMEOUT_MS;

  async function request<T>(method: "GET" | "POST", path: string, opts: RequestOptions): Promise<T> {
    const headers: Record<string, string> = {};
    if (opts.body !== undefined) headers["Content-Type"] = "application/json";
    if (opts.auth) {
      if (!opts.auth.token) throw new ApiError("unauthorized"); // nothing is sent
      headers["Authorization"] = `Bearer ${opts.auth.token}`;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), opts.timeoutMs);
    try {
      let response: Response;
      try {
        response = await fetchFn(`${baseUrl}${path}`, {
          method,
          headers,
          body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
          signal: controller.signal,
        });
      } catch (error) {
        throw new ApiError(isAbort(error) ? "timeout" : "network");
      }
      if (!response.ok) {
        const retryAfter = response.status === 429 ? parseRetryAfter(response.headers.get("Retry-After")) : null;
        throw new ApiError(kindForStatus(response.status), response.status, retryAfter);
      }
      if (response.status === 204) return undefined as T; // sign-out answers with no body
      try {
        return (await response.json()) as T;
      } catch (error) {
        throw new ApiError(isAbort(error) ? "timeout" : "server", response.status);
      }
    } finally {
      clearTimeout(timer);
    }
  }

  const decisionBody = (note?: string) => (note ? { note } : undefined);

  return {
    createSession: (customerId) =>
      request<Session>("POST", "/api/sessions", { body: { customer_id: customerId }, timeoutMs: defaultTimeout }),

    sendMessage: (sessionId, text) =>
      request<MessageReply>("POST", `/api/sessions/${encodeURIComponent(sessionId)}/messages`, {
        body: { text },
        timeoutMs: messageTimeout,
      }),

    listOrders: (sessionId) =>
      request<OrderRow[]>("GET", `/api/sessions/${encodeURIComponent(sessionId)}/orders`, {
        timeoutMs: defaultTimeout,
      }),

    listApprovals: (auth, status = "pending", limit = 50) => {
      const query = new URLSearchParams({ status, limit: String(limit) });
      return request<ApprovalSummary[]>("GET", `/api/ops/approvals?${query.toString()}`, {
        auth,
        timeoutMs: defaultTimeout,
      });
    },

    getApproval: (auth, approvalId) =>
      request<ApprovalDetail>("GET", `/api/ops/approvals/${approvalId}`, { auth, timeoutMs: defaultTimeout }),

    approve: (auth, approvalId, note) =>
      request<DecisionResult>("POST", `/api/ops/approvals/${approvalId}/approve`, {
        auth,
        body: decisionBody(note),
        timeoutMs: defaultTimeout,
      }),

    login: async (username, password) => {
      const reply = await request<LoginReply>("POST", "/api/ops/auth/login", {
        body: { username, password },
        timeoutMs: defaultTimeout,
      });
      return { token: reply.token, user: reply.username, role: reply.role, expiresAt: reply.expires_at };
    },

    logout: (auth) => request<void>("POST", "/api/ops/auth/logout", { auth, timeoutMs: defaultTimeout }),

    deny: (auth, approvalId, note) =>
      request<DecisionResult>("POST", `/api/ops/approvals/${approvalId}/deny`, {
        auth,
        body: decisionBody(note),
        timeoutMs: defaultTimeout,
      }),
  };
}
