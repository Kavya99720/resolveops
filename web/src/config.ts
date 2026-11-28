/** The only setting of the web app: where the Agent API lives. Not a secret. */
const DEFAULT_API_URL = "http://localhost:8002";

/** API base URL from VITE_API_URL (default http://localhost:8002), without a trailing slash. */
export const API_URL: string = (
  (import.meta.env.VITE_API_URL as string | undefined) || DEFAULT_API_URL
).replace(/\/+$/, "");
