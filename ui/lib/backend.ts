/** Server side only: the browser may reach these backend endpoints and /api/chat, never /admin or /docs. */
const ALLOWED = new Set(["GET health", "GET history", "POST feedback", "POST leads"]);
export const isAllowed = (method: string, path: string) => ALLOWED.has(`${method} ${path}`);

/** PRESALES_API_KEY, else the first API_KEYS entry ("label:key" or a bare key). */
export function apiKey(env: Record<string, string | undefined>): string {
  return env.PRESALES_API_KEY || (env.API_KEYS ?? "").split(",")[0].trim().split(":").at(-1)!;
}

/** Calls FastAPI with the API key, which therefore never reaches the browser. */
export function callBackend(path: string, init: RequestInit = {}): Promise<Response> {
  const base = (process.env.API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");
  const headers = new Headers(init.body ? { "Content-Type": "application/json" } : {});
  const key = apiKey(process.env);
  if (key) headers.set("X-API-Key", key);
  return fetch(`${base}/${path}`, { ...init, headers, cache: "no-store" });
}

/** Requiring JSON forces a CORS preflight, so other websites can't post with our key. */
export const isJson = (request: Request) =>
  request.headers.get("content-type")?.startsWith("application/json") ?? false;
