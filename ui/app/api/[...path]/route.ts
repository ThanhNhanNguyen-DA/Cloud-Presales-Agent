import { callBackend, isAllowed, isJson } from "@/lib/backend";

async function proxy(request: Request, { params }: { params: Promise<{ path: string[] }> }) {
  const path = (await params).path.join("/");
  if (!isAllowed(request.method, path)) return Response.json({ detail: "Not found" }, { status: 404 });
  const isPost = request.method === "POST";
  if (isPost && !isJson(request)) return Response.json({ detail: "JSON only" }, { status: 415 });
  try {
    const upstream = await callBackend(path + new URL(request.url).search, {
      method: request.method,
      body: isPost ? await request.text() : undefined,
      signal: request.signal,
    });
    const headers = new Headers();
    for (const name of ["content-type", "retry-after", "x-request-id"]) {
      const value = upstream.headers.get(name);
      if (value) headers.set(name, value);
    }
    return new Response(upstream.body, { status: upstream.status, headers });
  } catch {
    return Response.json({ detail: "Backend unreachable" }, { status: 503 });
  }
}

export { proxy as GET, proxy as POST };
