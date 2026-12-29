import { afterEach, describe, expect, it, vi } from "vitest";
import { createSpanProxy, type SpanProxyOptions } from "../../src/span03/next.js";
import { JPEG } from "../fakes/images.js";
const API_KEY = "test-key";

const APP = "https://app.example";

function setup(opts: Partial<SpanProxyOptions> = {}) {
  const upstream: Request[] = [];
  const proxy = createSpanProxy({
    apiKey: API_KEY,
    baseUrl: "https://fake.span03",
    authorize: () => true,
    fetch: async (input, init) => {
      upstream.push(new Request(input, init));
      return Response.json({ ready: true });
    },
    ...opts,
  });
  return { proxy, upstream };
}

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("createSpanProxy", () => {
  it.each([
    [undefined, undefined, "https://gateway.respan.ai/healthz"],
    [" ", " https://proxy.example/base/ ", "https://proxy.example/base/healthz"],
    ["https://custom.example/", "https://proxy.example", "https://custom.example/healthz"],
  ] as const)("resolves upstream %s with environment %s", async (baseUrl, env, expected) => {
    vi.stubEnv("RESPAN_GATEWAY_URL", env);
    vi.stubEnv("SPAN03_BASE_URL", "https://legacy.example");
    const proxy = createSpanProxy({
      baseUrl,
      apiKey: API_KEY,
      authorize: () => true,
      fetch: async (url) => new Response(url),
    });
    const response = await proxy.handle(new Request(APP + "/healthz"), {
      params: { path: ["healthz"] },
    });
    expect(await response.text()).toBe(expected);
  });

  it("forwards stream creation and adds the key server-side", async () => {
    const { proxy, upstream } = setup();
    const body = JSON.stringify({
      model: "span-03",
      questions: [{ id: "door", type: "yes_no", text: "Open?" }],
    });
    const response = await proxy.POST(
      new Request(APP + "/api/span03/v1/streams", {
        method: "POST",
        headers: { "idempotency-key": "create-1" },
        body,
      }),
    );
    expect(response.status).toBe(200);
    expect(upstream[0]!.redirect).toBe("manual");
    expect(await upstream[0]!.text()).toBe(body);
    expect(upstream[0]!.headers.get("idempotency-key")).toBe("create-1");
    expect(upstream[0]!.headers.get("authorization")).toBe("Bearer " + API_KEY);
  });

  it("does not forward cookies or the caller's authorization", async () => {
    const { proxy, upstream } = setup();
    await proxy.GET(
      new Request(`${APP}/api/span03/healthz`, {
        headers: { cookie: "session=secret", authorization: "Bearer user-token" },
      }),
    );
    expect(upstream[0]!.headers.get("cookie")).toBeNull();
    expect(upstream[0]!.headers.get("authorization")).toBe(`Bearer ${API_KEY}`);
  });

  it("adds configured upstream headers server-side", async () => {
    const { proxy, upstream } = setup({
      headers: () => ({ "CF-Access-Client-Id": "id", "CF-Access-Client-Secret": "secret" }),
    });
    await proxy.GET(new Request(`${APP}/api/span03/healthz`));
    expect(upstream[0]!.headers.get("cf-access-client-id")).toBe("id");
    expect(upstream[0]!.headers.get("authorization")).toBe(`Bearer ${API_KEY}`);
  });

  it("passes API errors through with their status and retry-after", async () => {
    const { proxy } = setup({
      fetch: async () =>
        Response.json(
          { error: { code: "engine_starting" } },
          { status: 503, headers: { "retry-after": "1" } },
        ),
    });
    const res = await proxy.GET(new Request(`${APP}/api/span03/v1/streams/st_1`));
    expect(res.status).toBe(503);
    expect(((await res.json()) as { error: { code: string } }).error.code).toBe("engine_starting");
    expect(res.headers.get("cache-control")).toBe("no-store");
  });

  it("requires authorization", async () => {
    const denied = setup({ authorize: () => false });
    const res = await denied.proxy.GET(new Request(`${APP}/api/span03/healthz`));
    expect(res.status).toBe(401);
    expect(denied.upstream).toHaveLength(0);

    const custom = setup({ authorize: () => new Response("go away", { status: 403 }) });
    expect((await custom.proxy.GET(new Request(`${APP}/api/span03/healthz`))).status).toBe(403);

    const throwing = setup({
      authorize: () => {
        throw new Error("auth backend down");
      },
    });
    expect((await throwing.proxy.GET(new Request(`${APP}/api/span03/healthz`))).status).toBe(401);

    expect(() => createSpanProxy({} as SpanProxyOptions)).toThrow(/authorize/);
  });

  it("only forwards Span-03 endpoints and methods", async () => {
    const { proxy, upstream } = setup();
    const res = await proxy.GET(new Request(`${APP}/api/span03/v1/admin`));
    expect(res.status).toBe(404);
    const traversal = await proxy.GET(
      new Request(`${APP}/api/span03/v1/watch_streams/../../admin`),
    );
    expect(traversal.status).toBe(404);
    const method = await proxy.DELETE(
      new Request(`${APP}/api/span03/healthz`, { method: "DELETE" }),
    );
    expect(method.status).toBe(405);
    expect(method.headers.get("allow")).toBe("GET");
    expect(upstream).toHaveLength(0);
  });

  it("finds the path without route params, by prefix or by suffix", async () => {
    const byPrefix = setup({ prefix: "/api/span03" });
    expect((await byPrefix.proxy.GET(new Request(`${APP}/api/span03/healthz`))).status).toBe(200);
    expect((await byPrefix.proxy.GET(new Request(`${APP}/other/healthz`))).status).toBe(404);
    const bySuffix = setup();
    expect((await bySuffix.proxy.GET(new Request(`${APP}/anything/v1/streams/st_1`))).status).toBe(
      200,
    );
  });

  it("reads the key from the environment and reports a missing one", async () => {
    vi.stubEnv("RESPAN_API_KEY", "");
    vi.stubEnv("SPAN03_API_KEY", API_KEY);
    const proxy = createSpanProxy({
      authorize: () => true,
      baseUrl: "https://fake.span03",
      fetch: async () => Response.json({}),
    });
    expect((await proxy.GET(new Request(`${APP}/api/span03/v1/streams/st_1`))).status).toBe(200);
    vi.stubEnv("SPAN03_API_KEY", "");
    const res = await proxy.GET(new Request(`${APP}/api/span03/v1/streams/st_1`));
    expect(res.status).toBe(500);
    expect(await res.text()).not.toContain("s3k");
  });

  it("limits the body size", async () => {
    const { proxy, upstream } = setup({ maxBodyBytes: 4 });
    const res = await proxy.POST(
      new Request(`${APP}/api/span03/v1/streams`, {
        method: "POST",
        body: JPEG as BlobPart,
      }),
    );
    expect(res.status).toBe(413);
    expect(upstream).toHaveLength(0);
  });

  it.each([200, 404])("forwards DELETE %i headers before a stalled body", async (status) => {
    const cancel = vi.fn();
    const { proxy } = setup({
      timeout: 0.2,
      fetch: async (_input, init) =>
        new Response(
          new ReadableStream({
            start(controller) {
              controller.enqueue(new TextEncoder().encode("{"));
              init?.signal?.addEventListener("abort", () => controller.error(init.signal?.reason));
            },
            cancel,
          }),
          { status },
        ),
    });
    const response = await proxy.DELETE(
      new Request(APP + "/api/span03/v1/streams/s", { method: "DELETE" }),
    );
    expect(response.status).toBe(status);
    await response.body?.cancel();
    expect(cancel).toHaveBeenCalledOnce();
  });

  it("reports an unreachable upstream", async () => {
    const proxy = createSpanProxy({
      apiKey: API_KEY,
      authorize: () => true,
      fetch: () => Promise.reject(new TypeError("fetch failed")),
    });
    const res = await proxy.GET(new Request(`${APP}/api/span03/healthz`));
    expect(res.status).toBe(502);
  });
});

describe("video proxy", () => {
  // /v1/streams/videos is what the SDK sends; /v1/videos is still forwarded for older clients.
  it.each(
    ["/v1/streams/videos/", "/v1/videos/"].flatMap((base) =>
      [
        ["POST", "uploads?fps=4"],
        ["PUT", "uploads/upload-1/parts/1"],
        ["POST", "uploads/upload-1:complete"],
        ["GET", "upload-1"],
        ["GET", "upload-1/results?after=2&limit=5"],
      ].map(([method, path]) => [method, base + path]),
    ),
  )("forwards %s %s with server credentials", async (method, url) => {
    const { proxy, upstream } = setup();
    const response = await proxy.handle(
      new Request(APP + url, { method, body: method === "PUT" ? JPEG : undefined }),
    );
    expect(response.status).toBe(200);
    expect(upstream[0]?.url).toBe("https://fake.span03" + url);
    expect(upstream[0]?.headers.get("Authorization")).toBe("Bearer " + API_KEY);
    if (method === "PUT") expect(new Uint8Array(await upstream[0]!.arrayBuffer())).toEqual(JPEG);
  });
  it.each(["/v1/streams/videos", "/v1/videos"])(
    "streams %s responses immediately and cancels upstream when the browser stops",
    async (endpoint) => {
      const cancel = vi.fn();
      const { proxy } = setup({
        fetch: async () =>
          new Response(
            new ReadableStream({
              start(controller) {
                controller.enqueue(new TextEncoder().encode('{"type":"stream"}\n'));
              },
              cancel,
            }),
            { headers: { "content-type": "application/x-ndjson" } },
          ),
      });
      const response = await proxy.POST(
        new Request(APP + endpoint + "?fps=5", { method: "POST", body: JPEG }),
      );
      expect(response.headers.get("Content-Type")).toBe("application/x-ndjson");
      const reader = response.body!.getReader();
      expect(new TextDecoder().decode((await reader.read()).value)).toContain("stream");
      await reader.cancel();
      expect(cancel).toHaveBeenCalledOnce();
    },
  );
  it("still reaches a stream whose id is videos", async () => {
    const { proxy, upstream } = setup();
    expect((await proxy.GET(new Request(APP + "/v1/streams/videos"))).status).toBe(200);
    expect(upstream[0]?.url).toBe("https://fake.span03/v1/streams/videos");
  });
  it("rejects invalid upload routes and oversized parts", async () => {
    const { proxy, upstream } = setup({ maxBodyBytes: 3 });
    for (const [suffix, expected] of [
      ["0", 404],
      ["not-an-index", 404],
      ["1", 413],
    ] as const) {
      const response = await proxy.PUT(
        new Request(APP + "/v1/streams/videos/uploads/abc/parts/" + suffix, {
          method: "PUT",
          body: JPEG,
        }),
      );
      expect(response.status).toBe(expected);
    }
    expect(upstream).toHaveLength(0);
  });
});
