import { test } from "node:test";
import assert from "node:assert/strict";
import { Respan, RespanTracing } from "../dist/index.js";
import { Respan as Models } from "../dist/models.js";

test("tracing starts only on demand, with a shared initialization", async (t) => {
  const init = t.mock.method(RespanTracing.prototype, "initialize", async () => {});
  assert.equal(Models, Respan);
  const client = new Respan({ apiKey: "test", gatewayUrl: "http://localhost:8080" });
  assert.equal(init.mock.callCount(), 0);
  const [first, second] = await Promise.all([
    client.tracing.enable({ appName: "test" }),
    client.tracing.enable(),
  ]);
  assert.equal(first, second);
  assert.equal(init.mock.callCount(), 1);
  await assert.rejects(client.tracing.enable({ appName: "changed" }), /already enabled/);
});

test("failed initialization can be retried", async (t) => {
  const init = t.mock.method(RespanTracing.prototype, "initialize", async () => {});
  init.mock.mockImplementationOnce(async () => { throw new Error("unavailable"); });
  const shutdown = t.mock.method(RespanTracing.prototype, "shutdown", async () => {});
  const client = new Respan({ apiKey: "test" });
  await assert.rejects(client.tracing.enable(), /unavailable/);
  assert.equal(shutdown.mock.callCount(), 1);
  await client.tracing.enable();
  assert.equal(init.mock.callCount(), 2);
});
