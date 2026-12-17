import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import { Respan } from "../dist/_core.js";
import {
  AUTO_INSTRUMENTATION_REGISTRY,
  DIRECT_LLM_AUTO_INSTRUMENTATIONS,
} from "../dist/_auto_instrumentation_registry.js";

const registryById = new Map(
  AUTO_INSTRUMENTATION_REGISTRY.map((entry) => [entry.id, entry]),
);

test("clean committed direct LLM packages are enabled for onboarding", () => {
  const expected = {
    "aws-bedrock": [
      "@aws-sdk/client-bedrock-runtime",
      "@respan/instrumentation-aws-bedrock",
      "AWSBedrockInstrumentor",
    ],
    cohere: [
      "cohere-ai",
      "@respan/instrumentation-cohere",
      "CohereInstrumentor",
    ],
    "together-ai": [
      "together-ai",
      "@respan/instrumentation-together-ai",
      "TogetherAIInstrumentor",
    ],
    writer: [
      "writer-sdk",
      "@respan/instrumentation-writer",
      "WriterInstrumentor",
    ],
  };

  for (const [
    id,
    [sdkPackage, instrumentationPackage, instrumentorClass],
  ] of Object.entries(expected)) {
    const entry = registryById.get(id);
    assert.ok(entry, id + " must be present in the onboarding registry");
    assert.equal(entry.category, "direct-llm");
    assert.equal(entry.enabledByDefault, true);
    assert.equal(entry.sdkPackage, sdkPackage);
    assert.equal(entry.instrumentationPackage, instrumentationPackage);
    assert.equal(entry.instrumentorClass, instrumentorClass);
  }

  const directIds = new Set(
    DIRECT_LLM_AUTO_INSTRUMENTATIONS.map((entry) => entry.id),
  );
  for (const id of Object.keys(expected)) {
    assert.ok(directIds.has(id), id + " must be auto-discoverable");
  }
});

test("clean committed framework packages stay explicit-only", () => {
  const expected = {
    "codex-sdk": "agent-framework",
    "cursor-sdk": "agent-framework",
    pi: "agent-framework",
    livekit: "agent-framework",
    flue: "app-framework",
    n8n: "app-framework",
  };

  for (const [id, category] of Object.entries(expected)) {
    const entry = registryById.get(id);
    assert.ok(entry, id + " must be present in the onboarding registry");
    assert.equal(entry.category, category);
    assert.equal(entry.enabledByDefault, false);
    assert.ok(entry.autoDisabledReason);
  }
});

test("registry instrumentation packages are unique", () => {
  const packages = AUTO_INSTRUMENTATION_REGISTRY.map(
    (entry) => entry.instrumentationPackage,
  );
  assert.equal(new Set(packages).size, packages.length);
});

test("only default-enabled direct LLM entries enter the auto pool", () => {
  const expected = AUTO_INSTRUMENTATION_REGISTRY.filter(
    (entry) => entry.category === "direct-llm" && entry.enabledByDefault,
  );

  assert.deepEqual(DIRECT_LLM_AUTO_INSTRUMENTATIONS, expected);
  for (const entry of AUTO_INSTRUMENTATION_REGISTRY) {
    if (entry.enabledByDefault) {
      assert.equal(entry.category, "direct-llm", entry.id);
    } else if (entry.category !== "direct-llm") {
      assert.ok(entry.autoDisabledReason, entry.id);
    }
  }
});

test("optional instrumentation dependencies match the auto pool", async () => {
  const packageJson = JSON.parse(
    await readFile(new URL("../package.json", import.meta.url), "utf8"),
  );
  const bundled = Object.keys(packageJson.optionalDependencies ?? {})
    .filter((name) => name.startsWith("@respan/instrumentation-"))
    .sort();
  const enabled = DIRECT_LLM_AUTO_INSTRUMENTATIONS.map(
    (entry) => entry.instrumentationPackage,
  ).sort();

  assert.deepEqual(bundled, enabled);
});

test("auto activation requires confirmation without changing explicit plugin behavior", async () => {
  const respan = Object.create(Respan.prototype);
  respan._instrumentations = new Map();

  const explicitWithPrivateState = {
    name: "explicit-private-state",
    _isInstrumented: false,
    async activate() {},
    deactivate() {},
  };
  assert.equal(await respan._activate(explicitWithPrivateState), true);
  assert.equal(
    respan._instrumentations.has(explicitWithPrivateState.name),
    true,
  );

  const confirmedNoOp = {
    name: "confirmed-no-op",
    _isInstrumented: false,
    async activate() {},
    deactivate() {},
  };
  assert.equal(await respan._activate(confirmedNoOp, true), false);
  assert.equal(respan._instrumentations.has(confirmedNoOp.name), false);

  const unconfirmedAutoPlugin = {
    name: "unconfirmed-auto-plugin",
    activate() {},
    deactivate() {},
  };
  assert.equal(await respan._activate(unconfirmedAutoPlugin, true), false);
  assert.equal(respan._instrumentations.has(unconfirmedAutoPlugin.name), false);

  const legacy = {
    name: "legacy",
    activate() {},
    deactivate() {},
  };
  assert.equal(await respan._activate(legacy), true);
  assert.equal(respan._instrumentations.has(legacy.name), true);
});

test("logBatchResults bounds circular refs, class instances, and credential keys", async () => {
  const { trace } = await import("@opentelemetry/api");
  const injected = [];
  const originalGetTracerProvider = trace.getTracerProvider.bind(trace);
  Object.defineProperty(trace, "getTracerProvider", {
    configurable: true,
    writable: true,
    value: () => ({
      activeSpanProcessor: {
        onEnd(span) {
          injected.push(span);
        },
      },
    }),
  });

  try {
    class SecretClient {
      constructor() {
        this.apiKey = "sk-secret";
      }
    }
    const cyclicMsg = { role: "user", api_key: "sk-msg", client: new SecretClient() };
    cyclicMsg.self = cyclicMsg;
    let deep = { token: "tok-secret" };
    for (let i = 0; i < 24; i += 1) deep = { child: deep };

    const respan = Object.create(Respan.prototype);
    respan.getClient = () => ({
      getCurrentTraceId: () => undefined,
      getCurrentSpanId: () => undefined,
    });
    respan.logBatchResults(
      [{ custom_id: "req-1", body: { model: "gpt-4o", messages: [cyclicMsg, deep] } }],
      [{
        custom_id: "req-1",
        response: {
          status_code: 200,
          body: { model: "gpt-4o", choices: [{ message: { role: "assistant", authorization: "Bearer out-secret", content: "ok" } }] },
        },
      }],
    );

    const chatSpan = injected.find((s) => s.name === "batch:req-1");
    assert.ok(chatSpan);
    const serialized = JSON.stringify(chatSpan.attributes);
    for (const secretText of ["sk-secret", "sk-msg", "tok-secret", "out-secret"]) {
      assert.ok(!serialized.includes(secretText));
    }
    assert.ok(serialized.includes("<SecretClient>"));
    assert.ok(serialized.includes("<Circular Object>"));
  } finally {
    Object.defineProperty(trace, "getTracerProvider", {
      configurable: true,
      writable: true,
      value: originalGetTracerProvider,
    });
  }
});

test("logBatchResults omits prompts and outputs across env, context, and traceContent opt-outs", async () => {
  const { AsyncLocalStorage } = await import("node:async_hooks");
  const { context, ROOT_CONTEXT, trace } = await import("@opentelemetry/api");
  const { ALLOW_TRACE_CONTENT_CONTEXT_KEY } = await import("@respan/respan-sdk");
  const als = new AsyncLocalStorage();
  const contextManager = {
    active: () => als.getStore() ?? ROOT_CONTEXT,
    with: (ctx, fn, thisArg, ...args) => als.run(ctx, () => fn.apply(thisArg, args)),
    bind: (_ctx, target) => target,
    enable() { return this; },
    disable() { als.disable(); return this; },
  };
  context.setGlobalContextManager(contextManager);

  const injected = [];
  const originalGetTracerProvider = trace.getTracerProvider.bind(trace);
  Object.defineProperty(trace, "getTracerProvider", {
    configurable: true,
    writable: true,
    value: () => ({
      activeSpanProcessor: {
        onEnd(span) {
          injected.push(span);
        },
      },
    }),
  });

  const runBatch = (traceContent) => {
    injected.length = 0;
    const respan = new Respan({
      instrumentations: [],
      ...(traceContent !== undefined ? { traceContent } : {}),
    });
    respan.getClient = () => ({
      getCurrentTraceId: () => undefined,
      getCurrentSpanId: () => undefined,
    });
    respan.logBatchResults(
      [{ custom_id: "req-optout", body: { model: "gpt-4o", messages: [{ role: "user", content: "PRIVATE_INPUT" }] } }],
      [{
        custom_id: "req-optout",
        response: {
          status_code: 200,
          body: {
            model: "gpt-4o",
            usage: { prompt_tokens: 11, completion_tokens: 7 },
            choices: [{ message: { role: "assistant", content: "PRIVATE_OUTPUT" } }],
          },
        },
      }],
    );
    const chatSpan = injected.find((s) => s.name === "batch:req-optout");
    assert.ok(chatSpan);
    assert.equal(chatSpan.attributes["gen_ai.request.model"], "gpt-4o");
    assert.equal(chatSpan.attributes["gen_ai.usage.prompt_tokens"], 11);
    assert.equal(chatSpan.attributes["gen_ai.usage.completion_tokens"], 7);
    assert.equal(chatSpan.attributes["traceloop.entity.input"], undefined);
    assert.equal(chatSpan.attributes["traceloop.entity.output"], undefined);
    assert.ok(!JSON.stringify(chatSpan.attributes).includes("PRIVATE_"));
  };

  try {
    runBatch(false);

    await context.with(
      context.active().setValue(ALLOW_TRACE_CONTENT_CONTEXT_KEY, false),
      () => runBatch(undefined),
    );

    for (const envKey of ["RESPAN_TRACE_CONTENT", "TRACELOOP_TRACE_CONTENT"]) {
      const previous = process.env[envKey];
      try {
        for (const value of ["false", "0", "no", "off", "FALSE"]) {
          process.env[envKey] = value;
          runBatch(undefined);
        }
      } finally {
        if (previous === undefined) delete process.env[envKey];
        else process.env[envKey] = previous;
      }
    }
  } finally {
    contextManager.disable();
    context.disable();
    Object.defineProperty(trace, "getTracerProvider", {
      configurable: true,
      writable: true,
      value: originalGetTracerProvider,
    });
  }
});
