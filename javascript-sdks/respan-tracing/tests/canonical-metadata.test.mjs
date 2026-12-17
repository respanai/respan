import test from "node:test";
import assert from "node:assert/strict";

import { context } from "@opentelemetry/api";
import {
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import {
  RespanSpanAttributes,
  ToolCallSchema,
  safeJsonStringify,
  toJsonable,
} from "@respan/respan-sdk";
import { SpanAttributes } from "@traceloop/ai-semantic-conventions";

import {
  buildReadableSpan,
  propagateAttributes,
  withRespanSpanAttributes,
  withTask,
  withWorkflow,
} from "../dist/index.js";
import { mergeCanonicalMetadata } from "../dist/utils/metadata.js";
import { RespanCompositeProcessor } from "../dist/processor/composite.js";

const METADATA_ATTR = RespanSpanAttributes.RESPAN_METADATA;
const ALIAS_PREFIX = `${METADATA_ATTR}.`;

class RecordingManager {
  onStart() {}
  onEnd() {}
  async shutdown() {}
  async forceFlush() {}
}

const exporter = new InMemorySpanExporter();

// register() installs the async context manager propagateAttributes reads from.
const provider = new NodeTracerProvider({
  spanProcessors: [
    new RespanCompositeProcessor(new RecordingManager()),
    new SimpleSpanProcessor(exporter),
  ],
});
provider.register();
const tracer = provider.getTracer("canonical-metadata-test");

function aliasKeys(attributes) {
  return Object.keys(attributes).filter((key) => key.startsWith(ALIAS_PREFIX));
}

function startedSpanAttributes(attributes, propagated) {
  return propagateAttributes(propagated, () => {
    const span = tracer.startSpan("metadata_span", { attributes }, context.active());
    span.end();
    return span.attributes;
  });
}

const PROPAGATED = {
  metadata: { foo: "propagated", tenant: "acme", shared: "propagated" },
};
const ALIASES = {
  [`${ALIAS_PREFIX}foo`]: "alias",
  [`${ALIAS_PREFIX}shared`]: "alias",
};
const EXPECTED_ALIAS_MERGE = { foo: "alias", tenant: "acme", shared: "alias" };

const SPAN_SOURCES = {
  "live span (composite processor)": startedSpanAttributes,
  "buildReadableSpan": (attributes, propagated) =>
    propagateAttributes(propagated, () =>
      buildReadableSpan({ name: "metadata_span", attributes }).attributes
    ),
};

for (const [source, spanAttributes] of Object.entries(SPAN_SOURCES)) {
  test(`${source}: aliases + propagated metadata export one canonical JSON`, () => {
    const attrs = spanAttributes({ ...ALIASES }, PROPAGATED);

    assert.deepEqual(aliasKeys(attrs), []);
    assert.equal(typeof attrs[METADATA_ATTR], "string");
    assert.deepEqual(JSON.parse(attrs[METADATA_ATTR]), EXPECTED_ALIAS_MERGE);
  });

  test(`${source}: explicit span metadata wins over aliases and propagated`, () => {
    const attrs = spanAttributes(
      {
        ...ALIASES,
        [METADATA_ATTR]: JSON.stringify({ foo: "explicit", own: 1 }),
      },
      PROPAGATED
    );

    assert.deepEqual(aliasKeys(attrs), []);
    assert.deepEqual(JSON.parse(attrs[METADATA_ATTR]), {
      foo: "explicit",
      tenant: "acme",
      shared: "alias",
      own: 1,
    });
  });

  test(`${source}: explicit span metadata wins over propagated`, () => {
    const attrs = spanAttributes(
      { [METADATA_ATTR]: JSON.stringify({ foo: "explicit" }) },
      PROPAGATED
    );

    assert.deepEqual(aliasKeys(attrs), []);
    assert.deepEqual(JSON.parse(attrs[METADATA_ATTR]), {
      foo: "explicit",
      tenant: "acme",
      shared: "propagated",
    });
  });

  test(`${source}: propagated metadata alone becomes canonical JSON`, () => {
    const attrs = spanAttributes({}, PROPAGATED);

    assert.deepEqual(aliasKeys(attrs), []);
    assert.deepEqual(JSON.parse(attrs[METADATA_ATTR]), PROPAGATED.metadata);
  });
}

test("live span without propagated metadata keeps its attributes untouched", () => {
  const span = tracer.startSpan("metadata_span", { attributes: { ...ALIASES } });
  span.end();

  assert.deepEqual(aliasKeys(span.attributes).sort(), Object.keys(ALIASES).sort());
  assert.equal(span.attributes[METADATA_ATTR], undefined);
});

class FakeClient {
  constructor(apiKey = "sk-proj-SECRETKEY123") {
    this.apiKey = apiKey;
    this._headers = { authorization: `Bearer ${apiKey}` };
  }
}

class Assistant {
  constructor() {
    this.client = new FakeClient();
    this.model = "gpt-4o";
  }
}

test("withTask and withWorkflow bound class instances on both inputs and outputs", async () => {
  exporter.reset();

  const syncResult = withTask(
    { name: "sync_task" },
    (assistant, extra) => ({
      assistant,
      clients: [new FakeClient()],
      nested: new Map([["client", new FakeClient()]]),
      extra,
    }),
    new Assistant(),
    "ok"
  );
  assert.ok(syncResult.assistant instanceof Assistant);

  const asyncResult = await withWorkflow(
    { name: "async_workflow" },
    async () => new Assistant()
  );
  assert.ok(asyncResult instanceof Assistant);

  const spans = exporter.getFinishedSpans();
  assert.equal(spans.length, 2);

  const [syncSpan, asyncSpan] = spans;
  const syncInput = syncSpan.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT];
  const syncOutput = syncSpan.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT];
  const asyncOutput =
    asyncSpan.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT];

  assert.deepEqual(JSON.parse(syncInput), {
    args: ["<Assistant>", "ok"],
    kwargs: {},
  });
  assert.deepEqual(JSON.parse(syncOutput), {
    assistant: "<Assistant>",
    clients: ["<FakeClient>"],
    nested: { client: "<FakeClient>" },
    extra: "ok",
  });
  assert.equal(JSON.parse(asyncOutput), "<Assistant>");

  for (const raw of [syncInput, syncOutput, asyncOutput]) {
    assert.ok(!raw.includes("sk-proj-SECRETKEY123"));
  }
});

test("decorator serialization handles plain values, Date, Map, Set, binary, bigint, NaN, and null", () => {
  exporter.reset();

  const date = new Date("2026-08-17T12:00:00.000Z");
  withTask(
    { name: "scalar_null_task" },
    () => ({
      date,
      map: new Map([["k", 1]]),
      set: new Set(["a", "b"]),
      bytes: new Uint8Array([1, 2, 3]),
      big: 12345678901234567890n,
      nan: Number.NaN,
      inf: Number.POSITIVE_INFINITY,
    }),
    null
  );

  const [span] = exporter.getFinishedSpans();
  assert.deepEqual(
    JSON.parse(span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]),
    { args: [null], kwargs: {} }
  );
  assert.deepEqual(
    JSON.parse(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]),
    {
      date: "2026-08-17T12:00:00.000Z",
      map: { k: 1 },
      set: ["a", "b"],
      bytes: "<Uint8Array: 3 bytes>",
      big: "12345678901234567890",
      nan: "NaN",
      inf: "Infinity",
    }
  );
});

test("decorator serialization handles circular references, shared DAG refs, deep nesting, and >1MB payloads", () => {
  exporter.reset();

  const cyclicObj = { name: "root" };
  cyclicObj.self = cyclicObj;

  const cyclicArr = [1];
  cyclicArr.push(cyclicArr);

  const shared = { ok: true };
  let deep = "leaf";
  for (let i = 0; i < 40; i += 1) {
    deep = { child: deep };
  }

  withTask({ name: "graph_task" }, () => ({
    cyclicObj,
    cyclicArr,
    dag: { a: shared, b: shared },
    deep,
  }));

  withTask({ name: "oversized_task" }, () => "x".repeat(1_000_005));

  const [graphSpan, oversizedSpan] = exporter.getFinishedSpans();
  const graphOut = JSON.parse(
    graphSpan.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]
  );
  assert.deepEqual(graphOut.cyclicObj, {
    name: "root",
    self: "<Circular Object>",
  });
  assert.deepEqual(graphOut.cyclicArr, [1, "<Circular Array>"]);
  assert.deepEqual(graphOut.dag, { a: { ok: true }, b: { ok: true } });
  assert.ok(JSON.stringify(graphOut.deep).includes("<Object>"));

  assert.equal(
    oversizedSpan.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT],
    undefined
  );
});

test("shared serializer redacts credential keys, bounds depth/nodes, and skips getters/toJSON", () => {
  let reads = 0;
  class SecretSdkClient {
    constructor() {
      this.apiKey = "sk-secret-instance";
      this.headers = { authorization: "Bearer instance-secret" };
    }
  }
  const circular = {
    authorization: "Bearer top-secret",
    cookie: "sid=cookie-secret",
    "set-cookie": "sid=set-cookie-secret",
    api_key: "sk-api-key",
    apikey: "sk-apikey",
    token: "tok-secret",
    secret: "sec-val",
    password: "pw-secret",
    safe: "visible",
    client: new SecretSdkClient(),
    toJSON() {
      reads += 1;
      return { leaked: true };
    },
  };
  Object.defineProperty(circular, "getterSecret", {
    enumerable: true,
    get() {
      reads += 1;
      return "getter-value";
    },
  });
  circular.self = circular;

  let deep = { leaf: "bottom" };
  for (let i = 0; i < 24; i += 1) {
    deep = { next: deep };
  }
  const wide = {};
  for (let i = 0; i < 1200; i += 1) {
    wide[`k${i}`] = i;
  }

  const normalized = toJsonable({ circular, deep, wide });
  const encoded = safeJsonStringify({ circular, deep, wide });
  assert.equal(reads, 0);
  for (const secretText of [
    "sk-secret-instance",
    "instance-secret",
    "top-secret",
    "cookie-secret",
    "set-cookie-secret",
    "sk-api-key",
    "sk-apikey",
    "tok-secret",
    "sec-val",
    "pw-secret",
    "getter-value",
  ]) {
    assert.ok(!encoded.includes(secretText), `must not leak ${secretText}`);
  }
  assert.equal(normalized.circular.client, "<SecretSdkClient>");
  assert.equal(normalized.circular.self, "<Circular Object>");
  assert.equal(normalized.circular.authorization, "[REDACTED]");
  assert.equal(normalized.circular.password, "[REDACTED]");
  assert.equal(normalized.circular.safe, "visible");
  assert.equal(normalized.wide["..."], "<Truncated>");
  assert.ok(JSON.stringify(normalized.deep).includes("<Object>"));

  const parsedTool = ToolCallSchema.parse({
    toolName: "call",
    args: circular,
  });
  assert.ok(!parsedTool.function.arguments.includes("top-secret"));
  assert.ok(parsedTool.function.arguments.includes("<SecretSdkClient>"));
  assert.ok(parsedTool.function.arguments.includes("<Circular Object>"));
});

test("metadata merge, buildReadableSpan, and withRespanSpanAttributes bound and redact inputs", async () => {
  class FakeAuthClient {
    constructor() {
      this.apiKey = "sk-secret";
    }
  }
  const cyclic = { api_key: "sk-meta", ok: "yes" };
  cyclic.self = cyclic;

  const merged = JSON.parse(mergeCanonicalMetadata(cyclic, { client: new FakeAuthClient() }));
  assert.equal(merged.api_key, "[REDACTED]");
  assert.equal(merged.client, "<FakeAuthClient>");
  assert.equal(merged.self, "<Circular Object>");
  assert.equal(merged.ok, "yes");

  const span = propagateAttributes(
    { prompt: { prompt_id: "p1", variables: { authorization: "Bearer p-secret", client: new FakeAuthClient() } } },
    () => buildReadableSpan({ name: "bounded_span", attributes: {} }),
  );
  const promptJson = span.attributes[RespanSpanAttributes.RESPAN_PROMPT];
  assert.ok(promptJson);
  assert.ok(!promptJson.includes("p-secret"));
  assert.ok(!promptJson.includes("sk-secret"));
  assert.ok(promptJson.includes("<FakeAuthClient>"));

  exporter.reset();
  await tracer.startActiveSpan("attr_span", async (activeSpan) => {
    await withRespanSpanAttributes(() => undefined, {
      metadata: { nested: cyclic },
    });
    activeSpan.end();
  });
  const [finished] = exporter.getFinishedSpans();
  const metaAttr = finished.attributes[`${METADATA_ATTR}.nested`];
  assert.ok(!metaAttr.includes("sk-meta"));
  assert.ok(metaAttr.includes("<Circular Object>"));
});
