import test from "node:test";
import assert from "node:assert/strict";

import { context, trace } from "@opentelemetry/api";
import { AsyncLocalStorageContextManager } from "@opentelemetry/context-async-hooks";
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-base";
import { SpanAttributes } from "@traceloop/ai-semantic-conventions";

import { withTask } from "../dist/decorators/base.js";
import { shouldSendTraces } from "../dist/utils/context.js";

const exporter = new InMemorySpanExporter();
context.setGlobalContextManager(new AsyncLocalStorageContextManager().enable());
trace.setGlobalTracerProvider(
  new BasicTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })
);

const ENV_VARS = ["RESPAN_TRACE_CONTENT", "TRACELOOP_TRACE_CONTENT"];

function runTask(config = {}) {
  exporter.reset();
  withTask({ name: "secret_task", ...config }, (input) => `echo ${input}`, undefined, "s3cret");
  const [span] = exporter.getFinishedSpans();
  return span.attributes;
}

function withEnv(name, value, fn) {
  const saved = Object.fromEntries(ENV_VARS.map((key) => [key, process.env[key]]));
  for (const key of ENV_VARS) delete process.env[key];
  if (name) process.env[name] = value;
  try {
    return fn();
  } finally {
    for (const key of ENV_VARS) {
      if (saved[key] === undefined) delete process.env[key];
      else process.env[key] = saved[key];
    }
  }
}

test("content is recorded by default", () => {
  withEnv(undefined, undefined, () => {
    const attrs = runTask();
    assert.ok(attrs[SpanAttributes.TRACELOOP_ENTITY_INPUT]);
    assert.ok(attrs[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]);
  });
});

test("traceContent: false on the decorator keeps its own input and output out", () => {
  withEnv(undefined, undefined, () => {
    const attrs = runTask({ traceContent: false });
    assert.equal(attrs[SpanAttributes.TRACELOOP_ENTITY_INPUT], undefined);
    assert.equal(attrs[SpanAttributes.TRACELOOP_ENTITY_OUTPUT], undefined);
  });
});

for (const name of ENV_VARS) {
  for (const value of ["0", "false", "False", "no", "off", " OFF "]) {
    test(`${name}=${JSON.stringify(value)} turns content off`, () => {
      withEnv(name, value, () => {
        assert.equal(shouldSendTraces(), false);
        const attrs = runTask();
        assert.equal(attrs[SpanAttributes.TRACELOOP_ENTITY_INPUT], undefined);
        assert.equal(attrs[SpanAttributes.TRACELOOP_ENTITY_OUTPUT], undefined);
      });
    });
  }
}

test("other values keep content on", () => {
  for (const value of ["true", "1", ""]) {
    withEnv("RESPAN_TRACE_CONTENT", value, () => {
      assert.equal(shouldSendTraces(), true);
    });
  }
});
