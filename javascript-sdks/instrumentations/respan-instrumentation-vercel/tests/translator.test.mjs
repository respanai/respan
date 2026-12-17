import test from "node:test";
import assert from "node:assert/strict";

import { VercelAITranslator } from "../dist/_translator.js";

function runTranslator(name, attributes, options = {}) {
  const span = {
    name,
    instrumentationScope: options.instrumentationScope,
    instrumentationScope: options.instrumentationScope ?? { name: "ai" },
    attributes: { ...attributes },
  };
  const writableSpan = {
    name,
    instrumentationScope: options.instrumentationScope,
    instrumentationScope: options.instrumentationScope ?? { name: "ai" },
    setAttribute(key, value) {
      span.attributes[key] = value;
    },
  };

  const translator = new VercelAITranslator();
  translator.onStart(writableSpan, undefined);
  translator.onEnd(span);

  assert.equal(
    span.attributes["traceloop.entity.name"],
    options.expectedEntityName ?? name,
  );
  assert.equal(
    span.attributes["traceloop.entity.path"],
    options.expectedEntityPath ?? "",
  );

  return span.attributes;
}

const offContractAliasKeys = [
  "tools",
  "tool_calls",
  "model",
  "prompt_tokens",
  "completion_tokens",
  "total_request_tokens",
  "span_tools",
  "has_tool_calls",
  "parallel_tool_calls",
  "respan.span.tools",
  "respan.span.tool_calls",
  "respan.span.handoffs",
];

function assertNoRawModernToolAttrs(attrs) {
  const rawKeys = Object.keys(attrs).filter((key) =>
    key.startsWith("gen_ai.tool."),
  );
  assert.deepEqual(rawKeys, []);
}
const rawAI7EnvelopeKeys = [
  "gen_ai.operation.name",
  "gen_ai.provider.name",
  "gen_ai.input.messages",
  "gen_ai.output.messages",
  "gen_ai.tool.definitions",
  "gen_ai.usage.cache_read.input_tokens",
];

function assertNoRawAI7EnvelopeAttrs(attrs) {
  for (const key of rawAI7EnvelopeKeys) {
    assert.equal(attrs[key], undefined, `${key} should be stripped`);
  }
}

function assertNoDottedMetadataAttrs(attrs) {
  const dottedKeys = Object.keys(attrs).filter((key) =>
    key.startsWith("respan.metadata."),
  );
  assert.deepEqual(dottedKeys, []);
}

function assertNoLLMSpecificAttrs(attrs) {
  const llmKeys = Object.keys(attrs).filter(
    (key) => key.startsWith("gen_ai.") || key.startsWith("llm."),
  );
  assert.deepEqual(llmKeys, []);
}
function assertNoOffContractAliases(attrs) {
  for (const key of offContractAliasKeys) {
    assert.equal(attrs[key], undefined, `${key} should be stripped`);
  }
  assertNoRawModernToolAttrs(attrs);
  assertNoRawAI7EnvelopeAttrs(attrs);
  assertNoDottedMetadataAttrs(attrs);
}

function assertNoRawAIAttrs(attrs) {
  const rawKeys = Object.keys(attrs).filter((key) => key.startsWith("ai."));
  assert.deepEqual(rawKeys, []);
}

const baseLLMSpan = {
  "ai.model.id": "gpt-4o-mini",
  "ai.model.provider": "openai.chat",
  "ai.prompt.messages": JSON.stringify([{ role: "user", content: "hi" }]),
  "ai.response.text": "hello",
  "gen_ai.usage.input_tokens": 5,
  "gen_ai.usage.output_tokens": 3,
  "ai.usage.totalTokens": 8,
  "traceloop.span.kind": "task",
};

test("translated spans preserve an existing canonical entity path", () => {
  const attrs = runTranslator(
    "ai.generateText.doGenerate",
    {
      ...baseLLMSpan,
      "traceloop.entity.path": "workflow.agent",
    },
    { expectedEntityPath: "workflow.agent" },
  );

  assert.equal(attrs["traceloop.entity.name"], "ai.generateText.doGenerate");
  assert.equal(attrs["traceloop.entity.path"], "workflow.agent");
});

test("free-form metadata is merged into the canonical JSON attribute", () => {
  const attrs = runTranslator("ai.generateText.doGenerate", {
    ...baseLLMSpan,
    "respan.metadata": JSON.stringify({ existing: "keep" }),
    "respan.metadata.legacy": "legacy-value",
    "ai.telemetry.metadata.custom": "custom-value",
    "ai.telemetry.metadata.prompt_unit_price": "0.01",
    "ai.telemetry.metadata.userId": "user-1",
    "ai.response.msToFinish": 250,
    "gen_ai.usage.cost": 0.002,
  });

  assert.equal(attrs["respan.customer_params.customer_identifier"], "user-1");
  assert.deepEqual(JSON.parse(attrs["respan.metadata"]), {
    existing: "keep",
    legacy: "legacy-value",
    custom: "custom-value",
    prompt_unit_price: "0.01",
    userId: "user-1",
    generation_time: "0.25",
    cost: "0.002",
  });
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

test("agent display names use the canonical entity name without LLM fields", () => {
  const attrs = runTranslator(
    "ai.agent",
    {
      "ai.agent.name": "planner",
      "ai.telemetry.metadata.agent_name": "metadata-planner",
      "respan.metadata.agent_name": "legacy-planner",
      "gen_ai.operation.name": "agent_step",
      "gen_ai.provider.name": "openai",
      "gen_ai.request.model": "gpt-4o-mini",
      "gen_ai.usage.input_tokens": 3,
      "llm.request.type": "chat",
    },
    { expectedEntityName: "planner" },
  );

  assert.equal(attrs["respan.entity.log_type"], "agent");
  assert.equal(attrs["traceloop.entity.name"], "planner");
  assertNoLLMSpecificAttrs(attrs);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

for (const [name, logType] of [
  ["ai.agent.step", "task"],
  ["ai.workflow", "workflow"],
]) {
  test(`${name} strips LLM-only fields from structural spans`, () => {
    const attrs = runTranslator(name, {
      "gen_ai.operation.name": "agent_step",
      "gen_ai.provider.name": "openai",
      "gen_ai.request.model": "gpt-4o-mini",
      "gen_ai.input.messages": "[]",
      "gen_ai.output.messages": "[]",
      "gen_ai.usage.input_tokens": 3,
      "llm.request.type": "chat",
    });

    assert.equal(attrs["respan.entity.log_type"], logType);
    assertNoLLMSpecificAttrs(attrs);
    assertNoOffContractAliases(attrs);
  });
}

test("ai.generateText.doGenerate is classified as LLM text, not task", () => {
  const attrs = runTranslator("ai.generateText.doGenerate", baseLLMSpan);

  assert.equal(attrs["respan.entity.log_type"], "text");
  assert.equal(attrs["llm.request.type"], "chat");
  assert.equal(attrs["gen_ai.system"], "openai");
  assert.equal(attrs["gen_ai.request.model"], "gpt-4o-mini");
  assert.equal(attrs["gen_ai.prompt.0.role"], "user");
  assert.equal(attrs["gen_ai.prompt.0.content"], "hi");
  assert.equal(attrs["gen_ai.completion.0.role"], "assistant");
  assert.equal(attrs["gen_ai.completion.0.content"], "hello");
  assert.equal(attrs["gen_ai.usage.input_tokens"], 5);
  assert.equal(attrs["gen_ai.usage.output_tokens"], 3);
  assert.equal(attrs["gen_ai.usage.prompt_tokens"], 5);
  assert.equal(attrs["gen_ai.usage.completion_tokens"], 3);
  assert.equal(attrs["llm.usage.total_tokens"], 8);
  assert.equal(attrs["traceloop.span.kind"], undefined);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

test("telemetry metadata prompt_id/version/name promote to top-level columns", () => {
  const attrs = runTranslator("ai.generateText.doGenerate", {
    ...baseLLMSpan,
    "ai.telemetry.metadata.prompt_id": "prompt-abc-123",
    "ai.telemetry.metadata.prompt_version_number": "3",
    "ai.telemetry.metadata.prompt_name": "triage",
  });

  // Promoted to top-level so the trace-v2 ingest fills the native columns
  // (prompt_id / prompt_version_number / prompt_name), not just metadata.
  assert.equal(attrs["prompt_id"], "prompt-abc-123");
  assert.equal(attrs["prompt_version_number"], 3);
  assert.equal(attrs["prompt_name"], "triage");
});

test("ai.streamText.doStream is classified as LLM text, not task", () => {
  const attrs = runTranslator("ai.streamText.doStream", baseLLMSpan);

  assert.equal(attrs["respan.entity.log_type"], "text");
  assert.equal(attrs["llm.request.type"], "chat");
  assert.equal(attrs["gen_ai.request.model"], "gpt-4o-mini");
  assert.equal(attrs["llm.is_streaming"], true);
  assert.equal(attrs["traceloop.span.kind"], undefined);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

test("ai.response is classified as LLM text, not response", () => {
  const attrs = runTranslator("ai.response", baseLLMSpan);

  assert.equal(attrs["respan.entity.log_type"], "text");
  assert.equal(attrs["llm.request.type"], "chat");
  assert.equal(attrs["gen_ai.request.model"], "gpt-4o-mini");
  assert.equal(attrs["traceloop.span.kind"], undefined);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

for (const name of [
  "ai.generateText",
  "ai.streamText",
  "ai.generateObject",
  "ai.streamObject",
  "ai.embed",
  "ai.embedMany",
]) {
  test(`${name} parent wrapper is structural and carries no LLM fields`, () => {
    const attrs = runTranslator(name, {
      "ai.model.id": "gpt-4o-mini",
      "ai.model.provider": "openai.chat",
      "ai.prompt.messages": JSON.stringify([{ role: "user", content: "hello" }]),
      "ai.response.text": "world",
      "ai.usage.promptTokens": 9,
      "ai.usage.completionTokens": 6,
      "ai.values": [JSON.stringify("embed this")],
      "ai.embeddings": [JSON.stringify([0.1, 0.2])],
      "gen_ai.request.model": "duplicate-model",
      "gen_ai.usage.input_tokens": 9,
      "gen_ai.usage.output_tokens": 6,
      "llm.request.type": "chat",
      "llm.usage.total_tokens": 15,
      "traceloop.span.kind": "task",
      model: "gpt-4o-mini",
      prompt_tokens: 9,
    });

    assert.equal(attrs["respan.entity.log_type"], "task");
    assert.equal(attrs["traceloop.entity.name"], name);
    assert.equal(attrs["traceloop.entity.path"], "");
    assert.equal(attrs["traceloop.entity.input"], undefined);
    assert.equal(attrs["traceloop.entity.output"], undefined);
    assert.equal(attrs["traceloop.span.kind"], undefined);
    assertNoLLMSpecificAttrs(attrs);
    assertNoRawAIAttrs(attrs);
    assertNoOffContractAliases(attrs);
  });
}

test("object generation spans map object output into canonical completion fields", () => {
  const responseObject = { answer: "Tokyo", confidence: 0.98 };
  const attrs = runTranslator("ai.generateObject.doGenerate", {
    "ai.model.id": "gpt-4o-mini",
    "ai.model.provider": "openai.chat",
    "ai.prompt": "return JSON",
    "ai.response.object": JSON.stringify(responseObject),
    "ai.usage.inputTokens": 11,
    "ai.usage.outputTokens": 7,
    "ai.schema": JSON.stringify({ type: "object" }),
    "traceloop.span.kind": "task",
  });

  assert.equal(attrs["respan.entity.log_type"], "text");
  assert.equal(attrs["llm.request.type"], "chat");
  assert.equal(attrs["gen_ai.prompt.0.role"], "user");
  assert.equal(attrs["gen_ai.prompt.0.content"], "return JSON");
  assert.equal(attrs["gen_ai.completion.0.role"], "assistant");
  assert.equal(attrs["gen_ai.completion.0.content"], JSON.stringify(responseObject));
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.output"]), {
    role: "assistant",
    content: JSON.stringify(responseObject),
  });
  assert.equal(attrs["gen_ai.usage.input_tokens"], 11);
  assert.equal(attrs["gen_ai.usage.output_tokens"], 7);
  assert.equal(attrs["llm.usage.total_tokens"], 18);
  assert.equal(attrs["traceloop.span.kind"], undefined);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

test("ai.embed.doEmbed is classified as embedding without synthetic usage fields", () => {
  const attrs = runTranslator("ai.embed.doEmbed", {
    "ai.model.id": "text-embedding-3-small",
    "ai.values": [JSON.stringify("embed this")],
    "ai.embeddings": [JSON.stringify([0.1, 0.2, 0.3])],
    "ai.usage.tokens": 7,
    "traceloop.span.kind": "task",
  });

  assert.equal(attrs["respan.entity.log_type"], "embedding");
  assert.equal(attrs["llm.request.type"], "embedding");
  assert.equal(attrs["gen_ai.request.model"], "text-embedding-3-small");
  assert.equal(attrs["gen_ai.usage.input_tokens"], undefined);
  assert.equal(attrs["gen_ai.usage.prompt_tokens"], undefined);
  assert.equal(attrs["llm.model_name"], undefined);
  assert.equal(attrs.model, undefined);
  assert.equal(attrs["llm.token_count.prompt"], undefined);
  assert.equal(attrs.prompt_tokens, undefined);
  assert.equal(attrs.total_request_tokens, undefined);
  assert.equal(attrs["traceloop.span.kind"], undefined);
  assert.equal(attrs["ai.usage.tokens"], undefined);
  assert.equal(attrs["ai.embeddings"], undefined);

  // The embedded text and the vector are captured into input/output (not
  // dropped) — debuggable RAG data; vendor keys are remapped then stripped.
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.input"]), ["embed this"]);
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.output"]), [[0.1, 0.2, 0.3]]);
  assert.equal(attrs["ai.values"], undefined);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

test("LLM spans emit tool definitions and tool calls in canonical fields only", () => {
  const tool = {
    type: "function",
    name: "weather",
    description: "Return weather.",
    inputSchema: {
      type: "object",
      properties: { city: { type: "string" } },
      required: ["city"],
    },
  };
  const toolCall = {
    id: "call_weather",
    type: "function",
    function: {
      name: "weather",
      arguments: JSON.stringify({ city: "Tokyo" }),
    },
  };

  const attrs = runTranslator("ai.generateText.doGenerate", {
    "ai.model.id": "gpt-4o",
    "ai.prompt.messages": JSON.stringify([{ role: "user", content: "weather in Tokyo" }]),
    "ai.prompt.tools": [JSON.stringify(tool)],
    "ai.response.toolCalls": JSON.stringify([toolCall]),
    "gen_ai.usage.input_tokens": 12,
    "gen_ai.usage.output_tokens": 4,
    tools: [tool],
    tool_calls: [toolCall],
    "respan.span.tools": [tool],
    "respan.span.tool_calls": [toolCall],
    span_tools: [tool],
    has_tool_calls: true,
    parallel_tool_calls: false,
  });

  const expectedTools = [
    {
      type: "function",
      function: {
        name: "weather",
        description: "Return weather.",
        parameters: tool.inputSchema,
      },
    },
  ];

  // Canonical fields only (per docs/SPAN_CONTRACT.md):
  assert.equal(attrs["gen_ai.prompt.0.role"], "user");
  assert.equal(attrs["gen_ai.prompt.0.content"], "weather in Tokyo");
  assert.equal(JSON.parse(attrs["llm.request.functions"]).length, 1);
  assert.deepEqual(JSON.parse(attrs["llm.request.functions"]), expectedTools);
  assert.deepEqual(JSON.parse(attrs["gen_ai.completion.0.tool_calls"]), [toolCall]);

  // Off-contract aliases must NOT be set:
  assertNoOffContractAliases(attrs);

  // Vendor-specific raw attrs stripped:
  assert.equal(attrs["ai.prompt.tools"], undefined);
  assert.equal(attrs["ai.response.toolCalls"], undefined);
  assertNoRawAIAttrs(attrs);
});

test("final text step does not echo prompt-history tool calls into completion", () => {
  const toolCall = {
    id: "call_weather",
    type: "function",
    function: {
      name: "weather",
      arguments: JSON.stringify({ city: "Tokyo" }),
    },
  };

  const attrs = runTranslator("ai.generateText.doGenerate", {
    "ai.model.id": "gpt-4o",
    "ai.prompt.messages": JSON.stringify([
      { role: "user", content: "weather in Tokyo" },
      { role: "assistant", content: "", tool_calls: [toolCall] },
      {
        role: "tool",
        tool_call_id: "call_weather",
        name: "weather",
        content: JSON.stringify({ city: "Tokyo", condition: "clear" }),
      },
    ]),
    "ai.response.text": "Tokyo is clear.",
  });

  // This turn emitted plain text, not a new tool call. The assistant's
  // earlier tool_calls remain in the prompt history (gen_ai.prompt.*),
  // not on this span's completion / top-level tool_calls fields.
  assert.equal(attrs.tool_calls, undefined);
  assert.equal(attrs["respan.span.tool_calls"], undefined);
  assert.equal(attrs["gen_ai.completion.0.tool_calls"], undefined);
  assert.equal(attrs.has_tool_calls, undefined);
  assert.deepEqual(JSON.parse(attrs["gen_ai.prompt.1.tool_calls"]), [toolCall]);
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.output"]), {
    role: "assistant",
    content: "Tokyo is clear.",
  });
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

test("ai.toolCall spans carry input/output only — no tool_calls aliases", () => {
  const attrs = runTranslator("ai.toolCall", {
    "ai.toolCall.id": "call_weather",
    "ai.toolCall.name": "weather",
    "ai.toolCall.args": JSON.stringify({ city: "Tokyo" }),
    "ai.toolCall.result": JSON.stringify({ city: "Tokyo", condition: "clear" }),
  });

  // The span's existence + log_type=tool IS the tool call.
  assert.equal(attrs["respan.entity.log_type"], "tool");
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.input"]), {
    name: "weather",
    arguments: { city: "Tokyo" },
  });
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.output"]), {
    city: "Tokyo",
    condition: "clear",
  });

  // Tool execution spans must NOT carry tool_calls aliases:
  assert.equal(attrs.tool_calls, undefined);
  assert.equal(attrs["respan.span.tool_calls"], undefined);
  assert.equal(attrs.span_tools, undefined);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

test("AI SDK 7 chat spans map gen_ai message parts into canonical chat fields", () => {
  const tool = {
    type: "function",
    name: "weather",
    description: "Return weather.",
    inputSchema: {
      type: "object",
      properties: { city: { type: "string" } },
      required: ["city"],
    },
  };
  const attrs = runTranslator(
    "chat gpt-4o-mini",
    {
      "gen_ai.operation.name": "chat",
      "gen_ai.provider.name": "openai",
      "gen_ai.request.model": "gpt-4o-mini",
      "gen_ai.input.messages": JSON.stringify([
        { role: "user", parts: [{ type: "text", content: "weather in Tokyo" }] },
      ]),
      "gen_ai.output.messages": JSON.stringify([
        {
          role: "assistant",
          parts: [
            { type: "text", content: "Calling weather." },
            { type: "tool_call", id: "call_weather", name: "weather", arguments: { city: "Tokyo" } },
          ],
          finish_reason: "tool_calls",
        },
      ]),
      "gen_ai.tool.definitions": JSON.stringify([tool]),
      "gen_ai.usage.input_tokens": 12,
      "gen_ai.usage.output_tokens": 4,
      "gen_ai.usage.cache_read.input_tokens": 2,
      "traceloop.span.kind": "task",
    },
    { instrumentationScope: { name: "gen_ai" } },
  );

  assert.equal(attrs["respan.entity.log_type"], "text");
  assert.equal(attrs["llm.request.type"], "chat");
  assert.equal(attrs["gen_ai.system"], "openai");
  assert.equal(attrs["gen_ai.request.model"], "gpt-4o-mini");
  assert.equal(attrs["gen_ai.prompt.0.role"], "user");
  assert.equal(attrs["gen_ai.prompt.0.content"], "weather in Tokyo");
  assert.equal(attrs["gen_ai.completion.0.role"], "assistant");
  assert.equal(attrs["gen_ai.completion.0.content"], "Calling weather.");
  assert.deepEqual(JSON.parse(attrs["gen_ai.completion.0.tool_calls"]), [
    {
      type: "function",
      id: "call_weather",
      function: {
        name: "weather",
        arguments: JSON.stringify({ city: "Tokyo" }),
      },
    },
  ]);
  assert.deepEqual(JSON.parse(attrs["llm.request.functions"]), [
    {
      type: "function",
      function: {
        name: "weather",
        description: "Return weather.",
        parameters: tool.inputSchema,
      },
    },
  ]);
  assert.equal(attrs["gen_ai.usage.prompt_tokens"], 12);
  assert.equal(attrs["gen_ai.usage.completion_tokens"], 4);
  assert.equal(attrs["llm.usage.total_tokens"], 16);
  assert.equal(attrs["llm.usage.cache_read_input_tokens"], 2);
  assert.equal(attrs["gen_ai.usage.cache_read.input_tokens"], undefined);
  assert.equal(attrs["traceloop.span.kind"], undefined);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

test("AI SDK 7 invoke_agent spans are structural agent roots", () => {
  const attrs = runTranslator(
    "invoke_agent research-agent",
    {
      "gen_ai.operation.name": "invoke_agent",
      "gen_ai.agent.id": "agent-123",
      "gen_ai.agent.name": "research-agent",
      "gen_ai.provider.name": "openai",
      "gen_ai.request.model": "gpt-4o-mini",
      "gen_ai.input.messages": JSON.stringify([
        { role: "user", parts: [{ type: "text", content: "research this" }] },
      ]),
      "gen_ai.output.messages": JSON.stringify([
        { role: "assistant", parts: [{ type: "text", content: "done" }] },
      ]),
      "gen_ai.usage.input_tokens": 8,
      "gen_ai.usage.output_tokens": 4,
      "gen_ai.usage.cache_read.input_tokens": 2,
      "llm.request.type": "chat",
      "llm.usage.total_tokens": 12,
    },
    {
      instrumentationScope: { name: "gen_ai" },
      expectedEntityName: "research-agent",
    },
  );

  assert.equal(attrs["respan.entity.log_type"], "agent");
  assert.equal(attrs["traceloop.entity.name"], "research-agent");
  assert.equal(attrs["traceloop.entity.path"], "");
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.input"]), [
    { role: "user", content: "research this" },
  ]);
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.output"]), {
    role: "assistant",
    content: "done",
  });
  assertNoLLMSpecificAttrs(attrs);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

test("AI SDK 7 execute_tool spans carry input/output only", () => {
  const attrs = runTranslator(
    "execute_tool weather",
    {
      "gen_ai.operation.name": "execute_tool",
      "gen_ai.tool.name": "weather",
      "gen_ai.tool.call.id": "call_weather",
      "gen_ai.tool.type": "function",
      "gen_ai.tool.call.arguments": JSON.stringify({ city: "Tokyo" }),
      "gen_ai.tool.call.result": JSON.stringify({ city: "Tokyo", condition: "clear" }),
    },
    { instrumentationScope: { name: "gen_ai" } },
  );

  assert.equal(attrs["respan.entity.log_type"], "tool");
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.input"]), {
    name: "weather",
    arguments: { city: "Tokyo" },
  });
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.output"]), {
    city: "Tokyo",
    condition: "clear",
  });
  assert.equal(attrs.tool_calls, undefined);
  assert.equal(attrs["respan.span.tool_calls"], undefined);
  assertNoRawModernToolAttrs(attrs);
  assertNoLLMSpecificAttrs(attrs);
  assertNoRawAIAttrs(attrs);
  assertNoOffContractAliases(attrs);
});

// ── Semantic span-name hints & structural wrappers ───────────────────────────

test("ai.generateText wrapper is drop-marked but still enriched for legacy export", () => {
  const attrs = runTranslator("ai.generateText", {
    "ai.prompt.messages": JSON.stringify([{ role: "user", content: "hi" }]),
  });

  assert.equal(attrs["respan.internal.drop_span"], true);
  // Still classified so the legacy style exports it as before.
  assert.equal(attrs["respan.entity.log_type"], "task");
});

test("ai.toolCall spans carry tool name hints", () => {
  const attrs = runTranslator("ai.toolCall", {
    "ai.toolCall.name": "lookup_weather",
    "ai.toolCall.args": JSON.stringify({ city: "Tokyo" }),
  });

  assert.equal(attrs["respan.internal.span_name.kind"], "tool");
  assert.equal(attrs["respan.internal.span_name.detail"], "lookup_weather");
});

test("children of an open wrapper are stamped with the export-time parent", () => {
  const translator = new VercelAITranslator();

  function makeSpan(name, spanId, parentSpanId) {
    const attributes = {};
    return {
      name,
      attributes,
      parentSpanId,
      instrumentationScope: { name: "ai" },
      spanContext: () => ({ spanId }),
      setAttribute(key, value) {
        attributes[key] = value;
      },
    };
  }

  const wrapper = makeSpan("ai.generateText", "wrapper-1", "agent-1");
  translator.onStart(wrapper, undefined);
  assert.equal(wrapper.attributes["respan.internal.drop_span"], true);

  const child = makeSpan("ai.generateText.doGenerate", "child-1", "wrapper-1");
  translator.onStart(child, undefined);
  assert.equal(
    child.attributes["respan.internal.export_parent_span_id"],
    "agent-1"
  );

  // Sibling spans not under the wrapper are untouched.
  const outside = makeSpan("ai.toolCall", "tool-1", "agent-1");
  translator.onStart(outside, undefined);
  assert.equal(outside.attributes["respan.internal.export_parent_span_id"], undefined);

  // After the wrapper ends, the registry entry is released.
  translator.onEnd(wrapper);
  const late = makeSpan("ai.generateText.doGenerate", "child-2", "wrapper-1");
  translator.onStart(late, undefined);
  assert.equal(late.attributes["respan.internal.export_parent_span_id"], undefined);
});

test("root wrapper children are marked for root promotion", () => {
  const translator = new VercelAITranslator();
  const attributes = {};
  const wrapper = {
    name: "ai.streamText",
    attributes: {},
    parentSpanId: undefined,
    instrumentationScope: { name: "ai" },
    spanContext: () => ({ spanId: "wrapper-root" }),
    setAttribute(key, value) {
      wrapper.attributes[key] = value;
    },
  };
  translator.onStart(wrapper, undefined);

  const child = {
    name: "ai.streamText.doStream",
    attributes,
    parentSpanId: "wrapper-root",
    instrumentationScope: { name: "ai" },
    spanContext: () => ({ spanId: "child-root" }),
    setAttribute(key, value) {
      attributes[key] = value;
    },
  };
  translator.onStart(child, undefined);
  assert.equal(attributes["respan.internal.export_parent_span_id"], "");
});

function makeCorrelatedSpan({
  name,
  traceId,
  spanId,
  parentSpanId,
  attributes = {},
  scope = "gen_ai",
}) {
  const span = {
    name,
    attributes: { ...attributes },
    instrumentationScope: { name: scope },
    parentSpanContext: parentSpanId
      ? { traceId, spanId: parentSpanId }
      : undefined,
    spanContext: () => ({ traceId, spanId }),
    setAttribute(key, value) {
      span.attributes[key] = value;
    },
  };
  return span;
}

test("AI SDK 7 nested embeddings drop only the proven structural parent", () => {
  const translator = new VercelAITranslator();
  const root = makeCorrelatedSpan({
    name: "embeddings probe-embedding",
    traceId: "trace-embedding",
    spanId: "embedding-root",
    parentSpanId: "agent-root",
    attributes: {
      "gen_ai.operation.name": "embeddings",
      "ai.value": "embed this",
    },
  });

  translator.onStart(root, undefined);
  assert.equal(root.attributes["respan.internal.drop_span"], undefined);

  const child = makeCorrelatedSpan({
    name: "embeddings probe-embedding",
    traceId: "trace-embedding",
    spanId: "embedding-child",
    parentSpanId: "embedding-root",
    attributes: {
      "gen_ai.operation.name": "embeddings",
      "ai.values": ["embed this"],
      "ai.embeddings": [[0.1, 0.2, 0.3]],
    },
  });
  translator.onStart(child, undefined);

  assert.equal(root.attributes["respan.internal.drop_span"], true);
  assert.equal(child.attributes["respan.internal.drop_span"], undefined);
  assert.equal(
    child.attributes["respan.internal.export_parent_span_id"],
    "agent-root",
  );

  translator.onEnd(child);
  translator.onEnd(root);
  assert.equal(child.attributes["respan.entity.log_type"], "embedding");
  assert.deepEqual(
    JSON.parse(child.attributes["traceloop.entity.input"]),
    ["embed this"],
  );
});

test("AI SDK 7 standalone embeddings remain canonical export candidates", () => {
  const translator = new VercelAITranslator();
  const standalone = makeCorrelatedSpan({
    name: "embeddings standalone-model",
    traceId: "trace-standalone",
    spanId: "standalone",
    attributes: {
      "gen_ai.operation.name": "embeddings",
      "ai.value": "standalone input",
      "ai.embedding": [0.4, 0.5],
    },
  });

  translator.onStart(standalone, undefined);
  translator.onEnd(standalone);

  assert.equal(standalone.attributes["respan.internal.drop_span"], undefined);
  assert.equal(standalone.attributes["respan.entity.log_type"], "embedding");
  assert.equal(
    standalone.attributes["traceloop.entity.input"],
    "standalone input",
  );
  assert.deepEqual(
    JSON.parse(standalone.attributes["traceloop.entity.output"]),
    [0.4, 0.5],
  );
});

for (const [wrapperName, childName] of [
  ["ai.embed", "ai.embed.doEmbed"],
  ["ai.embedMany", "ai.embedMany.doEmbed"],
]) {
  test(`${wrapperName} is a classic structural embedding wrapper`, () => {
    const translator = new VercelAITranslator();
    const wrapper = makeCorrelatedSpan({
      name: wrapperName,
      traceId: `trace-${wrapperName}`,
      spanId: "classic-wrapper",
      parentSpanId: "classic-agent",
      scope: "ai",
    });
    const child = makeCorrelatedSpan({
      name: childName,
      traceId: `trace-${wrapperName}`,
      spanId: "classic-child",
      parentSpanId: "classic-wrapper",
      attributes: {
        "ai.values": ["classic input"],
        "ai.embeddings": [[0.6, 0.7]],
      },
      scope: "ai",
    });

    translator.onStart(wrapper, undefined);
    translator.onStart(child, undefined);

    assert.equal(wrapper.attributes["respan.internal.drop_span"], true);
    assert.equal(
      child.attributes["respan.internal.export_parent_span_id"],
      "classic-agent",
    );
    assert.equal(child.attributes["respan.entity.log_type"], "embedding");
  });
}

test("embedding correlation is isolated by trace under concurrent reused span IDs", () => {
  const translator = new VercelAITranslator();
  const rootA = makeCorrelatedSpan({
    name: "embeddings shared-model",
    traceId: "trace-a",
    spanId: "reused-root",
    attributes: { "gen_ai.operation.name": "embeddings" },
  });
  const rootB = makeCorrelatedSpan({
    name: "embeddings shared-model",
    traceId: "trace-b",
    spanId: "reused-root",
    attributes: { "gen_ai.operation.name": "embeddings" },
  });
  translator.onStart(rootA, undefined);
  translator.onStart(rootB, undefined);

  const childA = makeCorrelatedSpan({
    name: "embeddings shared-model",
    traceId: "trace-a",
    spanId: "child-a",
    parentSpanId: "reused-root",
    attributes: { "gen_ai.operation.name": "embeddings" },
  });
  translator.onStart(childA, undefined);

  assert.equal(rootA.attributes["respan.internal.drop_span"], true);
  assert.equal(rootB.attributes["respan.internal.drop_span"], undefined);
  assert.equal(childA.attributes["respan.internal.export_parent_span_id"], "");
});

test("ended and disposed embedding candidates cannot capture later spans", () => {
  const translator = new VercelAITranslator();
  const ended = makeCorrelatedSpan({
    name: "embeddings cleanup-model",
    traceId: "trace-ended",
    spanId: "candidate",
    attributes: { "gen_ai.operation.name": "embeddings" },
  });
  translator.onStart(ended, undefined);
  translator.onEnd(ended);
  const lateAfterEnd = makeCorrelatedSpan({
    name: ended.name,
    traceId: "trace-ended",
    spanId: "late-after-end",
    parentSpanId: "candidate",
    attributes: { "gen_ai.operation.name": "embeddings" },
  });
  translator.onStart(lateAfterEnd, undefined);
  assert.equal(ended.attributes["respan.internal.drop_span"], undefined);
  assert.equal(
    lateAfterEnd.attributes["respan.internal.export_parent_span_id"],
    undefined,
  );

  const disposed = makeCorrelatedSpan({
    name: "embeddings cleanup-model",
    traceId: "trace-disposed",
    spanId: "candidate",
    attributes: { "gen_ai.operation.name": "embeddings" },
  });
  translator.onStart(disposed, undefined);
  translator.dispose();
  translator.dispose();
  const lateAfterDispose = makeCorrelatedSpan({
    name: disposed.name,
    traceId: "trace-disposed",
    spanId: "late-after-dispose",
    parentSpanId: "candidate",
    attributes: { "gen_ai.operation.name": "embeddings" },
  });
  translator.onStart(lateAfterDispose, undefined);
  assert.equal(disposed.attributes["respan.internal.drop_span"], undefined);
  assert.equal(
    lateAfterDispose.attributes["respan.internal.export_parent_span_id"],
    undefined,
  );
});

test("AI SDK 7 separate instructions and mixed media survive prompt normalization", () => {
  const file = { type: "blob", modality: "image", mime_type: "image/png", content: "aGVsbG8=" };
  const attrs = runTranslator("chat fixture", {
    "gen_ai.operation.name": "chat",
    "gen_ai.system_instructions": JSON.stringify([{ type: "text", content: "Be concise." }]),
    "gen_ai.input.messages": JSON.stringify([{ role: "user", parts: [{ type: "text", content: "Describe it" }, file] }]),
    "gen_ai.output.messages": JSON.stringify([{ role: "assistant", parts: [{ type: "reasoning", content: "fixture reasoning" }, { type: "text", content: "A picture" }, file] }]),
  });
  const input = JSON.parse(attrs["traceloop.entity.input"]);
  assert.deepEqual(input[0], { role: "system", content: "Be concise." });
  assert.deepEqual(input[1].content, [{ type: "text", text: "Describe it" }, file]);
  const output = JSON.parse(attrs["traceloop.entity.output"]);
  assert.deepEqual(output.content, [{ type: "reasoning", content: "fixture reasoning" }, { type: "text", text: "A picture" }, file]);
  assert.equal(attrs["gen_ai.system_instructions"], undefined);
});

test("AI SDK 7 privacy-disabled content remains absent", () => {
  const attrs = runTranslator("chat fixture", { "gen_ai.operation.name": "chat" });
  assert.equal(attrs["traceloop.entity.input"], undefined);
  assert.equal(attrs["traceloop.entity.output"], undefined);
  assert.equal(attrs["gen_ai.prompt.0.content"], undefined);
});

test("AI SDK 7 reranking maps recorded documents and ranked indices before stripping", () => {
  const attrs = runTranslator("rerank fixture", {
    "gen_ai.operation.name": "rerank",
    "ai.documents": ['"first"', '"second"'],
    "ai.ranking": ['{"index":1,"relevanceScore":0.9}'],
  });
  assert.equal(attrs["respan.entity.log_type"], "task");
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.input"]), { documents: ["first", "second"] });
  assert.deepEqual(JSON.parse(attrs["traceloop.entity.output"]), [{ index: 1, relevanceScore: 0.9 }]);
  assertNoRawAIAttrs(attrs);
});

test("AI SDK 7 chat-named streaming spans preserve first chunk and total duration", () => {
  const attrs = runTranslator("chat fixture", {
    "gen_ai.operation.name": "chat",
    "gen_ai.client.operation.time_to_first_chunk": 0.125,
    "gen_ai.client.operation.duration": 1.25,
  });
  assert.equal(attrs["llm.is_streaming"], true);
  assert.deepEqual(JSON.parse(attrs["respan.metadata"]), { time_to_first_token: "0.125", generation_time: "1.25" });
  assert.equal(attrs["gen_ai.response.time_to_first_chunk"], 0.125);
});

test("legacy msToFirstChunk becomes gen_ai.response.time_to_first_chunk in seconds", () => {
  const attrs = runTranslator("ai.streamText.doStream", {
    ...baseLLMSpan,
    "ai.response.msToFirstChunk": 250,
    "ai.response.msToFinish": 900,
  });
  assert.equal(attrs["gen_ai.response.time_to_first_chunk"], 0.25);
  assert.equal(JSON.parse(attrs["respan.metadata"]).time_to_first_token, "0.25");
});

test("legacy streaming latency uses first chunk, never finish duration, as TTFT", () => {
  const attrs = runTranslator("ai.streamText.doStream", {
    ...baseLLMSpan,
    "ai.response.msToFirstChunk": 0,
    "ai.response.msToFinish": 900,
  });
  assert.deepEqual(JSON.parse(attrs["respan.metadata"]), { time_to_first_token: "0", generation_time: "0.9" });
  assert.equal(attrs["gen_ai.response.time_to_first_chunk"], undefined);
});

test("evaluation translates state, questions, and answers as task content", () => {
  const attrs = runTranslator("evaluate fixture", {
    "gen_ai.operation.name": "evaluate",
    "ai.evaluation.state": '"4 is even"',
    "ai.evaluation.questions": '{"correct":{"type":"boolean","instructions":"Is it true?"}}',
    "ai.evaluation.answers": '{"correct":{"type":"boolean","probability":0.95}}',
  });
  assert.equal(attrs["respan.entity.log_type"], "task");
  assert.equal(JSON.parse(attrs["traceloop.entity.input"]).state, "4 is even");
  assert.equal(JSON.parse(attrs["traceloop.entity.output"]).correct.probability, 0.95);
  assertNoRawAIAttrs(attrs);
});

for (const operation of ["ai.harness", "ai.workflowAgent.stream"]) {
  test(`${operation} roots preserve agent content without model usage`, () => {
    const attrs = runTranslator(`${operation} fixture`, {
      "gen_ai.operation.name": operation,
      "gen_ai.input.messages": JSON.stringify([{ role: "user", parts: [{ type: "text", content: "input" }] }]),
      "gen_ai.output.messages": JSON.stringify([{ role: "assistant", parts: [{ type: "text", content: "output" }] }]),
      "gen_ai.request.model": "fixture",
    });
    assert.equal(attrs["respan.entity.log_type"], "agent");
    assert.equal(JSON.parse(attrs["traceloop.entity.output"]).content, "output");
    assertNoLLMSpecificAttrs(attrs);
  });
}

test("global content opt-out strips raw and already canonical content", () => {
  const previous = process.env.RESPAN_TRACE_CONTENT;
  try {
    process.env.RESPAN_TRACE_CONTENT = "false";
    const attrs = runTranslator("chat fixture", {
      ...baseLLMSpan,
      "gen_ai.operation.name": "chat",
      "traceloop.entity.input": "PRIVATE",
      "gen_ai.system_instructions": "PRIVATE",
      "gen_ai.input.messages": JSON.stringify([{ role: "user", parts: [{ type: "text", content: "PRIVATE" }] }]),
      "gen_ai.output.messages": JSON.stringify([{ role: "assistant", parts: [{ type: "text", content: "PRIVATE" }] }]),
      "llm.request.functions": "PRIVATE",
    });
    assert.equal(attrs["traceloop.entity.input"], undefined);
    assert.equal(attrs["traceloop.entity.output"], undefined);
    assert.ok(!JSON.stringify(attrs).includes("PRIVATE"));
  } finally {
    if (previous === undefined) delete process.env.RESPAN_TRACE_CONTENT;
    else process.env.RESPAN_TRACE_CONTENT = previous;
  }
});

test("a gateway-linked model call carries the link, not usage, cost or content", () => {
  // The gateway already logged this call (x-respan-log-id); the span is a link
  // only, or the call is counted twice.
  for (const [name, attributes] of [
    ["ai.generateText.doGenerate", { ...baseLLMSpan, "gen_ai.usage.cost": 0.002 }],
    ["chat gpt-4o-mini", {
      "gen_ai.operation.name": "chat",
      "gen_ai.provider.name": "openai",
      "gen_ai.request.model": "gpt-4o-mini",
      "gen_ai.input.messages": JSON.stringify([{ role: "user", parts: [{ type: "text", content: "hi" }] }]),
      "gen_ai.output.messages": JSON.stringify([{ role: "assistant", parts: [{ type: "text", content: "hello" }] }]),
      "gen_ai.usage.input_tokens": 12,
      "gen_ai.usage.output_tokens": 4,
      "gen_ai.usage.cost": 0.002,
      "gen_ai.client.operation.duration": 1.25,
    }],
  ]) {
    const attrs = runTranslator(name, { ...attributes, "respan.gateway.log_id": "gw-log-1" });
    assert.equal(attrs["respan.gateway.log_id"], "gw-log-1", name);
    assert.equal(attrs["gen_ai.request.model"], "gpt-4o-mini", name);
    const leaked = Object.keys(attrs).filter((key) =>
      /^(gen_ai\.usage\.|llm\.usage\.|ai\.usage\.|gen_ai\.prompt\.|gen_ai\.completion\.)/.test(key) ||
      ["traceloop.entity.input", "traceloop.entity.output", "gen_ai.input.messages", "gen_ai.output.messages"].includes(key));
    assert.deepEqual(leaked, [], name);
    const metadata = JSON.parse(attrs["respan.metadata"] ?? "{}");
    assert.equal(metadata.cost, undefined, name);
  }
});

test("a model call without a gateway link keeps its usage", () => {
  const attrs = runTranslator("ai.generateText.doGenerate", baseLLMSpan);
  assert.equal(attrs["respan.gateway.log_id"], undefined);
  assert.equal(attrs["gen_ai.usage.input_tokens"], 5);
});

test("trace-content opt-outs cover RESPAN/TRACELOOP env variants and parentContext allow-content false", async () => {
  const { ROOT_CONTEXT } = await import("@opentelemetry/api");
  const { CONTEXT_KEY_ALLOW_TRACE_CONTENT } = await import("@traceloop/ai-semantic-conventions");

  const makePayload = () => ({
    ...baseLLMSpan,
    "gen_ai.operation.name": "chat",
    "traceloop.entity.input": "PRIVATE",
    "gen_ai.system_instructions": "PRIVATE",
    "gen_ai.input.messages": JSON.stringify([{ role: "user", parts: [{ type: "text", content: "PRIVATE" }] }]),
    "gen_ai.output.messages": JSON.stringify([{ role: "assistant", parts: [{ type: "text", content: "PRIVATE" }] }]),
    "llm.request.functions": "PRIVATE",
  });

  const assertStripped = (attrs) => {
    assert.equal(attrs["traceloop.entity.input"], undefined);
    assert.equal(attrs["traceloop.entity.output"], undefined);
    assert.equal(attrs["gen_ai.prompt.0.content"], undefined);
    assert.equal(attrs["gen_ai.completion.0.content"], undefined);
    assert.equal(attrs["llm.request.functions"], undefined);
    assert.equal(attrs["gen_ai.request.model"], "gpt-4o-mini");
    assert.equal(attrs["gen_ai.usage.input_tokens"], 5);
    assert.ok(!JSON.stringify(attrs).includes("PRIVATE"));
  };

  // parentContext opt-out at onStart survives end outside that context
  const span = {
    name: "chat fixture",
    instrumentationScope: { name: "ai" },
    attributes: makePayload(),
    spanContext: () => ({ traceId: "trace-ctx-optout", spanId: "span-ctx-optout", traceFlags: 1 }),
    setAttribute(key, value) {
      this.attributes[key] = value;
    },
  };
  const translator = new VercelAITranslator();
  const optedOutContext = ROOT_CONTEXT.setValue(CONTEXT_KEY_ALLOW_TRACE_CONTENT, false);
  translator.onStart(span, optedOutContext);
  translator.onEnd(span);
  assertStripped(span.attributes);

  for (const envKey of ["RESPAN_TRACE_CONTENT", "TRACELOOP_TRACE_CONTENT"]) {
    const previous = process.env[envKey];
    try {
      for (const value of ["false", "0", "no", "off", "FALSE"]) {
        process.env[envKey] = value;
        assertStripped(runTranslator("chat fixture", makePayload()));
      }
    } finally {
      if (previous === undefined) delete process.env[envKey];
      else process.env[envKey] = previous;
    }
  }
});
