import assert from 'node:assert/strict';
import test from 'node:test';

import { context, trace } from '@opentelemetry/api';
import {
  BasicTracerProvider,
  SimpleSpanProcessor,
} from '@opentelemetry/sdk-trace-base';

import { RespanExporter } from '../dist/index.js';

test('does not read process.env.POSTHOG_API_KEY unless explicitly passed', async () => {
  const prevPosthog = process.env.POSTHOG_API_KEY;
  const originalFetch = globalThis.fetch;
  const sentBodies = [];
  process.env.POSTHOG_API_KEY = 'phc_ambient_env_secret';
  globalThis.fetch = async (_url, init) => {
    sentBodies.push(JSON.parse(String(init.body)));
    return new Response('{}', { status: 200, statusText: 'OK' });
  };
  try {
    const fakeSpan = {
      name: 'ai.generateText.doGenerate',
      spanContext: () => ({ traceId: 't1', spanId: 's1', traceFlags: 1 }),
      startTime: [1, 0],
      endTime: [2, 0],
      duration: [1, 0],
      status: { code: 0 },
      attributes: { 'ai.sdk': true, 'ai.model.id': 'gpt-4o-mini', 'ai.prompt': 'hi' },
    };

    const defaultExporter = new RespanExporter({ apiKey: 'sk-respan-test' });
    await new Promise((resolve, reject) => {
      defaultExporter.export([fakeSpan], (res) => (res.code === 0 ? resolve() : reject(res.error)));
    });
    assert.equal(sentBodies[0][0].posthog_integration, undefined);

    const optInExporter = new RespanExporter({
      apiKey: 'sk-respan-test',
      posthogApiKey: 'phc_explicit_key',
    });
    await new Promise((resolve, reject) => {
      optInExporter.export([fakeSpan], (res) => (res.code === 0 ? resolve() : reject(res.error)));
    });
    assert.deepEqual(sentBodies[1][0].posthog_integration, {
      posthog_api_key: 'phc_explicit_key',
      posthog_base_url: 'https://us.i.posthog.com',
    });
  } finally {
    globalThis.fetch = originalFetch;
    if (prevPosthog === undefined) {
      delete process.env.POSTHOG_API_KEY;
    } else {
      process.env.POSTHOG_API_KEY = prevPosthog;
    }
  }
});

test(
  'LIVE: sends an AI SDK span to Respan (real network)',
  {
    skip: !(
      process.env.RESPAN_RUN_LIVE_TESTS === '1' && process.env.RESPAN_API_KEY
    ),
  },
  async () => {
    const apiKey = process.env.RESPAN_API_KEY;
    const baseUrl = process.env.RESPAN_BASE_URL; // optional

    const exporter = new RespanExporter({
      apiKey,
      ...(baseUrl ? { baseUrl } : {}),
      debug: true,
    });

    const provider = new BasicTracerProvider({
      spanProcessors: [new SimpleSpanProcessor(exporter)],
    });

    const tracer = provider.getTracer('ai');

    const runId = `live-test-${Date.now()}`;
    const promptText = `Respan LIVE test (${runId})`;
    const responseText = `Respan LIVE test response (${runId})`;

    const rootSpan = tracer.startSpan('ai.generateText.doGenerate', {
      attributes: {
        'ai.sdk': true,
        'ai.prompt': promptText,
        'ai.prompt.messages': JSON.stringify([
          { role: 'user', content: promptText },
        ]),
        'ai.response.text': responseText,
        'ai.model.id': 'gpt-4o-mini',
        'gen_ai.usage.input_tokens': 5,
        'gen_ai.usage.output_tokens': 7,
        'ai.response.msToFinish': 2000,
        // Helps you find the log in the platform
        'ai.telemetry.metadata.userId':
          process.env.RESPAN_TEST_USER_ID || runId,
        'ai.telemetry.metadata.smoke_test_run_id': runId,
        'ai.telemetry.metadata.source':
          'legacy/respan-exporter-vercel/tests/respan-exporter.test.js',
      },
    });

    const childSpan = tracer.startSpan(
      'ai.toolCall',
      {
        attributes: {
          'ai.sdk': true,
          'ai.toolCall.id': `tool_${runId}`,
          'ai.toolCall.name': 'healthCheck',
          'ai.toolCall.args': JSON.stringify({ runId }),
          'ai.toolCall.result': JSON.stringify({ ok: true }),
          'ai.telemetry.metadata.userId':
            process.env.RESPAN_TEST_USER_ID || runId,
          'ai.telemetry.metadata.smoke_test_run_id': runId,
        },
      },
      trace.setSpan(context.active(), rootSpan)
    );

    childSpan.end();
    rootSpan.end();

    try {
      await provider.forceFlush();
      await provider.shutdown();
    } catch (err) {
      // Add a little context (common failure: DNS / network / 401)
      throw new Error(
        `LIVE send failed (baseUrl=${baseUrl || '(default)'}) - ${String(err)}`
      );
    }
  }
);
