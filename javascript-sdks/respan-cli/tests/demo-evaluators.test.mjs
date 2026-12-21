import assert from 'node:assert/strict';
import test from 'node:test';

import { DEMO_EVALUATORS } from '../dist/lib/demo/evaluator-fixtures.js';
import { evaluatorsSeeder } from '../dist/lib/demo/seed-evaluators.js';

test('demo graders are created on /v2/evaluators with kind and no llm_config on non-llm kinds', async (t) => {
  const created = [];
  t.mock.method(globalThis, 'fetch', async (url, init = {}) => {
    const path = new URL(String(url)).pathname;
    if (path === '/v2/evaluators' && init.method === 'GET') {
      return new Response(JSON.stringify({ data: [], page: 1, page_count: 1, total: 0 }));
    }
    if (path === '/v2/evaluators' && init.method === 'POST') {
      const body = JSON.parse(init.body);
      created.push(body);
      return new Response(JSON.stringify({ id: `new-${created.length}` }), { status: 201 });
    }
    return new Response('{}'); // workflow commit
  });
  const workflows = {
    listWorkflows: async () => ({ results: [] }),
    createWorkflow: async () => ({ workflow_id: 'wf' }),
    deployWorkflow: async () => ({}),
  };
  const ctx = { client: { workflows }, authHeader: 'Bearer k', baseUrl: 'https://api.example.com' };

  const result = await evaluatorsSeeder.run(ctx);

  assert.equal(result.items.length, DEMO_EVALUATORS.length);
  assert.ok(created.length > 0);
  for (const body of created) {
    assert.equal(body.type, undefined);
    assert.ok(body.kind);
    if (body.kind !== 'llm') assert.equal(body.llm_config, undefined);
  }
});
