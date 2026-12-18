import assert from 'node:assert/strict';
import test from 'node:test';

import {
  createEvaluator,
  deleteEvaluator,
  getEvaluator,
  listEvaluators,
  runEvaluator,
  updateEvaluator,
} from '../dist/lib/evaluators-api.js';
import { extractPagination } from '../dist/lib/pagination.js';

const API = { authHeader: 'Bearer test-key', baseUrl: 'https://api.example.com/api' };

/** Replace fetch with a queue of canned answers; record each request. */
function mockFetch(t, answers) {
  const calls = [];
  const queue = [...answers];
  t.mock.method(globalThis, 'fetch', async (url, init = {}) => {
    calls.push({ url: String(url), method: init.method, headers: init.headers, body: init.body });
    const { status = 200, body = {}, etag } = queue.shift();
    const headers = etag ? { ETag: etag } : {};
    return new Response(status === 204 ? null : JSON.stringify(body), { status, headers });
  });
  return calls;
}

test('list names every evaluator kind and uses page mode on the API origin', async (t) => {
  const calls = mockFetch(t, [{ body: { data: [{ id: 'a' }], page: 2, page_count: 3, total: 5 } }]);
  const page = await listEvaluators(API, { page: 2, limit: 2 });
  assert.deepEqual(page.data, [{ id: 'a' }]);
  const url = new URL(calls[0].url);
  assert.equal(url.origin + url.pathname, 'https://api.example.com/v2/evaluators');
  assert.equal(url.searchParams.get('kind'), 'llm,code,human,function');
  assert.equal(url.searchParams.get('page'), '2');
  assert.equal(url.searchParams.get('limit'), '2');
  assert.equal(calls[0].headers.Authorization, 'Bearer test-key');
});

test('get, create, run and delete hit the v2 paths', async (t) => {
  const calls = mockFetch(t, [
    { body: { id: 'e1' } },
    { status: 201, body: { id: 'e2' } },
    { body: { is_passed: true } },
    { status: 204 },
  ]);
  assert.deepEqual(await getEvaluator(API, 'e1'), { id: 'e1' });
  assert.deepEqual(await createEvaluator(API, { kind: 'llm', name: 'n' }), { id: 'e2' });
  assert.deepEqual(await runEvaluator(API, 'e2', { inputs: { output: 'x' } }), { is_passed: true });
  await deleteEvaluator(API, 'e2');
  assert.deepEqual(
    calls.map((c) => `${c.method} ${new URL(c.url).pathname}`),
    ['GET /v2/evaluators/e1', 'POST /v2/evaluators', 'POST /v2/evaluators/e2:run', 'DELETE /v2/evaluators/e2'],
  );
  assert.deepEqual(JSON.parse(calls[1].body), { kind: 'llm', name: 'n' });
  assert.equal(calls[1].headers['Content-Type'], 'application/json');
});

test('update reads the ETag and sends it as If-Match', async (t) => {
  const calls = mockFetch(t, [
    { body: { id: 'e1' }, etag: '"v7"' },
    { body: { id: 'e1', name: 'new' } },
  ]);
  assert.deepEqual(await updateEvaluator(API, 'e1', { name: 'new' }), { id: 'e1', name: 'new' });
  assert.equal(calls[1].method, 'PATCH');
  assert.equal(calls[1].headers['If-Match'], '"v7"');
  assert.deepEqual(JSON.parse(calls[1].body), { name: 'new' });
});

test('a problem+json answer becomes one readable error', async (t) => {
  mockFetch(t, [{
    status: 400,
    body: { title: 'Bad Request', detail: 'Invalid input.', errors: [{ field: 'kind', message: 'Unknown kind.' }] },
  }]);
  await assert.rejects(
    createEvaluator(API, { kind: 'nope' }),
    { message: 'POST /v2/evaluators 400: Invalid input.\n  kind: Unknown kind.' },
  );
});

test('pagination reads v2 page mode', () => {
  assert.deepEqual(extractPagination({ data: [], page: 1, page_count: 3, total: 5 }, 1), {
    page: 1, totalPages: 3, totalCount: 5, hasNext: true, hasPrevious: false,
  });
  assert.equal(extractPagination({ data: [], page: 3, page_count: 3, total: 5 }, 3).hasNext, false);
});
