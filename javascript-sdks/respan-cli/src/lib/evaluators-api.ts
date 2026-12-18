/**
 * `/v2/evaluators` calls for the CLI.
 *
 * The v1 `/api/evaluators/` routes are being retired. The pinned
 * `@respan/respan-api` 0.1.16 only knows those v1 routes, and later client
 * releases dropped the datasets, experiments and workflows resources the CLI
 * still uses, so evaluator calls go through fetch until a client release
 * carries `/v2/evaluators`.
 */

import { validateSafeUrl } from './url-validation.js';

/** Every evaluator kind. A v2 list reads one family per request, and the
 * default family is behaviors, so evaluator lists always name their kinds. */
export const EVALUATOR_KINDS = ['llm', 'code', 'human', 'function'] as const;

const EVALUATORS_PATH = '/v2/evaluators';

export interface EvaluatorsApi {
  authHeader: string;
  baseUrl: string;
}

export type EvaluatorRecord = Record<string, unknown>;

/** Page-mode list answer: `{data, page, page_count, total}`. */
export interface EvaluatorPage {
  data: EvaluatorRecord[];
  page?: number;
  page_count?: number;
  total?: number;
}

interface RequestOptions {
  query?: URLSearchParams;
  body?: unknown;
  ifMatch?: string;
}

interface V2Response {
  body: unknown;
  etag: string | null;
}

function apiOrigin(baseUrl: string): string {
  return validateSafeUrl(baseUrl, 'Base URL').toString().replace(/\/+$/, '').replace(/\/api$/, '');
}

function parseBody(text: string): unknown {
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

/** One line from a problem+json answer: its detail plus each field error. */
function problemMessage(status: number, body: unknown): string {
  if (!body || typeof body !== 'object') return `${status}: ${String(body ?? '')}`.trim();
  const problem = body as { title?: string; detail?: string; errors?: Array<{ field?: string; message?: string }> };
  const fields = (problem.errors ?? []).map((e) => `${e.field}: ${e.message}`);
  const detail = problem.detail ?? problem.title ?? '';
  return [`${status}: ${detail}`, ...fields].join('\n  ');
}

async function request(api: EvaluatorsApi, method: string, path: string, options: RequestOptions = {}): Promise<V2Response> {
  const url = new URL(`${apiOrigin(api.baseUrl)}${EVALUATORS_PATH}${path}`);
  if (options.query) url.search = options.query.toString();
  const headers: Record<string, string> = { Authorization: api.authHeader };
  if (options.body !== undefined) headers['Content-Type'] = 'application/json';
  if (options.ifMatch) headers['If-Match'] = options.ifMatch;
  const response = await fetch(url, {
    method,
    headers,
    ...(options.body !== undefined ? { body: JSON.stringify(options.body) } : {}),
  });
  const body = parseBody(await response.text());
  if (!response.ok) throw new Error(`${method} ${EVALUATORS_PATH}${path} ${problemMessage(response.status, body)}`);
  return { body, etag: response.headers.get('etag') };
}

function itemPath(id: string): string {
  return `/${encodeURIComponent(id)}`;
}

export async function listEvaluators(
  api: EvaluatorsApi,
  params: { page: number; limit: number },
): Promise<EvaluatorPage> {
  const query = new URLSearchParams({
    kind: EVALUATOR_KINDS.join(','),
    page: String(params.page),
    limit: String(params.limit),
  });
  return (await request(api, 'GET', '', { query })).body as EvaluatorPage;
}

export async function getEvaluator(api: EvaluatorsApi, id: string): Promise<EvaluatorRecord> {
  return (await request(api, 'GET', itemPath(id))).body as EvaluatorRecord;
}

export async function createEvaluator(api: EvaluatorsApi, body: EvaluatorRecord): Promise<EvaluatorRecord> {
  return (await request(api, 'POST', '', { body })).body as EvaluatorRecord;
}

/** Edit the draft. v2 requires If-Match, so read the current ETag first. */
export async function updateEvaluator(api: EvaluatorsApi, id: string, changes: EvaluatorRecord): Promise<EvaluatorRecord> {
  const { etag } = await request(api, 'GET', itemPath(id));
  if (!etag) throw new Error(`GET ${EVALUATORS_PATH}${itemPath(id)} returned no ETag.`);
  return (await request(api, 'PATCH', itemPath(id), { body: changes, ifMatch: etag })).body as EvaluatorRecord;
}

export async function deleteEvaluator(api: EvaluatorsApi, id: string): Promise<void> {
  await request(api, 'DELETE', itemPath(id));
}

/** Run a saved evaluator on one set of inputs; nothing is stored. */
export async function runEvaluator(api: EvaluatorsApi, id: string, body: EvaluatorRecord): Promise<EvaluatorRecord> {
  return (await request(api, 'POST', `${itemPath(id)}:run`, { body })).body as EvaluatorRecord;
}
