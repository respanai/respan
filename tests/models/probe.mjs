import assert from "node:assert/strict";
import { Respan } from "../../javascript-sdks/respan/dist/models.js";
const c = new Respan();
for (const [endpoint, input] of [
  [
    c.chat.completions,
    { messages: [{ role: "user", content: "hello" }], max_tokens: 8 },
  ],
  [c.responses, { input: "a" }],
  [
    c.messages,
    { messages: [{ role: "user", content: "hello" }], max_tokens: 8 },
  ],
  [c.models, { contents: [{ role: "user", parts: [{ text: "hello" }] }] }],
]) {
  const body = { model: endpoint === c.models ? "gemini" : "test", ...input };
  const output =
    endpoint === c.models
      ? await endpoint.generateContent(body)
      : await endpoint.create(body);
  assert.equal(output.ok, true);
  const events =
    endpoint === c.models
      ? await endpoint.generateContentStream(body)
      : await endpoint.create({ ...body, stream: true });
  const rows = [];
  for await (const event of events) rows.push(event);
  assert.deepEqual(rows, [{ n: 1, text: "你好" }, { n: 2 }]);
}
await assert.rejects(c.responses.create({ model: "reject" }), { status: 429 });
let count = 0;
for await (const result of c.watch(process.env.VIDEO, "Here?")) count++;
assert.equal(count, 82);
