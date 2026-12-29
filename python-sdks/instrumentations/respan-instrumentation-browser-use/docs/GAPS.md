# browser-use: coverage and known limitations

Respan traces for [browser-use](https://github.com/browser-use/browser-use)
agents, with parity to
[Laminar's browser-use integration](https://laminar.sh/docs/integrations/browser-use#browser-use-observability)
as the target.

## How it works

browser-use ships `browser_use/observability.py`, whose `observe` decorators emit
spans only when the `lmnr` (Laminar) package is installed. Respan cannot use that
hook, so this package wraps the same seams from outside: `Agent.run`,
`Agent.step`, `Agent.rerun_history`, `Tools.act` and browser-use's chat-model
layer. Nothing in browser-use is forked; spans are standard OpenTelemetry.

browser-use 1.x (a rewrite on Pydantic AI, with no `observe` hooks, steps or
actions) is detected at activation (`Agent.step` no longer exists). There the
package wraps `Agent.run` for the agent span and `Agent._build`, which creates
the Pydantic AI agent: that agent is instrumented with
`respan-instrumentation-pydantic-ai` (the `v1` extra) for each run (activated
when the run starts, released when it ends) so its model-request and tool spans
nest under the run. Without the extra only the agent span is recorded and one
warning per process names the extra.

## Coverage

| | Laminar | Respan |
|---|---|---|
| Agent run, steps | yes | yes (`agent.browser_use`, `task`) |
| Every LLM call (any provider), tokens, cache tokens, cost | via provider SDK instrumentation | yes, at browser-use's own model layer |
| Each browser action | debug mode only | yes (`tool.<action>`) |
| Screenshot per step | via session recording | yes, JPEG on the step span |
| Judge verdict, errors with their message | partly | yes |
| `sensitive_data` kept out of traces | n/a | yes (placeholders, incl. URL-encoded values) |
| Session replay (rrweb) | yes | **preview** (`record_session=True`): link on every span, seeking to its moment |

## Known limitations

- **Session replay** is a preview (`record_session=True` / `RESPAN_RECORD_SESSION=1`).
  The recorder (`respan_tracing.utils.session_recording`, rrweb 2.0.0-alpha.4)
  is injected over browser-use's own CDP connection into every page and new tab,
  drained every 1.5 s, before each action and at each step end, and uploaded once
  when the run ends. What it does not do yet:
  - **One tab at a time.** rrweb replays one document, so the stream follows the
    agent's focused tab (switching at that tab's fresh snapshot); background tabs
    are recorded but not in the uploaded stream.
  - **Events in flight when a page navigates away are lost** (up to the time
    since the last drain, which runs right before every action, so in practice the
    tail of the action that navigated).
  - **Not embedded in the trace view yet**: every span links to the replay page at
    its own moment (`#t=<ms>`) and the page lists every span to jump between, but
    the platform does not show the player beside the span tree.
  - **Links are reserved before the run**: if the upload then fails, the spans'
    links point at a replay that does not exist (the local `.html` is still
    written).
  - **Canvas, video, WebGL, cross-origin iframes, closed shadow roots** do not
    replay faithfully (rrweb limits; canvas recording is off). Pages that block
    script injection (`chrome://`, the PDF viewer) record nothing.
  - **Size cap:** collection stops at 20 MB raw per run (the upload limit is 25 MB
    gzipped) and the replay ends there.
  - **Masking:** every input value is masked in the page; `sensitive_data` values
    are masked in page text in the page and scrubbed from the whole payload
    (attributes, URLs, CSS) before upload. Other on-page PII (names, emails shown
    as text) is recorded as displayed.
  - Images, fonts and cross-origin stylesheets rrweb cannot read are loaded from
    the original site at playback time, so they can change or go missing later.
- **Google GenAI / Mistral double logging:** if Respan's Google GenAI or Mistral
  instrumentation is also active, a `ChatGoogle` / Mistral call can be logged
  twice. OpenAI and Anthropic instrumentations are suppressed correctly.
- **`browser_use.beta` agents** get LLM and action spans but no agent/step spans.
- **The judge** (`use_judge=True`, browser-use's default) adds one LLM call per
  run, and it uses the primary model: it does not fall back to `fallback_llm`.
  Pass `judge_llm=` if your primary model can fail.
- **Step names:** every step shows as `task`; the step number is in metadata
  (`browser_use.step.number`).
- **Screenshot links** appear on the log detail view, not in list views.
- **Version range:** `browser-use >=0.13,<2`: 0.13 through the seams above, 1.x
  through `Agent.run` / `Agent._build` and Pydantic AI. Tested on 0.13.4 and 1.0.12.
  The `v1` extra is optional because full `pydantic-ai` cannot be installed next
  to browser-use 0.13's pins (0.13.4 pins `anthropic==0.76.0`; pydantic-ai's
  anthropic extra needs `anthropic>=1.9`).

### browser-use 1.x

- **No session replay.** `record_session` (or `RESPAN_RECORD_SESSION`) is ignored
  on 1.x with a debug log; runs are traced without a replay. The 0.13 recorder
  hooks browser-use's CDP session manager, which 1.x replaced with
  browser-harness.
- **Judge and compaction requests are not spans.** The judge
  (`judge=True`, the default) and context compaction call the model outside the
  Pydantic AI agent run (a separate judge agent and direct model requests). Their
  tokens and cost are included in the agent span's `usage` and `cost_usd`;
  `judge_verdict` (and `judgement` with content on) is on the agent span. With a
  global `PydanticAIInstrumentor()` (or `Agent.instrument_all()`) already active,
  the judge's separate agent is traced by it, with that global content setting,
  not this instrumentor's `capture_content`.
- **No per-cell browser state.** 1.x has no step history: page URL, title and
  screenshots are not attributes; screenshots a cell returns to the model appear
  on that `tool` span's output and the next `chat` span's prompt
  (`capture_screenshots=False` drops them).
- **An extra `agent` span:** the Pydantic AI agent run shows as its own `agent`
  span under `agent.browser_use`.
- **Provider SDK suppression covers the whole run** (with the `v1` extra only).
  OpenTelemetry's language-model suppression key (and Respan's OpenAI switch) is
  set for the run, so an LLM call a custom tool makes with a provider SDK during
  the run is not logged by that SDK's instrumentation. Without the extra nothing
  is suppressed.
- **Grouping and masking of other spans** apply to spans started in the run's
  context: two span processors are registered on the tracer provider while a run
  is active. A span another library starts in a separate thread without
  propagating the OpenTelemetry context is not grouped or masked.

## Verification

- `tests/test_baseline.py` is the 0.13 wire contract. It runs a real headless Chrome
  agent through `Respan(...)` and asserts, on every exported span: flat
  `respan.metadata.<key>`, `customer_identifier`, thread / session / trace group
  defaulting to the Agent's session id (customer values win), follow-up runs in
  the same thread, parallel agents in separate traces, content off keeps ids and
  drops content, `sensitive_data` never exported, replays in one trace.
  Session replay: a recorded run uploads a full snapshot plus incremental events,
  typed values and `sensitive_data` never in the payload, the reserved link lands
  on every span with its own `#t` offset (children never before their parent) and
  a marker per span is uploaded, a backend without reserve still links the root
  span, the stream follows a new tab, an upload failure leaves the run
  intact (and a local player), and content off records nothing.
- `tests/test_browser_use_1x.py` runs real browser-use 1.x Agents on a local
  Chromium with a scripted Pydantic AI `FunctionModel`: the agent span (input,
  status, usage, final result), nested `chat` and `python` cell `tool` spans,
  content off, follow-up runs grouped (Pydantic AI spans included) and the
  Pydantic AI agent released after each run, `sensitive_data` masked in Pydantic
  AI spans, `status='error'` results and raised exceptions marked as errors, the
  missing `v1` extra (one warning, no suppression, import cached), deactivation
  restoring browser-use's methods, and every span exported through `Respan(...)`
  with caller metadata.
- **Which suite runs.** The two lines share no API, so `tests/conftest.py`
  collects only the installed line's files. CI runs only the 1.x suite: its
  Package tests step resolves the newest allowed browser-use (1.x), and
  `tests/requirements.txt` adds the `v1` extra's package from this checkout.
  CI does not run the 0.13 suite; run it manually with the same step,
  `PIP_CONSTRAINT` pinning browser-use 0.13.4 and without `tests/requirements.txt`
  (the extra does not install next to 0.13), from the package directory:

  ```bash
  echo "browser-use==0.13.4" > /tmp/c013.txt
  rm tests/requirements.txt   # in a scratch copy of the checkout
  PIP_CONSTRAINT=/tmp/c013.txt GITHUB_WORKSPACE=<repo root> \
    PACKAGE_PATH=python-sdks/instrumentations/respan-instrumentation-browser-use \
    bash <the Package tests step script from .github/workflows/ci.yml>
  ```

  Both suites need Chrome or Chromium on `PATH` for the browser tests.
- `examples/browser-use/run_all.py` runs 27 scenarios mirroring browser-use's own
  examples against a live Respan environment and checks every trace it reads
  back: exported vs stored span count, one root, a tool span per executed action,
  an LLM span per step, step totals vs browser-use's own count, a judge verdict on
  finished runs, ids on every span, no secrets. 27/27 pass on the published 0.1.2.
