# AGENTS.md — Building Pipecat Apps

> Guidance for AI coding agents building **applications** with Pipecat.
> This is **not** about contributing to the Pipecat framework itself — for that, see the framework's own AGENTS.md.
>
> Audience: any coding agent (Claude Code, Codex, …).

---

## 0. Golden rules (non-negotiable)

1. **Scaffold first. Never hand-write boilerplate.** Start every new app from the Pipecat CLI scaffold (§1) — it generates a *runnable* bot (services + pipeline already wired), not a bare skeleton. Modify what it generates; don't rebuild it or invent your own structure.
2. **Don't guess — learn, then verify.** Pipecat moves fast and your priors are stale. When a capability is unfamiliar, **learn how it works first** (§3 `search_docs`) instead of jumping into code; then confirm every class, import, and param against a **live source** (§3) as you write. Confidently-wrong old APIs are the #1 failure mode.
3. **Make it verifiable before you make it fancy.** Pipecat ships a behavioral **eval harness** (§6): every scaffold includes it, so check every change by running scenarios headless — no live voice call. Stand up that loop before adding features.
4. **Ask for credentials; don't invent them.** Model names, voice IDs, and API keys are provider-specific and change often. If you don't have one, stop and ask — list exactly which keys are needed.

---

## 1. Start by scaffolding

Always begin from the deterministic CLI scaffold. It gives you a known-good structure, correct dependencies, a runnable entry point, and the deploy path for free.

```bash
# The CLI ships *with* pipecat-ai, behind the optional `cli` extra. Install it as a global tool:
uv tool install "pipecat-ai[cli]"   # provides the `pipecat` (alias `pc`) command

# Deploying to Pipecat Cloud (§7)? Install its plugin in the same command instead:
uv tool install "pipecat-ai[cli]" --with pipecatcloud
```

> ⚠️ **Agents: scaffold non-interactively** — bare `pipecat init` (no scaffold flags) opens an interactive wizard that **hangs an automated run**. Pass your choices as flags (or `--config`):

```bash
# Headless: any scaffold flag (--bot-type, a service, or --config) switches off the wizard.
# Run it in the project directory you're already in; `.` scaffolds in place, name from the dir.
# The service values below are EXAMPLES — map the user's actual choices, don't copy these.
pipecat init . \
  --transport smallwebrtc --mode cascade \
  --stt deepgram_stt --llm openai_llm --tts cartesia_tts
#   • Don't hand-write flags from memory — discover them:
#       pipecat init --help          # available flags
#       pipecat init --list-options  # valid service/transport VALUES
#   • --dry-run prints the resolved config as JSON; --config project.json drives it from a file.
#   • --transport is repeatable — pass each transport the bot serves in production; SmallWebRTC for local testing is always in the dev group (§2).
#   • --bot-type is inferred from --transport (telephony if any telephony transport, else web) — omit it.
```

**Choose *with* the user, not for them.** Map their requirements to the real options and confirm transport / services / mode / deployment (§7) before scaffolding — don't silently pick or guess. Mode affects testing speed — **cascade (STT→LLM→TTS)** gets the fast text-mode eval loop (§6); **realtime (speech-to-speech)** is tested in audio mode — but both run headless, so pick the mode the use case needs.

**Deploying to Pipecat Cloud (§7)? Raise the steps only the user can do now**, alongside the choices above, so they can do them while you build. Each one stops a deploy if it's missing:

1. **A Pipecat Cloud account**, created in the browser at https://pipecat.daily.co/sign-up. You can't create one for them.
2. **A payment method or a trial code** on their organization. Without one, the first deploy fails.
3. **`pipecat cloud auth login`**, a one-time browser login.

The service API keys are the fourth (golden rule 4).

Ask them too whether to **keep an agent warm** (`--min-agents 1`). A warm agent starts sessions at once, and Pipecat Cloud bills it while idle. The default, 0, bills nothing while idle. Don't choose for them: it's a billing decision.

**No Context Hub tools in this session?** (Check your tool list — §3 rung 1.) The §3 rung-2 shell commands are equivalent and need no restart, so nothing is blocked *once the index exists*. On a cold start it doesn't: every hub command, MCP and CLI alike, exits 2 until `refresh` has run. Confirm with `pipecat context-hub status` before relying on either.

`pipecat init` registers the hub's MCP server when it writes the agent guides, but not on this scaffold path — and MCP servers are read only at session start either way. Register it so later sessions have it:

```bash
pipecat context-hub install --no-refresh   # instant and idempotent; skips the index build
```

Registration alone leaves the hub **unusable**: every tool errors until the index exists. Registration is free, so just do it. The index is the real decision, so ask, and ask **early** (alongside the transport/service questions above) because a yes runs for several minutes in the background while you scaffold and sync:

> "The Context Hub gives me current Pipecat docs and API signatures instead of my training data. Building its index takes 5 to 10 minutes and about 750 MB plus model downloads. Want it? Without it I'll read the installed package source instead (§3 rung 3)."

Then *offer* the restart rather than pressing for it: it loads the tools directly, but costs the user their session, and the CLI is equivalent. Worth raising at the start of a task, not in the middle of one.

The scaffold pins a Pipecat version (treat it as the world you're building in — §3) and produces:

```
mybot/
├── server/
│   ├── bot.py            # entry point: an async `bot(runner_args)` function + `main()`
│   ├── evals/            # starter eval scenarios (§6)
│   ├── pyproject.toml
│   ├── .env.example      # required env vars
│   ├── Dockerfile        # if cloud enabled
│   └── pcc-deploy.toml   # deploy config, if cloud enabled
├── client/               # web client, if generated
└── README.md
```

**`bot.py` is a runnable bot, not a blank skeleton.** For the services you chose, the scaffold emits the **constructed service objects** (keys read from env), the `create_transport()` call, the canonical pipeline + context aggregators, the runner wiring, and an on-connect handler that speaks the first turn. **Modify it in place** — system prompt, function-calling tools (§4 shows the pattern), business logic, the greeting — do **not** re-declare the service constructors, rebuild the pipeline, or write your own connect handler. Nearly every provider is a scaffold value; hand-wire a service only if `--list-options` genuinely doesn't list it.

Every bot exposes an async `bot(runner_args)` entry point that the dev runner discovers and executes per session. Keep that contract.

> If the user already has an app, do **not** re-scaffold — read their existing structure and follow it.

---

## 2. Choosing transport & services

Transport and services are scaffold inputs (the `--transport` / `--stt` / `--llm` / `--tts` flags) — map the use case to them before you scaffold, and confirm exact class names and params via §3.

**Transport — by where the bot runs:**
- **Web / mobile voice** — `DailyTransport` or `SmallWebRTCTransport`.
- **Telephony** — a WebSocket transport (`FastAPIWebsocketTransport`) + the provider's serializer (Twilio, Telnyx, …), `DailyTransport` for Daily PSTN, or `SIPTransport` for SIP calls.

**Scaffold every transport you need at once** — repeat `--transport` (e.g. `--transport twilio --transport daily`); the scaffold adds each one's dependencies. One `create_transport(runner_args)` call builds whichever transport the session arrives on; `-t <name>` picks one per run. `--bot-type` is inferred from your transports (telephony if any telephony transport, else web), so you can omit it. Name only the transports the bot uses in production. Every scaffold can also be tested locally with:
- **`SmallWebRTCTransport` + Pipecat Prebuilt** — always in the project's `dev` dependency group, for a built-in browser test UI at `http://localhost:7860/client`, so you can talk to the bot with no telephony/PSTN setup — how you dev/test a **telephony** bot locally.
- **the `eval` transport (§6)** — drive it headless with scripted scenarios to confirm behavior, tune prompts, and catch regressions.

**Services** — STT, TTS, LLM are independent choices. Confirm the exact service class, model name, and params via §3; do not assume. Services configure via the current `settings=` argument.

When the user describes a use case, find the closest example via `search_examples` (§3) and start there.

---

## 3. Find current truth (anti-staleness)

You have live sources for current truth — never substitute your memory. Use the **highest rung of this ladder that works right now** — every rung is something you can do yourself, so never fall back to guessing:

1. **The `pipecat-context-hub` MCP** (check your tool list) — the warm path; returns *primary source*. Two intents:
   - **Learn the concept** (before building something unfamiliar): `search_docs` — how a capability works (the Learn guides) and how to use an optional feature (the Fundamentals guides — recording, transcripts, metrics, idle detection, muting, IVR, voicemail, …); `get_doc` — read a page in full. `search_examples` / `get_example` — a working implementation to start from. When asked for a feature, search it rather than guess.
   - **Verify a specific API** (as you write): `check_deprecation` — **run on any symbol you're unsure about** (the stale-training antidote, e.g. `PipelineTask`→`PipelineWorker`); `search_api` / `get_code_snippet` — exact current signatures and usage. Examples can lag the framework — `check_deprecation` any symbol you copy from one.

   The index is **local** — check `get_hub_status` for `last_refresh_at`, and refresh (`pipecat context-hub refresh`, or `uvx pipecat-ai-context-hub@latest refresh`) when it's stale or after a Pipecat version bump. Refresh pins the index to pipecat **main** by default; pass `--framework-version latest` so it matches the release your project runs.
2. **No MCP? Query the same index from your shell** — same handlers, same JSON. The Context Hub ships with `pipecat-ai[cli]`, so wherever `pipecat` is on PATH these work; `pipecat context-hub --help` lists them. Where it isn't, the `uvx` form below needs no install at all.
   ```bash
   pipecat context-hub search-docs "turn detection"                      # learn a concept
   pipecat context-hub check-deprecation PipelineTask                    # the reflex check; <1s
   pipecat context-hub search-api "EvalTransportParams"
   pipecat context-hub search-examples "twilio bot" --domain backend
   pipecat context-hub status                                            # index health / freshness

   uvx pipecat-ai-context-hub search-docs "turn detection"       # same, without the CLI
   ```
   Stdout is the tool's JSON. **Exit 2 means the local index isn't built yet** — tell the user, since building it takes 5 to 10 minutes and about 750 MB (plus model downloads on first run) and is their call: `pipecat context-hub refresh` (or `uvx pipecat-ai-context-hub@latest refresh`). Then re-run the query.

   **Mention how the MCP tools get enabled**, without pressing for it: `pipecat context-hub install --no-refresh` registers the server, and restarting loads it. MCP servers are read only at session start, never mid-session — so keep using these shell commands for the current one. They are equivalent, so a restart is a convenience, not a fix.
3. **Installed package source** — the pinned version is on disk; the code cannot be stale. Read it when the index is ambiguous:
   ```bash
   python -c "import pipecat, os; print(os.path.dirname(pipecat.__file__))"
   ```
4. **`llms.txt`** — machine-readable docs index at `https://docs.pipecat.ai/llms.txt` (full content: `llms-full.txt`). The last resort when nothing local works.

(Naming: the *package* is `pipecat-ai-context-hub`; the standalone command and MCP server are `pipecat-context-hub`; mounted in the CLI it is `pipecat context-hub`. All resolve to the same tool.)

For browsing examples directly, the **`pipecat-examples` repo** groups demos by category in its README (telephony, vision, etc.); `scripts/demos.json` lists each example's run command.

**Rule of thumb:** if you're about to type a Pipecat class name, import path, or service parameter from memory — stop and run `check_deprecation` / `search_api` first (MCP, or the rung-2 CLI).

---

## 4. Mental model (concepts, not APIs)

These concepts are stable even as signatures change — internalize them so your code flows correctly.

**Terminology (current).** Get this vocabulary right — the framework renamed these and old terms are deprecated:
- **Worker** — the top-level runnable unit. A single bot is a `PipelineWorker` (it wraps your pipeline). *Replaces the old "pipeline task"; `PipelineTask` is a deprecated alias.*
- **Job / job group** — cross-worker RPC in multi-worker apps. Don't call these "agents." (The former `pipecat-subagents` package is folded into `pipecat.workers`.)
- **Task** — means *only* an asyncio task. Don't use "task" for the runnable unit.

Core concepts:

- **Everything is a Frame moving through a pipeline of FrameProcessors.** Frames flow **downstream** (input → output) or **upstream** (errors/acknowledgments). A processor receives a frame, does its work, and pushes it along — by default in the direction it came.
- **Change a running pipeline by pushing frames, not by calling methods.** Pipecat is real-time and ordered: push a frame (e.g. `LLMSetToolsFrame` to swap tools, a context-update frame to add a message) so the change stays in sequence with frames already in flight; reaching into an object directly (e.g. `context.set_tools()`) jumps the queue and causes subtle ordering bugs. Find the right frame via §3.
- **A worker runs the show.** For the common single-bot case, wrap your pipeline in a `PipelineWorker`, then run it with a `WorkerRunner`: `await runner.add_workers(worker)`, then `await runner.run()`. The runner owns the shared bus, handles SIGINT/SIGTERM, and by default ends once every root worker finishes; `await runner.cancel()` ends a session early (e.g. from an `on_client_disconnected` handler); a long-lived host (e.g. a FastAPI server adding/removing sessions) passes `auto_end=False`. In a scaffolded app the dev runner drives all of this per session via your `bot(runner_args)` entry point — you don't wire it by hand.
- **Pipeline order matters.** The canonical **cascade** voice loop is:
  ```
  transport.input()
    → STT
    → user context aggregator
    → LLM
    → TTS
    → transport.output()
    → assistant context aggregator
  ```
  **Realtime (speech-to-speech)** is the same loop **without STT and TTS** — the S2S service does both internally:
  ```
  transport.input()
    → user context aggregator
    → LLM (realtime S2S service)
    → transport.output()
    → assistant context aggregator
  ```
  In **both**, the **assistant aggregator goes after `transport.output()`** so it records what was actually produced. Getting this order wrong is a common, subtle bug.
- **Context aggregation** accumulates conversation messages for the LLM. User and assistant aggregators are created together (a pair) and bracket the response leg (LLM→TTS in cascade; the S2S service in realtime) as shown above.
- **The LLM's output is spoken.** TTS reads exactly what the LLM writes — markdown, emojis, and bullet lists come out as noise. The scaffold's `system_instruction` already guards this: *"Your responses will be spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken."* When you rewrite the prompt for the use case, **carry that sentence over**. The bot's turns — including the on-connect greeting — are composed by the LLM by default; making it speak a fixed, verbatim line is a separate mechanism (confirm via §3).
- **Instructions live in two places — don't pour everything into one.** Durable identity and rules (who the bot is, the voice-safe guard above) live in the LLM's *system instruction*. Turn- or task-specific guidance (what to do next, a fact to use now) goes as a **`developer`** message in the context — Pipecat's standard role for "do this" instructions; its adapters translate it for LLMs that don't support the role natively — the scaffold's greeting already works this way. To seed or steer a turn yourself, add to the context and trigger a response; don't rewrite the system instruction mid-conversation. Confirm the exact roles and frames via §3.
- **Function calling (tools)** — how the bot *does* things, and where most of your app code goes. A tool is a plain async function: its **name, typed signature, and docstring become the schema automatically**, and it reports back through `params.result_callback` — that's what feeds the result into the conversation so the LLM can speak it:
  ```python
  async def check_stock(params: FunctionCallParams, item: str):
      """Check whether an item is in stock.

      Args:
          item: The item to look up, e.g. "tulips".
      """
      await params.result_callback({"in_stock": True})
  ```
  List tools on the context — `LLMContext(tools=[check_stock, ...])` — and they register with the LLM service by themselves; there is no separate registration step to write. To share backend handles or per-session state across handlers, pass `app_resources=` to `PipelineWorker` and read `params.app_resources` (don't use globals). An explicit-schema path (`FunctionSchema` + `llm.register_function`) exists for dynamic tool sets — confirm via §3 if you need it.
- **Ending the conversation from a tool** (the "goodbye" / hang-up feature nearly every phone bot needs) — push `EndWorkerFrame` from the handler, *after* reporting the result:
  ```python
  async def end_call(params: FunctionCallParams):
      """End the call once the user has said goodbye."""
      await params.result_callback({"success": True})
      await params.llm.push_frame(EndWorkerFrame())
  ```
  Downstream (the default) is correct: queued frames flush, so the bot can finish speaking before the pipeline ends. Don't invent shutdown paths (`sys.exit`, cancelling tasks) and don't use the deprecated `EndTaskFrame` your training data may suggest. For the prompt pattern that gets the bot to say a goodbye *around* the tool call, find a "graceful end" example via `search_examples` (§3). (Under the hood the pipeline ends with an `EndFrame` — graceful, finishes queued work — or a `CancelFrame` — abrupt; `EndWorkerFrame` is how a processor *requests* the graceful one in order, so the bot finishes its turn instead of being cut off. A bot is also one session per connection — it ends on client disconnect or idle timeout.)
- **A turn has two phases — start and stop — each driven by a strategy.** The defaults the scaffold wires: VAD + transcription to detect the user *starting*; a smart-turn analyzer + transcript to detect them *stopping*. These defaults are tuned — to change turn-taking, swap or configure the strategies via §3 rather than hand-tweaking timings blind (lowering the stop threshold to feel snappier truncates users).
- **Interruptions** — when the user barges in, an interruption propagates and clears in-flight work. Most apps get this for free from the turn strategy; to trigger one manually (rare), look up the call via §3.
- **Background work inside a processor/worker** — when you're *inside* a class that derives from the framework's `BaseObject` (a `FrameProcessor`, a custom worker, a service), use `self.create_task(coro, name)` rather than raw `asyncio.create_task` so the task is tracked and cleaned up on shutdown; cancel with `await self.cancel_task(task, timeout)`. This applies only to `BaseObject` subclasses — plain application code that isn't one of these can use `asyncio` directly.
- **Structured conversations (Pipecat Flows)** — when the conversation has distinct *stages* with different rules (intake → order → payment → confirmation; branching by intent), don't pile every instruction and tool into one giant system prompt. **Pipecat Flows** (`pipecat.flows`, part of Pipecat) layers a state machine over the pipeline: each node gets its own prompt, tools, and actions, with explicit transitions. Routing heuristic: a single context + tools (above) is right for most bots; reach for Flows when the prompt/tool set must *change per stage* or the process must be enforced, not suggested. Confirm the APIs via §3 before writing Flows code.
  - **Default to YAML for a new flow.** Write the graph as a `FlowConfig` YAML file — the nodes, each node's messages, which tools it offers, and where each tool leads — and the tools as a Python module of direct functions (`async def choose_pizza(flow_manager, size: str): ...` returning `(result, TRANSITION_IN_YAML)`; the docstring is the tool's description). The config decides the next node, by name or with a branch table keyed on a field of the tool's result, so tools never pick nodes. A function that only moves the conversation needs no Python: write it as `- name: revise_order` with `transition_only: true`, a `description` for the LLM, and `transition_to`. Python tools are for functions that capture data or do work. When a transition depends on logic, keep the business logic flow-agnostic and write a thin tool that calls it and reports the outcome as a field (`status: available`) for the config to branch on. Construct `Flow(config, handlers=module)`, where the module holds the direct functions and any action handlers, and hand `flow.initial_node` and `flow.global_functions` to `FlowManager`. Constructing the `Flow` checks every tool, handler, and variable the config names and reports all the misses together, so start the bot once as a smoke test before running evals. Find the `food_ordering` and `restaurant_reservation` YAML examples via §3 and copy their shape.
  - **Use Python for the flow when it needs code:** the next node depends on logic a branch table can't express, a node's prompt is assembled from runtime data, or nodes are generated from a dataset. Tools are the same direct functions either way, and moving a flow between YAML and Python is mechanical.
- **Multi-worker (advanced)** — multiple *concurrently running* workers cooperating over a shared **bus**, calling each other via **jobs** / **job groups** and discovering each other through a registry. Reach for this only when one pipeline genuinely isn't enough: live handoff between bots, parallel specialists, a separate UI worker. Stages *within* one conversation are Flows territory (above), not multi-worker. Find working examples via `search_examples` and confirm APIs via §3.

> Need more than the model here? Learn deeper via §3 — `search_docs` the Learn pages (turn detection, context, termination, transports) and the Fundamentals guides (optional features) *before* building them. For framework internals, the framework's own AGENTS.md "Architecture" and "Workers, Bus, and Jobs" sections help — but get *API specifics* from §3, not from prose.

---

## 5. Secrets & environment

- Keep a `.env.example` listing every key the app needs; never commit real keys.
- Before running anything, check which providers are wired and confirm the user has the corresponding keys. If a key is missing, **stop and ask** — name the provider and the env var.

---

## 6. Verify your work (the eval harness)

A voice app can't be eyeballed like a web page, but you don't need a live call to test it. Pipecat ships a **behavioral eval harness** (`pipecat.evals`): a **scenario** is a YAML file the harness plays against your *running bot*, end to end. Every scenario has a **kind** and a **modality**:

- **Kind: scripted or simulated.** A *scripted* scenario is for exact control: you write the user's turns out, so you can assert exactly what the bot does after each one. A *simulated* scenario is for a goal: an LLM plays a caller with a persona and a goal and adapts to whatever the bot says, so one file covers the many ways a conversation can go, and a judge decides whether the bot got the job done and how well.
- **Modality: text or audio.** *Text* sends the user's turns as text and reads the LLM's text back: only the brain runs. *Audio* synthesizes the user's speech and transcribes the bot's, so the real STT, VAD, and TTS run: the ears and mouth too.

| Kind ↓ / Modality → | **Text** (fast; the LLM only) | **Audio** (slow; the full round trip) |
|---|---|---|
| **Scripted**: exact control, turn by turn | The inner loop: prompts, tool calls and their args, multi-turn context, barge-in. Run it constantly. | One behavior on the real speech path: how numbers, names, and accents transcribe; turn-taking and VAD timing; how the bot's speech sounds. |
| **Simulated**: a goal, with the caller adapting to the bot | A flow end to end, against a caller who phrases things their own way. Conversation-level quality. | What a real caller experiences. The pre-ship pass, and the only option for speech-to-speech bots. |

**The judge.** Natural-language criteria work in every cell of the grid. Only `eval:` criteria, `success:`, and judged `metrics:` need it; deterministic checks (`text_contains`, `function_call`, measured metrics) don't. Use the free local Ollama (`gemma4:12b`, the default) if one is available; otherwise ask the user whether to pull it (~7.6 GB) or to point `judge.eval` at another LLM through a `factory:` (a dotted path to a function that takes the block and returns an OpenAI-compatible service, using the bot's key).

> **Deep reference:** the **Pipecat Evals docs** are the authoritative spec. Look them up via your Pipecat MCP (§3): **Overview**, **Scripted Scenarios**, **Simulated Scenarios**, **Using the Library**, **The Eval Loop**. The harness ships in the `pipecat-ai[evals]` extra (the `pipecat eval` command plus the local Kokoro/Moonshine speech models); every scaffold adds it to the project's `dev` dependency group, so `uv sync` installs it and the deployed image (`--no-dev`) doesn't. Run evals from the **bot's own environment**.

**Your bot is eval-able from the start.** Every scaffold gets eval dependencies in its dev group and **runnable starter scenarios in `server/evals/`**: `starter_text.yaml` (cascade only) and `starter_audio.yaml`. They pass against the fresh scaffold, so run them *first* to prove the loop, then edit them to match the bot you're building and copy them to grow the suite rather than writing YAML from scratch. The bot itself needs nothing extra: `create_transport(runner_args)` builds the eval transport, with audio in and out, when the eval harness connects. An **existing** bot that passes `create_transport` a `transport_params` dict needs an `"eval"` entry in it:
```python
from pipecat.evals.transport import EvalTransportParams

transport_params = {
    "eval": lambda: EvalTransportParams(audio_in_enabled=True, audio_out_enabled=True),
    # ... your real transports (smallwebrtc, daily, …) stay as-is
}
```

**Boot it.** `uv run bot.py` starts the dev runner, which the eval harness connects to (default `ws://localhost:7860/ws`); each scenario gets a fresh bot session, and no exceptions + pipeline assembled is your fastest "did I wire it right" signal. Keep its stdout durable and greppable (e.g. `uv run bot.py 2>&1 | tee /tmp/pipecat-output.txt`) so when a scenario fails you grep for the traceback instead of re-running. The runner stays up between runs, so boot once and drive scenario after scenario from a second terminal.

**Scripted scenarios: the inner loop.** A list of `turns:`, each with `expect:` assertions on the events the bot emits back: `text_contains`, a `function_call` with its args, `within_ms` latency, or an `eval:` criterion for the judge. Same input every run, so a failure is reproducible and you fix from the assertion. A minimal one:
```yaml
name: capital_of_germany
turns:
  # Wait for the bot's on-connect greeting before speaking (avoids barging into it).
  - expect:
      - event: response
        eval: "the bot opens the conversation in some way (a greeting, an introduction, an offer to help, or a question to get the user started)"

  - user: "What is the capital of Germany?"
    expect:
      - event: response
        eval: "the response says the capital of Germany is Berlin"
```
```bash
uv run pipecat eval run my_scenario.yaml -v
```
Assert on what the bot *produced*, and prefer the modality-agnostic `response` event: the LLM text in text mode, the bot's transcribed speech in audio mode. `user_started_speaking`, `user_stopped_speaking`, and `tts_response` **only fire in audio mode** (`user_transcription` fires in both: STT in audio, the DTMF aggregator in text). Exit code is non-zero if any scenario fails; when a failure is confusing, re-run with `-d` for `<scenario>.debug.log`, the harness's full logs for its STT, TTS, and judge.

**Simulated scenarios: check that the bot gets the job done.** A simulation replaces `turns:` with a **persona** and a **goal**. An LLM plays that caller, pursues the goal in its own words, and hangs up with an `end_call` tool when done or stuck. The judge then reads the whole transcript, with the bot's tool calls in place, to decide `success:` and to score every bot reply against your `metrics:`:
```yaml
name: book_table
simulator: {service: ollama, model: gemma4:12b, extra: {reasoning_effort: none}}  # the caller's LLM; optional, this is the default
persona: |
  Jamie, booking dinner for two tonight at 6 PM. Gives a name and phone number
  when asked (Jamie Lee, 555-0142). Polite, answers one question at a time.
goal: "Book a table for two at 6 PM, then end the call."
success: "the bot confirmed a reservation for two at 6 PM (a booking tool was called)"
metrics:
  - name: politeness
    criterion: "the reply is courteous, never curt or dismissive"
    min_score: 1            # share of replies that must pass: 1 = every reply
  - measure: words          # longest reply, in words
    max_value: 60
runs: 3                     # every run must pass; one run proves little
```
`uv run pipecat eval run book_table.yaml -v` streams the conversation and the judge's per-turn reasons; `run` plays the file once, and a manifest run (`pipecat eval run manifest.yaml`) honors `runs:`. When writing one:
- **Give the persona the facts the bot will ask for** (name, number, party size). Without them it invents or stalls, and the run fails for a reason that isn't the bot's.
- **`success:` is the bot's side of the goal** and may name tool calls. Anything the bot must do *once* (read the order back, call `complete_order`) belongs here, not in a metric.
- **A judged metric is scored per reply**: the judge answers yes or no for each reply, never a partial score, and the metric's score is the share of replies that got a yes. Phrase it as a condition plus what a reply outside it does ("when the reply turns down a time, it offers alternatives; a reply that turns down no time passes"), or the judge may read a bare "never" as "always".
- **A measured metric** (`turns`, `duration`, `words`, `latency`; `min_value` / `max_value`) **bounds the worst reply.** In text mode there is no speech, so `latency` is the time from the persona's message to the bot's first LLM token: a budget on the LLM, not on what a caller would hear. `measure: function_calls` with a `calls:` list checks the calls the bot made, by name and optionally args; `calls: []` says it must call nothing, the check for a caller who should be turned down.

**Which kind to write.** Use a script when the test is an exact exchange: "when the user says this, the bot calls this tool with these arguments". Use a simulation when the test is a goal: "this caller gets a table booked", without writing a scenario for every way the conversation could go. A failing simulation prints the conversation under `-v`, so you can see where the bot went wrong.

**Switching to audio.** Either kind switches the same way: `user: {modality: audio, speech: {service: kokoro, voice: af_heart}}` synthesizes the user's speech so the bot's real VAD + STT run, and `judge: {modality: audio}` (with a `transcription:` block) makes the bot speak and transcribes that audio into `response`. Kokoro and Moonshine run **locally with no API key**, slower than text but free. Add `-a` to save `<record-dir>/<scenario>.wav` for a human to listen back. A **speech-to-speech bot** has no text LLM step to assert on, so for it both blocks are required; scenarios, judge, and assertions are otherwise the same as for a cascade bot.

**Running many scenarios.** Each scenario gets a fresh bot session, so nothing carries over between runs; give a scripted scenario a top-level `context:` (a list of LLM messages) to start from a known state. `pipecat eval run manifest.yaml` runs many at once from a manifest listing both kinds (`-k script` / `-k simulation` selects one). The bot's `on_client_disconnected` handler fires when each scenario's connection ends, and the harness then ends the session. A manifest run writes logs and recordings to `eval-runs/<timestamp>/` (`--runs-dir` changes the base). `uv run pipecat eval list` prints the scenarios under `evals/` and `scenarios/` by the names `run` accepts, `uv run pipecat eval compare <scenario> --bot a.py --bot b.py` A/B-tests bot variant files, and `uv run pipecat eval import <stem>.conversation.json -o <file>.yaml` drafts a scenario from a saved conversation (review it before the first run).

## 7. Deploying (optional — Pipecat Cloud)

[Pipecat Cloud](https://www.daily.co/products/pipecat-cloud/) is a **hosted** option — deploying there is optional (run locally or host elsewhere instead). It's a scaffold-time choice: `--deploy-to-cloud` (default on, §1) generates the `Dockerfile` + `pcc-deploy.toml`; with `--no-deploy-to-cloud` you'd add those by hand later. **Before deploying, confirm the user wants Pipecat Cloud and has an account** — you can't create one for them.

> `pipecat cloud` is an **optional plugin**, not bundled with `pipecat-ai[cli]`. Install it alongside: `uv tool install "pipecat-ai[cli]" --with pipecatcloud`. (Without it, `pipecat cloud` lists in `--help` but prints how to enable it when run.)

Auth is a one-time **user** action (a browser login — you can't do it for them); after it, deploy runs non-interactively:

```bash
# 1. one-time, by the user (browser login)
pipecat cloud auth login

# 2. Secret set — REQUIRED: a deployed bot has none of your local .env, so without it it
#    starts but every service call fails on missing keys. Name must match `secret_set` in pcc-deploy.toml.
pipecat cloud secrets set <secret_set-name> --file .env --skip

# 3. builds from the Dockerfile + pcc-deploy.toml; --yes skips confirms (agents/CI)
pipecat cloud deploy --yes
```

Re-set the secrets whenever keys change. Read a deployed bot's recent logs with `pipecat cloud project logs <agent-name>`; add `--session-id <id>` for one session.

**Cold starts.** With `min_agents = 0` in `pcc-deploy.toml`, no agent runs while the bot is idle. The first session after a deploy, or after a quiet spell, waits about 10 seconds for one to start; sessions after that start at once, and the conversation itself is no slower. Tell the user before their first cloud test, so they don't read the wait as the bot being slow. To change it, edit `min_agents` or run `pipecat cloud deploy --min-agents N`, and confirm with the user first, because warm agents are billed while idle.

**Krisp noise cancellation** (`--enable-krisp`, requires cloud) is Cloud-provided, and **the scaffold already wires it correctly — keep that block, don't re-wire it**:
- The bot builds the filter with `krisp_viva_filter_if_available()`, which returns no filter, and logs why at info level, when `krisp_audio` or the model file isn't installed. A local run without the Krisp model and license boots without it, and Krisp turns on where the model is provided, such as Pipecat Cloud. Don't add your own guard.
- Deploying to Pipecat Cloud → the scaffold default is already right; don't ask the user how to wire Krisp.
- Krisp with **no** cloud deploy is the only case to raise: the user self-hosts the SDK + model (`KRISP_VIVA_FILTER_MODEL_PATH`, `KRISP_VIVA_API_KEY`).
