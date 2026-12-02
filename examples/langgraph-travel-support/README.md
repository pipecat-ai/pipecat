# LangGraph travel support

A Pipecat voice agent for Wayfare Travel, a made-up booking site, that hands
customer-support questions to a [LangGraph](https://www.langchain.com/langgraph)
agent. It shows that Pipecat can put a LangGraph app behind a real-time voice
conversation without changing the graph.

```
caller ── Deepgram STT ── fast LLM ── Deepgram Flux TTS ── caller
                    (Claude Haiku | GPT-4.1, one shared context)
                              │
                              └─ ask_travel_support (tool, with the conversation)
                                    └─ LangGraph: retrieve ─▶ answer (gpt-5)
```

- **The fast LLM** (`bot.py`) holds the conversation. It handles greetings and
  small talk itself, and calls the `ask_travel_support` tool for anything about
  bookings or policies.
- **The LangGraph agent** (`travel_graph.py`) is a plain LangGraph app with 10
  FAQ entries. `retrieve` picks the entries that match the question, and
  `answer` has a slower reasoning model write the reply from those entries only.
  A question the FAQ doesn't cover is pointed to the support team.
- **The tool runs in the background.** It is declared with
  `@tool_options(cancel_on_interruption=False)`, so the fast LLM keeps talking
  while the graph works, and the caller can ask something else in the
  meantime. The graph's answer arrives on whatever turn is in progress.

## Shared context

Three LLMs from two providers work from one conversation:

- **Pipecat to LangGraph.** `ask_travel_support` takes no arguments. It reads
  the recent user and assistant turns from Pipecat's `LLMContext`
  (`params.context`), takes the caller's latest message as the question, and
  passes the turns before it into the graph's state as plain role/content
  dicts. The graph's
  `answer` node puts them before the question, so it can use what the caller
  said earlier. `conversation_history()` in `bot.py` decides what crosses
  over: no system prompt, developer messages or tool calls, and at most the
  last 12 messages.
- **LangGraph to Pipecat.** The graph's answer comes back as the tool result,
  which lands in the same `LLMContext` for later turns.
- **Pipecat to Pipecat.** The fast LLM is an `LLMSwitcher` over Claude Haiku
  and GPT-4.1. Both read and write one `LLMContext`, so when the caller says
  "switch to GPT", GPT picks up the conversation where Haiku left off. The
  `switch_model` tool sends a `ManuallySwitchServiceFrame`.

## Run it

```bash
cp env.example .env    # add ANTHROPIC_API_KEY, OPENAI_API_KEY, DEEPGRAM_API_KEY
uv sync
uv run bot.py
```

Open http://localhost:7860/client and click **Connect**.

To make the slow path obvious, the graph waits 10 seconds before answering.
Set `SLOW_DELAY_SECS=0` in `.env` to turn that off, or on Pipecat Cloud send
`{"slow_delay_secs": 0}` as the session's start body.

While the graph works, the bot says "Let me check that for you." right away.
If 5 more seconds pass in silence, `WaitReassuranceLLMExtension` has the fast
LLM say a brief word that it's still checking, or stay quiet.

### A conversation to try

1. "Hi, how's it going?" The fast LLM answers on its own.
2. "Can I change the dates of my trip?" The bot says it's checking and calls
   the LangGraph agent.
3. Before the answer comes back, ask "What's your name?". The bot answers
   right away, then gives the date-change policy once the graph replies.
4. "Can I bring my dog?" The FAQ doesn't cover pets, so the bot points you to
   support instead of making up a policy.

To show shared context:

1. "I booked a Basic fare to Lisbon." The bot chats; no tool call.
2. "Can I cancel it?" The LangGraph agent gets the conversation, so it
   answers for a Basic fare (it can't be cancelled) instead of reading out
   every fare's rule. The log line shows how many messages were shared.
3. "Switch to GPT." Then "What fare did I book?" GPT answers from the
   conversation it shares with Haiku.

## Deploy to Pipecat Cloud

`pcc-deploy.toml` and `Dockerfile` are ready for a cloud build, so no container
registry is needed.

```bash
uv lock                # the Dockerfile installs from uv.lock
uv tool install pipecat-ai-cli
pipecat cloud auth login
pipecat cloud secrets set langgraph-travel-support-secrets --file .env
pipecat cloud deploy
```

Then open the agent in the [Pipecat Cloud dashboard](https://pipecat.daily.co/)
and use **Sandbox** → **Connect**. The agent scales to zero when idle; set
`min_agents = 1` in `pcc-deploy.toml` before a live demo to avoid a cold start.

## Evals

The `evals/` folder tests the bot end to end with
[Pipecat Evals](https://docs.pipecat.ai/pipecat/evals/overview). The judge and
the simulated caller run on OpenAI, and audio mode uses Deepgram for both
voices (`eval_services.py`), so the evals need no keys beyond the three above.

| Scenario | What it checks |
| --- | --- |
| `text/faq_lookup` | Three FAQ questions each go through the LangGraph agent and come back with the FAQ's answer. |
| `text/smalltalk_no_tool` | Small talk is answered without calling the LangGraph agent. |
| `text/shared_context` | The caller's fare type, said earlier, reaches the LangGraph agent and shapes its answer. |
| `text/model_switch` | After switching from Claude to GPT, GPT knows the caller's name and trip. |
| `text/unknown_question` | A question the FAQ doesn't cover gets a pointer to support, not an invented policy. |
| `text/wait_reassurance` | With a 10-second graph, the bot says on its own that it's still checking, then gives the answer. |
| `text/aside_while_waiting` | With a 10-second graph, a second question is answered while the first is still running, and the graph's answer still arrives. |
| `sim/traveler` | A simulated caller asks three questions in their own words; every answer must match the FAQ. |
| `audio/faq_lookup` | `text/faq_lookup` over real speech: Deepgram on both sides. |

Run them from this directory, so the harness can import `eval_services.py`:

```bash
uv run python -m pipecat.evals suite evals/manifest.yaml -k script -s text   # fast: scripted text
uv run python -m pipecat.evals suite evals/manifest.yaml -k simulation      # simulated caller
uv run python -m pipecat.evals suite evals/manifest.yaml -s audio           # real speech
```

The suite starts the bot itself; results and logs go to `evals/test-runs/`.
