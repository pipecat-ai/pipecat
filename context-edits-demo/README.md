# Trying context edits by hand

A bot for talking to each realtime (speech-to-speech) service and editing its conversation
history while you listen. A page of buttons applies the edits and shows, side by side,
Pipecat's `LLMContext` and what reached the provider's own copy of the conversation.

![The buttons page after a conversation on OpenAI Realtime: a developer message added quietly, then the dog exchange removed](screenshot.png)

It goes with the set of PRs that moves every realtime service onto `RealtimeContextSync`
(#7180 and #7420 to #7428) and needs all of them. It lives on
`pk/realtime-context-edits-combined`, a branch that holds those PRs merged together and
exists for trying them as a whole. That branch is never merged.

## Start it

From the repository root, on `pk/realtime-context-edits-combined`:

```
uv run python context-edits-demo/bot.py
```

Then open two pages side by side:

- `http://localhost:7860/client`: the call page. Connect and talk here.
- `http://localhost:7860/edits`: the buttons page.

To change service, pick it in the dropdown on the buttons page, then disconnect and connect
again on the call page. One process serves every service; there's nothing to restart.

## Keys

One service's keys are enough to try it. Set them in `.env` or the environment; the dropdown
marks each service whose keys aren't set.

| Service | Environment variables |
|---|---|
| OpenAI Realtime | `OPENAI_API_KEY` |
| Azure Realtime | `AZURE_REALTIME_API_KEY`, `AZURE_REALTIME_BASE_URL` |
| Zoom AI Realtime | `ZOOM_AI_API_KEY` |
| Inworld Realtime | `INWORLD_API_KEY` |
| Rime Prism | `RIME_API_KEY`; `RIME_REALTIME_ENDPOINT` to use another endpoint |
| Azure Voice Live (both models) | `AZURE_VOICE_LIVE_API_KEY`, `AZURE_VOICE_LIVE_ENDPOINT` |
| Grok Realtime | `XAI_API_KEY` |
| Gemini Live | `GOOGLE_API_KEY` |
| Nova Sonic | `AWS_SECRET_ACCESS_KEY`, `AWS_ACCESS_KEY_ID`, `AWS_REGION`; `AWS_SESSION_TOKEN` if your credentials have one |
| Ultravox | `ULTRAVOX_API_KEY` |
| Meta Muse Realtime | `META_API_KEY` |

## What the bot does

It's a memory test, so an edit's effect is plain by ear:

- Tell it a fact and it says "Got it."
- Ask it something and it answers only from the conversation, or says "I don't know."

## The buttons

| Button | Frame |
|---|---|
| Add a developer message and have the bot answer | `LLMMessagesAppendFrame(run_llm=True)`: "Tell the user that their package has arrived." |
| Add a developer message, quietly | `LLMMessagesAppendFrame(run_llm=False)`: "For reference: the user's order number is 4471." |
| Replace the conversation with a summary | `LLMMessagesUpdateFrame`: "Summary of the conversation so far: the user's favorite color is purple." |
| Remove what I said about my dog | `LLMMessagesTransformFrame` that drops every user message mentioning the dog, with its replies |

Under each button the page says what to expect on the selected service.

By voice:

- "Start over" has a tool replace the context with the summary and a note, and the bot
  answers "All set, we have a clean slate." This is what a Pipecat Flows node transition does.
  A model told that a tool "started over" may play along without its conversation having
  changed. The favorite color tells the two apart: only the summary says it.
- "Check the weather in Paris" makes a function call. The answer is always a hailstorm at 3
  degrees.
- "Tell me a long story" gets a long reply, to press a button while the bot is speaking.

## What the buttons page shows

- **Pipecat's LLMContext**: Pipecat's own record of the conversation. Every edit changes it,
  on every service. The model doesn't read it: it answers from its provider's copy.
- **What reached the provider's copy of the conversation**: one line for each event
  `RealtimeContextSync` fired (start the session, add at the end, add at a place, delete
  items, ask for an answer, send a function call's result), newest first. A button press is
  highlighted; a warning from the log, such as "changes the context only", is in amber.

An edit that worked at the provider shows provider lines under the button press. An edit the
provider can't take shows a warning and no provider lines, and the bot goes on answering from
the old history. The page then marks the `LLMContext` as out of step with the provider.

## A script for each service (about five minutes)

Don't tell the bot your favorite color: the summary is the only place it's mentioned, so
whether the bot knows it tells you whether the summary reached the provider.

| # | Do this | Services that edit in place | Gemini Live, Nova Sonic, Ultravox, Meta Muse Realtime |
|---|---|---|---|
| 1 | Connect. | The bot says hello. | Same. |
| 2 | Say "My dog is called Pepper." Then "My sister lives in Canada." | "Got it." twice. | Same. |
| 3 | Press **Add a developer message, quietly**. Ask "What is my order number?" | Silence after the press, then "4471". | Same, except Nova Sonic (a warning, and "I don't know.") and Ultravox (no warning, and "I don't know."). |
| 4 | Press **Add a developer message and have the bot answer**. | The bot says your package has arrived. | Same. |
| 5 | Press **Remove what I said about my dog**. Ask "What is my dog called?" | "I don't know." | A warning. The bot still says Pepper. |
| 6 | Ask "Where does my sister live?" | "Canada." | "Canada." |
| 7 | Press **Replace the conversation with a summary**. Ask "What is my favorite color?" then "Where does my sister live?" | "Purple", then "I don't know." | A warning. "I don't know", then "Canada." |
| 8 | Say "Tell me a long story." While it's speaking, press **Add a developer message and have the bot answer**. | The bot finishes or is cut off by you, then says your package has arrived. | Same. |
| 9 | Say "Check the weather in Paris." Then "Start over." Then ask "What is my dog called?" and "What is my favorite color?" | A hailstorm; "All set, we have a clean slate."; "I don't know."; "Purple." | A hailstorm; a "changes the context only" warning, and the bot says something of its own, since the summary and the note don't reach it. It may then act as if it forgot the dog (seen on Gemini Live), but it doesn't know purple either: nothing was replaced. |

"Services that edit in place" are OpenAI Realtime, Azure Realtime, Zoom AI Realtime, Inworld
Realtime, Rime Prism and Azure Voice Live with either model.

Grok Realtime sits between the two columns:

- It removes only the conversation's last messages. In step 5 the dog isn't the last thing
  said, so expect a warning and "Pepper". To see a removal work, say the dog sentence, press
  the button straight away, then ask.
- Step 7 works as in the left column: replacing everything removes from the end all the way.
- It can lose a quietly added message when you speak right after it (a known gap, listed in
  `docs/architecture/realtime-context-edits/README.md`), so step 3 may get "I don't know."

## Known quirks

- Inworld can call `start_over` several times in a row.
- Ultravox speaks first on its own; the other services are asked to say hello.
- Ultravox presents an added message to its model as your own words. The quiet developer
  message says "the user's order number", which the model doesn't take to be yours. Its
  conversation does hold the message: the buttons page shows it added.
- On Ultravox the "Start the session from the context" line appears after the first
  exchange. The call is already running by then, and Ultravox takes no messages from the
  context.
- Transcripts of what you said arrive late on some services, so a user message can show up
  in the LLMContext a moment after the bot has answered it.
- A model can skip a message it was given. Seen once on Gemini Live: it answered "I don't
  know" to the order number with the quiet note in its conversation.

## Scripting it

Keypad keys press the buttons, so a scripted `pipecat eval` scenario can drive the bot:
`1` adds a developer message and has the bot answer, `2` adds one quietly, `3` replaces the
conversation with a summary, `4` removes the dog. The bot sends a server message with
`"done": true` once the edit has been applied.
