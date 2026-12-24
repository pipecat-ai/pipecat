# Context edits on realtime LLM services

A realtime (speech-to-speech) LLM service's model answers from a conversation the provider
holds. The `LLMContext` is Pipecat's record of that conversation. So when a frame edits the
`LLMContext`, the service makes the same edit in the provider's conversation wherever the
provider allows it. This page records what each service does.

## The edits

- An `LLMMessagesAppendFrame` appends messages.
- An `LLMMessagesUpdateFrame` replaces the context's messages, and an
  `LLMMessagesTransformFrame` rewrites them with a function. Either one can remove messages,
  add messages at the end, and add messages in the middle.

`RealtimeContextSync` (`src/pipecat/services/realtime_context_sync.py`) works out what an edit
changes and asks the service to make each change at its provider.

## Whole or not at all

A service makes an edit in the provider's conversation in full, or leaves that conversation as
it is. An edit it can't make there in full changes the `LLMContext` only, and a warning in the
log says why:

```
<service>: <frame> changes the context only: <reason>. The provider's
conversation is unchanged, so the model still has the earlier messages.
```

Such an edit gives the model nothing new to answer, so the service asks for no response to
it: `run_llm=True` on its frame has no effect.

A service only makes an edit it processes. A frame pushed from a processor placed after the
service reaches the assistant aggregator without passing through the service, so it changes
the `LLMContext` only, and the assistant aggregator logs a warning that says so. It logs the
same warning for an edit that passed through a realtime service that doesn't use
`RealtimeContextSync`, since such an edit carries no record of a change at the provider.

## The system message that opens a context

`system_instruction` on the service sets a session's instructions. A system message at the
start of the context is a deprecated way to give them, and each service handles one in a
context a session starts from as follows:

- OpenAI Realtime, Azure Realtime, Zoom AI Realtime, Fish Audio Realtime, Inworld Realtime,
  Azure Voice Live, Grok Realtime, Gemini Live, Nova Sonic and Meta Muse Realtime make it the
  session's instructions when the service has no `system_instruction`, and no part of the
  provider's conversation.
- Rime Prism adds it to Prism's history as a system item.
- Ultravox starts a call without the context's messages.

Once a session is running, every service treats an edit the same way:

- An edit that removes the opening system message, or that adds a message right after it, is
  made at the provider like any other edit. Where the message became the session's
  instructions, removing it changes nothing there. On Rime Prism its history item is removed.
- A system message that an edit puts at the start of the context isn't sent to the provider.
  The rest of the edit is made, and a warning in the log says so:

  ```
  <service>: <frame> puts a system message at the start of the context, which the provider
  doesn't get. A system message at the start of the context is deprecated: set a session's
  instructions with `system_instruction` on the LLM service.
  ```

## What each service does

- **Appending messages** is about an `LLMMessagesAppendFrame`.
- **Role of an added message** is the role a message has in the provider's conversation when
  the service adds it, whichever frame adds it.
- **Removing messages**, **Adding a message in the middle** and **Adding a message at the
  end** are about an `LLMMessagesUpdateFrame` or an `LLMMessagesTransformFrame`.

| Service | Appending messages | Role of an added message | Removing messages | Adding a message in the middle | Adding a message at the end | Notes |
|---|---|---|---|---|---|---|
| OpenAI Realtime (`OpenAIRealtimeLLMService`) | Yes | Kept (though "developer" becomes "system") | Yes | Yes | Yes | A session starts from a context's history with an item for each message, in the message's role. |
| Azure Realtime (`AzureRealtimeLLMService`) | Yes | Kept (though "developer" becomes "system") | Yes | Yes | Yes | A session starts from a context's history with an item for each message, in the message's role. |
| Zoom AI Realtime (`ZoomAIRealtimeLLMService`) | Yes | Kept (though "developer" becomes "system") | Yes | Yes | Yes | A session starts from a context's history with an item for each message, in the message's role. |
| Fish Audio Realtime (`FishAudioRealtimeLLMService`) | Yes | Kept (though "developer" becomes "system") | Yes | No | Yes | The API puts every new item at the end of the conversation, whatever place the request names. It refuses to delete an item while a response is using it, so the service deletes the item once that response is done. A session starts from a context's history with an item for each message, in the message's role. When the context recorded a function call ahead of the user's request for it, or of what the agent said while it ran, the call goes behind them. |
| Inworld Realtime (`InworldRealtimeLLMService`) | Yes | Kept (though "system"/"developer" becomes "user") | Yes | Yes | Yes | A session starts from a context's history with an item for each message. A system or a developer message goes in as a user item: Inworld serves models from several providers, and some of them take no system message inside a conversation. |
| Rime Prism (`RimeRealtimeLLMService`) | Yes | Kept (though "developer" becomes "system") | Yes | Yes | Yes | Prism keeps a reply directly after the user message it answers, so a message added between the two lands after the reply. |
| Azure Voice Live (`AzureVoiceLiveLLMService`) with `gpt-realtime`, `gpt-realtime-mini` or `gpt-realtime-1.5` | Yes | Kept (though "developer" becomes "system") | Yes | Yes | Yes | A session starts from a context's history with an item for each message, in the message's role. |
| Azure Voice Live (`AzureVoiceLiveLLMService`) with any other model | Yes | Kept (though "developer" becomes "system") | Yes | No | Yes | The API puts every new item at the end of the conversation, whatever place the request names. A session starts from a context's history with an item for each message, in the message's role. |
| Grok Realtime (`GrokRealtimeLLMService`) | Yes | Kept (though "system"/"developer" becomes "user") | Only the conversation's last messages | Yes, though not ahead of every other message | Yes | When a deletion leaves two items of the same role next to each other, the xAI API merges them into one and no event reports it. Removing from the end never leaves two such items. The API inserts an item after another one and has no way to put an item first. A session starts from a context's history with an item for each message. A system or a developer message goes in as a user item, since the model doesn't answer a system item that a conversation ends on. The model loses a text item in the user's role when the user's next spoken turn follows it directly, so a message added without asking the model to answer can be lost that way. |
| Gemini Live (`GeminiLiveLLMService`) | Yes | Kept (though "system"/"developer" becomes "user") | No | No | Yes | The Live API only adds to the end of its conversation, and takes no system message once a session has started. |
| Gemini Live on Vertex AI (`GeminiLiveVertexLLMService`) | Yes | Kept (though "system"/"developer" becomes "user") | No | No | Yes | As Gemini Live. |
| Nova Sonic (`AWSNovaSonicLLMService`) | Only when the append asks the model to answer (`run_llm=True`) | "system"/"developer" becomes "user"; an "assistant" message can't be added | No | No | As for appending messages | Nova Sonic only adds to the end of its conversation. Its model doesn't take in a message sent without asking it to answer, and doesn't use an assistant message sent once a session has started. |
| Ultravox (`UltravoxRealtimeLLMService`) | Yes | "system"/"developer" becomes "user"; an "assistant" message can't be added | No | No | Yes | Ultravox only adds to the end of a call's conversation, and takes text from the user's side only. Its model reads an added message as the user's own words, so a system or a developer message added without asking the model to answer (`run_llm=False`) may go unused unless it is worded in the first person. |
| Meta Muse Realtime (`MetaRealtimeLLMService`) | Only "system" and "developer" messages | "system"/"developer" becomes "developer"; a "user" or an "assistant" message can't be added | No | No | As for appending messages | Muse Realtime Voice only adds to the end of a session's conversation, and takes developer instructions there: the user's turns arrive as speech. A new session starts from the context's history, so an edit that changed the `LLMContext` only reaches the model then. |

## Notes for every service

- **An assistant message added right after another assistant message.** The provider stores it
  as an assistant message. Some models read the second of two assistant messages in a row as
  the user's. Seen with `gpt-4o-mini`, the default model of Azure Voice Live, through its
  realtime API and through chat completions alike; not seen with the default models of OpenAI
  Realtime, Inworld Realtime and Grok Realtime. An assistant message that follows a user
  message, which is where a rewritten reply lands, is read as the bot's own by every model
  tried.

## Known gaps

A limit a provider imposes is in the table's Notes column. This section lists where a service
does less than its provider might allow, or less than a developer might expect, with the
reason.

- **A session's instructions don't follow an edit to the opening system message.**
  - What happens: where the system message that opens the context became the session's
    instructions (see above), an edit that removes or replaces that message leaves the
    instructions as they are. On Rime Prism, an edit that replaces it removes its history item
    and adds none for the new one. A session that is set up again, after a reconnect, starts
    from the context as it is then.
  - Why: an opening system message in the context is deprecated in favor of
    `system_instruction` on the service, so sending one on an edit isn't built.
- **The same message object in the conversation twice.**
  - What happens: when a conversation holds one message object more than once, as when an app
    appends the same dict twice, an `LLMMessagesUpdateFrame` or an `LLMMessagesTransformFrame`
    that removes one of them, or inserts next to one, can act on the other one in the
    `LLMContext`, and can delete both items at the provider. Two messages with equal content
    that are separate objects are unaffected.
  - Why: a patch and the service's record of provider items identify a message by its object,
    so they can't tell two occurrences of one object apart. Telling them apart isn't built.
- **Only a message's text reaches the provider.**
  - What happens: every service sends the text of a message a frame adds, and leaves out its
    image and audio parts. (Rime Prism refuses an `LLMMessagesAppendFrame` whose message holds
    such a part.) OpenAI Realtime, Azure Realtime, Zoom AI Realtime, Fish Audio Realtime,
    Inworld Realtime, Azure Voice Live and Grok Realtime also start a session from a history's
    text only.
  - Why: a realtime service gets audio, and images where its provider takes them, as frames
    while a session runs. Converting a context message's image and audio parts to a provider's
    items isn't built.
- **A function call that a frame adds, on four services.**
  - What happens: Gemini Live, Nova Sonic and Ultravox add no call to the provider's
    conversation, and send the result's text as text from the user's side. On Meta Muse
    Realtime a frame that adds a call changes the `LLMContext` only, since the call is an
    assistant message. The other services add an item for the call and an item for its
    result.
  - Why: whether each of the first three APIs takes a function call from the client once a
    session has started is unchecked. Meta's API takes developer instructions only.
- **A function call that is still running when a session starts.**
  - What happens: on OpenAI Realtime, Azure Realtime, Zoom AI Realtime, Fish Audio Realtime,
    Inworld Realtime and Grok Realtime, the call's result goes into the conversation as a
    message about the call, where a `function_call_output` item would answer the call the
    session started with.
  - Why: the service answers with a `function_call_output` item only a call the model made in
    the session that is running. Recognizing a call a session started with isn't built.
- **A cancelled function call, on three services.**
  - What happens: the `LLMContext` records the call as cancelled, and the provider is left
    without a result for it. On Gemini Live, Ultravox and AWS Nova Sonic that goes for a call
    cancelled by anything but its own timeout, such as an interruption, though Gemini Live
    still answers an async tool's call, silently. The other services answer every cancelled
    call with `"CANCELLED"`.
  - Why: these three providers answer a function call's result by themselves. A result for a
    call that an interruption cancelled would have the model start speaking after the
    interruption, unprompted.
- **After an edit that changed the `LLMContext` only.**
  - What happens: the `LLMContext` and the provider's conversation differ until the session is
    set up again, after a reconnect. The messages the edit removed stay in the provider's
    conversation, and the provider doesn't have the messages it added. Later edits are still
    made at the provider: removing a message that the earlier edit added changes nothing
    there, and a message added after one goes after the item before it.
  - Why: a service makes an edit whole or not at all, and nothing sends the provider an edit's
    changes later.
- **A message written straight into the `LLMContext`.**
  - What happens: the provider doesn't get a message that code adds to the `LLMContext`
    without a frame, a function call's result included. An edit that removes such a message,
    or adds one right after it, changes the `LLMContext` only.
  - Why: a service acts on frames. `RealtimeContextSync` makes an edit only when it knows what
    every message the edit touches is at the provider, and it can't tell a message the
    provider never got from one whose item it was never told about.
- **Speech that the `LLMContext` has yet to record.**
  - What happens: a reply the bot is still speaking, or a user turn with no transcript yet, is
    an item at the provider and no message in the `LLMContext`.
    - An `LLMMessagesUpdateFrame` or an `LLMMessagesTransformFrame` that removes the
      conversation's last message, as a reset does, deletes such a user turn at the provider
      too, on OpenAI Realtime, Azure Realtime, Zoom AI Realtime, Fish Audio Realtime, Inworld
      Realtime, Rime Prism, Azure Voice Live and Grok Realtime. The turn's message is still
      written to the `LLMContext` when its transcript arrives, so the context then holds a turn
      the provider doesn't.
    - An edit that keeps the conversation's last message leaves such a user turn in the
      provider's conversation.
    - Every edit leaves a reply the bot is still speaking.
    - On Grok Realtime, an item an edit leaves can follow the items the edit deletes "from
      the end", and the xAI API can then merge two items of the same role.
  - Why: an edit is worked out from the messages of the `LLMContext`, and
    `RealtimeContextSync` learns which message a spoken item stands for when an aggregator
    writes it. A service reports a user's spoken item as soon as the provider creates it.
    That turn follows the conversation's last message, so an edit that removes that message
    removes the turn with it. Without that, a function call's handler that resets the
    context would leave the user's request for the reset in the conversation when the model
    made the call without speaking first, and the model would make the same call again. An
    edit that keeps the last message, such as an update from a function call's handler that
    adds a note to the conversation, keeps the turn, so the model still has the request when
    it answers the call's result.
- **Two additions around a message with no item.**
  - What happens: when one edit adds messages just before and just after a message that has no
    provider item, such as one with no text, both groups go after the same item, and the
    provider gets them in the opposite order.
  - Why: a message with no item holds no place at the provider, so `RealtimeContextSync` puts
    what follows it after the nearest earlier item. Ordering two such groups isn't built.
- **A processor that rebuilds a service's text.**
  - What happens: a processor between the realtime service and an LLM aggregator that builds
    new text frames from the service's, such as a text filter, leaves the message written from
    that text with no provider item unless it copies `llm_provider_item_id` to the frames it
    builds. An edit that removes that message, or adds one right after it, then changes the
    `LLMContext` only.
  - Why: `RealtimeContextSync` learns which provider item a spoken message stands for from the
    id on the text the message was written from. `TTSService` carries the id across for the
    text it speaks, which covers a realtime service that outputs text for a TTS service; any
    other processor that builds text frames has to do the same.
- **A message in a provider's own format.**
  - What happens: no service sends an `LLMSpecificMessage` that a frame adds. OpenAI Realtime,
    Azure Realtime, Zoom AI Realtime, Fish Audio Realtime, Inworld Realtime, Azure Voice Live
    and Grok Realtime leave one out of the history a session starts from too.
  - Why: a service reads a message a frame adds as a standard message, and these services
    define no format of their own for a conversation item in the context.
- **A change the provider refuses.**
  - What happens: when the provider refuses a deletion or an insertion, such as one that names
    an item it no longer holds, the session carries on and the `LLMContext` keeps the edit, so
    the two differ. OpenAI Realtime, Azure Realtime, Zoom AI Realtime, Fish Audio Realtime,
    Inworld Realtime, Azure Voice Live and Grok Realtime log a warning, and Rime Prism pushes a
    non-fatal `ErrorFrame`.
  - Why: the provider reports a refusal after the edit's other changes are made, so the edit
    can't be taken back whole. Each service reports the refusal the way it reports its
    provider's other errors.

## Changing a service

A change to how a service appends, removes or inserts messages, to the role a message gets at
the provider, or to how a session starts from a history, changes that service's row. A new
realtime service gets a row, and its class docstring points to this page. A new limit gets its
reason too: in the row's Notes when the provider imposes it, and as an entry under "Known
gaps" when the service could do more.
`tests/test_realtime_context_edits_table.py` checks that every service has both.
