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

A service only makes an edit it processes. A frame pushed from a processor placed after the
service reaches the assistant aggregator without passing through the service, so it changes
the `LLMContext` only, and the assistant aggregator logs a warning that says so.

## The system message that opens a context

`system_instruction` on the service sets a session's instructions. A system message at the
start of the context is a deprecated way to give them, and each service handles one in a
context a session starts from as follows:

- OpenAI Realtime, Azure Realtime, Zoom AI Realtime, Inworld Realtime, Azure Voice Live, Grok
  Realtime, Gemini Live and Nova Sonic make it the session's instructions when the service has
  no `system_instruction`, and no part of the provider's conversation.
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
| Inworld Realtime (`InworldRealtimeLLMService`) | Yes | Kept (though "developer" becomes "system") | Yes | Yes | Yes | A session starts from a context's history with an item for each message, in the message's role. |
| Rime Prism (`RimeRealtimeLLMService`) | Yes | Kept (though "developer" becomes "system") | Yes | Yes | Yes | Prism keeps a reply directly after the user message it answers, so a message added between the two lands after the reply. |
| Azure Voice Live (`AzureVoiceLiveLLMService`) with `gpt-realtime`, `gpt-realtime-mini` or `gpt-realtime-1.5` | Yes | Kept (though "developer" becomes "system") | Yes | Yes | Yes | A session starts from a context's history with an item for each message, in the message's role. |
| Azure Voice Live (`AzureVoiceLiveLLMService`) with any other model | Yes | Kept (though "developer" becomes "system") | Yes | No | Yes | The API puts every new item at the end of the conversation, whatever place the request names. A session starts from a context's history with an item for each message, in the message's role. |
| Grok Realtime (`GrokRealtimeLLMService`) | Yes | Kept (though "developer" becomes "system") | Only the conversation's last messages | Yes, though not ahead of every other message | Yes | When a deletion leaves two items of the same role next to each other, the xAI API merges them into one and no event reports it. Removing from the end never leaves two such items. The API inserts an item after another one and has no way to put an item first. A session starts from a context's history with an item for each message, in the message's role. |
| Gemini Live (`GeminiLiveLLMService`) | Yes | Kept (though "system"/"developer" becomes "user") | No | No | Yes | The Live API only adds to the end of its conversation, and takes no system message once a session has started. |
| Gemini Live on Vertex AI (`GeminiLiveVertexLLMService`) | Yes | Kept (though "system"/"developer" becomes "user") | No | No | Yes | As Gemini Live. |
| Nova Sonic (`AWSNovaSonicLLMService`) | Only when the append asks the model to answer (`run_llm=True`) | "system"/"developer" becomes "user"; an "assistant" message can't be added | No | No | As for appending messages | Nova Sonic only adds to the end of its conversation. Its model doesn't take in a message sent without asking it to answer, and doesn't use an assistant message sent once a session has started. |
| Ultravox (`UltravoxRealtimeLLMService`) | Yes | "system"/"developer" becomes "user"; an "assistant" message can't be added | No | No | Yes | Ultravox only adds to the end of a call's conversation, and takes text from the user's side only. |

## Notes for every service

- **An assistant message added right after another assistant message.** The provider stores it
  as an assistant message. Some models read the second of two assistant messages in a row as
  the user's. Seen with `gpt-4o-mini`, the default model of Azure Voice Live, through its
  realtime API and through chat completions alike; not seen with the default models of OpenAI
  Realtime, Inworld Realtime and Grok Realtime. An assistant message that follows a user
  message, which is where a rewritten reply lands, is read as the bot's own by every model
  tried.

## Changing a service

A change to how a service appends, removes or inserts messages, to the role a message gets at
the provider, or to how a session starts from a history, changes that service's row. A new
realtime service gets a row, and its class docstring points to this page.
`tests/test_realtime_context_edits_table.py` checks that every service has both.
