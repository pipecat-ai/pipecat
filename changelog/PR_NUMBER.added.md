- Added `MetaRealtimeLLMService`, speech-to-speech conversation with Meta's Muse
  Realtime Voice. Install it with `pipecat-ai[meta]`.
    - The server detects turns and handles barge-in itself, so the pipeline
      needs no VAD analyzer. Set `Settings.turn_detection="manual_endpointing"`
      to have Pipecat's turn strategies end turns instead.
    - The voice model hands requests that need tools or reasoning to a
      backend, chosen with the `delegation` argument.
      `MetaRealtimeLLMService.ResponsesDelegation` has Meta host the backend
      model, which calls the context's functions, and is the default when
      the context has functions. `MetaRealtimeLLMService.ClientDelegation`
      makes a `BackendLLMWorker` the backend, which works out each request
      from the conversation since the previous delegation; list what it can do
      in `Settings.delegation_instructions`. `None` turns delegation off.
    - A session keeps the configuration it opens with, so a change to the
      instructions, functions or settings opens a new session with the
      conversation so far preseeded into it.
    - Muse Realtime Voice takes the user's turns as speech. An appended user or
      assistant message stays in the context and reaches the server with the
      next session, and a typed user message that asks for a reply gets a
      non-fatal error instead of a reply.
