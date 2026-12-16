- Added `MetaRealtimeLLMService` for speech-to-speech conversations with Meta's
  Muse Realtime Voice: a voice model holds the conversation and hands requests
  that need tools or reasoning to a backend model. Install it with
  `pipecat-ai[meta]` and set `META_API_KEY`.
    - Queue an `LLMRunFrame` to start the conversation. The bot speaks first
      when the context ends with a user turn or a developer message, and
      otherwise waits for the user.
    - Meta's server detects when the user stops talking and handles
      interruptions, so the pipeline needs no VAD. To have Pipecat's turn
      strategies decide instead, pass `turn_detection="manual_endpointing"` and
      add a VAD analyzer to the user aggregator.
    - Choose the backend with the `delegation` argument:
        - `MetaRealtimeLLMService.ResponsesDelegation()`: Meta runs the backend
          model, which calls your context's functions.
        - `MetaRealtimeLLMService.ClientDelegation(...)`: a `BackendLLMWorker`
          you run is the backend, so you can use any LLM and tools.
        - `None`: no backend; the voice model answers everything itself.
        - Left out: `ResponsesDelegation()` when the context has functions, and
          no backend otherwise.
    - `Settings.delegation_instructions` tells the voice model which requests to
      hand off. If unset, Meta's server writes its own.
    - The user can only talk to the bot by voice: a typed user message that asks
      for a reply gets a non-fatal error.
