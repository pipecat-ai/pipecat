- Added `MetaRealtimeLLMService`, speech-to-speech conversation with Meta's Muse
  Realtime Voice. Install it with `pipecat-ai[meta]`.
    - The server detects turns and handles barge-in itself, so the pipeline
      needs no VAD analyzer. Set `Settings.turn_detection="manual_endpointing"`
      to have Pipecat's turn strategies end turns instead.
    - The context's functions go to the server's delegation backend, which
      calls them, and the voice model speaks the answer. A context whose only
      function is named `delegate` has the voice model hand the user's request
      to that function instead, with delegation instructions built from its
      description.
    - A session keeps the configuration it opens with, so a change to the
      instructions, functions or settings opens a new session with the
      conversation so far preseeded into it.
    - Muse Realtime Voice takes the user's turns as speech. An appended user or
      assistant message stays in the context and reaches the server with the
      next session, and a typed user message that asks for a reply gets a
      non-fatal error instead of a reply.
