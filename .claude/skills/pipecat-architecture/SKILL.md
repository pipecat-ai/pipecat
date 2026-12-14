---
name: pipecat-architecture
description: Plan a new Pipecat service, processor, transport, or serializer on top of what the base classes and sibling implementations already provide (reconnection, audio contexts, task management, settings, interruptions), with no more state or machinery than the job needs; or check an existing change for reimplementing them, adding state the base already tracks or nothing needs, or overcomplicating. Use before writing a new service or adding a provider integration, and to review base-class alignment on a branch, staged work, or a PR. Read-only.
argument-hint: "[new <what to build> | branch | staged | <path> | pr <number>] (default: branch)"
---

Make sure Pipecat code fits the Pipecat architecture: it uses the methods,
hooks, and state its base classes already provide, and follows the patterns of
sibling implementations. Pipecat has hundreds of services built on a small set
of base classes. A new service that rebuilds what its base class does
duplicates code and state, and its copy drifts from the shared one: the base
class gets a fix, the copy keeps the bug.

The skill has two modes, which share the method below:

- **Plan** (`new <what to build>`, or whenever a new service, processor,
  transport, or serializer is about to be written): before any code exists,
  work out which base class to extend, what it already handles, what the new
  class must implement, and which siblings to follow. Writing the class comes
  after, guided by the plan.
- **Review** (every other argument): check a change that already exists, and
  report where it diverges. It can run on its own or as one reviewer inside a
  larger review (`pipecat-review` locally, `code-review` on a PR); the caller
  decides where the findings go.

The skill reads and reports; it does not edit code.

## Plan mode

Start from what is being built: the provider, the service type (STT, TTS, LLM,
avatar video, image, vision, transport, serializer, processor), and how the
provider's API works (websocket stream, HTTP streaming, HTTP request /
response, SDK, WebRTC). Read the provider's API docs when the request names
them; if the transport of the API is unknown, find it out before choosing a base
class, since it decides the family.

Then follow the method below, with the planned class in place of a changed one,
and produce:

1. **Base class.** The class to extend and why it fits, with `file:line`.
   Name the closer alternatives and why they fit less well, and say which bases
   are deprecated.
2. **Handled by the base.** What the new class gets for free and must not
   rebuild, as a list of base methods and state (`file:line`): connection and
   reconnection, receive loop, keepalive, audio / TTS contexts, interruption
   handling, settings updates, metrics, task management, error reporting.
3. **To implement.** The abstract methods and hooks the new class overrides,
   each with what it must do for this provider, and the provider-specific state
   it genuinely needs, each attribute with what reads it and why. Anything the
   base already tracks is not on this list, and neither is state that can be
   computed when needed or kept in a local variable. Aim for the smallest class
   that does the job: no helper layers, wrappers, or configuration the provider
   doesn't call for.
4. **Siblings to follow.** Two or three existing classes of the same family and
   API shape, with what to take from each: constructor and `Settings`, connect /
   disconnect, message handling, interruption, shutdown.
5. **Provider gaps.** Where the provider's API does not fit what the base
   expects (no word timestamps, no cancel message, a session that cannot be
   reopened), and how siblings with the same gap handle it.
6. **Also required.** What `AGENTS.md` asks of a new service beyond the class:
   for example an example, an eval manifest entry, an expression adapter for a
   TTS that performs tags, docs and changelog.

Keep the plan to what the new class needs; it is a guide to write from, not a
survey of the framework. Mark what could not be established, such as provider
behavior the docs leave open, as open questions rather than settled facts.
Present it in chat before writing any code. Once the
class is written, run review mode on it.

## Method

In review mode, do this for every class the change adds, and every class whose
methods or attributes it modifies. In plan mode, do it for the class about to be
written.

1. **Place the class in its family.** Read its base classes and follow them up
   to `AIService`, `FrameProcessor`, `BaseTransport`, `FrameSerializer`, or
   `BaseWorker`. Name the family (websocket TTS, HTTP TTS, streaming STT,
   segmented STT, LLM, avatar video, transport, serializer, processor, worker).
2. **List what the bases provide.** Read each base class in the chain, mixins
   included: its public and protected methods, the hooks a subclass is meant to
   override, and the state it owns. This is the inventory the change is checked
   against. Establish behavior from the code: follow the method calls that
   matter through the chain, and do not infer behavior from a method's name,
   docstring, or comments alone. Confirm the behavior is active for this
   subclass and its configuration: a constructor flag such as
   `reconnect_on_error` or `reuse_context_id_within_turn`, or an overridden
   hook, can turn it off.
3. **Read two or three siblings.** Pick existing classes in the same family,
   ideally recent and maintained ones, and read how they do what the change
   does: connect and reconnect, handle settings updates, interruptions, start /
   stop / cancel, errors, and metrics.
4. **Compare.** For each thing the change does, ask whether the base already
   does it, and whether the siblings do it differently.
5. **Question every piece of state and structure.** For each attribute, flag,
   helper, and branch, ask whether the class needs it at all. State earns its
   place only when something reads it to make a decision no other state can
   make. Structure earns its place only when the class would be harder to
   follow without it. Siblings set the bar: when they do the same job with
   less, the extra needs a reason this provider gives.
6. **Trace the async lifecycle.** Before calling a task, lock, flag, or other
   lifecycle state redundant, or saying the base covers it, trace the paths it
   sits on: `start` / `stop` / `cancel`, connecting, concurrent calls,
   interruption, reconnection, and reconnection during shutdown. State that
   looks redundant is often there for one of those timings, and two operations
   that look alike can behave differently under cancellation.

The class hierarchy is the authority. The starting points below say where to
look; always confirm against the current code, since base classes change.

### Starting points

- **Websocket services** — `WebsocketService` (`src/pipecat/services/websocket_service.py`)
  owns the connection, reconnection with backoff (`_maybe_try_reconnect`,
  `_try_reconnect`, `_reconnect_websocket`), connection verification,
  held-back connects after failed handshakes, `send_with_retry`, and the
  receive loop (`_receive_task_handler`). Subclasses implement
  `_connect_websocket`, `_disconnect_websocket`, and `_receive_messages`.
  `WebsocketTTSService`, `WebsocketSTTService`, and `WebsocketLLMService` mix
  it in for each service type.
- **TTS** — `TTSService` (`src/pipecat/services/tts_service.py`) manages audio
  contexts and per-turn TTS contexts itself. `WebsocketTTSService` adds an
  optional keepalive (`_send_keepalive`, `_create_keepalive_task`,
  `_cancel_keepalive_task`). `InterruptibleTTSService` handles interruptions
  for providers without word timestamps by reconnecting.
  `AudioContextTTSService` and `AudioContextWordTTSService` are deprecated:
  subclass `WebsocketTTSService`.
- **STT** — `STTService`, `WebsocketSTTService`, and `SegmentedSTTService`
  (`src/pipecat/services/stt_service.py`). `SegmentedSTTService` already
  transcribes each speech segment in a background task.
- **LLM** — `LLMService` and `WebsocketLLMService`
  (`src/pipecat/services/llm_service.py`); OpenAI-compatible providers build on
  the OpenAI base LLM service in `src/pipecat/services/openai/`.
- **Avatar video** — `HeyGenVideoService`, `TavusVideoService`, and
  `SimliVideoService` (`src/pipecat/services/{heygen,tavus,simli}/video.py`)
  are the siblings for a new avatar service.
- **Settings** — `ServiceSettings` (`src/pipecat/services/settings.py`) and
  `AIService._update_settings` handle runtime settings changes.
- **Every processor** — `create_task` / `cancel_task` (`BaseObject`),
  `push_error` / `push_error_frame`, and `broadcast_interruption`
  (`FrameProcessor`); `start` / `stop` / `cancel` on `AIService`.
- **Transports** — `BaseInputTransport` (`src/pipecat/transports/base_input.py`)
  handles VAD, turn analysis, audio filtering, and interruptions;
  `BaseOutputTransport` (`src/pipecat/transports/base_output.py`) handles
  buffering, mixing, timing, and interruptions, with hooks such as
  `write_audio_frame` and `send_message` for the transport to override. The
  subpackages of `src/pipecat/transports/` (`websocket/`, `daily/`,
  `livekit/`, `smallwebrtc/`) are the siblings.
- **Serializers** — `FrameSerializer` (`src/pipecat/serializers/base_serializer.py`)
  resamples between the wire's rate and the pipeline's
  (`_resample_audio_in`, `_resample_audio_out`, `_reset_audio_out`). The
  telephony serializers (`twilio.py`, `telnyx.py`, `plivo.py`, `vonage.py`) are
  the siblings.
- **Workers** — `BaseWorker` (`src/pipecat/workers/base_worker.py`) owns
  activation, end / cancel, bus subscription, and job RPC; `PipelineWorker`
  (`src/pipecat/pipeline/worker.py`) wraps a pipeline; `LLMWorker` and
  `LLMContextWorker` (`src/pipecat/workers/llm/`) collect `@tool` methods and
  keep an `LLMContext`. The examples in `examples/multi-worker/` show the
  intended use.

### Incomplete context

If the scope cannot be established (no `origin/main`, a shallow clone, a PR
that cannot be read) or a file the method needs cannot be read, say so in the
output. Fall back only where the fallback is equivalent, such as `main` for a
missing `origin/main`, and name it. Never present a partial check as a complete
one.

## Review mode

### Scope

| Argument | Changes to review |
| --- | --- |
| `branch` (default) | `git diff $(git merge-base origin/main HEAD)` plus untracked files under tracked directories |
| `staged` | `git diff --cached` |
| `<path>` | `git diff $(git merge-base origin/main HEAD) -- <path>` |
| `pr <number>` | `gh pr diff <number>`, with the PR's head checked out or read through `gh` |

When a calling skill hands over its own scope recipe, use that instead.

Review only code the change adds or modifies. A pattern that was already there
before the change is out of scope.

### What to report

- **Reimplemented base behavior.** The change builds what a base class already
  provides: its own reconnect loop or backoff, its own receive loop, its own
  context or audio-context tracking, its own keepalive, raw
  `asyncio.create_task`, hand-built error frames instead of `push_error`, its
  own settings plumbing.
- **Redundant state.** New attributes that mirror state a base class already
  owns, such as `_connected`, `_reconnecting`, `_current_context_id`,
  `_speaking`, or a task handle the base already keeps. Each extra flag is one
  more thing that can disagree with the base's own copy.
- **The wrong base class.** For example, `TTSService` with a hand-managed
  websocket where `WebsocketTTSService` fits, `STTService` doing its own
  segmenting where `SegmentedSTTService` fits, or a deprecated base.
- **A different pattern from the siblings, with no visible reason.** How
  sibling services connect, apply settings, handle interruptions, or shut down,
  when the change does the same job another way and nothing in the provider's
  API requires it.
- **A new method that duplicates a frame.** `AGENTS.md` makes frames the primary
  public interface; a method that does a frame's job is justified only when it
  must act ahead of queued frames.
- **Unneeded state.** Attributes the class does not need, even where no base
  owns them: written but never read; always holding the same value; derivable
  from other state or from the settings when needed; used inside one method and
  so belonging in a local variable; or two flags that encode one condition.
- **Overcomplication.** More machinery than the job takes: a helper class,
  wrapper, queue, task, or lock with one trivial use; a state machine where a
  single await or one flag does it; configuration nobody asked for; defensive
  branches for cases the base or the caller already rules out; or noticeably
  more code than the siblings spend on the same job.

### Evidence

Every finding needs all of these, or it is not reported:

- the code in the change that duplicates, diverges, or is unneeded, as
  `file:line`;
- the proof, by kind:
  - for duplicated or divergent behavior, the base-class method or attribute,
    or the sibling code, that already does the job, as `file:line`, and why it
    fits this case: the changed class can reach it, and using it keeps the
    behavior the change needs;
  - for unneeded state, every place the attribute is written and read, what
    replaces it (nothing, a local variable, a property, existing state), and,
    for lifecycle state, the paths traced in step 6 of the method;
  - for overcomplication, the simpler form that does the same job, ideally a
    sibling that already does it, and confirmation that nothing the change
    needs is lost; and
- the concrete fix: which method to call or override, which attributes or
  helpers to delete, which base class to extend.

Do not report:

- "could be refactored" or "could be simpler" without the specific facility or
  simpler form that replaces it;
- divergence or machinery the provider's API forces, such as a protocol the
  base does not support, when the change works around it rather than
  duplicating it;
- patterns that existed before the change;
- naming, style, or other preferences.

If you cannot point at what replaces the code, there is no finding. A suspicion
that depends on provider or runtime behavior you could not establish is not a
finding either: list it under limitations, with what would settle it.

### Severity

- **High** — the duplicate competes with the base's own handling, so the two can
  disagree: two reconnect paths, two context trackers, a flag that shadows base
  state and goes stale.
- **Medium** — reimplemented behavior, redundant or unneeded state, a wrong or
  deprecated base class, overcomplication that adds a task, queue, lock, or
  state machine, or an unexplained divergence from siblings, without a conflict.
- **Low** — a small divergence from sibling patterns or a small unneeded
  helper or attribute, with no behavioral effect.

### Report

Return each finding with its severity, `file:line`, a description, the proof
(the base or sibling reference as `file:line`, or where the state is written and
read), and the suggested fix. A calling skill takes the list from here.

Run on its own, print the findings in chat, grouped by class, after a short
summary: the classes checked, the base classes and siblings read, the number
of findings by severity, and any limitations. If nothing is found, say so
explicitly; the summary shows the check ran.
