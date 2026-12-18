#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The bot's output as the harness sees it.

:class:`EvalEventStream` turns the frames the bot-facing transport produces into
the events scenarios assert on, queues them for the matcher, and keeps the
bookkeeping the rest of the harness reads: every event seen, when each event
type last arrived (for ``send_after``), and whether the bot's next output is
still the tail of an interrupted response.

The events, and the RTVI server messages the bot emits them as:

==========================      ==============================================
scenario ``event:``             RTVI server message(s)
==========================      ==============================================
``user_started_speaking``       ``user-started-speaking``
``user_stopped_speaking``       ``user-stopped-speaking``
``vad_user_started_speaking``   ``vad-user-started-speaking`` (raw VAD, ungated by turn detection)
``vad_user_stopped_speaking``   ``vad-user-stopped-speaking`` (raw VAD, ungated by turn detection)
``user_transcription``          ``user-input`` of type ``transcription`` (final only)
``llm_started``                 ``bot-llm-started``
``llm_response``                the LLM text: ``bot-llm-text`` joined at ``bot-llm-stopped``
``llm_marker``                  ``bot-llm-marker``: the sideband marker the LLM emitted in a
                                response, such as a turn-completion marker or the
                                silent mark of a reply dropped unspoken, with its
                                ``kind`` and the response's raw text; sent when the
                                response ends, only on request
``tts_response``                the TTS's spoken text: one segment per ``bot-tts-text``
                                (audio modality only)
``response``                    the harness's own transcription of the bot's audio
                                (audio modality only); ``llm_response`` in text modality
``function_call``               ``llm-function-call-in-progress``, which the bot
                                also sends for a call made outside its pipeline
                                and reported into it, such as a backend's
``function_call_stopped``       ``llm-function-call-stopped``; its ``args`` carry
                                ``tool_call_id`` and ``cancelled``, so a scenario
                                can tell work that was stopped from work that
                                finished on its own
``image``                       ``eval-bot-image``: an image the bot output, with
                                its ``width``, ``height``, and ``format``; sent
                                only on request
``bot_backchannel``             ``bot-output`` of type ``backchannel``, once spoken
                                to the end: a short acknowledgment the bot said
                                while the user talked, such as "Mm-hmm."
``user_backchannel``            ``user-input`` of type ``backchannel``: a short
                                acknowledgment the user said while the bot
                                talked, which neither interrupted it nor reached
                                the LLM
``metrics``                     ``metrics``: what the bot's processors measured (TTFB,
                                processing time, usage), as sent, under ``data``.
                                Kept in :attr:`EvalEventStream.metrics` and out of
                                ``events_seen``
``server_message``              ``server-message``: a message of the bot's own making
                                (an ``RTVIServerMessageFrame``), with its ``data``
                                and, as ``text``, the data as JSON
``flow_node``                   ``flow-node-entered``: the bot's conversation flow
                                entered a node, with the message's ``data`` and,
                                as ``text``, the node's name
``expression``                  ``bot-output`` in expressive conversation (alpha):
                                expression the bot's TTS performed, in the tags
                                the LLM writes: ``<<excited>>`` where the delivery of
                                its spoken text changes (``<<neutral>>`` back to
                                the baseline), ``[[laughter]]`` for a sound,
                                ``[[pause 600]]`` for a pause. A tag the TTS can't
                                perform is never reported
==========================      ==============================================

Each event is a dict. Every one has ``type``, the recorded event name,
and ``at``, the seconds from the start of the run's stream to its arrival. The
rest depends on the type:

==============================  ==============================================
``type``                        further keys
==============================  ==============================================
``llm_response``                ``text``, which may be empty, as for a response
                                that only makes a function call; and
                                ``started_at``, when its first text message
                                arrived (in the same seconds as ``at``), when
                                any did
``tts_response``                ``text``
``response``                    ``text``; and ``stale``, ``True`` on a turn
                                that ended before the bot's reply to the
                                latest send or interruption began (see
                                :meth:`EvalEventStream.bot_turn_stopped`)
``user_transcription``          ``transcript``
``function_call``               ``name``, the function's name as the bot
                                reports it, or ``None``; ``args``, its
                                arguments as reported, or ``{}``;
                                ``tool_call_id``
``function_call_stopped``       ``name``, as above; ``args``, holding
                                ``tool_call_id`` and ``cancelled``;
                                ``result``, what the call returned, or
                                ``None`` below the ``full`` report level
``llm_marker``                  ``text``, the marker's text, which may be empty;
                                ``kind``, as the bot reports it, or ``None``;
                                ``raw``, the response's raw text; and
                                ``markers``, a list
``image``                       ``width``, ``height``, ``format``
``metrics``                     ``data``, the measurements grouped by kind
``server_message``              ``data``, ``text``
``flow_node``                   ``data``, ``text``
``bot_backchannel``             ``text``
``user_backchannel``            ``text``
``expression``                  ``text``
==============================  ==============================================

``bot_started_speaking``, ``bot_stopped_speaking``, ``user_started_speaking``,
``user_stopped_speaking``, ``vad_user_started_speaking``,
``vad_user_stopped_speaking``, ``llm_started`` and ``bot_interrupted`` have no
further keys.

The harness adds events of its own to the stream: ``bot_ended``
when the bot closes the connection; ``harness_error``, with ``text``, the
error, when the harness's pipeline reports one; and in a simulation
``persona_turn``, with ``text``, the words sent to the bot, and ``end_call``,
with ``text``, ``success`` and ``reason``, when the persona hangs up. A run's
result keeps them all, in arrival order, as ``events_seen``, apart from
``metrics``: those are in ``bot_metrics``, each as ``at`` and ``data``. A
result also lists the bot's calls, each with how it ended, as
``function_calls``, and its ``server_message`` data as ``bot_messages``
(:class:`~pipecat.evals.results.EvalScriptResult`).
"""

import asyncio
import json
import math
import time
from collections.abc import Callable
from typing import Any

from pipecat.evals.results import EvalTrace
from pipecat.evals.serializer import EVAL_BOT_IMAGE_TYPE

# The bot's reports that end its current turn: what it produced so far is not
# its reply to what comes next.
_INTERRUPTION_EVENTS = ("user_started_speaking", "bot_interrupted")


class EvalBotEndedError(Exception):
    """The bot ended the call before the awaited event arrived, so it never will."""


class EvalHarnessError(Exception):
    """A service in the harness's own pipeline failed, so what the bot does next is no evidence."""


class EvalEventStream:
    """The bot's output as events: a queue the drivers read, fed by the pipeline.

    The sink hands it the bot's RTVI messages, each mapped to its event (see
    :meth:`rtvi_message_to_event`), and the harness appends events of its own;
    the drivers pop events as they wait for them. One rule runs through it: what
    the bot produced before the user's latest send is not the reply to it. An
    LLM response still streaming at the send, or cut by an interruption, is
    dropped until the bot's next ``llm-started``, and a spoken turn that ends
    before then is ``stale``: no expectation matches it, but a simulation keeps
    it in the conversation, since the persona heard it.
    """

    def __init__(self, *, bot_audio: bool, trace: EvalTrace):
        """Initialize the stream.

        Args:
            bot_audio: Whether the scenario runs in audio mode; ``tts_response``
                is emitted only then.
            trace: The run's trace, where each event is logged as it arrives.
        """
        self._bot_audio = bot_audio
        self._trace = trace
        self._queue: asyncio.Queue[dict] = asyncio.Queue()
        # The events popped during the current turn, in order, and which of them
        # an expectation has claimed. An expectation looks for its event from
        # the point the turn had reached when it began, or from the start of the
        # turn (``check_from: turn_start``), so an event popped on the way to
        # another expectation's is not lost to one that may look back for it.
        self._turn_log: list[dict] = []
        self._claimed: set[int] = set()
        # Every event in arrival order, for the result's diagnostics.
        self.events_seen: list[dict] = []
        # Every metrics message the bot sent, in arrival order. Kept apart from
        # events_seen: a bot reports several per turn, and they are measurements
        # to read rather than the behavior a failed run is diagnosed from.
        self.metrics: list[dict] = []
        # When each event type last arrived, for send_after anchoring.
        self.latest_event_times: dict[str, float] = {}
        # Accumulates the bot's LLM text for the current response, emitted as one
        # llm_response segment when the response ends.
        self._text_buffer: list[str] = []
        # Events are stamped in seconds since here (``at``), and a reply with the
        # arrival of its first token (``started_at``), for the timing measures.
        self._t0 = time.monotonic()
        # When either side last did anything: an event, or a frame that only
        # buffers toward one (a bot token, a persona sentence).
        self.last_activity = self._t0
        # When the persona's LLM was asked for a reply it has not finished
        # (simulations): waiting on it is the harness's wait, not a lull.
        self.persona_asked_at: float | None = None
        self._llm_text_at: float | None = None
        # The delivery the bot last reported speaking in during the current response,
        # so an ``expression`` event marks only where the delivery changes, and the
        # event and pause segments already reported.
        self._expression_delivery: list[str] = []
        self._expression_segments: set = set()
        # The reply rule's flag: set by a send or an interruption, cleared at the
        # bot's next llm-started. While set, LLM text is dropped and a spoken
        # turn that ends is stale: an interrupted response can still flush a
        # trailing token after the interruption (it was generated before the
        # interrupt propagated), and that straggler must not be attributed to
        # the new turn.
        self._awaiting_reply: bool = False
        # When the driver last sent user input, and, when that send talked over
        # the bot, when the bot started speaking again (infinity until it
        # does): its speech from before then is what it was saying, not its
        # reply, however late its transcription lands (audio mode).
        self._input_sent_at: float = 0.0
        self._talked_over_until: float | None = None
        # Whether the turn sends nothing and waits for the bot's next speech,
        # which is its reply whether or not the bot's LLM produced it (a
        # presence check, say). Cleared when the bot starts speaking.
        self._observing: bool = False
        # Whether the bot is speaking, by its own report: cleared when it
        # starts, set when it stops or is interrupted. An event, so a driver
        # that must not talk over the bot can wait for it without polling.
        self._bot_quiet = asyncio.Event()
        self._bot_quiet.set()
        # Whether everything the bot has said is transcribed and closed into a
        # turn (audio mode): a segment of its speech the VAD still hears,
        # segments still to be transcribed, and whether a spoken turn is open.
        # An event, so a driver can wait for the bot's speech to be fully
        # accounted for before it sends.
        self._bot_segment_open = False
        self._bot_segments_pending = 0
        self._bot_turn_open = False
        self._bot_transcribed = asyncio.Event()
        self._bot_transcribed.set()
        # Whether the bot closed the connection. Kept apart from its queued
        # bot_ended event, which a drop of the bot's pending output discards.
        self._bot_ended = False
        # The harness's first pipeline error, kept apart from its queued
        # harness_error event for the same reason.
        self._harness_error: str | None = None
        # A transcription jury's ear labels, the first timing the bot's turns,
        # and what each other ear heard of the open spoken turn.
        self._jury: list[str] = []
        self._jury_heard: dict[str, list[str]] = {}

    @property
    def bot_speaking(self) -> bool:
        """Whether the bot reports itself speaking right now."""
        return not self._bot_quiet.is_set()

    @property
    def talked_over_until(self) -> float | None:
        """Monotonic time the bot started speaking again after the latest turn began.

        The bot's speech that began before then belongs to the turn before:
        what it was saying when a send talked over it, or the reply an observing
        turn waited out. Infinity until the bot starts speaking again, and
        ``None`` when the latest send did not talk over it.
        """
        return self._talked_over_until

    @property
    def bot_transcribed(self) -> bool:
        """Whether everything the bot has said is transcribed and closed into a turn."""
        return self._bot_transcribed.is_set()

    @property
    def bot_has_ended(self) -> bool:
        """Whether the bot ended the call (see :meth:`bot_ended`)."""
        return self._bot_ended

    @property
    def harness_error(self) -> str | None:
        """The harness's first pipeline error, if any (see :meth:`harness_failed`)."""
        return self._harness_error

    @property
    def bot_speech_outstanding(self) -> str:
        """What of the bot's speech is not yet accounted for, for the trace."""
        parts = []
        if self._bot_segment_open:
            parts.append("a segment still being heard")
        if self._bot_segments_pending:
            parts.append(f"{self._bot_segments_pending} segment(s) awaiting transcription")
        if self._bot_turn_open:
            parts.append("a turn still open")
        return ", ".join(parts) or "nothing"

    async def wait_bot_transcribed(self, timeout: float) -> bool:
        """Wait for everything the bot has said to be transcribed and closed into a turn.

        Args:
            timeout: Seconds to wait at most.

        Returns:
            Whether the bot's speech is fully accounted for, or False if some
            of it was still being transcribed at the timeout.
        """
        try:
            await asyncio.wait_for(self._bot_transcribed.wait(), timeout)
        except TimeoutError:
            return False
        return True

    def bot_segment_started(self) -> None:
        """The VAD hears a segment of the bot's speech."""
        self._bot_segment_open = True
        self._bot_transcribed.clear()

    def bot_segment_ended(self) -> None:
        """A segment of the bot's speech ended and awaits transcription."""
        self._bot_segment_open = False
        self._bot_segments_pending += 1
        self._bot_transcribed.clear()

    def bot_segment_transcribed(self) -> None:
        """A segment of the bot's speech was transcribed, whether or not it yielded text."""
        self._bot_segments_pending = max(0, self._bot_segments_pending - 1)
        self._update_bot_transcribed()

    def bot_turn_started(self) -> None:
        """The bot began a spoken turn."""
        self._bot_turn_open = True
        self._bot_transcribed.clear()

    def bot_ended(self) -> None:
        """The bot closed the connection: it sends nothing more, and is no longer speaking."""
        self._bot_ended = True
        self._bot_quiet.set()

    def harness_failed(self, error: str) -> None:
        """A service in the harness's own pipeline failed; the first error is kept.

        Args:
            error: The error's description.
        """
        if self._harness_error is None:
            self._harness_error = error

    def _update_bot_transcribed(self) -> None:
        if (
            not self._bot_segment_open
            and self._bot_segments_pending == 0
            and not self._bot_turn_open
        ):
            self._bot_transcribed.set()

    async def wait_bot_quiet(self, timeout: float) -> bool:
        """Wait for the bot to stop speaking.

        Args:
            timeout: Seconds to wait at most.

        Returns:
            Whether the bot is quiet, or False if it was still speaking at the
            timeout.
        """
        try:
            await asyncio.wait_for(self._bot_quiet.wait(), timeout)
        except TimeoutError:
            return False
        return True

    async def append(self, event: dict) -> None:
        """Queue an event for the drivers.

        Stamps its arrival time as ``at`` (seconds since the stream began) unless
        it has one, records it, and logs it. A ``metrics`` event is recorded in
        :attr:`metrics` rather than :attr:`events_seen`.

        Args:
            event: The event dict, with at least a ``type``.
        """
        event.setdefault("at", self.elapsed())
        self.touch()
        if event["type"] == "metrics":
            self.metrics.append(event)
            preview = ", ".join(event.get("data") or {})
        else:
            self.events_seen.append(event)
            preview = event.get("text") or event.get("transcript") or event.get("name") or ""
        self.latest_event_times[event["type"]] = time.monotonic()
        self._trace.log(f"event: {event['type']}" + (f"  {str(preview)!r}" if preview else ""))
        await self._queue.put(event)

    async def next_any(self, deadline: float) -> dict:
        """Pop the next queued event, whatever its type.

        Args:
            deadline: Monotonic time to give up at.

        Returns:
            The event.

        Raises:
            TimeoutError: If no event arrives before ``deadline``.
        """
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError()
        async with asyncio.timeout(remaining):
            return await self._queue.get()

    @property
    def turn_position(self) -> int:
        """How many events the turn has popped so far: where an expectation beginning now looks from."""
        return len(self._turn_log)

    def begin_turn(self) -> None:
        """Forget the events popped during the previous turn."""
        self._turn_log = []
        self._claimed = set()

    def unclaimed_since(self, since: int) -> list[dict]:
        """The events popped from position ``since`` on that no expectation has claimed."""
        return [
            event for i, event in enumerate(self._turn_log) if i >= since and i not in self._claimed
        ]

    async def next_event(
        self,
        event_type: str,
        deadline: float,
        *,
        since: int | None = None,
        accept: Callable[[dict], bool] | None = None,
    ) -> dict:
        """The next unclaimed event of ``event_type`` that ``accept`` takes, looking from ``since``.

        The turn's log is searched first, from ``since`` on, then the queue is
        popped until such an event arrives. Events popped on the way stay in the
        log, unclaimed: a scenario need not list every event the bot emits, and
        an expectation that looks back from an earlier point can still claim
        them. A ``stale`` event is never matched (see :meth:`bot_turn_stopped`).
        Every event stays in :attr:`events_seen`.

        Args:
            event_type: The event type to wait for.
            deadline: Monotonic time to give up at.
            since: Position in the turn's log to look from; ``None`` looks only
                at what arrives from now on.
            accept: A further check on an event of the type, such as a call's
                name; one it turns down is left for another expectation.

        Returns:
            The event.

        Raises:
            TimeoutError: If none arrives before ``deadline``.
            EvalBotEndedError: If the bot ended the call and none is left to
                arrive. The harness's transcription of what the bot said last
                (audio mode) is waited for first, since it can land after the
                bot is gone.
            EvalHarnessError: If the harness's own pipeline failed.
        """

        def wanted(event: dict) -> bool:
            return (
                event.get("type") == event_type
                and not event.get("stale")
                and (accept is None or accept(event))
            )

        if since is not None:
            for i in range(since, len(self._turn_log)):
                if i not in self._claimed and wanted(self._turn_log[i]):
                    self._claimed.add(i)
                    self._trace.log(f"match: {event_type!r} from earlier in the turn")
                    return self._turn_log[i]
        while True:
            if self._harness_error is not None:
                raise EvalHarnessError(self._harness_error)
            if self._bot_ended and self._queue.empty():
                if not await self.wait_bot_transcribed(deadline - time.monotonic()):
                    raise TimeoutError()
                # A transcription that yields text queues its event as it closes.
                if self._queue.empty():
                    raise EvalBotEndedError()
            event = await self.next_any(deadline)
            self._turn_log.append(event)
            if wanted(event):
                self._claimed.add(len(self._turn_log) - 1)
                return event

    def drop_pending_bot_output(self, why: str) -> None:
        """Drop the bot's queued output, so a later turn cannot match it.

        A queued ``user_transcription`` stays: a DTMF keypress reports its
        transcription just before the turn starts, and that is the turn's input,
        not stale bot output. :attr:`events_seen` and :attr:`latest_event_times`
        are left as they are.

        Args:
            why: What prompted the drop, for the trace.
        """
        self._text_buffer = []
        preserved: list[dict] = []
        dropped = 0
        while not self._queue.empty():
            try:
                event = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if event.get("type") == "user_transcription":
                preserved.append(event)
            else:
                dropped += 1
        for event in preserved:
            self._queue.put_nowait(event)
        if dropped:
            self._trace.log(f"discard: dropped {dropped} queued event(s) {why}")

    def elapsed(self) -> float:
        """Seconds since the stream began, the clock the events' ``at`` is on."""
        return round(time.monotonic() - self._t0, 3)

    def touch(self) -> None:
        """Note activity that makes no event, so a lull is measured from it."""
        self.last_activity = time.monotonic()

    def persona_asked(self) -> None:
        """Note that the persona's LLM was asked for a reply; an ask still unanswered keeps its time."""
        if self.persona_asked_at is None:
            self.persona_asked_at = time.monotonic()

    def persona_answered(self) -> None:
        """Note that the persona's LLM finished its reply, or the reply was cut off."""
        self.persona_asked_at = None

    def rtvi_message_to_event(self, message: Any) -> dict | None:
        """Translate one of the bot's RTVI messages into the event it maps to, if any.

        The LLM text is buffered and emitted as one ``llm_response`` when the
        response ends; a marker is its own ``llm_marker`` as soon as it
        arrives; ``tts_response`` is emitted only in audio mode; the bot's
        reports, about its own speaking and interruptions and about the harness
        (its VAD and transcription messages), become their events. The
        audio-mode ``response`` is not made here: the aggregator appends it
        when the bot's spoken turn ends.

        Args:
            message: An RTVI message from the bot, as the client received it.

        Returns:
            The event the message maps to, or ``None``; many map to none.
        """
        self.touch()
        event = self._event_for_rtvi_message(message)
        if event is None:
            return None
        if event["type"] in _INTERRUPTION_EVENTS:
            self._interrupted()
        elif event["type"] == "bot_started_speaking":
            self._bot_started_speaking()
        elif event["type"] == "bot_stopped_speaking":
            self._bot_quiet.set()
        return event

    @property
    def input_sent_at(self) -> float:
        """Monotonic time of the user's latest send; bot speech from before it is not the reply."""
        return self._input_sent_at

    def configure_jury(self, labels: list[str]) -> None:
        """Have each spoken ``response`` carry every jury ear's transcript, under ``ears``.

        Args:
            labels: The ears' labels; the first is the ear whose transcript is
                the response's ``text``.
        """
        self._jury = list(labels)
        self._jury_heard = {label: [] for label in self._jury[1:]}

    def jury_heard(self, texts: dict[str, str]) -> None:
        """Add the other ears' transcripts of one segment of the bot's open spoken turn.

        Args:
            texts: Each ear's transcript of the segment, by label.
        """
        for label, text in texts.items():
            if text and label in self._jury_heard:
                self._jury_heard[label].append(text)

    def drop_jury_heard(self) -> None:
        """Drop the other ears' transcripts held for the bot's open spoken turn.

        Called when the turn's primary transcripts are dropped (a send talking
        over the bot), so the ears' text of the dropped speech cannot attach to
        a later turn.
        """
        for texts in self._jury_heard.values():
            texts.clear()

    async def bot_turn_stopped(self, text: str) -> None:
        """Append the bot's finished spoken turn as a ``response``.

        Speech the bot was saying when a send talked over it never reaches a
        turn (the client drops it by its audio's time). A turn that ends while
        the bot's LLM has not restarted since the send or an interruption is
        ``stale``: the bot going on with what it was saying, which must not
        pass for the reply. No expectation matches it, but a simulation keeps
        it in the conversation, since the persona heard it.

        Args:
            text: The turn's transcription; nothing is appended when no ear
                heard anything.
        """
        self._bot_turn_open = False
        self._update_bot_transcribed()
        heard = {label: " ".join(texts) for label, texts in self._jury_heard.items()}
        for texts in self._jury_heard.values():
            texts.clear()
        # An ear that heard text keeps the turn alive even when the primary
        # heard none: its transcript is still evidence of what the bot said.
        if not text and not any(heard.values()):
            return
        event: dict[str, Any] = {"type": "response", "text": text}
        if self._awaiting_reply:
            self._trace.log(f"stale: bot turn from before the reply {text!r}")
            event["stale"] = True
        if self._jury:
            event["ears"] = {self._jury[0]: text, **heard}
            self._trace.log(f"jury: {event['ears']!r}")
        await self.append(event)

    def input_sent(self) -> None:
        """Mark the user's input as sent: the bot's reply is what it says from now on."""
        self.turn_boundary()

    def turn_boundary(self) -> None:
        """Start a new turn: only what the bot says from now on belongs to it.

        When the bot is speaking at this point, the turn talks over it, and what
        the bot says until it starts speaking again, however late its
        transcription lands, is the previous turn's and is discarded.
        """
        self._awaiting_reply = True
        self._input_sent_at = time.monotonic()
        self._talked_over_until = math.inf if self.bot_speaking else None
        self._observing = False

    def observing_boundary(self) -> None:
        """Start a turn that sends nothing: what the bot says next belongs to it.

        What the bot says until it starts speaking again, however late its
        transcription lands, is the previous turn's and is discarded. What it
        says from then on is the turn's, even when its LLM did not produce it.
        """
        self.turn_boundary()
        self._talked_over_until = math.inf
        self._observing = True

    def _bot_started_speaking(self) -> None:
        """The bot reported it started speaking: it is no longer quiet, and its speech now is the turn's."""
        self._bot_quiet.clear()
        if self._talked_over_until == math.inf:
            self._talked_over_until = time.monotonic()
        if self._observing:
            self._observing = False
            self._awaiting_reply = False

    def _interrupted(self) -> None:
        """The bot reported an interruption: drop its unfinished response and wait for a fresh reply.

        The queue is left as it is. The bot reports the user's turn starting
        just ahead of the interruption, and a driver may not have read those
        reports yet. The interrupted response's text that still arrives is
        dropped, and its spoken turn is stale, until the bot's next response
        starts (see ``_awaiting_reply``), and a send drops whatever is left
        before it.
        """
        self._text_buffer = []
        self._awaiting_reply = True
        self._bot_quiet.set()

    def _event_for_rtvi_message(self, message: Any) -> dict | None:
        """Map one of the bot's reports, about its own output or about the harness, to its event, if any."""
        if not isinstance(message, dict):
            return None
        msg_type = message.get("type")
        data = message.get("data") or {}
        if msg_type == "bot-started-speaking":
            return {"type": "bot_started_speaking"}
        elif msg_type == "bot-stopped-speaking":
            return {"type": "bot_stopped_speaking"}
        elif msg_type == "bot-tts-text":
            if self._bot_audio:
                return self._segment_event("tts_response", data.get("text", ""))
            return None
        elif msg_type in ("bot-llm-started", "bot-llm-text", "bot-llm-marker", "bot-llm-stopped"):
            return self._llm_report_to_event(msg_type, data)
        elif msg_type == "llm-function-call-in-progress":
            # The name and arguments may be absent at the bot's default report level.
            return {
                "type": "function_call",
                "name": data.get("function_name") or None,
                "args": dict(data.get("arguments") or {}),
                "tool_call_id": data.get("tool_call_id", ""),
            }
        elif msg_type == "llm-function-call-stopped":
            # How the call ended is the assertable part, so `cancelled` sits in
            # `args` alongside the id: a scenario matches both through the same
            # `calls:`/`args:` check a function_call uses.
            return {
                "type": "function_call_stopped",
                "name": data.get("function_name") or None,
                "args": {
                    "tool_call_id": data.get("tool_call_id", ""),
                    "cancelled": bool(data.get("cancelled")),
                },
                "result": data.get("result"),
            }
        elif msg_type == "user-started-speaking":
            return {"type": "user_started_speaking"}
        elif msg_type == "bot-interrupted":
            return {"type": "bot_interrupted"}
        elif msg_type == "user-stopped-speaking":
            return {"type": "user_stopped_speaking"}
        elif msg_type == "vad-user-started-speaking":
            return {"type": "vad_user_started_speaking"}
        elif msg_type == "vad-user-stopped-speaking":
            return {"type": "vad_user_stopped_speaking"}
        elif msg_type == "bot-output":
            return self._bot_backchannel_event(data) or self._expression_event(data)
        elif msg_type == "user-input":
            return self._user_input_event(data)
        elif msg_type == "metrics":
            return {"type": "metrics", "data": dict(data)}
        elif msg_type == "server-message":
            # The data is the bot's own, in any JSON shape; its text is what a
            # scenario's content checks read and what a match records.
            data = message.get("data")
            text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
            return {"type": "server_message", "data": data, "text": text}
        elif msg_type == "flow-node-entered":
            return {"type": "flow_node", "data": dict(data), "text": data.get("node", "")}
        elif msg_type == EVAL_BOT_IMAGE_TYPE:
            return {
                "type": "image",
                "width": data.get("width"),
                "height": data.get("height"),
                "format": data.get("format"),
            }
        return None

    def _llm_report_to_event(self, msg_type: str, data: dict) -> dict | None:
        """The event for one of the bot's ``bot-llm-*`` reports, buffering its text until the response ends."""
        if msg_type == "bot-llm-started":
            self._awaiting_reply = False
            self._text_buffer = []
            self._llm_text_at = None
            self._expression_delivery = []
            return {"type": "llm_started"}
        if self._awaiting_reply:
            # A straggler of a response from before the turn's reply.
            if msg_type == "bot-llm-stopped":
                self._text_buffer = []
            return None
        if msg_type == "bot-llm-text":
            if not self._text_buffer:
                self._llm_text_at = self.elapsed()
            self._text_buffer.append(data.get("text", ""))
            return None
        if msg_type == "bot-llm-marker":
            return {
                "type": "llm_marker",
                "text": data.get("text") or "",
                "kind": data.get("kind"),
                "raw": data.get("raw", ""),
                "markers": list(data.get("markers") or []),
            }
        event = self._segment_event("llm_response", "".join(self._text_buffer))
        if self._llm_text_at is not None:
            event["started_at"] = self._llm_text_at
        return event

    def _user_input_event(self, data: dict) -> dict | None:
        """The user's final transcription or backchannel, from a ``user-input``."""
        input_type = data.get("input_type")
        if input_type == "transcription" and data.get("final"):
            return {"type": "user_transcription", "transcript": data.get("text", "")}
        elif input_type == "backchannel":
            return {"type": "user_backchannel", "text": data.get("text", "")}
        return None

    def _bot_backchannel_event(self, data: dict) -> dict | None:
        """The bot's backchannel, from the ``bot-output`` reporting it was spoken to the end."""
        if data.get("output_type") != "backchannel" or data.get("spoken_status") != "completed":
            return None
        progress = data.get("spoken_progress") or {}
        return {
            "type": "bot_backchannel",
            "text": progress.get("accumulated_text") or data.get("text", ""),
        }

    def _expression_event(self, data: dict) -> dict | None:
        """The expression the bot performed, from a ``bot-output``, written as the LLM writes it.

        Only expressive conversation reports it: an event or pause segment,
        once, or spoken text carrying ``delivery``, where it differs from the
        delivery before it in the response. Each is reported as it is spoken
        rather than announced, so they keep the order they were performed in.
        """
        text_type = data.get("text_type")
        segment_id = data.get("segment_id")
        if not data.get("will_be_spoken") or data.get("spoken_status") == "new":
            return None
        if text_type in ("expression_sound", "expression_pause"):
            if segment_id in self._expression_segments:
                return None
            self._expression_segments.add(segment_id)
            text = data.get("text", "")
            tag = f"[[{text}]]" if text_type == "expression_sound" else f"[[pause {text}]]"
            return {"type": "expression", "text": tag}
        delivery = data.get("delivery")
        if delivery is None or delivery == self._expression_delivery:
            return None
        self._expression_delivery = delivery
        return {"type": "expression", "text": f"<<{', '.join(delivery) or 'neutral'}>>"}

    def _segment_event(self, event_type: str, text: str) -> dict:
        """One response segment; the text may be empty, as after an interruption."""
        return {"type": event_type, "text": text}
