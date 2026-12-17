#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gemini Live Interactions speech-to-speech service.

Google serves ``gemini-live-duplex-1`` (full duplex) and ``gemini-live-1`` over
the Live Interactions API, a different protocol from the
``BidiGenerateContent`` one :class:`~pipecat.services.google.gemini_live.llm.GeminiLiveLLMService`
speaks. ``gemini-live-duplex-1`` is served only here.

See https://aistudio.google.com/docs/live-api/live-interactions and
https://aistudio.google.com/docs/live-api/duplex
"""

import asyncio
import base64
import io
import time
from dataclasses import dataclass, field
from typing import Any

import aiohttp
from loguru import logger
from PIL import Image
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed

from pipecat.adapters.llm.services.gemini_adapter import GeminiLLMAdapter
from pipecat.adapters.llm.services.gemini_interactions_adapter import (
    GeminiInteractionsLLMAdapter,
)
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InputImageRawFrame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceMetadataFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    SpeechOutputAudioRawFrame,
    TextType,
    TranscriptionFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.utils import _thinking_default
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

from . import events

DEFAULT_MODEL = "gemini-live-duplex-1"

#: Input audio is 16 kHz, 16-bit mono PCM; output audio is 24 kHz.
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
_BYTES_PER_SAMPLE = 2

#: The ``api-revision`` header google-genai 3.11.1 sends to the Live Interactions API.
DEFAULT_API_REVISION = "2026-05-20"

#: Duplex needs a continuous input stream: while no input audio goes out, this
#: much zero PCM is sent every tick (Google's figure is 100 ms).
KEEPALIVE_SECS = 0.1
_KEEPALIVE_CHUNK = bytes(int(INPUT_SAMPLE_RATE * KEEPALIVE_SECS) * _BYTES_PER_SAMPLE)

#: The API takes about one video frame per second and drops faster frames.
VIDEO_FRAME_INTERVAL_SECS = 1.0

#: A model turn with no transcript text for this long is closed even without
#: its ``output.transcript.stop``: duplex sends no interruption event, and a
#: reply the user talked over may never get one.
TURN_GAP_SECS = 3.0

#: Unexpected disconnects retried in a row before the service gives up. The
#: interaction's state lives server-side, so a retry resumes the conversation.
#: Only a connection the server accepted and that then lasted
#: ``MIN_HEALTHY_CONNECTION_SECS`` starts the count again.
MAX_RECONNECTS = 3
MIN_HEALTHY_CONNECTION_SECS = 5.0
_RECONNECT_BACKOFF_SECS = 0.25  # multiplied by the attempt number

_CREATE_TIMEOUT_SECS = 15.0
_CONNECT_TIMEOUT_SECS = 15.0
_COMPLETE_TIMEOUT_SECS = 5.0


@dataclass
class GeminiLiveInteractionsLLMSettings(LLMSettings):
    """Settings for :class:`GeminiLiveInteractionsLLMService`.

    The API fixes these when the interaction is created; a change made later
    applies to the next interaction.

    Parameters:
        voice: Prebuilt voice name, e.g. ``"Fola"``. ``None`` takes the API's
            default.
        language: BCP-47 language code for the voice, e.g. ``"en-US"``.
            ``None`` takes the API's default.
        thinking_level: ``"minimal"``, ``"low"``, ``"medium"`` or ``"high"``.
            ``gemini-live-duplex-1`` rejects ``"minimal"``. ``None`` sends the
            model's lowest level.
    """

    voice: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    language: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    thinking_level: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class GeminiLiveInteractionsLLMService(LLMService[GeminiInteractionsLLMAdapter]):
    """Speech-to-speech over Google's Gemini Live Interactions API.

    Serves ``gemini-live-duplex-1`` (the default) and ``gemini-live-1``. The
    model listens and speaks on its own: it detects the user's turns and
    decides when to answer, so the pipeline streams audio in and plays audio
    out, with no local VAD or turn detection.

    The interaction is created on the first ``LLMContextFrame`` (typically
    queued as an ``LLMRunFrame``). ``Settings.system_instruction`` becomes the
    interaction's system instruction and the context's tools are declared to
    the model. ``gemini-live-duplex-1`` takes no text
    turns after creation, so to have the bot speak first, say so in the system
    instruction. Other context messages are not sent: the conversation lives
    in the interaction, server-side.

    Behaviour worth knowing:

    - **Turns.** User and model turns come from the API's transcripts. The
      service proposes user turn boundaries from them, and the recommended
      ``ExternalUserTurnStrategies(enable_interruptions=False)`` resolve them
      **without broadcasting interruptions**: the model handles being talked
      over itself. Tools therefore run to completion regardless of
      ``cancel_on_interruption``.
    - **Playback.** Audio and text frames are pushed in the order they arrive;
      the output transport plays the audio at real time and keeps the text in
      step with it. Duplex streams audio 2-3 s ahead of real time, so that
      much can sit in the transport's queue.
    - **Interruptions.** ``gemini-live-1`` sends ``output.interrupted`` when the
      user barges in, and the service broadcasts an interruption, which drops
      queued audio. ``gemini-live-duplex-1`` sends no such event: its audio is
      meant to be played as sent (Google advises against cutting it on local
      VAD), and the model adapts what it says next.
    - **Keepalive.** Duplex needs continuous input audio, so while none
      arrives the service sends zero PCM (never ``input.audio.stop``).
    - **Reconnection.** Each WebSocket lasts up to about 60 minutes. When the
      server asks for a reconnection (``interaction.requires_reconnection``) or
      the connection drops, the service reconnects to the same interaction.
    - **Video.** ``InputImageRawFrame`` frames are sent as JPEG, at most one
      per second.

    Event handlers available:

    - on_interaction_created: Called with the interaction id once the
      interaction exists.

    Example::

        llm = GeminiLiveInteractionsLLMService(
            api_key=os.environ["GOOGLE_API_KEY"],
            settings=GeminiLiveInteractionsLLMService.Settings(
                system_instruction="Greet the user, then help them.",
                voice="Fola",
            ),
        )
    """

    Settings = GeminiLiveInteractionsLLMSettings
    _settings: Settings

    adapter_class = GeminiInteractionsLLMAdapter

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        ws_url: str = "wss://generativelanguage.googleapis.com/v1beta/interactions/live",
        api_revision: str | None = DEFAULT_API_REVISION,
        settings: Settings | None = None,
        keepalive: bool | None = None,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            api_key: Gemini API key. The Live Interactions API is served by the
                Gemini Developer API only, not Vertex AI.
            base_url: REST base URL, where interactions are created.
            ws_url: WebSocket URL of the Live Interactions API.
            api_revision: Value of the ``api-revision`` header, or ``None`` to
                send none.
            settings: Model, system instruction, voice, language and thinking
                level. Fixed once the interaction is created.
            keepalive: Whether to send zero PCM while no input audio arrives.
                ``None`` sends it for duplex models only, which need it.
            **kwargs: Additional arguments passed to the parent LLMService.
        """
        default_settings = self.Settings(
            model=DEFAULT_MODEL,
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            voice=None,
            language=None,
            thinking_level=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)
        if not assert_given(default_settings.model):
            raise ValueError("settings.model is required")

        super().__init__(settings=default_settings, **kwargs)

        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._ws_url = ws_url
        self._api_revision = api_revision
        self._keepalive = keepalive

        self._context: LLMContext | None = None
        self._interaction_id: str | None = None
        self._websocket: ClientConnection | None = None
        self._session_task: asyncio.Task | None = None
        self._keepalive_task: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self._started = False
        self._closing = False
        self._completed = asyncio.Event()
        self._last_audio_sent = 0.0
        self._last_video_sent: float | None = None
        self._warned_audio_dropped = False
        self._warned_tools_update = False
        self._warned_context_messages = False
        self._resampler = create_stream_resampler()

        # Transcripts by id: whose speech each one is and its final text so far.
        self._transcript_sources: dict[str, str] = {}
        self._transcript_text: dict[str, str] = {}
        self._model_turn: str | None = None
        self._model_turn_timer: asyncio.Task | None = None

        # Function calls awaiting a result: call id -> function name. Results
        # produced while no connection is attached wait for the next one.
        self._open_function_calls: dict[str, str] = {}
        self._pending_results: list[events.FunctionResultEvent] = []

        self._register_event_handler("on_interaction_created")

    @property
    def interaction_id(self) -> str | None:
        """The current interaction's id, once it has been created."""
        return self._interaction_id

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate usage metrics.

        Returns:
            False: the API reports usage in seconds, which is logged only.
        """
        return False

    @property
    def accepts_intermediate_function_call_results(self) -> bool:
        """The API takes one result per function call, so intermediate results are dropped."""
        return False

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """Recommend external turn strategies, resolved from the API's transcripts."""
        return LLMServiceMetadataFrame(
            service_name=self.name,
            user_turn_strategies=ExternalUserTurnStrategies(enable_interruptions=False),
        )

    #
    # lifecycle
    #

    async def stop(self, frame: EndFrame):
        """End the interaction gracefully and disconnect.

        Args:
            frame: The end frame triggering service shutdown.
        """
        await super().stop(frame)
        await self._close_model_turn()
        await self._complete_interaction(wait=True)
        await self._shutdown()

    async def cancel(self, frame: CancelFrame):
        """End the interaction without waiting and disconnect.

        Args:
            frame: The cancel frame triggering service cancellation.
        """
        await super().cancel(frame)
        await self._complete_interaction(wait=False)
        await self._shutdown()

    async def _update_settings(self, delta):
        """Store a settings delta; the API fixes settings when the interaction is created."""
        changed = await super()._update_settings(delta)
        self._warn_unhandled_updated_settings(changed)
        return changed

    #
    # frame processing
    #

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames from the pipeline.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            await self._handle_context(frame.context)
        elif isinstance(frame, InputAudioRawFrame):
            await self._send_user_audio(frame)
        elif isinstance(frame, InputImageRawFrame):
            await self._send_user_video(frame)
        elif isinstance(frame, LLMSetToolsFrame):
            self._sync_registered_tool_handlers(frame.tools)
            if self._started and not self._warned_tools_update:
                self._warned_tools_update = True
                logger.warning(
                    f"{self}: tools are declared when the interaction is created; "
                    "a change applies to the next interaction"
                )

        await self.push_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, delivering function call outcomes to the API on the way.

        Args:
            frame: The frame to push.
            direction: The direction of frame pushing.
        """
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, FunctionCallResultFrame):
                await self._handle_function_call_result(frame)
            elif isinstance(frame, FunctionCallCancelFrame):
                await self._handle_function_call_cancel(frame)
        await super().push_frame(frame, direction)

    async def _handle_context(self, context: LLMContext):
        """Keep the context, and create the interaction from the first one."""
        self._context = context
        if self._started or self._closing:
            return
        self._started = True
        self._session_task = self.create_task(self._run_session(), "session")

    #
    # interaction
    #

    def _headers(self) -> dict[str, str]:
        headers = {"x-goog-api-key": self._api_key}
        if self._api_revision:
            headers["api-revision"] = self._api_revision
        return headers

    def _uses_keepalive(self) -> bool:
        if self._keepalive is not None:
            return self._keepalive
        return "duplex" in str(assert_given(self._settings.model))

    def _maybe_apply_thinking_default(self, body: dict[str, Any]):
        """Send the model's lowest thinking level when none is configured.

        Applies the model's entry in ``_THINKING_DEFAULTS``.

        Args:
            body: The ``POST /interactions`` body (modified in place).
        """
        if "thinking_level" in body.get("generation_config", {}):
            return
        model = assert_given(self._settings.model) or ""
        thinking, _ = _thinking_default(model, levels_only=True)
        self._apply_thinking_default(
            body,
            model,
            {"generation_config": thinking} if thinking is not None else None,
            can_think=True,
            provider="Google",
            settings_fields="`thinking_level`",
        )

    async def _create_body(self) -> dict[str, Any]:
        """The ``POST /interactions`` body, from the settings and the context."""
        assert self._context is not None
        adapter = self.get_llm_adapter()
        system_instruction = assert_given(self._settings.system_instruction)
        messages = adapter.get_messages(self._context)
        if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
            content = messages[0].get("content")
            if not system_instruction and isinstance(content, str):
                system_instruction = content
            messages = messages[1:]
        if messages and not self._warned_context_messages:
            self._warned_context_messages = True
            logger.warning(
                f"{self}: the context's messages are not sent; only the system "
                "instruction and tools configure the interaction"
            )
        generation_config: dict[str, Any] = {
            "audio_config": {"input_stream": f"audio/pcm;rate={INPUT_SAMPLE_RATE}"},
        }
        thinking_level = assert_given(self._settings.thinking_level)
        if thinking_level:
            generation_config["thinking_level"] = thinking_level
        speech: dict[str, str] = {}
        if voice := assert_given(self._settings.voice):
            speech["voice"] = voice
        if language := assert_given(self._settings.language):
            speech["language"] = language
        if speech:
            generation_config["speech_config"] = [speech]

        body: dict[str, Any] = {
            "model": assert_given(self._settings.model),
            # Live interactions must not be stored.
            "store": False,
            "generation_config": generation_config,
        }
        # Applied after the settings, so a configured thinking level wins over
        # the low-latency default.
        self._maybe_apply_thinking_default(body)
        if system_instruction:
            body["system_instruction"] = system_instruction
        tools = adapter.from_standard_tools(self._context.tools)
        if is_given(tools) and tools:
            body["tools"] = tools
        return body

    async def _create_interaction(self) -> str:
        body = await self._create_body()
        timeout = aiohttp.ClientTimeout(total=_CREATE_TIMEOUT_SECS)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{self._base_url}/interactions", headers=self._headers(), json=body
            ) as response:
                text = await response.text()
                if response.status != 200:
                    raise RuntimeError(
                        f"creating the interaction failed (HTTP {response.status}): {text[:500]}"
                    )
                try:
                    data = await response.json(content_type=None)
                except ValueError as e:
                    raise RuntimeError("creating the interaction returned invalid JSON") from e
        interaction_id = data.get("id") if isinstance(data, dict) else None
        if not isinstance(interaction_id, str) or not interaction_id:
            raise RuntimeError("creating the interaction returned no id")
        return interaction_id

    async def _run_session(self):
        """Create the interaction and keep a connection to it until it ends."""
        try:
            self._interaction_id = await self._create_interaction()
            logger.debug(f"{self}: interaction {self._interaction_id} created")
            await self._call_event_handler("on_interaction_created", self._interaction_id)
            if self._uses_keepalive():
                self._keepalive_task = self.create_task(self._keepalive_loop(), "keepalive")
            failures = 0
            while not self._closing and not self._completed.is_set():
                reconnect_requested, healthy = await self._run_connection()
                if self._closing or self._completed.is_set():
                    return
                if reconnect_requested:
                    failures = 0
                    logger.debug(f"{self}: reconnecting to interaction {self._interaction_id}")
                    continue
                failures = 1 if healthy else failures + 1
                if failures > MAX_RECONNECTS:
                    raise RuntimeError("the connection was lost and reconnecting failed")
                logger.warning(f"{self}: connection lost; reconnecting (attempt {failures})")
                await asyncio.sleep(_RECONNECT_BACKOFF_SECS * failures)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if not self._closing:
                await self.push_error(
                    error_msg=f"Gemini Live Interactions: {e}",
                    exception=e,
                    force_treat_as_permanent=True,
                )

    async def _run_connection(self) -> tuple[bool, bool]:
        """Run one WebSocket connection to the interaction.

        Returns:
            Whether the server asked for a reconnection, and whether the
            connection was healthy: the server confirmed it with
            ``interaction.connected`` and it lasted ``MIN_HEALTHY_CONNECTION_SECS``.
        """
        try:
            websocket = await asyncio.wait_for(
                websocket_connect(self._ws_url, additional_headers=self._headers()),
                timeout=_CONNECT_TIMEOUT_SECS,
            )
        except Exception as e:
            logger.warning(f"{self}: connecting failed: {e}")
            return False, False
        assert self._interaction_id is not None
        self._websocket = websocket
        connected_at = time.monotonic()
        reconnect_requested = attached = False
        try:
            await self.send_client_event(events.ConnectEvent(id=self._interaction_id))
            reconnect_requested, attached = await self._receive_task_handler()
        finally:
            self._websocket = None
            # A new connection doesn't promise a new transcript start for a
            # reply in progress, so the open model turn is closed here.
            await self._close_model_turn()
            try:
                await websocket.close()
            except Exception:
                pass
        healthy = attached and time.monotonic() - connected_at >= MIN_HEALTHY_CONNECTION_SECS
        return reconnect_requested, healthy

    async def _receive_task_handler(self) -> tuple[bool, bool]:
        """Read server events until the connection closes.

        Returns:
            Whether the server asked for a reconnection before closing, and
            whether it confirmed the connection.
        """
        assert self._websocket is not None
        reconnect_requested = attached = False
        try:
            async for message in self._websocket:
                try:
                    parsed = events.parse_server_events(message)
                except ValueError as e:
                    logger.warning(f"{self}: ignoring unparseable server frame: {e}")
                    continue
                for evt in parsed:
                    if evt.event_type == "interaction.requires_reconnection":
                        reconnect_requested = True
                        continue
                    if evt.event_type == "interaction.connected":
                        attached = True
                        await self._send_pending_results()
                    await self._handle_server_event(evt)
                    if evt.event_type in events.TERMINAL_EVENT_TYPES:
                        self._completed.set()
                        return False, attached
        except ConnectionClosed as e:
            if not reconnect_requested and not self._closing:
                logger.warning(f"{self}: connection closed: {e}")
        if self._closing:
            # After interaction.complete the server may close the connection
            # without sending interaction.completed first; either way it ended.
            self._completed.set()
        return reconnect_requested, attached

    async def _complete_interaction(self, *, wait: bool):
        """Ask the server to end the interaction, so it stops billing (best effort)."""
        if self._closing:
            return
        self._closing = True
        if self._websocket is None or self._completed.is_set():
            return
        try:
            await self.send_client_event(events.CompleteEvent())
            if wait:
                await asyncio.wait_for(self._completed.wait(), timeout=_COMPLETE_TIMEOUT_SECS)
        except Exception as e:
            logger.debug(f"{self}: interaction completion not confirmed: {e}")

    async def _shutdown(self):
        self._closing = True
        for task in (self._keepalive_task, self._session_task):
            if task is not None:
                await self.cancel_task(task)
        self._keepalive_task = self._session_task = None
        websocket, self._websocket = self._websocket, None
        if websocket is not None:
            try:
                await websocket.close()
            except Exception:
                pass
        await self._close_model_turn()
        self._open_function_calls.clear()
        self._pending_results.clear()

    async def send_client_event(self, event: events.ClientEvent):
        """Send a client event to the Live Interactions API.

        Args:
            event: The client event to send.
        """
        websocket = self._websocket
        if websocket is None:
            self._hold_result(event)
            return
        try:
            async with self._send_lock:
                await websocket.send(event.model_dump_json(exclude_none=True))
        except ConnectionClosed:
            # The receive loop sees the close and reconnects.
            self._hold_result(event)

    def _hold_result(self, event: events.ClientEvent):
        """Keep a function result that couldn't be sent, for the next connection."""
        if isinstance(event, events.FunctionResultEvent) and not self._closing:
            self._pending_results.append(event)

    async def _send_pending_results(self):
        pending, self._pending_results = self._pending_results, []
        for event in pending:
            await self.send_client_event(event)

    #
    # input
    #

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        if self._websocket is None or self._closing:
            if self._started and not self._warned_audio_dropped:
                self._warned_audio_dropped = True
                logger.debug(f"{self}: dropping input audio while not connected")
            return
        audio = frame.audio
        if frame.sample_rate != INPUT_SAMPLE_RATE:
            audio = await self._resampler.resample(audio, frame.sample_rate, INPUT_SAMPLE_RATE)
        if audio:
            await self._send_audio(audio)

    async def _send_audio(self, pcm: bytes):
        await self.send_client_event(
            events.InputAudioAppendEvent(data=base64.b64encode(pcm).decode("ascii"))
        )
        self._last_audio_sent = time.monotonic()

    async def _keepalive_loop(self):
        """Send zero PCM whenever no input audio went out in the last tick."""
        while not self._closing:
            await asyncio.sleep(KEEPALIVE_SECS)
            if self._websocket is None:
                continue
            if time.monotonic() - self._last_audio_sent >= KEEPALIVE_SECS:
                await self._send_audio(_KEEPALIVE_CHUNK)

    async def _send_user_video(self, frame: InputImageRawFrame):
        if self._websocket is None or self._closing:
            return
        now = time.monotonic()
        if (
            self._last_video_sent is not None
            and now - self._last_video_sent < VIDEO_FRAME_INTERVAL_SECS
        ):
            return
        self._last_video_sent = now
        jpeg = await asyncio.to_thread(_encode_jpeg, frame)
        await self.send_client_event(
            events.InputVideoAppendEvent(
                mime_type="image/jpeg", data=base64.b64encode(jpeg).decode("ascii")
            )
        )

    #
    # server events
    #

    async def _handle_server_event(self, evt: events.ServerEvent):
        if isinstance(evt, events.OutputAudioAppendEvent):
            if evt.data:
                # The model's audio is a speech stream: the output transport
                # derives BotStarted/StoppedSpeakingFrame from the audio itself.
                await self.push_frame(
                    SpeechOutputAudioRawFrame(
                        audio=base64.b64decode(evt.data),
                        sample_rate=OUTPUT_SAMPLE_RATE,
                        num_channels=1,
                    )
                )
        elif isinstance(evt, events.TranscriptStartEvent):
            await self._handle_transcript_start(evt)
        elif isinstance(evt, events.TranscriptDeltaEvent):
            await self._handle_transcript_delta(evt)
        elif isinstance(evt, events.TranscriptStopEvent):
            await self._handle_transcript_stop(evt)
        elif isinstance(evt, events.FunctionCallEvent):
            await self._handle_function_call(evt)
        elif isinstance(evt, events.ErrorEvent):
            error = evt.error or events.ErrorDetails()
            await self.push_error(error_msg=f"Gemini Live Interactions error: {error.message}")
        elif isinstance(evt, events.StatusUpdateEvent):
            if evt.status in ("failed", "cancelled") and not self._closing:
                await self.push_error(
                    error_msg=f"Gemini Live Interactions: interaction {evt.status}",
                    force_treat_as_permanent=True,
                )
            elif evt.usage:
                logger.debug(f"{self}: usage {evt.usage}")
        elif isinstance(evt, events.TerminalEvent):
            logger.debug(f"{self}: {evt.event_type} (usage: {evt.usage})")
        elif evt.event_type == "output.interrupted":
            await self._handle_interrupted()
        else:
            # interaction.connected, output.audio.start/stop, step.*, and others.
            logger.trace(f"{self}: {evt.event_type}")

    async def _handle_interrupted(self):
        """The user barged in (``gemini-live-1`` only): drop the queued reply audio."""
        await self.broadcast_interruption()
        await self._close_model_turn()

    #
    # transcripts
    #

    async def _handle_transcript_start(self, evt: events.TranscriptStartEvent):
        transcript_id = evt.transcript_id or ""
        source = evt.source or "model"
        self._transcript_sources[transcript_id] = source
        self._transcript_text[transcript_id] = ""
        if source == "user":
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
            return
        await self._close_model_turn()
        self._model_turn = transcript_id
        await self._push_frames(LLMFullResponseStartFrame(), TTSStartedFrame())
        await self._restart_model_turn_timer(transcript_id)

    async def _handle_transcript_delta(self, evt: events.TranscriptDeltaEvent):
        transcript_id = evt.transcript_id or ""
        text = evt.text or ""
        if not text:
            return
        source = self._transcript_sources.get(transcript_id, "model")
        final = evt.transcription_type != "interim"
        if source == "user":
            so_far = self._transcript_text.get(transcript_id, "")
            if final:
                so_far += text
                self._transcript_text[transcript_id] = so_far
            shown = so_far if final else so_far + text
            if shown.strip():
                await self.push_frame(
                    InterimTranscriptionFrame(shown, "", time_now_iso8601(), result=evt),
                    FrameDirection.UPSTREAM,
                )
            return
        if self._model_turn != transcript_id:
            return
        await self._restart_model_turn_timer(transcript_id)
        if final:
            # RTVI relies on LLMTextFrames for its "bot-llm-text" event, but the
            # assistant aggregator records the TTSTextFrame.
            llm_text_frame = LLMTextFrame(text)
            llm_text_frame.append_to_context = False
            tts_text_frame = TTSTextFrame(text, text_type=TextType.SENTENCE)
            tts_text_frame.includes_inter_frame_spaces = True
            await self._push_frames(llm_text_frame, tts_text_frame)

    async def _handle_transcript_stop(self, evt: events.TranscriptStopEvent):
        transcript_id = evt.transcript_id or ""
        source = self._transcript_sources.pop(transcript_id, "model")
        text = self._transcript_text.pop(transcript_id, "")
        if source == "user":
            if text.strip():
                await self.push_frame(
                    TranscriptionFrame(text, "", time_now_iso8601(), result=evt),
                    FrameDirection.UPSTREAM,
                )
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
            return
        if self._model_turn == transcript_id:
            await self._close_model_turn()

    async def _push_frames(self, *frames: Frame):
        for frame in frames:
            await self.push_frame(frame)

    async def _restart_model_turn_timer(self, transcript_id: str):
        if self._model_turn_timer is not None:
            await self.cancel_task(self._model_turn_timer)
        self._model_turn_timer = self.create_task(
            self._close_model_turn_after_gap(transcript_id), "model-turn-gap"
        )

    async def _close_model_turn_after_gap(self, transcript_id: str):
        await asyncio.sleep(TURN_GAP_SECS)
        if self._model_turn == transcript_id:
            # Running inside the timer, so it must not cancel itself.
            self._model_turn_timer = None
            self._transcript_sources.pop(transcript_id, None)
            self._transcript_text.pop(transcript_id, None)
            await self._close_model_turn()

    async def _close_model_turn(self):
        """Close the open model turn, if any, queueing its end frames."""
        if self._model_turn is None:
            return
        self._model_turn = None
        timer, self._model_turn_timer = self._model_turn_timer, None
        if timer is not None and timer is not asyncio.current_task():
            await self.cancel_task(timer)
        await self._push_frames(TTSStoppedFrame(), LLMFullResponseEndFrame())

    #
    # function calling
    #

    async def _handle_function_call(self, evt: events.FunctionCallEvent):
        if not evt.call_id or not evt.name:
            logger.warning(f"{self}: function call without call_id or name: {evt}")
            return
        if evt.call_id in self._open_function_calls:
            logger.warning(f"{self}: function call {evt.call_id} already in progress, skipping")
            return
        self._open_function_calls[evt.call_id] = evt.name
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    context=self._context,
                    tool_call_id=evt.call_id,
                    function_name=evt.name,
                    arguments=evt.arguments or {},
                )
            ]
        )

    async def _handle_function_call_result(self, frame: FunctionCallResultFrame):
        if frame.tool_call_id not in self._open_function_calls:
            return
        is_final = frame.properties.is_final if frame.properties else True
        if not is_final:
            logger.warning(
                f"{self}: the API takes one result per function call; dropping the "
                f"intermediate result for {frame.function_name}:{frame.tool_call_id}"
            )
            return
        name = self._open_function_calls.pop(frame.tool_call_id)
        result = frame.result if frame.result is not None else "COMPLETED"
        await self.send_client_event(
            events.FunctionResultEvent(
                call_id=frame.tool_call_id,
                name=name,
                result=GeminiLLMAdapter.to_function_response_dict(result),
            )
        )

    async def _handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        name = self._open_function_calls.pop(frame.tool_call_id, None)
        if name is None:
            return
        await self.send_client_event(
            events.FunctionResultEvent(
                call_id=frame.tool_call_id,
                name=name,
                is_error=True,
                result={"error": "The function call was cancelled before it produced a result."},
            )
        )


def _encode_jpeg(frame: InputImageRawFrame) -> bytes:
    buffer = io.BytesIO()
    image = Image.frombytes(frame.format or "RGB", frame.size, frame.image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()
