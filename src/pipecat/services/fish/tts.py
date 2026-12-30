#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Fish Audio text-to-speech service implementation.

This module provides integration with Fish Audio's real-time TTS WebSocket API
for streaming text-to-speech synthesis with customizable voice parameters.
"""

import asyncio
import re
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

from loguru import logger
from pydantic import BaseModel

from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter
from pipecat.adapters.tts.services.fish_adapter import (
    FishAudioPairedTagExpressionAdapter,
    FishAudioS2ExpressionAdapter,
)
from pipecat.frames.frames import (
    AggregatedTextFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.fish._user_agent import USER_AGENT
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import WebsocketTTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import deprecated
from pipecat.utils.string import UNSPACED_SCRIPT_CHAR_RE
from pipecat.utils.text.alnum_utils import alnum_only, has_alnum
from pipecat.utils.time import nanoseconds_to_seconds, seconds_to_nanoseconds
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

try:
    import ormsgpack
    from websockets.protocol import State
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Fish Audio, you need to `uv add "pipecat-ai[fish]"`.')
    raise ImportError(f"Missing module: {e}") from e

# FishAudio supports various output formats
FishAudioOutputFormat = Literal["opus", "mp3", "pcm", "wav"]

# The markup the expression adapters write for a tag such as ``[laughing]``.
_ADAPTER_TAG_RE = re.compile(r"<tag ([^<>]+)/>")
# Any markup, such as ``</whisper>``, with the space an adapter puts after its tags.
_MARKUP_RE = re.compile(rf"{_ADAPTER_TAG_RE.pattern}\s*|</?[A-Za-z][^<>]*>")
# A tag the LLM wrote itself, such as ``[laughing]``, performed rather than spoken.
_TAG = r"\[[^\[\]]+\]"
# A letter of a script written without spaces, with the marks after it.
_UNSPACED_LETTER = rf"{UNSPACED_SCRIPT_CHAR_RE.pattern}[^\w\s\[]*"
# The words of a text sent to Fish: a letter of a script written without spaces, or
# whatever stands between spaces, with the tags that touch it.
_WORD_RE = re.compile(rf"{_UNSPACED_LETTER}|(?:{_TAG}|(?!{_UNSPACED_LETTER})\S)+")
# A Markdown link, which S3 models read as its text and other models as its address.
# The text can hold a tag, as in the citation ``[[1]](https://example.com)``.
_LINK_RE = re.compile(rf"\[((?:{_TAG}|[^\[\]])*)\]\((?:https?://|www\.|mailto:)\S*\)")


@dataclass
class _FishSession:
    """The Fish Audio session that speaks one audio context, from ``start`` to ``finish``.

    Parameters:
        context_id: The audio context the session's audio and words belong to.
        reads_link_text: Whether the model reads a Markdown link's text rather than
            its address.
        stopped: Whether ``stop`` was sent, after which the session takes no more text.
        finished: Set once the session's audio context has ended, so text that
            follows can open one.
        unspoken_text: The text sent whose words aren't reported yet, without its
            markup.
        letters_ahead: How many letters and digits of the words already reported
            Fish has still to report.
        chunk_seq: The chunk of text Fish last reported pieces of.
        chunk_piece_count: How many of that chunk's pieces Fish has reported.
        last_start: When the last word reported starts, in seconds from the
            session's first audio.
        spoken_until: When the last piece reported ends, in seconds from the
            session's first audio.
        audio_end_pts: When all the audio received so far will have played.
        paused_secs: How long the audio has run out for, waiting for more.
    """

    context_id: str
    reads_link_text: bool
    stopped: bool = False
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    unspoken_text: str = ""
    letters_ahead: int = 0
    chunk_seq: int | None = None
    chunk_piece_count: int = 0
    last_start: float = 0.0
    spoken_until: float = 0.0
    audio_end_pts: int | None = None
    paused_secs: float = 0.0

    def spoken_words(self, message: dict[str, Any]) -> list[tuple[str, float]]:
        """Read the words whose speech an audio message is the first to report.

        Fish reports every letter and digit it speaks, in pieces that aren't
        always whole words: ``$42.50`` comes as ``42`` and ``50``. So each word is
        reported as it was sent, at the time of its first piece, and the letters
        are counted to tell which pieces it covers. Tags aren't reported, except
        inside round parentheses, where the words after them come out too early.

        A message repeats all the pieces of its chunk so far. Fish corrects some
        times once it has synthesized the whole chunk, but a word may be playing
        by then, so it keeps the first time reported. A corrected time can be
        earlier than the last word's, and the transport orders words by time, so
        no word is timed before the one it follows.

        Args:
            message: An audio message with an alignment.

        Returns:
            Each word with its start, in seconds from the session's first audio.
        """
        if message["chunk_seq"] != self.chunk_seq:
            self.chunk_seq = message["chunk_seq"]
            self.chunk_piece_count = 0
        pieces = message["alignment"]["segments"]
        chunk_start = message["chunk_audio_offset_sec"] + self.paused_secs
        word_times = []
        for piece in pieces[self.chunk_piece_count :]:
            self.letters_ahead -= len(alnum_only(piece["text"]))
            while self.letters_ahead < 0 and (match := _WORD_RE.search(self.unspoken_text)):
                self.unspoken_text = self.unspoken_text[match.end() :]
                word = match.group()
                self.letters_ahead += self._letter_count(word)
                self.last_start = max(self.last_start, chunk_start + piece["start"])
                word_times.append((word, self.last_start))
            self.spoken_until = max(self.spoken_until, chunk_start + piece["end"])
        self.chunk_piece_count = len(pieces)
        return word_times

    def _letter_count(self, word: str) -> int:
        """Count the letters and digits of a word that Fish reports."""
        if self.reads_link_text:
            word = _LINK_RE.sub(r"\1", word)
        without_tags = re.sub(_TAG, "", word)
        return len(alnum_only(without_tags))

    def unreported_words(self) -> list[tuple[str, float]]:
        """The words Fish finished without reporting.

        They are the tags no word follows, such as a last ``[laughing]``, and the
        words of a chunk Fish sent no alignment for.

        Returns:
            Each word, timed at the end of the last one reported.
        """
        word_times = []
        for word in _WORD_RE.findall(self.unspoken_text):
            # A tag has letters too. A dash or an emoji isn't heard.
            if has_alnum(word):
                word_times.append((word, self.spoken_until))
        return word_times


@dataclass
class FishAudioTTSSettings(TTSSettings):
    """Settings for FishAudioTTSService.

    Parameters:
        language: BCP-47 tag of the text, such as ``en`` or ``es-MX``. Fish Audio uses it
            to spell out numbers, dates, units and symbols and to time the words; it does
            not change the voice. Unset detects the language of each chunk.
        latency: Latency mode ("low", "normal" or "balanced"). Defaults to "balanced".
            With "normal", an interruption early in a long sentence can leave that
            sentence out of the LLM context, because Fish Audio can send its audio
            before its word times.
        normalize: Whether to spell out numbers, dates, units and symbols before
            speaking them. Defaults to True.
        temperature: Controls randomness in speech generation (0.0-1.0). No effect
            on S3 models.
        top_p: Controls diversity via nucleus sampling (0.0-1.0). No effect on S3
            models.
        repetition_penalty: Penalty for repeated sounds; values above 1.0 reduce
            them. No effect on S3 models.
        prosody_speed: Speech speed multiplier (0.5-2.0). Defaults to 1.0.
        prosody_volume: Volume adjustment in dB (-20 to 20). Defaults to 0.
        prosody_normalize_loudness: Whether to normalize output loudness for a more
            consistent perceived volume. Off unless set.
        chunk_length: Text segment size for processing (100-300). No effect on S3
            models.
        min_chunk_length: Minimum characters before splitting into a new chunk
            (0-100). No effect on S3 models.
        condition_on_previous_chunks: Whether to use previously generated audio as
            context, for voice consistency across chunks.
        pronunciation_dictionary: Up to 3 dictionaries, each a saved one,
            ``{"id": ..., "version": ...}``, or inline rules, ``{"items": [...]}``.
            An alias longer than its word makes the words after it be reported
            early. Phoneme rules don't.
    """

    latency: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    normalize: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    temperature: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    top_p: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    repetition_penalty: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    prosody_speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    prosody_volume: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    prosody_normalize_loudness: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    chunk_length: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    min_chunk_length: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    condition_on_previous_chunks: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    pronunciation_dictionary: list[dict[str, Any]] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )

    @classmethod
    def from_mapping(cls, settings: Mapping[str, Any]) -> Self:
        """Construct settings from a plain dict, destructuring legacy nested ``prosody``."""
        flat = dict(settings)
        nested = flat.pop("prosody", None)
        if isinstance(nested, dict):
            # Keys missing from the nested dict stay unset in the delta.
            for key, name in (
                ("speed", "prosody_speed"),
                ("volume", "prosody_volume"),
                ("normalize_loudness", "prosody_normalize_loudness"),
            ):
                if key in nested:
                    flat.setdefault(name, nested[key])
        return super().from_mapping(flat)


class FishAudioTTSService(WebsocketTTSService):
    """Fish Audio text-to-speech service with WebSocket streaming.

    Provides real-time text-to-speech synthesis using Fish Audio's WebSocket API.
    Supports various audio formats, customizable prosody controls, and streaming
    audio generation with interruption handling. Words are reported as they are
    spoken, so an interrupted reply keeps what was heard. After a price, date or
    URL, Fish Audio can time words early until the sentence ends, so a reply
    interrupted there can keep a few words more.

    One connection serves the whole conversation, and each audio context is a
    Fish Audio session on it. A session counts toward the account's concurrency
    limit until it finishes, and the idle connection between sessions doesn't.
    Fish Audio has no message to cancel a session, so an interruption reconnects
    when the reply's audio is still being generated.

    Uses the ``s3-pro`` model by default. Set ``Settings(model=...)`` to use
    another Fish Audio model, such as ``s2.1-pro`` or ``drama-3``.
    """

    Settings = FishAudioTTSSettings
    _settings: Settings

    @deprecated(
        "`FishAudioTTSService.InputParams` is deprecated since 0.0.105 and will be removed in "
        "2.0.0. Use `FishAudioTTSService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Input parameters for Fish Audio TTS configuration.

        .. deprecated:: 0.0.105
            Use ``settings=FishAudioTTSService.Settings(...)`` instead.
            Will be removed in 2.0.0.

        Parameters:
            language: Language for synthesis. Defaults to English.
            latency: Latency mode ("normal" or "balanced"). Defaults to "normal".
            normalize: Whether to normalize audio output. Defaults to True.
            prosody_speed: Speech speed multiplier (0.5-2.0). Defaults to 1.0.
            prosody_volume: Volume adjustment in dB. Defaults to 0.
        """

        language: Language | None = Language.EN
        latency: str | None = "normal"  # "normal" or "balanced"
        normalize: bool | None = True
        prosody_speed: float | None = 1.0  # Speech speed (0.5-2.0)
        prosody_volume: int | None = 0  # Volume adjustment in dB

    def __init__(
        self,
        *,
        api_key: str,
        reference_id: str | None = None,  # This is the voice ID
        model_id: str | None = None,
        output_format: FishAudioOutputFormat = "pcm",
        sample_rate: int | None = None,
        params: InputParams | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Fish Audio TTS service.

        Args:
            api_key: Fish Audio API key for authentication.
            reference_id: Reference ID of the voice model to use for synthesis.

                .. deprecated:: 0.0.105
                    Use ``settings=FishAudioTTSService.Settings(voice=...)`` instead.
                    Will be removed in 2.0.0.

            model_id: Specify which Fish Audio TTS model to use (e.g. "s3-pro" or "drama-3").

                .. deprecated:: 0.0.105
                    Use ``settings=FishAudioTTSService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            output_format: Has no effect: Fish Audio is always asked for "pcm",
                since audio frames carry raw samples.
            sample_rate: Audio sample rate in Hz: 8000, 16000, 24000, 32000 or
                44100. If None, uses the pipeline's output rate.
            params: Additional input parameters for voice customization.

                .. deprecated:: 0.0.105
                    Use ``settings=FishAudioTTSService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional arguments passed to the parent service.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="s3-pro",
            voice=None,
            language=None,
            latency="balanced",
            normalize=True,
            temperature=None,
            top_p=None,
            repetition_penalty=None,
            prosody_speed=1.0,
            prosody_volume=0,
            prosody_normalize_loudness=None,
            chunk_length=None,
            min_chunk_length=None,
            condition_on_previous_chunks=None,
            pronunciation_dictionary=None,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if reference_id is not None:
            self._warn_init_param_moved_to_settings("reference_id", "voice")
            default_settings.voice = reference_id
        if model_id is not None:
            self._warn_init_param_moved_to_settings("model_id", "model")
            default_settings.model = model_id

        # 3. Apply params overrides — only if settings not provided
        if params is not None:
            self._warn_init_param_moved_to_settings("params")
            if not settings:
                if params.latency is not None:
                    default_settings.latency = params.latency
                if params.normalize is not None:
                    default_settings.normalize = params.normalize
                if params.prosody_speed is not None:
                    default_settings.prosody_speed = params.prosody_speed
                if params.prosody_volume is not None:
                    default_settings.prosody_volume = params.prosody_volume

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        # Fish Audio's finish message ends each audio context, so this only ends
        # the one of a session that stalls. It is longer than the default because
        # the first audio can take over 10 seconds, and audio that arrives after
        # the timeout is dropped.
        kwargs.setdefault("stop_frame_timeout_s", 15.0)

        super().__init__(
            push_text_frames=False,
            push_stop_frames=True,
            push_start_frame=True,
            pause_frame_processing=True,
            sample_rate=sample_rate,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._base_url = "wss://api.fish.audio/v1/tts/live/with-timestamp"
        self._s2_expression_adapter = FishAudioS2ExpressionAdapter()
        self._paired_tag_expression_adapter = FishAudioPairedTagExpressionAdapter()
        self._websocket = None
        self._connect_lock = asyncio.Lock()
        self._receive_task = None
        # The session that is open on the connection, if any.
        self._session: _FishSession | None = None
        # The last session that Fish ended, whose audio context may still be open.
        self._ended_session: _FishSession | None = None

        self._fish_sample_rate = 0  # Set in start()
        if output_format != "pcm":
            logger.warning(f"{self}: output_format {output_format!r} is ignored, using 'pcm'")

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Fish Audio service supports metrics generation.
        """
        return True

    def get_expression_adapter(self) -> BaseExpressionAdapter:
        """The adapter for the model: paired tags on S3 and Drama 3, bracket tags on S2.

        Returns:
            The expression adapter for the current model.
        """
        model = self._settings.model
        if isinstance(model, str) and model.startswith(("s3", "drama-3")):
            return self._paired_tag_expression_adapter
        if isinstance(model, str) and model.startswith("s2"):
            return self._s2_expression_adapter
        return super().get_expression_adapter()

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta to the text that follows.

        Text already sent is spoken with the settings it was sent with. The next
        text starts a session with the new ones, on a new connection if the
        model changed.

        Args:
            delta: A :class:`TTSSettings` (or ``FishAudioTTSService.Settings``) delta.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        changed = await super()._update_settings(delta)

        if changed:
            await self._finish_session()
        if "model" in changed:
            await self._disconnect()
            await self._connect()

        return changed

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._fish_sample_rate = self.sample_rate
        await self._connect()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process a frame, reconnecting once an interruption has been passed on.

        The reply plays until the interruption reaches the transport, so the
        interruption doesn't wait for the reconnect.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            session = self._session
            if session and session.finished.is_set():
                await self._drop_session()

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, timing the start and end of a reply along with its words.

        The transport releases timed frames by the clock, and the others when the
        audio before them has played. If only the words were timed, a short reply
        that waits behind another could be over before its start is released, and
        would be missing from the LLM context. Text that isn't spoken is timed too,
        so it keeps its place between spoken replies.

        Args:
            frame: The frame to push.
            direction: The direction to push the frame.
        """
        is_reply_boundary = isinstance(
            frame, (LLMFullResponseStartFrame, LLMFullResponseEndFrame, TTSStartedFrame)
        )
        is_unspoken_text = isinstance(frame, AggregatedTextFrame) and frame.skip_tts
        if (is_reply_boundary or is_unspoken_text) and frame.pts is None:
            now = self.get_clock().get_time()
            frame.pts = self._word_timestamp_tracker.baseline(now)
        await super().push_frame(frame, direction)

    async def _connect(self):
        await super()._connect()

        await self._connect_websocket()

        if self._websocket:
            self._start_receive_task()

    async def _disconnect(self):
        await super()._disconnect()

        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        await self._disconnect_websocket()

    async def _close_connection_contexts(self):
        """End the audio contexts of a connection that is being replaced.

        When it dropped, only the last session's audio context was on it, and the
        receive loop has ended that one. Text waiting for that session is spoken on
        the new connection.
        """
        if not self._reconnect_in_progress:
            await super()._close_connection_contexts()
            return
        session = self._ended_session
        if session and self._turn_context_id == session.context_id:
            self._turn_context_id = None
            self._turn_context_id = self.create_context_id()

    async def _connect_websocket(self):
        # The next text can find the connection closed while an interruption reopens it.
        async with self._connect_lock:
            try:
                if self._websocket and self._websocket.state is State.OPEN:
                    return

                logger.debug("Connecting to Fish Audio")
                headers = {"Authorization": f"Bearer {self._api_key}"}
                model = assert_given(self._settings.model)
                if model is not None:
                    headers["model"] = model
                # With latency="normal", Fish sends a long sentence's audio in a few
                # large messages, which can exceed the websockets default of 1 MiB.
                self._websocket = await self._websocket_connect(
                    self._base_url,
                    additional_headers=headers,
                    user_agent_header=USER_AGENT,
                    max_size=16 * 1024 * 1024,
                )

                await self._call_event_handler("on_connected")
            except Exception as e:
                await self.push_error(error_msg=f"Unknown error occurred: {e}", exception=e)
                self._websocket = None
                await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect_websocket(self):
        try:
            await self.stop_all_metrics()
            if self._websocket:
                logger.debug("Disconnecting from Fish Audio")
                await self._websocket.close()
        except Exception as e:
            await self.push_error(error_msg=f"Unknown error occurred: {e}", exception=e)
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _start_session(self, context_id: str) -> _FishSession:
        """Start the session that speaks an audio context, with the current settings."""
        request: dict[str, Any] = {
            "text": "",
            "sample_rate": self._fish_sample_rate,
            "format": "pcm",
            "prosody": {},
            "reference_id": self._settings.voice,
        }
        # Fish applies its own defaults to whatever the request leaves out.
        for name in ("speed", "volume", "normalize_loudness"):
            value = getattr(self._settings, f"prosody_{name}")
            if value is not None:
                request["prosody"][name] = value
        for name in (
            "latency",
            "normalize",
            "temperature",
            "top_p",
            "repetition_penalty",
            "chunk_length",
            "min_chunk_length",
            "condition_on_previous_chunks",
            "pronunciation_dictionary",
        ):
            value = getattr(self._settings, name)
            if value is not None:
                request[name] = value

        if self._settings.language is not None:
            request["language"] = str(self._settings.language)

        await self._send_event("start", request=request)
        model = self._settings.model
        reads_link_text = isinstance(model, str) and model.startswith("s3")
        session = _FishSession(context_id, reads_link_text)
        self._session = session
        return session

    async def _finish_session(self):
        """Stop the open session, if any, and wait for the rest of its audio.

        Fish refuses a session started before the last one has finished, and
        ends that one too.
        """
        session = self._session
        if not session:
            return
        if not session.stopped:
            # With streamed tokens the last sentence is still open, and an open
            # sentence is dropped with its words when its audio context ends.
            frames = await self._aggregated_frame_sequencer.finalize(session.context_id)
            await self._push_sequencer_frames(frames, session.context_id)
        await self.flush_audio(session.context_id)
        await session.finished.wait()
        if self._session is session:
            # Its audio context ended first, so what Fish still sends isn't heard.
            await self._drop_session()

    async def _drop_session(self):
        """End the open session without the rest of its audio, by reconnecting.

        Fish has no message that cancels a session. The other audio contexts
        aren't on the connection yet, so they stay open, and the next one waits
        for the new connection.
        """
        self._session = None
        # This aborts the connection, so text that follows waits for the new one.
        self._websocket = None
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._call_event_handler("on_disconnected")
        await self._connect()

    async def _end_session(self):
        """Close the audio context of a session that sends no more audio."""
        session = self._session
        self._session = None
        if not session:
            return
        if self.audio_context_available(session.context_id):
            self._ended_session = session
            await self.remove_audio_context(session.context_id)
        else:
            session.finished.set()

    def _playing_session(self, context_id: str) -> _FishSession | None:
        """Get the session, open or ended, whose audio context hasn't ended yet."""
        for session in (self._ended_session, self._session):
            if session and session.context_id == context_id and not session.finished.is_set():
                return session
        return None

    async def _send_event(self, event: str, **fields: Any):
        """Send a message to Fish Audio."""
        message = {"event": event, **fields}
        await self._get_websocket().send(ormsgpack.packb(message))

    async def flush_audio(self, context_id: str | None = None):
        """Tell Fish Audio that an audio context has no more text to speak.

        Args:
            context_id: The audio context. If None, the one being synthesized.
        """
        session = self._session
        if not session or session.stopped or context_id not in (None, session.context_id):
            return
        if not self._websocket or self._websocket.state is State.CLOSED:
            return
        session.stopped = True
        await self._send_event("stop")

    def _get_websocket(self):
        if self._websocket:
            return self._websocket
        raise Exception("Websocket not connected")

    async def on_audio_context_interrupted(self, context_id: str):
        """Let the next session start.

        If Fish hasn't finished this one, it is dropped once the interruption has
        been passed on.

        Args:
            context_id: The interrupted context's ID.
        """
        await self.stop_all_metrics()
        await super().on_audio_context_interrupted(context_id)
        session = self._playing_session(context_id)
        if session:
            session.finished.set()

    async def on_audio_context_completed(self, context_id: str):
        """Let the next session start, and stop this one if Fish hasn't finished it.

        Word times count from the start of an audio context, so text that comes
        after a context went quiet needs a session of its own. It doesn't wait for
        this one, which may have stalled.

        Args:
            context_id: The audio context that ended.
        """
        session = self._playing_session(context_id)
        if session:
            session.finished.set()
            if session.audio_end_pts is not None:
                # The next context's words are timed from the end of this one's
                # audio, which goes on after its last word.
                self._word_timestamp_tracker.last_end_pts = session.audio_end_pts
        await self.flush_audio(context_id)
        await super().on_audio_context_completed(context_id)

    async def _receive_messages(self):
        try:
            async for message in self._get_websocket():
                if isinstance(message, bytes):
                    await self._handle_message(ormsgpack.unpackb(message))
        finally:
            # A session doesn't outlive its connection.
            await self._end_session()

    async def _handle_message(self, msg: dict[str, Any]):
        """Handle a message from Fish Audio."""
        event = msg["event"]
        if event == "audio":
            await self._handle_audio(msg)
        elif event == "finish":
            if msg["reason"] == "error":
                await self.push_error(error_msg=f"Fish Audio error: {msg.get('message')}")
            elif self._session:
                await self._add_session_words(
                    self._session, self._session.unreported_words(), self._session.unspoken_text
                )
            await self._end_session()
        elif event == "error":
            # Fish ended the session, and sends no finish for it.
            await self.push_error(error_msg=f"Fish Audio error: {msg.get('error')}")
            await self._end_session()

    async def _handle_audio(self, msg: dict[str, Any]):
        """Queue a message's audio and the words it is the first to report."""
        session = self._session
        if not session:
            return
        if msg["audio"]:
            frame = TTSAudioRawFrame(
                msg["audio"], self.sample_rate, 1, context_id=session.context_id
            )
            await self.append_to_audio_context(session.context_id, frame)
            self._follow_playback(session, frame)
        if msg.get("alignment"):
            await self._add_session_words(session, session.spoken_words(msg), msg["content"])

    def _follow_playback(self, session: _FishSession, frame: TTSAudioRawFrame):
        """Note when a session's audio will have played, now that a frame of it arrived.

        The audio runs out while the LLM pauses inside a reply. What arrives next
        is heard that much later than Fish's times say, and so are its words.
        """
        now = self.get_clock().get_time()
        if session.audio_end_pts is None:
            session.audio_end_pts = self._word_timestamp_tracker.baseline(now)
        elif session.audio_end_pts < now:
            session.paused_secs += nanoseconds_to_seconds(now - session.audio_end_pts)
            session.audio_end_pts = now
        seconds = len(frame.audio) / (2 * frame.num_channels * frame.sample_rate)
        session.audio_end_pts += seconds_to_nanoseconds(seconds)

    async def _add_session_words(
        self, session: _FishSession, word_times: list[tuple[str, float]], text: str
    ):
        """Report words of a text, which carry its spacing if its script has no spaces."""
        is_unspaced = UNSPACED_SCRIPT_CHAR_RE.search(text) is not None
        await self.add_word_timestamps(
            word_times, session.context_id, includes_inter_frame_spaces=is_unspaced
        )

    async def _register_spoken_text(
        self, src_frame: AggregatedTextFrame, text: str, context_id: str
    ):
        """Track the text without its markup, which Fish doesn't report."""
        words = _MARKUP_RE.sub("", text)
        await super()._register_spoken_text(src_frame, words, context_id)

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Generate speech from text using Fish Audio's streaming API.

        Args:
            text: The text to synthesize into speech.
            context_id: The context ID for tracking audio frames.

        Yields:
            Frame: Audio frames and control frames for the synthesized speech.
        """
        try:
            if self._session and (self._session.stopped or self._session.context_id != context_id):
                await self._finish_session()
                # The connection can drop during the wait.
                await self._prepare_to_speak()

            try:
                session = self._session
                if not session:
                    session = await self._start_session(context_id)
                fish_text = text
                if not self._is_streaming_tokens:
                    # Keeps a sentence apart from the next one.
                    fish_text += " "
                session.unspoken_text += _MARKUP_RE.sub("", fish_text)
                await self._send_event("text", text=_ADAPTER_TAG_RE.sub(r"[\1]", fish_text))
                # A flush inside a sentence would break it up.
                if not self._is_streaming_tokens:
                    await self._send_event("flush")
                await self.start_tts_usage_metrics(text)
            except Exception as e:
                yield ErrorFrame(error=f"Unknown error occurred: {e}")
                yield TTSStoppedFrame(context_id=context_id)
                await self._disconnect()
                await self._connect()

            yield None

        except Exception as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}")
