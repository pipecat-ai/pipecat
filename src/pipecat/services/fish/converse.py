#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Fish Audio Converse: one voice that hears the user and speaks the LLM's replies.

Fish Audio's Duplex API listens, decides when the user's turn ends and when the
user takes the floor from the bot, and speaks, all in one session. The
pipeline's own LLM writes the replies.
"""

import asyncio
import re
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from loguru import logger

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMAssistantPushAggregationFrame,
    LLMFullResponseStartFrame,
    LLMMessagesTransformFrame,
    OutputAudioRawFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    STTMetadataFrame,
    SystemFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserBackchannelFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContextMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.fish._user_agent import USER_AGENT
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import STTService, WebsocketSTTService
from pipecat.services.tts_service import TextAggregationMode, TTSContext, TTSService
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.turns.eager_end_of_turn_mixin import EagerEndOfTurnSTTServiceMixin
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.errors import extract_http_status_code
from pipecat.utils.string import UNSPACED_SCRIPT_CHAR_RE
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt, traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

try:
    import ormsgpack
    from websockets.exceptions import ConnectionClosed
    from websockets.protocol import State
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Fish Audio, you need to `uv add "pipecat-ai[fish]"`.')
    raise ImportError(f"Missing module: {e}") from e

_SAMPLE_RATES = (8000, 16000, 24000, 44100, 48000)

_LANGUAGES = {
    Language.DE: "de",
    Language.EN: "en",
    Language.ES: "es",
    Language.FR: "fr",
    Language.JA: "ja",
    Language.KO: "ko",
    Language.PT: "pt",
    Language.ZH: "zh",
}

# The HTTP statuses that mean the same as the codes a refused session closes with.
_CLOSE_CODE_STATUSES = {4002: 402, 4400: 400, 4429: 429, 4500: 500}

_SESSION_START_TIMEOUT_S = 10.0

# Silence played ahead of the voice, so audio arriving late leaves no gap in it.
# Fish Audio is told about it, to know which words the user has heard.
_PLAYOUT_CUSHION_S = 0.2

# How long the voice's own sounds, such as a breath, are followed for.
_OWN_SOUND_TAIL_S = 0.3

# Silence after the last words of a reply that means the voice is done with it.
_REPLY_TAIL_S = 0.2

# How long the user's turn waits for the context to show what they interrupted. The
# output transport finishes the audio chunk it is writing first, by default 40 ms.
# Without an assistant aggregator nothing is stored, and the wait takes this long.
_CONTEXT_TIMEOUT_S = 0.2

# How far the user's audio may fall behind real time before silence fills in.
_CALLER_AUDIO_GAP_S = 0.1

# Fish Audio takes at most 4096 bytes in a message, and a character is up to 4.
_MAX_TEXT_CHARS = 1000

# A reply with no audio for this long is given up. Fish Audio holds a reply for up
# to 15 seconds while the user talks, which the default of 3 seconds would drop.
_REPLY_TIMEOUT_S = 20.0

# Runs of text without a space or a break, the way Chinese and Japanese mark one.
_WORDS = re.compile(r"[^\s、。，！？]+")

# Text that takes several words to say without a space: Chinese, Japanese, Thai and
# numbers. A run of it longer than this is more than the last word.
_SEVERAL_WORDS = re.compile(rf"\d|{UNSPACED_SCRIPT_CHAR_RE.pattern}")
_LAST_WORD_CHARS = 8


class FishAudioConverseError(Exception):
    """Fish Audio refused to start a session."""

    def __init__(self, message: str, status_code: int | None):
        """Initialize the error.

        Args:
            message: Why the session was refused.
            status_code: The HTTP status that means the same, so the error is
                classified like a refused HTTP request.
        """
        super().__init__(message)
        self.status_code = status_code


@dataclass
class FishAudioConverseSTTSettings(STTSettings):
    """Settings for what Fish Audio Converse hears.

    Parameters:
        keyterms: Names and terms to listen for, up to 100 of 1 to 32
            characters each. Updates apply to the open session.
        noise_cancellation: Whether Fish Audio removes background noise from the
            user's audio. An update starts a new session.
    """

    keyterms: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    noise_cancellation: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


@dataclass
class FishAudioConverseTTSSettings(TTSSettings):
    """Settings for how Fish Audio Converse speaks. An update starts a new session.

    Parameters:
        voice: Reference ID of a voice in the Fish Audio library.
        language: Language the bot speaks: German, English, Spanish, French,
            Japanese, Korean, Portuguese or Chinese. The user can speak another.
        own_speech: How much the voice says on its own, such as a short
            acknowledgment before a reply: "natural" or "quiet".
        backchannel_strength: How readily the voice makes listening sounds while
            the user talks, from 1 to 10.
    """

    own_speech: Literal["natural", "quiet"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    backchannel_strength: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class FishAudioConverse:
    """Fish Audio Converse: Fish Audio hears and speaks, the pipeline's LLM thinks.

    One Duplex API session does the work of the STT service, the turn detection
    and the TTS service. It takes two places in the pipeline, around the LLM::

        converse = FishAudioConverse(api_key=os.environ["FISH_API_KEY"])

        pipeline = Pipeline(
            [
                transport.input(),
                converse.stt(),
                user_aggregator,
                llm,
                converse.tts(),
                transport.output(),
                assistant_aggregator,
            ]
        )

    Fish Audio decides the user's turns, so the user aggregator needs no VAD or
    turn detection of its own. Keep the turn strategies the service recommends:
    Fish Audio stops speaking for a turn even if a start strategy such as
    ``MinWordsUserTurnStartStrategy`` ignores it, and the reply is then left
    unfinished.

    While the bot talks, a cough, an "mhm" or an aside, which is speech meant for
    somebody else, doesn't interrupt it. The event handlers of :meth:`stt` report
    asides and predicted ends of turn::

        @converse.stt().event_handler("on_aside")
        async def on_aside(service, transcript):
            logger.info(f"Said to somebody else: {transcript}")

    While an answer is still on its way, or a function call is running, only a turn
    cancels it. Fish Audio can take a cough or an "mhm" for one, and sometimes an
    aside. Register a function that must finish with
    ``cancel_on_interruption=False``. Once the bot has announced such a function,
    any words open a turn, and its result waits for that turn to end. If they were
    an aside, the LLM can then ask the user to repeat them instead of telling the
    result.

    The voice reads the LLM's words as written, so ask the LLM to write only the
    words to say, without markup, emoji, colons, semicolons or spaced dashes. In
    English the voice acknowledges the user on its own, so ask the LLM not to open
    every reply with an acknowledgment such as "Sure". Ask it to keep replies under
    about 700 characters too, because Fish Audio can skip parts of a longer one, or
    lose or garble the answer that follows when it is interrupted.
    """

    def __init__(
        self,
        *,
        api_key: str,
        url: str = "wss://api.fish.audio/v1/duplex/converse",
        enable_eager_end_of_turn: bool = True,
        stt_settings: FishAudioConverseSTTSettings | None = None,
        tts_settings: FishAudioConverseTTSSettings | None = None,
    ):
        """Initialize Fish Audio Converse.

        Args:
            api_key: Fish Audio API key.
            url: WebSocket URL of the Duplex API.
            enable_eager_end_of_turn: Whether the LLM answers a predicted end of
                turn ahead of the committed one. The reply is discarded if the
                user goes on speaking, which costs an inference. On by default,
                as Fish Audio recommends, so the LLM starts before the turn is
                committed.
            stt_settings: Settings for what Fish Audio hears.
            tts_settings: Settings for how Fish Audio speaks.
        """
        self._stt = FishAudioConverseSTTService(
            converse=self,
            api_key=api_key,
            url=url,
            enable_eager_end_of_turn=enable_eager_end_of_turn,
            settings=stt_settings,
        )
        self._tts = FishAudioConverseTTSService(converse=self, settings=tts_settings)

    def stt(self) -> "FishAudioConverseSTTService":
        """Get the processor that hears the user, placed after the transport's input.

        Returns:
            The speech-to-text half, which also reports the user's turns.
        """
        return self._stt

    def tts(self) -> "FishAudioConverseTTSService":
        """Get the processor that speaks, placed after the LLM.

        Returns:
            The text-to-speech half.
        """
        return self._tts


class FishAudioConverseSTTService(EagerEndOfTurnSTTServiceMixin, WebsocketSTTService):
    """The half of :class:`FishAudioConverse` that hears the user.

    It owns the session. The user's turn opens once Fish Audio has heard words
    and the bot isn't speaking, or has stopped speaking for them, and it closes
    when Fish Audio commits the turn. While the answer to the last turn is on its
    way, or a function call that a turn would cancel is running, a new one opens
    only when Fish Audio predicts its end or commits it. A turn that turns out to
    be a noise, or words meant for somebody else, closes without a transcription.

    Get it from :meth:`FishAudioConverse.stt`.

    Event handlers available (in addition to the base events):

    - on_aside(service, transcript): Somebody said something that isn't meant
      for the bot
    - on_eager_end_of_turn(service, transcript): Fish Audio predicted the end of
      the user's turn (with ``enable_eager_end_of_turn``)
    - on_turn_resumed(service): The user went on after a predicted end of turn
    """

    Settings = FishAudioConverseSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        converse: FishAudioConverse,
        api_key: str,
        url: str,
        enable_eager_end_of_turn: bool,
        settings: Settings | None = None,
    ):
        """Initialize the hearing half.

        Args:
            converse: The pair this half belongs to.
            api_key: Fish Audio API key.
            url: WebSocket URL of the Duplex API.
            enable_eager_end_of_turn: Whether predicted ends of turn are answered.
            settings: Settings for what Fish Audio hears.
        """
        default_settings = self.Settings(
            model=None,
            language=None,
            keyterms=None,
            noise_cancellation=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            enable_eager_end_of_turn=enable_eager_end_of_turn,
            keepalive_timeout=_CALLER_AUDIO_GAP_S,
            keepalive_interval=0.02,
            settings=default_settings,
        )
        self._converse = converse
        self._api_key = api_key
        self._url = url
        self._output_sample_rate = 0
        self._receive_task: asyncio.Task | None = None

        self._user_muted = False
        # The time up to which the session has been given the user's audio.
        self._caller_audio_until = 0.0

        # The user turn that is open, and the words heard in it so far.
        self._turn_id: str | None = None
        self._turn_text = ""
        # The last acknowledgment heard. Fish Audio can report it as an aside too.
        self._acknowledgment = ""
        # The call is ending, so nothing answers the user any more.
        self._ending = False

        self._register_event_handler("on_aside")
        self._register_event_handler("on_eager_end_of_turn")
        self._register_event_handler("on_turn_resumed")

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as the service supports metrics generation.
        """
        return True

    @property
    def supports_ttfs(self) -> bool:
        """TTFS doesn't apply: Fish Audio decides the turns itself."""
        return False

    @property
    def send_sample_rate(self) -> int:
        """Get the rate the user's audio is sent at, the closest one Fish Audio takes."""
        return _closest_sample_rate(self.sample_rate)

    @property
    def _session_open(self) -> bool:
        return self._websocket is not None and self._websocket.state is State.OPEN

    def service_metadata_frame(self) -> STTMetadataFrame:
        """Recommend turn strategies that leave the user's turns to Fish Audio."""
        frame = super().service_metadata_frame()
        strategies = self.eager_user_turn_strategies(enable_interruptions=True)
        if not strategies:
            strategies = ExternalUserTurnStrategies(enable_interruptions=True)
        for strategy in strategies.stop or []:
            if isinstance(strategy, ExternalUserTurnStopStrategy):
                # A committed turn's words come before its end, and a turn that
                # was only a noise never has any.
                strategy.wait_for_transcript = False
        frame.user_turn_strategies = strategies
        return frame

    #
    # Lifecycle
    #

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and start the session.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._output_sample_rate = _closest_sample_rate(setup.audio_out_sample_rate)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop hearing the user, leaving the session open for the last reply.

        The speaking half ends the session once everything has been said.

        Args:
            frame: The end frame.
        """
        # A turn would interrupt the last reply, and with it the end of the pipeline.
        self._ending = True
        await STTService.stop(self, frame)

    async def set_usable(self, is_usable: bool):
        """Set whether this service can be given work, along with the speaking half.

        Args:
            is_usable: Whether the service can be given work.
        """
        if is_usable == self.is_usable:
            return
        await super().set_usable(is_usable)
        await self._converse.tts().set_usable(is_usable)

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta, on the open session where Fish Audio allows it."""
        changed = await super()._update_settings(delta)
        self._warn_unhandled_updated_settings(changed.keys() - {"keyterms", "noise_cancellation"})
        # A session that isn't open yet may have been given the old keyterms.
        needs_session = "keyterms" in changed and not self._session_open
        if "noise_cancellation" in changed or needs_session:
            await self._request_reconnect()
        elif "keyterms" in changed:
            keyterms = assert_given(self._settings.keyterms) or []
            await self._send({"type": "session.keyterms", "keyterms": keyterms})
        return changed

    #
    # Session
    #

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        # The receive loop owns reconnection, so it runs even with no connection.
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        """Open a connection and start a session on it."""
        if self._session_open:
            return
        try:
            logger.debug(f"{self}: connecting to Fish Audio")
            headers = {"Authorization": f"Bearer {self._api_key}"}
            websocket = await self._websocket_connect(
                self._url, additional_headers=headers, user_agent_header=USER_AGENT
            )
            try:
                await self._start_session(websocket)
            except BaseException:
                await websocket.close()
                raise
            # Fish Audio takes audio and text only once the session has started.
            self._websocket = websocket
            self._caller_audio_until = time.monotonic()
        except Exception as e:
            self._websocket = None
            # Fish Audio answers 402 until the account has credit again.
            out_of_credit = extract_http_status_code(e) == 402
            await self.push_error(
                error_msg=f"Failed to start a Fish Audio session: {e}",
                exception=e,
                force_treat_as_permanent=out_of_credit,
            )
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _start_session(self, websocket: Any):
        """Send the session's settings and wait until Fish Audio accepts them."""
        message = {
            "type": "session.start",
            "audio": {
                "encoding": "pcm_s16le",
                "sample_rate": self.send_sample_rate,
                "output_sample_rate": self._output_sample_rate,
                "noise_cancellation": bool(self._settings.noise_cancellation),
            },
            "turns": {
                "eager": self.eager_end_of_turn_enabled,
                "backchannel": True,
                "interim": True,
                "speech_started": True,
            },
            "keyterms": assert_given(self._settings.keyterms) or [],
            "playback": {"delay_ms": int(_PLAYOUT_CUSHION_S * 1000)},
        }
        message.update(self._converse.tts()._session_settings())
        await websocket.send(ormsgpack.packb(message))

        refusal = None
        try:
            async with asyncio.timeout(_SESSION_START_TIMEOUT_S):
                while True:
                    event = ormsgpack.unpackb(await websocket.recv())
                    if event["type"] == "session.started":
                        logger.info(f"{self}: session {event.get('session_id')} started")
                        return
                    if event["type"] == "error":
                        refusal = event.get("message")
        except ConnectionClosed as e:
            close_code = e.rcvd.code if e.rcvd else 0
            status_code = _CLOSE_CODE_STATUSES.get(close_code)
            raise FishAudioConverseError(refusal or str(e), status_code) from e
        except TimeoutError as e:
            raise TimeoutError(f"no answer within {_SESSION_START_TIMEOUT_S:.0f} seconds") from e

    async def _disconnect_websocket(self):
        try:
            await self.stop_all_metrics()
            if self._websocket:
                logger.debug(f"{self}: disconnecting from Fish Audio")
                await self._websocket.close()
        except Exception as e:
            await self.push_error(error_msg=f"Error closing websocket: {e}", exception=e)
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _send(self, message: dict[str, Any]):
        """Send a message on the session, if it is open."""
        if not self._websocket or not self._session_open:
            return
        try:
            await self._websocket.send(ormsgpack.packb(message))
        except ConnectionClosed as e:
            # The receive loop sees the closed connection too, and reconnects.
            logger.debug(f"{self}: {message['type']} not sent: {e}")

    #
    # The user's audio
    #

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, keeping track of the user's mute state.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        if isinstance(frame, UserMuteStartedFrame):
            self._user_muted = True
        elif isinstance(frame, UserMuteStoppedFrame):
            self._user_muted = False
        await super().process_frame(frame, direction)

    async def process_audio_frame(self, frame: InputAudioRawFrame, direction: FrameDirection):
        """Send the user's audio, unless the pipeline has muted them.

        The aggregator drops a muted user's turns, but Fish Audio would still
        stop speaking for them.

        Args:
            frame: The audio frame to process.
            direction: The direction of frame processing.
        """
        if self._user_muted:
            return
        await super().process_audio_frame(frame, direction)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send the user's audio to Fish Audio.

        Args:
            audio: Raw 16-bit mono PCM audio bytes.

        Yields:
            Frame: None, as the transcriptions arrive in the receive loop.
        """
        await self._send({"type": "audio", "data": audio})
        self._caller_audio_until += len(audio) / (2 * self.send_sample_rate)
        yield None

    async def _send_keepalive(self, silence: bytes):
        """Fill a gap in the user's audio with silence.

        The user's audio is the session's clock: without it Fish Audio neither
        ends a turn nor speaks. The silence sent is as long as the gap, so the
        clock keeps to real time.
        """
        gap = time.monotonic() - self._caller_audio_until
        samples = int(gap * self.send_sample_rate)
        if samples <= 0:
            return
        # A second at a time stays under Fish Audio's limit of 128 KiB a message.
        samples = min(samples, self.send_sample_rate)
        filler = bytes(2 * samples)
        self._caller_audio_until += samples / self.send_sample_rate
        self._record_stt_audio_usage(filler)
        await self._send({"type": "audio", "data": filler})

    #
    # Events
    #

    async def _receive_messages(self):
        if not self._websocket:
            raise ConnectionError("no Fish Audio session")
        await self._call_event_handler("on_connected")
        tts = self._converse.tts()
        # The text of a reply may have waited for the session.
        await tts._carry_on()
        try:
            async for message in self._websocket:
                if isinstance(message, bytes):
                    await self._handle_event(ormsgpack.unpackb(message))
        finally:
            tts._handle_session_ended()
            if not self._disconnecting:
                await self._end_turn_cut_short()
            self._turn_id = None

    async def _handle_event(self, event: dict[str, Any]):
        if self._ending and event["type"].startswith("turn."):
            return
        match event["type"]:
            case "audio":
                await self._converse.tts()._play_audio(event["data"], self._output_sample_rate)
            case "turn.interim":
                await self._handle_interim(event)
            case "turn.eager":
                await self._handle_eager(event)
            case "turn.resumed":
                await self._handle_turn_resumed()
            case "turn.committed":
                await self._handle_committed(event)
            case "turn.dropped":
                await self._handle_no_turn(event)
            case "turn.speech_ended":
                # A turn that was only an "um" ends here, without being resolved.
                if self._turn_id == event["turn_id"]:
                    await self._handle_no_turn(event)
            case "turn.backchannel":
                await self._handle_backchannel(event)
            case "reply.started" | "reply.progress" | "reply.interrupted" | "reply.done":
                await self._converse.tts()._handle_reply_event(event)
            case "error":
                await self.push_error(error_msg=f"Fish Audio error: {event.get('message')}")
            case _:
                logger.trace(f"{self}: {event}")

    async def _open_turn(self, event: dict[str, Any]):
        """Open the user's turn, unless it is open already."""
        if self._turn_id is None:
            # A new session would lose the turn, so it waits for the turn's end.
            # The turn of a muted user is dropped, and has none.
            self._can_reconnect = self._user_muted
            tts = self._converse.tts()
            reply = tts._first_reply
            may_interrupt = reply or tts._answer_awaits
            if not self._user_muted:
                tts._answer_awaits = set()
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
            if may_interrupt:
                await self._wait_for_context(reply)
        self._turn_id = event["turn_id"]
        self._turn_text = event["text"]

    async def _wait_for_context(self, reply: "_Reply | None"):
        """Wait until the context shows what the user's turn interrupted.

        The LLM may answer at once, and has to know what the user heard of the
        reply and which function calls were cancelled.
        """
        frame = _TurnOpenedFrame(reply)
        await self.push_frame(frame)
        try:
            async with asyncio.timeout(_CONTEXT_TIMEOUT_S):
                await frame.context_ready.wait()
        except TimeoutError:
            logger.debug(f"{self}: the context doesn't show the interruption yet")

    async def _close_turn(self):
        """Close the user's turn."""
        self._turn_id = None
        self._turn_text = ""
        await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    async def _handle_interim(self, event: dict[str, Any]):
        text = event["text"]
        if not text:
            return
        # Over a reply, words are only a turn once Fish Audio stops speaking.
        # Ahead of an answer they may be no turn at all, and would cancel it.
        tts = self._converse.tts()
        if not tts._speaking and not tts._answer_awaits:
            await self._open_turn(event)
        language = _language(event)
        await self.push_frame(
            InterimTranscriptionFrame(
                text, self._user_id, time_now_iso8601(), language=language, result=event
            )
        )

    async def _handle_eager(self, event: dict[str, Any]):
        if not event["text"] or self._converse.tts()._speaking:
            return
        await self._open_turn(event)
        language = _language(event)
        await self._push_eager_end_of_turn(
            event["text"], user_id=self._user_id, language=language, result=event
        )
        await self._call_event_handler("on_eager_end_of_turn", event["text"])

    async def _handle_turn_resumed(self):
        if self.eager_end_of_turn_pending:
            await self._cancel_eager_end_of_turn()
            await self._call_event_handler("on_turn_resumed")

    async def _handle_committed(self, event: dict[str, Any]):
        text = event["text"]
        if event["kind"] != "turn" or not text:
            await self._handle_no_turn(event)
            if text and text != self._acknowledgment:
                await self._call_event_handler("on_aside", text)
            self._acknowledgment = ""
            return

        await self._open_turn(event)
        self._clear_eager_end_of_turn()
        language = _language(event)
        # Usage goes ahead of the transcription, so tracing attaches it to its span.
        await self.emit_stt_usage_metrics()
        await self.push_frame(
            TranscriptionFrame(
                text,
                self._user_id,
                time_now_iso8601(),
                language=language,
                result=event,
                finalized=True,
            )
        )
        await self._handle_transcription(text, True, language)
        await self._close_turn()
        if self._user_muted:
            # The aggregator drops this turn, so nothing answers it.
            await self._converse.tts()._resume()
        else:
            self._converse.tts()._answer_awaits.add("voice")

    async def _handle_no_turn(self, event: dict[str, Any]):
        """Handle a sound that isn't a turn: a noise, or words for somebody else."""
        if self._turn_id == event["turn_id"]:
            await self._cancel_eager_end_of_turn()
            await self._close_turn()
        await self._converse.tts()._resume()

    async def _handle_backchannel(self, event: dict[str, Any]):
        text = event["text"]
        if text:
            self._acknowledgment = text
            await self.push_frame(UserBackchannelFrame(text, self._user_id, time_now_iso8601()))

    async def _end_turn_cut_short(self):
        """End a turn whose session closed, with the words heard so far."""
        if self._turn_id is None:
            return
        self._clear_eager_end_of_turn()
        await self.push_frame(
            TranscriptionFrame(self._turn_text, self._user_id, time_now_iso8601())
        )
        await self._close_turn()

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""
        pass


@dataclass
class _Reply:
    """Internal: one audio context's text, and how much of it was sent and heard.

    ``start``, ``sent`` and ``heard`` are positions in ``text``. Fish Audio
    knows the text from ``start`` on as ``reply_id``.
    """

    context_id: str
    context: TTSContext
    text: str = ""
    ended: bool = False
    end_sent: bool = False
    reply_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    start: int = 0
    sent: int = 0
    heard: int = 0
    # Fish Audio stopped the reply for a sound that may not be a turn.
    cut: bool = False
    # Where the reply ends in the context's messages, once it was interrupted.
    context_end: int | None = None

    @property
    def nearly_heard(self) -> bool:
        """Whether at most the last word is still to be reported as heard."""
        words = _WORDS.findall(self.text[self.heard :])
        if not self.ended or len(words) > 1:
            return False
        if not words or len(words[0]) <= _LAST_WORD_CHARS:
            return True
        return not _SEVERAL_WORDS.search(words[0])

    def rewind(self):
        """Make the text not heard yet ready to be sent as a new Fish Audio reply."""
        self.reply_id = str(uuid.uuid4())
        self.start = self.heard
        self.sent = self.heard
        self.end_sent = False


@dataclass
class _TurnOpenedFrame(SystemFrame):
    """Internal: follows the start of a user turn to the half that speaks.

    An interruption the turn causes gets there first, and so do the function
    calls it cancels.

    Parameters:
        reply: The reply being spoken when the turn opened, if any.
        context_ready: Set once the context shows what the turn interrupted.
    """

    reply: _Reply | None = None
    context_ready: asyncio.Event = field(default_factory=asyncio.Event)


class FishAudioConverseTTSService(TTSService):
    """The half of :class:`FishAudioConverse` that speaks the LLM's replies.

    Text is spoken as the LLM writes it. Fish Audio reports how much of it the
    user has heard, so an interrupted reply enters the context up to its last
    heard word. A reply stopped for a sound that wasn't a turn carries on from
    there.

    Get it from :meth:`FishAudioConverse.tts`.
    """

    Settings = FishAudioConverseTTSSettings
    _settings: Settings

    def __init__(self, *, converse: FishAudioConverse, settings: Settings | None = None):
        """Initialize the speaking half.

        Args:
            converse: The pair this half belongs to.
            settings: Settings for how Fish Audio speaks.
        """
        default_settings = self.Settings(
            model=None,
            voice=None,
            language=None,
            own_speech=None,
            backchannel_strength=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            text_aggregation_mode=TextAggregationMode.TOKEN,
            push_text_frames=False,
            push_start_frame=True,
            push_stop_frames=True,
            stop_frame_timeout_s=_REPLY_TIMEOUT_S,
            # Fish Audio reports the replies it can't speak itself.
            max_consecutive_zero_audio_contexts=0,
            settings=default_settings,
        )
        self._converse = converse
        self._ending = False

        # The replies still to be spoken, by audio context, in the order they
        # play. Only the first is sent: a new one would replace it.
        self._replies: dict[str, _Reply] = {}
        # The replies Fish Audio still sends events for, by its reply ID.
        self._open_replies: dict[str, _Reply] = {}
        self._speaking_reply: _Reply | None = None
        # What the answer to the user still waits for, until it begins: function calls
        # to return, by tool call ID, then "llm" and "voice" to start. A reply spoken
        # while more than the voice is missing, such as "Let me check", isn't the answer.
        self._answer_awaits: set[str] = set()

        # When the audio pushed so far finishes playing.
        self._playout_ends_at = 0.0
        # How long the voice has been silent.
        self._quiet_s = _OWN_SOUND_TAIL_S
        # An interruption dropped a reply whose last audio may still arrive.
        self._dropping_tail = False

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as the service supports metrics generation.
        """
        return True

    @property
    def _speaking(self) -> bool:
        return self._speaking_reply is not None

    @property
    def _first_reply(self) -> _Reply | None:
        return next(iter(self._replies.values()), None)

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a language to the code Fish Audio uses.

        Args:
            language: The language to convert.

        Returns:
            The language code.
        """
        return resolve_language(language, _LANGUAGES)

    def _session_settings(self) -> dict[str, Any]:
        """The settings a session starts with. Fish Audio has defaults for the rest."""
        fields: dict[str, Any] = {}
        if self._settings.voice:
            fields["voice"] = {"reference_id": self._settings.voice}
        if self._settings.language:
            fields["language"] = self._settings.language
        if self._settings.own_speech:
            fields["own_speech"] = self._settings.own_speech
        if self._settings.backchannel_strength:
            fields["backchannel"] = {"strength": self._settings.backchannel_strength}
        return fields

    #
    # Lifecycle
    #

    async def stop(self, frame: EndFrame):
        """Say what is left to say, then end the session.

        Args:
            frame: The end frame.
        """
        self._ending = True
        await self._carry_on()
        await super().stop(frame)
        await self._converse.stt()._disconnect()

    async def set_usable(self, is_usable: bool):
        """Set whether this service can be given work, along with the hearing half.

        Args:
            is_usable: Whether the service can be given work.
        """
        if is_usable == self.is_usable:
            return
        await super().set_usable(is_usable)
        if not is_usable:
            for reply in list(self._replies.values()):
                await self._end_reply(reply)
        await self._converse.stt().set_usable(is_usable)

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta by starting a new session."""
        changed = await super()._update_settings(delta)
        session_fields = {"voice", "language", "own_speech", "backchannel_strength"}
        self._warn_unhandled_updated_settings(changed.keys() - session_fields)
        if changed.keys() & session_fields:
            await self._converse.stt()._request_reconnect()
        return changed

    def _handle_session_ended(self):
        """Keep the text the user hasn't heard for the next session."""
        self._speaking_reply = None
        for reply in self._open_replies.values():
            reply.rewind()
        self._open_replies.clear()
        # The session won't say any more whether the sound that cut a reply was a turn.
        for reply in self._replies.values():
            reply.cut = False

    #
    # Text
    #

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Speak a piece of a reply.

        Args:
            text: The text to speak.
            context_id: The audio context the text belongs to.

        Yields:
            Frame: None, as the audio arrives in the session's receive loop.
        """
        reply = self._replies.get(context_id)
        if not reply:
            reply = _Reply(context_id, self._tts_contexts[context_id])
            self._replies[context_id] = reply
        reply.text += text
        await self._carry_on()
        yield None

    async def flush_audio(self, context_id: str | None = None):
        """Tell Fish Audio that a reply has no more text.

        Args:
            context_id: The audio context of the reply.
        """
        reply = self._replies.get(context_id) if context_id else None
        if reply:
            reply.ended = True
            await self._carry_on()
        elif context_id:
            # Nothing is spoken for a service that can't work.
            await self.remove_audio_context(context_id)

    async def _carry_on(self):
        """Send the text of the first reply that Fish Audio doesn't have yet."""
        reply = self._first_reply
        if not reply or not self._converse.stt()._session_open:
            return
        if reply.cut:
            if not self._ending or reply.reply_id in self._open_replies:
                return
            # Nothing answers the user any more, so what they cut stays cut,
            # unless they had heard none of it.
            if reply.heard and reply.context.interruptible:
                await self._end_reply(reply)
                return
            reply.cut = False

        text = reply.text[reply.sent :]
        if reply.reply_id not in self._open_replies:
            if not text.strip():
                # A reply cut after its last word has nothing left to say.
                if reply.ended:
                    await self._end_reply(reply)
                return
            self._open_replies[reply.reply_id] = reply

        reply.sent = len(reply.text)
        for start in range(0, len(text), _MAX_TEXT_CHARS):
            await self._send_reply_text(reply, text[start : start + _MAX_TEXT_CHARS])
        if reply.ended and not reply.end_sent:
            reply.end_sent = True
            await self._send_reply_text(reply, "", last=True)

    async def _send_reply_text(self, reply: _Reply, text: str, last: bool = False):
        message: dict[str, Any] = {
            "type": "reply.text",
            "reply_id": reply.reply_id,
            "text": text,
        }
        if last:
            message["last"] = True
        await self._converse.stt()._send(message)

    async def _resume(self):
        """Carry on with a reply that Fish Audio stopped for a sound that was no turn."""
        reply = self._first_reply
        if reply and reply.cut:
            reply.cut = False
            if reply.reply_id not in self._open_replies:
                await self._carry_on()

    async def _end_reply(self, reply: _Reply):
        """End a reply's audio context and go on to the next reply."""
        self._replies.pop(reply.context_id, None)
        await self.remove_audio_context(reply.context_id)
        await self._carry_on()

    async def _abandon_reply(self, reply: _Reply):
        """Forget a reply whose audio context is gone, and stop Fish Audio speaking it."""
        self._replies.pop(reply.context_id, None)
        if reply.reply_id in self._open_replies:
            await self._converse.stt()._send({"type": "reply.cancel", "reply_id": reply.reply_id})

    async def on_audio_context_completed(self, context_id: str):
        """Go on to the next reply when a reply's audio never came.

        Args:
            context_id: The ID of the audio context that finished processing.
        """
        reply = self._replies.get(context_id)
        if reply:
            await self._abandon_reply(reply)
            await self._carry_on()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, following function calls and forgetting interrupted replies.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        if isinstance(frame, _TurnOpenedFrame):
            await self._report_context_ready(frame)
            return

        # The user can talk on while an uninterruptible function runs. Their words open
        # a turn, so that its result isn't told before they finish.
        if isinstance(frame, FunctionCallInProgressFrame) and frame.cancel_on_interruption:
            self._answer_awaits.update((frame.tool_call_id, "voice"))
        elif isinstance(frame, FunctionCallResultFrame):
            self._answer_awaits.discard(frame.tool_call_id)
            self._answer_awaits.update(("llm", "voice"))
        elif isinstance(frame, FunctionCallCancelFrame):
            self._answer_awaits.discard(frame.tool_call_id)
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._answer_awaits.discard("llm")

        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            for reply in list(self._replies.values()):
                if self.audio_context_available(reply.context_id):
                    # Speech that can't be interrupted.
                    continue
                self._playout_ends_at = 0.0
                self._dropping_tail = True
                if reply.context.append_to_context:
                    # The words the context is still waiting to store go in first.
                    push_frame = LLMAssistantPushAggregationFrame()
                    push_frame.interruptible = False
                    await self.push_frame(push_frame)
                await self._correct_context(reply)
                await self._abandon_reply(reply)
            await self._carry_on()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            # A reply that outlived the user's turn can't be interrupted.
            await self._resume()

    #
    # Events
    #

    async def _handle_reply_event(self, event: dict[str, Any]):
        reply = self._open_replies.get(event["reply_id"])
        if not reply:
            return
        match event["type"]:
            case "reply.started":
                if self._answer_awaits == {"voice"}:
                    self._answer_awaits = set()
                self._speaking_reply = reply
                self._quiet_s = 0.0
            case "reply.progress":
                await self._report_heard(reply, event["spoken_chars"])
            case "reply.interrupted":
                # A second report, once the audio has settled, can follow the
                # news that the sound was no turn.
                if not event["final"] or self._speaking_reply is reply:
                    reply.cut = True
                self._speaking_reply = None
                await self._report_heard(reply, len(event["heard_text"]))
            case "reply.done":
                self._speaking_reply = None
                await self._report_heard(reply, len(event["heard_text"]))
                await self._handle_reply_done(reply, event)

    async def _handle_reply_done(self, reply: _Reply, event: dict[str, Any]):
        if event.get("reason") == "session_ended":
            # The session is about to close, and the next one says the rest.
            return
        del self._open_replies[reply.reply_id]
        if self._replies.get(reply.context_id) is not reply:
            return
        status = event["status"]
        # The voice can fall silent when it is talked over, with no interruption reported.
        fell_silent = status == "partial" and reply.heard > reply.start
        if status == "interrupted" or fell_silent:
            reply.rewind()
            await self._carry_on()
            return
        if status != "completed":
            reason = event.get("reason") or status
            await self.push_error(error_msg=f"Fish Audio didn't finish a reply: {reason}")
        await self._end_reply(reply)

    async def _report_heard(self, reply: _Reply, heard_chars: int):
        """Report the words the user has heard since the last report."""
        heard = reply.start + heard_chars
        if heard <= reply.heard:
            return
        words = reply.text[reply.heard : heard]
        reply.heard = heard
        if self._replies.get(reply.context_id) is reply:
            await self.add_word_timestamps(
                [(words, 0.0)], reply.context_id, includes_inter_frame_spaces=True
            )
        else:
            await self._correct_context(reply)

    async def _correct_context(self, reply: _Reply):
        """Make the context hold exactly what the user heard of an interrupted reply.

        An interruption overtakes the last words reported on their way to the
        context, and Fish Audio may report more words after it.
        """
        if not reply.context.append_to_context:
            return
        heard = reply.text[: reply.heard].strip()
        if self._text_transforms:
            # The context holds the LLM's words, which these aren't.
            heard = ""

        def transform(messages: list[LLMContextMessage]) -> list[LLMContextMessage]:
            if reply.context_end is None:
                reply.context_end = len(messages)
            until_reply = _with_heard_text(messages[: reply.context_end], heard)
            since_reply = messages[reply.context_end :]
            reply.context_end = len(until_reply)
            return [*until_reply, *since_reply]

        frame = LLMMessagesTransformFrame(transform)
        frame.interruptible = False
        await self.push_frame(frame)

    async def _report_context_ready(self, turn_opened: _TurnOpenedFrame):
        """Say when the context shows what the user's turn interrupted, if anything."""
        if turn_opened.reply and turn_opened.reply is self._first_reply:
            # The turn left the bot talking.
            turn_opened.context_ready.set()
            return

        def transform(messages: list[LLMContextMessage]) -> list[LLMContextMessage]:
            turn_opened.context_ready.set()
            return messages

        # It reaches the context after the changes the interruption made.
        frame = LLMMessagesTransformFrame(transform)
        frame.interruptible = False
        await self.push_frame(frame)

    async def _apply_force_complete(self, context_id: str, received_audio: bool):
        # Fish Audio reports every word the user hears, so the rest was not spoken.
        await super()._apply_force_complete(context_id, received_audio=False)

    #
    # Audio
    #

    async def _play_audio(self, audio: bytes, sample_rate: int):
        """Play a piece of the voice's audio, which never stops during a session.

        Between replies it is silent but for the voice's own sounds, such as a
        breath or an "mhm". Those are played without counting as bot speech.
        """
        if any(audio):
            self._quiet_s = 0.0
        else:
            self._quiet_s += len(audio) / (2 * sample_rate)

        reply = self._speaking_reply
        if reply:
            if self._replies.get(reply.context_id) is reply:
                padded = self._pad_playout(audio, sample_rate)
                frame = TTSAudioRawFrame(padded, sample_rate, 1, context_id=reply.context_id)
                await self.append_to_audio_context(reply.context_id, frame)
            if self._quiet_s >= _REPLY_TAIL_S and reply.nearly_heard:
                # Fish Audio reports the end only after the turn of a user who
                # talks over it, and until then their words would be no turn.
                self._speaking_reply = None
            return

        if self._dropping_tail:
            # The first audio after a cut can still start with the reply's voice.
            self._dropping_tail = any(audio)
            return

        if self._quiet_s < _OWN_SOUND_TAIL_S:
            padded = self._pad_playout(audio, sample_rate)
            await self.push_frame(OutputAudioRawFrame(padded, sample_rate, 1))

    def _pad_playout(self, audio: bytes, sample_rate: int) -> bytes:
        """Put silence ahead of audio that starts after the last has played out."""
        now = time.monotonic()
        if now > self._playout_ends_at:
            silence = bytes(2 * int(_PLAYOUT_CUSHION_S * sample_rate))
            audio = silence + audio
            self._playout_ends_at = now
        self._playout_ends_at += len(audio) / (2 * sample_rate)
        return audio


def _closest_sample_rate(sample_rate: int) -> int:
    return min(_SAMPLE_RATES, key=lambda rate: abs(rate - sample_rate))


def _language(event: dict[str, Any]) -> Language | None:
    """The language Fish Audio heard a turn's words in, if it named a known one."""
    try:
        return Language(event.get("language"))
    except ValueError:
        return None


def _with_heard_text(messages: list[LLMContextMessage], heard: str) -> list[LLMContextMessage]:
    """Make the messages end with the text the user heard of an interrupted reply.

    The last message holds the start of that text already, or some of it, or
    none of it.
    """
    if not heard:
        return messages
    last = messages[-1] if messages else None
    content = None
    if isinstance(last, dict) and last.get("role") == "assistant":
        content = last.get("content")
    if not isinstance(content, str):
        content = ""

    # Spaces are left out of the comparison: joining sentences can add one.
    heard_characters = "".join(heard.split())
    for start in range(len(content)):
        # The reply starts the message, or follows other speech after a space.
        if start > 0 and not content[start - 1].isspace():
            continue
        reply_characters = "".join(content[start:].split())
        if reply_characters and heard_characters.startswith(reply_characters):
            message = {**cast(dict[str, Any], last), "content": content[:start] + heard}
            return [*messages[:-1], cast(LLMContextMessage, message)]

    message = {"role": "assistant", "content": heard}
    return [*messages, cast(LLMContextMessage, message)]
