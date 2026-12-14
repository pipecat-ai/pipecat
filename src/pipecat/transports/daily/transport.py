#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Daily transport implementation for Pipecat.

This module provides comprehensive Daily video conferencing integration including
audio/video streaming, transcription, recording, dial-in/out functionality, and
real-time communication features.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from concurrent.futures import CancelledError as FuturesCancelledError
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import aiohttp
from loguru import logger
from pydantic import BaseModel

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.frames.frames import (
    BotConnectedFrame,
    CancelFrame,
    ClientConnectedFrame,
    DataFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InputTransportMessageFrame,
    InterimTranscriptionFrame,
    OutputAudioRawFrame,
    OutputDTMFFrame,
    OutputDTMFUrgentFrame,
    OutputImageRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    SpriteFrame,
    StartFrame,
    STTMetadataFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    UserImageRawFrame,
    UserImageRequestFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.stt_latency import DEEPGRAM_TTFS_P99
from pipecat.transcriptions.language import Language
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.video_in_sampler import _capture_framerate, _VideoInSamplers
from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.shared import acquires, releases

try:
    from daily import (
        AudioData,
        CallClient,
        CustomAudioSource,
        CustomAudioTrack,
        CustomVideoSource,
        CustomVideoTrack,
        Daily,
        EventHandler,
        VideoFrame,
        VirtualSpeakerDevice,
    )
    from daily import LogLevel as DailyLogLevel
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use the Daily transport, you need to `uv add "pipecat-ai[daily]"`.')
    raise ImportError(f"Missing module: {e}") from e

VAD_RESET_PERIOD_MS = 2000


@dataclass
class DailyOutputTransportMessageFrame(OutputTransportMessageFrame):
    """Frame for transport messages in Daily calls.

    Parameters:
        participant_id: Optional ID of the participant this message is for/from.
    """

    participant_id: str | None = None


@dataclass
class DailyOutputTransportMessageUrgentFrame(OutputTransportMessageUrgentFrame):
    """Frame for urgent transport messages in Daily calls.

    Parameters:
        participant_id: Optional ID of the participant this message is for/from.
    """

    participant_id: str | None = None


@dataclass
class DailyInputTransportMessageFrame(InputTransportMessageFrame):
    """Frame for input urgent transport messages in Daily calls.

    Parameters:
        participant_id: Optional ID of the participant this message is for/from.
    """

    participant_id: str | None = None


@dataclass
class DailySIPTransferFrame(DataFrame):
    """SIP call transfer frame for transport queuing.

    A SIP call transfer that will be queued. The transfer will happen after any
    preceding audio finishes playing, allowing the bot to complete its current
    utterance before the transfer occurs.

    Parameters:
        settings: SIP call transfer settings. When it has no ``sessionId``, the
            transport uses the active dial-out session, then the active
            dial-in session.
    """

    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class DailySIPReferFrame(DataFrame):
    """SIP REFER frame for transport queuing.

    A SIP REFER that will be queued. The REFER will happen after any preceding
    audio finishes playing, allowing the bot to complete its current utterance
    before the REFER occurs.

    Parameters:
        settings: SIP REFER settings. When it has no ``sessionId``, the
            transport uses the active dial-out session, then the active
            dial-in session.
    """

    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class DailyUpdateRemoteParticipantsFrame(DataFrame):
    """Frame to update remote participants in Daily calls.

    Parameters:
        remote_participants: See https://reference-python.daily.co/api_reference.html#daily.CallClient.update_remote_participants.
    """

    remote_participants: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class DailyOutputDTMFFrame(OutputDTMFFrame):
    """DTMF output frame with Daily-specific options for transport queuing.

    A DTMF keypress output that will be queued after any preceding audio has
    finished playing. Inherits ``buttons`` from :class:`OutputDTMFFrame`; the
    extra fields are forwarded to Daily's ``send_dtmf`` as ``sessionId``,
    ``digitDurationMs`` and ``method``.

    Parameters:
        session_id: Target participant session id. When ``None``, the
            transport uses the active dial-out session, then the active
            dial-in session. If neither exists, nothing is sent and an
            error is pushed.
        digit_duration_ms: Duration of each DTMF digit in milliseconds.
            When ``None``, Daily's default duration is used.
        method: DTMF delivery method (e.g. ``"telephone-event"``, ``"sip-info"``
            or ``auto``).  When ``None``, Daily's default method is used.
    """

    session_id: str | None = None
    digit_duration_ms: int | None = None
    method: str | None = None


@dataclass
class DailyOutputDTMFUrgentFrame(OutputDTMFUrgentFrame):
    """DTMF output frame with Daily-specific options for immediate sending.

    A DTMF keypress output that will be sent right away. Inherits
    ``buttons`` from :class:`OutputDTMFUrgentFrame`; the extra fields are
    forwarded to Daily's ``send_dtmf`` as ``sessionId``, ``digitDurationMs``
    and ``method``.

    Parameters:
        session_id: Target participant session id. When ``None``, the
            transport uses the active dial-out session, then the active
            dial-in session. If neither exists, nothing is sent and an
            error is pushed.
        digit_duration_ms: Duration of each DTMF digit in milliseconds.
            When ``None``, Daily's default duration is used.
        method: DTMF delivery method (e.g. ``"telephone-event"``, ``"sip-info"``
            or ``auto``).  When ``None``, Daily's default method is used.
    """

    session_id: str | None = None
    digit_duration_ms: int | None = None
    method: str | None = None


class WebRTCVADAnalyzer(VADAnalyzer):
    """Voice Activity Detection analyzer using WebRTC.

    Implements voice activity detection using Daily's native WebRTC VAD.
    """

    def __init__(self, *, sample_rate: int | None = None, params: VADParams | None = None):
        """Initialize the WebRTC VAD analyzer.

        Args:
            sample_rate: Audio sample rate in Hz.
            params: VAD configuration parameters.
        """
        super().__init__(sample_rate=sample_rate, params=params)

        self._webrtc_vad = Daily.create_native_vad(
            reset_period_ms=VAD_RESET_PERIOD_MS, sample_rate=self.sample_rate, channels=1
        )
        logger.debug("Loaded native WebRTC VAD")

    def num_frames_required(self) -> int:
        """Get the number of audio frames required for VAD analysis.

        Returns:
            The number of frames needed (equivalent to 10ms of audio).
        """
        return int(self.sample_rate / 100.0)

    def voice_confidence(self, buffer) -> float:
        """Analyze audio buffer and return voice confidence score.

        Args:
            buffer: Audio buffer to analyze.

        Returns:
            Voice confidence score between 0.0 and 1.0.
        """
        confidence = 0
        if len(buffer) > 0:
            confidence = self._webrtc_vad.analyze_frames(buffer)
        return confidence


class DailyDialinSettings(BaseModel):
    """Settings for Daily's dial-in functionality.

    Parameters:
        call_id: CallId is represented by UUID and represents the sessionId in the SIP Network.
        call_domain: Call Domain is represented by UUID and represents your Daily Domain on the SIP Network.
    """

    call_id: str = ""
    call_domain: str = ""


class DailyTranscriptionSettings(BaseModel):
    """Configuration settings for Daily's transcription service.

    Parameters:
        language: ISO language code for transcription (e.g. "en").
        model: Transcription model to use (e.g. "nova-2-general").
        profanity_filter: Whether to filter profanity from transcripts.
        redact: Whether to redact sensitive information.
        endpointing: Whether to use endpointing to determine speech segments.
        punctuate: Whether to add punctuation to transcripts.
        includeRawResponse: Whether to include raw response data.
        extra: Additional parameters passed to the Deepgram transcription service.
    """

    language: str = "en"
    model: str = "nova-2-general"
    profanity_filter: bool = True
    redact: bool = False
    endpointing: bool = True
    punctuate: bool = True
    includeRawResponse: bool = True
    extra: Mapping[str, Any] = {"interim_results": True}


class DailyCustomVideoTrackParams(BaseModel):
    """Configuration for a custom video track.

    If ``send_settings`` is not provided, the track will use the default video
    publishing settings (framerate, bitrate, codec, etc.).

    Parameters:
        width: Video width in pixels.
        height: Video height in pixels.
        color_format: Video color format (e.g., "RGB", "RGBA", "BGRA").
        send_settings: Optional Daily sendSettings dict for this track.
            See https://reference-python.daily.co/types.html#videopublishingsettings
    """

    width: int = 1024
    height: int = 768
    color_format: str = "RGB"
    send_settings: dict[str, Any] | None = None


class DailyCustomAudioTrackParams(BaseModel):
    """Configuration for a custom audio track.

    If ``send_settings`` is not provided, the track will use the default audio
    publishing settings (bitrate, channel config, etc.).

    Parameters:
        sample_rate: Audio sample rate in Hz. Defaults to transport's output sample rate.
        channels: Number of audio channels.
        send_settings: Optional Daily sendSettings dict for this track.
            See https://reference-python.daily.co/types.html#audiopublishingsettings
    """

    sample_rate: int | None = None
    channels: int = 1
    send_settings: dict[str, Any] | None = None


class DailyParams(TransportParams):
    """Configuration parameters for Daily transport.

    Parameters:
        api_url: Daily API base URL.
        api_key: Daily API authentication key.
        audio_in_user_tracks: Receive users' audio in separate tracks
        camera_out_enabled: Whether to enable the main camera output track.
        camera_out_send_settings: Camera output track publishing settings.
        custom_audio_track_params: Per-destination configuration for custom audio tracks.
        custom_video_track_params: Per-destination configuration for custom video tracks.
        dialin_settings: Optional settings for dial-in functionality.
        initial_receive_bitrate: Expected download bandwidth in bits per second. The
            SFU starts its estimate of what it can send the bot from this value, so
            incoming video reaches full quality sooner. ``None`` keeps Daily's default
            of 1 Mbps.
        microphone_out_enabled: Whether to enable the main microphone track.
        transcription_enabled: Whether to enable speech transcription.
        transcription_settings: Configuration for transcription service.
    """

    api_url: str = "https://api.daily.co/v1"
    api_key: str = ""
    audio_in_user_tracks: bool = True
    camera_out_enabled: bool = True
    camera_out_send_settings: dict[str, Any] | None = None
    custom_audio_track_params: Mapping[str, DailyCustomAudioTrackParams] | None = None
    custom_video_track_params: Mapping[str, DailyCustomVideoTrackParams] | None = None
    dialin_settings: DailyDialinSettings | None = None
    initial_receive_bitrate: int | None = None
    microphone_out_enabled: bool = True
    transcription_enabled: bool = False
    transcription_settings: DailyTranscriptionSettings = DailyTranscriptionSettings()


# A video track in one of these states sends no frames until it changes again.
_STOPPED_VIDEO_STATES = ("off", "blocked")


def _video_state(participant: Mapping[str, Any], video_source: str) -> str | None:
    """The state of a participant's video track, e.g. ``"playable"`` or ``"off"``."""
    media = participant.get("media", {})
    if video_source in ("camera", "screenVideo"):
        track = media.get(video_source)
    else:
        track = media.get("customVideo", {}).get(video_source)
    return track.get("state") if track else None


class DailyCallbacks(BaseModel):
    """Callback handlers for Daily events.

    Parameters:
        on_active_speaker_changed: Called when the active speaker of the call has changed.
        on_joined: Called when bot successfully joined a room.
        on_left: Called when bot left a room.
        on_before_leave: Called when bot is about to leave the room.
        on_error: Called when an error occurs.
        on_app_message: Called when receiving an app message.
        on_call_state_updated: Called when call state changes.
        on_client_connected: Called when a client (participant) connects.
        on_client_disconnected: Called when a client (participant) disconnects.
        on_dialin_connected: Called when dial-in is connected.
        on_dialin_ready: Called when dial-in is ready.
        on_dialin_stopped: Called when dial-in is stopped.
        on_dialin_error: Called when dial-in encounters an error.
        on_dialin_warning: Called when dial-in has a warning.
        on_dialout_answered: Called when dial-out is answered.
        on_dialout_connected: Called when dial-out is connected.
        on_dialout_stopped: Called when dial-out is stopped.
        on_dialout_error: Called when dial-out encounters an error.
        on_dialout_warning: Called when dial-out has a warning.
        on_dtmf_event: Called when a DTMF tone happens.
        on_network_connection_status_updated: Called when a network connection
            needed for the call is interrupted or connects.
        on_participant_joined: Called when a participant joins.
        on_participant_left: Called when a participant leaves.
        on_participant_updated: Called when participant info is updated.
        on_transcription_message: Called when receiving transcription.
        on_transcription_stopped: Called when transcription is stopped.
        on_transcription_error: Called when transcription encounters an error.
        on_recording_started: Called when recording starts.
        on_recording_stopped: Called when recording stops.
        on_recording_error: Called when recording encounters an error.
    """

    on_active_speaker_changed: Callable[[Mapping[str, Any]], Awaitable[None]]
    on_joined: Callable[[Mapping[str, Any]], Awaitable[None]]
    on_left: Callable[[], Awaitable[None]]
    on_before_leave: Callable[[], Awaitable[None]]
    on_error: Callable[[str], Awaitable[None]]
    on_app_message: Callable[[Any, str], Awaitable[None]]
    on_call_state_updated: Callable[[str], Awaitable[None]]
    on_client_connected: Callable[[Mapping[str, Any]], Awaitable[None]]
    on_client_disconnected: Callable[[Mapping[str, Any]], Awaitable[None]]
    on_dialin_connected: Callable[[Any], Awaitable[None]]
    on_dialin_ready: Callable[[Mapping[str, Any] | str], Awaitable[None]]
    on_dialin_stopped: Callable[[Any], Awaitable[None]]
    on_dialin_error: Callable[[Any], Awaitable[None]]
    on_dialin_warning: Callable[[Any], Awaitable[None]]
    on_dialout_answered: Callable[[Any], Awaitable[None]]
    on_dialout_connected: Callable[[Any], Awaitable[None]]
    on_dialout_stopped: Callable[[Any], Awaitable[None]]
    on_dialout_error: Callable[[Any], Awaitable[None]]
    on_dialout_warning: Callable[[Any], Awaitable[None]]
    on_dtmf_event: Callable[[Any], Awaitable[None]]
    on_network_connection_status_updated: Callable[[Mapping[str, Any]], Awaitable[None]]
    on_participant_joined: Callable[[Mapping[str, Any]], Awaitable[None]]
    on_participant_left: Callable[[Mapping[str, Any], str], Awaitable[None]]
    on_participant_updated: Callable[[Mapping[str, Any]], Awaitable[None]]
    on_transcription_message: Callable[[Mapping[str, Any]], Awaitable[None]]
    on_transcription_stopped: Callable[[str, bool], Awaitable[None]]
    on_transcription_error: Callable[[str], Awaitable[None]]
    on_recording_started: Callable[[Mapping[str, Any]], Awaitable[None]]
    on_recording_stopped: Callable[[str], Awaitable[None]]
    on_recording_error: Callable[[str, str], Awaitable[None]]


def completion_callback(future):
    """Create a completion callback for Daily API calls.

    Args:
        future: The asyncio Future to set the result on.

    Returns:
        A callback function that sets the future result.
    """

    def _callback(*args):
        def set_result(future, *args):
            try:
                if len(args) > 1:
                    future.set_result(args)
                else:
                    future.set_result(*args)
            except asyncio.InvalidStateError:
                pass

        future.get_loop().call_soon_threadsafe(set_result, future, *args)

    return _callback


@dataclass
class DailyAudioTrack:
    """Container for Daily audio track components.

    Parameters:
        source: The custom audio source for the track.
        track: The custom audio track instance.
    """

    source: CustomAudioSource
    track: CustomAudioTrack


@dataclass
class DailyVideoTrack:
    """Container for Daily video track components.

    Parameters:
        source: The custom video source for the track.
        track: The custom video track instance.
    """

    source: CustomVideoSource
    track: CustomVideoTrack


# This is just a type alias for the errors returned by daily-python. Right now
# they are just a string.
CallClientError = str


class _CallState(Enum):
    """Where the client is in a call.

    ``INTERRUPTED`` is still in the call, which Daily reports as joined, while
    daily-core reconnects the signalling connection that carries app messages.
    ``LEFT`` covers ``leave()``, a call that ends without it (the bot is
    ejected, or the room or meeting ends), and a client released by
    ``cleanup()`` without ``leave()`` when the pipeline never starts. App
    messages can't be delivered in either state.
    """

    NOT_JOINED = "not_joined"
    JOINED = "joined"
    INTERRUPTED = "interrupted"
    LEFT = "left"


class DailyTransportClient(EventHandler):
    """Core client for interacting with Daily's API.

    Manages the connection to Daily rooms and handles all low-level API interactions
    including room management, media streaming, transcription, and event handling.
    """

    _daily_initialized: bool = False

    def __new__(cls, *args, **kwargs):
        """Override EventHandler's __new__ method to ensure Daily is initialized only once."""
        return super().__new__(cls)

    def __init__(
        self,
        room_url: str,
        token: str | None,
        bot_name: str,
        params: DailyParams,
        callbacks: DailyCallbacks,
        transport_name: str,
    ):
        """Initialize the Daily transport client.

        Args:
            room_url: URL of the Daily room to connect to.
            token: Optional authentication token for the room.
            bot_name: Display name for the bot in the call.
            params: Configuration parameters for the transport.
            callbacks: Event callback handlers.
            transport_name: Name identifier for the transport.
        """
        super().__init__()

        if not DailyTransportClient._daily_initialized:
            DailyTransportClient._daily_initialized = True
            Daily.init()

        self._room_url: str = room_url
        self._token: str | None = token
        self._bot_name: str = bot_name
        self._params: DailyParams = params
        self._callbacks = callbacks
        self._transport_name = transport_name

        self._participant_id: str = ""
        self._audio_renderers = {}
        self._video_renderers = {}
        self._transcription_ids = []
        self._transcription_status = None
        self._dial_out_session_id: str = ""
        self._dial_in_session_id: str = ""
        # Set when our dial-in or dial-out session stops or errors, which is
        # reported when it happens. A DTMF, transfer or REFER that arrives
        # afterwards (e.g. from an LLM turn that started before the hangup) is
        # then dropped instead of reported as an error.
        self._dial_session_ended = False

        self._call_state = _CallState.NOT_JOINED
        self._joined_event = asyncio.Event()

        self._task_manager: BaseTaskManager | None = None

        self._client: CallClient = CallClient(event_handler=self)

        # We use separate tasks to execute callbacks (events, audio or
        # video). In the case of events, if we call a `CallClient` function
        # inside the callback and wait for its completion this will result in a
        # deadlock (because we haven't exited the event callback). The deadlocks
        # occur because `daily-python` is holding the GIL when calling the
        # callbacks. So, if our callback handler makes a `CallClient` call and
        # waits for it to finish using completions (and a future) we will
        # deadlock because completions use event handlers (which are holding the
        # GIL).
        self._event_task = None
        self._audio_task = None
        self._video_task = None
        self._join_message_queue: list = []

        # Input and ouput sample rates. They will be initialize on setup().
        self._in_sample_rate = 0
        self._out_sample_rate = 0

        self._speaker: VirtualSpeakerDevice | None = None
        self._camera_track: DailyVideoTrack | None = None
        self._microphone_track: DailyAudioTrack | None = None
        self._custom_audio_tracks: dict[str, DailyAudioTrack] = {}
        # Custom video tracks will also include `screenVideo`.
        self._custom_video_tracks: dict[str, DailyVideoTrack] = {}

    def _speaker_name(self):
        """Generate a unique virtual speaker name for this client instance."""
        return f"speaker-{self}"

    def _in_call(self) -> bool:
        """Whether the client is in a call, even if signalling is reconnecting."""
        return self._call_state in (_CallState.JOINED, _CallState.INTERRUPTED)

    @property
    def room_url(self) -> str:
        """Get the Daily room URL.

        Returns:
            The room URL this client is connected to.
        """
        return self._room_url

    @property
    def participant_id(self) -> str:
        """Get the participant ID for this client.

        Returns:
            The participant ID assigned by Daily.
        """
        return self._participant_id

    @property
    def in_sample_rate(self) -> int:
        """Get the input audio sample rate.

        Returns:
            The input sample rate in Hz.
        """
        return self._in_sample_rate

    @property
    def out_sample_rate(self) -> int:
        """Get the output audio sample rate.

        Returns:
            The output sample rate in Hz.
        """
        return self._out_sample_rate

    async def send_message(
        self, frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame
    ) -> CallClientError | None:
        """Send an application message to participants.

        Args:
            frame: The message frame to send.

        Returns:
            An error description, or None on success.
        """
        if self._call_state == _CallState.NOT_JOINED:
            self._join_message_queue.append(frame)
            return None

        # The call ended or signalling is reconnecting, either of which is
        # reported when it happens. Reporting every dropped message would let a
        # processor that relays errors as app messages (e.g. RTVIProcessor) feed
        # on its own failures.
        if self._call_state != _CallState.JOINED:
            return None

        participant_id = None
        if isinstance(
            frame, (DailyOutputTransportMessageFrame, DailyOutputTransportMessageUrgentFrame)
        ):
            participant_id = frame.participant_id

        future = self._get_event_loop().create_future()
        self._client.send_app_message(
            frame.message, participant_id, completion=completion_callback(future)
        )
        return await future

    async def read_next_audio_frame(self) -> InputAudioRawFrame | None:
        """Reads the next 20ms audio frame from the virtual speaker."""
        if not self._speaker:
            return None

        sample_rate = self._in_sample_rate
        num_channels = self._params.audio_in_channels
        num_frames = int(sample_rate / 100) * 2  # 20ms of audio

        future = self._get_event_loop().create_future()
        self._speaker.read_frames(num_frames, completion=completion_callback(future))
        audio = await future

        if len(audio) > 0:
            return InputAudioRawFrame(
                audio=audio, sample_rate=sample_rate, num_channels=num_channels
            )
        else:
            # If we don't read any audio it could be there's no participant
            # connected. daily-python will return immediately if that's the
            # case, so let's sleep for a little bit (i.e. busy wait).
            await asyncio.sleep(0.01)
            return None

    async def register_audio_destination(self, destination: str, auto_silence: bool = True):
        """Register an audio destination for multi-track output.

        Built-in destination ("microphone") is configured at join time so it's
        skipped here.

        Args:
            destination: The destination identifier to register.
            auto_silence: If True, the audio source inserts silence when no audio is available.
                If False, the source waits for audio data. Defaults to True.
        """
        if destination == "screenAudio":
            await self._register_screen_audio_destination(auto_silence=auto_silence)
        else:
            await self._register_custom_audio_destination(destination, auto_silence=auto_silence)

    async def register_video_destination(self, destination: str):
        """Register a video destination for multi-track output.

        Built-in destination ("camera") is configured at join time so it's
        skipped here.

        Args:
            destination: The destination identifier to register.

        """
        if destination == "screenVideo":
            await self._register_screen_video_destination()
        else:
            await self._register_custom_video_destination(destination)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Write an audio frame to the appropriate audio track.

        Args:
            frame: The audio frame to write.

        Returns:
            True if the audio frame was written successfully, False otherwise.
        """
        future = self._get_event_loop().create_future()

        destination = frame.transport_destination
        audio_source: CustomAudioSource | None = None
        if not destination and self._microphone_track:
            audio_source = self._microphone_track.source
        elif destination and destination in self._custom_audio_tracks:
            track = self._custom_audio_tracks[destination]
            audio_source = track.source

        if audio_source:
            audio_source.write_frames(frame.audio, completion=completion_callback(future))
        else:
            logger.warning(f"{self} unable to write audio frames to destination [{destination}]")
            future.set_result(0)

        num_frames = await future
        return num_frames > 0

    async def write_video_frame(self, frame: OutputImageRawFrame) -> bool:
        """Write a video frame to the appropriate video track.

        Args:
            frame: The image frame to write.

        Returns:
            True if the video frame was written successfully, False otherwise.
        """
        destination = frame.transport_destination
        video_source: CustomVideoSource | None = None
        if (not destination or destination == "camera") and self._camera_track:
            video_source = self._camera_track.source
        elif destination and destination in self._custom_video_tracks:
            track = self._custom_video_tracks[destination]
            video_source = track.source

        if video_source:
            video_source.write_frame(frame.image)
            return True
        else:
            logger.warning(f"{self} unable to write video frames to destination [{destination}]")
            return False

    @acquires("client")
    async def setup(self, setup: FrameProcessorSetup):
        """Setup the client with task manager and event queues.

        Args:
            setup: The frame processor setup configuration.
        """
        self._task_manager = setup.task_manager

        self._in_sample_rate = self._params.audio_in_sample_rate or setup.audio_in_sample_rate
        self._out_sample_rate = self._params.audio_out_sample_rate or setup.audio_out_sample_rate

        self._event_queue = asyncio.Queue()
        self._event_task = self._task_manager.create_task(
            self._callback_task_handler(self._event_queue),
            f"{self}::event_callback_task",
        )

        if self._params.audio_in_enabled:
            if self._params.audio_in_user_tracks and not self._audio_task and self._task_manager:
                self._audio_queue = asyncio.Queue()
                self._audio_task = self._task_manager.create_task(
                    self._callback_task_handler(self._audio_queue),
                    f"{self}::audio_callback_task",
                )
            elif not self._speaker:
                self._speaker = Daily.create_speaker_device(
                    self._speaker_name(),
                    sample_rate=self._in_sample_rate,
                    channels=self._params.audio_in_channels,
                    non_blocking=True,
                )
                Daily.select_speaker_device(self._speaker_name())

        if self._params.video_in_enabled and not self._video_task and self._task_manager:
            self._video_queue = asyncio.Queue()
            self._video_task = self._task_manager.create_task(
                self._callback_task_handler(self._video_queue),
                f"{self}::video_callback_task",
            )
        if (
            self._params.video_out_enabled
            and self._params.camera_out_enabled
            and not self._camera_track
        ):
            video_source = CustomVideoSource(
                self._params.video_out_width,
                self._params.video_out_height,
                self._params.video_out_color_format,
            )
            video_track = CustomVideoTrack(video_source)
            self._camera_track = DailyVideoTrack(source=video_source, track=video_track)

        if (
            self._params.audio_out_enabled
            and self._params.microphone_out_enabled
            and not self._microphone_track
        ):
            logger.debug(
                f"Creating custom audio source, auto silence {self._params.audio_out_auto_silence}"
            )
            audio_source = CustomAudioSource(
                self._out_sample_rate,
                self._params.audio_out_channels,
                self._params.audio_out_auto_silence,
            )
            audio_track = CustomAudioTrack(audio_source)
            self._microphone_track = DailyAudioTrack(source=audio_source, track=audio_track)

    @releases("client")
    async def cleanup(self):
        """Cleanup client resources and cancel tasks."""
        if self._event_task and self._task_manager:
            await self._task_manager.cancel_task(self._event_task)
            self._event_task = None
        if self._audio_task and self._task_manager:
            await self._task_manager.cancel_task(self._audio_task)
            self._audio_task = None
        if self._video_task and self._task_manager:
            await self._task_manager.cancel_task(self._video_task)
            self._video_task = None
        # Stop sends on the event loop before releasing the client in a thread.
        self._call_state = _CallState.LEFT
        self._join_message_queue.clear()
        # Make sure we don't block the event loop in case `client.release()`
        # takes extra time.
        await asyncio.to_thread(self._cleanup)

    @acquires("room")
    async def join(self):
        """Join the Daily room with configured settings."""
        logger.info(f"Joining {self._room_url}")

        # For performance reasons, never subscribe to video streams (unless a
        # video renderer is registered).
        self._client.update_subscription_profiles(
            {"base": {"camera": "unsubscribed", "screenVideo": "unsubscribed"}}
        )

        self._client.set_user_name(self._bot_name)

        (data, error) = await self._join()

        if error:
            error_msg = f"Error joining {self._room_url}: {error}"
            logger.error(error_msg)
            await self._callbacks.on_error(error_msg)
            return

        self._call_state = _CallState.JOINED

        participant_id = data.get("participants", {}).get("local", {}).get("id")
        meeting_id = data.get("meetingSession", {}).get("id")
        logger.info(
            f"Joined {self._room_url}. Participant ID: {participant_id}, Meeting ID: {meeting_id}"
        )

        await self._callbacks.on_joined(data)

        self._joined_event.set()

        await self._flush_join_messages()

    async def _join(self) -> tuple[Any, Any]:
        """Execute the actual room join operation.

        Returns:
            The ``(data, error)`` pair from the join completion; ``data`` is
            the join payload on success, ``error`` an error message otherwise.
        """
        if not self._client:
            return (None, "Daily client not initialized")

        future = self._get_event_loop().create_future()

        camera_enabled = self._params.video_out_enabled and self._params.camera_out_enabled
        microphone_enabled = self._params.audio_out_enabled and self._params.microphone_out_enabled

        client_settings: dict[str, Any] = {
            "inputs": {
                "camera": {
                    "isEnabled": camera_enabled,
                    "settings": {
                        "customTrack": {
                            "id": self._camera_track.track.id
                            if self._camera_track
                            else "no-camera-track"
                        }
                    },
                },
                "microphone": {
                    "isEnabled": microphone_enabled,
                    "settings": {
                        "customTrack": {
                            "id": self._microphone_track.track.id
                            if self._microphone_track
                            else "no-microphone-track"
                        }
                    },
                },
            },
            "publishing": {
                "camera": {
                    "isPublishing": camera_enabled,
                    "sendSettings": self._params.camera_out_send_settings
                    if self._params.camera_out_send_settings
                    else {},
                },
                "microphone": {
                    "isPublishing": microphone_enabled,
                    "sendSettings": {
                        "channelConfig": "stereo"
                        if self._params.audio_out_channels == 2
                        else "mono",
                        "bitrate": self._params.audio_out_bitrate,
                    },
                },
            },
        }
        if self._params.initial_receive_bitrate is not None:
            client_settings["connection"] = {
                "initialReceiveBitrate": self._params.initial_receive_bitrate
            }

        self._client.join(
            self._room_url,
            self._token,
            completion=completion_callback(future),
            client_settings=client_settings,
        )

        return await future

    @releases("room")
    async def leave(self):
        """Leave the Daily room and cleanup resources."""
        # Transport not joined, ignore.
        if self._call_state == _CallState.NOT_JOINED:
            return

        # A call that ended without leave() has nothing left to leave.
        call_ended = self._call_state == _CallState.LEFT

        self._call_state = _CallState.LEFT
        self._joined_event.clear()

        logger.info(f"Leaving {self._room_url}")

        # Call callback before leaving.
        await self._callbacks.on_before_leave()

        # Remove any custom tracks, if any.
        for track_name, _ in self._custom_audio_tracks.items():
            await self.remove_custom_audio_track(track_name)
        for track_name, _ in self._custom_video_tracks.items():
            await self.remove_custom_video_track(track_name)

        error = None if call_ended else await self._leave()
        if not error:
            logger.info(f"Left {self._room_url}")
            await self._callbacks.on_left()
        else:
            error_msg = f"Error leaving {self._room_url}: {error}"
            logger.error(error_msg)
            await self._callbacks.on_error(error_msg)

    async def _leave(self):
        """Execute the actual room leave operation."""
        if not self._client:
            return

        future = self._get_event_loop().create_future()
        self._client.leave(completion=completion_callback(future))
        return await future

    def _cleanup(self):
        """Cleanup the Daily client instance."""
        if self._client:
            self._client.release()
            # The client is not usable after release(); the None breaks the
            # declared CallClient type on purpose so a double cleanup is a
            # no-op.
            self._client = None  # pyright: ignore[reportAttributeAccessIssue]

    def participants(self) -> Mapping[str, Any]:
        """Get current participants in the room.

        Returns:
            Dictionary of participants keyed by participant ID.
        """
        return self._client.participants()

    def participant_counts(self) -> Mapping[str, Any]:
        """Get participant count information.

        Returns:
            Dictionary with participant count details.
        """
        return self._client.participant_counts()

    async def start_dialout(self, settings) -> tuple[str, CallClientError | None]:
        """Start a dial-out call to a phone number.

        Args:
            settings: Dial-out configuration settings.

        Returns:
            A ``(session_id, error)`` pair; ``error`` is None on success.
        """
        future = self._get_event_loop().create_future()
        self._client.start_dialout(settings, completion=completion_callback(future))
        return await future

    async def stop_dialout(self, participant_id) -> CallClientError | None:
        """Stop a dial-out call for a specific participant.

        Args:
            participant_id: ID of the participant to stop dial-out for.

        Returns:
            An error description, or None on success.
        """
        future = self._get_event_loop().create_future()
        self._client.stop_dialout(participant_id, completion=completion_callback(future))
        return await future

    async def send_dtmf(self, settings) -> CallClientError | None:
        """Send DTMF tones during a call.

        Args:
            settings: DTMF settings including tones and target session.

        Returns:
            An error description, or None on success.
        """
        session_id = (
            settings.get("sessionId") or self._dial_out_session_id or self._dial_in_session_id
        )
        if not session_id:
            if self._dial_session_ended:
                logger.debug(f"{self._transport_name}: dial session ended, DTMF not sent")
                return None
            return "Can't send DTMF if 'sessionId' is not set"

        settings = {**settings, "sessionId": session_id}

        future = self._get_event_loop().create_future()
        self._client.send_dtmf(settings, completion=completion_callback(future))
        return await future

    async def sip_call_transfer(self, settings) -> CallClientError | None:
        """Transfer a SIP call to another destination.

        Args:
            settings: SIP call transfer settings.

        Returns:
            An error description, or None on success.
        """
        session_id = (
            settings.get("sessionId") or self._dial_out_session_id or self._dial_in_session_id
        )
        if not session_id:
            if self._dial_session_ended:
                logger.debug(
                    f"{self._transport_name}: dial session ended, SIP call transfer not sent"
                )
                return None
            return "Can't transfer SIP call if 'sessionId' is not set"

        settings = {**settings, "sessionId": session_id}

        future = self._get_event_loop().create_future()
        self._client.sip_call_transfer(settings, completion=completion_callback(future))
        return await future

    async def sip_refer(self, settings) -> CallClientError | None:
        """Send a SIP REFER request.

        Args:
            settings: SIP REFER settings.

        Returns:
            An error description, or None on success.
        """
        session_id = (
            settings.get("sessionId") or self._dial_out_session_id or self._dial_in_session_id
        )
        if not session_id:
            if self._dial_session_ended:
                logger.debug(f"{self._transport_name}: dial session ended, SIP REFER not sent")
                return None
            return "Can't perform SIP REFER if 'sessionId' is not set"

        settings = {**settings, "sessionId": session_id}

        future = self._get_event_loop().create_future()
        self._client.sip_refer(settings, completion=completion_callback(future))
        return await future

    async def start_recording(
        self, streaming_settings, stream_id, force_new
    ) -> tuple[str, CallClientError | None]:
        """Start recording the call.

        Args:
            streaming_settings: Recording configuration settings.
            stream_id: Unique identifier for the recording stream.
            force_new: Whether to force a new recording session.

        Returns:
            A ``(stream_id, error)`` pair; ``error`` is None on success.
        """
        future = self._get_event_loop().create_future()
        self._client.start_recording(
            streaming_settings, stream_id, force_new, completion=completion_callback(future)
        )
        return await future

    async def stop_recording(self, stream_id) -> CallClientError | None:
        """Stop recording the call.

        Args:
            stream_id: Unique identifier for the recording stream to stop.

        Returns:
            An error description, or None on success.
        """
        future = self._get_event_loop().create_future()
        self._client.stop_recording(stream_id, completion=completion_callback(future))
        return await future

    async def start_transcription(self, settings) -> CallClientError | None:
        """Start transcription for the call.

        Args:
            settings: Transcription configuration settings.

        Returns:
            An error description, or None on success.
        """
        if not self._token:
            return "Transcription can't be started without a room token"

        future = self._get_event_loop().create_future()
        self._client.start_transcription(settings=settings, completion=completion_callback(future))
        return await future

    async def stop_transcription(self) -> CallClientError | None:
        """Stop transcription for the call.

        Returns:
            An error description, or None on success.
        """
        if not self._token:
            return "Transcription can't be stopped without a room token"

        future = self._get_event_loop().create_future()
        self._client.stop_transcription(completion=completion_callback(future))
        return await future

    async def send_prebuilt_chat_message(
        self, message: str, user_name: str | None = None
    ) -> CallClientError | None:
        """Send a chat message to Daily's Prebuilt main room.

        Args:
            message: The chat message to send.
            user_name: Optional user name that will appear as sender of the message.

        Returns:
            An error description, or None on success.
        """
        if self._call_state != _CallState.JOINED:
            return "Can't send message if not joined"

        future = self._get_event_loop().create_future()
        self._client.send_prebuilt_chat_message(
            message, user_name=user_name, completion=completion_callback(future)
        )
        return await future

    async def capture_participant_transcription(self, participant_id: str):
        """Enable transcription capture for a specific participant.

        Args:
            participant_id: ID of the participant to capture transcription for.
        """
        if not self._params.transcription_enabled:
            return

        self._transcription_ids.append(participant_id)
        if self._in_call() and self._transcription_status:
            await self.update_transcription(self._transcription_ids)

    async def capture_participant_audio(
        self,
        participant_id: str,
        callback: Callable,
        audio_source: str = "microphone",
        sample_rate: int = 16000,
        callback_interval_ms: int = 20,
    ):
        """Capture audio from a specific participant.

        Args:
            participant_id: ID of the participant to capture audio from.
            callback: Callback function to handle audio data.
            audio_source: Audio source to capture (microphone, screenAudio, or custom).
            sample_rate: Desired sample rate for audio capture.
            callback_interval_ms: Interval between audio callbacks in milliseconds.
        """
        # Only enable the desired audio source subscription on this participant.
        if audio_source in ("microphone", "screenAudio"):
            media = {"media": {audio_source: "subscribed"}}
        else:
            media = {"media": {"customAudio": {audio_source: "subscribed"}}}

        await self.update_subscriptions(participant_settings={participant_id: media})

        self._audio_renderers.setdefault(participant_id, {})[audio_source] = callback

        logger.debug(
            f"Starting to capture [{audio_source}] audio from participant {participant_id}"
        )

        self._client.set_audio_renderer(
            participant_id,
            self._audio_data_received,
            audio_source=audio_source,
            sample_rate=sample_rate,
            callback_interval_ms=callback_interval_ms,
        )

    async def capture_participant_video(
        self,
        participant_id: str,
        callback: Callable,
        framerate: int | None = 30,
        video_source: str = "camera",
        color_format: str = "RGB",
    ):
        """Capture video from a specific participant.

        Args:
            participant_id: ID of the participant to capture video from.
            callback: Callback function to handle video frames.
            framerate: Desired framerate for video capture.
            video_source: Video source to capture (camera, screenVideo, or custom).
            color_format: Color format for video frames.
        """
        # Only enable the desired audio source subscription on this participant.
        if video_source in ("camera", "screenVideo"):
            media = {"media": {video_source: "subscribed"}}
        else:
            media = {"media": {"customVideo": {video_source: "subscribed"}}}

        await self.update_subscriptions(participant_settings={participant_id: media})

        self._video_renderers.setdefault(participant_id, {})[video_source] = callback

        logger.debug(
            f"Starting to capture [{video_source}] video from participant {participant_id}"
        )

        self._client.set_video_renderer(
            participant_id,
            self._video_frame_received,
            video_source=video_source,
            color_format=color_format,
        )

    async def add_custom_audio_track(
        self,
        track_name: str,
        params: DailyCustomAudioTrackParams | None = None,
        auto_silence: bool = True,
    ) -> DailyAudioTrack:
        """Add a custom audio track for multi-stream output.

        Args:
            track_name: Name for the custom audio track.
            params: Optional per-track configuration for sample rate, channels, and sendSettings.
            auto_silence: If True, the audio source inserts silence when no audio is available.
                If False, the source waits for audio data. Defaults to True.

        Returns:
            The created DailyAudioTrack instance.
        """
        future = self._get_event_loop().create_future()

        track = await self._create_audio_track(params, auto_silence)

        self._client.add_custom_audio_track(
            track_name=track_name,
            audio_track=track.track,
            ignore_audio_level=True,
            completion=completion_callback(future),
        )

        await future

        return track

    async def remove_custom_audio_track(self, track_name: str) -> CallClientError | None:
        """Remove a custom audio track.

        Args:
            track_name: Name of the custom audio track to remove.

        Returns:
            An error description, or None on success.
        """
        if track_name == "screenAudio":
            return
        future = self._get_event_loop().create_future()
        self._client.remove_custom_audio_track(
            track_name=track_name,
            completion=completion_callback(future),
        )
        return await future

    async def add_custom_video_track(
        self,
        track_name: str,
        params: DailyCustomVideoTrackParams | None = None,
    ) -> DailyVideoTrack:
        """Add a custom video track for multi-stream output.

        Args:
            track_name: Name for the custom video track.
            params: Optional per-track configuration for dimensions, color format, and sendSettings.

        Returns:
            The created DailyVideoTrack instance.
        """
        future = self._get_event_loop().create_future()

        video_track = await self._create_video_track(params)

        self._client.add_custom_video_track(
            track_name=track_name,
            video_track=video_track.track,
            completion=completion_callback(future),
        )

        await future

        return video_track

    async def remove_custom_video_track(self, track_name: str) -> CallClientError | None:
        """Remove a custom video track.

        Args:
            track_name: Name of the custom video track to remove.

        Returns:
            An error description, or None on success.
        """
        if track_name == "screenVideo":
            return
        future = self._get_event_loop().create_future()
        self._client.remove_custom_video_track(
            track_name=track_name,
            completion=completion_callback(future),
        )
        return await future

    async def update_transcription(
        self, participants=None, instance_id=None
    ) -> CallClientError | None:
        """Update transcription settings for specific participants.

        Args:
            participants: List of participant IDs to enable transcription for.
            instance_id: Optional transcription instance ID.

        Returns:
            An error description, or None on success.
        """
        future = self._get_event_loop().create_future()
        self._client.update_transcription(
            participants, instance_id, completion=completion_callback(future)
        )
        return await future

    async def update_subscriptions(
        self, participant_settings=None, profile_settings=None
    ) -> CallClientError | None:
        """Update media subscription settings.

        Args:
            participant_settings: Per-participant subscription settings.
            profile_settings: Global subscription profile settings.

        Returns:
            An error description, or None on success.
        """
        future = self._get_event_loop().create_future()
        self._client.update_subscriptions(
            participant_settings=participant_settings,
            profile_settings=profile_settings,
            completion=completion_callback(future),
        )
        return await future

    async def update_publishing(
        self, publishing_settings: Mapping[str, Any]
    ) -> CallClientError | None:
        """Update media publishing settings.

        Args:
            publishing_settings: Publishing configuration settings.

        Returns:
            An error description, or None on success.
        """
        future = self._get_event_loop().create_future()
        self._client.update_publishing(
            publishing_settings=publishing_settings,
            completion=completion_callback(future),
        )
        return await future

    async def update_remote_participants(
        self, remote_participants: Mapping[str, Any]
    ) -> CallClientError | None:
        """Update settings for remote participants.

        Args:
            remote_participants: Remote participant configuration settings.

        Returns:
            An error description, or None on success.
        """
        future = self._get_event_loop().create_future()
        self._client.update_remote_participants(
            remote_participants=remote_participants, completion=completion_callback(future)
        )
        return await future

    async def _create_audio_track(
        self,
        params: DailyCustomAudioTrackParams | None = None,
        auto_silence: bool = True,
    ) -> DailyAudioTrack:
        """Create an audio track for the given parameters."""
        sample_rate = params.sample_rate if params and params.sample_rate else self._out_sample_rate
        channels = params.channels if params else 1

        audio_source = CustomAudioSource(sample_rate, channels, auto_silence)
        audio_track = CustomAudioTrack(audio_source)

        return DailyAudioTrack(source=audio_source, track=audio_track)

    async def _create_video_track(
        self,
        params: DailyCustomVideoTrackParams | None = None,
    ) -> DailyVideoTrack:
        """Create a video track for the given parameters."""
        width = params.width if params else self._params.video_out_width
        height = params.height if params else self._params.video_out_height
        color_format = params.color_format if params else self._params.video_out_color_format

        video_source = CustomVideoSource(width, height, color_format)

        video_track = CustomVideoTrack(video_source)

        return DailyVideoTrack(source=video_source, track=video_track)

    async def _register_custom_audio_destination(self, destination: str, auto_silence: bool = True):
        """Register a custom audio destination for multi-track output."""
        params = (self._params.custom_audio_track_params or {}).get(destination)
        self._custom_audio_tracks[destination] = await self.add_custom_audio_track(
            destination, params=params, auto_silence=auto_silence
        )
        publishing: dict[str, Any] = {"customAudio": {destination: True}}
        if params and params.send_settings:
            publishing["customAudio"][destination] = {"sendSettings": params.send_settings}
        self._client.update_publishing(publishing)

    async def _register_screen_audio_destination(self, auto_silence: bool = True):
        """Register screen audio destination track."""
        params = (self._params.custom_audio_track_params or {}).get("screenAudio")

        audio_track = await self._create_audio_track(params, auto_silence)
        self._custom_audio_tracks["screenAudio"] = audio_track

        # screenAudio input settings.
        inputs: dict[str, Any] = {
            "screenAudio": {
                "isEnabled": True,
                "settings": {"customTrack": {"id": audio_track.track.id}},
            }
        }
        self._client.update_inputs(inputs)

        # screenAudio publishing settings.
        publishing: dict[str, Any] = {"screenAudio": True}
        if params and params.send_settings:
            publishing["screenAudio"] = {"sendSettings": params.send_settings}
        self._client.update_publishing(publishing)

    async def _register_screen_video_destination(self):
        """Register screen video destination track."""
        params = (self._params.custom_video_track_params or {}).get("screenVideo")

        video_track = await self._create_video_track(params)
        self._custom_video_tracks["screenVideo"] = video_track

        # screenVideo inpupts settings.
        inputs: dict[str, Any] = {
            "screenVideo": {
                "isEnabled": True,
                "settings": {"customTrack": {"id": video_track.track.id}},
            }
        }
        self._client.update_inputs(inputs)

        # screenVideo publishing settings.
        publishing: dict[str, Any] = {"screenVideo": True}
        if params and params.send_settings:
            publishing["screenVideo"] = {"sendSettings": params.send_settings}
        self._client.update_publishing(publishing)

    async def _register_custom_video_destination(self, destination: str):
        """Register a custom video destination for multi-track output."""
        params = (self._params.custom_video_track_params or {}).get(destination)
        self._custom_video_tracks[destination] = await self.add_custom_video_track(
            destination, params=params
        )
        publishing: dict[str, Any] = {"customVideo": {destination: True}}
        if params and params.send_settings:
            publishing["customVideo"][destination] = {"sendSettings": params.send_settings}
        self._client.update_publishing(publishing)

    #
    #
    # Daily (EventHandler)
    #

    def on_active_speaker_changed(self, participant):
        """Handle active speaker change events.

        Args:
            participant: The new active speaker participant info.
        """
        self._call_event_callback(self._callbacks.on_active_speaker_changed, participant)

    def on_app_message(self, message: Any, sender: str):
        """Handle application message events.

        Args:
            message: The received message data.
            sender: ID of the message sender.
        """
        self._call_event_callback(self._callbacks.on_app_message, message, sender)

    def on_call_state_updated(self, state: str):
        """Handle call state update events.

        Args:
            state: The new call state.
        """
        self._call_event_callback(self._handle_call_state_updated, state)

    def on_dialin_connected(self, data: Any):
        """Handle dial-in connected events.

        Args:
            data: Dial-in connection data.
        """
        self._dial_in_session_id = data["sessionId"] if "sessionId" in data else ""
        self._dial_session_ended = False
        self._call_event_callback(self._callbacks.on_dialin_connected, data)

    def on_dialin_ready(self, data: Mapping[str, Any] | str):
        """Handle dial-in ready events.

        Args:
            data: The dial-in ready data. Newer `daily-python` versions send a
                mapping with a `sipEndpoint` key, older ones send the SIP
                endpoint string.
        """
        self._call_event_callback(self._callbacks.on_dialin_ready, data)

    def on_dialin_stopped(self, data: Any):
        """Handle dial-in stopped events.

        Args:
            data: Dial-in stop data.
        """
        # Cleanup only if our session stopped.
        if data.get("sessionId") == self._dial_in_session_id:
            self._dial_in_session_id = ""
            self._dial_session_ended = True
        self._call_event_callback(self._callbacks.on_dialin_stopped, data)

    def on_dialin_error(self, data: Any):
        """Handle dial-in error events.

        Args:
            data: Dial-in error data.
        """
        # Cleanup only if our session errored out.
        if data.get("sessionId") == self._dial_in_session_id:
            self._dial_in_session_id = ""
            self._dial_session_ended = True
        self._call_event_callback(self._callbacks.on_dialin_error, data)

    def on_dialin_warning(self, data: Any):
        """Handle dial-in warning events.

        Args:
            data: Dial-in warning data.
        """
        self._call_event_callback(self._callbacks.on_dialin_warning, data)

    def on_dialout_answered(self, data: Any):
        """Handle dial-out answered events.

        Args:
            data: Dial-out answered data.
        """
        self._call_event_callback(self._callbacks.on_dialout_answered, data)

    def on_dialout_connected(self, data: Any):
        """Handle dial-out connected events.

        Args:
            data: Dial-out connection data.
        """
        self._dial_out_session_id = data["sessionId"] if "sessionId" in data else ""
        self._dial_session_ended = False
        self._call_event_callback(self._callbacks.on_dialout_connected, data)

    def on_dialout_stopped(self, data: Any):
        """Handle dial-out stopped events.

        Args:
            data: Dial-out stop data.
        """
        # Cleanup only if our session stopped.
        if data.get("sessionId") == self._dial_out_session_id:
            self._dial_out_session_id = ""
            self._dial_session_ended = True
        self._call_event_callback(self._callbacks.on_dialout_stopped, data)

    def on_dialout_error(self, data: Any):
        """Handle dial-out error events.

        Args:
            data: Dial-out error data.
        """
        # Cleanup only if our session errored out.
        if data.get("sessionId") == self._dial_out_session_id:
            self._dial_out_session_id = ""
            self._dial_session_ended = True
        self._call_event_callback(self._callbacks.on_dialout_error, data)

    def on_dialout_warning(self, data: Any):
        """Handle dial-out warning events.

        Args:
            data: Dial-out warning data.
        """
        self._call_event_callback(self._callbacks.on_dialout_warning, data)

    def on_dtmf_event(self, data: Any):
        """Handle incoming DTMF events.

        Args:
            data: DTMF data.
        """
        self._call_event_callback(self._callbacks.on_dtmf_event, data)

    def on_network_connection_status_updated(self, status: Mapping[str, Any]):
        """Handle network connection status events.

        Args:
            status: The connection ("signalling", "sendTransport" or
                "recvTransport") and its event ("connected" or "interrupted").
        """
        self._call_event_callback(self._handle_network_connection_status_updated, status)

    def on_participant_joined(self, participant):
        """Handle participant joined events.

        Args:
            participant: The participant that joined.
        """
        self._call_event_callback(self._callbacks.on_participant_joined, participant)

    def on_participant_left(self, participant, reason):
        """Handle participant left events.

        Args:
            participant: The participant that left.
            reason: Reason for leaving.
        """
        self._call_event_callback(self._callbacks.on_participant_left, participant, reason)

    def on_participant_updated(self, participant):
        """Handle participant updated events.

        Args:
            participant: The updated participant info.
        """
        self._call_event_callback(self._callbacks.on_participant_updated, participant)

    def on_transcription_started(self, status):
        """Handle transcription started events.

        Args:
            status: Transcription start status.
        """
        logger.debug(f"Transcription started: {status}")
        self._transcription_status = status

        # Daily reports this for every transcription in the room, not just ours,
        # and an empty allow-list tells it to transcribe nobody.
        if not self._params.transcription_enabled:
            return

        self._call_event_callback(self.update_transcription, self._transcription_ids)

    def on_transcription_stopped(self, stopped_by, stopped_by_error):
        """Handle transcription stopped events.

        Args:
            stopped_by: Who stopped the transcription.
            stopped_by_error: Whether stopped due to error.
        """
        logger.debug("Transcription stopped")
        self._call_event_callback(
            self._callbacks.on_transcription_stopped, stopped_by, stopped_by_error
        )

    def on_transcription_error(self, message):
        """Handle transcription error events.

        Args:
            message: Error message.
        """
        self._call_event_callback(self._callbacks.on_transcription_error, message)

    def on_transcription_message(self, message):
        """Handle transcription message events.

        Args:
            message: The transcription message data.
        """
        self._call_event_callback(self._callbacks.on_transcription_message, message)

    def on_recording_started(self, status):
        """Handle recording started events.

        Args:
            status: Recording start status.
        """
        logger.debug(f"Recording started: {status}")
        self._call_event_callback(self._callbacks.on_recording_started, status)

    def on_recording_stopped(self, stream_id):
        """Handle recording stopped events.

        Args:
            stream_id: ID of the stopped recording stream.
        """
        logger.debug(f"Recording stopped: {stream_id}")
        self._call_event_callback(self._callbacks.on_recording_stopped, stream_id)

    def on_recording_error(self, stream_id, message):
        """Handle recording error events.

        Args:
            stream_id: ID of the recording stream with error.
            message: Error message.
        """
        logger.error(f"Recording error for {stream_id}: {message}")
        self._call_event_callback(self._callbacks.on_recording_error, stream_id, message)

    #
    # Daily (CallClient callbacks)
    #

    def _audio_data_received(self, participant_id: str, audio_data: AudioData, audio_source: str):
        """Handle received audio data from participants."""
        callback = self._audio_renderers[participant_id][audio_source]
        self._call_audio_callback(callback, participant_id, audio_data, audio_source)

    def _video_frame_received(
        self, participant_id: str, video_frame: VideoFrame, video_source: str
    ):
        """Handle received video frames from participants."""
        callback = self._video_renderers[participant_id][video_source]
        self._call_video_callback(callback, participant_id, video_frame, video_source)

    #
    # Queue callbacks handling
    #

    def _call_audio_callback(self, callback, *args):
        """Queue an audio callback for async execution."""
        self._call_async_callback(self._audio_queue, callback, *args)

    def _call_video_callback(self, callback, *args):
        """Queue a video callback for async execution."""
        self._call_async_callback(self._video_queue, callback, *args)

    def _call_event_callback(self, callback, *args):
        """Queue an event callback for async execution."""
        self._call_async_callback(self._event_queue, callback, *args)

    def _call_async_callback(self, queue: asyncio.Queue, callback, *args):
        """Queue a callback for async execution on the event loop."""
        try:
            future = asyncio.run_coroutine_threadsafe(
                queue.put((callback, *args)), self._get_event_loop()
            )
            future.result()
        except FuturesCancelledError:
            pass

    async def _callback_task_handler(self, queue: asyncio.Queue):
        """Handle queued callbacks from the specified queue."""
        while True:
            # Wait to process any callback until we are joined.
            await self._joined_event.wait()
            (callback, *args) = await queue.get()
            # A failing callback must not end this task, or every later
            # callback on this queue would be dropped.
            try:
                await callback(*args)
            except Exception:
                logger.exception(f"{self} uncaught exception in callback {callback.__name__}")
            finally:
                queue.task_done()

    async def _flush_join_messages(self):
        """Send any messages that were queued before join completed."""
        for frame in self._join_message_queue:
            await self.send_message(frame)
        self._join_message_queue.clear()

    async def _handle_call_state_updated(self, state: str):
        """Track whether app messages can still be sent, then report the state."""
        # leave() moves to LEFT before leaving, so reaching "left" while still
        # in the call means the call ended underneath us.
        if state == "left" and self._in_call():
            self._call_state = _CallState.LEFT
            await self._callbacks.on_error(
                f"Disconnected from {self._room_url}; app messages will not be sent"
            )
        await self._callbacks.on_call_state_updated(state)

    async def _handle_network_connection_status_updated(self, status: Mapping[str, Any]):
        """Track whether signalling can carry app messages, then report the status."""
        # An interruption is a warning, not an error: daily-core reconnects on
        # its own, and the event lets the application react if it wants to.
        if status.get("connection") == "signalling":
            event = status.get("event")
            if event == "interrupted" and self._call_state == _CallState.JOINED:
                self._call_state = _CallState.INTERRUPTED
                logger.warning(
                    f"Signalling to {self._room_url} interrupted; "
                    "app messages will not be sent until it reconnects"
                )
            elif event == "connected" and self._call_state == _CallState.INTERRUPTED:
                self._call_state = _CallState.JOINED
                logger.info(f"Signalling to {self._room_url} reconnected")
        await self._callbacks.on_network_connection_status_updated(status)

    def _get_event_loop(self) -> asyncio.AbstractEventLoop:
        """Get the event loop from the task manager."""
        if not self._task_manager:
            raise Exception(f"{self}: missing task manager (pipeline not started?)")
        return self._task_manager.get_event_loop()

    def __str__(self):
        """String representation of the DailyTransportClient."""
        return f"{self._transport_name}::DailyTransportClient"


class DailyInputTransport(BaseInputTransport):
    """Handles incoming media streams and events from Daily calls.

    Processes incoming audio, video, transcriptions and other events from Daily
    room participants, including participant media capture and event forwarding.
    """

    def __init__(
        self,
        transport: BaseTransport,
        client: DailyTransportClient,
        params: DailyParams,
        **kwargs,
    ):
        """Initialize the Daily input transport.

        Args:
            transport: The parent transport instance.
            client: DailyTransportClient instance.
            params: Configuration parameters.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(params, **kwargs)

        self._transport = transport
        self._client = client
        self._params = params

        self._video_samplers = _VideoInSamplers()

        # Whether we have started audio streaming.
        self._streaming_started = False

        # Store the list of participants we should stream. This is necessary in
        # case we don't start streaming right away.
        self._capture_participant_audio = []

        # Audio task when using a virtual speaker (i.e. no user tracks).
        self._audio_in_task: asyncio.Task | None = None

    def _supports_video_in_source(self, video_source: str) -> bool:
        """Whether this transport captures a video source listed in ``video_in_sources``.

        Args:
            video_source: The video source.

        Returns:
            Always ``True``: Daily captures the camera, the screen share and
            custom tracks.
        """
        return True

    async def setup(self, setup: FrameProcessorSetup):
        """Setup the input transport with shared client setup.

        Args:
            setup: The frame processor setup configuration.
        """
        await super().setup(setup)

        await self._client.setup(setup)

        # Join the room.
        await self._client.join()

    async def cleanup(self):
        """Release input transport resources at teardown."""
        await super().cleanup()
        await self._stop_audio_in_task()
        await self._client.cleanup()
        await self._transport.cleanup()

    async def start(self, frame: StartFrame):
        """Start the input transport and join the Daily room.

        Args:
            frame: The start frame containing initialization parameters.
        """
        # Parent start.
        await super().start(frame)

        # Indicate the transport that we are connected.
        await self.set_transport_ready(frame)

        if self._params.audio_in_stream_on_start:
            await self._start_audio_in_streaming()

    async def stop(self, frame: EndFrame):
        """Stop the input transport and leave the Daily room.

        Args:
            frame: The end frame signaling transport shutdown.
        """
        # Parent stop.
        await super().stop(frame)
        await self._teardown()

    async def cancel(self, frame: CancelFrame):
        """Cancel the input transport and leave the Daily room.

        Args:
            frame: The cancel frame signaling immediate cancellation.
        """
        # Parent cancel.
        await super().cancel(frame)
        await self._teardown()

    async def _start_audio_in_streaming(self):
        """Start receiving audio from participants."""
        if not self._params.audio_in_enabled:
            return

        logger.debug("Start receiving audio")

        if self._params.audio_in_enabled:
            if self._params.audio_in_user_tracks:
                # Capture invididual participant tracks.
                for participant_id, audio_source, sample_rate in self._capture_participant_audio:
                    await self._client.capture_participant_audio(
                        participant_id, self._on_participant_audio_data, audio_source, sample_rate
                    )
            elif not self._audio_in_task:
                # Create audio task. It reads audio frames from a single room
                # track and pushes them internally for VAD processing.
                self._audio_in_task = self.create_task(self._audio_in_task_handler())

        self._streaming_started = True

    async def _teardown(self):
        """Leave the room and stop the audio-in task.

        Shared by stop() and cancel(). The room leave is balanced against join()
        via the client's leave counter, so it stays out of cleanup(); the
        audio-in task cancel is also reached from cleanup().
        """
        # Leave the room.
        await self._client.leave()
        # Stop audio thread.
        await self._stop_audio_in_task()

    async def _stop_audio_in_task(self):
        """Cancel the audio-in task if running. Idempotent."""
        if self._audio_in_task:
            await self.cancel_task(self._audio_in_task)
            self._audio_in_task = None

    #
    # FrameProcessor
    #

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames, including user image requests.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, UserImageRequestFrame):
            await self.request_participant_image(frame)

    #
    # Frames
    #

    async def push_transcription_frame(self, frame: TranscriptionFrame | InterimTranscriptionFrame):
        """Push a transcription frame downstream.

        Args:
            frame: The transcription frame to push.
        """
        await self.push_frame(frame)

    async def push_stt_metadata_frame(self):
        """Broadcast STT metadata for Daily's built-in transcription (Deepgram)."""
        await self.broadcast_frame(
            STTMetadataFrame, service_name=self.name, ttfs_p99_latency=DEEPGRAM_TTFS_P99
        )

    async def push_app_message(self, message: Any, sender: str):
        """Push an application message as an urgent transport frame.

        Args:
            message: The message data to send.
            sender: ID of the message sender.
        """
        await self.broadcast_frame(
            DailyInputTransportMessageFrame, message=message, participant_id=sender
        )

    #
    # Audio in
    #

    async def capture_participant_audio(
        self,
        participant_id: str,
        audio_source: str = "microphone",
        sample_rate: int = 16000,
    ):
        """Capture audio from a specific participant.

        Args:
            participant_id: ID of the participant to capture audio from.
            audio_source: Audio source to capture from.
            sample_rate: Desired sample rate for audio capture.
        """
        if self._streaming_started:
            await self._client.capture_participant_audio(
                participant_id, self._on_participant_audio_data, audio_source, sample_rate
            )
        else:
            self._capture_participant_audio.append((participant_id, audio_source, sample_rate))

    async def _on_participant_audio_data(
        self, participant_id: str, audio: AudioData, audio_source: str
    ):
        """Handle received participant audio data."""
        frame = UserAudioRawFrame(
            user_id=participant_id,
            audio=audio.audio_frames,
            sample_rate=audio.sample_rate,
            num_channels=audio.num_channels,
        )
        frame.transport_source = audio_source
        await self.push_audio_frame(frame)

    async def _audio_in_task_handler(self):
        while True:
            frame = await self._client.read_next_audio_frame()
            if frame:
                await self.push_audio_frame(frame)

    #
    # Camera in
    #

    async def capture_participant_video(
        self,
        participant_id: str,
        framerate: int | None = 30,
        video_source: str = "camera",
        color_format: str = "RGB",
        *,
        on_request_only: bool = False,
    ):
        """Capture video from a specific participant.

        Args:
            participant_id: ID of the participant to capture video from.
            framerate: Frames per second to pass on, or ``None`` for every frame. It
                doesn't apply with ``on_request_only``.
            video_source: Video source to capture from.
            color_format: Color format for video frames.
            on_request_only: Pass on only the frames that answer image requests.
        """
        framerate = _capture_framerate(
            framerate, on_request_only, "DailyTransport.capture_participant_video"
        )
        self._video_samplers.capture(participant_id, video_source, framerate)

        await self._client.capture_participant_video(
            participant_id, self._on_participant_video_frame, framerate, video_source, color_format
        )

    async def request_participant_image(self, frame: UserImageRequestFrame):
        """Request a video frame from a specific participant.

        Args:
            frame: The user image request frame.
        """
        video_source = frame.video_source if frame.video_source else "camera"
        participant = self._client.participants().get(frame.user_id)
        if participant and _video_state(participant, video_source) in _STOPPED_VIDEO_STATES:
            error = f"{frame.user_id} isn't sending {video_source} video."
            await self._answer_image_requests([frame], error)
            return

        if not self._video_samplers.add_request(frame.user_id, video_source, frame):
            error = f"No {video_source} video is being captured from {frame.user_id}."
            await self._answer_image_requests([frame], error)

    async def update_participant_video(self, participant: Mapping[str, Any]):
        """Answer the image requests waiting on a participant's video that stopped.

        The sources stay captured, so their frames are sampled again if they restart.

        Args:
            participant: The participant, as in a participant-updated event.
        """
        participant_id = participant["id"]
        media = participant.get("media", {})
        video_sources = ["camera", "screenVideo", *media.get("customVideo", {})]
        for video_source in video_sources:
            if _video_state(participant, video_source) in _STOPPED_VIDEO_STATES:
                requests = self._video_samplers.take_requests(participant_id, video_source)
                error = f"{participant_id} stopped sending {video_source} video."
                await self._answer_image_requests(requests, error)

    async def remove_participant_video(self, participant_id: str):
        """Stop sampling video from a participant who left.

        Args:
            participant_id: ID of the participant who left.
        """
        requests = self._video_samplers.remove_participant(participant_id)
        await self._answer_image_requests(requests, f"{participant_id} left.")

    async def remove_all_video(self):
        """Stop sampling video from every participant, e.g. after leaving the room."""
        requests = self._video_samplers.clear()
        await self._answer_image_requests(requests, "The bot left the room.")

    async def _on_participant_video_frame(
        self, participant_id: str, video_frame: VideoFrame, video_source: str
    ):
        """Handle received participant video frames."""
        render_frame, request_frame = self._video_samplers.sample(participant_id, video_source)

        if render_frame:
            frame = UserImageRawFrame(
                user_id=participant_id,
                image=video_frame.buffer,
                size=(video_frame.width, video_frame.height),
                format=video_frame.color_format,
                text=request_frame.text if request_frame else None,
                append_to_context=request_frame.append_to_context if request_frame else None,
                request=request_frame,
            )
            frame.transport_source = video_source
            await self.push_video_frame(frame)


class DailyOutputTransport(BaseOutputTransport):
    """Handles outgoing media streams and events to Daily calls.

    Manages sending audio, video and other data to Daily calls,
    including audio destination registration and message transmission.
    """

    def __init__(
        self, transport: BaseTransport, client: DailyTransportClient, params: DailyParams, **kwargs
    ):
        """Initialize the Daily output transport.

        Args:
            transport: The parent transport instance.
            client: DailyTransportClient instance.
            params: Configuration parameters.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(params, **kwargs)

        self._transport = transport
        self._client = client
        # Set once a failed send is reported, until a send succeeds.
        self._send_message_failure_reported = False

    async def setup(self, setup: FrameProcessorSetup):
        """Setup the output transport with shared client setup.

        Args:
            setup: The frame processor setup configuration.
        """
        await super().setup(setup)

        await self._client.setup(setup)

        # Join the room.
        await self._client.join()

    async def cleanup(self):
        """Cleanup output transport and shared resources."""
        await super().cleanup()
        await self._client.cleanup()
        await self._transport.cleanup()

    async def start(self, frame: StartFrame):
        """Start the output transport and join the Daily room.

        Args:
            frame: The start frame containing initialization parameters.
        """
        # Parent start.
        await super().start(frame)

        # Indicate the transport that we are connected.
        await self.set_transport_ready(frame)

    async def stop(self, frame: EndFrame):
        """Stop the output transport and leave the Daily room.

        Args:
            frame: The end frame signaling transport shutdown.
        """
        # Parent stop.
        await super().stop(frame)
        await self._teardown()

    async def cancel(self, frame: CancelFrame):
        """Cancel the output transport and leave the Daily room.

        Args:
            frame: The cancel frame signaling immediate cancellation.
        """
        # Parent cancel.
        await super().cancel(frame)
        await self._teardown()

    async def _teardown(self):
        """Leave the room.

        Shared by stop() and cancel(). The room leave is balanced against join()
        via the client's leave counter, so it stays out of cleanup(), which
        releases the shared client through its own teardown.
        """
        await self._client.leave()

    async def _send_message(
        self, frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame
    ):
        """Send a transport message to participants.

        Args:
            frame: The transport message frame to send.
        """
        error = await self._client.send_message(frame)
        if not error:
            self._send_message_failure_reported = False
        # Sends can fail before the client learns signalling is down. Reporting
        # each failure would let a processor that relays errors as app messages
        # (e.g. RTVIProcessor) feed on its own failures.
        elif not self._send_message_failure_reported:
            self._send_message_failure_reported = True
            await self.push_error(f"Unable to send message: {error}")

    async def register_video_destination(self, destination: str):
        """Register a video output destination.

        Args:
            destination: The destination identifier to register.
        """
        await self._client.register_video_destination(destination)

    async def register_audio_destination(self, destination: str):
        """Register an audio output destination.

        Args:
            destination: The destination identifier to register.
        """
        await self._client.register_audio_destination(destination)

    async def write_frame(self, frame: Frame) -> bool:
        """Write audio and video frames, transport messages and DTMF to the Daily call.

        SIP transfer, SIP refer and remote participant update frames are carried
        out once the audio before them has been sent.

        Args:
            frame: The frame to write.

        Returns:
            Whether the transport took the frame.
        """
        written = False
        if isinstance(frame, OutputAudioRawFrame):
            written = await self._write_audio_frame(frame)
        elif isinstance(frame, OutputImageRawFrame):
            written = await self._write_video_frame(frame)
        elif isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            await self._send_message(frame)
            written = True
        elif isinstance(frame, (OutputDTMFFrame, OutputDTMFUrgentFrame)):
            await self._write_dtmf(frame)
            written = True
        else:
            await self._write_transport_frame(frame)
        return written

    async def _write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Write an audio frame to the Daily call.

        Args:
            frame: The audio frame to write.

        Returns:
            True if the audio frame was written successfully, False otherwise.
        """
        return await self._client.write_audio_frame(frame)

    async def _write_video_frame(self, frame: OutputImageRawFrame) -> bool:
        """Write a video frame to the Daily call.

        Args:
            frame: The video frame to write.

        Returns:
            True if the video frame was written successfully, False otherwise.
        """
        return await self._client.write_video_frame(frame)

    async def _write_transport_frame(self, frame: Frame):
        """Handle queued SIP frames after preceding audio has been sent.

        Args:
            frame: The frame to handle.
        """
        if isinstance(frame, DailySIPTransferFrame):
            error = await self._client.sip_call_transfer(frame.settings)
            if error:
                await self.push_error(f"Unable to transfer SIP call: {error}")
        elif isinstance(frame, DailySIPReferFrame):
            error = await self._client.sip_refer(frame.settings)
            if error:
                await self.push_error(f"Unable to perform SIP REFER: {error}")
        elif isinstance(frame, DailyUpdateRemoteParticipantsFrame):
            error = await self._client.update_remote_participants(frame.remote_participants)
            if error:
                await self.push_error(f"Unable to update remote participants: {error}")

    def _supports_native_dtmf(self) -> bool:
        """Daily supports native DTMF via telephone events.

        Returns:
            True, as Daily supports native DTMF transmission.
        """
        return True

    async def _write_dtmf(self, frame: OutputDTMFFrame | OutputDTMFUrgentFrame):
        """Use Daily's native send_dtmf method for telephone events.

        Args:
            frame: The DTMF frame to write. When it is a
                :class:`DailyOutputDTMFFrame` or
                :class:`DailyOutputDTMFUrgentFrame`, the ``session_id``,
                ``digit_duration_ms`` and ``method`` fields are also
                forwarded to the Daily call client.
        """
        if not frame.buttons:
            return

        settings: dict[str, Any] = {"tones": frame.to_string()}
        if isinstance(frame, (DailyOutputDTMFFrame, DailyOutputDTMFUrgentFrame)):
            if frame.session_id is not None:
                settings["sessionId"] = frame.session_id
            if frame.digit_duration_ms is not None:
                settings["digitDurationMs"] = frame.digit_duration_ms
            if frame.method is not None:
                settings["method"] = frame.method

        error = await self._client.send_dtmf(settings)
        if error:
            await self.push_error(f"Unable to send DTMF: {error}")


class DailyTransport(BaseTransport):
    """Transport implementation for Daily audio and video calls.

    Provides comprehensive Daily integration including audio/video streaming,
    transcription, recording, dial-in/out functionality, and real-time communication
    features for conversational AI applications.

    Event handlers available:

    - on_joined: Called when the bot joins the room. Args: (data: dict)
    - on_connected: Called when the bot connects to the room (alias for
      on_joined). Args: (data: dict)
    - on_left: Called when the bot leaves the room.
    - on_before_leave: [sync] Called just before the bot leaves the room.
    - on_error: Called when a transport error occurs. Args: (error: str)
    - on_call_state_updated: Called when the call state changes. Args: (state: str)
    - on_network_connection_status_updated: Called when a network connection
      needed for the call is interrupted or connects. Args: (status: dict, with
      "connection": "signalling" | "sendTransport" | "recvTransport" and
      "event": "connected" | "interrupted")
    - on_first_participant_joined: Called when the first participant joins.
      Args: (participant: dict)
    - on_participant_joined: Called when any participant joins.
      Args: (participant: dict)
    - on_participant_left: Called when a participant leaves.
      Args: (participant: dict, reason: str)
    - on_participant_updated: Called when a participant's state changes.
      Args: (participant: dict)
    - on_client_connected: Called when a participant connects (alias for
      on_participant_joined). Args: (participant: dict)
    - on_client_disconnected: Called when a participant disconnects (alias for
      on_participant_left). Args: (participant: dict)
    - on_active_speaker_changed: Called when the active speaker changes.
      Args: (participant: dict)
    - on_app_message: Called when an app message is received.
      Args: (message: Any, sender: str)
    - on_transcription_message: Called when a transcription message is received.
      Args: (message: dict)
    - on_transcription_stopped: Called when transcription stops.
      Args: (stopped_by: str, stopped_by_error: bool)
    - on_transcription_error: Called when a transcription error occurs.
      Args: (message: str)
    - on_recording_started: Called when recording starts. Args: (status: str)
    - on_recording_stopped: Called when recording stops. Args: (stream_id: str)
    - on_recording_error: Called when a recording error occurs.
      Args: (stream_id: str, message: str)
    - on_dialin_connected: Called when a dial-in call connects. Args: (data: dict)
    - on_dialin_ready: Called when the SIP endpoint is ready.
      Args: (sip_endpoint: str)
    - on_dialin_stopped: Called when a dial-in call stops. Args: (data: dict)
    - on_dialin_error: Called when a dial-in error occurs. Args: (data: dict)
    - on_dialin_warning: Called when a dial-in warning occurs. Args: (data: dict)
    - on_dialout_answered: Called when a dial-out call is answered. Args: (data: dict)
    - on_dialout_connected: Called when a dial-out call connects. Args: (data: dict)
    - on_dialout_stopped: Called when a dial-out call stops. Args: (data: dict)
    - on_dialout_error: Called when a dial-out error occurs. Args: (data: dict)
    - on_dialout_warning: Called when a dial-out warning occurs. Args: (data: dict)

    Example::

        @transport.event_handler("on_first_participant_joined")
        async def on_first_participant_joined(transport, participant):
            await task.queue_frame(TTSSpeakFrame("Hello!"))

        @transport.event_handler("on_participant_left")
        async def on_participant_left(transport, participant, reason):
            await task.queue_frame(EndFrame())

        @transport.event_handler("on_app_message")
        async def on_app_message(transport, message, sender):
            logger.info(f"Message from {sender}: {message}")
    """

    def __init__(
        self,
        room_url: str,
        token: str | None,
        bot_name: str,
        params: DailyParams | None = None,
        input_name: str | None = None,
        output_name: str | None = None,
    ):
        """Initialize the Daily transport.

        Args:
            room_url: URL of the Daily room to connect to.
            token: Optional authentication token for the room.
            bot_name: Display name for the bot in the call.
            params: Configuration parameters for the transport.
            input_name: Optional name for the input transport.
            output_name: Optional name for the output transport.
        """
        super().__init__(input_name=input_name, output_name=output_name)

        callbacks = DailyCallbacks(
            on_active_speaker_changed=self._on_active_speaker_changed,
            on_joined=self._on_joined,
            on_left=self._on_left,
            on_before_leave=self._on_before_leave,
            on_error=self._on_error,
            on_app_message=self._on_app_message,
            on_call_state_updated=self._on_call_state_updated,
            on_client_connected=self._on_client_connected,
            on_client_disconnected=self._on_client_disconnected,
            on_dialin_connected=self._on_dialin_connected,
            on_dialin_ready=self._on_dialin_ready,
            on_dialin_stopped=self._on_dialin_stopped,
            on_dialin_error=self._on_dialin_error,
            on_dialin_warning=self._on_dialin_warning,
            on_dialout_answered=self._on_dialout_answered,
            on_dialout_connected=self._on_dialout_connected,
            on_dialout_stopped=self._on_dialout_stopped,
            on_dialout_error=self._on_dialout_error,
            on_dialout_warning=self._on_dialout_warning,
            on_dtmf_event=self._on_dtmf_event,
            on_network_connection_status_updated=self._on_network_connection_status_updated,
            on_participant_joined=self._on_participant_joined,
            on_participant_left=self._on_participant_left,
            on_participant_updated=self._on_participant_updated,
            on_transcription_message=self._on_transcription_message,
            on_transcription_stopped=self._on_transcription_stopped,
            on_transcription_error=self._on_transcription_error,
            on_recording_started=self._on_recording_started,
            on_recording_stopped=self._on_recording_stopped,
            on_recording_error=self._on_recording_error,
        )
        self._params = params or DailyParams()

        self._client = DailyTransportClient(
            room_url, token, bot_name, self._params, callbacks, self.name
        )
        self._input: DailyInputTransport | None = None
        self._output: DailyOutputTransport | None = None

        self._other_participant_has_joined = False

        # Register supported handlers. The user will only be able to register
        # these handlers.
        self._register_event_handler("on_active_speaker_changed")
        self._register_event_handler("on_connected")
        self._register_event_handler("on_joined")
        self._register_event_handler("on_left")
        self._register_event_handler("on_error")
        self._register_event_handler("on_app_message")
        self._register_event_handler("on_call_state_updated")
        self._register_event_handler("on_client_connected")
        self._register_event_handler("on_client_disconnected")
        self._register_event_handler("on_dialin_connected")
        self._register_event_handler("on_dialin_ready")
        self._register_event_handler("on_dialin_stopped")
        self._register_event_handler("on_dialin_error")
        self._register_event_handler("on_dialin_warning")
        self._register_event_handler("on_dialout_answered")
        self._register_event_handler("on_dialout_connected")
        self._register_event_handler("on_dialout_stopped")
        self._register_event_handler("on_dialout_error")
        self._register_event_handler("on_dialout_warning")
        self._register_event_handler("on_dtmf_event")
        self._register_event_handler("on_network_connection_status_updated")
        self._register_event_handler("on_first_participant_joined")
        self._register_event_handler("on_participant_joined")
        self._register_event_handler("on_participant_left")
        self._register_event_handler("on_participant_updated")
        self._register_event_handler("on_transcription_message")
        self._register_event_handler("on_transcription_stopped")
        self._register_event_handler("on_transcription_error")
        self._register_event_handler("on_recording_started")
        self._register_event_handler("on_recording_stopped")
        self._register_event_handler("on_recording_error")
        self._register_event_handler("on_before_leave", sync=True)

    #
    # BaseTransport
    #

    def get_client_id(self, client: Any) -> str:
        """The id of a client, as passed to ``on_client_connected``.

        Args:
            client: The client, as passed to the transport's client events.

        Returns:
            The participant's id.
        """
        return client["id"]

    def input(self) -> DailyInputTransport:
        """Get the input transport for receiving media and events.

        Returns:
            The Daily input transport instance.
        """
        if not self._input:
            self._input = DailyInputTransport(
                self, self._client, self._params, name=self._input_name
            )
        return self._input

    def output(self) -> DailyOutputTransport:
        """Get the output transport for sending media and events.

        Returns:
            The Daily output transport instance.
        """
        if not self._output:
            self._output = DailyOutputTransport(
                self, self._client, self._params, name=self._output_name
            )
        return self._output

    #
    # DailyTransport
    #

    @property
    def room_url(self) -> str:
        """Get the Daily room URL.

        Returns:
            The room URL this transport is connected to.
        """
        return self._client.room_url

    @property
    def participant_id(self) -> str:
        """Get the participant ID for this transport.

        Returns:
            The participant ID assigned by Daily.
        """
        return self._client.participant_id

    def set_log_level(self, level: DailyLogLevel):
        """Set the logging level for Daily's internal logging system.

        Args:
            level: The log level to set. Should be a member of the DailyLogLevel enum,
                  such as DailyLogLevel.Info, DailyLogLevel.Debug, etc.

        Example:
            transport.set_log_level(DailyLogLevel.Info)
        """
        Daily.set_log_level(level)

    async def send_image(self, frame: OutputImageRawFrame | SpriteFrame):
        """Send an image frame to the Daily call.

        Args:
            frame: The image frame to send.
        """
        if self._output:
            await self._output.queue_frame(frame, FrameDirection.DOWNSTREAM)

    async def send_audio(self, frame: OutputAudioRawFrame):
        """Send an audio frame to the Daily call.

        Args:
            frame: The audio frame to send.
        """
        if self._output:
            await self._output.queue_frame(frame, FrameDirection.DOWNSTREAM)

    def participants(self) -> Mapping[str, Any]:
        """Get current participants in the room.

        Returns:
            Dictionary of participants keyed by participant ID.
        """
        return self._client.participants()

    def participant_counts(self) -> Mapping[str, Any]:
        """Get participant count information.

        Returns:
            Dictionary with participant count details.
        """
        return self._client.participant_counts()

    async def send_dtmf(self, settings) -> CallClientError | None:
        """Send DTMF tones during a call.

        Sends at once, ahead of audio still queued in the pipeline. To send the
        tones after queued audio has played, push a :class:`DailyOutputDTMFFrame`
        instead.

        Args:
            settings: DTMF settings including tones and target session.

        Returns:
            An error description, or None on success.
        """
        logger.debug(f"Sending DTMF: settings={settings}")

        error = await self._client.send_dtmf(settings)
        if error:
            logger.error(f"Unable to send DTMF: {error}")
        return error

    async def start_dialout(self, settings=None) -> tuple[str, CallClientError | None]:
        """Start a dial-out call to a phone number.

        Args:
            settings: Dial-out configuration settings.

        Returns:
            A ``(session_id, error)`` pair; ``error`` is None on success.
        """
        logger.debug(f"Starting dialout: settings={settings}")

        session_id, error = await self._client.start_dialout(settings)
        if error:
            logger.error(f"Unable to start dialout: {error}")
        return session_id, error

    async def stop_dialout(self, participant_id) -> CallClientError | None:
        """Stop a dial-out call for a specific participant.

        Args:
            participant_id: ID of the participant to stop dial-out for.

        Returns:
            An error description, or None on success.
        """
        logger.debug(f"Stopping dialout: participant_id={participant_id}")

        error = await self._client.stop_dialout(participant_id)
        if error:
            logger.error(f"Unable to stop dialout: {error}")
        return error

    async def sip_call_transfer(self, settings) -> CallClientError | None:
        """Transfer a SIP call to another destination.

        Transfers at once, ahead of audio still queued in the pipeline, so the
        caller can miss the end of what the bot is saying. To transfer after
        queued audio has played, push a :class:`DailySIPTransferFrame` instead.

        Args:
            settings: SIP call transfer settings.

        Returns:
            An error description, or None on success.
        """
        logger.debug(f"Staring SIP call transfer: settings={settings}")

        error = await self._client.sip_call_transfer(settings)
        if error:
            logger.error(f"Unable to transfer SIP call: {error}")
        return error

    async def sip_refer(self, settings) -> CallClientError | None:
        """Send a SIP REFER request.

        Sends at once, ahead of audio still queued in the pipeline, so the
        caller can miss the end of what the bot is saying. To send it after
        queued audio has played, push a :class:`DailySIPReferFrame` instead.

        Args:
            settings: SIP REFER settings.

        Returns:
            An error description, or None on success.
        """
        logger.debug(f"Staring SIP REFER: settings={settings}")

        error = await self._client.sip_refer(settings)
        if error:
            logger.error(f"Unable to perform SIP REFER: {error}")
        return error

    async def start_recording(
        self, streaming_settings=None, stream_id=None, force_new=None
    ) -> tuple[str, CallClientError | None]:
        """Start recording the call.

        Args:
            streaming_settings: Recording configuration settings.
            stream_id: Unique identifier for the recording stream.
            force_new: Whether to force a new recording session.

        Returns:
            A ``(stream_id, error)`` pair; ``error`` is None on success.
        """
        logger.debug(
            f"Starting recording: stream_id={stream_id} force_new={force_new} settings={streaming_settings}"
        )

        r_id, error = await self._client.start_recording(streaming_settings, stream_id, force_new)
        if error:
            logger.error(f"Unable to start recording: {error}")
        return r_id, error

    async def stop_recording(self, stream_id=None) -> CallClientError | None:
        """Stop recording the call.

        Args:
            stream_id: Unique identifier for the recording stream to stop.

        Returns:
            An error description, or None on success.
        """
        logger.debug(f"Stopping recording: stream_id={stream_id}")

        error = await self._client.stop_recording(stream_id)
        if error:
            logger.error(f"Unable to stop recording: {error}")
        return error

    async def start_transcription(self, settings=None) -> CallClientError | None:
        """Start transcription for the call.

        Args:
            settings: Transcription configuration settings.

        Returns:
            An error description, or None on success.
        """
        logger.debug(f"Starting transcription: settings={settings}")

        error = await self._client.start_transcription(settings)
        if error:
            logger.error(f"Unable to start transcription: {error}")
        return error

    async def stop_transcription(self) -> CallClientError | None:
        """Stop transcription for the call.

        Returns:
            An error description, or None on success.
        """
        logger.debug("Stopping transcription")

        error = await self._client.stop_transcription()
        if error:
            logger.error(f"Unable to stop transcription: {error}")
        return error

    async def send_prebuilt_chat_message(
        self, message: str, user_name: str | None = None
    ) -> CallClientError | None:
        """Send a chat message to Daily's Prebuilt main room.

        Args:
            message: The chat message to send.
            user_name: Optional user name that will appear as sender of the message.

        Returns:
            An error description, or None on success.
        """
        error = await self._client.send_prebuilt_chat_message(message, user_name)
        if error:
            logger.error(f"Unable to send prebuilt chat message: {error}")
        return error

    async def capture_participant_transcription(self, participant_id: str):
        """Enable transcription capture for a specific participant.

        Args:
            participant_id: ID of the participant to capture transcription for.
        """
        await self._client.capture_participant_transcription(participant_id)

    async def capture_participant_audio(
        self,
        participant_id: str,
        audio_source: str = "microphone",
        sample_rate: int = 16000,
    ):
        """Capture audio from a specific participant.

        Args:
            participant_id: ID of the participant to capture audio from.
            audio_source: Audio source to capture from.
            sample_rate: Desired sample rate for audio capture.
        """
        if self._input:
            await self._input.capture_participant_audio(participant_id, audio_source, sample_rate)

    async def capture_participant_video(
        self,
        participant_id: str,
        framerate: int | None = 30,
        video_source: str = "camera",
        color_format: str = "RGB",
        *,
        on_request_only: bool = False,
    ):
        """Capture video from a specific participant.

        Args:
            participant_id: ID of the participant to capture video from.
            framerate: Frames per second to pass on, or ``None`` for every frame. It
                doesn't apply with ``on_request_only``.
            video_source: Video source to capture from.
            color_format: Color format for video frames.
            on_request_only: Pass on only the frames that answer image requests.
        """
        framerate = _capture_framerate(
            framerate, on_request_only, "DailyTransport.capture_participant_video"
        )
        if self._input:
            await self._input.capture_participant_video(
                participant_id,
                framerate,
                video_source,
                color_format,
                on_request_only=framerate == 0,
            )

    async def update_publishing(
        self, publishing_settings: Mapping[str, Any]
    ) -> CallClientError | None:
        """Update media publishing settings.

        Args:
            publishing_settings: Publishing configuration settings.

        Returns:
            An error description, or None on success.
        """
        logger.debug(f"Updating publishing settings: settings={publishing_settings}")

        error = await self._client.update_publishing(publishing_settings=publishing_settings)
        if error:
            logger.error(f"Unable to update publishing settings: {error}")
        return error

    async def update_subscriptions(
        self, participant_settings=None, profile_settings=None
    ) -> CallClientError | None:
        """Update media subscription settings.

        Args:
            participant_settings: Per-participant subscription settings.
            profile_settings: Global subscription profile settings.

        Returns:
            An error description, or None on success.
        """
        logger.debug(
            f"Updating subscriptions: participant_settings={participant_settings} profile_settings={profile_settings}"
        )

        error = await self._client.update_subscriptions(
            participant_settings=participant_settings, profile_settings=profile_settings
        )
        if error:
            logger.error(f"Unable to update subscription settings: {error}")
        return error

    async def update_remote_participants(
        self, remote_participants: Mapping[str, Any]
    ) -> CallClientError | None:
        """Update settings for remote participants.

        Applies at once, ahead of audio still queued in the pipeline. To apply
        the update after queued audio has played, push a
        :class:`DailyUpdateRemoteParticipantsFrame` instead.

        Args:
            remote_participants: Remote participant configuration settings.

        Returns:
            An error description, or None on success.
        """
        logger.debug(f"Updating remote participants: remote_participants={remote_participants}")

        error = await self._client.update_remote_participants(
            remote_participants=remote_participants
        )
        if error:
            logger.error(f"Unable to update remote participants: {error}")
        return error

    async def _on_active_speaker_changed(self, participant: Any):
        """Handle active speaker change events."""
        await self._call_event_handler("on_active_speaker_changed", participant)

    async def _on_joined(self, data):
        """Handle room joined events."""
        transcription_started = False
        if self._params.transcription_enabled:
            # We report an error because we are starting transcription
            # internally and if it fails we need to know.
            settings = self._params.transcription_settings.model_dump(exclude_none=True)
            error = await self.start_transcription(settings)
            if error:
                await self._on_error(f"Unable to start transcription: {error}")
            else:
                transcription_started = True

        # Push frames.
        processor = self._input or self._output
        if processor:
            await processor.push_frame(BotConnectedFrame())

        if self._input and transcription_started:
            await self._input.push_stt_metadata_frame()

        await self._call_event_handler("on_joined", data)
        # Also call on_connected for compatibility with other transports
        await self._call_event_handler("on_connected", data)

    async def _on_left(self):
        """Handle room left events."""
        await self._call_event_handler("on_left")

    async def _on_before_leave(self):
        """Handle before leave room events."""
        if self._params.transcription_enabled:
            # We report an error because we are stopping transcription
            # internally and if it fails we need to know.
            error = await self.stop_transcription()
            if error:
                await self._on_error(f"Unable to stop transcription: {error}")
        await self._call_event_handler("on_before_leave")

    async def _on_error(self, error):
        """Handle error events and push error frames."""
        await self._call_event_handler("on_error", error)
        if self._input:
            await self._input.push_error(error_msg=error)
        elif self._output:
            await self._output.push_error(error_msg=error)
        else:
            logger.error("Both input and output are None while trying to push error")
            raise Exception("No valid input or output channel to push error")

    async def _on_app_message(self, message: Any, sender: str):
        """Handle application message events."""
        if self._input:
            await self._input.push_app_message(message, sender)
        await self._call_event_handler("on_app_message", message, sender)

    async def _on_call_state_updated(self, state: str):
        """Handle call state update events."""
        if state == "left" and self._input:
            await self._input.remove_all_video()
        await self._call_event_handler("on_call_state_updated", state)

    async def _on_network_connection_status_updated(self, status: Mapping[str, Any]):
        """Handle network connection status events."""
        await self._call_event_handler("on_network_connection_status_updated", status)

    async def _on_client_connected(self, participant: Any):
        """Handle client connected events."""
        await self._call_event_handler("on_client_connected", participant)

    async def _on_client_disconnected(self, participant: Any):
        """Handle client disconnected events."""
        await self._call_event_handler("on_client_disconnected", participant)

    async def _handle_dialin_ready(self, sip_endpoint: str):
        """Handle dial-in ready events by updating SIP configuration."""
        if not self._params.dialin_settings:
            return

        async with aiohttp.ClientSession() as session:
            headers = {
                "Authorization": f"Bearer {self._params.api_key}",
                "Content-Type": "application/json",
            }
            data = {
                "callId": self._params.dialin_settings.call_id,
                "callDomain": self._params.dialin_settings.call_domain,
                "sipUri": sip_endpoint,
            }

            url = f"{self._params.api_url}/dialin/pinlessCallUpdate"

            try:
                async with session.post(
                    url, headers=headers, json=data, timeout=aiohttp.ClientTimeout(total=10)
                ) as r:
                    if r.status != 200:
                        text = await r.text()
                        await self._on_error(
                            f"Unable to handle dialin-ready event (status: {r.status}, error: {text})"
                        )
                        return

                    logger.debug("Event dialin-ready was handled successfully")
            except TimeoutError:
                await self._on_error(f"Timeout handling dialin-ready event ({url})")
            except Exception as e:
                await self._on_error(f"Error handling dialin-ready event ({url}): {e}")

    async def _on_dialin_connected(self, data):
        """Handle dial-in connected events."""
        logger.debug(f"{self} dial-in connected: {data}")
        await self._call_event_handler("on_dialin_connected", data)

    async def _on_dialin_ready(self, data: Mapping[str, Any] | str):
        """Handle dial-in ready events."""
        logger.debug(f"{self} dial-in ready: {data}")
        # Newer `daily-python` versions send a mapping with the SIP endpoint,
        # older ones send the SIP endpoint string.
        sip_endpoint = data.get("sipEndpoint", "") if isinstance(data, Mapping) else data
        if not sip_endpoint:
            await self._on_error(f"Dial-in ready event has no SIP endpoint: {data}")
            return
        if self._params.dialin_settings:
            await self._handle_dialin_ready(sip_endpoint)
        await self._call_event_handler("on_dialin_ready", sip_endpoint)

    async def _on_dialin_stopped(self, data):
        """Handle dial-in stopped events."""
        logger.debug(f"{self} dial-in stopped: {data}")
        await self._call_event_handler("on_dialin_stopped", data)

    async def _on_dialin_error(self, data):
        """Handle dial-in error events."""
        logger.error(f"{self} dial-in error: {data}")
        await self._call_event_handler("on_dialin_error", data)

    async def _on_dialin_warning(self, data):
        """Handle dial-in warning events."""
        logger.warning(f"{self} dial-in warning: {data}")
        await self._call_event_handler("on_dialin_warning", data)

    async def _on_dialout_answered(self, data):
        """Handle dial-out answered events."""
        logger.debug(f"{self} dial-out answered: {data}")
        await self._call_event_handler("on_dialout_answered", data)

    async def _on_dialout_connected(self, data):
        """Handle dial-out connected events."""
        logger.debug(f"{self} dial-out connected: {data}")
        await self._call_event_handler("on_dialout_connected", data)

    async def _on_dialout_stopped(self, data):
        """Handle dial-out stopped events."""
        logger.debug(f"{self} dial-out stopped: {data}")
        await self._call_event_handler("on_dialout_stopped", data)

    async def _on_dialout_error(self, data):
        """Handle dial-out error events."""
        logger.error(f"{self} dial-out error: {data}")
        await self._call_event_handler("on_dialout_error", data)

    async def _on_dialout_warning(self, data):
        """Handle dial-out warning events."""
        logger.warning(f"{self} dial-out warning: {data}")
        await self._call_event_handler("on_dialout_warning", data)

    async def _on_dtmf_event(self, data):
        """Handle incoming DTMF events."""
        logger.debug(f"{self} DTMF event: {data}")
        await self._call_event_handler("on_dtmf_event", data)

        if not self._input:
            return

        try:
            button = KeypadEntry(data["tone"])
        except ValueError:
            logger.warning(f"{self} Ignoring unsupported DTMF tone: {data['tone']!r}")
            return

        await self._input.push_frame(InputDTMFFrame(button=button))

    async def _on_participant_joined(self, participant):
        """Handle participant joined events."""
        id = participant["id"]
        logger.info(f"Participant joined {id}")

        if self._input and self._params.audio_in_enabled and self._params.audio_in_user_tracks:
            await self._input.capture_participant_audio(
                id, "microphone", self._client.in_sample_rate
            )

        # Capture the configured video sources before the event handlers run, so
        # a handler that captures a source itself takes precedence.
        if self._input:
            for video_source, source_params in self._params.video_in_sources.items():
                await self._input.capture_participant_video(
                    id,
                    source_params.framerate,
                    video_source,
                    on_request_only=source_params.on_request_only,
                )

        if not self._other_participant_has_joined:
            self._other_participant_has_joined = True
            await self._call_event_handler("on_first_participant_joined", participant)

        await self._call_event_handler("on_participant_joined", participant)
        # Also call on_client_connected for compatibility with other transports
        await self._call_event_handler("on_client_connected", participant)
        if self._input:
            await self._input.push_frame(ClientConnectedFrame())

    async def _on_participant_left(self, participant, reason):
        """Handle participant left events."""
        id = participant["id"]
        logger.info(f"Participant left {id}")
        if self._input:
            await self._input.remove_participant_video(id)
        await self._call_event_handler("on_participant_left", participant, reason)
        # Also call on_client_disconnected for compatibility with other transports
        await self._call_event_handler("on_client_disconnected", participant)

    async def _on_participant_updated(self, participant):
        """Handle participant updated events."""
        logger.trace(f"{self} participant updated: {participant}")
        if self._input:
            await self._input.update_participant_video(participant)
        await self._call_event_handler("on_participant_updated", participant)

    async def _on_transcription_message(self, message: Mapping[str, Any]) -> None:
        """Handle transcription message events."""
        await self._call_event_handler("on_transcription_message", message)

        participant_id = ""
        if "participantId" in message:
            participant_id = message["participantId"]
        if not participant_id:
            return

        text = message["text"]
        timestamp = message["timestamp"]
        track_type = message.get("trackType", None)
        raw_response = message.get("rawResponse", {})
        is_final = raw_response.get("is_final", False)
        try:
            language = raw_response["channel"]["alternatives"][0]["languages"][0]
            language = Language(language)
        except KeyError:
            language = None
        if is_final:
            frame = TranscriptionFrame(text, participant_id, timestamp, language, result=message)
            logger.debug(f"Transcription (from: {participant_id}): [{text}]")
        else:
            frame = InterimTranscriptionFrame(
                text,
                participant_id,
                timestamp,
                language,
                result=message,
            )
        frame.transport_source = track_type

        if self._input:
            await self._input.push_transcription_frame(frame)

    async def _on_transcription_stopped(self, stopped_by, stopped_by_error):
        """Handle transcription stopped events."""
        logger.debug(f"{self} transcription stopped by: {stopped_by} (error: {stopped_by_error})")
        await self._call_event_handler("on_transcription_stopped", stopped_by, stopped_by_error)

    async def _on_transcription_error(self, message):
        """Handle transcription error events."""
        logger.error(f"{self} transcription error: {message}")
        await self._call_event_handler("on_transcription_error", message)

    async def _on_recording_started(self, status):
        """Handle recording started events."""
        logger.debug(f"{self} recording started: {status}")
        await self._call_event_handler("on_recording_started", status)

    async def _on_recording_stopped(self, stream_id):
        """Handle recording stopped events."""
        logger.debug(f"{self} recording stopped (id: {stream_id})")
        await self._call_event_handler("on_recording_stopped", stream_id)

    async def _on_recording_error(self, stream_id, message):
        """Handle recording error events."""
        logger.error(f"{self} recording error (id: {stream_id}): {message}")
        await self._call_event_handler("on_recording_error", stream_id, message)
