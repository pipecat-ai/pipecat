#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""ICOSIA (ICO-1) real-time avatar video service for Pipecat.

Streams bot speech audio (``TTSAudioRawFrame`` or ``SpeechOutputAudioRawFrame``)
to an ICOSIA ICO-1 avatar over its ``icosia.v1`` realtime control WebSocket as
24 kHz 16-bit mono PCM, handles barge-in interruptions and conversational states,
and emits avatar video and audio frames downstream into the Pipecat pipeline.
"""

import asyncio
from dataclasses import dataclass

import aiohttp
from loguru import logger

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    AudioRawFrame,
    BotStartedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    ImageRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputImageRawFrame,
    OutputTransportReadyFrame,
    SpeechOutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.ai_service import AIService
from pipecat.services.icosia.api import (
    DEFAULT_BASE_URL,
    CameraMode,
    ConversationalState,
    IcosiaSessionParams,
    Intensity,
)
from pipecat.services.icosia.client import (
    ICOSIA_SAMPLE_RATE,
    IcosiaCallbacks,
    IcosiaClient,
)
from pipecat.services.settings import ServiceSettings
from pipecat.transports.base_transport import TransportParams

# Same utterance-end silence timeout used by BaseOutputTransport / HeyGenVideoService.
AVATAR_VAD_STOP_SECS = 0.35

# Maximum time to wait for queued speech to drain during graceful EndFrame shutdown.
DRAIN_TIMEOUT_SECS = 5.0

_SEND_QUEUE_STOP = object()


@dataclass
class IcosiaVideoSettings(ServiceSettings):
    """Settings for the ICOSIA video service."""

    pass


class IcosiaVideoService(AIService):
    """Pipecat video service that drives an ICOSIA (ICO-1) real-time avatar.

    The avatar speaks the bot's voice: ``TTSAudioRawFrame`` from a TTS service,
    or ``SpeechOutputAudioRawFrame`` from a speech-to-speech service that streams
    its voice in real time. Audio is resampled to 24 kHz 16-bit mono PCM and
    streamed over ICOSIA's ``icosia.v1`` control WebSocket.

    When ``session_params.livekit_config`` is provided, ICOSIA publishes the
    avatar's video and audio to the configured LiveKit room, and this service
    subscribes to those tracks and emits ``OutputImageRawFrame`` and
    ``SpeechOutputAudioRawFrame`` downstream.
    """

    Settings = IcosiaVideoSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        session: aiohttp.ClientSession,
        avatar_id: str | None = None,
        session_params: IcosiaSessionParams | None = None,
        base_url: str = DEFAULT_BASE_URL,
        settings: Settings | None = None,
        **kwargs,
    ) -> None:
        """Initialize the ICOSIA video service.

        Args:
            api_key: ICOSIA API key (create at https://console.icosia.ai/platform/keys).
            session: Shared ``aiohttp.ClientSession`` for REST and WebSocket requests.
            avatar_id: Optional ICOSIA avatar ID (``av_...``). If omitted and not set
                in ``session_params``, the first ready avatar on the account is used.
            session_params: Optional ``IcosiaSessionParams`` configuring quality,
                profile, aspect ratio, LiveKit output, or RTMP outputs.
            base_url: ICOSIA API base URL (defaults to ``https://api.icosia.ai``).
            settings: Runtime-updatable settings (primarily ``extra`` metadata).
            **kwargs: Additional keyword arguments passed to ``AIService``.
        """
        default_settings = ServiceSettings(model=None)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(settings=default_settings, **kwargs)
        self._api_key = api_key
        self._session = session
        self._base_url = base_url

        if session_params is not None:
            resolved_params = session_params.model_copy()
            if avatar_id is not None and resolved_params.avatar_id is None:
                resolved_params.avatar_id = avatar_id
        else:
            resolved_params = IcosiaSessionParams(avatar_id=avatar_id)
        self._session_params = resolved_params

        self._client: IcosiaClient | None = None
        self._send_task: asyncio.Task | None = None
        self._queue: asyncio.Queue[Frame | object] = asyncio.Queue()
        self._resampler = create_stream_resampler(clear_after_secs=None)
        self._is_interrupting = False
        self._stopping = False
        self._other_participant_has_joined = False
        self._clip_id: str | None = None

    async def setup(self, setup: FrameProcessorSetup) -> None:
        """Set up the ICOSIA client and start the avatar session.

        Args:
            setup: Configuration parameters for the frame processor.
        """
        await super().setup(setup)

        self._client = IcosiaClient(
            api_key=self._api_key,
            session=self._session,
            params=TransportParams(
                audio_in_sample_rate=48000,
                audio_in_enabled=True,
                video_in_enabled=True,
                audio_out_enabled=True,
                audio_out_sample_rate=ICOSIA_SAMPLE_RATE,
            ),
            session_params=self._session_params,
            callbacks=IcosiaCallbacks(
                on_connected=self._on_connected,
                on_participant_connected=self._on_participant_connected,
                on_participant_disconnected=self._on_participant_disconnected,
                on_disconnected=self._on_disconnected,
            ),
            base_url=self._base_url,
        )
        await self._client.setup(setup)

    async def cleanup(self) -> None:
        """Clean up the service and release all ICOSIA session resources."""
        await super().cleanup()
        await self._teardown()
        if self._client:
            await self._client.cleanup()
            self._client = None

    async def _on_connected(self) -> None:
        """Handle ICOSIA session ready and connected."""
        logger.info("ICOSIA avatar session connected")

    async def _on_disconnected(self, reason: str) -> None:
        """Handle unexpected ICOSIA control WebSocket closure."""
        logger.error(f"ICOSIA avatar session disconnected unexpectedly: {reason}")
        await self._cancel_send_task()
        self._clip_id = None
        await self.push_error(
            error_msg=f"ICOSIA connection lost: {reason}",
            force_treat_as_permanent=True,
        )

    def _is_avatar_participant(self, participant_id: str) -> bool:
        """Return whether ``participant_id`` matches the configured LiveKit avatar identity."""
        lk_cfg = self._session_params.livekit_config
        if lk_cfg is None:
            return True
        return participant_id == lk_cfg.avatar_identity

    async def _on_participant_connected(self, participant_id: str) -> None:
        """Handle a LiveKit participant joining and bind avatar media callbacks."""
        logger.info(f"ICOSIA LiveKit participant connected: {participant_id}")
        if not self._client or not self._is_avatar_participant(participant_id):
            return

        if not self._other_participant_has_joined:
            self._other_participant_has_joined = True
            await self._client.capture_participant_video(
                participant_id, self._on_participant_video_frame
            )
            await self._client.capture_participant_audio(
                participant_id, self._on_participant_audio_data
            )

    async def _on_participant_disconnected(self, participant_id: str) -> None:
        """Handle a LiveKit participant leaving."""
        logger.info(f"ICOSIA LiveKit participant disconnected: {participant_id}")
        if self._is_avatar_participant(participant_id):
            self._other_participant_has_joined = False

    async def _on_participant_video_frame(self, video_frame: ImageRawFrame) -> None:
        """Push incoming avatar video frames downstream."""
        frame = OutputImageRawFrame(
            image=video_frame.image,
            size=video_frame.size,
            format=video_frame.format,
        )
        await self.push_frame(frame)

    async def _on_participant_audio_data(self, audio_frame: AudioRawFrame) -> None:
        """Push incoming avatar audio frames downstream."""
        frame = SpeechOutputAudioRawFrame(
            audio=audio_frame.audio,
            sample_rate=audio_frame.sample_rate,
            num_channels=audio_frame.num_channels,
        )
        await self.push_frame(frame)

    async def start(self, frame: StartFrame) -> None:
        """Start the ICOSIA video service and spawn the audio send loop.

        Args:
            frame: The pipeline start frame.
        """
        await super().start(frame)
        self._stopping = False
        if not self._client:
            return
        await self._create_send_task()

    async def stop(self, frame: EndFrame) -> None:
        """Stop the ICOSIA video service gracefully after draining queued speech.

        Args:
            frame: The pipeline end frame.
        """
        await super().stop(frame)
        await self._drain_and_teardown()

    async def cancel(self, frame: CancelFrame) -> None:
        """Cancel the ICOSIA video service immediately.

        Args:
            frame: The pipeline cancel frame.
        """
        await super().cancel(frame)
        await self._teardown()

    def can_generate_metrics(self) -> bool:
        """Return ``True`` because this service reports TTFB metrics."""
        return True

    async def perform(
        self,
        *,
        presets: list[str] | None = None,
        text: str | None = None,
        item: str | None = None,
        hold_windows: int | None = None,
        when: str | None = None,
        camera: CameraMode | None = None,
    ) -> None:
        """Trigger a gesture preset, free-text action, or product showcase on the avatar."""
        if self._client:
            await self._client.perform(
                presets=presets,
                text=text,
                item=item,
                hold_windows=hold_windows,
                when=when,
                camera=camera,
            )

    async def set_state(
        self,
        state: ConversationalState,
        *,
        intensity: Intensity | None = None,
        camera: CameraMode | None = None,
    ) -> None:
        """Update the avatar's conversational state (e.g. ``listening``, ``thinking``)."""
        if self._client:
            await self._client.set_state(state, intensity=intensity, camera=camera)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Process pipeline frames and coordinate ICOSIA avatar speech and state.

        Args:
            frame: The incoming frame.
            direction: Frame direction (downstream/upstream).
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            await self._handle_interruption()
            await self.push_frame(frame, direction)
        elif isinstance(frame, UserStartedSpeakingFrame):
            if self._client:
                await self._client.set_state("listening")
            await self.push_frame(frame, direction)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            if self._client:
                await self._client.set_state("thinking")
            await self.push_frame(frame, direction)
        elif isinstance(frame, OutputTransportReadyFrame):
            if self._client:
                self._client.transport_ready()
            await self.push_frame(frame, direction)
        elif isinstance(frame, (TTSAudioRawFrame, SpeechOutputAudioRawFrame)):
            await self._handle_audio_frame(frame)
        elif isinstance(frame, TTSStoppedFrame):
            if self._send_task is not None and not self._send_task.done():
                await self._queue.put(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, TTSStartedFrame):
            await self.start_ttfb_metrics()
            await self.push_frame(frame, direction)
        elif isinstance(frame, BotStartedSpeakingFrame):
            await self.stop_ttfb_metrics()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _handle_interruption(self) -> None:
        """Interrupt active speech, drop buffered audio, and reset the resampler."""
        if not self._client:
            return

        self._is_interrupting = True
        await self._cancel_send_task()
        await self._resampler.reset()
        self._clip_id = None
        await self._client.interrupt()
        self._is_interrupting = False
        if not self._stopping:
            await self._create_send_task()

    async def _drain_and_teardown(self) -> None:
        """Drain accepted speech from the send queue, then stop the client."""
        self._stopping = True
        self._other_participant_has_joined = False
        send_task = self._send_task
        if send_task is not None and not send_task.done():
            await self._queue.put(_SEND_QUEUE_STOP)
            try:
                await asyncio.wait_for(asyncio.shield(send_task), timeout=DRAIN_TIMEOUT_SECS)
            except TimeoutError:
                logger.warning("ICOSIA audio send task drain timed out; cancelling sender")
                await self.cancel_task(send_task)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling() > 0:
                    raise
                logger.debug("ICOSIA audio send task was cancelled while draining")
            except Exception as e:
                logger.error(f"Exception while draining ICOSIA audio send task: {e}")
            finally:
                if self._send_task is send_task:
                    self._send_task = None
        else:
            self._send_task = None
        if self._client:
            await self._client.stop()

    async def _teardown(self) -> None:
        """Idempotently stop the client and cancel the audio send task."""
        self._stopping = True
        self._other_participant_has_joined = False
        await self._cancel_send_task()
        if self._client:
            await self._client.stop()

    async def _create_send_task(self) -> None:
        """Create the background audio send task if it does not already exist."""
        if not self._send_task:
            self._queue = asyncio.Queue()
            self._send_task = self.create_task(self._send_task_handler())

    async def _cancel_send_task(self) -> None:
        """Cancel the background audio send task if running."""
        if self._send_task:
            await self.cancel_task(self._send_task)
            self._send_task = None

    async def _handle_audio_frame(self, frame: OutputAudioRawFrame) -> None:
        """Enqueue a bot speech audio frame for resampling and streaming."""
        if self._send_task is None or self._send_task.done():
            return
        await self._queue.put(frame)

    async def _flush_and_close_clip(self, audio_buffer: bytearray) -> None:
        """Flush resampler tail, send remaining bytes, and close the active ICOSIA clip."""
        if not self._client or self._clip_id is None:
            return
        tail = await self._resampler.flush()
        if tail:
            audio_buffer.extend(tail)
        if len(audio_buffer) > 0:
            # Ensure even byte length for PCM16
            send_len = len(audio_buffer) - (len(audio_buffer) % 2)
            if send_len > 0:
                await self._client.send_audio(bytes(audio_buffer[:send_len]))
            audio_buffer.clear()
        await self._client.end_speech(self._clip_id)
        self._clip_id = None
        await self._resampler.reset()

    async def _send_task_handler(self) -> None:
        """Consume queued audio frames, resample to 24 kHz mono PCM16, and stream to ICOSIA."""
        if not self._client:
            return

        sample_rate = self._client.out_sample_rate
        audio_buffer = bytearray()
        self._clip_id = None

        try:
            while True:
                try:
                    frame = await asyncio.wait_for(self._queue.get(), timeout=AVATAR_VAD_STOP_SECS)
                except TimeoutError:
                    if self._clip_id is not None:
                        await self._flush_and_close_clip(audio_buffer)
                    continue

                if frame is _SEND_QUEUE_STOP:
                    if self._clip_id is not None:
                        await self._flush_and_close_clip(audio_buffer)
                    self._queue.task_done()
                    break

                if self._is_interrupting:
                    self._queue.task_done()
                    break

                if isinstance(frame, (TTSAudioRawFrame, SpeechOutputAudioRawFrame)):
                    if self._clip_id is None:
                        self._clip_id = f"clip-{frame.id}"
                        await self._client.start_speech(self._clip_id)

                    audio = await self._resampler.resample(
                        frame.audio, frame.sample_rate, sample_rate
                    )
                    if audio:
                        audio_buffer.extend(audio)
                        send_len = len(audio_buffer) - (len(audio_buffer) % 2)
                        if send_len > 0:
                            await self._client.send_audio(bytes(audio_buffer[:send_len]))
                            del audio_buffer[:send_len]
                elif isinstance(frame, TTSStoppedFrame):
                    await self._flush_and_close_clip(audio_buffer)

                self._queue.task_done()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"ICOSIA audio send task failed: {e}")
            await self.push_error(
                error_msg=f"ICOSIA audio send failed: {e}",
                exception=e,
                force_treat_as_permanent=True,
            )
        finally:
            self._clip_id = None
            if self._send_task is asyncio.current_task():
                self._send_task = None
