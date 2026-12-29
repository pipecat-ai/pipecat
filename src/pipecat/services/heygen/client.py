#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""HeyGen implementation for Pipecat.

This module provides integration with the HeyGen platform for creating conversational
AI applications with avatars. It manages conversation sessions and provides real-time
audio/video streaming capabilities through the HeyGen API.
"""

import asyncio
import base64
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from enum import Enum

import aiohttp
from loguru import logger
from pydantic import BaseModel

from pipecat.frames.frames import (
    AudioRawFrame,
    ImageRawFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.heygen.api_interactive_avatar import HeyGenApi, NewSessionRequest
from pipecat.services.heygen.api_liveavatar import (
    LiveAvatarApi,
    LiveAvatarNewSessionRequest,
)
from pipecat.services.heygen.base_api import BaseAvatarApi, StandardSessionResponse
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.security.redaction import redact_secrets
from pipecat.utils.shared import acquires, releases

try:
    from livekit import rtc
    from livekit.rtc._proto.video_frame_pb2 import VideoBufferType
    from websockets.asyncio.client import connect as websocket_connect
    from websockets.exceptions import ConnectionClosedOK
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use HeyGen, you need to `uv add "pipecat-ai[heygen]"`.')
    raise ImportError(f"Missing module: {e}") from e

HEY_GEN_SAMPLE_RATE = 24000


class ServiceType(Enum):
    """Enum for HeyGen service types."""

    INTERACTIVE_AVATAR = "INTERACTIVE_AVATAR"
    LIVE_AVATAR = "LIVE_AVATAR"


class HeyGenCallbacks(BaseModel):
    """Callback handlers for HeyGen events.

    Parameters:
        on_connected: Called when the bot connects to the LiveKit room.
        on_participant_connected: Called when a participant connects.
        on_participant_disconnected: Called when a participant disconnects.
    """

    on_connected: Callable[[], Awaitable[None]]
    on_participant_connected: Callable[[str], Awaitable[None]]
    on_participant_disconnected: Callable[[str], Awaitable[None]]


class HeyGenClient:
    """A client for interacting with HeyGen's Interactive Avatar Realtime API.

    This client manages both WebSocket and LiveKit connections for real-time avatar streaming,
    handling bi-directional audio/video communication and avatar control. It implements the API defined in
    https://docs.heygen.com/docs/interactive-avatar-realtime-api

    The client manages the following connections:
    1. WebSocket connection for avatar control and audio streaming
    2. LiveKit connection for receiving avatar video and audio

    Parameters:
        HEY_GEN_SAMPLE_RATE (int): The required sample rate for HeyGen's audio processing (24000 Hz)
    """

    def __init__(
        self,
        *,
        api_key: str,
        session: aiohttp.ClientSession,
        params: TransportParams,
        session_request: LiveAvatarNewSessionRequest | NewSessionRequest | None = None,
        service_type: ServiceType | None = None,
        callbacks: HeyGenCallbacks,
        connect_as_user: bool = False,
    ) -> None:
        """Initialize the HeyGen client.

        Args:
            api_key: HeyGen API key for authentication
            session: HTTP client session for API requests
            params: Transport configuration parameters
            session_request: Configuration for the HeyGen session (optional)
            service_type: Type of service to use
            callbacks: Callback handlers for HeyGen events
            connect_as_user: Whether to connect using the user token or not (default: False)
        """
        # Set default service type for backwards compatibility
        self._service_type = (
            service_type if service_type is not None else ServiceType.INTERACTIVE_AVATAR
        )

        # Validate session_request matches service_type if both are provided
        if session_request is not None and service_type is not None:
            if service_type == ServiceType.LIVE_AVATAR and not isinstance(
                session_request, LiveAvatarNewSessionRequest
            ):
                logger.warning(
                    "Service type is LIVE_AVATAR but session_request is not SessionTokenRequest. Ignoring session_request."
                )
                session_request = None
            elif service_type == ServiceType.INTERACTIVE_AVATAR and not isinstance(
                session_request, NewSessionRequest
            ):
                logger.warning(
                    "Service type is INTERACTIVE_AVATAR but session_request is not NewSessionRequest. Ignoring session_request."
                )
                session_request = None

        # Create default session_request based on service_type if not provided
        if session_request is None:
            if self._service_type == ServiceType.INTERACTIVE_AVATAR:
                session_request = NewSessionRequest(
                    avatar_id="Shawn_Therapist_public",
                    version="v2",
                )
            else:  # LIVE_AVATAR
                session_request = LiveAvatarNewSessionRequest(
                    avatar_id="1c690fe7-23e0-49f9-bfba-14344450285b"
                )

        # Initialize API based on service type
        self._api: BaseAvatarApi
        if self._service_type == ServiceType.INTERACTIVE_AVATAR:
            self._api = HeyGenApi(api_key, session=session)
        else:
            self._api = LiveAvatarApi(api_key, session=session)

        self._heyGen_session: StandardSessionResponse | None = None
        self._websocket = None
        self._receive_task = None
        self._livekit_room = None
        self._task_manager: BaseTaskManager | None = None
        self._params = params
        self._in_sample_rate = 0
        self._out_sample_rate = 0
        self._connected = False
        self._keep_alive_task = None
        self._session_request = session_request
        self._callbacks = callbacks
        self._event_queue: asyncio.Queue | None = None
        self._event_task = None
        # Currently supporting to capture the audio and video from a single participant
        self._video_task = None
        self._audio_task = None
        self._video_frame_callback = None
        self._audio_frame_callback = None
        # write_frame() is called quickly, as soon as we get audio
        # (e.g. from the TTS), and since this is just a network connection we
        # would be sending it to quickly. Instead, we want to block to emulate
        # an audio device, this is what the send interval is. It will be
        # computed during setup.
        self._next_send_time = 0
        self._audio_seconds_sent = 0.0
        self._transport_ready = False
        # HeyGen enforces a protection mechanism that will automatically
        # disconnect the avatar if a user does not join within 5 minutes,
        # regardless of whether the Pipecat agent remains present in the room.
        # To prevent unexpected disconnections in HeyGenVideoService, we ensure
        # that a user connection is established using the user's token.  This
        # keeps the avatar session active and avoids forced logouts due to
        # inactivity from the user side.
        self._connect_as_user = connect_as_user

    async def _initialize(self):
        self._heyGen_session = await self._api.new_session(self._session_request)
        logger.debug(f"HeyGen sessionId: {self._heyGen_session.session_id}")
        logger.debug(f"HeyGen realtime_endpoint: {redact_secrets(self._heyGen_session.ws_url)}")
        logger.debug(f"HeyGen livekit URL: {self._heyGen_session.livekit_url}")
        logger.info("HeyGen session started")

    @acquires("client")
    async def setup(self, setup: FrameProcessorSetup) -> None:
        """Setup the client and initialize the conversation.

        Establishes a new session with HeyGen's API if one doesn't exist.

        Args:
            setup: The frame processor setup configuration.
        """
        self._task_manager = setup.task_manager
        try:
            await self._initialize()

            self._event_queue = asyncio.Queue()
            self._event_task = self._task_manager.create_task(
                self._callback_task_handler(self._event_queue),
                f"{self}::event_callback_task",
            )

            self._in_sample_rate = self._params.audio_in_sample_rate or setup.audio_in_sample_rate
            self._out_sample_rate = (
                self._params.audio_out_sample_rate or setup.audio_out_sample_rate
            )
            await self._ws_connect()
            await self._livekit_connect()

            self._keep_alive_task = self._task_manager.create_task(
                self._keep_alive_handler(), name="HeyGenClient_KeepAlive"
            )
            self._call_event_callback(self._callbacks.on_connected)
        except Exception as e:
            logger.error(f"Failed to setup HeyGenClient: {e}")
            await self._teardown()

    @releases("client")
    async def cleanup(self) -> None:
        """Cleanup client resources once the last processor is done with them."""
        await self._teardown()

    async def _teardown(self) -> None:
        """Close every connection and cancel every task, and can run again."""
        try:
            if self._keep_alive_task and self._task_manager:
                await self._task_manager.cancel_task(self._keep_alive_task)
                self._keep_alive_task = None

            await self._ws_disconnect()
            await self._livekit_disconnect()

            if self._event_task and self._task_manager:
                await self._task_manager.cancel_task(self._event_task)
                self._event_task = None

            if self._heyGen_session is not None:
                await self._api.close_session(self._heyGen_session.session_id)
                self._heyGen_session = None
                self._connected = False
        except Exception as e:
            logger.error(f"Exception during cleanup: {e}")

    async def stop(self) -> None:
        """Stop the client and terminate all connections.

        Tears the connections down there and then, however many processors
        still hold the client, since the session is ending for all of them.
        """
        logger.debug("HeyGenVideoService stopping")
        await self._teardown()

    # websocket connection methods
    async def _ws_connect(self):
        """Connect to HeyGen websocket endpoint."""
        try:
            if self._websocket:
                logger.debug("HeyGenClient ws already connected!")
                return
            logger.debug("HeyGenClient ws connecting")
            assert self._heyGen_session is not None
            assert self._task_manager is not None

            self._websocket = await websocket_connect(
                uri=self._heyGen_session.ws_url,
            )
            self._connected = True
            self._receive_task = self._task_manager.create_task(
                self._ws_receive_task_handler(), name="HeyGenClient_Websocket"
            )
        except Exception as e:
            logger.error(f"{self} initialization error: {e}")
            self._websocket = None

    async def _ws_receive_task_handler(self):
        """Handle incoming WebSocket messages."""
        try:
            while self._connected:
                if self._websocket is None:  # should never happen while _connected is True
                    break
                try:
                    message = await self._websocket.recv()
                    parsed_message = json.loads(message)
                    await self._handle_ws_server_event(parsed_message)
                except ConnectionClosedOK:
                    logger.debug("HeyGenClient: WebSocket closed normally")
                    break
                except Exception as e:
                    logger.error(f"Error processing WebSocket message: {e}")
                    break
        finally:
            self._connected = False
            logger.debug("HeyGenClient: WS receive handler exited, state cleaned up")

    async def _handle_ws_server_event(self, event: dict) -> None:
        """Handle an event from HeyGen websocket."""
        event_type = event.get("type")
        if event_type == "session.state_updated":
            state = event.get("state")
            logger.debug(f"HeyGenClient ws session state updated: {state}")
        elif event_type == "agent.state_updated":
            logger.debug(
                f"HeyGenClient ws agent state updated: "
                f"{event.get('previous_state')} -> {event.get('new_state')}"
            )
        else:
            logger.trace(f"HeyGenClient ws received unknown event: {event_type}")

    async def _ws_disconnect(self) -> None:
        """Disconnect from HeyGen websocket endpoint."""
        try:
            self._connected = False
            if self._receive_task and self._task_manager:
                await self._task_manager.cancel_task(self._receive_task)
                self._receive_task = None
            if self._websocket:
                await self._websocket.close()
        except Exception as e:
            logger.error(f"{self} disconnect error: {e}")
        finally:
            self._websocket = None

    async def _ws_send(self, message: dict) -> None:
        """Send a message to HeyGen websocket."""
        if not self._connected:
            logger.debug(f"{self} websocket is not connected anymore.")
            return
        try:
            if self._websocket:
                await self._websocket.send(json.dumps(message))
        except Exception as e:
            logger.error(f"Error sending message to HeyGen websocket: {e}")
            raise e

    async def _keep_alive_handler(self):
        """Periodically send keep-alive to prevent session timeout (5 min inactivity limit)."""
        while self._connected:
            await asyncio.sleep(150)  # 2.5 minutes
            if self._connected:
                try:
                    await self._ws_send(
                        {
                            "type": "session.keep_alive",
                            "event_id": str(uuid.uuid4()),
                        }
                    )
                    logger.debug("HeyGenClient: Sent keep-alive")
                except Exception as e:
                    logger.warning(f"HeyGenClient: Keep-alive failed: {e}")

    async def interrupt(self, event_id: str | None) -> None:
        """Interrupt the avatar's current action.

        Stops the current animation/speech and returns the avatar to idle state.
        Useful for handling user interruptions during avatar speech.

        Args:
            event_id: The event to interrupt, or None when the avatar is not
                mid-utterance.
        """
        logger.debug("HeyGenClient interrupt")
        self._reset_audio_timing()
        await self._ws_send(
            {
                "type": "agent.interrupt",
                "event_id": event_id,
            }
        )

    async def start_agent_listening(self) -> None:
        """Start the avatar's listening animation.

        Triggers visual cues indicating the avatar is listening to user input.
        """
        logger.debug("HeyGenClient start_agent_listening")
        await self._ws_send(
            {
                "type": "agent.start_listening",
                "event_id": str(uuid.uuid4()),
            }
        )

    async def stop_agent_listening(self) -> None:
        """Stop the avatar's listening animation.

        Returns the avatar to idle state from listening state.
        """
        await self._ws_send(
            {
                "type": "agent.stop_listening",
                "event_id": str(uuid.uuid4()),
            }
        )

    def transport_ready(self) -> None:
        """Indicates that the output transport is ready and able to receive frames."""
        self._transport_ready = True

    @property
    def join_url(self) -> str | None:
        """Get a LiveKit Meet link that joins the session as the user.

        The link carries the session's client access token: anyone who has it
        can join the session as the user while the token is valid, so hand it
        only to that user and keep it out of logs.

        Returns:
            The link, or None while no session is active.
        """
        session = self._heyGen_session
        if not session:
            return None
        return f"https://meet.livekit.io/custom?liveKitUrl={session.livekit_url}&token={session.access_token}"

    @property
    def out_sample_rate(self) -> int:
        """Get the output sample rate.

        Returns:
            The output sample rate in Hz.
        """
        return self._out_sample_rate

    @property
    def in_sample_rate(self) -> int:
        """Get the input sample rate.

        Returns:
            The input sample rate in Hz.
        """
        return self._in_sample_rate

    async def agent_speak(self, audio: bytes, event_id: str) -> None:
        """Send audio data to the agent speak.

        Args:
            audio: Audio data as raw bytes (will be base64 encoded)
            event_id: Unique identifier for the event
        """
        audio_base64 = base64.b64encode(audio).decode("utf-8")
        await self._ws_send(
            {
                "type": "agent.speak",
                "audio": audio_base64,
                "event_id": event_id,
            }
        )
        # Simulate audio playback with a sleep.
        await self._write_audio_sleep(len(audio))

    def _reset_audio_timing(self):
        """Reset audio timing control variables."""
        self._audio_seconds_sent = 0.0
        self._next_send_time = 0

    async def _write_audio_sleep(self, audio_bytes: int):
        """Simulate audio playback timing with appropriate delays.

        Args:
            audio_bytes: Number of raw audio bytes sent (24kHz, 16-bit mono).
        """
        # Compute actual audio duration from bytes (24kHz, 16-bit mono = 2 bytes/sample)
        chunk_duration = audio_bytes / (HEY_GEN_SAMPLE_RATE * 2)

        # Skip sleeping for the first 3 seconds of audio to reduce initial latency
        if self._audio_seconds_sent < 3.0:
            self._audio_seconds_sent += chunk_duration
            self._next_send_time = time.monotonic() + chunk_duration
            return

        # After first 3 seconds, pace sends to match real-time playback
        current_time = time.monotonic()
        sleep_duration = max(0, self._next_send_time - current_time)
        if sleep_duration > 0:
            await asyncio.sleep(sleep_duration)
            self._next_send_time += chunk_duration
        else:
            self._next_send_time = time.monotonic() + chunk_duration

    async def agent_speak_end(self, event_id: str) -> None:
        """Send signaling that the agent has finished speaking.

        Args:
            event_id: Unique identifier for the event
        """
        self._reset_audio_timing()
        await self._ws_send(
            {
                "type": "agent.speak_end",
                "event_id": event_id,
            }
        )

    async def capture_participant_audio(self, participant_id: str, callback) -> None:
        """Capture audio frames from the HeyGen avatar.

        Args:
            participant_id: Identifier of the participant to capture audio from
            callback: Async function to handle received audio frames
        """
        assert self._task_manager is not None

        logger.debug(
            f"capture_participant_audio: {participant_id}, sample_rate: {self._in_sample_rate}"
        )
        self._audio_frame_callback = callback
        if self._audio_task is not None:
            logger.warning(
                "Trying to capture more than one audio stream. It is currently not supported."
            )
            return

        # Check if we already have audio tracks and participant is connected
        if self._livekit_room and participant_id in self._livekit_room.remote_participants:
            participant = self._livekit_room.remote_participants[participant_id]
            for track_pub in participant.track_publications.values():
                if track_pub.kind == rtc.TrackKind.KIND_AUDIO and track_pub.track is not None:
                    logger.debug(f"Starting audio capture for existing track: {track_pub.sid}")
                    audio_stream = rtc.AudioStream(
                        track=track_pub.track, sample_rate=self._in_sample_rate
                    )
                    self._audio_task = self._task_manager.create_task(
                        self._process_audio_frames(audio_stream), name="HeyGenClient_Receive_Audio"
                    )
                    break

    async def capture_participant_video(self, participant_id: str, callback) -> None:
        """Capture video frames from the HeyGen avatar.

        Args:
            participant_id: Identifier of the participant to capture video from
            callback: Async function to handle received video frames
        """
        assert self._task_manager is not None

        logger.debug(f"capture_participant_video: {participant_id}")
        self._video_frame_callback = callback
        if self._video_task is not None:
            logger.warning(
                "Trying to capture more than one audio stream. It is currently not supported."
            )
            return

        # Check if we already have video tracks and participant is connected
        if self._livekit_room and participant_id in self._livekit_room.remote_participants:
            participant = self._livekit_room.remote_participants[participant_id]
            for track_pub in participant.track_publications.values():
                if track_pub.kind == rtc.TrackKind.KIND_VIDEO and track_pub.track is not None:
                    logger.debug(f"Starting video capture for existing track: {track_pub.sid}")
                    video_stream = rtc.VideoStream(track_pub.track)
                    self._video_task = self._task_manager.create_task(
                        self._process_video_frames(video_stream), name="HeyGenClient_Receive_Video"
                    )
                    break

    # Livekit integration to receive audio and video
    async def _process_audio_frames(self, stream: rtc.AudioStream):
        """Process audio frames from LiveKit stream."""
        try:
            logger.debug("Starting audio frame processing...")
            async for frame_event in stream:
                try:
                    audio_frame = frame_event.frame
                    # Convert audio to raw bytes
                    audio_data = bytes(audio_frame.data)

                    audio_frame = AudioRawFrame(
                        audio=audio_data,
                        sample_rate=audio_frame.sample_rate,
                        num_channels=1,  # HeyGen uses mono audio
                    )
                    if self._transport_ready and self._audio_frame_callback:
                        await self._audio_frame_callback(audio_frame)

                except Exception as e:
                    logger.error(f"Error processing audio frame: {e}")
        except Exception as e:
            logger.error(f"Error processing audio frames: {e}")
        finally:
            logger.debug("Audio frame processing ended.")

    async def _process_video_frames(self, stream: rtc.VideoStream):
        """Process video frames from LiveKit stream."""
        try:
            logger.debug("Starting video frame processing...")
            async for frame_event in stream:
                try:
                    video_frame = frame_event.frame

                    # Convert to RGB24 if not already
                    if video_frame.type != VideoBufferType.RGB24:
                        video_frame = video_frame.convert(VideoBufferType.RGB24)

                    # Create frame with original dimensions
                    image_frame = ImageRawFrame(
                        image=bytes(video_frame.data),
                        size=(video_frame.width, video_frame.height),
                        format="RGB",
                    )
                    if self._transport_ready and self._video_frame_callback:
                        await self._video_frame_callback(image_frame)
                except Exception as e:
                    logger.error(f"Error processing individual video frame: {e}")
        except Exception as e:
            logger.error(f"Error processing video frames: {e}")
        finally:
            logger.debug("Video frame processing ended.")

    async def _livekit_connect(self):
        """Connect to LiveKit room."""
        assert self._heyGen_session is not None
        assert self._task_manager is not None

        try:
            logger.debug(
                f"HeyGenClient livekit connecting to room URL: {self._heyGen_session.livekit_url}"
            )
            self._livekit_room = rtc.Room()

            @self._livekit_room.on("participant_connected")
            def on_participant_connected(participant: rtc.RemoteParticipant):
                logger.debug(
                    f"Participant connected - SID: {participant.sid}, Identity: {participant.identity}"
                )
                for track_pub in participant.track_publications.values():
                    logger.debug(
                        f"Available track - SID: {track_pub.sid}, Kind: {track_pub.kind}, Name: {track_pub.name}"
                    )
                self._call_event_callback(
                    self._callbacks.on_participant_connected, participant.identity
                )

            @self._livekit_room.on("track_subscribed")
            def on_track_subscribed(
                track: rtc.Track,
                publication: rtc.RemoteTrackPublication,
                participant: rtc.RemoteParticipant,
            ):
                assert self._task_manager is not None

                if (
                    track.kind == rtc.TrackKind.KIND_VIDEO
                    and self._video_frame_callback is not None
                    and self._video_task is None
                ):
                    logger.debug(f"Creating video stream processor for track: {publication.sid}")
                    video_stream = rtc.VideoStream(track)
                    self._video_task = self._task_manager.create_task(
                        self._process_video_frames(video_stream), name="HeyGenClient_Receive_Video"
                    )
                elif (
                    track.kind == rtc.TrackKind.KIND_AUDIO
                    and self._audio_frame_callback is not None
                    and self._audio_task is None
                ):
                    logger.debug(f"Creating audio stream processor for track: {publication.sid}")
                    audio_stream = rtc.AudioStream(track=track, sample_rate=self._in_sample_rate)
                    self._audio_task = self._task_manager.create_task(
                        self._process_audio_frames(audio_stream), name="HeyGenClient_Receive_Audio"
                    )

            @self._livekit_room.on("track_unsubscribed")
            def on_track_unsubscribed(
                track: rtc.Track,
                publication: rtc.RemoteTrackPublication,
                participant: rtc.RemoteParticipant,
            ):
                logger.debug(f"Track unsubscribed - SID: {publication.sid}, Kind: {track.kind}")

            @self._livekit_room.on("participant_disconnected")
            def on_participant_disconnected(participant: rtc.RemoteParticipant):
                logger.debug(
                    f"Participant disconnected - SID: {participant.sid}, Identity: {participant.identity}"
                )
                self._call_event_callback(
                    self._callbacks.on_participant_disconnected, participant.identity
                )

            access_token = (
                self._heyGen_session.livekit_agent_token
                if not self._connect_as_user
                else self._heyGen_session.access_token
            )

            await self._livekit_room.connect(self._heyGen_session.livekit_url, access_token)
            logger.debug(f"Successfully connected to LiveKit room: {self._livekit_room.name}")
            logger.debug(f"Local participant SID: {self._livekit_room.local_participant.sid}")
            logger.debug(
                f"Number of remote participants: {len(self._livekit_room.remote_participants)}"
            )

            # Log existing participants and their tracks
            for participant in self._livekit_room.remote_participants.values():
                logger.debug(
                    f"Existing participant - SID: {participant.sid}, Identity: {participant.identity}"
                )
                self._call_event_callback(
                    self._callbacks.on_participant_connected, participant.identity
                )
                for track_pub in participant.track_publications.values():
                    logger.debug(
                        f"Existing track - SID: {track_pub.sid}, Kind: {track_pub.kind}, Name: {track_pub.name}"
                    )

        except Exception as e:
            logger.error(f"LiveKit initialization error: {e}")
            self._livekit_room = None

    async def _livekit_disconnect(self):
        """Disconnect from LiveKit room."""
        try:
            logger.debug("Starting LiveKit disconnect...")
            if self._video_task:
                assert self._task_manager is not None
                await self._task_manager.cancel_task(self._video_task)
                self._video_task = None

            if self._audio_task:
                assert self._task_manager is not None
                await self._task_manager.cancel_task(self._audio_task)
                self._audio_task = None

            if self._livekit_room:
                logger.debug("Disconnecting from LiveKit room")
                await self._livekit_room.disconnect()
                self._livekit_room = None
                logger.debug("Successfully disconnected from LiveKit room")
        except Exception as e:
            logger.error(f"LiveKit disconnect error: {e}")

    #
    # Queue callback handling
    #

    def _call_event_callback(self, callback, *args):
        """Queue an event callback for async execution."""
        if self._event_queue is not None:
            self._event_queue.put_nowait((callback, *args))

    async def _callback_task_handler(self, queue: asyncio.Queue):
        """Handle queued callbacks from the specified queue."""
        while True:
            (callback, *args) = await queue.get()
            await callback(*args)
            queue.task_done()
