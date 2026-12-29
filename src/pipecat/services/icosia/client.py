#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""ICOSIA realtime control WebSocket and LiveKit media client for Pipecat."""

import asyncio
import contextlib
import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp
from loguru import logger
from pydantic import BaseModel

from pipecat.frames.frames import AudioRawFrame, ImageRawFrame
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.icosia.api import (
    DEFAULT_BASE_URL,
    CameraMode,
    ConversationalState,
    IcosiaApi,
    IcosiaLiveKitConfig,
    IcosiaSession,
    IcosiaSessionParams,
    IcosiaSessionReadyInfo,
    Intensity,
    InterruptMode,
)
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.shared import acquires, releases

# ICOSIA realtime audio input expects 24 kHz 16-bit signed little-endian mono PCM.
ICOSIA_SAMPLE_RATE = 24000
ICOSIA_AUDIO_CHUNK_BYTES = 4800  # 100 ms at 24 kHz s16le mono
ICOSIA_KEEPALIVE_INTERVAL_SECS = 20.0


def _import_livekit():
    """Import ``livekit.api`` and ``livekit.rtc`` with a clear install hint."""
    try:
        from livekit import api as lk_api
        from livekit import rtc
        from livekit.rtc._proto.video_frame_pb2 import VideoBufferType

        return lk_api, rtc, VideoBufferType
    except ModuleNotFoundError as e:
        logger.error(f"Exception: {e}")
        logger.error('In order to use ICOSIA with LiveKit, run `uv add "pipecat-ai[icosia]"`.')
        raise ImportError(f"Missing module: {e}") from e


class IcosiaCallbacks(BaseModel):
    """Callback handlers for ICOSIA client lifecycle and LiveKit events.

    Parameters:
        on_connected: Called when the ICOSIA session is ready and connected.
        on_participant_connected: Called when a remote LiveKit participant joins.
        on_participant_disconnected: Called when a remote LiveKit participant leaves.
        on_disconnected: Optional callback invoked when the control WebSocket closes
            unexpectedly after ``session.ready``.
    """

    on_connected: Callable[[], Awaitable[None]]
    on_participant_connected: Callable[[str], Awaitable[None]]
    on_participant_disconnected: Callable[[str], Awaitable[None]]
    on_disconnected: Callable[[str], Awaitable[None]] | None = None


class IcosiaClient:
    """Client for the ICOSIA ICO-1 realtime avatar API.

    Manages:
    1. REST session lifecycle (``POST /v1/sessions``, keepalive, ``DELETE /v1/sessions/{id}``).
    2. ``icosia.v1`` control WebSocket for ``session.start``, binary 24 kHz PCM16
       audio streaming (``drive.speech.audio.start`` / binary chunks /
       ``drive.speech.audio.end``), interruptions (``intervene.interrupt``),
       conversational states (``intervene.state``), and gestures (``intervene.perform``).
    3. Optional LiveKit room subscription to receive the avatar's video and audio
       tracks and forward them into the Pipecat pipeline.
    """

    def __init__(
        self,
        *,
        api_key: str,
        session: aiohttp.ClientSession,
        params: TransportParams,
        session_params: IcosiaSessionParams | None = None,
        callbacks: IcosiaCallbacks,
        base_url: str = DEFAULT_BASE_URL,
        keepalive_interval_s: float = ICOSIA_KEEPALIVE_INTERVAL_SECS,
        start_timeout_s: float = 45.0,
    ) -> None:
        """Initialize the ICOSIA client.

        Args:
            api_key: ICOSIA API key.
            session: Shared ``aiohttp.ClientSession``.
            params: Transport configuration parameters (audio sample rates).
            session_params: ICOSIA session and optional LiveKit output configuration.
            callbacks: Event callbacks for connection and LiveKit participants.
            base_url: ICOSIA API base URL.
            keepalive_interval_s: Interval in seconds between keepalive POSTs.
            start_timeout_s: Timeout in seconds waiting for ``session.ready``.
        """
        self._http_session = session
        self._api = IcosiaApi(api_key, session=session, base_url=base_url)
        self._params = params
        self._session_params = session_params or IcosiaSessionParams()
        self._callbacks = callbacks
        self._keepalive_interval_s = keepalive_interval_s
        self._start_timeout_s = start_timeout_s

        self._icosia_session: IcosiaSession | None = None
        self._ready_info: IcosiaSessionReadyInfo | None = None
        self._websocket: aiohttp.ClientWebSocketResponse[Any] | None = None
        self._receive_task: asyncio.Task[Any] | None = None
        self._ready_future: asyncio.Future[IcosiaSessionReadyInfo] | None = None
        self._keepalive_task: asyncio.Task[Any] | None = None
        self._task_manager: BaseTaskManager | None = None

        self._in_sample_rate = 0
        self._out_sample_rate = ICOSIA_SAMPLE_RATE
        self._connected = False
        self._closing = False
        self._transport_ready = False

        self._event_queue: (
            asyncio.Queue[tuple[Callable[..., Awaitable[None]], tuple[Any, ...]]] | None
        ) = None
        self._event_task: asyncio.Task[Any] | None = None

        self._livekit_room: Any = None
        self._video_task: asyncio.Task[Any] | None = None
        self._audio_task: asyncio.Task[Any] | None = None
        self._video_stream: Any = None
        self._audio_stream: Any = None
        self._video_track_sid: str | None = None
        self._audio_track_sid: str | None = None
        self._video_frame_callback: Callable[[ImageRawFrame], Awaitable[None]] | None = None
        self._audio_frame_callback: Callable[[AudioRawFrame], Awaitable[None]] | None = None

    @property
    def session_id(self) -> str | None:
        """Return the active ICOSIA session ID, or ``None`` if not started."""
        return self._icosia_session.id if self._icosia_session else None

    @property
    def ready_info(self) -> IcosiaSessionReadyInfo | None:
        """Return the ``session.ready`` metadata, or ``None`` if not yet ready."""
        return self._ready_info

    @property
    def out_sample_rate(self) -> int:
        """Return the PCM sample rate expected by ICOSIA audio input (24000 Hz)."""
        return self._out_sample_rate

    @property
    def in_sample_rate(self) -> int:
        """Return the audio sample rate requested when receiving LiveKit audio."""
        return self._in_sample_rate

    def transport_ready(self) -> None:
        """Mark the downstream output transport as ready to receive frames."""
        self._transport_ready = True

    def _build_livekit_tokens(self, cfg: IcosiaLiveKitConfig) -> tuple[str, str | None]:
        """Resolve or mint publisher and subscriber LiveKit JWTs."""
        publisher_token = cfg.publisher_token
        subscriber_token = cfg.subscriber_token

        if not publisher_token:
            if not cfg.api_key or not cfg.api_secret:
                raise ValueError(
                    "IcosiaLiveKitConfig requires either publisher_token or (api_key, api_secret)."
                )
            lk_api, _, _ = _import_livekit()
            room_name = cfg.room_name or f"icosia-avatar-{uuid.uuid4().hex[:8]}"
            publisher_token = str(
                lk_api.AccessToken(cfg.api_key, cfg.api_secret)
                .with_identity(cfg.avatar_identity)
                .with_name(cfg.avatar_name)
                .with_grants(
                    lk_api.VideoGrants(
                        room_join=True,
                        room=room_name,
                        can_publish=True,
                        can_publish_data=True,
                        can_subscribe=False,
                    )
                )
                .to_jwt()
            )
            if not subscriber_token:
                subscriber_token = str(
                    lk_api.AccessToken(cfg.api_key, cfg.api_secret)
                    .with_identity(cfg.subscriber_identity)
                    .with_grants(
                        lk_api.VideoGrants(
                            room_join=True,
                            room=room_name,
                            can_publish=False,
                            can_subscribe=True,
                        )
                    )
                    .to_jwt()
                )
        elif not subscriber_token and cfg.api_key and cfg.api_secret and cfg.room_name:
            lk_api, _, _ = _import_livekit()
            subscriber_token = str(
                lk_api.AccessToken(cfg.api_key, cfg.api_secret)
                .with_identity(cfg.subscriber_identity)
                .with_grants(
                    lk_api.VideoGrants(
                        room_join=True,
                        room=cfg.room_name,
                        can_publish=False,
                        can_subscribe=True,
                    )
                )
                .to_jwt()
            )

        assert publisher_token is not None
        return publisher_token, subscriber_token

    async def _resolve_avatar_id(self) -> str:
        """Return the configured avatar ID or pick the first ready avatar on the account."""
        if self._session_params.avatar_id:
            return self._session_params.avatar_id
        avatars = await self._api.list_avatars()
        ready_avatar = next((a for a in avatars if a.get("status") == "ready"), None)
        if not ready_avatar or not ready_avatar.get("id"):
            raise RuntimeError("No ready avatars found on this ICOSIA account.")
        return str(ready_avatar["id"])

    @acquires("client")
    async def setup(self, setup: FrameProcessorSetup) -> None:
        """Provision the ICOSIA session, connect control WebSocket, and optionally join LiveKit.

        Args:
            setup: Frame processor setup containing the task manager and sample rates.
        """
        self._task_manager = setup.task_manager
        self._closing = False
        try:
            self._in_sample_rate = self._params.audio_in_sample_rate or setup.audio_in_sample_rate
            self._out_sample_rate = self._params.audio_out_sample_rate or ICOSIA_SAMPLE_RATE

            self._event_queue = asyncio.Queue()
            self._event_task = self._task_manager.create_task(
                self._callback_task_handler(self._event_queue),
                f"{self}::event_callback_task",
            )

            avatar_id = await self._resolve_avatar_id()
            session = await self._api.create_session(
                quality=self._session_params.quality,
                wait_s=self._session_params.wait_s,
                idle_timeout_s=self._session_params.idle_timeout_s,
                max_duration_s=self._session_params.max_duration_s,
            )
            self._icosia_session = session
            logger.debug(f"ICOSIA session created: {session.id} (state={session.state})")

            if session.state == "queued":
                session = await self._api.wait_for_session_slot(session.id)
                self._icosia_session = session

            outputs: list[dict[str, Any]] = []
            subscriber_token: str | None = None
            lk_cfg = self._session_params.livekit_config
            if lk_cfg is not None:
                publisher_token, subscriber_token = self._build_livekit_tokens(lk_cfg)
                outputs.append(
                    {
                        "id": "lk-main",
                        "type": "livekit",
                        "url": lk_cfg.url,
                        "token": publisher_token,
                        "identity": lk_cfg.avatar_identity,
                        "data_channel": lk_cfg.data_channel,
                    }
                )
            if self._session_params.extra_outputs:
                outputs.extend(self._session_params.extra_outputs)

            await self._ws_connect(avatar_id=avatar_id, outputs=outputs or None)

            if lk_cfg is not None and subscriber_token:
                await self._livekit_connect(lk_cfg.url, subscriber_token)

            if self._keepalive_interval_s > 0:
                self._keepalive_task = self._task_manager.create_task(
                    self._keepalive_handler(), name="IcosiaClient_KeepAlive"
                )

            self._call_event_callback(self._callbacks.on_connected)
        except asyncio.CancelledError:
            logger.debug("IcosiaClient setup cancelled; running teardown")
            await self._teardown(raise_on_end_error=False)
            raise
        except Exception as e:
            logger.error(f"Failed to setup IcosiaClient: {e}")
            await self._teardown(raise_on_end_error=False)
            raise

    @releases("client")
    async def cleanup(self) -> None:
        """Release all client resources once the service cleans up."""
        await self._teardown()

    async def stop(self) -> None:
        """Stop the client and end the ICOSIA session immediately."""
        logger.debug("IcosiaClient stopping")
        await self._teardown()

    async def _teardown(self, *, raise_on_end_error: bool = True) -> None:
        """Idempotently close WebSocket, LiveKit room, background tasks, and REST session."""
        self._closing = True
        end_session_error: Exception | None = None
        try:
            if self._keepalive_task and self._task_manager:
                await self._task_manager.cancel_task(self._keepalive_task)
                self._keepalive_task = None

            await self._ws_disconnect()
            await self._livekit_disconnect()

            if self._event_task and self._task_manager:
                await self._task_manager.cancel_task(self._event_task)
                self._event_task = None

            if self._icosia_session is not None:
                sid = self._icosia_session.id
                try:
                    await self._api.end_session(sid)
                except Exception as e:
                    logger.error(f"Failed to end ICOSIA session {sid}: {e}")
                    end_session_error = e
                else:
                    self._icosia_session = None
                    logger.debug(f"ICOSIA session ended: {sid}")

            self._connected = False
            self._ready_info = None
        except Exception as e:
            logger.error(f"Exception during IcosiaClient teardown: {e}")

        if end_session_error is not None and raise_on_end_error:
            raise end_session_error

    async def _ws_connect(
        self,
        *,
        avatar_id: str,
        outputs: list[dict[str, Any]] | None = None,
    ) -> None:
        """Connect the ``icosia.v1`` control WebSocket and wait for ``session.ready``."""
        assert self._icosia_session is not None
        assert self._task_manager is not None

        ws_url = self._api.ws_url_for_session(self._icosia_session.id)
        logger.debug(
            f"IcosiaClient connecting control WebSocket for session {self._icosia_session.id}"
        )

        try:
            self._websocket = await self._http_session.ws_connect(
                ws_url,
                protocols=("icosia.v1",),
                headers=self._api.auth_headers(),
                heartbeat=20.0,
            )
        except aiohttp.ClientResponseError as exc:
            raise RuntimeError(
                f"ICOSIA control WebSocket handshake failed (HTTP {exc.status})"
            ) from None

        self._connected = True
        loop = asyncio.get_running_loop()
        self._ready_future = loop.create_future()
        self._receive_task = self._task_manager.create_task(
            self._ws_receive_task_handler(), name="IcosiaClient_Websocket"
        )

        payload: dict[str, Any] = {
            "event": "session.start",
            "id": f"start-{uuid.uuid4().hex[:8]}",
            "profile": self._session_params.profile,
            "idle_mode": self._session_params.idle_mode,
            "references": [{"role": "identity", "asset": avatar_id}],
        }
        if self._session_params.aspect_ratio:
            payload["aspect_ratio"] = self._session_params.aspect_ratio
        if self._session_params.scene_prompt:
            payload["scene_prompt"] = self._session_params.scene_prompt
        if outputs:
            payload["outputs"] = outputs

        await self._ws_send_json(payload)
        self._ready_info = await asyncio.wait_for(self._ready_future, timeout=self._start_timeout_s)
        logger.info(
            f"ICOSIA session ready (session_id={self._icosia_session.id}, "
            f"avatar={self._ready_info.avatar}, output={self._ready_info.output})"
        )

    async def _ws_receive_task_handler(self) -> None:
        """Read and dispatch JSON events from the ICOSIA control WebSocket."""
        ws = self._websocket
        if ws is None:
            return
        disconnect_reason: str | None = None
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        event = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict):
                        self._handle_ws_server_event(event)
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED):
                    disconnect_reason = f"ICOSIA control WebSocket closed (code={ws.close_code})"
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    disconnect_reason = f"ICOSIA control WebSocket error: {ws.exception()}"
                    break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            disconnect_reason = f"ICOSIA control WebSocket receive error: {e}"
            logger.error(f"IcosiaClient WebSocket receive error: {e}")
        finally:
            self._connected = False
            if self._ready_future is not None and not self._ready_future.done():
                self._ready_future.set_exception(
                    RuntimeError(
                        disconnect_reason or "ICOSIA control WebSocket closed before session.ready"
                    )
                )
            elif not self._closing and self._callbacks.on_disconnected is not None:
                self._call_event_callback(
                    self._callbacks.on_disconnected,
                    disconnect_reason or "ICOSIA control WebSocket closed unexpectedly",
                )
            logger.debug("IcosiaClient WebSocket receive handler exited")

    def _handle_ws_server_event(self, event: dict[str, Any]) -> None:
        """Handle an event received on the ``icosia.v1`` control WebSocket."""
        kind = str(event.get("event", ""))
        if kind == "session.ready":
            info = IcosiaSessionReadyInfo.from_event(event)
            if self._ready_future is not None and not self._ready_future.done():
                self._ready_future.set_result(info)
        elif kind == "error":
            code = str(event.get("code", "server_error"))
            message = str(event.get("message", "ICOSIA server error"))
            logger.error(f"ICOSIA server error [{code}]: {message}")
            if self._ready_future is not None and not self._ready_future.done():
                self._ready_future.set_exception(RuntimeError(f"ICOSIA error [{code}]: {message}"))
        elif kind == "command.rejected":
            logger.warning(
                f"ICOSIA command rejected (id={event.get('id')}, "
                f"code={event.get('code')}): {event.get('message')}"
            )
        else:
            logger.trace(f"ICOSIA control event: {kind}")

    async def _ws_disconnect(self) -> None:
        """Send ``session.end`` and close the control WebSocket cleanly."""
        self._closing = True
        self._connected = False
        ws = self._websocket
        self._websocket = None
        if ws is not None and not ws.closed:
            with contextlib.suppress(Exception):
                await ws.send_json({"event": "session.end", "id": f"end-{uuid.uuid4().hex[:8]}"})
            with contextlib.suppress(Exception):
                await ws.close(code=1000, message=b"client closed")
        if self._receive_task and self._task_manager:
            await self._task_manager.cancel_task(self._receive_task)
            self._receive_task = None

    async def _ws_send_json(self, message: dict[str, Any]) -> None:
        """Send a JSON control frame on the WebSocket if connected."""
        if not self._connected or self._websocket is None or self._websocket.closed:
            if self._closing:
                logger.debug("IcosiaClient WebSocket is closing; dropping JSON frame")
                return
            raise ConnectionError("ICOSIA control WebSocket is not connected")
        await self._websocket.send_json(message)

    async def _keepalive_handler(self) -> None:
        """Periodically call ``POST /v1/sessions/{id}/keepalive`` to prevent idle pause."""
        while self._connected and self._icosia_session is not None:
            await asyncio.sleep(self._keepalive_interval_s)
            if not self._connected or self._icosia_session is None:
                break
            try:
                await self._api.keepalive_session(self._icosia_session.id)
                logger.trace(f"ICOSIA keepalive sent for session {self._icosia_session.id}")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"ICOSIA keepalive failed: {e}")

    #
    # Speech audio streaming & control commands
    #

    async def start_speech(
        self,
        clip_id: str,
        *,
        when: str = "now",
        text: str | None = None,
    ) -> None:
        """Open a new realtime audio clip via ``drive.speech.audio.start``.

        Args:
            clip_id: Unique identifier for this utterance clip.
            when: Scheduling mode (``"now"`` to cut in immediately or ``"queue"``).
            text: Optional subtitle text for the clip.
        """
        payload: dict[str, Any] = {
            "event": "drive.speech.audio.start",
            "id": clip_id,
            "when": when,
        }
        if text:
            payload["text"] = text
        await self._ws_send_json(payload)

    async def send_audio(self, pcm_24k_mono_le: bytes) -> None:
        """Stream raw 24 kHz 16-bit signed LE mono PCM bytes as binary WebSocket frames.

        Args:
            pcm_24k_mono_le: Raw PCM16 mono audio bytes (even length).
        """
        if not pcm_24k_mono_le:
            return
        if len(pcm_24k_mono_le) % 2 != 0:
            raise ValueError("PCM16 audio chunk must have an even number of bytes")
        if not self._connected or self._websocket is None or self._websocket.closed:
            if self._closing:
                logger.debug("IcosiaClient WebSocket is closing; dropping audio chunk")
                return
            raise ConnectionError("ICOSIA control WebSocket is not connected")

        for offset in range(0, len(pcm_24k_mono_le), ICOSIA_AUDIO_CHUNK_BYTES):
            chunk = pcm_24k_mono_le[offset : offset + ICOSIA_AUDIO_CHUNK_BYTES]
            await self._websocket.send_bytes(chunk)

    async def end_speech(self, clip_id: str) -> None:
        """Close the active audio clip via ``drive.speech.audio.end``."""
        await self._ws_send_json({"event": "drive.speech.audio.end", "id": clip_id})

    async def interrupt(self, *, mode: InterruptMode = "hard", fade_ms: int = 120) -> None:
        """Interrupt active avatar speech immediately via ``intervene.interrupt``."""
        await self._ws_send_json(
            {
                "event": "intervene.interrupt",
                "id": f"int-{uuid.uuid4().hex[:8]}",
                "mode": mode,
                "fade_ms": fade_ms,
            }
        )

    async def set_state(
        self,
        state: ConversationalState,
        *,
        intensity: Intensity | None = None,
        camera: CameraMode | None = None,
    ) -> None:
        """Update the avatar's conversational state via ``intervene.state``."""
        payload: dict[str, Any] = {
            "event": "intervene.state",
            "id": f"state-{uuid.uuid4().hex[:8]}",
            "state": state,
        }
        if intensity is not None:
            payload["intensity"] = intensity
        if camera is not None:
            payload["camera"] = camera
        await self._ws_send_json(payload)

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
        """Trigger a gesture preset, free-text action, or product showcase."""
        payload: dict[str, Any] = {
            "event": "intervene.perform",
            "id": f"perf-{uuid.uuid4().hex[:8]}",
        }
        if presets:
            payload["presets"] = presets
        if text:
            payload["text"] = text
        if item:
            payload["item"] = item
        if hold_windows is not None:
            payload["hold_windows"] = hold_windows
        if when:
            payload["when"] = when
        if camera:
            payload["camera"] = camera
        await self._ws_send_json(payload)

    #
    # LiveKit room subscriber for receiving avatar video and audio frames
    #

    def _is_avatar_participant(self, participant_id: str) -> bool:
        """Return whether ``participant_id`` matches the configured LiveKit avatar identity."""
        lk_cfg = self._session_params.livekit_config
        if lk_cfg is None:
            return True
        return participant_id == lk_cfg.avatar_identity

    async def _close_stream(self, stream: Any) -> None:
        """Close a LiveKit media stream if it supports ``aclose()``."""
        if stream is not None and hasattr(stream, "aclose"):
            with contextlib.suppress(Exception):
                await stream.aclose()

    async def _stop_audio_capture(self, track_sid: str | None = None) -> None:
        """Close the active audio stream and cancel its capture task."""
        if track_sid is not None and self._audio_track_sid is not None:
            if self._audio_track_sid != track_sid:
                return
        stream = self._audio_stream
        task = self._audio_task
        self._audio_stream = None
        self._audio_task = None
        self._audio_track_sid = None
        await self._close_stream(stream)
        if task and self._task_manager:
            await self._task_manager.cancel_task(task)

    async def _stop_video_capture(self, track_sid: str | None = None) -> None:
        """Close the active video stream and cancel its capture task."""
        if track_sid is not None and self._video_track_sid is not None:
            if self._video_track_sid != track_sid:
                return
        stream = self._video_stream
        task = self._video_task
        self._video_stream = None
        self._video_task = None
        self._video_track_sid = None
        await self._close_stream(stream)
        if task and self._task_manager:
            await self._task_manager.cancel_task(task)

    def _start_audio_capture(self, track: Any, rtc: Any) -> None:
        """Start capturing audio frames from a LiveKit audio track."""
        assert self._task_manager is not None
        if self._audio_task is not None and not self._audio_task.done():
            return
        audio_stream = rtc.AudioStream(track=track, sample_rate=self._in_sample_rate)
        self._audio_stream = audio_stream
        self._audio_track_sid = getattr(track, "sid", None)
        self._audio_task = self._task_manager.create_task(
            self._process_audio_frames(audio_stream),
            name="IcosiaClient_Receive_Audio",
        )

    def _start_video_capture(self, track: Any, rtc: Any) -> None:
        """Start capturing video frames from a LiveKit video track."""
        assert self._task_manager is not None
        if self._video_task is not None and not self._video_task.done():
            return
        video_stream = rtc.VideoStream(track)
        self._video_stream = video_stream
        self._video_track_sid = getattr(track, "sid", None)
        self._video_task = self._task_manager.create_task(
            self._process_video_frames(video_stream),
            name="IcosiaClient_Receive_Video",
        )

    async def capture_participant_audio(
        self,
        participant_id: str,
        callback: Callable[[AudioRawFrame], Awaitable[None]],
    ) -> None:
        """Start capturing audio frames from a LiveKit participant."""
        assert self._task_manager is not None
        if not self._is_avatar_participant(participant_id):
            return
        self._audio_frame_callback = callback
        if (self._audio_task is not None and not self._audio_task.done()) or (
            self._livekit_room is None
        ):
            return

        _, rtc, _ = _import_livekit()
        if participant_id in self._livekit_room.remote_participants:
            participant = self._livekit_room.remote_participants[participant_id]
            for track_pub in participant.track_publications.values():
                if track_pub.kind == rtc.TrackKind.KIND_AUDIO and track_pub.track is not None:
                    self._start_audio_capture(track_pub.track, rtc)
                    break

    async def capture_participant_video(
        self,
        participant_id: str,
        callback: Callable[[ImageRawFrame], Awaitable[None]],
    ) -> None:
        """Start capturing video frames from a LiveKit participant."""
        assert self._task_manager is not None
        if not self._is_avatar_participant(participant_id):
            return
        self._video_frame_callback = callback
        if (self._video_task is not None and not self._video_task.done()) or (
            self._livekit_room is None
        ):
            return

        _, rtc, _ = _import_livekit()
        if participant_id in self._livekit_room.remote_participants:
            participant = self._livekit_room.remote_participants[participant_id]
            for track_pub in participant.track_publications.values():
                if track_pub.kind == rtc.TrackKind.KIND_VIDEO and track_pub.track is not None:
                    self._start_video_capture(track_pub.track, rtc)
                    break

    async def _process_audio_frames(self, stream: Any) -> None:
        """Forward decoded LiveKit audio frames to the registered callback."""
        try:
            async for frame_event in stream:
                try:
                    lk_frame = frame_event.frame
                    audio_frame = AudioRawFrame(
                        audio=bytes(lk_frame.data),
                        sample_rate=lk_frame.sample_rate,
                        num_channels=lk_frame.num_channels,
                    )
                    if self._transport_ready and self._audio_frame_callback:
                        await self._audio_frame_callback(audio_frame)
                except Exception as e:
                    logger.error(f"Error processing ICOSIA audio frame: {e}")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Error reading ICOSIA audio stream: {e}")
        finally:
            await self._close_stream(stream)
            if self._audio_task is asyncio.current_task():
                self._audio_task = None
                self._audio_stream = None
                self._audio_track_sid = None

    async def _process_video_frames(self, stream: Any) -> None:
        """Forward decoded LiveKit RGB24 video frames to the registered callback."""
        _, _, video_buffer_type = _import_livekit()
        try:
            async for frame_event in stream:
                try:
                    lk_frame = frame_event.frame
                    if lk_frame.type != video_buffer_type.RGB24:
                        lk_frame = lk_frame.convert(video_buffer_type.RGB24)
                    image_frame = ImageRawFrame(
                        image=bytes(lk_frame.data),
                        size=(lk_frame.width, lk_frame.height),
                        format="RGB",
                    )
                    if self._transport_ready and self._video_frame_callback:
                        await self._video_frame_callback(image_frame)
                except Exception as e:
                    logger.error(f"Error processing ICOSIA video frame: {e}")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Error reading ICOSIA video stream: {e}")
        finally:
            await self._close_stream(stream)
            if self._video_task is asyncio.current_task():
                self._video_task = None
                self._video_stream = None
                self._video_track_sid = None

    async def _handle_track_unsubscribed(self, track_kind: Any, track_sid: str | None) -> None:
        """Release capture resources when an avatar media track is unsubscribed."""
        _, rtc, _ = _import_livekit()
        if track_kind == rtc.TrackKind.KIND_VIDEO:
            await self._stop_video_capture(track_sid=track_sid)
        elif track_kind == rtc.TrackKind.KIND_AUDIO:
            await self._stop_audio_capture(track_sid=track_sid)

    async def _handle_participant_disconnected(self, participant_id: str) -> None:
        """Release avatar capture tasks when the avatar leaves and notify callbacks."""
        if self._is_avatar_participant(participant_id):
            await self._stop_video_capture()
            await self._stop_audio_capture()
        await self._callbacks.on_participant_disconnected(participant_id)

    async def _livekit_connect(self, livekit_url: str, subscriber_token: str) -> None:
        """Join the configured LiveKit room to subscribe to the avatar's tracks."""
        assert self._task_manager is not None
        _, rtc, _ = _import_livekit()

        self._livekit_room = rtc.Room()

        @self._livekit_room.on("participant_connected")
        def on_participant_connected(participant: Any) -> None:
            self._call_event_callback(
                self._callbacks.on_participant_connected, participant.identity
            )

        @self._livekit_room.on("track_subscribed")
        def on_track_subscribed(track: Any, publication: Any, participant: Any) -> None:
            assert self._task_manager is not None
            if not self._is_avatar_participant(participant.identity):
                return
            if track.kind == rtc.TrackKind.KIND_VIDEO and self._video_frame_callback is not None:
                self._start_video_capture(track, rtc)
            elif track.kind == rtc.TrackKind.KIND_AUDIO and self._audio_frame_callback is not None:
                self._start_audio_capture(track, rtc)

        @self._livekit_room.on("track_unsubscribed")
        def on_track_unsubscribed(track: Any, publication: Any, participant: Any) -> None:
            if not self._is_avatar_participant(participant.identity):
                return
            self._call_event_callback(
                self._handle_track_unsubscribed, track.kind, getattr(track, "sid", None)
            )

        @self._livekit_room.on("participant_disconnected")
        def on_participant_disconnected(participant: Any) -> None:
            self._call_event_callback(self._handle_participant_disconnected, participant.identity)

        await self._livekit_room.connect(livekit_url, subscriber_token)
        logger.debug(f"IcosiaClient connected to LiveKit room: {self._livekit_room.name}")

        for participant in self._livekit_room.remote_participants.values():
            self._call_event_callback(
                self._callbacks.on_participant_connected, participant.identity
            )

    async def _livekit_disconnect(self) -> None:
        """Cancel LiveKit stream tasks and disconnect from the room."""
        try:
            await self._stop_video_capture()
            await self._stop_audio_capture()
            if self._livekit_room is not None:
                await self._livekit_room.disconnect()
                self._livekit_room = None
        except Exception as e:
            logger.error(f"IcosiaClient LiveKit disconnect error: {e}")

    def _call_event_callback(
        self,
        callback: Callable[..., Awaitable[None]],
        *args: Any,
    ) -> None:
        """Queue an event callback for asynchronous execution."""
        if self._event_queue is not None:
            self._event_queue.put_nowait((callback, args))

    async def _callback_task_handler(
        self,
        queue: asyncio.Queue[tuple[Callable[..., Awaitable[None]], tuple[Any, ...]]],
    ) -> None:
        """Dispatch queued callbacks sequentially."""
        while True:
            callback, args = await queue.get()
            try:
                await callback(*args)
            finally:
                queue.task_done()
