#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""ICOSIA (ICO-1) REST API client and request/response models.

See https://developers.icosia.ai for the full REST and WebSocket specification.
"""

import asyncio
import uuid
from typing import Any, Literal
from urllib.parse import quote

import aiohttp
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_BASE_URL = "https://api.icosia.ai"

SessionQuality = Literal["720p", "1080p"]
SessionProfile = Literal["interactive_stream", "buffered_timeline"]
IdleMode = Literal["silent_listen", "script_loop"]
AspectRatio = Literal["9:16", "16:9", "1:1", "3:4", "4:3"]
ConversationalState = Literal[
    "listening",
    "thinking",
    "warm",
    "empathetic",
    "excited",
    "calm",
    "idle",
]
InterruptMode = Literal["hard", "soft"]
CameraMode = Literal["locked", "free"]
Intensity = Literal["normal", "subtle"]


def _parse_dimensions(value: Any, default: tuple[int, int] = (720, 1280)) -> tuple[int, int]:
    """Parse an ICOSIA resolution string (e.g. ``'720x1280'``) or tuple into ``(w, h)``."""
    if isinstance(value, str) and "x" in value.lower():
        parts = value.lower().split("x", 1)
        try:
            return (int(parts[0].strip()), int(parts[1].strip()))
        except ValueError:
            return default
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return (int(value[0]), int(value[1]))
        except (TypeError, ValueError):
            return default
    return default


class IcosiaLiveKitConfig(BaseModel):
    """Configuration for receiving ICOSIA avatar media over a LiveKit room.

    ICOSIA publishes the avatar's video and audio directly into a LiveKit room
    configured in ``session.start`` outputs, and ``IcosiaClient`` joins the same
    room as a subscriber to emit ``OutputImageRawFrame`` and
    ``SpeechOutputAudioRawFrame`` into the Pipecat pipeline.

    Provide either:

    - ``url``, ``room_name``, ``api_key``, and ``api_secret`` (``IcosiaClient``
      mints scoped publisher and subscriber JWTs automatically), or
    - ``url``, ``publisher_token``, and optionally ``subscriber_token``.

    Parameters:
        url: LiveKit server URL (``wss://...`` or ``https://...``).
        room_name: LiveKit room name used when minting JWTs from ``api_key`` / ``api_secret``.
        api_key: LiveKit API key for minting room tokens.
        api_secret: LiveKit API secret for minting room tokens.
        publisher_token: Pre-minted LiveKit publisher JWT for ICOSIA to join and publish media.
        subscriber_token: Pre-minted LiveKit subscriber JWT for Pipecat to receive media frames.
        avatar_identity: LiveKit participant identity assigned to the ICOSIA avatar.
        avatar_name: LiveKit participant display name assigned to the ICOSIA avatar.
        subscriber_identity: LiveKit participant identity assigned to the Pipecat subscriber.
        data_channel: Whether ICOSIA should publish subtitles on the ``ico.subtitle`` data topic.
    """

    url: str
    room_name: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    api_secret: str | None = Field(default=None, repr=False)
    publisher_token: str | None = Field(default=None, repr=False)
    subscriber_token: str | None = Field(default=None, repr=False)
    avatar_identity: str = "ico-avatar"
    avatar_name: str = "ICOSIA Avatar"
    subscriber_identity: str = "pipecat-icosia-subscriber"
    data_channel: bool = True


class IcosiaSessionParams(BaseModel):
    """Configuration parameters for an ICOSIA ICO-1 avatar session.

    Parameters:
        avatar_id: Avatar asset ID (``av_...``). When ``None``, the first ready
            avatar on the account is selected automatically.
        quality: Output resolution tier (``"720p"`` or ``"1080p"``).
        profile: Streaming profile. ``"interactive_stream"`` minimizes first-frame
            and command latency for conversational agents.
        idle_mode: Avatar behavior between turns (``"silent_listen"`` or ``"script_loop"``).
        aspect_ratio: Optional output aspect ratio (``"9:16"``, ``"16:9"``, ``"1:1"``,
            ``"3:4"``, or ``"4:3"``).
        scene_prompt: Optional natural-language scene description for ``session.start``.
        wait_s: Seconds for ``POST /v1/sessions`` to wait for an immediate render slot.
        idle_timeout_s: Optional idle timeout in seconds before the session auto-pauses.
        max_duration_s: Optional maximum session duration in seconds.
        livekit_config: Optional BYO LiveKit room configuration for receiving avatar
            video and audio frames in the Pipecat pipeline.
        extra_outputs: Optional additional output destinations (such as RTMP pushes)
            passed in ``session.start``.
    """

    avatar_id: str | None = None
    quality: SessionQuality = "720p"
    profile: SessionProfile = "interactive_stream"
    idle_mode: IdleMode = "silent_listen"
    aspect_ratio: AspectRatio | None = None
    scene_prompt: str | None = None
    wait_s: int = 2
    idle_timeout_s: int | None = None
    max_duration_s: int | None = None
    livekit_config: IcosiaLiveKitConfig | None = None
    extra_outputs: list[dict[str, Any]] | None = None


class IcosiaSession(BaseModel):
    """Session resource returned by the ICOSIA ``/v1/sessions`` REST API.

    Parameters:
        id: Unique session identifier.
        state: Current session lifecycle state (``queued``, ``starting``, ``live``,
            ``paused``, ``ended``).
        quality: Effective video quality tier.
        avatar: Active avatar ID if already started.
        stream_token: Short-lived browser/player stream token (redacted from repr).
        play_url: Signed HTTP-FLV playback URL when on air.
        play_url_low: Signed 720p HTTP-FLV playback URL when on air.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    state: str = ""
    quality: str = "720p"
    max_quality: str | None = None
    avatar: str | None = None
    stream_token: str | None = Field(default=None, repr=False)
    play_url: str | None = Field(default=None, repr=False)
    play_url_low: str | None = Field(default=None, repr=False)


class IcosiaSessionReadyInfo(BaseModel):
    """Metadata returned in the ``session.ready`` control WebSocket event.

    Parameters:
        avatar: Active avatar ID.
        resolution: Internal render resolution ``(width, height)``.
        output: Output stream resolution ``(width, height)``.
        fps: Output video frame rate.
        cut_insert: Whether ``when="now"`` mid-queue cut-in is supported.
    """

    avatar: str = ""
    resolution: tuple[int, int] = (720, 1280)
    output: tuple[int, int] = (720, 1280)
    fps: int = 25
    cut_insert: bool = True

    @classmethod
    def from_event(cls, event: dict[str, Any]) -> "IcosiaSessionReadyInfo":
        """Build an ``IcosiaSessionReadyInfo`` from a raw ``session.ready`` event dict."""
        resolution = _parse_dimensions(event.get("resolution"), default=(720, 1280))
        output = _parse_dimensions(event.get("output"), default=resolution)
        return cls(
            avatar=str(event.get("avatar", "")),
            resolution=resolution,
            output=output,
            fps=int(event.get("fps", 25)),
            cut_insert=bool(event.get("cut_insert", True)),
        )


class IcosiaApiError(Exception):
    """Raised when an ICOSIA REST API request fails."""

    def __init__(
        self,
        *,
        status: int,
        code: str,
        message: str,
        request_id: str = "",
        error_type: str | None = None,
    ) -> None:
        """Initialize an ICOSIA API error.

        Args:
            status: HTTP status code.
            code: Machine-readable ICOSIA error code.
            message: Human-readable error message.
            request_id: Optional request ID from the ICOSIA response.
            error_type: Optional ICOSIA error type category.
        """
        super().__init__(message)
        self.status = status
        self.code = code
        self.request_id = request_id
        self.error_type = error_type


class IcosiaApi:
    """Async REST client for the ICOSIA ICO-1 API."""

    def __init__(
        self,
        api_key: str,
        session: aiohttp.ClientSession,
        *,
        base_url: str = DEFAULT_BASE_URL,
        max_retries: int = 2,
    ) -> None:
        """Initialize the ICOSIA REST API client.

        Args:
            api_key: ICOSIA API key (``ik_live_...`` or ``ik_test_...``).
            session: Shared ``aiohttp.ClientSession`` for HTTP requests.
            base_url: Base URL for the ICOSIA API.
            max_retries: Maximum retry attempts on transient HTTP 429/502/503 responses.
        """
        key = api_key.strip()
        if not key:
            raise ValueError(
                "Missing ICOSIA API key. Create one at https://console.icosia.ai/platform/keys."
            )
        self._api_key = key
        self._session = session
        self._base_url = base_url.strip().rstrip("/")
        self._max_retries = max_retries

    @property
    def base_url(self) -> str:
        """Return the normalized ICOSIA API base URL."""
        return self._base_url

    def auth_headers(self) -> dict[str, str]:
        """Return HTTP authorization headers for ICOSIA REST and WebSocket requests."""
        return {"Authorization": f"Bearer {self._api_key}"}

    def ws_url_for_session(self, session_id: str) -> str:
        """Return the ``icosia.v1`` control WebSocket URL for a session."""
        ws_base = self._base_url
        if ws_base.startswith("https://"):
            ws_base = "wss://" + ws_base[len("https://") :]
        elif ws_base.startswith("http://"):
            ws_base = "ws://" + ws_base[len("http://") :]
        return f"{ws_base}/v1/sessions/{quote(session_id, safe='')}/control"

    async def _request(
        self,
        method: str,
        endpoint: str,
        *,
        json_body: dict[str, Any] | None = None,
        idempotent: bool = False,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Send an authenticated JSON request to the ICOSIA REST API."""
        url = f"{self._base_url}{endpoint}"
        idem_key = idempotency_key or (str(uuid.uuid4()) if idempotent else None)

        for attempt in range(self._max_retries + 1):
            headers: dict[str, str] = {
                **self.auth_headers(),
                "Accept": "application/json",
            }
            if idem_key is not None:
                headers["Idempotency-Key"] = idem_key

            logger.debug(f"ICOSIA API request: {method} {endpoint}")
            async with self._session.request(method, url, json=json_body, headers=headers) as resp:
                text = await resp.text()
                parsed: dict[str, Any] = {}
                if text:
                    try:
                        raw = await resp.json(content_type=None)
                        parsed = raw if isinstance(raw, dict) else {"data": raw}
                    except Exception:
                        parsed = {}

                if 200 <= resp.status < 300:
                    return parsed

                retryable = resp.status in (429, 502, 503) and attempt < self._max_retries
                if retryable:
                    retry_after = resp.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else 0.4 * (2**attempt)
                    )
                    await asyncio.sleep(delay)
                    continue

                err_raw = parsed.get("error")
                err_obj: dict[str, Any] = err_raw if isinstance(err_raw, dict) else {}
                code = str(err_obj.get("code") or parsed.get("code") or f"http_{resp.status}")
                message = str(
                    err_obj.get("message")
                    or parsed.get("message")
                    or f"ICOSIA API {method} {endpoint} failed with HTTP {resp.status}"
                )
                request_id = str(
                    err_obj.get("request_id") or resp.headers.get("x-request-id") or ""
                )
                error_type = err_obj.get("type")
                raise IcosiaApiError(
                    status=resp.status,
                    code=code,
                    message=message,
                    request_id=request_id,
                    error_type=str(error_type) if error_type is not None else None,
                )

        raise IcosiaApiError(
            status=503,
            code="retries_exhausted",
            message=f"ICOSIA API {method} {endpoint} failed after {self._max_retries + 1} attempts",
        )

    async def list_avatars(self) -> list[dict[str, Any]]:
        """List avatars available on the ICOSIA account."""
        res = await self._request("GET", "/v1/avatars")
        avatars = res.get("avatars")
        return avatars if isinstance(avatars, list) else []

    async def create_session(
        self,
        *,
        quality: SessionQuality = "720p",
        wait_s: int = 2,
        idle_timeout_s: int | None = None,
        max_duration_s: int | None = None,
    ) -> IcosiaSession:
        """Create a new ICOSIA live session via ``POST /v1/sessions``."""
        body: dict[str, Any] = {"quality": quality, "wait_s": wait_s}
        if idle_timeout_s is not None:
            body["idle_timeout_s"] = idle_timeout_s
        if max_duration_s is not None:
            body["max_duration_s"] = max_duration_s
        data = await self._request("POST", "/v1/sessions", json_body=body, idempotent=True)
        return IcosiaSession.model_validate(data)

    async def get_session(self, session_id: str) -> IcosiaSession:
        """Fetch the current state of an ICOSIA session via ``GET /v1/sessions/{id}``."""
        data = await self._request("GET", f"/v1/sessions/{quote(session_id, safe='')}")
        return IcosiaSession.model_validate(data)

    async def wait_for_session_slot(
        self,
        session_id: str,
        *,
        timeout_s: float = 60.0,
        poll_interval_s: float = 1.0,
    ) -> IcosiaSession:
        """Poll ``GET /v1/sessions/{id}`` until the session leaves the ``queued`` state."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while True:
            info = await self.get_session(session_id)
            if info.state != "queued":
                return info
            if loop.time() >= deadline:
                raise IcosiaApiError(
                    status=504,
                    code="queue_timeout",
                    message=f"ICOSIA session {session_id} remained queued after {timeout_s:.1f}s",
                )
            await asyncio.sleep(poll_interval_s)

    async def keepalive_session(self, session_id: str) -> dict[str, Any]:
        """Extend the idle timeout of an active session via ``POST /v1/sessions/{id}/keepalive``."""
        return await self._request(
            "POST",
            f"/v1/sessions/{quote(session_id, safe='')}/keepalive",
            json_body={},
        )

    async def end_session(self, session_id: str) -> dict[str, Any]:
        """End an ICOSIA session and stop per-second billing via ``DELETE /v1/sessions/{id}``."""
        return await self._request("DELETE", f"/v1/sessions/{quote(session_id, safe='')}")
