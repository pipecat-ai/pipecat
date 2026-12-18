#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The two ends of the eval wire.

:class:`EvalSerializer` runs in the bot, as the serializer of its
:class:`~pipecat.evals.transport.EvalTransport`; :class:`EvalClientSerializer`
runs in the harness, in :class:`~pipecat.evals.client_transport.EvalClientTransport`.
Both speak RTVI. The eval adds messages of its own on top: ``eval-connect``,
``eval-configure``, ``eval-context``, ``eval-cancel``, and ``eval-image`` from
the harness, and ``eval-bot-audio`` and ``eval-bot-image`` from the bot when the
harness asks for them.
"""

import asyncio
import base64
import io
import json
from typing import Any

from loguru import logger
from PIL import Image
from pydantic import BaseModel

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.frames.frames import (
    CancelWorkerFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    LLMMessagesUpdateFrame,
    OutputAudioRawFrame,
    OutputImageRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    UserImageRawFrame,
    UserImageRequestFrame,
)
from pipecat.processors.frameworks.rtvi.frames import RTVIConfigureObserverFrame
from pipecat.processors.frameworks.rtvi.observer import RTVIFunctionCallReportLevel
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.serializers.rtvi_client import RTVIClientSerializer
from pipecat.utils.deprecation import deprecated

# A ``client-message`` with this ``t`` is the first message the harness sends on
# every connection, carrying the connection's flags (``EvalConnectionFlags``).
# On a WebSocket the bot accepted itself, as on Pipecat Cloud, it is how
# ``create_transport`` recognizes an eval and how the flags reach the bot, since
# only the session body survives the hops in between. The serializer consumes it.
EVAL_CONNECT_MESSAGE_TYPE = "eval-connect"

# A ``client-message`` with this ``t`` is intercepted by the serializer and
# turned into an ``LLMMessagesUpdateFrame`` instead of being forwarded to the
# RTVIProcessor. Keeps per-eval context seeding out of the bot.
EVAL_CONTEXT_MESSAGE_TYPE = "eval-context"

# A ``client-message`` with this ``t`` is intercepted and turned into an
# ``RTVIConfigureObserverFrame``. This is the trust boundary for raising the
# function-call report level: only the eval transport understands it, so a
# production RTVI serializer can't be elevated by a remote client.
EVAL_CONFIGURE_MESSAGE_TYPE = "eval-configure"

# A ``client-message`` with this ``t`` is intercepted and turned into a
# ``CancelWorkerFrame``, so the harness can end a scenario by gracefully tearing down the
# bot's pipeline (closing its service connections) instead of the orchestrator
# having to kill the process.
EVAL_CANCEL_MESSAGE_TYPE = "eval-cancel"

# A ``client-message`` with this ``t`` carries a scenario's ``bot_data:`` and
# name, sent right after the handshake. The serializer passes it through like any
# message of the bot's own, so it reaches the bot's RTVI ``on_client_message``
# handler; what the data means is up to the bot.
EVAL_SCENARIO_MESSAGE_TYPE = "eval-scenario"

# A ``client-message`` with this ``t`` registers an image (base64-encoded
# PNG/JPEG/... bytes plus its MIME ``format``) on the serializer. The eval input
# transport hands it back as a ``UserImageRawFrame`` when the bot asks for a user
# image (``UserImageRequestFrame``), so a function-calling-video bot can be driven
# without a real camera. The harness sends the image encoded over the wire; the
# eval input transport decodes it and pushes a raw ``UserImageRawFrame`` (matching
# a real camera transport).
EVAL_IMAGE_MESSAGE_TYPE = "eval-image"

# Outbound message carrying a chunk of the bot's synthesized audio (base64), used
# only when a scenario asserts on ``tts_response``. Emitted under the RTVI label
# so the harness reader sees it; the harness transcribes the audio locally.
EVAL_BOT_AUDIO_TYPE = "eval-bot-audio"

# Outbound message describing an image the bot output (its size and color
# format, not its pixels), used only when a scenario asserts on ``image``.
EVAL_BOT_IMAGE_TYPE = "eval-bot-image"

# Rate the harness resamples the bot's audio to before its pipeline VAD/STT see
# it. 16 kHz is what Silero and the local STT models (Whisper/Moonshine) expect;
# the harness configures its input transport at this rate to match.
EVAL_STT_SAMPLE_RATE = 16000


class EvalConnectionFlags(BaseModel):
    """What one eval connection asks of the bot, sent in the ``eval-connect`` message.

    Parameters:
        skip_tts: Silence the bot's speech for the connection (text mode).
        capture_bot_audio: Forward the bot's synthesized audio to the harness.
        capture_bot_images: Report the images the bot outputs to the harness.
    """

    skip_tts: bool = False
    capture_bot_audio: bool = False
    capture_bot_images: bool = False


def eval_connect_message(flags: EvalConnectionFlags) -> str:
    """The ``eval-connect`` message carrying ``flags``, as JSON text."""
    message = RTVI.Message(
        type="client-message",
        id=EVAL_CONNECT_MESSAGE_TYPE,
        data={"t": EVAL_CONNECT_MESSAGE_TYPE, "d": flags.model_dump()},
    )
    return message.model_dump_json()


def parse_eval_connect(message: Any) -> EvalConnectionFlags | None:
    """The flags of an ``eval-connect`` message, or ``None`` for any other message.

    Args:
        message: A decoded JSON message.
    """
    if not isinstance(message, dict) or message.get("label") != RTVI.MESSAGE_LABEL:
        return None
    if message.get("type") != "client-message":
        return None
    data = message.get("data")
    if not isinstance(data, dict) or data.get("t") != EVAL_CONNECT_MESSAGE_TYPE:
        return None
    payload = data.get("d")
    return EvalConnectionFlags.model_validate(payload if isinstance(payload, dict) else {})


class EvalSerializer(FrameSerializer):
    """Bridges RTVI messages and frames on the bot's side of an eval.

    The serializer of :class:`~pipecat.evals.transport.EvalTransport`;
    :class:`EvalClientSerializer` is the harness's end. The bot pipeline needs
    an ``RTVIProcessor`` and an ``RTVIObserver``.
    """

    def __init__(self, **kwargs):
        """Initialize the serializer.

        Args:
            **kwargs: Additional arguments passed to ``FrameSerializer``.
        """
        # Do not ignore RTVI messages: the whole point is to put them on the
        # wire so the harness can observe semantic events.
        super().__init__(params=FrameSerializer.InputParams(ignore_rtvi_messages=False), **kwargs)
        # Off by default; the eval transport flips this on per connection (from
        # its capture_bot_audio flag) only for tts_response scenarios, so we
        # don't ship the bot's audio over the wire unless something asserts on it.
        self._capture_audio = False
        # Off by default like the audio; the eval transport flips it on per
        # connection (from its capture_bot_images flag) for scenarios
        # that assert on ``image``, so a bot animating its video output doesn't
        # flood the harness.
        self._capture_images = False
        # The most recent image the harness registered (still-encoded bytes, MIME
        # type), served back on a UserImageRequestFrame. See EVAL_IMAGE_MESSAGE_TYPE.
        self._user_image: tuple[bytes, str] | None = None

    def set_capture_audio(self, capture: bool) -> None:
        """Enable/disable forwarding the bot's synthesized audio to the harness."""
        self._capture_audio = capture

    def set_capture_images(self, capture: bool) -> None:
        """Enable/disable reporting the images the bot outputs to the harness."""
        self._capture_images = capture

    def get_user_image(self) -> tuple[bytes, str] | None:
        """The image registered for the current turn as ``(bytes, mime)``, or None."""
        return self._user_image

    async def user_image_frame(self, request: UserImageRequestFrame) -> UserImageRawFrame | None:
        """The registered image as the frame answering ``request``, or ``None`` if none is registered.

        The harness sends the image encoded, but a real camera transport pushes
        raw frames, so it is decoded to raw RGB. The LLM context re-encodes raw
        frames to JPEG anyway, and consumers that decode directly (e.g. a local
        vision model doing ``Image.frombytes``) need the raw pixels and real size.
        """
        if self._user_image is None:
            return None
        data, _fmt = self._user_image
        decoded = await asyncio.to_thread(lambda: Image.open(io.BytesIO(data)).convert("RGB"))
        return UserImageRawFrame(
            image=decoded.tobytes(),
            size=decoded.size,
            format="RGB",
            user_id=request.user_id,
            text=request.text,
            append_to_context=request.append_to_context,
            request=request,
        )

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        """Serialize an outbound frame for the harness; only RTVI server messages go out.

        Args:
            frame: The frame to serialize.

        Returns:
            JSON text for an RTVI server message, or an empty list to drop the frame.
        """
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            message = frame.message
            if isinstance(message, dict) and message.get("label") == RTVI.MESSAGE_LABEL:
                return [json.dumps(message)]
        elif self._capture_audio and isinstance(frame, OutputAudioRawFrame):
            return [
                json.dumps(
                    {
                        "label": RTVI.MESSAGE_LABEL,
                        "type": EVAL_BOT_AUDIO_TYPE,
                        "data": {
                            "audio": base64.b64encode(frame.audio).decode("ascii"),
                            "sampleRate": frame.sample_rate,
                        },
                    }
                )
            ]
        elif self._capture_images and isinstance(frame, OutputImageRawFrame):
            width, height = frame.size
            return [
                json.dumps(
                    {
                        "label": RTVI.MESSAGE_LABEL,
                        "type": EVAL_BOT_IMAGE_TYPE,
                        "data": {"width": width, "height": height, "format": frame.format},
                    }
                )
            ]
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        """Deserialize an inbound JSON RTVI message into a frame.

        Args:
            data: JSON text (or bytes) sent by the harness.

        Returns:
            An ``LLMMessagesUpdateFrame`` for the eval-context control message, an
            ``InputTransportMessageFrame`` wrapping any other RTVI message, or
            an empty list if the payload is not a valid RTVI message.
        """
        try:
            message = json.loads(data)
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning(f"EvalSerializer: dropping non-JSON message: {e}")
            return []

        if not isinstance(message, dict) or message.get("label") != RTVI.MESSAGE_LABEL:
            logger.warning(f"EvalSerializer: ignoring non-RTVI message: {message!r}")
            return []

        # The transport already applied the connection's flags: from this
        # message when it was built, or from the URL when it is the server.
        if parse_eval_connect(message) is not None:
            return []

        context = self._maybe_context_frame(message)
        if context is not None:
            return [context]

        configure = self._maybe_configure_frame(message)
        if configure is not None:
            return [configure]

        cancel = self._maybe_cancel_frame(message)
        if cancel is not None:
            return [cancel]

        if self._maybe_store_image(message):
            return []

        return [InputTransportMessageFrame(message=message)]

    def _maybe_context_frame(self, message: dict) -> Frame | None:
        """Return an ``LLMMessagesUpdateFrame`` for the eval-context message, else None."""
        if message.get("type") != "client-message":
            return None
        data: Any = message.get("data") or {}
        if not isinstance(data, dict) or data.get("t") != EVAL_CONTEXT_MESSAGE_TYPE:
            return None
        payload = data.get("d") or {}
        messages = payload.get("messages", []) if isinstance(payload, dict) else []
        # run_llm=False: seed the context, don't trigger a response.
        return LLMMessagesUpdateFrame(messages=list(messages), run_llm=False)

    def _maybe_cancel_frame(self, message: dict) -> Frame | None:
        """The frame for an eval-cancel message, else None: it cancels the whole pipeline so the bot exits on its own."""
        if message.get("type") != "client-message":
            return None
        data: Any = message.get("data") or {}
        if not isinstance(data, dict) or data.get("t") != EVAL_CANCEL_MESSAGE_TYPE:
            return None
        return CancelWorkerFrame()

    def _maybe_store_image(self, message: dict) -> bool:
        """Keep the image from an eval-image message for the input transport to serve; True when consumed."""
        if message.get("type") != "client-message":
            return False
        data: Any = message.get("data") or {}
        if not isinstance(data, dict) or data.get("t") != EVAL_IMAGE_MESSAGE_TYPE:
            return False
        payload = data.get("d") or {}
        encoded = payload.get("image") if isinstance(payload, dict) else None
        if encoded:
            fmt = str(payload.get("format") or "image/jpeg")
            self._user_image = (base64.b64decode(encoded), fmt)
        return True

    def _maybe_configure_frame(self, message: dict) -> Frame | None:
        """Return an ``RTVIConfigureObserverFrame`` for the eval-configure message, else None."""
        if message.get("type") != "client-message":
            return None
        data: Any = message.get("data") or {}
        if not isinstance(data, dict) or data.get("t") != EVAL_CONFIGURE_MESSAGE_TYPE:
            return None
        payload = data.get("d") or {}
        if not isinstance(payload, dict):
            payload = {}
        levels = payload.get("function_call_report_level")
        report_level = None
        if isinstance(levels, dict):
            # Values arrive as strings ("none"/"name"/"full"); coerce to the enum.
            report_level = {k: RTVIFunctionCallReportLevel(v) for k, v in levels.items()}
        vad = payload.get("vad_user_speaking")
        vad_user_speaking_enabled = bool(vad) if vad is not None else None
        markers = payload.get("llm_markers")
        bot_llm_marker_enabled = bool(markers) if markers is not None else None
        return RTVIConfigureObserverFrame(
            function_call_report_level=report_level,
            vad_user_speaking_enabled=vad_user_speaking_enabled,
            bot_llm_marker_enabled=bot_llm_marker_enabled,
        )


@deprecated(
    "`RTVIEvalSerializer` is deprecated since 1.9.0 and will be removed in 2.0.0. "
    "Use `EvalSerializer` instead."
)
class RTVIEvalSerializer(EvalSerializer):
    """Deprecated alias for :class:`EvalSerializer`.

    .. deprecated:: 1.9.0
        Use :class:`EvalSerializer` instead. Will be removed in 2.0.0.
    """


class EvalClientSerializer(RTVIClientSerializer):
    """The harness's serializer: RTVI client messages, plus the bot's audio.

    ``eval-bot-audio`` becomes an ``InputAudioRawFrame`` so the harness's STT
    can transcribe what the bot actually said. Every other message from the
    bot stays a raw message, as ``RTVIClientSerializer`` keeps it, and the
    event stream maps the ones a scenario reads to its events. Its reports
    about the harness (its VAD, speaking and transcription of the harness's
    speech) can't be mistaken for what the harness computes from the bot's
    audio that way, and its reports about itself for the harness's own output.
    """

    def __init__(self, **kwargs):
        """Initialize the serializer.

        Args:
            **kwargs: Additional arguments passed to ``RTVIClientSerializer``.
        """
        super().__init__(**kwargs)
        # Lazily created on the first bot-audio chunk; resamples the bot's audio to
        # EVAL_STT_SAMPLE_RATE for the pipeline's VAD/STT.
        self._resampler = None

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        """Deserialize an RTVI server message: the bot's audio as audio, any other raw.

        Args:
            data: JSON text (or bytes) sent by the bot.

        Returns:
            An ``InputAudioRawFrame`` for the bot's audio, the bot's message as an
            ``InputTransportMessageFrame`` otherwise, or an empty list if it is
            not an RTVI message.
        """
        try:
            message = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            return await super().deserialize(data)

        if (
            isinstance(message, dict)
            and message.get("label") == RTVI.MESSAGE_LABEL
            and message.get("type") == EVAL_BOT_AUDIO_TYPE
        ):
            payload = message.get("data") or {}
            audio = base64.b64decode(payload.get("audio", ""))
            sample_rate = int(payload.get("sampleRate", 0))
            if sample_rate and sample_rate != EVAL_STT_SAMPLE_RATE and audio:
                audio = await self._resample(audio, sample_rate)
                sample_rate = EVAL_STT_SAMPLE_RATE
            return [InputAudioRawFrame(audio=audio, sample_rate=sample_rate, num_channels=1)]

        return await super().deserialize(data)

    async def _resample(self, audio: bytes, in_rate: int) -> bytes:
        """Resample the bot's audio to the STT rate, with a stream resampler so chunk boundaries do not garble it."""
        if self._resampler is None:
            from pipecat.audio.utils import create_stream_resampler

            self._resampler = create_stream_resampler()
        return await self._resampler.resample(audio, in_rate, EVAL_STT_SAMPLE_RATE)
