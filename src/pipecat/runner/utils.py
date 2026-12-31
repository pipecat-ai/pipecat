#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Transport utility functions and FastAPI route setup helpers.

This module provides common functionality for setting up transport-specific
FastAPI routes and handling WebRTC/WebSocket connections. It includes SDP
manipulation utilities for WebRTC compatibility and transport detection helpers.

Key features:

- WebRTC route setup with connection management
- WebSocket route setup for telephony providers
- SDP munging for ESP32 and other WebRTC compatibility
- Transport client ID detection across different transport types
- Video capture utilities for Daily transports

The utilities are designed to be transport-agnostic where possible, with
specific handlers for each transport type's unique requirements.

Example::

    from pipecat.runner.utils import parse_telephony_websocket

    async def telephony_websocket_handler(websocket: WebSocket):
        transport_type, call_data = await parse_telephony_websocket(websocket)
"""

import json
import os
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from pipecat.runner.types import (
    AmazonConnectCallData,
    CallData,
    DailyRunnerArguments,
    EvalRunnerArguments,
    ExotelCallData,
    LiveKitRunnerArguments,
    MOQRunnerArguments,
    SIPRunnerArguments,
    SmallWebRTCRunnerArguments,
    TelnyxCallData,
    VonageRunnerArguments,
    WebSocketRunnerArguments,
)
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.utils.deprecation import deprecated

if TYPE_CHECKING:
    # Imported for type-checking only so the typed guard functions (e.g.
    # _is_daily) can narrow to the concrete transport types
    from typing import TypeGuard

    from fastapi import WebSocket

    from pipecat.transports.daily.transport import DailyTransport
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
    from pipecat.transports.vonage.video_connector import VonageVideoConnectorTransport


def _detect_transport_type_from_message(message_data: dict) -> str:
    """Attempt to auto-detect transport type from WebSocket message structure."""
    logger.trace("=== Auto-Detection Analysis ===")

    # Twilio detection
    if (
        message_data.get("event") == "start"
        and "start" in message_data
        and "streamSid" in message_data.get("start", {})
        and "callSid" in message_data.get("start", {})
    ):
        logger.trace("Auto-detected: TWILIO")
        return "twilio"

    # Telnyx detection
    if (
        "stream_id" in message_data
        and "start" in message_data
        and "call_control_id" in message_data.get("start", {})
    ):
        logger.trace("Auto-detected: TELNYX")
        return "telnyx"

    # Plivo detection
    if (
        "start" in message_data
        and "streamId" in message_data.get("start", {})
        and "callId" in message_data.get("start", {})
    ):
        logger.trace("Auto-detected: PLIVO")
        return "plivo"

    # Exotel detection
    if (
        message_data.get("event") == "start"
        and "start" in message_data
        and "stream_sid" in message_data.get("start", {})
        and "call_sid" in message_data.get("start", {})
        and "account_sid" in message_data.get("start", {})
    ):
        logger.trace("Auto-detected: EXOTEL")
        return "exotel"

    # Amazon Connect detection (a JSON-RPC INIT_SESSION request)
    from pipecat.serializers.amazon_connect import is_init_session

    if is_init_session(message_data):
        logger.trace("Auto-detected: AMAZON_CONNECT")
        return "amazon_connect"

    logger.trace("Auto-detection failed - unknown format")
    return "unknown"


def _parse_eval_connect(message: dict):
    """The eval flags of an ``eval-connect`` message, or ``None`` for any other message."""
    # A cheap check first, so non-eval connections don't import the evals package.
    if not isinstance(message, dict) or message.get("type") != "client-message":
        return None
    from pipecat.evals.serializer import parse_eval_connect

    return parse_eval_connect(message)


async def parse_telephony_websocket(websocket: "WebSocket"):
    """Parse telephony WebSocket messages and return transport type and call data.

    Args:
        websocket: FastAPI WebSocket connection from telephony provider.

    Returns:
        tuple: (transport_type: str, call_data: CallData)

        ``call_data`` is a :class:`~pipecat.runner.types.CallData` model with typed
        attribute access (``call_data.to_number``) that is also dict-compatible
        (``call_data["call_id"]``, ``call_data.get("body", {})``). Fields populated
        per provider:

        - Twilio::

            {
                "stream_id": str,
                "call_id": str,
                "body": dict
            }

        - Telnyx::

            {
                "stream_id": str,
                "call_id": str,  # normalized from Telnyx's call_control_id
                "outbound_encoding": str,
                "from": str,
                "to": str,
            }

        - Plivo::

            {
                "stream_id": str,
                "call_id": str,
            }

        - Exotel::

            {
                "stream_id": str,
                "call_id": str,
                "account_sid": str,
                "from": str,
                "to": str,
            }

        - Amazon Connect (the ``INIT_SESSION`` request, sent first; no second message is
          read)::

            {
                "stream_id": str,  # the A2A session ID
                "call_id": str,  # the contact ARN
                "context_id": str,
                "instance_arn": str,
                "contact_arn": str,
                "is_audio": bool,  # voice (audio streaming) rather than chat
                "supported_finish_types": list[str],
                "history": list[dict],
                "contact_context": dict | None,
            }

        - Eval (the harness's ``eval-connect`` message, sent first)::

            {
                "body": dict  # the connection's eval flags
            }

        An eval is recognized from the first message alone; no second message
        is read, so the harness's next message reaches the eval transport.

    Raises:
        ValueError: If WebSocket closes before sending any messages.

    Example usage::

        transport_type, call_data = await parse_telephony_websocket(websocket)
        caller = call_data.from_number  # typed attribute access
        user_id = call_data.body.get("user_id")  # custom params still a dict
        # dict-style access also works: call_data["call_id"]

    The parsed result is cached on the websocket, so this is idempotent: the
    underlying ``websocket.iter_text()`` stream is single-use, but calling this
    function again (e.g. once inside ``create_transport`` and once in bot code)
    returns the same ``(transport_type, call_data)`` without re-consuming it.
    """
    # Return the cached parse if this websocket has already been parsed — the
    # message stream below can only be consumed once. The cache is always a
    # (transport_type, call_data) tuple; isinstance keeps this robust against
    # mock/auto-attr websockets in tests.
    cached = getattr(websocket, "_pipecat_parsed_telephony", None)
    if isinstance(cached, tuple):
        return cached

    # Read first two messages
    message_stream = websocket.iter_text()
    first_message = {}
    second_message = {}

    try:
        # First message - required
        first_message_raw = await message_stream.__anext__()
        logger.trace(f"First message: {first_message_raw}")
        first_message = json.loads(first_message_raw) if first_message_raw else {}
    except json.JSONDecodeError:
        pass
    except StopAsyncIteration:
        raise ValueError("WebSocket closed before receiving telephony handshake messages")

    eval_flags = _parse_eval_connect(first_message)
    if eval_flags is not None:
        logger.debug("Detected transport: eval (from first message)")
        result = ("eval", CallData(body=eval_flags.model_dump()))
        setattr(websocket, "_pipecat_parsed_telephony", result)  # noqa: B010
        return result

    if _detect_transport_type_from_message(first_message) == "amazon_connect":
        # INIT_SESSION is recognized from the first message alone. The next message
        # (CHANNEL_STATE) is left for the transport's serializer.
        if getattr(websocket.state, "pipecat_generic_telephony", False) is True:
            raise ValueError(
                "Amazon Connect sessions must connect with the Connect bearer token, "
                "which this socket was not admitted with"
            )
        init = first_message["params"]["message"]["parts"][0]["data"]["initSession"]
        logger.debug("Detected transport: amazon_connect (from first message)")
        result = (
            "amazon_connect",
            AmazonConnectCallData(
                stream_id=first_message["params"]["message"].get("contextId"),
                call_id=init.get("contactArn"),
                context_id=first_message["params"]["message"].get("contextId"),
                instance_arn=init.get("instanceArn"),
                contact_arn=init.get("contactArn"),
                is_audio=bool(
                    init.get("audioInputConfiguration") or init.get("audioOutputConfiguration")
                ),
                interaction_mode=init.get("interactionMode", "HANDOFF"),
                supported_finish_types=init.get("supportedFinishTypes", []),
                history=init.get("history", []),
                contact_context=init.get("contactContext"),
                init_message=first_message_raw,
            ),
        )
        setattr(websocket, "_pipecat_parsed_telephony", result)  # noqa: B010
        return result

    try:
        # Second message - optional, some providers may only send one
        second_message_raw = await message_stream.__anext__()
        logger.trace(f"Second message: {second_message_raw}")
        second_message = json.loads(second_message_raw) if second_message_raw else {}
    except json.JSONDecodeError:
        pass
    except StopAsyncIteration:
        logger.warning("Only received one WebSocket message, expected two")

    try:
        # Try auto-detection on both messages
        detected_type_first = _detect_transport_type_from_message(first_message)
        detected_type_second = _detect_transport_type_from_message(second_message)

        # Use the successful detection
        if detected_type_first != "unknown":
            transport_type = detected_type_first
            call_data_raw = first_message
            logger.debug(f"Detected transport: {transport_type} (from first message)")
        elif detected_type_second != "unknown":
            transport_type = detected_type_second
            call_data_raw = second_message
            logger.debug(f"Detected transport: {transport_type} (from second message)")
        else:
            transport_type = "unknown"
            call_data_raw = second_message
            logger.warning("Could not auto-detect transport type")

        # Extract provider-specific data
        if transport_type == "twilio":
            start_data = call_data_raw.get("start", {})
            body_data = start_data.get("customParameters", {})
            call_data = {
                "stream_id": start_data.get("streamSid"),
                "call_id": start_data.get("callSid"),
                # All custom parameters
                "body": body_data,
                # Promote common custom params so the typed API is uniform across
                # providers (Twilio carries from/to as TwiML stream parameters).
                "from": body_data.get("from_number"),
                "to": body_data.get("to_number"),
            }

        elif transport_type == "telnyx":
            call_data = {
                "stream_id": call_data_raw.get("stream_id"),
                # Telnyx's call identifier is its call_control_id; normalize it onto
                # the common `call_id` field.
                "call_id": call_data_raw.get("start", {}).get("call_control_id"),
                "outbound_encoding": call_data_raw.get("start", {})
                .get("media_format", {})
                .get("encoding"),
                "from": call_data_raw.get("start", {}).get("from", ""),
                "to": call_data_raw.get("start", {}).get("to", ""),
            }

        elif transport_type == "plivo":
            start_data = call_data_raw.get("start", {})
            call_data = {
                "stream_id": start_data.get("streamId"),
                "call_id": start_data.get("callId"),
            }

        elif transport_type == "exotel":
            start_data = call_data_raw.get("start", {})
            call_data = {
                "stream_id": start_data.get("stream_sid"),
                "call_id": start_data.get("call_sid"),
                "account_sid": start_data.get("account_sid"),
                "from": start_data.get("from", ""),
                "to": start_data.get("to", ""),
                "custom_parameters": start_data.get("custom_parameters", ""),
            }

        else:
            call_data = {}

        logger.debug(f"Parsed - Type: {transport_type}, Data: {call_data}")
        # Return a typed, dict-compatible CallData model (attribute access for new
        # code; subscript/.get for existing dict-style code). model_validate maps the
        # wire keys (e.g. "from"/"to") onto the aliased fields. Providers with extra
        # fields get a specific subclass so those fields are typed, not just extras.
        call_data_type = {"telnyx": TelnyxCallData, "exotel": ExotelCallData}.get(
            transport_type, CallData
        )
        result = (transport_type, call_data_type.model_validate(call_data))
        # Cache on the websocket so subsequent calls don't re-consume the stream.
        # Only successful parses are cached; the raising paths stay retryable.
        # setattr (not attribute assignment) since WebSocket has no such declared
        # field; mirrors the getattr-based read above.
        # setattr: the attribute is ours to stash, not part of WebSocket's type.
        setattr(websocket, "_pipecat_parsed_telephony", result)  # noqa: B010
        return result

    except Exception as e:
        logger.error(f"Error parsing telephony WebSocket: {e}")
        raise


def _transport_is(transport: BaseTransport, class_name: str) -> bool:
    """Return whether ``transport`` is an instance of ``class_name``.

    Do this without importing, to avoid triggering import-time errors for
    transports that aren't installed and aren't needed.

    Assumes transport class names are unique, so that matching by name alone
    (e.g. "DailyTransport") is sufficient to identify it.

    Args:
        transport: The transport instance to check.
        class_name: Unqualified name of the transport class to match.

    Returns:
        ``True`` if ``transport`` is an instance of ``class_name``, else ``False``.
    """
    candidates = {type(transport), transport.__class__}
    return any(base.__name__ == class_name for klass in candidates for base in klass.__mro__)


# Typed guards over _transport_is.
# They narrow the transport to its concrete type so call sites can use
# transport-specific methods/properties in a type-checker- and
# auto-complete-friendly way.
def _is_daily(transport: BaseTransport) -> "TypeGuard[DailyTransport]":
    return _transport_is(transport, "DailyTransport")


def _is_smallwebrtc(transport: BaseTransport) -> "TypeGuard[SmallWebRTCTransport]":
    return _transport_is(transport, "SmallWebRTCTransport")


def _is_vonage(transport: BaseTransport) -> "TypeGuard[VonageVideoConnectorTransport]":
    return _transport_is(transport, "VonageVideoConnectorTransport")


@deprecated(
    "`get_transport_client_id` is deprecated since 1.13.0 and will be removed in 2.0.0. "
    "Use `BaseTransport.get_client_id()` instead."
)
def get_transport_client_id(transport: BaseTransport, client: Any) -> str:
    """Get client identifier from transport-specific client object.

    .. deprecated:: 1.13.0
        Use :meth:`~pipecat.transports.base_transport.BaseTransport.get_client_id`
        instead: ``transport.get_client_id(client)``.
        Will be removed in 2.0.0.

    Args:
        transport: The transport instance.
        client: Transport-specific client object.

    Returns:
        Client identifier string, empty if transport not supported.
    """
    return transport.get_client_id(client)


@deprecated(
    "`maybe_capture_participant_camera` is deprecated since 1.13.0 and will be removed in "
    "2.0.0. Use `TransportParams.video_in_sources` or "
    "`BaseTransport.capture_participant_video()` instead."
)
async def maybe_capture_participant_camera(
    transport: BaseTransport, client: Any, framerate: int = 0
):
    """Capture participant camera video if transport supports it.

    .. deprecated:: 1.13.0
        Use :attr:`~pipecat.transports.base_transport.TransportParams.video_in_sources`
        or :meth:`~pipecat.transports.base_transport.BaseTransport.capture_participant_video`
        instead: the first captures the listed sources as each user connects, the
        second captures a source on demand. On Vonage, subscribe to video with
        ``video_in_auto_subscribe`` or
        ``VonageVideoConnectorTransport.subscribe_to_stream()``.
        Will be removed in 2.0.0.

    Args:
        transport: The transport instance.
        client: Transport-specific client object.
        framerate: Video capture framerate. Defaults to 0 (auto).
    """
    if _is_daily(transport):
        await transport.capture_participant_video(
            client["id"], framerate=framerate, video_source="camera", on_request_only=framerate == 0
        )
    elif _is_smallwebrtc(transport):
        await transport.capture_participant_video(client.pc_id, None, "camera")
    elif _is_vonage(transport):
        # Imported in-branch (not at module scope) to avoid a hard Vonage dependency;
        # we only get here when the transport is Vonage, so the extra is installed.
        from pipecat.transports.vonage.video_connector import SubscribeSettings

        await transport.subscribe_to_stream(
            client["streamId"],
            SubscribeSettings(
                subscribe_to_audio=True,
                subscribe_to_video=True,
                preferred_framerate=framerate if framerate != 0 else None,
            ),
        )


@deprecated(
    "`maybe_capture_participant_screen` is deprecated since 1.13.0 and will be removed in "
    "2.0.0. Use `TransportParams.video_in_sources` or "
    "`BaseTransport.capture_participant_video()` instead."
)
async def maybe_capture_participant_screen(
    transport: BaseTransport, client: Any, framerate: int = 0
):
    """Capture participant screen video if transport supports it.

    .. deprecated:: 1.13.0
        Use :attr:`~pipecat.transports.base_transport.TransportParams.video_in_sources`
        or :meth:`~pipecat.transports.base_transport.BaseTransport.capture_participant_video`
        instead: the first captures the listed sources as each user connects, the
        second captures a source on demand.
        Will be removed in 2.0.0.

    Args:
        transport: The transport instance.
        client: Transport-specific client object.
        framerate: Video capture framerate. Defaults to 0 (auto).
    """
    if _is_daily(transport):
        await transport.capture_participant_video(
            client["id"],
            framerate=framerate,
            video_source="screenVideo",
            on_request_only=framerate == 0,
        )
    elif _is_smallwebrtc(transport):
        await transport.capture_participant_video(client.pc_id, None, "screenVideo")


def _smallwebrtc_sdp_cleanup_ice_candidates(text: str, pattern: str) -> str:
    """Clean up ICE candidates in SDP text for SmallWebRTC.

    Args:
        text: SDP text to clean up.
        pattern: Host address whose candidates are kept. It must appear in the
            candidate as a whole field: matched as a regex, the dots in
            ``192.168.1.1`` would match any character, and the address would
            also match ``192.168.1.10``.

    Returns:
        Cleaned SDP text with filtered ICE candidates.
    """
    logger.debug("Removing unsupported ICE candidates from SDP")
    result = []
    lines = text.splitlines()
    for line in lines:
        if re.search("a=candidate", line):
            if pattern in line.split() and not re.search("raddr", line):
                result.append(line)
        else:
            result.append(line)
    return "\r\n".join(result) + "\r\n"


def _smallwebrtc_sdp_cleanup_fingerprints(text: str) -> str:
    """Remove unsupported fingerprint algorithms from SDP text.

    Args:
        text: SDP text to clean up.

    Returns:
        SDP text with sha-384 and sha-512 fingerprints removed.
    """
    logger.debug("Removing unsupported fingerprints from SDP")
    result = []
    lines = text.splitlines()
    for line in lines:
        if not re.search("sha-384", line) and not re.search("sha-512", line):
            result.append(line)
    return "\r\n".join(result) + "\r\n"


def smallwebrtc_sdp_munging(sdp: str, host: str | None) -> str:
    """Apply SDP modifications for SmallWebRTC compatibility.

    Args:
        sdp: Original SDP string.
        host: Host address for ICE candidate filtering.

    Returns:
        Modified SDP string with fingerprint and ICE candidate cleanup.
    """
    sdp = _smallwebrtc_sdp_cleanup_fingerprints(sdp)
    if host:
        sdp = _smallwebrtc_sdp_cleanup_ice_candidates(sdp, host)
    return sdp


def _default_transport_params(transport_key: str) -> Any:
    """Build parameters with audio in and out enabled for a transport.

    Args:
        transport_key: The transport key, as used in a ``transport_params`` dict.

    Returns:
        The transport's parameter class, with audio input and output enabled.
    """
    params_class: type[TransportParams] = TransportParams
    if transport_key == "daily":
        from pipecat.transports.daily.transport import DailyParams

        params_class = DailyParams
    elif transport_key == "livekit":
        from pipecat.transports.livekit.transport import LiveKitParams

        params_class = LiveKitParams
    elif transport_key == "eval":
        from pipecat.evals.transport import EvalTransportParams

        params_class = EvalTransportParams
    elif transport_key == "sip":
        from pipecat.transports.sip.transport import SIPParams

        params_class = SIPParams
    elif transport_key == "vonage":
        from pipecat.transports.vonage.video_connector import (
            VonageVideoConnectorTransportParams,
        )

        params_class = VonageVideoConnectorTransportParams
    elif transport_key == "websocket":
        from pipecat.serializers.protobuf import ProtobufFrameSerializer
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

        # A plain websocket client speaks Pipecat's protobuf frames; telephony
        # transports get their provider's serializer when they're created.
        return FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=ProtobufFrameSerializer(),
        )
    elif transport_key in ("twilio", "telnyx", "plivo", "exotel", "amazon_connect"):
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

        params_class = FastAPIWebsocketParams
    elif transport_key == "moq":
        from pipecat.transports.moq.transport import MOQParams

        params_class = MOQParams
    return params_class(audio_in_enabled=True, audio_out_enabled=True)


# The settings every transport's parameters share, which create_transport() applies
# on top of whichever transport a session uses. video_out_bitrate is deprecated in
# favor of provider-specific settings, so it isn't one of them.
_TRANSPORT_OVERRIDE_FIELDS = frozenset(TransportParams.model_fields) - {"video_out_bitrate"}


def _check_transport_overrides(overrides: dict[str, Any]) -> None:
    """Raise when an override names a field outside the shared transport settings.

    Raises:
        ValueError: If any override isn't a shared ``TransportParams`` field.
    """
    unknown = sorted(set(overrides) - _TRANSPORT_OVERRIDE_FIELDS)
    if unknown:
        raise ValueError(
            f"Unknown transport setting(s) for create_transport(): {', '.join(unknown)}. "
            "It takes TransportParams fields; set transport-specific ones in transport_params."
        )


def _apply_transport_overrides(params: Any, overrides: dict[str, Any] | None) -> Any:
    """Apply ``overrides`` to transport parameters, validated by their own class.

    The parameters are rebuilt rather than assigned to, so the class's
    validators check the result.

    Args:
        params: The transport parameters to start from.
        overrides: Shared ``TransportParams`` fields and their values.

    Returns:
        New parameters of the same class, or ``params`` when there are no overrides.
    """
    if not overrides:
        return params
    values = {name: getattr(params, name) for name in params.model_fields_set}
    values.update(overrides)
    return type(params).model_validate(values)


def _get_transport_params(
    transport_key: str,
    transport_params: dict[str, Callable] | None,
    overrides: dict[str, Any] | None = None,
) -> Any:
    """Get transport parameters from factory function.

    Args:
        transport_key: The transport key to look up
        transport_params: Dict mapping transport names to parameter factory
            functions, or None for audio in and out on every transport.
        overrides: Shared ``TransportParams`` fields applied on top of the
            parameters.

    Returns:
        Transport parameters from the factory function

    Raises:
        ValueError: If transport key is missing from transport_params, or an
            override value is invalid.
    """
    if transport_params is None:
        logger.debug(f"Using default audio transport params for {transport_key}")
        return _apply_transport_overrides(_default_transport_params(transport_key), overrides)
    if transport_key not in transport_params:
        raise ValueError(
            f"Missing transport params for '{transport_key}'. "
            f"Please add '{transport_key}' key to your transport_params dict."
        )

    params = transport_params[transport_key]()
    logger.debug(f"Using transport params for {transport_key}")
    return _apply_transport_overrides(params, overrides)


def _get_eval_transport_params(
    transport_params: dict[str, Callable] | None, overrides: dict[str, Any] | None = None
) -> Any:
    """Get the eval transport's parameters, with its serializer defaulted.

    Defaulting the serializer to ``EvalSerializer`` means a bot only has to opt
    into audio input.

    Raises:
        ValueError: If the ``"eval"`` entry is missing or doesn't build an
            ``EvalTransportParams``.
    """
    from pipecat.evals.serializer import EvalSerializer
    from pipecat.evals.transport import EvalTransportParams

    params = _get_transport_params("eval", transport_params, overrides)
    if not isinstance(params, EvalTransportParams):
        raise ValueError(
            "Eval transport params must be an EvalTransportParams instance. "
            "Set transport_params['eval'] to a lambda returning "
            "EvalTransportParams(audio_in_enabled=True)."
        )
    if params.serializer is None:
        params.serializer = EvalSerializer()
    return params


async def _create_telephony_transport(
    websocket: "WebSocket",
    params: Any,
    transport_type: str,
    call_data: CallData,
) -> BaseTransport:
    """Create a telephony transport with pre-parsed WebSocket data.

    Args:
        websocket: FastAPI WebSocket connection from telephony provider
        params: FastAPIWebsocketParams (required)
        transport_type: Pre-detected provider type ("twilio", "telnyx", "plivo")
        call_data: Pre-parsed :class:`CallData` with provider-specific fields

    Returns:
        Configured FastAPIWebsocketTransport ready for telephony use.
    """
    from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport

    # Always set add_wav_header to False for telephony
    params.add_wav_header = False

    logger.info(f"Using pre-detected telephony provider: {transport_type}")

    # Build serializers from the raw wire values via subscript access (the detected
    # provider guarantees these identifier fields are present). Bots use the typed
    # attribute API instead — call_data.from_number, call_data.call_id, etc.
    if transport_type == "twilio":
        from pipecat.serializers.twilio import TwilioFrameSerializer

        params.serializer = TwilioFrameSerializer(
            stream_sid=call_data["stream_id"],
            call_sid=call_data["call_id"],
            account_sid=os.getenv("TWILIO_ACCOUNT_SID", ""),
            auth_token=os.getenv("TWILIO_AUTH_TOKEN", ""),
            api_key_sid=os.getenv("TWILIO_API_KEY") or None,
            api_key_secret=os.getenv("TWILIO_API_SECRET") or None,
            region=os.getenv("TWILIO_REGION") or None,
            edge=os.getenv("TWILIO_EDGE") or None,
        )
    elif transport_type == "telnyx":
        from pipecat.serializers.telnyx import TelnyxFrameSerializer

        params.serializer = TelnyxFrameSerializer(
            stream_id=call_data["stream_id"],
            call_control_id=call_data["call_id"],
            outbound_encoding=call_data["outbound_encoding"],
            inbound_encoding="PCMU",  # Standard default
            api_key=os.getenv("TELNYX_API_KEY", ""),
        )
    elif transport_type == "plivo":
        from pipecat.serializers.plivo import PlivoFrameSerializer

        params.serializer = PlivoFrameSerializer(
            stream_id=call_data["stream_id"],
            call_id=call_data["call_id"],
            auth_id=os.getenv("PLIVO_AUTH_ID", ""),
            auth_token=os.getenv("PLIVO_AUTH_TOKEN", ""),
        )
    elif transport_type == "exotel":
        from pipecat.serializers.exotel import ExotelFrameSerializer

        params.serializer = ExotelFrameSerializer(
            stream_sid=call_data["stream_id"],
            call_sid=call_data["call_id"],
        )
    elif transport_type == "amazon_connect":
        from pipecat.serializers.amazon_connect import ConnectA2ASerializer

        serializer = ConnectA2ASerializer()
        serializer.set_trace_context(websocket.headers.get("traceparent"))
        # INIT_SESSION decides voice or chat; the serializer answers it before the transport
        # starts reading, and the pipeline then starts on the next message.
        reply = serializer.take_raw_reply(await serializer.deserialize(call_data["init_message"]))
        if reply is None:
            raise ValueError("The Amazon Connect serializer produced no INIT_SESSION reply")
        await websocket.send_text(reply)
        if "error" in json.loads(reply):
            raise ValueError("Amazon Connect rejected the INIT_SESSION request as malformed")
        params.serializer = serializer
        params.audio_in_enabled = params.audio_out_enabled = serializer.is_audio_session
        # Silence filler would open response tasks that never close, and Connect needs audio
        # delivered at or ahead of realtime.
        params.audio_out_auto_silence = False
        params.audio_out_end_silence_secs = 0
        params.audio_out_skip_pacing = True
    else:
        raise ValueError(
            f"Unsupported telephony provider: {transport_type}. "
            f"Supported providers: twilio, telnyx, plivo, exotel, amazon_connect"
        )

    return FastAPIWebsocketTransport(websocket=websocket, params=params)


def _maybe_apply_daily_dialin(params: Any, body: Any) -> None:
    """Wire Daily PSTN dial-in settings from ``runner_args.body`` into ``DailyParams``.

    The dev runner places a ``DailyDialinRequest`` in ``runner_args.body`` for
    inbound PSTN calls. When present, merge its dial-in settings (and the Daily
    API key/url it carries, which are load-bearing for the pinless handshake) into
    the ``DailyParams`` the bot's factory produced. No-op when ``body`` doesn't
    carry dial-in, so non-dial-in Daily bots are unaffected.

    Args:
        params: The ``DailyParams`` instance from the bot's transport factory.
        body: ``runner_args.body`` — a ``DailyDialinRequest``, its ``model_dump()``
            dict, or unrelated content.
    """
    if not body:
        return

    from pipecat.runner.types import DailyDialinRequest

    try:
        if isinstance(body, DailyDialinRequest):
            request = body
        elif isinstance(body, dict) and "dialin_settings" in body:
            request = DailyDialinRequest.model_validate(body)
        else:
            return
    except Exception as e:
        logger.debug(f"runner_args.body present but not a Daily dial-in request, skipping: {e}")
        return

    from pipecat.transports.daily.transport import DailyDialinSettings

    params.dialin_settings = DailyDialinSettings(
        call_id=request.dialin_settings.call_id,
        call_domain=request.dialin_settings.call_domain,
    )
    # The dial-in request is authoritative for these (matches the inbound flow).
    params.api_key = request.daily_api_key
    params.api_url = request.daily_api_url


def _sip_account_available(runner_args: Any) -> bool:
    """Whether plain runner arguments can be served by the SIP transport.

    True when the body carries a ``sip_client`` block (a Daily SIP-trunk
    notification) or the environment holds an account. Never true for the
    provisioning case alone: a bot that passes plain arguments by mistake must
    not silently create a Daily SIP client.
    """
    body = getattr(runner_args, "body", None)
    if isinstance(body, dict) and isinstance(body.get("sip_client"), dict):
        return True
    return bool(os.getenv("SIP_USER") and os.getenv("SIP_DOMAIN"))


def _create_sip_transport(
    runner_args: SIPRunnerArguments,
    transport_params: dict[str, Callable] | None,
    overrides: dict[str, Any] | None = None,
) -> BaseTransport:
    params = _get_transport_params("sip", transport_params, overrides)

    from pipecat.transports.sip.connection import SIPConnection
    from pipecat.transports.sip.transport import SIPTransport

    connection = SIPConnection(
        user=runner_args.user,
        domain=runner_args.domain,
        password=runner_args.password,
        transport=runner_args.transport,
        audio_codecs=runner_args.audio_codecs,
        auth_user=runner_args.auth_user,
        extra_params=runner_args.extra_params,
        reg_interval=runner_args.reg_interval,
        rtp_timeout=runner_args.rtp_timeout,
        instance_id=runner_args.instance_id,
        native_log_level=runner_args.native_log_level,
        sip_trace=runner_args.sip_trace,
        net_interface=runner_args.net_interface,
        sip_port=runner_args.sip_port,
        jitter_buffer_mode=runner_args.jitter_buffer_mode,
        jitter_buffer_ms=runner_args.jitter_buffer_ms,
        media_encryption=runner_args.media_encryption,
        extra_config=runner_args.extra_config,
    )
    return SIPTransport(connection, params=params)


async def create_transport(
    runner_args: Any,
    transport_params: dict[str, Callable] | None = None,
    **overrides: Any,
) -> BaseTransport:
    """Create a transport from runner arguments using factory functions.

    The runner arguments decide the transport, so one bot serves every
    transport the runner or Pipecat Cloud starts it with. Without
    ``transport_params``, each transport gets its own parameter class with
    audio in and out enabled. Keyword arguments set any ``TransportParams``
    field on top of that, on whichever transport the session uses: a noise
    filter, video input or output. ``transport_params`` maps transport names to
    functions that build each transport's parameters, for transport-specific
    settings; it must then name every transport the bot runs on, and keyword
    arguments still apply on top.

    SIP needs no transport-specific arguments from the bot. Plain
    ``RunnerArguments`` whose body carries a ``sip_client`` block (a Daily
    SIP-trunk notification, what Pipecat Cloud passes through) or whose
    environment holds ``SIP_USER``/``SIP_PASS``/``SIP_DOMAIN`` build the SIP
    transport too: the account is resolved with
    :func:`pipecat.runner.sip.configure` and converted with
    :func:`pipecat.runner.sip.sip_runner_arguments`, the same path the
    development runner takes. A temporary Daily SIP client is never
    provisioned here; call ``configure()`` yourself for that.

    Args:
        runner_args: Arguments from the runner.
        transport_params: Dict mapping transport names to parameter factory functions.
            Keys should be: "daily", "webrtc", "twilio", "telnyx", "plivo", "exotel",
            "amazon_connect"
            Values should be functions that return transport parameters when called.
            When None, every transport gets audio in and out enabled.
        **overrides: ``TransportParams`` fields to set on the transport's
            parameters, such as ``audio_in_filter`` or ``video_in_enabled``.
            Filters and mixers are objects a session owns, so create them in
            ``bot()`` for each call rather than once at module level.

    Returns:
        Configured transport instance.

    Raises:
        ValueError: If transport key is missing from transport_params, runner_args
            type is unsupported, or an override names an unknown field or has an
            invalid value.
        ImportError: If required dependencies are not installed.

    Example::

        # Audio in and out on every transport:
        transport = await create_transport(runner_args)

        # The same, with noise reduction and video input on every transport:
        transport = await create_transport(
            runner_args,
            audio_in_filter=krisp_viva_filter_if_available(),
            video_in_enabled=True,
        )

        # Or per-transport parameters:
        transport_params = {
            "daily": lambda: DailyParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            ),
            "webrtc": lambda: TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            ),
            "twilio": lambda: FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                # add_wav_header and serializer will be set automatically
            ),
            "telnyx": lambda: FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                # add_wav_header and serializer will be set automatically
            ),
            "plivo": lambda: FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                # add_wav_header and serializer will be set automatically
            ),
            "exotel": lambda: FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                # add_wav_header and serializer will be set automatically
            ),
            "amazon_connect": lambda: FastAPIWebsocketParams(),
            # audio and the serializer are set automatically from INIT_SESSION
            "vonage": lambda: VonageVideoConnectorTransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True
            ),
        }

        transport = await create_transport(runner_args, transport_params)
    """
    _check_transport_overrides(overrides)

    # Create transport based on runner args type
    if isinstance(runner_args, DailyRunnerArguments):
        params = _get_transport_params("daily", transport_params, overrides)

        # Transparently wire PSTN dial-in (no-op when body has none).
        _maybe_apply_daily_dialin(params, runner_args.body)

        from pipecat.transports.daily.transport import DailyTransport

        return DailyTransport(
            runner_args.room_url,
            runner_args.token,
            "Pipecat Bot",
            params=params,
        )

    elif isinstance(runner_args, SmallWebRTCRunnerArguments):
        params = _get_transport_params("webrtc", transport_params, overrides)

        from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

        return SmallWebRTCTransport(
            params=params,
            webrtc_connection=runner_args.webrtc_connection,
        )

    elif isinstance(runner_args, WebSocketRunnerArguments):
        if runner_args.transport_type == "websocket":
            params = _get_transport_params("websocket", transport_params, overrides)
            from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport

            return FastAPIWebsocketTransport(websocket=runner_args.websocket, params=params)

        # Parse once to determine the provider and get data
        transport_type, call_data = await parse_telephony_websocket(runner_args.websocket)

        # Expose the parsed handshake to the bot so it can personalize the call
        # (caller lookup, routing, etc.) without re-parsing the single-use stream.
        runner_args.transport_type = transport_type
        runner_args.call_data = call_data

        if transport_type == "eval":
            from pipecat.evals.fastapi_transport import EvalFastAPIWebsocketTransport
            from pipecat.evals.serializer import EvalConnectionFlags

            return EvalFastAPIWebsocketTransport(
                runner_args.websocket,
                _get_eval_transport_params(transport_params, overrides),
                EvalConnectionFlags.model_validate(call_data.body),
            )

        params = _get_transport_params(transport_type, transport_params, overrides)

        # Create telephony transport with pre-parsed data
        return await _create_telephony_transport(
            runner_args.websocket, params, transport_type, call_data
        )
    elif isinstance(runner_args, LiveKitRunnerArguments):
        params = _get_transport_params("livekit", transport_params, overrides)

        from pipecat.transports.livekit.transport import LiveKitTransport

        return LiveKitTransport(
            runner_args.url,
            runner_args.token,
            runner_args.room_name,
            params=params,
        )
    elif isinstance(runner_args, EvalRunnerArguments):
        # The eval transport is a plain WebSocket server speaking RTVI. The
        # harness connects as an RTVI client; the bot pipeline must include an
        # RTVIProcessor and pass an RTVIObserver to the task. Default the
        # serializer to EvalSerializer so examples only need to opt into
        # audio input.
        from pipecat.evals.transport import EvalTransport

        params = _get_eval_transport_params(transport_params, overrides)

        # EvalTransport handles the eval-only behavior: the virtual mic, skip-TTS
        # before an on-connect greeting, and audio capture/recording.
        return EvalTransport(
            params=params,
            host=runner_args.host,
            port=runner_args.port,
        )
    elif isinstance(runner_args, SIPRunnerArguments):
        return _create_sip_transport(runner_args, transport_params, overrides)
    elif isinstance(runner_args, VonageRunnerArguments):
        from pipecat.transports.vonage.video_connector import (
            VonageVideoConnectorTransport,
            VonageVideoConnectorTransportParams,
        )

        try:
            params = cast(
                VonageVideoConnectorTransportParams,
                _get_transport_params("vonage", transport_params),
            )
        except ValueError:
            webrtc_params: TransportParams = cast(
                TransportParams, _get_transport_params("webrtc", transport_params)
            )
            params = VonageVideoConnectorTransportParams(
                **webrtc_params.model_dump(),
                video_in_auto_subscribe=True,
            )
        params = _apply_transport_overrides(params, overrides)

        return VonageVideoConnectorTransport(
            runner_args.application_id,
            runner_args.vonage_session_id,
            runner_args.token,
            params=params,
        )
    elif isinstance(runner_args, MOQRunnerArguments):
        params = _get_transport_params("moq", transport_params, overrides)

        from pipecat.transports.moq.transport import MOQParams, MOQTransport

        # Convert TransportParams to MOQParams if needed, applying runner args.
        # Only the fields that were set carry over, so MOQParams keeps its own
        # defaults, such as its sample rates, for the rest.
        if not isinstance(params, MOQParams):
            params = MOQParams(**params.model_dump(exclude_unset=True))
        if runner_args.relay_url is not None:
            params.relay_url = runner_args.relay_url
        params.verify_ssl = runner_args.verify_ssl
        params.namespace = runner_args.namespace
        params.participant_id = runner_args.participant_id
        params.peer_id = runner_args.peer_id
        params.serve = runner_args.serve
        params.bind = runner_args.bind
        params.serve_tls_host = runner_args.serve_tls_host
        params.serve_tls_cert = runner_args.serve_tls_cert
        params.serve_tls_key = runner_args.serve_tls_key

        # Host and port only matter when the URL is composed from them (and,
        # in serve mode, for the default bind); when the runner arguments
        # carry a URL instead, the transport's defaults stay in place.
        transport_kwargs: dict = {"path": runner_args.path}
        if runner_args.host is not None:
            transport_kwargs["host"] = runner_args.host
        if runner_args.port is not None:
            transport_kwargs["port"] = runner_args.port
        transport = MOQTransport(params=params, **transport_kwargs)

        # Auto-wire the runner back-channel: when the transport finishes
        # MOQ bring-up, copy out the cert fingerprints (serve mode) and
        # signal the runner's ready_event so /start can return. This used
        # to require boilerplate in every bot example.
        if runner_args.ready_event is not None:

            @transport.event_handler("on_connected")
            async def _moq_runner_on_connected(t):
                runner_args.cert_fingerprints = list(t.cert_fingerprints)
                if runner_args.ready_event is not None:
                    runner_args.ready_event.set()

        return transport

    elif _sip_account_available(runner_args):
        # Plain arguments with a SIP account in the body or the environment: resolve and
        # convert them here so the bot writes the same line it would under the runner.
        import aiohttp

        from pipecat.runner.sip import configure, sip_runner_arguments

        async with aiohttp.ClientSession() as session:
            config = await configure(session, body=getattr(runner_args, "body", None))
        return _create_sip_transport(
            sip_runner_arguments(config, runner_args), transport_params, overrides
        )
    else:
        raise ValueError(f"Unsupported runner arguments type: {type(runner_args)}")
