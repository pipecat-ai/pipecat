"""Genesys AudioHook Serializer for Pipecat.

This module provides a serializer for integrating Pipecat pipelines with
Genesys Cloud Contact Center via the AudioHook protocol.

Features:
- Bidirectional audio streaming (PCMU μ-law at 8kHz)
- Automatic protocol handshake handling (open/opened, close/closed, ping/pong)
- Input/output variables for Architect flow integration
- DTMF event support
- Barge-in (interruption) events
- Pause/resume support for hold scenarios (optional)

Protocol Reference:
- https://developer.genesys.cloud/devapps/audiohook

Audio Format:
- PCMU (μ-law) at 8kHz sample rate (preferred)
- L16 (16-bit linear PCM) at 8kHz also supported
- Mono (external channel) or Stereo (external on left, internal on right)
"""

import json
import uuid
from datetime import timedelta
from enum import StrEnum
from typing import Any

from loguru import logger
from pydantic import model_validator

from pipecat.audio import g711
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.utils.deprecation import deprecated, warn_deprecated


class AudioHookMessageType(StrEnum):
    """AudioHook protocol message types.

    The server (Pipecat) sends ``pause`` and ``resume`` to ask Genesys to pause
    or resume the audio stream. Genesys sends ``paused`` and ``resumed`` when the
    stream actually pauses or resumes, whether the server asked or Genesys
    decided on its own.
    """

    OPEN = "open"
    OPENED = "opened"
    CLOSE = "close"
    CLOSED = "closed"
    PAUSE = "pause"
    PAUSED = "paused"
    RESUME = "resume"
    RESUMED = "resumed"
    DISCARDED = "discarded"
    PING = "ping"
    PONG = "pong"
    UPDATE = "update"
    EVENT = "event"
    ERROR = "error"
    DISCONNECT = "disconnect"


class AudioHookChannel(StrEnum):
    """AudioHook audio channel configuration."""

    EXTERNAL = "external"  # Customer audio only (mono)
    INTERNAL = "internal"  # Agent audio only (mono)
    BOTH = "both"  # Stereo: external=left, internal=right


class AudioHookMediaFormat(StrEnum):
    """Supported audio formats."""

    PCMU = "PCMU"  # μ-law, 8kHz
    L16 = "L16"  # 16-bit linear PCM, 8kHz


class GenesysAudioHookSerializer(FrameSerializer):
    """Serializer for Genesys AudioHook WebSocket protocol.

    This serializer handles converting between Pipecat frames and Genesys
    AudioHook protocol messages. It supports:

    - Bidirectional audio streaming (PCMU at 8kHz)
    - Automatic protocol handshake (open/opened, close/closed, ping/pong)
    - Session lifecycle management with pause/resume support
    - Custom input/output variables for Architect flow integration
    - DTMF event handling
    - Barge-in events for interruption support

    The AudioHook protocol uses:
    - Text WebSocket frames for JSON control messages
    - Binary WebSocket frames for audio data

    While Genesys has paused the stream, audio is dropped in both directions.
    Genesys pauses on its own (for example during a hold) or when asked with
    :meth:`create_pause_request`, and resumes the same way with
    :meth:`create_resume_request`.

    Event handlers available:

    - on_open: Called when Genesys opens the session. Args: (message: dict)
    - on_close: Called when Genesys closes the session. Args: (message: dict)
    - on_ping: Called when Genesys sends a ping. Args: (message: dict)
    - on_paused: Called when Genesys pauses the audio stream. Args: (message: dict)
    - on_resumed: Called when Genesys resumes the audio stream. Args: (message: dict)
    - on_update: Called when Genesys sends an update. Args: (message: dict)
    - on_error: Called when Genesys reports an error. Args: (message: dict)
    - on_dtmf: Called when Genesys sends a DTMF digit. Args: (message: dict)
    - on_pause: Called when Genesys pauses the audio stream. Args: (message: dict)

      .. deprecated:: 1.16.0
          Use ``on_paused`` instead. Will be removed in 2.0.0.

    Example usage::

        serializer = GenesysAudioHookSerializer(
            params=GenesysAudioHookSerializer.InputParams(
                channel=AudioHookChannel.EXTERNAL,
                supported_languages=["en-US", "es-ES"],
                selected_language="en-US",
            )
        )

        # Use with FastAPI WebSocket transport
        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                serializer=serializer,
                # Send audio in 200 ms packets; Genesys rate-limits incoming messages
                audio_out_10ms_chunks=20,
            ),
        )

        # Access call information after connection
        participant = serializer.participant  # ani, dnis, etc.
        input_vars = serializer.input_variables  # Custom vars from Architect

        # Set output variables to return to Architect
        serializer.set_output_variables({"intent": "billing", "resolved": True})

        # Resume a session opened with start_paused=True
        await worker.queue_frame(
            OutputTransportMessageUrgentFrame(message=serializer.create_resume_request())
        )

    Parameters:
        PROTOCOL_VERSION: The AudioHook protocol version (currently "2").
    """

    PROTOCOL_VERSION = "2"

    class InputParams(FrameSerializer.InputParams):
        """Configuration parameters for GenesysAudioHookSerializer.

        Parameters:
            audio_in_sample_rate: Sample rate of the audio Genesys sends, and the rate
                the session is opened with (default: 8000 Hz).
            audio_out_sample_rate: Sample rate of the audio sent to Genesys (default:
                8000 Hz).
            genesys_sample_rate: Sample rate used by Genesys.

                .. deprecated:: 1.16.0
                    Use ``audio_in_sample_rate`` and ``audio_out_sample_rate`` instead.
                    Will be removed in 2.0.0.

            sample_rate: Has no effect: incoming audio is converted to the pipeline's input rate.

                .. deprecated:: 1.16.0
                    Use :attr:`~pipecat.pipeline.worker.PipelineParams.audio_in_sample_rate`
                    instead. Will be removed in 2.0.0.

            channel: Which audio channels to process (external, internal, both).
            media_format: Audio format (PCMU or L16).
            process_external: Whether to process external (customer) audio.
            process_internal: Whether to process internal (agent) audio.
            supported_languages: List of language codes the bot supports (e.g., ["en-US", "es-ES"]).
            selected_language: Default language code to use.
            start_paused: Whether Genesys starts the audio stream paused. Send
                :meth:`GenesysAudioHookSerializer.create_resume_request` to start it.
            ignore_rtvi_messages: Inherited from base FrameSerializer, defaults to True.
        """

        audio_in_sample_rate: int = 8000
        audio_out_sample_rate: int = 8000
        genesys_sample_rate: int | None = None
        sample_rate: int | None = None
        channel: AudioHookChannel = AudioHookChannel.EXTERNAL
        media_format: AudioHookMediaFormat = AudioHookMediaFormat.PCMU
        process_external: bool = True
        process_internal: bool = False
        supported_languages: list[str] | None = None
        selected_language: str | None = None
        start_paused: bool = False

        @model_validator(mode="before")
        @classmethod
        def _carry_deprecated_rates(cls, data: Any) -> Any:
            if not isinstance(data, dict):
                return data
            if data.get("genesys_sample_rate") is not None:
                warn_deprecated(
                    "`GenesysAudioHookSerializer.InputParams.genesys_sample_rate` is deprecated "
                    "since 1.16.0 and will be removed in 2.0.0. Use `audio_in_sample_rate` and "
                    "`audio_out_sample_rate` instead.",
                    stacklevel=3,
                )
                data.setdefault("audio_in_sample_rate", data["genesys_sample_rate"])
                data.setdefault("audio_out_sample_rate", data["genesys_sample_rate"])
            if data.get("sample_rate") is not None:
                warn_deprecated(
                    "`GenesysAudioHookSerializer.InputParams.sample_rate` is deprecated since "
                    "1.16.0 and will be removed in 2.0.0. Use "
                    "`PipelineParams.audio_in_sample_rate` instead.",
                    stacklevel=3,
                )
            return data

    def __init__(
        self,
        params: InputParams | None = None,
        **kwargs,
    ):
        """Initialize the GenesysAudioHookSerializer.

        Args:
            params: Configuration parameters.
            **kwargs: Additional arguments passed to BaseObject (e.g., name).
        """
        # The negotiated channel is written to the params, so each session keeps its own copy.
        params = (params or GenesysAudioHookSerializer.InputParams()).model_copy()
        super().__init__(params, **kwargs)
        self._params: GenesysAudioHookSerializer.InputParams = params

        self._session_id = str(uuid.uuid4())

        # Protocol state
        self._client_seq = 0
        self._server_seq = 0
        self._is_open = False
        self._is_paused = False
        self._position = timedelta(0)

        # Session metadata
        self._conversation_id: str | None = None
        self._participant: dict[str, Any] | None = None
        self._custom_config: dict[str, Any] | None = None
        self._media_info: list[dict[str, Any]] | None = None
        self._input_variables: dict[str, Any] | None = None  # Custom input from Genesys
        self._output_variables: dict[str, Any] | None = None  # Custom output to Genesys

        # Event handlers
        self._register_event_handler("on_open")
        self._register_event_handler("on_close")
        self._register_event_handler("on_ping")
        self._register_event_handler("on_paused")
        self._register_event_handler("on_resumed")
        self._register_event_handler("on_pause")
        self._register_event_handler("on_update")
        self._register_event_handler("on_error")
        self._register_event_handler("on_dtmf")

    def add_event_handler(self, event_name: str, handler):
        """Add an event handler for the specified event.

        Args:
            event_name: The name of the event to handle.
            handler: The function to call when the event occurs.
        """
        if event_name == "on_pause":
            warn_deprecated(
                "`on_pause` is deprecated since 1.16.0 and will be removed in 2.0.0. "
                "Use `on_paused` instead.",
                stacklevel=2,
            )
        super().add_event_handler(event_name, handler)

    @property
    def session_id(self) -> str:
        """Get the Genesys AudioHook session ID generated by the serializer."""
        return self._session_id

    @property
    def conversation_id(self) -> str | None:
        """Get the Genesys conversation ID."""
        return self._conversation_id

    @property
    def is_open(self) -> bool:
        """Check if the AudioHook session is open."""
        return self._is_open

    @property
    def is_paused(self) -> bool:
        """Whether Genesys has paused the audio stream."""
        return self._is_paused

    @property
    def participant(self) -> dict[str, Any] | None:
        """Get participant info (ani, dnis, etc.) from the open message."""
        return self._participant

    @property
    def input_variables(self) -> dict[str, Any] | None:
        """Get custom input variables from the open message."""
        return self._input_variables

    @property
    def output_variables(self) -> dict[str, Any] | None:
        """Get custom output variables to send back to Genesys."""
        return self._output_variables

    def set_output_variables(self, variables: dict[str, Any]) -> None:
        """Set custom output variables to send back to Genesys on close.

        These variables will be included in the 'closed' response when Genesys
        closes the connection, making them available in the Architect flow.

        Args:
            variables: Dictionary of custom variables to send to Genesys.

        Example::

            # During the conversation, collect data and set it
            serializer.set_output_variables({
                "intent": "billing_inquiry",
                "customer_verified": True,
                "summary": "Customer asked about their bill",
                "transfer_to": "billing_queue"
            })
        """
        self._output_variables = variables
        logger.debug(f"Output variables set: {variables}")

    def _format_position(self, position: timedelta) -> str:
        """Format a timedelta as ISO 8601 duration string.

        Args:
            position: The timedelta to format.

        Returns:
            ISO 8601 duration string (e.g., "PT1.5S").
        """
        total_seconds = position.total_seconds()
        return f"PT{total_seconds:.3f}S"

    def _parse_position(self, position_str: str) -> timedelta:
        """Parse an ISO 8601 duration string to timedelta.

        Args:
            position_str: ISO 8601 duration string (e.g., "PT1.5S").

        Returns:
            Corresponding timedelta.
        """
        # Simple parser for PT#S or PT#.#S format
        if position_str.startswith("PT") and position_str.endswith("S"):
            try:
                seconds = float(position_str[2:-1])
                return timedelta(seconds=seconds)
            except ValueError:
                pass
        return timedelta(0)

    def _next_server_seq(self) -> int:
        """Get the next server sequence number."""
        self._server_seq += 1
        return self._server_seq

    def _create_message(
        self,
        msg_type: AudioHookMessageType,
        parameters: dict[str, Any] | None = None,
        include_position: bool = True,
    ) -> dict[str, Any]:
        """Create a protocol message with common fields.

        Based on the Genesys AudioHook protocol, responses include:
        - seq: Server's sequence number (incremented per message)
        - clientseq: Echo of the client's last sequence number

        Args:
            msg_type: The message type.
            parameters: Optional parameters object.
            include_position: Whether to include position field.

        Returns:
            The message dictionary.
        """
        seq = self._next_server_seq()
        msg = {
            "version": self.PROTOCOL_VERSION,
            "type": msg_type.value,
            "seq": seq,
            "clientseq": self._client_seq,
            "id": self._session_id,
        }

        if include_position:
            msg["position"] = self._format_position(self._position)

        msg["parameters"] = parameters if parameters is not None else {}

        return msg

    def create_opened_response(
        self,
        start_paused: bool = False,
        supported_languages: list[str] | None = None,
        selected_language: str | None = None,
    ) -> dict[str, Any]:
        """Create an 'opened' response message for the client.

        This should be sent in response to an 'open' message from Genesys.

        Args:
            start_paused: Whether to start the session paused.
            supported_languages: List of supported language codes.
            selected_language: The selected language code.

        Returns:
            Dictionary of the opened response message.
        """
        # Build channels list based on configuration
        channels: list[str] = []

        if self._params.channel == AudioHookChannel.EXTERNAL:
            channels = ["external"]
        elif self._params.channel == AudioHookChannel.INTERNAL:
            channels = ["internal"]
        elif self._params.channel == AudioHookChannel.BOTH:
            channels = ["external", "internal"]

        parameters = {
            "startPaused": start_paused,
            "media": [
                {
                    "type": "audio",
                    "format": self._params.media_format.value,
                    "channels": channels,
                    "rate": self._params.audio_in_sample_rate,
                }
            ],
        }

        if supported_languages:
            parameters["supportedLanguages"] = supported_languages
        if selected_language:
            parameters["selectedLanguage"] = selected_language

        msg = self._create_message(
            AudioHookMessageType.OPENED,
            parameters=parameters,
            include_position=False,  # opened doesn't need position
        )

        self._is_open = True
        # Genesys holds the stream until a 'resume', then confirms with 'resumed'.
        self._is_paused = start_paused

        logger.debug(f"AudioHook session opened: {self._session_id}")

        return msg

    def create_closed_response(
        self,
        output_variables: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a 'closed' response message.

        This should be sent in response to a 'close' message from Genesys.

        Args:
            output_variables: Optional custom variables to pass back to Genesys.
                These will be available in the Architect flow after the AudioHook
                action completes.

        Returns:
            Dictionary of the closed response message.

        Example::

            # Pass custom data back to Genesys
            serializer.create_closed_response(
                output_variables={
                    "intent": "billing_inquiry",
                    "customer_verified": True,
                    "summary": "Customer asked about their bill"
                }
            )
        """
        parameters: dict[str, Any] | None = None

        if output_variables:
            parameters = {"outputVariables": output_variables}

        msg = self._create_message(
            AudioHookMessageType.CLOSED,
            parameters=parameters,
        )

        self._is_open = False
        logger.debug(f"AudioHook session closed: {self._session_id}")

        return msg

    def create_pong_response(self) -> dict[str, Any]:
        """Create a 'pong' response message.

        This should be sent in response to a 'ping' message from Genesys.

        Returns:
            Dictionary of the pong response message.
        """
        msg = self._create_message(AudioHookMessageType.PONG)
        return msg

    def create_pause_request(self) -> dict[str, Any]:
        """Create a 'pause' message asking Genesys to pause the audio stream.

        Genesys answers with a 'paused' message, which pauses the session.

        Returns:
            Dictionary of the pause message.
        """
        return self._create_message(AudioHookMessageType.PAUSE)

    def create_resume_request(self) -> dict[str, Any]:
        """Create a 'resume' message asking Genesys to resume the audio stream.

        Genesys answers with a 'resumed' message, which resumes the session.
        Send it to start a session opened with ``start_paused=True``.

        Returns:
            Dictionary of the resume message.
        """
        return self._create_message(AudioHookMessageType.RESUME)

    @deprecated(
        "`GenesysAudioHookSerializer.create_resumed_response` is deprecated since 1.16.0 and "
        "will be removed in 2.0.0. Use `GenesysAudioHookSerializer.create_resume_request` "
        "instead."
    )
    def create_resumed_response(self) -> dict[str, Any]:
        """Create a 'resume' message asking Genesys to resume the audio stream.

        .. deprecated:: 1.16.0
            Use :meth:`create_resume_request` instead. Will be removed in 2.0.0.

        Returns:
            Dictionary of the resume message.
        """
        return self.create_resume_request()

    def create_barge_in_event(self) -> dict[str, Any]:
        """Create a barge-in event message.

        This notifies Genesys Cloud that the user has interrupted the bot's
        audio output. Genesys will stop any queued audio playback.

        Returns:
            Dictionary of the barge-in event message.
        """
        msg = self._create_message(
            AudioHookMessageType.EVENT,
            parameters={"entities": [{"type": "barge_in", "data": {}}]},
        )

        logger.debug("Barge-in event sent to Genesys")

        return msg

    def create_disconnect_message(
        self,
        reason: str = "completed",
        action: str = "transfer",
        output_variables: dict[str, Any] | None = None,
        info: str | None = None,
    ) -> dict[str, Any]:
        """Create a 'disconnect' message to initiate session termination.

        Args:
            reason: Disconnect reason (e.g., "completed", "error").
            action: Action to take ("transfer" to agent, "finished" if completed).
            output_variables: Custom output variables to pass back to Genesys.
            info: Optional additional information.

        Returns:
            Dictionary of the disconnect message.
        """
        parameters: dict[str, Any] = {"reason": reason}

        # Build outputVariables
        out_vars = {"action": action}
        if output_variables:
            out_vars.update(output_variables)
        parameters["outputVariables"] = out_vars

        if info:
            parameters["info"] = info

        msg = self._create_message(
            AudioHookMessageType.DISCONNECT,
            parameters=parameters,
        )

        logger.debug(f"AudioHook disconnect: reason={reason}, action={action}")
        return msg

    def create_error_message(
        self,
        code: int,
        message: str,
        retryable: bool = False,
    ) -> dict[str, Any]:
        """Create an 'error' message.

        Args:
            code: Error code.
            message: Error message.
            retryable: Whether the operation can be retried.

        Returns:
            Dictionary of the error message.
        """
        parameters = {
            "code": code,
            "message": message,
            "retryable": retryable,
        }

        msg = self._create_message(
            AudioHookMessageType.ERROR,
            parameters=parameters,
        )

        logger.error(f"AudioHook error: {code} - {message}")
        return msg

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        """Serializes a Pipecat frame to Genesys AudioHook format.

        Handles conversion of various frame types to AudioHook messages:
        - OutputAudioRawFrame -> Binary PCMU audio data
        - EndFrame/CancelFrame -> Disconnect message (JSON)
        - InterruptionFrame -> Barge-in event (JSON)
        - OutputTransportMessageFrame -> Pass-through JSON

        Args:
            frame: The Pipecat frame to serialize.

        Returns:
            JSON messages as strings or audio as bytes, or an empty list if the
            frame type is not handled or the session is not open.
        """
        if isinstance(frame, (EndFrame, CancelFrame)):
            return [
                json.dumps(
                    self.create_disconnect_message(
                        output_variables=self.output_variables, reason="completed"
                    )
                )
            ]

        elif isinstance(frame, OutputAudioRawFrame):
            if not self._is_open or self._is_paused:
                return []

            if self._params.media_format != AudioHookMediaFormat.PCMU:
                logger.warning("L16 format not yet fully implemented")
                return []

            data = await self._resample_audio_out(frame)
            if not data:
                return []

            return [g711.pcm_to_ulaw(data)]

        elif isinstance(frame, InterruptionFrame):
            await self._reset_audio_out()
            return [json.dumps(self.create_barge_in_event())]

        elif isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            # Filter out RTVI messages using base class method
            if self.should_ignore_frame(frame):
                return []
            # Only pass through AudioHook protocol messages (those with "version" field)
            # Filter out RTVI and other non-AudioHook messages
            if isinstance(frame.message, dict) and "version" in frame.message:
                return [json.dumps(frame.message)]
            else:
                # Not an AudioHook message, ignore
                return []

        # Ignore other frames - we don't need to process them here
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        """Deserializes Genesys AudioHook data to Pipecat frames.

        Handles:
        - Binary data -> InputAudioRawFrame (converted from PCMU to PCM)
        - JSON 'open' -> OutputTransportMessageUrgentFrame with 'opened' response
        - JSON 'close' -> OutputTransportMessageUrgentFrame with 'closed' response
        - JSON 'ping' -> OutputTransportMessageUrgentFrame with 'pong' response
        - JSON 'paused' -> Sets is_paused=True, returns no frame
        - JSON 'resumed' -> Sets is_paused=False, returns no frame
        - JSON 'dtmf' -> InputDTMFFrame
        - JSON 'update' -> Updates participant info, returns no frame
        - JSON 'error' -> Logs error, returns no frame

        Protocol responses (opened, closed, pong) are returned as urgent frames
        to be sent immediately through the transport.

        Args:
            data: The raw WebSocket data from Genesys (binary audio or JSON text).

        Returns:
            The Pipecat frame to process, or an empty list if handled internally.
        """
        # Binary data = audio
        if isinstance(data, bytes):
            frame = await self._deserialize_audio(data)
            return [frame] if frame else []

        # Text data = JSON control message
        try:
            message = json.loads(data)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse AudioHook message: {e}")
            return []

        if not isinstance(message, dict):
            logger.error("Failed to parse AudioHook message: expected a JSON object")
            return []

        frame = await self._handle_control_message(message)
        return [frame] if frame else []

    async def _deserialize_audio(self, data: bytes) -> Frame | None:
        """Deserialize binary audio data to an InputAudioRawFrame.

        Args:
            data: Raw audio bytes (PCMU or L16).

        Returns:
            InputAudioRawFrame with PCM audio at the pipeline's input rate.
        """
        if not self._is_open or self._is_paused:
            return None

        audio_data = data

        # If Genesys sends stereo audio (BOTH channels), extract only the external channel (left)
        # Stereo audio comes interleaved: [L0, R0, L1, R1, ...]
        if self._params.channel == AudioHookChannel.BOTH and len(data) > 0:
            # For PCMU, each sample is 1 byte
            # Extract only bytes at even positions (left channel = external)
            audio_data = bytes(data[i] for i in range(0, len(data), 2))

        if self._params.media_format != AudioHookMediaFormat.PCMU:
            logger.warning("L16 format not yet fully implemented")
            return None

        if not audio_data:
            return None

        audio = await self._resample_audio_in(g711.ulaw_to_pcm(audio_data))
        if not audio:
            return None

        # Always use mono for STT - ElevenLabs expects single channel
        return InputAudioRawFrame(audio=audio, num_channels=1, sample_rate=self._sample_rate)

    async def _handle_control_message(self, message: dict[str, Any]) -> Frame | None:
        """Handle a JSON control message from Genesys.

        Args:
            message: Parsed JSON message.

        Returns:
            Frame if the message should be passed to the pipeline, None otherwise.
        """
        msg_type = message.get("type", "")
        self._client_seq = message.get("seq", 0)

        # Update position if provided
        if "position" in message:
            self._position = self._parse_position(message["position"])

        if msg_type == AudioHookMessageType.OPEN.value:
            return await self._handle_open(message)

        elif msg_type == AudioHookMessageType.CLOSE.value:
            return await self._handle_close(message)

        elif msg_type == AudioHookMessageType.PING.value:
            return await self._handle_ping(message)

        elif msg_type == AudioHookMessageType.PAUSED.value:
            return await self._handle_paused(message)

        elif msg_type == AudioHookMessageType.RESUMED.value:
            return await self._handle_resumed(message)

        elif msg_type == AudioHookMessageType.DISCARDED.value:
            logger.debug(f"AudioHook discarded audio: {message.get('parameters', {})}")
            return None

        elif msg_type == AudioHookMessageType.UPDATE.value:
            return await self._handle_update(message)

        elif msg_type == AudioHookMessageType.ERROR.value:
            return await self._handle_error(message)

        elif msg_type == "dtmf":
            return await self._handle_dtmf(message)

        elif msg_type == "playback_started":
            logger.debug("Playback started (from Genesys)")
            return None

        elif msg_type == "playback_completed":
            logger.debug("Playback completed (from Genesys)")
            return None
        else:
            logger.warning(f"Unknown AudioHook message type: {msg_type}")
            return None

    async def _handle_open(self, message: dict[str, Any]) -> Frame | None:
        """Handle an 'open' message from Genesys.

        This initializes the session with metadata from Genesys Cloud and
        automatically responds with an 'opened' message using the configured
        InputParams (supported_languages, selected_language, start_paused).

        Extracts and stores:
        - session_id: The AudioHook session identifier
        - conversation_id: The Genesys conversation ID
        - participant: Caller info (ani, dnis, etc.)
        - input_variables: Custom variables from Architect flow
        - media_info: Audio configuration from Genesys

        Args:
            message: The open message from Genesys.

        Returns:
            OutputTransportMessageUrgentFrame with the 'opened' response.
        """
        self._session_id = message.get("id", str(uuid.uuid4()))

        params = message.get("parameters", {})
        self._conversation_id = params.get("conversationId")
        self._participant = params.get("participant")
        self._custom_config = params.get("customConfig")
        self._media_info = params.get("media")  # This is a list of media objects
        self._input_variables = params.get("inputVariables")  # Custom vars from Genesys

        # Extract media configuration if present
        # media is a list like: [{"type": "audio", "format": "PCMU", "channels": ["external"], "rate": 8000}]
        media_list = self._media_info
        if media_list and isinstance(media_list, list) and len(media_list) > 0:
            audio_media: dict[str, Any] = media_list[0]  # Get first media entry
            channels = audio_media.get("channels", [])
            logger.debug(
                f"Genesys audio config: format={audio_media.get('format')}, channels={channels}, rate={audio_media.get('rate')}"
            )
            # channels is a list like ["external"] or ["external", "internal"]
            if isinstance(channels, list):
                if "external" in channels and "internal" in channels:
                    self._params.channel = AudioHookChannel.BOTH
                    logger.debug("Stereo mode: extracting external channel")
                elif "external" in channels:
                    self._params.channel = AudioHookChannel.EXTERNAL
                    logger.debug("Mono mode: external channel")
                elif "internal" in channels:
                    self._params.channel = AudioHookChannel.INTERNAL
                    logger.debug("Mono mode: internal channel")

        # Log participant info for debugging
        ani = self._participant.get("ani", "unknown") if self._participant else "unknown"
        logger.info(
            f"AudioHook open request: session={self._session_id}, "
            f"conversation={self._conversation_id}, ani={ani}"
        )

        await self._call_event_handler("on_open", message)

        return OutputTransportMessageUrgentFrame(
            message=self.create_opened_response(
                start_paused=self._params.start_paused,
                supported_languages=self._params.supported_languages,
                selected_language=self._params.selected_language,
            )
        )

    async def _handle_close(self, message: dict[str, Any]) -> Frame | None:
        """Handle a 'close' message from Genesys.

        Automatically responds with a 'closed' message. If output_variables
        were set via set_output_variables(), they will be included in the
        response and made available in the Architect flow.

        Args:
            message: The close message from Genesys.

        Returns:
            OutputTransportMessageUrgentFrame with the closed response
            (includes outputVariables if set).
        """
        params = message.get("parameters", {})
        reason = params.get("reason", "unknown")

        logger.info(f"Genesys closed the connection: {reason}")

        self._is_open = False

        logger.debug("Sending closed response to Genesys")

        await self._call_event_handler("on_close", message)

        # Return as urgent frame to be sent through pipeline immediately
        # Include any output variables that were set during the session
        return OutputTransportMessageUrgentFrame(
            message=self.create_closed_response(output_variables=self._output_variables)
        )

    async def _handle_ping(self, message: dict[str, Any]) -> Frame | None:
        """Handle a 'ping' message from Genesys.

        Automatically responds with a 'pong' message to maintain the connection.

        Args:
            message: The ping message from Genesys.

        Returns:
            OutputTransportMessageUrgentFrame with pong response.
        """
        logger.trace("Sending pong response to Genesys")

        await self._call_event_handler("on_ping", message)

        # Return as urgent frame to be sent through pipeline immediately
        return OutputTransportMessageUrgentFrame(message=self.create_pong_response())

    async def _handle_paused(self, message: dict[str, Any]) -> Frame | None:
        """Handle a 'paused' message: Genesys has paused the audio stream.

        Args:
            message: The paused message.

        Returns:
            None.
        """
        logger.info(f"AudioHook session paused: {self._session_id}")

        self._is_paused = True
        # Audio is dropped while paused, so what the resampler holds never plays.
        await self._reset_audio_out()

        await self._call_event_handler("on_paused", message)
        await self._call_event_handler("on_pause", message)
        return None

    async def _handle_resumed(self, message: dict[str, Any]) -> Frame | None:
        """Handle a 'resumed' message: Genesys has resumed the audio stream.

        Args:
            message: The resumed message. Its parameters give the stream
                position where audio resumed (``start``) and how much audio
                Genesys discarded while paused (``discarded``).

        Returns:
            None.
        """
        params = message.get("parameters", {})
        logger.info(
            f"AudioHook session resumed: {self._session_id}, "
            f"start={params.get('start')}, discarded={params.get('discarded')}"
        )

        self._is_paused = False

        await self._call_event_handler("on_resumed", message)
        return None

    async def _handle_update(self, message: dict[str, Any]) -> Frame | None:
        """Handle an 'update' message from Genesys.

        Updates may include changes to participants or configuration.

        Args:
            message: The update message.

        Returns:
            None.
        """
        params = message.get("parameters", {})

        if "participant" in params:
            self._participant = params["participant"]

        logger.debug(f"AudioHook update received: {params}")

        await self._call_event_handler("on_update", message)

        return None

    async def _handle_error(self, message: dict[str, Any]) -> Frame | None:
        """Handle an 'error' message from Genesys.

        Args:
            message: The error message.

        Returns:
            None.
        """
        params = message.get("parameters", {})
        code = params.get("code", 0)
        error_msg = params.get("message", "Unknown error")

        logger.error(f"AudioHook error from Genesys: {code} - {error_msg}")

        await self._call_event_handler("on_error", message)

        return None

    async def _handle_dtmf(self, message: dict[str, Any]) -> Frame | None:
        """Handle a 'dtmf' message from Genesys.

        DTMF (Dual-Tone Multi-Frequency) events are sent when the user
        presses keys on their phone keypad.

        Args:
            message: The DTMF message.

        Returns:
            InputDTMFFrame with the pressed digit.
        """
        params = message.get("parameters", {})
        digit = params.get("digit", "")

        if not digit:
            logger.warning("DTMF message received without digit")
            return None

        logger.info(f"DTMF received: {digit}")

        await self._call_event_handler("on_dtmf", message)

        try:
            return InputDTMFFrame(KeypadEntry(digit))
        except ValueError:
            # Invalid digit
            logger.warning(f"Invalid DTMF digit: {digit}")
            return None
