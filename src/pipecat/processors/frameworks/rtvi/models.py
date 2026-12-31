#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""RTVI protocol v2 message models.

Contains all RTVI protocol v2 message definitions and data structures.
Import this module under the ``RTVI`` alias to use as a namespace::

    import pipecat.processors.frameworks.rtvi.models as RTVI

    msg = RTVI.BotReady(id="1", data=RTVI.BotReadyData(version=RTVI.PROTOCOL_VERSION))
"""

from collections.abc import Mapping
from typing import (
    Any,
    Literal,
)

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    TextType,
    TranscriptionSpeaker,
)
from pipecat.metrics.metrics import (
    LLMTokenUsage,
    ProcessingMetricsData,
    STTUsageMetricsData,
    TTFAMetricsData,
    TTFATMetricsData,
    TTFBMetricsData,
    TTSUsageMetricsData,
)
from pipecat.pipeline.capabilities import BotCapabilities
from pipecat.utils.deprecation import deprecated

RTVIFileSourceType = Literal["bytes", "url"]
"""Source type for an RTVI ``send-file`` message.

Matches :data:`~pipecat.frames.frames.FileSourceType`: a file arrives either
as inline base64 bytes or as a URL, and both flow through to a
:class:`~pipecat.frames.frames.UserFileRawFrame` unresolved.
"""

# -- Constants --
PROTOCOL_VERSION = "2.6.0"

# -- Version compatibility --
# Any 1.x client is deprecated but still supported with the old bot-output format.
LEGACY_SUPPORTED_MAJOR = 1

MESSAGE_LABEL = "rtvi-ai"
MessageLiteral = Literal["rtvi-ai"]

# -- Base Message Structure --


class Message(BaseModel):
    """Base RTVI message structure.

    Represents the standard format for RTVI protocol messages.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: str
    id: str
    data: dict[str, Any] | None = None


# -- Client -> Pipecat messages.


class RawClientMessageData(BaseModel):
    """Data structure expected from client messages sent to the RTVI server.

    Parameters:
        t: The message's type, one of the application's own.
        d: The message's data, of the application's own.
    """

    t: str
    d: Any | None = None


class ClientMessage(BaseModel):
    """Cleansed data structure for client messages for handling."""

    msg_id: str
    type: str
    data: Any | None = None


class RawServerResponseData(BaseModel):
    """Data structure for server responses to client messages.

    Parameters:
        t: The ``t`` of the client message this answers.
        d: The answer's data, of the application's own.
    """

    t: str
    d: Any | None = None


class ServerResponse(BaseModel):
    """The RTVI-formatted message response from the server to the client.

    This message is used to respond to custom messages sent by the client.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["server-response"] = "server-response"
    id: str
    data: RawServerResponseData


class AboutClientData(BaseModel):
    """Data about the RTVI client.

    Contains information about the client, including which RTVI library it
    is using, what platform it is on and any additional details, if available.

    Parameters:
        library: The RTVI library the client uses, such as ``@pipecat-ai/client-js``.
        library_version: The version of that library.
        platform: The platform the client runs on, such as a browser or ``iOS``.
        platform_version: The platform's version.
        platform_details: Anything else the client says about its platform.
    """

    library: str
    library_version: str | None = None
    platform: str | None = None
    platform_version: str | None = None
    platform_details: Any | None = None


class ClientReadyData(BaseModel):
    """Data format of client ready messages.

    Contains the RTVI protocol version and client information.

    Parameters:
        version: The RTVI protocol version the client speaks, such as ``2.3.0``.
        about: Information about the client. A server receiving a ``client-ready``
            without it, or with an invalid one, still starts the session, as a
            client of an unknown library.
    """

    version: str
    about: AboutClientData


# -- Pipecat -> Client errors


class ErrorResponseData(BaseModel):
    """Data for an RTVI error response.

    Contains the error message to send back to the client.

    Parameters:
        error: What went wrong.
    """

    error: str


class ErrorResponse(BaseModel):
    """RTVI error response message.

    RTVI formatted error response message for relaying failed client requests.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["error-response"] = "error-response"
    id: str
    data: ErrorResponseData


class ErrorData(BaseModel):
    """Data for an RTVI error event.

    Contains error information including whether it's fatal.

    Parameters:
        error: What went wrong.
        fatal: Whether the bot stopped because of the error.
    """

    error: str
    fatal: bool


class Error(BaseModel):
    """RTVI error event message.

    RTVI formatted error message for relaying errors in the pipeline.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["error"] = "error"
    data: ErrorData


# -- Pipecat -> Client responses and messages.


class BotReadyData(BaseModel):
    """Data for bot ready notification.

    Contains protocol version and initial configuration.

    Parameters:
        version: The RTVI protocol version the bot speaks with this client.
        about: Information about the bot, such as the Pipecat library and version.
        capabilities: What the bot does in this session (media sent and received,
            metrics), so the client can show only the UI that applies. Added in
            protocol 2.2.0.
    """

    version: str
    about: Mapping[str, Any] | None = None
    capabilities: BotCapabilities | None = None


class BotReady(BaseModel):
    """Message indicating bot is ready for interaction.

    Sent after bot initialization is complete.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-ready"] = "bot-ready"
    id: str
    data: BotReadyData


@deprecated(
    "`LLMFunctionCallMessageData` is deprecated since 0.0.102 and will be removed in 2.0.0. "
    "Use `LLMFunctionCallInProgressMessageData` instead."
)
class LLMFunctionCallMessageData(BaseModel):
    """Data for LLM function call notification.

    Contains function call details including name, ID, and arguments.

    Parameters:
        function_name: Name of the function called.
        tool_call_id: Unique identifier of the call.
        args: Arguments passed to the function.

    .. deprecated:: 0.0.102
        Use :class:`LLMFunctionCallInProgressMessageData` instead. Will be removed in 2.0.0.
    """

    function_name: str
    tool_call_id: str
    args: Mapping[str, Any]


@deprecated(
    "`LLMFunctionCallMessage` is deprecated since 0.0.102 and will be removed in 2.0.0. "
    "Use `LLMFunctionCallInProgressMessage` instead."
)
class LLMFunctionCallMessage(BaseModel):
    """Message notifying of an LLM function call.

    Sent when the LLM makes a function call.

    .. deprecated:: 0.0.102
        Use :class:`LLMFunctionCallInProgressMessage` with the
        ``llm-function-call-in-progress`` event type instead. Will be removed in 2.0.0.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["llm-function-call"] = "llm-function-call"
    data: LLMFunctionCallMessageData


class SendTextOptions(BaseModel):
    """Options for sending text input to the LLM.

    Contains options for how the pipeline should process the text input.

    Parameters:
        run_immediately: Whether the bot responds to the text right away,
            interrupting itself if it is speaking. When false, the text waits in
            the conversation for the bot's next response.
        audio_response: Whether the bot speaks its response. When false, the
            response is text only.
    """

    run_immediately: bool = True
    audio_response: bool = True


class SendTextData(BaseModel):
    """Data format for sending text input to the LLM.

    Contains the text content to send and any options for how the pipeline should process it.

    Parameters:
        content: The text.
        options: How the bot handles the text.
    """

    content: str
    options: SendTextOptions | None = None


class FileSource(BaseModel):
    """Base class for RTVI file sources."""

    type: RTVIFileSourceType


class FileBytes(FileSource):
    """File source as base64-encoded bytes.

    Parameters:
        type: Always ``"bytes"``.
        bytes: The file's content, base64-encoded.
        width: For an image, its width in pixels.
        height: For an image, its height in pixels.
    """

    type: RTVIFileSourceType = "bytes"
    bytes: str
    width: int | None = None
    height: int | None = None


class FileUrl(FileSource):
    """File source as a URL.

    Parameters:
        type: Always ``"url"``.
        url: The file's URL: whatever the ``POST /files`` upload endpoint
            returned (``pipecat:<id>`` with the default local storage, or a
            URL minted by a custom storage backend), a cloud-storage URI
            (``s3://``, ``gs://``), or a plain ``http(s)`` URL. The URL is
            resolved at completion time: the LLM provider fetches it itself
            when it can (public URLs, its own cloud IAM), and otherwise the
            LLM service's :class:`~pipecat.utils.file_resolver.FileResolver`
            downloads the bytes and inlines them.
    """

    type: RTVIFileSourceType = "url"
    url: str


class File(BaseModel):
    """File data structure for RTVI file sending.

    Parameters:
        format: The file's MIME type, such as ``application/pdf`` or ``image/png``.
        name: The file's name.
        source: Where the file's content is: its bytes, or a URL.
    """

    format: str
    name: str | None = None
    source: FileBytes | FileUrl


class SendFileOptions(BaseModel):
    """Options for sending a file to the LLM.

    Parameters:
        run_immediately: Whether the bot responds to the file right away,
            interrupting itself if it is speaking. When false, the file waits in
            the conversation for the bot's next response.
        audio_response: Whether the bot speaks its response. When false, the
            response is text only.
        custom_options: Options for the LLM provider, such as OpenAI's ``detail``
            or Bedrock's ``citations``.
    """

    run_immediately: bool = True
    audio_response: bool = True
    custom_options: dict | None = None


class SendFileData(BaseModel):
    """Data format for sending a file to the LLM.

    Contains the information of the file to send and any options for how the pipeline should process it.

    Parameters:
        content: Text that goes with the file, such as a question about it.
        file: The file.
        options: How the bot handles the file.
    """

    content: str
    file: File
    options: SendFileOptions | None = None


class DTMFInputData(BaseModel):
    """Data format for DTMF keypresses sent from the client.

    Carries one or more keypad entries (``0``-``9``, ``*``, ``#``), delivered
    in order, so the bot's DTMF handling (e.g. a ``DTMFAggregator``) sees them
    exactly as a telephony transport would deliver rapid keypresses.

    Protocol 2.1.0 replaced the single ``button`` field with ``buttons``.

    Parameters:
        buttons: The keys pressed, in order: ``0``-``9``, ``*`` or ``#``.
    """

    buttons: list[KeypadEntry] = Field(min_length=1)


class RawAudioData(BaseModel):
    """Data format for a ``raw-audio`` message: one chunk of the user's audio.

    Parameters:
        base64Audio: 16-bit PCM audio, base64-encoded.
        sampleRate: The audio's sample rate, in Hz.
        numChannels: The audio's number of channels.
    """

    base64Audio: str
    sampleRate: int
    numChannels: int


class RawAudioBatchData(BaseModel):
    """Data format for a ``raw-audio-batch`` message: several chunks of the user's audio.

    Parameters:
        base64AudioBatch: Chunks of 16-bit PCM audio, each base64-encoded, in order.
        sampleRate: The audio's sample rate, in Hz.
        numChannels: The audio's number of channels.
    """

    base64AudioBatch: list[str]
    sampleRate: int
    numChannels: int


class LLMFunctionCallStartMessageData(BaseModel):
    """Data for LLM function call start notification.

    Contains the function name being called. Fields may be omitted based on
    the configured function_call_report_level for security.

    Parameters:
        function_name: Name of the function called.
    """

    function_name: str | None = None


class LLMFunctionCallStartMessage(BaseModel):
    """Message notifying that an LLM function call has started.

    Sent when the LLM begins a function call.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["llm-function-call-started"] = "llm-function-call-started"
    data: LLMFunctionCallStartMessageData


class LLMFunctionCallResultData(BaseModel):
    """Data for LLM function call result.

    Contains function call details and either the function's result or an
    error describing why execution failed on the client.

    Parameters:
        function_name: Name of the function called.
        tool_call_id: Unique identifier of the call, as the server reported it.
        arguments: Arguments the function was called with.
        result: What the function returned, when execution succeeded.
        error: Error message describing why execution failed on the client.
    """

    function_name: str
    tool_call_id: str
    arguments: dict
    result: dict | str | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _require_result_or_error(self) -> "LLMFunctionCallResultData":
        if self.result is None and self.error is None:
            raise ValueError("Either 'result' or 'error' must be provided")
        return self


class LLMFunctionCallInProgressMessageData(BaseModel):
    """Data for LLM function call in-progress notification.

    Contains function call details including name, ID, and arguments.
    Fields may be omitted based on the configured function_call_report_level for security.

    Parameters:
        tool_call_id: Unique identifier of the call.
        function_name: Name of the function called.
        arguments: Arguments passed to the function.
        client_function: True when the client is expected to execute the
            function and answer with ``llm-function-call-result``. Omitted for
            server-side calls.
    """

    tool_call_id: str
    function_name: str | None = None
    arguments: Mapping[str, Any] | None = None
    client_function: bool | None = None


class LLMFunctionCallInProgressMessage(BaseModel):
    """Message notifying that an LLM function call is in progress.

    Sent when the LLM function call execution begins.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["llm-function-call-in-progress"] = "llm-function-call-in-progress"
    data: LLMFunctionCallInProgressMessageData


class LLMFunctionCallStoppedMessageData(BaseModel):
    """Data for LLM function call stopped notification.

    Contains details about the function call that stopped, including
    whether it was cancelled or completed with a result.
    Fields may be omitted based on the configured function_call_report_level for security.

    Parameters:
        tool_call_id: Unique identifier of the call.
        cancelled: Whether the call was cancelled rather than completed.
        function_name: Name of the function called.
        result: The result, when the call completed with one.
    """

    tool_call_id: str
    cancelled: bool
    function_name: str | None = None
    result: Any | None = None


class LLMFunctionCallStoppedMessage(BaseModel):
    """Message notifying that an LLM function call has stopped.

    Sent when a function call completes (with result) or is cancelled.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["llm-function-call-stopped"] = "llm-function-call-stopped"
    data: LLMFunctionCallStoppedMessageData


class BotLLMStartedMessage(BaseModel):
    """Message indicating bot LLM processing has started."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-llm-started"] = "bot-llm-started"


class BotLLMStoppedMessage(BaseModel):
    """Message indicating bot LLM processing has stopped."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-llm-stopped"] = "bot-llm-stopped"


class BotTTSStartedMessage(BaseModel):
    """Message indicating bot TTS processing has started."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-tts-started"] = "bot-tts-started"


class BotTTSStoppedMessage(BaseModel):
    """Message indicating bot TTS processing has stopped."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-tts-stopped"] = "bot-tts-stopped"


class TextMessageData(BaseModel):
    """Data for text-based RTVI messages.

    Parameters:
        text: The text.
    """

    text: str


SpokenStatus = Literal["new", "in-progress", "completed"] | None


class SpokenProgressData(BaseModel):
    """Word-level TTS progress within a spoken segment.

    Parameters:
        accumulated_text: Text already spoken in this segment, including the current word.
        remaining_text: Text not yet spoken in this segment.
    """

    accumulated_text: str
    remaining_text: str


class BotOutputTransformResult(BaseModel):
    """Return type for bot output transform functions.

    Parameters:
        text: The transformed full text of the segment.
        accumulated_text: Transformed spoken-so-far portion. Only populated
            when the transform is called from a progress context.
        remaining_text: Transformed not-yet-spoken portion. Only populated
            when the transform is called from a progress context.
    """

    text: str
    accumulated_text: str | None = None
    remaining_text: str | None = None


class BotOutputMessageData(TextMessageData):
    """Data for bot output RTVI messages.

    Extends TextMessageData to include metadata about the output.

    This class supports both protocol v1 (1.4.x) and v2 (2.0.0+) clients. The
    observer populates different field subsets depending on the negotiated version;
    ``send_rtvi_message`` serialises with ``exclude_none=True`` so each client
    only sees the fields relevant to its version.

    Parameters:
        text: The text.
        output_type: What form the text is in (e.g., sentence, code, etc.).
        text_type: What form the text is in, always the same as ``output_type``.

            .. deprecated:: 1.14.0
                Use ``output_type`` instead.
                Will be removed in 2.0.0.

        aggregated_by: What form the text is in, always the same as ``output_type``.

            .. deprecated:: 1.13.0
                Use ``output_type`` instead.
                Will be removed in 2.0.0.

        segment_id: Identifies the segment the text belongs to; every message
            about one segment, such as its spoken progress, carries the same id.
        spoken: **(v1 only)** Whether the text has been spoken by TTS.
        will_be_spoken: **(v2+)** Whether the text will be spoken by TTS.
        spoken_status: **(v2+)** Lifecycle status of the segment: ``"new"`` on
            its first message, the only one for text that isn't spoken;
            ``"in-progress"`` as each of its words is spoken, for TTS services
            with word timestamps; ``"completed"`` once its last word is spoken.
        spoken_progress: **(v2+)** Accumulated / remaining text breakdown.
            Present when ``will_be_spoken`` is ``True``.
        delivery: **(2.3.0+)** The delivery of the text just spoken, by its
            universal names, such as ``["warm", "emphasis"]``, empty for the
            voice's baseline. They change within a segment where its delivery
            does, so a segment's ``"new"`` message has none. Present in
            expressive conversation (alpha).
        speaker: **(2.5.0+)** Who says the text, when the bot speaks with
            several voices, such as two podcast hosts: their name, and their
            place among the bot's voices, numbered from 1. Every message about
            one segment carries the same speaker.
    """

    output_type: TextType | str
    text_type: TextType | str | None = None
    aggregated_by: TextType | str | None = None
    segment_id: int | None = None
    # v1 field (protocol 1.4.x)
    spoken: bool | None = None
    # v2 fields (protocol 2.0.0+)
    will_be_spoken: bool | None = None
    spoken_status: SpokenStatus | None = None
    spoken_progress: SpokenProgressData | None = None
    delivery: list[str] | None = None
    speaker: TranscriptionSpeaker | None = None

    @model_validator(mode="before")
    @classmethod
    def _sync_output_type(cls, data: Any) -> Any:
        """Fill whichever of ``output_type`` and its deprecated names are missing."""
        if isinstance(data, dict):
            names = ("output_type", "text_type", "aggregated_by")
            given = [data[name] for name in names if name in data]
            if given:
                data = {**dict.fromkeys(names, given[0]), **data}
        return data


class BotOutputMessage(BaseModel):
    """Message containing bot output text.

    An event meant to holistically represent what the bot is outputting,
    along with metadata about the output and if it has been spoken.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-output"] = "bot-output"
    data: BotOutputMessageData


class BotTranscriptionMessage(BaseModel):
    """Message containing bot transcription text.

    Sent when the bot's speech is transcribed.

    .. deprecated:: 1.17.0
        Use :class:`BotOutputMessage` instead. Will be removed in 2.0.0.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-transcription"] = "bot-transcription"
    data: TextMessageData


class BotLLMTextMessage(BaseModel):
    """Message containing bot LLM text output.

    Sent when the bot's LLM generates text.

    .. deprecated:: 1.13.0
        Use :class:`LLMRawTextMessage` instead. Will be removed in 2.0.0.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-llm-text"] = "bot-llm-text"
    data: TextMessageData


class BotLLMMarkerMessageData(BaseModel):
    """Data for a bot LLM marker message.

    Parameters:
        text: The marker as the LLM produced it; empty when the response
            carried none.
        kind: What the marker means, such as ``complete``, ``short`` or ``long``
            for the markers that say whether the user's turn was complete,
            ``silent`` for a reply dropped as the wait-reassurance silent mark,
            or ``None`` when it means nothing the server knows.
        raw: The response's text as the LLM produced it, markers included.
        markers: Every marker the emitter recognizes.
    """

    text: str
    kind: str | None = None
    raw: str = ""
    markers: list[str] = Field(default_factory=list)


class BotLLMMarkerMessage(BaseModel):
    """Message reporting the sideband marker the bot's LLM emitted in a response.

    A marker is structured assistant output kept out of the spoken text, such
    as the turn-completion markers of ``filter_incomplete_user_turns``. Sent
    once per response, when it ends, and only when the observer's
    ``bot_llm_marker_enabled`` is on.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-llm-marker"] = "bot-llm-marker"
    data: BotLLMMarkerMessageData


class BotTTSTextMessage(BaseModel):
    """Message containing bot TTS text output.

    Sent when text is being processed by TTS.

    .. deprecated:: 1.13.0
        Use :class:`TTSRawTextMessage` instead. Will be removed in 2.0.0.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-tts-text"] = "bot-tts-text"
    data: TextMessageData


@deprecated(
    "`AudioMessageData` is deprecated since 1.17.0 and will be removed in 2.0.0. No replacement."
)
class AudioMessageData(BaseModel):
    """Data for audio-based RTVI messages.

    Contains audio data and metadata.

    .. deprecated:: 1.17.0
        No replacement. Will be removed in 2.0.0.
    """

    audio: str
    sample_rate: int
    num_channels: int


@deprecated(
    "`BotTTSAudioMessage` is deprecated since 1.17.0 and will be removed in 2.0.0. No replacement."
)
class BotTTSAudioMessage(BaseModel):
    """Message containing bot TTS audio output.

    The server never sends it: the bot's audio reaches the client through the
    transport.

    .. deprecated:: 1.17.0
        No replacement. Will be removed in 2.0.0.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-tts-audio"] = "bot-tts-audio"
    data: AudioMessageData


class UserTranscriptionMessageData(BaseModel):
    """Data for user transcription messages.

    Contains transcription text and metadata.

    Parameters:
        text: The transcribed text.
        user_id: Identifier for the user who spoke.
        timestamp: When the user said it.
        final: Whether the transcription is final, as opposed to interim.

    .. deprecated:: 1.13.0
        Use :class:`STTRawTextMessageData` instead. Will be removed in 2.0.0.
    """

    text: str
    user_id: str
    timestamp: str
    final: bool


class UserTranscriptionMessage(BaseModel):
    """Message containing user transcription.

    Sent when user speech is transcribed.

    .. deprecated:: 1.13.0
        Use :class:`STTRawTextMessage` instead, or :class:`UserInputMessage` for what
        the user said. Will be removed in 2.0.0.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["user-transcription"] = "user-transcription"
    data: UserTranscriptionMessageData


UserInputType = Literal["transcription", "chat", "backchannel"]


class UserPerceptionLabel(BaseModel):
    """A label of a perception signal, with how sure the reading is.

    Parameters:
        label: The label, such as ``"frustrated"``.
        confidence: How sure the reading is, from 0 to 1.
    """

    label: str
    confidence: float


class UserPerceptionSignal(BaseModel):
    """One signal of a reading of how the user spoke.

    Parameters:
        name: What is read, such as ``"tone"``.
        labels: The likeliest labels, likeliest first, for a signal read as labels.
        value: The measure, for a signal read as a value.
    """

    name: str
    labels: list[UserPerceptionLabel] = []
    value: float | None = None


class UserInputMessageData(BaseModel):
    """Data for user input messages.

    Parameters:
        text: What the user said or typed.
        input_type: What kind of input it is: ``"transcription"`` for speech
            transcribed by the STT, ``"chat"`` for text the client sent, or
            ``"backchannel"`` for a short acknowledgment the user said while the
            bot talks, such as "mhm".
        timestamp: When the user said or sent it.
        final: Whether the text is final. Only an interim transcription isn't.
        user_id: Identifier for the user who spoke or typed. For chat, set only
            when the transport knows the sender, such as Daily and LiveKit.
        msg_id: For chat, the id of the client's ``send-text`` message.
        perception: For a transcription, how the user said it, when the STT
            service reports a reading with it. Part of expressive conversation
            (alpha).
        speaker: For a transcription, who said it, when the STT service's
            diarization tells speakers apart.
    """

    text: str
    input_type: UserInputType
    timestamp: str
    final: bool
    user_id: str | None = None
    msg_id: str | None = None
    perception: list[UserPerceptionSignal] | None = None
    speaker: TranscriptionSpeaker | None = None


class UserInputMessage(BaseModel):
    """Message containing what the user said or typed.

    The user's counterpart of ``bot-output``. A backchannel doesn't interrupt the
    bot or reach the LLM.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["user-input"] = "user-input"
    data: UserInputMessageData


class UserLLMTextMessage(BaseModel):
    """Message containing user text input for LLM.

    Sent when user text is processed by the LLM.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["user-llm-text"] = "user-llm-text"
    data: TextMessageData


class STTRawTextMessageData(BaseModel):
    """Data for STT raw text messages.

    Parameters:
        text: The transcribed text.
        user_id: Identifier for the user who spoke.
        timestamp: When the user said it.
        final: Whether the transcription is final, as opposed to interim.
        speaker: Who said it, when the STT service's diarization tells speakers
            apart.
    """

    text: str
    user_id: str
    timestamp: str
    final: bool
    speaker: TranscriptionSpeaker | None = None


class STTRawTextMessage(BaseModel):
    """Message reporting a transcription as the STT produced it, interim ones included."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["stt-raw-text"] = "stt-raw-text"
    data: STTRawTextMessageData


class LLMRawTextMessage(BaseModel):
    """Message reporting a chunk of text as the LLM streamed it."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["llm-raw-text"] = "llm-raw-text"
    data: TextMessageData


class TTSRawTextMessage(BaseModel):
    """Message reporting text the TTS speaks, as it is spoken."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["tts-raw-text"] = "tts-raw-text"
    data: TextMessageData


class UserStartedSpeakingMessage(BaseModel):
    """Message indicating user has started speaking."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["user-started-speaking"] = "user-started-speaking"


class UserStoppedSpeakingMessage(BaseModel):
    """Message indicating user has stopped speaking."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["user-stopped-speaking"] = "user-stopped-speaking"


class VADUserStartedSpeakingMessage(BaseModel):
    """Message indicating VAD detected the user started speaking.

    Raw VAD signal, emitted independently of turn finalization (unlike
    ``user-started-speaking``, which a turn strategy may gate or defer).
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["vad-user-started-speaking"] = "vad-user-started-speaking"


class VADUserStoppedSpeakingMessage(BaseModel):
    """Message indicating VAD detected the user stopped speaking.

    Raw VAD signal, emitted independently of turn finalization (unlike
    ``user-stopped-speaking``, which a turn strategy may gate or defer).
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["vad-user-stopped-speaking"] = "vad-user-stopped-speaking"


class UserMuteStartedMessage(BaseModel):
    """Message indicating user has been muted."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["user-mute-started"] = "user-mute-started"


class UserMuteStoppedMessage(BaseModel):
    """Message indicating user has been unmuted."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["user-mute-stopped"] = "user-mute-stopped"


class BotStartedSpeakingMessage(BaseModel):
    """Message indicating bot has started speaking."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-started-speaking"] = "bot-started-speaking"


class BotStoppedSpeakingMessage(BaseModel):
    """Message indicating bot has stopped speaking."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-stopped-speaking"] = "bot-stopped-speaking"


class BotInterruptedMessage(BaseModel):
    """Message indicating the bot was interrupted and its in-flight output cut off.

    Fires for any pipeline interruption — a VAD-detected user barge-in or a
    programmatic interrupt (e.g. ``send-text`` with ``run_immediately``) — so a
    client can drop whatever the bot was mid-saying.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-interrupted"] = "bot-interrupted"


class MetricsMessageData(BaseModel):
    """Data for a metrics message: the metrics the bot's services reported.

    Each kind of metric is a list with one entry per report, and a kind no
    service reported is left out. :class:`MetricsMessage` carries it as a
    plain mapping; this model describes its shape for the RTVI specification.

    Parameters:
        processing: How long each service took to process, in seconds.
        ttfb: Each service's time to first byte, in seconds.
        ttfa: Each TTS service's time to first audio: its time to first byte plus
            any silence before the first audible sample.
        ttfat: Each LLM service's time to first answer token: its time to first
            byte plus any reasoning it streamed first.
        tokens: The tokens each LLM call used.
        stt_usage: How much audio each STT service received.
        characters: How many characters each TTS service spoke.
    """

    processing: list[ProcessingMetricsData] | None = None
    ttfb: list[TTFBMetricsData] | None = None
    ttfa: list[TTFAMetricsData] | None = None
    ttfat: list[TTFATMetricsData] | None = None
    tokens: list[LLMTokenUsage] | None = None
    stt_usage: list[STTUsageMetricsData] | None = None
    characters: list[TTSUsageMetricsData] | None = None


class MetricsMessage(BaseModel):
    """Message containing performance metrics.

    Sent to provide performance and usage metrics.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["metrics"] = "metrics"
    data: Mapping[str, Any]


class ServerMessage(BaseModel):
    """Generic server message.

    Used for custom server-to-client messages.

    Parameters:
        data: The application's own data, any JSON value, as the bot's application
            sent it.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["server-message"] = "server-message"
    data: Any


class FlowNodeEnteredMessageData(BaseModel):
    """Data format for a conversation flow entering a node.

    Parameters:
        node: The name of the node the flow entered. A node of a subflow is named
            ``<parent>.<node>``.
        previous_node: The name of the node the flow left. Absent for the flow's
            first node.
        function: The name of the function whose call moved the flow to this
            node. Absent when the bot set the node itself.
        metadata: The entered node's metadata, a JSON object of the application's
            own. Absent when the node has none.
        function_metadata: The metadata of ``function``, a JSON object of the
            application's own. Absent when the function has none.
        parent: When the node belongs to a subflow, the name of the node that runs
            the subflow. Absent otherwise.
    """

    node: str
    previous_node: str | None = None
    function: str | None = None
    metadata: dict[str, Any] | None = None
    function_metadata: dict[str, Any] | None = None
    parent: str | None = None


class FlowNodeEnteredMessage(BaseModel):
    """Message indicating that the bot's conversation flow entered a node."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["flow-node-entered"] = "flow-node-entered"
    data: FlowNodeEnteredMessageData


class AudioLevelMessageData(BaseModel):
    """Data format for sending audio levels.

    Parameters:
        value: How loud the audio is, from 0 (quiet) to 1 (loud).
    """

    value: float


class UserAudioLevelMessage(BaseModel):
    """Message indicating user audio level."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["user-audio-level"] = "user-audio-level"
    data: AudioLevelMessageData


class BotAudioLevelMessage(BaseModel):
    """Message indicating bot audio level."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["bot-audio-level"] = "bot-audio-level"
    data: AudioLevelMessageData


class SystemLogMessage(BaseModel):
    """Message including a system log."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["system-log"] = "system-log"
    data: TextMessageData


# -- UI Worker Protocol ------------------------------------------------------
#
# A structured RTVI message vocabulary that lets server-side workers
# observe and drive a GUI app on the client side. The protocol covers
# five first-class RTVI message types:
#
#   ui-event         client-to-server event message
#   ui-command       server-to-client command message
#   ui-snapshot      client-to-server accessibility snapshot
#   ui-cancel-job-group   client-to-server cancellation request
#   ui-job-group          server-to-client job-group lifecycle envelope
#
# This section is data only (constants and payload models, no
# behavior). ``pipecat.workers.ui.UIWorker`` builds the higher-level
# abstractions on top, and single-LLM Pipecat apps can target the same
# wire format directly via custom tools that emit typed RTVI messages
# with these types. The matching client-side implementation lives in
# ``@pipecat-ai/client-js`` and ``@pipecat-ai/client-react``.

# The wire-format ``type`` strings (``"ui-event"``, ``"ui-command"``,
# ``"ui-snapshot"``, ``"ui-cancel-job-group"``, ``"ui-job-group"``) are pinned
# as ``Literal[...]`` field defaults on the corresponding ``*Message``
# pydantic class below, matching the convention used for every other
# RTVI message type in this module.

# Each ``ui-job-group`` envelope carries a ``kind`` field that the client's
# reducer dispatches on. The four kinds form the lifecycle of a
# user-facing job group:
#
#   group_started → job_update* → job_completed × N → group_completed
#
# where N is the number of workers in the group. The kind strings are
# pinned as ``Literal[...]`` defaults on the matching ``UIJob*Data``
# class below.


# -- UI envelope data classes --


class UIEventData(BaseModel):
    """Inner ``data`` for a ``ui-event`` message.

    Parameters:
        event: App-defined event.
        payload: App-defined payload, schemaless by design.
    """

    event: str
    payload: Any | None = None


class UICommandData(BaseModel):
    """Inner ``data`` for a ``ui-command`` message.

    Parameters:
        command: App-defined command.
        payload: App-defined payload, a JSON object.
    """

    command: str
    payload: Any | None = None


class A11yNode(BaseModel):
    """One node in the UI accessibility snapshot tree.

    Mirrors the client-side ``A11yNode`` wire shape. Extra fields are
    allowed so clients can add platform-specific or future metadata
    without breaking older servers.

    Parameters:
        ref: Stable client-assigned element reference.
        role: ARIA-style role for the node.
        name: Optional accessible name.
        value: Optional current value for inputs/progress/etc.
        state: Optional short state tags (e.g. ``"focused"``,
            ``"disabled"``, ``"offscreen"``).
        level: Optional heading level.
        colcount: Optional column count for grid-like containers.
        rowcount: Optional row count for grid-like containers.
        children: Optional child nodes.
    """

    model_config = ConfigDict(extra="allow")

    ref: str
    role: str
    name: str | None = None
    value: str | None = None
    state: list[str] | None = None
    level: int | None = None
    colcount: int | None = None
    rowcount: int | None = None
    children: list["A11yNode"] | None = None


class A11ySelection(BaseModel):
    """The user's current text selection in the UI snapshot.

    Extra fields are allowed for forward compatibility with client
    snapshot additions.

    Parameters:
        ref: Ref of the element that carries the selection.
        text: Selected text.
        start_offset: Optional selection start offset.
        end_offset: Optional selection end offset.
    """

    model_config = ConfigDict(extra="allow")

    ref: str
    text: str
    start_offset: int | None = None
    end_offset: int | None = None


class A11ySnapshot(BaseModel):
    """Client accessibility snapshot sent in a ``ui-snapshot`` message.

    Mirrors the client-side ``A11ySnapshot`` wire shape. Extra fields
    are allowed so clients can add compatible metadata over time.

    Parameters:
        root: Root accessibility node.
        captured_at: Client-side epoch milliseconds when captured.
        selection: Optional current text selection.
    """

    model_config = ConfigDict(extra="allow")

    root: A11yNode
    captured_at: int
    selection: A11ySelection | None = None


class UISnapshotData(BaseModel):
    """Inner ``data`` for a ``ui-snapshot`` message.

    The accessibility snapshot tree mirrors the client-side
    ``A11ySnapshot`` wire shape and is kept forward-compatible by
    allowing extra fields on the snapshot models.

    Parameters:
        tree: The serialized accessibility tree.
    """

    tree: A11ySnapshot


class UICancelJobGroupData(BaseModel):
    """Inner ``data`` for a ``ui-cancel-job-group`` message.

    Parameters:
        job_id: The job group id the client wants cancelled.
        reason: Optional human-readable reason.
    """

    job_id: str
    reason: str | None = None


class UIJobGroupStartedData(BaseModel):
    """``data`` for a ``ui-job-group`` envelope with kind ``group_started``.

    Parameters:
        kind: Always ``"group_started"``.
        job_id: Shared job-group identifier for the group.
        workers: Names of the workers the work was dispatched to.
        label: Optional human-readable label for the group.
        cancellable: Whether the client may request cancellation.
        at: Epoch milliseconds when the group started.
    """

    kind: Literal["group_started"] = "group_started"
    job_id: str
    workers: list[str] | None = None
    label: str | None = None
    cancellable: bool = True
    at: int = 0


class UIJobUpdateData(BaseModel):
    """``data`` for a ``ui-job-group`` envelope with kind ``job_update``.

    Parameters:
        kind: Always ``"job_update"``.
        job_id: The shared job-group identifier.
        worker_name: The worker that produced the update.
        data: The worker's update payload, forwarded verbatim.
        at: Epoch milliseconds when the update was emitted.
    """

    kind: Literal["job_update"] = "job_update"
    job_id: str
    worker_name: str
    data: Any | None = None
    at: int = 0


class UIJobCompletedData(BaseModel):
    """``data`` for a ``ui-job-group`` envelope with kind ``job_completed``.

    Parameters:
        kind: Always ``"job_completed"``.
        job_id: The shared job-group identifier.
        worker_name: The worker that produced the response.
        status: Completion status string.
        response: The worker's response payload.
        at: Epoch milliseconds when the response was received.
    """

    kind: Literal["job_completed"] = "job_completed"
    job_id: str
    worker_name: str
    status: str
    response: Any | None = None
    at: int = 0


class UIJobGroupCompletedData(BaseModel):
    """``data`` for a ``ui-job-group`` envelope with kind ``group_completed``.

    Parameters:
        kind: Always ``"group_completed"``.
        job_id: The shared job-group identifier.
        at: Epoch milliseconds when the group completed.
    """

    kind: Literal["group_completed"] = "group_completed"
    job_id: str
    at: int = 0


#: Discriminated union over the four job-group lifecycle data shapes,
#: keyed by the ``kind`` field.
UIJobGroupData = (
    UIJobGroupStartedData | UIJobUpdateData | UIJobCompletedData | UIJobGroupCompletedData
)


# -- UI envelope message classes --


class UIEventMessage(BaseModel):
    """RTVI ``ui-event`` message (client → server)."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["ui-event"] = "ui-event"
    id: str
    data: UIEventData


class UICommandMessage(BaseModel):
    """RTVI ``ui-command`` message (server → client)."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["ui-command"] = "ui-command"
    data: UICommandData


class UISnapshotMessage(BaseModel):
    """RTVI ``ui-snapshot`` message (client → server)."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["ui-snapshot"] = "ui-snapshot"
    id: str
    data: UISnapshotData


class UICancelJobGroupMessage(BaseModel):
    """RTVI ``ui-cancel-job-group`` message (client → server)."""

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["ui-cancel-job-group"] = "ui-cancel-job-group"
    id: str
    data: UICancelJobGroupData


class UIJobGroupMessage(BaseModel):
    """RTVI ``ui-job-group`` message (server → client).

    The ``data`` field is one of the four job-group lifecycle
    discriminated by the ``kind`` field.
    """

    label: MessageLiteral = MESSAGE_LABEL
    type: Literal["ui-job-group"] = "ui-job-group"
    data: UIJobGroupData


# -- UI command payloads --
#
# These models describe commands that have matching default React
# handlers in ``@pipecat-ai/client-react``'s ``standardHandlers``.
# Apps can use them as-is, override the client handler to customize
# rendering, or ignore them entirely and define their own command
# names.
#
# Server-side helpers that send commands accept these models directly.
# ``BaseModel.model_dump()`` converts them to the plain-dict shape
# that travels over the wire.


class Toast(BaseModel):
    """A transient notification surface shown on the client.

    Parameters:
        title: Required headline.
        subtitle: Optional second line beneath the title.
        description: Optional body text.
        image_url: Optional leading image.
        duration_ms: Optional dismiss timer. Client default applies
            when None.
    """

    title: str
    subtitle: str | None = None
    description: str | None = None
    image_url: str | None = None
    duration_ms: int | None = None


class Navigate(BaseModel):
    """Client-side navigation to a named view.

    Parameters:
        view: App-defined view name (route, screen id, tab key, etc.).
        params: Optional view-specific parameters.
    """

    view: str
    params: dict | None = None


class ScrollTo(BaseModel):
    """Scroll a target element into view.

    The client resolves the target by ``ref`` first (a snapshot ref
    like ``"e42"`` assigned by the a11y walker), then falls back to
    ``target_id`` (``document.getElementById``). Supply whichever you
    have; ``ref`` is the normal choice when acting on a node from
    ``<ui_state>``.

    Parameters:
        ref: Snapshot ref from ``<ui_state>``.
        target_id: Element id registered on the client.
        behavior: Optional scroll behavior hint. Typical values:
            ``"smooth"`` or ``"instant"``. Clients may ignore.
    """

    ref: str | None = None
    target_id: str | None = None
    behavior: str | None = None


class Highlight(BaseModel):
    """Briefly emphasize a target element (flash, glow, pulse).

    Parameters:
        ref: Snapshot ref from ``<ui_state>``.
        target_id: Element id registered on the client.
        duration_ms: Optional highlight duration. Client default
            applies when None.
    """

    ref: str | None = None
    target_id: str | None = None
    duration_ms: int | None = None


class Focus(BaseModel):
    """Move input focus to a target element.

    Parameters:
        ref: Snapshot ref from ``<ui_state>``.
        target_id: Element id registered on the client.
    """

    ref: str | None = None
    target_id: str | None = None


class Click(BaseModel):
    """Click an element on the client.

    Closes the form-fill loop for non-text inputs (checkboxes, radios)
    and exposes the rest of the action vocabulary (submit buttons,
    links, app-specific clickable nodes). The standard handler
    silently no-ops on ``disabled`` targets so the worker can't bypass
    UI affordances the user is meant to control.

    For native ``<select>``, prefer ``SetInputValue`` (clicking
    options doesn't reliably change the selection); for custom
    comboboxes (ARIA listbox + popup), apps wire their own command
    matching the library's interaction model.

    Parameters:
        ref: Snapshot ref from ``<ui_state>``.
        target_id: Element id registered on the client. Used as a
            fallback when ``ref`` is not set or has gone stale.
    """

    ref: str | None = None
    target_id: str | None = None


class SetInputValue(BaseModel):
    """Write a value into a text input or textarea on the client.

    Use this for form-filling: the worker has decided what should go
    into a field (clarifying answer, tax form entry, etc.) and asks
    the client to populate it. With ``replace=True`` (the default),
    the existing value is overwritten; with ``replace=False`` the
    value is appended.

    The standard handler silently no-ops on ``disabled``, ``readonly``,
    and ``<input type="hidden">`` targets so the worker can't write
    into fields the user can't.

    Parameters:
        value: The text to write.
        ref: Snapshot ref from ``<ui_state>``. Typically the ref of
            an ``<input>`` or ``<textarea>``.
        target_id: Element id registered on the client. Used as a
            fallback when ``ref`` is not set or has gone stale.
        replace: When True (the default), overwrite the current
            value. When False, append to it.
    """

    value: str = ""
    ref: str | None = None
    target_id: str | None = None
    replace: bool = True


class SelectText(BaseModel):
    """Select text on the page so the user can see what the worker means.

    Mirror of the ``selection`` field surfaced in the snapshot. Use
    this to point the user's attention at a specific paragraph or
    range after the worker has decided what it's referring to.

    With ``start_offset`` and ``end_offset`` omitted, the entire
    target's text content is selected (``Range.selectNodeContents``
    for document elements; ``el.select()`` for ``<input>`` /
    ``<textarea>``).

    Parameters:
        ref: Snapshot ref from ``<ui_state>``. Typically the ref of
            a paragraph or input element.
        target_id: Element id registered on the client. Used as a
            fallback when ``ref`` is not set or has gone stale.
        start_offset: Character offset within the target's text
            where the selection should start. For ``<input>`` and
            ``<textarea>`` this is the value offset; for document
            elements it is computed against the concatenation of
            descendant text nodes in document order.
        end_offset: End character offset, exclusive. Same coordinate
            system as ``start_offset``.
    """

    ref: str | None = None
    target_id: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None


STANDARD_UI_COMMANDS: dict[str, type[BaseModel]] = {
    "toast": Toast,
    "navigate": Navigate,
    "scroll_to": ScrollTo,
    "highlight": Highlight,
    "focus": Focus,
    "click": Click,
    "set_input_value": SetInputValue,
    "select_text": SelectText,
}
"""The standard ``ui-command`` commands, by name, and the payload each carries.

``@pipecat-ai/client-react`` has a default handler for each of them.
"""
