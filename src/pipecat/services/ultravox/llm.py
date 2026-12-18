#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Ultravox Realtime API service implementation.

This module provides real-time conversational AI capabilities using Ultravox's
Realtime API, supporting both text and audio modalities with
voice transcription, streaming responses, and tool usage.
"""

import asyncio
import datetime
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp
from loguru import logger
from pydantic import BaseModel, Field
from typing_extensions import override
from websockets.asyncio import client as websocket_client
from websockets.exceptions import ConnectionClosed

from pipecat.adapters.llm.schemas.direct_function import DirectFunction
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InputTextRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMContextRealtimePreSeedFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
    LLMServiceKind,
    LLMServiceMetadataFrame,
    LLMTextFrame,
    StartFrame,
    TextType,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserAudioRawFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    standard_message_text,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService, LLMWithBackendRole
from pipecat.services.realtime_context_sync import RealtimeContextSync
from pipecat.services.settings import LLMSettings
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_realtime_llm
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

# Result shipped as the client_tool_result when we see an async-tool
# "started" message — i.e. when an async-registered function call
# (cancel_on_interruption=False) is invoked. Sending it immediately
# unfreezes the conversation so the model can keep talking while the
# real tool runs; the actual result is injected later as user-side text
# once the tool finishes.
_ASYNC_TOOL_STARTED_RESULT = (
    "The actual result for this tool call is not yet ready. A follow-up "
    "message will arrive shortly with the actual result. In the meantime, "
    "keep the conversation going naturally."
)

# Template for the user-side text we inject when the async-tool "final"
# message arrives. Bracketed framing helps the model treat this as a
# tool-result update rather than fresh user input.
_ASYNC_TOOL_FINAL_RESULT_TEMPLATE = "[Async tool result for tool_call_id={tool_call_id}] {result}"

# Template for the user-side text we inject when an intermediate result
# arrives: the same framing as the final one, saying the task is still running.
_ASYNC_TOOL_PROGRESS_TEMPLATE = (
    "[Async tool progress for tool_call_id={tool_call_id}, still running] {result}"
)


@dataclass
class UltravoxRealtimeLLMSettings(LLMSettings):
    """Settings for UltravoxRealtimeLLMService.

    Parameters:
        output_medium: The output medium for the model ("voice" or "text").
    """

    output_medium: str | None | NotGiven = field(default=NOT_GIVEN)


class AgentInputParams(BaseModel):
    """Input parameters for Ultravox Realtime generation using a pre-defined Agent.

    Parameters:
        api_key: Ultravox API key for authentication.
        agent_id: The ID of the Ultravox Realtime agent you'd like to use. Agents
            are pre-configured to handle calls consistently. You can create and edit
            agents in the Ultravox console (https://app.ultravox.ai/agents) or using
            the Ultravox API (https://docs.ultravox.ai/api-reference/agents/agents-post).
        template_context: Context variables to use when instantiating a call with the
            agent. Defaults to an empty dict.
        metadata: Metadata to attach to the call. Default to an empty dict.
        output_medium: The initial output medium for the agent. Use "text" for text
            responses or "voice" for audio responses. Defaults to None, which uses the
            agent's default.
        max_duration: The maximum duration of the call. Defaults to None, which will
            use the agent's default maximum duration.
        extra: Extra parameters to include in the agent call creation request. Defaults
            to an empty dict. See the Ultravox API documentation for valid arguments:
            https://docs.ultravox.ai/api-reference/agents/agents-calls-post
    """

    api_key: str
    agent_id: uuid.UUID
    template_context: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, str] = Field(default_factory=dict)
    output_medium: Literal["text", "voice"] | None = None
    max_duration: datetime.timedelta | None = Field(
        default=None, ge=datetime.timedelta(seconds=10), le=datetime.timedelta(hours=1)
    )
    extra: dict[str, Any] = Field(default_factory=dict)


class OneShotInputParams(BaseModel):
    """Input parameters for Ultravox Realtime generation using a one-off call.

    Parameters:
        api_key: Ultravox API key for authentication.
        system_prompt: System prompt to guide the model's behavior. Defaults to None.
        temperature: Sampling temperature for response generation. Defaults to 0.
        model: Model identifier to use, e.g. "ultravox-v0.7". Defaults to None,
            which lets Ultravox pick its current default model.
        voice: Voice identifier for speech generation. Defaults to None.
        metadata: Metadata to attach to the call. Default to an empty dict.
        output_medium: The initial output medium for the agent. Use "text" for text
            responses or "voice" for audio responses. Defaults to None (voice).
        max_duration: The maximum duration of the call. Defaults to one hour.
        extra: Extra parameters to include in the call creation request. Defaults
            to an empty dict. See the Ultravox API documentation for valid arguments:
            https://docs.ultravox.ai/api-reference/calls/calls-post
    """

    api_key: str
    system_prompt: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    model: str | None = None
    voice: uuid.UUID | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    output_medium: Literal["text", "voice"] | None = None
    max_duration: datetime.timedelta = Field(
        default=datetime.timedelta(hours=1),
        ge=datetime.timedelta(seconds=10),
        le=datetime.timedelta(hours=1),
    )
    extra: dict[str, Any] = Field(default_factory=dict)


class JoinUrlInputParams(BaseModel):
    """Input parameters for joining an existing Ultravox Realtime call via join URL.

    Parameters:
        join_url: The join URL for the existing Ultravox Realtime call.
    """

    join_url: str


@traced_realtime_llm
class UltravoxRealtimeLLMService(LLMService):
    """Provides access to the Ultravox Realtime API.

    This service enables real-time conversations with Ultravox, supporting both
    text and audio output. It handles voice transcription, streaming audio
    responses, and tool usage.

    Note: Ultravox is an audio-native model, so voice transcriptions are not used
    by the model and may not always align with its understanding of user input.

    Does NOT emit ``UserStartedSpeakingFrame`` / ``UserStoppedSpeakingFrame``,
    so pipeline processors that depend on those frames — RTVI client
    speech events, ``TurnTrackingObserver``, ``AudioBufferProcessor`` turn
    recording, ``UserIdleController``, user mute strategies, voicemail
    detector — won't activate with the default server-VAD-only setup.
    ``LLMContextAggregatorPair`` auto-detects this realtime service so context
    writes are correct anyway. To produce the turn frames
    locally, wire ``vad_analyzer=SileroVADAnalyzer()`` (or similar) into
    ``LLMUserAggregatorParams``; locally-generated turn boundaries are a
    heuristic and may not match Ultravox's server-side turn decisions.

    Context edits: the model answers from the provider's own conversation, so
    this service applies an ``LLMMessagesAppendFrame``, an
    ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame`` there as
    well as to the ``LLMContext``. Ultravox only adds to the end of a call's
    conversation, so an update or a transform that does anything else changes
    the ``LLMContext`` only.
    ``docs/architecture/realtime-context-edits/README.md`` has the details for
    every realtime service.
    """

    Settings = UltravoxRealtimeLLMSettings
    _settings: Settings

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """Realtime service; emits no server-side turn frames, so recommends no external strategies."""
        self._warn_if_realtime_service_emits_no_turn_frames(emits_turn_frames=False)
        return LLMServiceMetadataFrame(service_name=self.name, kind=LLMServiceKind.REALTIME)

    def __init__(
        self,
        *,
        params: AgentInputParams | OneShotInputParams | JoinUrlInputParams,
        settings: Settings | None = None,
        one_shot_selected_tools: ToolsSchema | list[FunctionSchema | DirectFunction] | None = None,
        **kwargs,
    ):
        """Initialize the Ultravox Realtime LLM service.

        Args:
            params: Configuration parameters for the model.
            settings: Ultravox Realtime LLM settings. If provided, the ``settings``
                values take precedence over default values.
            one_shot_selected_tools: Tools to use with this call: a ``ToolsSchema``
                or a plain list of direct functions and/or ``FunctionSchema``
                objects (handlers auto-register).
                May only be set with OneShotInputParams.
            **kwargs: Additional arguments passed to parent LLMService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model=None,
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            output_medium=None,
        )

        # (No step 2/3 — params is required and not deprecated)

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            settings=default_settings,
            **kwargs,
        )
        self._params = params
        # Accept a plain list of standard tools as a convenience; normalize it to a
        # ToolsSchema so the rest of the service has a single form to handle.
        if isinstance(one_shot_selected_tools, list):
            normalized = LLMContext._normalize_and_validate_tools(one_shot_selected_tools)
            one_shot_selected_tools = normalized if isinstance(normalized, ToolsSchema) else None
        self._selected_tools: ToolsSchema | None = None
        if one_shot_selected_tools:
            if not isinstance(self._params, OneShotInputParams):
                logger.warning(
                    "one_shot_selected_tools may only be set when using OneShotInputParams; ignoring."
                )
            else:
                self._selected_tools = one_shot_selected_tools

        self._socket: websocket_client.ClientConnection | None = None
        self._receive_task: asyncio.Task | None = None
        self._disconnecting = False
        self._bot_responding: Literal[None, "text", "voice"] = None
        self._last_user_id: str | None = None
        # Carries appended messages and function call results to the call as
        # their frames pass. It asks this service to act through the
        # `_on_context_sync_*` handlers. Ultravox holds the conversation from
        # the moment the call starts, and decides for itself when to answer
        # what it is sent, so this service handles neither `on_seed_session`
        # nor `on_request_response`.
        self._context_sync = RealtimeContextSync(
            service_name=self.name,
            function_call_results_trigger_response=True,
            adds_user_messages_only=True,
        )
        self._context_sync.add_event_handler(
            "on_append_messages", self._on_context_sync_append_messages
        )
        self._context_sync.add_event_handler(
            "on_send_function_call_result", self._on_context_sync_send_function_call_result
        )
        self._context_sync.add_event_handler(
            "on_cancel_function_call", self._on_context_sync_cancel_function_call
        )
        # Tracks tool_call_ids for which we've already shipped the
        # async-tool placeholder client_tool_result that unfreezes the
        # conversation while the real tool runs. See _handle_tool_invocation.
        self._started_placeholder_sent: set[str] = set()
        # Texts sent to Ultravox that the context records through their own
        # frames, and whose user transcripts Ultravox has yet to report. See
        # _handle_user_transcript.
        self._recorded_texts_awaiting_transcript: list[str] = []

        self._sample_rate = 48000
        self._resampler = create_stream_resampler()

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate usage metrics.

        Returns:
            True if metrics generation is supported.
        """
        return True

    #
    # standard AIService frame handling
    #

    async def start(self, frame: StartFrame):
        """Start the service and establish connection.

        Args:
            frame: The start frame.
        """
        await super().start(frame)

        try:
            match self._params:
                case JoinUrlInputParams():
                    join_url = self._params.join_url
                case AgentInputParams():
                    join_url = await self._start_agent_call(self._params)
                case OneShotInputParams():
                    join_url = await self._start_one_shot_call(self._params)

            logger.info(f"Joining Ultravox Realtime call via URL: {join_url}")
            self._socket = await websocket_client.connect(join_url)
            self._context_sync.conversation_set_up()
            self._receive_task = self.create_task(self._receive_messages())
        except Exception as e:
            await self.push_error("Failed to connect to Ultravox", e, force_treat_as_permanent=True)

    @staticmethod
    def _output_medium_to_api(medium: Literal["text", "voice"] | None) -> str | None:
        if medium == "text":
            return "MESSAGE_MEDIUM_TEXT"
        elif medium == "voice":
            return "MESSAGE_MEDIUM_VOICE"
        return None

    async def _start_agent_call(self, params: AgentInputParams) -> str:
        request_body = {
            "templateContext": params.template_context,
            "metadata": params.metadata,
            "medium": {
                "serverWebSocket": {
                    "inputSampleRate": self._sample_rate,
                }
            },
        }
        initial_output_medium = self._output_medium_to_api(params.output_medium)
        if initial_output_medium:
            request_body["initialOutputMedium"] = initial_output_medium
        if params.max_duration:
            request_body["maxDuration"] = f"{params.max_duration.total_seconds():3f}s"
        request_body = request_body | params.extra
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"https://api.ultravox.ai/api/agents/{params.agent_id}/calls",
                headers={"X-Api-Key": params.api_key},
                json=request_body,
            ) as response:
                if response.status != 201:
                    error_text = await response.text()
                    raise Exception(f"Ultravox API error {response.status}: {error_text}")
                return (await response.json())["joinUrl"]

    async def _start_one_shot_call(self, params: OneShotInputParams) -> str:
        request_body = {
            "systemPrompt": params.system_prompt,
            "temperature": params.temperature,
            "model": params.model,
            "voice": str(params.voice) if params.voice else None,
            "metadata": params.metadata,
            "maxDuration": f"{params.max_duration.total_seconds():3f}s",
            "selectedTools": self._to_selected_tools(self._selected_tools)
            if self._selected_tools
            else [],
            "medium": {
                "serverWebSocket": {
                    "inputSampleRate": self._sample_rate,
                }
            },
        }
        initial_output_medium = self._output_medium_to_api(params.output_medium)
        if initial_output_medium:
            request_body["initialOutputMedium"] = initial_output_medium
        request_body = request_body | params.extra
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.ultravox.ai/api/calls",
                headers={"X-Api-Key": params.api_key},
                json=request_body,
            ) as response:
                if response.status != 201:
                    error_text = await response.text()
                    raise Exception(f"Ultravox API error {response.status}: {error_text}")
                return (await response.json())["joinUrl"]

    def _to_selected_tools(self, tool: ToolsSchema) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for standard_tool in tool.standard_tools:
            result.append(
                {
                    "temporaryTool": {
                        "modelToolName": standard_tool.name,
                        "description": standard_tool.description,
                        "dynamicParameters": [
                            {
                                "name": k,
                                "location": "PARAMETER_LOCATION_BODY",
                                "schema": v,
                                "required": k in standard_tool.required,
                            }
                            for k, v in standard_tool.properties.items()
                        ],
                        "client": {},
                    }
                }
            )
        return result

    async def stop(self, frame: EndFrame):
        """Stop the service and close connections.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close connections.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        """Release resources held by the service."""
        await super().cleanup()
        await self._disconnect()

    async def _disconnect(self):
        self._disconnecting = True
        if self._socket:
            await self._socket.close()
            self._socket = None
        if self._receive_task:
            await self.cancel_task(self._receive_task, timeout=1.0)
            self._receive_task = None
        self._context_sync.session_ended()
        self._started_placeholder_sent = set()
        self._recorded_texts_awaiting_transcript = []

    async def _update_settings(self, delta: Settings):
        changed = await super()._update_settings(delta)
        if "output_medium" in changed:
            await self._update_output_medium(assert_given(self._settings.output_medium))
        self._warn_unhandled_updated_settings(changed.keys() - {"output_medium"})
        return changed

    #
    # frame processing
    # StartFrame, StopFrame, CancelFrame implemented in base class
    #

    @override
    def _service_tools(self) -> "ToolsSchema | None":
        """Return the ``one_shot_selected_tools`` configured at construction, if any."""
        return self._selected_tools

    def llm_with_backend_role_objection(self, role: LLMWithBackendRole) -> str | None:
        """Decline the frontend role: built-in tools never reach an Ultravox session."""
        if role == "frontend":
            return (
                "UltravoxRealtimeLLMService cannot be an LLMWithBackend frontend: built-in "
                "tools do not reach its session, so its model never sees the delegate tool"
            )
        return None

    @property
    def accepts_intermediate_function_call_results(self) -> bool:
        """Intermediate results reach the model as user-side text.

        A client tool takes one result, which Ultravox is given as soon as an
        async call starts so the conversation isn't frozen; what the call
        produces after that goes in as text (see :meth:`push_frame`).
        """
        return True

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, sending function call results and cancellations to Ultravox on the way.

        Both are broadcast by the base service; the downstream copy is
        observed here and sent as it is produced, so a tool that reports
        progress reaches the model while it is still working.

        Args:
            frame: The frame to push.
            direction: The direction of frame pushing.
        """
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, FunctionCallResultFrame):
                await self._handle_function_call_result(frame)
            elif isinstance(frame, FunctionCallCancelFrame):
                await self._handle_function_call_cancel(frame)
        await super().push_frame(frame, direction)

    async def _handle_function_call_result(self, frame: FunctionCallResultFrame):
        await self._context_sync.handle_function_call_result(frame)

    async def _handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        """Have the context sync tell Ultravox about a cancelled function call."""
        await self._context_sync.handle_function_call_cancel(frame)

    async def _on_context_sync_send_function_call_result(
        self,
        context_sync: RealtimeContextSync,
        tool_call_id: str,
        result: str,
        is_final: bool,
        run_llm: bool,
    ):
        """Send one result to Ultravox, as the context sync asks.

        An intermediate result goes in as user-side text, urgent enough to
        speak about when the result asks the model to run, and as context to
        draw on otherwise. A final result settles the call — through the tool
        channel, or as text when the call was already settled with the
        placeholder that unfreezes an async one.
        """
        if not is_final:
            await self._send_user_text(
                _ASYNC_TOOL_PROGRESS_TEMPLATE.format(tool_call_id=tool_call_id, result=result),
                urgency="soon" if run_llm else "later",
                recorded_in_context=True,
            )
            return

        await self._send_final_tool_result(tool_call_id, result)

    async def _on_context_sync_cancel_function_call(
        self, context_sync: RealtimeContextSync, tool_call_id: str, run_llm: bool
    ):
        """Answer a call cancelled by its timeout with ``"CANCELLED"``, as the context sync asks.

        A call cancelled any other way is left without a result. Ultravox
        answers a function call's result by itself, so ``"CANCELLED"`` for a
        call that an interruption cancelled would have the model start
        speaking after the interruption, unprompted.
        """
        if not run_llm:
            return
        await self._send_final_tool_result(tool_call_id, "CANCELLED")

    async def _send_final_tool_result(self, tool_call_id: str, result: str):
        """Send a call's final result on the channel the call is on.

        An async call was settled with a placeholder when Ultravox invoked it,
        and Ultravox ignores a second ``client_tool_result``, so its result
        goes in as user-side text.
        """
        if tool_call_id in self._started_placeholder_sent:
            await self._send_async_tool_result(tool_call_id, result)
        else:
            await self._send_tool_result(tool_call_id, result)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames for the Ultravox Realtime service.

        Args:
            frame: The frame to process.
            direction: The frame processing direction.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            await self._handle_context(frame.context, direction)
        elif isinstance(frame, LLMContextRealtimePreSeedFrame):
            self._context_sync.handle_pre_seed_context(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._handle_messages_append(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMMessagesUpdateFrame):
            await self._handle_messages_update(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMMessagesTransformFrame):
            await self._handle_messages_transform(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, InterruptionFrame):
            await self.stop_all_metrics()
            await self.push_frame(frame, direction)
        elif isinstance(frame, InputTextRawFrame):
            await self._send_user_text(frame.text)
            await self.push_frame(frame, direction)
        elif isinstance(frame, InputAudioRawFrame):
            await self._send_user_audio(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._handle_vad_user_stopped_speaking(frame)
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _handle_context(self, context: LLMContext, direction: FrameDirection):
        """Hand the context to the context sync, which works each context edit out from it.

        Ultravox holds the conversation itself, so a context frame neither
        starts the call nor asks for a response.
        """
        await self._context_sync.handle_context(context, direction)

    async def _handle_messages_append(self, frame: LLMMessagesAppendFrame):
        """Put appended messages into the call as user-side text, for the model to take in.

        The messages are taken from this frame, not read from the context.
        :class:`~pipecat.services.realtime_context_sync.RealtimeContextSync`
        explains why.
        """
        await self._context_sync.handle_messages_append(frame)

    async def _on_context_sync_append_messages(
        self,
        context_sync: RealtimeContextSync,
        messages: list[LLMContextMessage],
        run_llm: bool | None,
    ):
        """Put messages into the call as user-side text, as the context sync asks.

        Ultravox takes text from the user's side only, so a system or
        developer message goes in that way too, and the context sync hands
        this service no assistant message. The text is urgent enough to
        answer when the append asks to run, and context to draw on otherwise.
        """
        for message in messages:
            text = standard_message_text(message)
            if text:
                await self._send_user_text(
                    text, urgency="soon" if run_llm else "later", recorded_in_context=True
                )

    async def _handle_messages_update(self, frame: LLMMessagesUpdateFrame):
        """Have the context sync carry an update's changes to the call and the context.

        Ultravox only adds to the end of the call's conversation. The context
        sync hands this service the messages an update adds at the end as
        appended ones. An update that removes a message, or adds one anywhere
        else, changes the context only, and the context sync logs a warning
        that says so.
        """
        await self._context_sync.handle_messages_update(frame)

    async def _handle_messages_transform(self, frame: LLMMessagesTransformFrame):
        """Have the context sync carry a transform's changes to the call and the context.

        As for an update (see :meth:`_handle_messages_update`).
        """
        await self._context_sync.handle_messages_transform(frame)

    async def _send_async_tool_result(self, tool_call_id: str, result: str):
        """Deliver an async tool's actual result as user-side text.

        The placeholder client_tool_result has already completed the call from
        Ultravox's perspective (see ``_ASYNC_TOOL_FINAL_RESULT_TEMPLATE``).
        """
        await self._send_user_text(
            _ASYNC_TOOL_FINAL_RESULT_TEMPLATE.format(tool_call_id=tool_call_id, result=result),
            recorded_in_context=True,
        )

    async def _send_tool_result(self, tool_call_id: str, result: str):
        """Send a tool call result to Ultravox."""
        logger.debug(f"Sending tool result to Ultravox for tool_call_id={tool_call_id}")
        await self._send(
            {
                "type": "client_tool_result",
                "invocationId": tool_call_id,
                "result": result,
            }
        )

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        """Handle VAD user stopped speaking frame.

        Calculates the actual speech end time and starts a timeout task to wait
        for the final transcription before reporting TTFB.

        Args:
            frame: The VAD user stopped speaking frame.
        """
        # Skip TTFB measurement if stop_secs is not set
        if frame.stop_secs == 0.0:
            return

        # Calculate the actual speech end time (current time minus VAD stop delay).
        # This approximates when the last user audio was sent to the Ultravox service,
        # which we use to measure against the eventual transcription response.
        speech_end_time = frame.timestamp - frame.stop_secs
        await self.start_ttfb_metrics(start_time=speech_end_time)

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        """Send user audio frame to Ultravox Realtime."""
        if not self._socket:
            return
        self._last_user_id = frame.user_id if isinstance(frame, UserAudioRawFrame) else None
        audio = frame.audio
        if frame.sample_rate != self._sample_rate:
            audio = await self._resampler.resample(audio, frame.sample_rate, self._sample_rate)
        await self._send(audio)

    async def _send_user_text(
        self, text: str, *, urgency: str | None = None, recorded_in_context: bool = False
    ):
        """Send user text via Ultravox Realtime.

        Args:
            text: The text to send as user input.
            urgency: When the agent should act on it — ``"soon"`` at the next
                opportunity, ``"later"`` on a reply it makes anyway, so the
                text is context rather than something to answer. Ultravox's own
                default applies when omitted.
            recorded_in_context: Whether the context records this text through
                its own frame, as it does an appended message or a function
                call result. See ``_handle_user_transcript``.
        """
        if not self._socket:
            return
        if recorded_in_context:
            self._recorded_texts_awaiting_transcript.append(text)
        message: dict[str, Any] = {"type": "user_text_message", "text": text}
        if urgency:
            message["urgency"] = urgency
        await self._send(message)

    async def _update_output_medium(self, output_medium: str | None):
        # Known quirk: None is the default but setting it back to None
        # doesn't actually take effect
        medium = (output_medium or "").lower()
        if medium == "audio":
            medium = "voice"
        if medium not in {"voice", "text"}:
            logger.warning(f"Unsupported Ultravox output medium: {output_medium}")
            return
        await self._send({"type": "set_output_medium", "medium": medium})

    async def _send(self, content: bytes | dict[str, Any]):
        """Send content via the WebSocket connection.

        Args:
            content: The content to send, either as bytes or a JSON-serializable dict.
        """
        if self._disconnecting or not self._socket:
            return

        try:
            if isinstance(content, bytes):
                await self._socket.send(content)
            else:
                await self._socket.send(json.dumps(content))
        except Exception as e:
            if self._disconnecting or not self._socket:
                return
            await self.push_error("Ultravox websocket send error", e, force_treat_as_permanent=True)

    #
    # response handling
    #

    async def _receive_messages(self):
        """Receive messages from the Ultravox Realtime WebSocket."""
        if not self._socket:
            return
        try:
            async for message in self._socket:
                try:
                    if isinstance(message, bytes):
                        await self._handle_audio(message)
                        continue

                    data = json.loads(message)
                    match data.get("type"):
                        case "state":
                            if self._bot_responding and data.get("state") != "speaking":
                                await self._handle_response_end()
                        case "playback_clear_buffer":
                            # Server signals that the user interrupted the bot
                            # mid-speech and any buffered output audio should be
                            # dropped. Broadcast InterruptionFrame so the assistant
                            # aggregator records the message interrupted=True
                            # (upstream) and BaseOutputTransport clears its audio
                            # buffer (downstream). The subsequent "state" message
                            # transitioning off "speaking" is what closes the
                            # response via _handle_response_end; firing the
                            # interruption first ensures the aggregator handles
                            # InterruptionFrame before LLMFullResponseEndFrame.
                            await self.broadcast_interruption()
                        case "client_tool_invocation":
                            await self._handle_tool_invocation(
                                data.get("toolName"),
                                data.get("invocationId"),
                                data.get("parameters"),
                            )
                        case "transcript":
                            match data.get("role"):
                                case "user":
                                    if not data.get("final"):
                                        logger.warning(
                                            "Unexpected non-final user transcript from Ultravox Realtime; ignoring."
                                        )
                                    else:
                                        await self._handle_user_transcript(data.get("text"))
                                case "agent":
                                    await self._handle_agent_transcript(
                                        data.get("medium"),
                                        data.get("text"),
                                        data.get("delta"),
                                        data.get("final", False),
                                    )
                                case _:
                                    logger.debug(
                                        f"Received transcript with unknown role from Ultravox Realtime: {data}"
                                    )
                        case _:
                            logger.debug(f"Received unhandled Ultravox message: {data}")
                except Exception as e:
                    if self._disconnecting or not self._socket:
                        return
                    await self.push_error(
                        "Ultravox websocket receive error", e, force_treat_as_permanent=True
                    )
        except ConnectionClosed:
            if self._disconnecting or not self._socket:
                return
            raise

    async def _handle_audio(self, audio: bytes):
        """Handle incoming audio bytes from Ultravox Realtime."""
        if not audio:
            return
        if not self._bot_responding:
            await self.start_processing_metrics()
            await self.stop_ttfb_metrics()
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(TTSStartedFrame())
            self._bot_responding = "voice"
        await self.push_frame(TTSAudioRawFrame(audio, self._sample_rate, 1))

    async def _handle_response_end(self):
        await self.stop_processing_metrics()
        if self._bot_responding == "voice":
            await self.push_frame(TTSStoppedFrame())
        await self.push_frame(LLMFullResponseEndFrame())
        self._bot_responding = None

    async def _handle_tool_invocation(
        self, tool_name: str, invocation_id: str, parameters: dict[str, Any]
    ):
        # Ultravox freezes the conversation between client_tool_invocation
        # and the matching client_tool_result. For functions registered
        # with cancel_on_interruption=False the actual result won't be
        # available for some time, so ship a placeholder result now to
        # unfreeze the conversation. The real result goes in later as
        # user-side text (see _send_final_tool_result).
        if (
            self._function_is_async(tool_name)
            and invocation_id not in self._started_placeholder_sent
        ):
            await self._send_tool_result(invocation_id, _ASYNC_TOOL_STARTED_RESULT)
            self._started_placeholder_sent.add(invocation_id)

        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=tool_name,
                    tool_call_id=invocation_id,
                    arguments=parameters,
                    context=None,
                )
            ]
        )

    async def _handle_user_transcript(self, text: str):
        """Push a user transcript as a ``TranscriptionFrame``, so the context records it.

        The frame is for what the context wouldn't otherwise get: what the
        user said, and ``InputTextRawFrame`` text. Ultravox also reports every
        other text the service sends it as a user transcript. An appended
        message and a function call result reach the context through their
        own frames, so no ``TranscriptionFrame`` is pushed for them.
        """
        if text in self._recorded_texts_awaiting_transcript:
            self._recorded_texts_awaiting_transcript.remove(text)
            return
        await self.push_frame(
            TranscriptionFrame(
                user_id=self._last_user_id or "",
                timestamp=time_now_iso8601(),
                result=text,
                text=text,
            ),
            FrameDirection.UPSTREAM,
        )

    async def _handle_agent_transcript(
        self, medium: str, text: str | None, delta: str | None, final: bool
    ):
        transcript = text or delta
        if medium == "voice":
            # In voice mode, audio is handled by _handle_audio(). Here we push
            # text transcripts of the audio for downstream consumers.
            if transcript and not final:
                frame = LLMTextFrame(text=transcript)
                frame.append_to_context = False
                await self.push_frame(frame)
            if delta:
                tts_frame = TTSTextFrame(text=delta, text_type=TextType.WORD)
                tts_frame.includes_inter_frame_spaces = True
                await self.push_frame(tts_frame)
        elif medium == "text":
            if final:
                await self.stop_processing_metrics()
                await self.push_frame(LLMFullResponseEndFrame())
                self._bot_responding = None
            elif transcript:
                if not self._bot_responding:
                    await self.start_processing_metrics()
                    await self.stop_ttfb_metrics()
                    await self.push_frame(LLMFullResponseStartFrame())
                    self._bot_responding = "text"
                await self.push_frame(LLMTextFrame(text=transcript))
