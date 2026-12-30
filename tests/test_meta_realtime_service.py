#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""MetaRealtimeLLMService between the context aggregators, against a local Muse peer."""

import asyncio
import json
import struct
from functools import partial
from typing import Any

import pytest
from loguru import logger
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.bus.messages import BusJobRequestMessage
from pipecat.frames.frames import (
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMMessagesAppendFrame,
    LLMMessagesUpdateFrame,
    LLMRunFrame,
    LLMSetToolsFrame,
    LLMUpdateSettingsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.job_decorator import job
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.meta.realtime import events
from pipecat.services.meta.realtime import llm as llm_module
from pipecat.services.meta.realtime.llm import (
    DEFAULT_INSTRUCTIONS,
    MetaRealtimeLLMService,
)
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.network import QuickFailureTracker
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.llm import BackendLLMWorker
from pipecat.workers.llm.backend_llm_worker import (
    ATTACH_JOB_NAME,
    ERROR_UPDATE_TYPE,
    IDLE_UPDATE_TYPE,
    MESSAGE_JOB_NAME,
    BackendError,
    BackendIdle,
    BackendOutput,
)
from tests.meta_realtime_peer import BRIDGE, Conversation, running_peer, service
from tests.test_backend_llm_worker import _ScriptedLLM, get_weather

# The opening developer message the examples end their context with, and the
# test server's reply to it.
OPENING = "Say hello!"
OPENING_ENTRY = {"role": "developer", "text": OPENING}
GREETING = f"Following instructions: {OPENING}"


def opening_context(**kwargs) -> LLMContext:
    """A context the bot opens the conversation from."""
    return LLMContext([{"role": "developer", "content": OPENING}], **kwargs)


def weather_tools(
    name: str = "get_weather", description: str = "Get the weather for a city."
) -> ToolsSchema:
    return ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name=name,
                description=description,
                properties={"city": {"type": "string"}},
                required=["city"],
            )
        ]
    )


@pytest.fixture
def fast_retries(monkeypatch):
    monkeypatch.setattr(llm_module, "exponential_backoff_time", lambda *args, **kwargs: 0.05)


@pytest.fixture
def log_lines():
    lines: list[str] = []
    handler_id = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    yield lines
    logger.remove(handler_id)


@pytest.mark.asyncio
async def test_greeting_then_a_turn_muse_detects():
    context = LLMContext(
        [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "developer", "content": OPENING},
        ]
    )
    async with running_peer() as peer:
        llm = service(peer, system_instruction="You are a storyteller.", voice="test-voice")
        async with Conversation(llm, context) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await c.wait(lambda: c.replies() >= 2)
            finals = c.up.of(TranscriptionFrame)
            await c.wait(lambda: ("assistant", f"You said: {finals[0].text}.") in c.messages())

    assert len(finals) == 1 and finals[0].text.startswith("user turn 1")
    assert finals[0].text == finals[0].text.strip()
    assert c.up.of(InterimTranscriptionFrame)
    assert c.down.of(UserStartedSpeakingFrame) and c.down.of(UserStoppedSpeakingFrame)
    audio = c.down.of(TTSAudioRawFrame)
    assert audio and all(a.sample_rate == 24000 and a.num_channels == 1 for a in audio)
    assert len(c.down.of(TTSStartedFrame)) == len(c.down.of(TTSStoppedFrame)) == 2

    assert len(peer.handshakes) == 1
    handshake = peer.handshakes[0]
    assert handshake["model"] == "muse-realtime-voice-1.0"
    assert handshake["authorization"] == {"access_token": "test-key"}
    assert handshake["session"]["instructions"] == "You are a storyteller."
    assert handshake["session"]["audio"]["output"]["voice"] == "test-voice"
    assert handshake["session"]["preseeded_history"] == [
        {"role": "user", "text": "Earlier question"},
        {"role": "assistant", "text": "Earlier answer"},
        OPENING_ENTRY,
    ]
    assert peer.connections[0]["user_agent"].startswith("Meta/1.0 (integration=Pipecat/")
    assert peer.audio_bytes_received == pytest.approx(0.9 * 24000 * 2, rel=0.1)
    assert not c.errors()


@pytest.mark.asyncio
async def test_functions_run_through_responses_delegation():
    calls = []

    async def get_weather(params):
        calls.append(params.arguments)
        await params.result_callback({"forecast": "sunny"})

    async with running_peer() as peer:
        llm = service(peer, system_instruction="You are a weather bot.")
        llm.register_function("get_weather", get_weather)
        async with Conversation(llm, opening_context(tools=weather_tools())) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await c.wait(lambda: "The tool returned" in c.bot_text() and c.replies() >= 3)

    assert calls == [{"city": "test"}]
    delegation = peer.handshakes[0]["session"]["delegation"]
    assert delegation["type"] == "RESPONSES"
    assert delegation["responses"]["tools"][0]["name"] == "get_weather"
    output = peer.events("delegation.item.create")[0]["item"]
    assert output["type"] == "function_call_output"
    assert json.loads(output["output"]["value"]) == {"forecast": "sunny"}
    assert peer.events("delegation.response.create")
    assert BRIDGE in c.bot_text()
    assert 'The tool returned {"forecast": "sunny"}.' in c.bot_text()
    # The conversation.delegation.created reporting the handoff runs no function.
    started = [
        call.function_name
        for f in c.down.of(FunctionCallsStartedFrame)
        for call in f.function_calls
    ]
    assert started == ["get_weather"]
    assert not peer.errors and not c.errors()


@pytest.mark.asyncio
async def test_parallel_function_calls_are_all_answered_before_the_next_step():
    calls = []

    async def get_weather(params):
        index = len(calls)
        calls.append(params.tool_call_id)
        await asyncio.sleep(0.2 * index)  # the second call finishes well after the first
        await params.result_callback(f"forecast {index + 1}")

    async with running_peer(calls_per_step=2) as peer:
        llm = service(peer, system_instruction="You are a weather bot.")
        llm.register_function("get_weather", get_weather)
        async with Conversation(llm, opening_context(tools=weather_tools())) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await c.wait(lambda: "The tool returned" in c.bot_text() and c.replies() >= 3)

    assert len(calls) == 2
    assert len(peer.events("delegation.item.create")) == 2
    assert len(peer.events("delegation.response.create")) == 1
    assert peer.placeholder_outputs == 0
    assert 'The tool returned "forecast 1"; "forecast 2".' in c.bot_text()
    assert not peer.errors and not c.errors()


@pytest.mark.asyncio
async def test_the_next_step_waits_until_muse_has_announced_every_call():
    async def get_weather(params):
        await params.result_callback("sunny")

    # The first call is answered before the second is announced.
    async with running_peer(calls_per_step=2, call_spacing=0.2) as peer:
        llm = service(peer, system_instruction="You are a weather bot.")
        llm.register_function("get_weather", get_weather)
        async with Conversation(llm, opening_context(tools=weather_tools())) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await c.wait(lambda: "The tool returned" in c.bot_text() and c.replies() >= 3)

    assert len(peer.events("delegation.response.create")) == 1
    assert peer.placeholder_outputs == 0
    assert 'The tool returned "sunny"; "sunny".' in c.bot_text()
    assert not peer.errors and not c.errors()


class _Attachment:
    """One ``attach`` job: the service's session with the backend."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.detached = False


class _FakeBackend(BaseWorker):
    """Stands in for the client-delegation backend worker.

    It records each attachment and the requests put to it, and sends the
    events a test hands to ``send()`` to the latest attachment.
    """

    def __init__(self):
        super().__init__("backend")
        self.attachments: list[_Attachment] = []
        self.requests: list[str] = []

    @job(name=ATTACH_JOB_NAME)
    async def on_attach(self, message: BusJobRequestMessage):
        attachment = _Attachment(message.job_id)
        self.attachments.append(attachment)
        try:
            # The attachment lasts until the service cancels it.
            await asyncio.Event().wait()
        finally:
            attachment.detached = True

    @job(name=MESSAGE_JOB_NAME)
    async def on_message(self, message: BusJobRequestMessage):
        self.requests.append(message.payload["request"])
        await self.send_job_response(message.job_id, {"backend": "idle"})

    async def send(self, *backend_events: BackendOutput | BackendIdle | BackendError):
        for event in backend_events:
            if isinstance(event, BackendIdle):
                payload = {"type": IDLE_UPDATE_TYPE}
            elif isinstance(event, BackendError):
                payload = {"type": ERROR_UPDATE_TYPE, "error": event.error}
            else:
                payload = event.to_payload()
            await self.send_job_update(self.attachments[-1].job_id, payload)


def _items(peer, role: str) -> list[str]:
    return [
        e["item"]["content"][0]["text"]
        for e in peer.events("conversation.item.create")
        if e["item"]["role"] == role
    ]


@pytest.mark.asyncio
async def test_client_delegation_hands_the_backend_the_transcript_and_relays_its_answer():
    delegated = []
    backend = _FakeBackend()
    async with running_peer() as peer:
        llm = service(peer, delegation=MetaRealtimeLLMService.ClientDelegation(backend="backend"))

        @llm.event_handler("on_delegation_created")
        async def on_delegation_created(llm, event):
            delegated.append(event.delegation_id)

        async with Conversation(llm, opening_context(), workers=[backend]) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await c.wait(lambda: backend.requests)
            await backend.send(
                BackendOutput(text="Checking the forecast.", prefers_spoken=False),
                BackendOutput(text="42 degrees and sunny.", prefers_spoken=True),
                BackendIdle(),
            )
            await c.wait(lambda: "The tool returned 42 degrees and sunny." in c.bot_text())

    assert peer.handshakes[0]["session"]["delegation"] == {"type": "CLIENT"}
    # With none set, the server's default delegation instructions apply.
    assert "delegation_instructions" not in peer.handshakes[0]["session"]
    assert len(backend.attachments) == 1
    (request,) = backend.requests
    assert request.startswith("Voice conversation so far:\n")
    assert f"ASSISTANT: {GREETING}\n" in request
    assert "USER: user turn 1 (" in request
    (delegation_id,) = delegated
    assert _items(peer, "delegation_output") == ["42 degrees and sunny."]
    # What the backend doesn't want heard goes as an instruction, with no reply asked for.
    assert "Checking the forecast." in _items(peer, "developer")
    assert all(
        e["item"].get("delegation_id") == delegation_id
        for e in peer.events("conversation.item.create")
        if e["item"]["role"] == "delegation_output"
    )
    assert not peer.errors and not c.errors()


@pytest.mark.asyncio
async def test_a_backend_worker_runs_the_delegation_end_to_end():
    backend = BackendLLMWorker(
        llm=_ScriptedLLM(
            [
                [("call", "get_weather", "call_1", {"location": "Seattle"})],
                [("text", ">> It's 62 and raining in Seattle.")],
            ]
        ),
        name="backend",
        context=LLMContext(tools=[get_weather]),
    )
    async with running_peer() as peer:
        llm = service(peer, delegation=MetaRealtimeLLMService.ClientDelegation(backend=backend))
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await c.wait(
                lambda: "The tool returned It's 62 and raining in Seattle." in c.bot_text()
            )

    assert _items(peer, "delegation_output") == ["It's 62 and raining in Seattle."]
    assert not peer.errors and not c.errors()


async def _delegate_once(peer, backend: _FakeBackend, **delegation) -> Conversation:
    """Run a conversation up to its first client delegation; the caller answers for the backend."""
    llm = service(
        peer, delegation=MetaRealtimeLLMService.ClientDelegation(backend="backend", **delegation)
    )
    c = Conversation(llm, opening_context(), workers=[backend])
    await c.__aenter__()
    await c.send(LLMRunFrame())
    await c.wait(lambda: c.replies() >= 1)
    await c.speak()
    await c.wait(lambda: backend.requests)
    return c


@pytest.mark.asyncio
async def test_a_delegation_that_produced_nothing_spoken_still_answers():
    backend = _FakeBackend()
    async with running_peer() as peer:
        c = await _delegate_once(peer, backend)
        await backend.send(BackendOutput(text="Thinking.", prefers_spoken=False), BackendIdle())
        await c.wait(lambda: "finished without an answer" in c.bot_text())
        await c.__aexit__(None, None, None)

    assert _items(peer, "delegation_output") == ["The delegated work finished without an answer."]


@pytest.mark.asyncio
async def test_a_backend_error_ends_the_delegation_with_a_spoken_note():
    backend = _FakeBackend()
    async with running_peer() as peer:
        c = await _delegate_once(peer, backend)
        await backend.send(BackendError(error="the provider is down"))
        await c.wait(lambda: "could not be completed" in c.bot_text())
        await c.__aexit__(None, None, None)

    assert _items(peer, "delegation_output") == ["The delegated work could not be completed."]
    assert any("the provider is down" in e.error for e in c.errors())


@pytest.mark.asyncio
async def test_a_delegation_the_backend_takes_too_long_on_is_abandoned():
    backend = _FakeBackend()
    async with running_peer() as peer:
        c = await _delegate_once(peer, backend, timeout_secs=0.3)
        await c.wait(lambda: "could not be completed" in c.bot_text())
        await c.__aexit__(None, None, None)

    assert _items(peer, "delegation_output") == ["The delegated work could not be completed."]
    # Detaching stops the backend's work on it; the service attaches again for the next one.
    assert backend.attachments[0].detached and len(backend.attachments) >= 2


@pytest.mark.asyncio
async def test_a_long_backend_answer_is_split_into_items_muse_takes():
    backend = _FakeBackend()
    sentence = "The forecast for the coming week is mild, with rain on and off. "
    answer = sentence * 80  # about 1,300 tokens
    async with running_peer() as peer:
        c = await _delegate_once(peer, backend)
        await backend.send(BackendOutput(text=answer, prefers_spoken=True), BackendIdle())
        await c.wait(lambda: "The tool returned" in c.bot_text())
        await c.__aexit__(None, None, None)

    outputs = _items(peer, "delegation_output")
    assert len(outputs) == 2
    assert " ".join(outputs) == answer.strip()
    assert not peer.errors


@pytest.mark.asyncio
async def test_delegations_take_the_backend_one_at_a_time():
    backend = _FakeBackend()
    async with running_peer(delegation_turns={1, 2}) as peer:
        c = await _delegate_once(peer, backend)
        await c.wait(lambda: c.replies() >= 2)  # the bridge
        delegations: list[str] = []

        @c.llm.event_handler("on_delegation_created")
        async def on_delegation_created(llm, event):
            delegations.append(event.delegation_id)

        await c.speak()
        await c.wait(lambda: delegations)
        # The second waits until the backend has nothing left to do.
        assert len(backend.requests) == 1
        await backend.send(
            BackendOutput(text="62 and raining.", prefers_spoken=True), BackendIdle()
        )
        await c.wait(lambda: len(backend.requests) == 2)
        await backend.send(BackendOutput(text="Boston is 55.", prefers_spoken=True), BackendIdle())
        await c.wait(lambda: "The tool returned Boston is 55." in c.bot_text())
        await c.__aexit__(None, None, None)

    second = backend.requests[1]
    assert second.startswith("Voice conversation since the previous delegation:\n")
    assert "USER: user turn 2 (" in second and "user turn 1" not in second
    assert _items(peer, "delegation_output") == ["62 and raining.", "Boston is 55."]


@pytest.mark.asyncio
async def test_locally_driven_turns_commit_and_ask_for_the_reply():
    async with running_peer() as peer:
        llm = service(peer, turn_detection="manual_endpointing")
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await asyncio.sleep(0.2)
            assert c.replies() == 1  # Muse waits for the commit
            await c.send(UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())
            await c.wait(lambda: c.replies() >= 2)

    assert peer.handshakes[0]["session"]["audio"]["input"]["turn_detection"] == {
        "create_response": False,
        "vad_settings": {"type": "manual_endpointing"},
    }
    assert peer.events("input_audio_buffer.commit")
    assert len(peer.events("response.create")) == 2
    assert peer.instructions_sent() == []
    assert not peer.errors


@pytest.mark.asyncio
async def test_changing_the_functions_opens_a_new_session_with_the_history():
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: ("assistant", GREETING) in c.messages())
            await c.send(LLMSetToolsFrame(tools=weather_tools()))
            await c.wait(lambda: len(peer.handshakes) == 2)

    session = peer.handshakes[1]["session"]
    assert session["delegation"]["responses"]["tools"][0]["name"] == "get_weather"
    assert session["preseeded_history"] == [OPENING_ENTRY, {"role": "assistant", "text": GREETING}]


@pytest.mark.asyncio
async def test_changing_the_delegation_instructions_opens_a_new_session_with_them():
    async with running_peer() as peer:
        llm = service(peer, delegation=MetaRealtimeLLMService.ClientDelegation(backend="backend"))
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: ("assistant", GREETING) in c.messages())
            await c.send(
                LLMUpdateSettingsFrame(
                    delta=MetaRealtimeLLMService.Settings(
                        delegation_instructions="Delegate weather."
                    )
                )
            )
            await c.wait(lambda: len(peer.handshakes) == 2)

    assert "delegation_instructions" not in peer.handshakes[0]["session"]
    session = peer.handshakes[1]["session"]
    assert session["delegation_instructions"] == "Delegate weather."
    assert session["preseeded_history"] == [OPENING_ENTRY, {"role": "assistant", "text": GREETING}]


@pytest.mark.asyncio
async def test_user_audio_before_the_first_context_is_dropped():
    # The user speaking with no LLMRunFrame queued opens no session, so the
    # turn gets no reply.
    async with running_peer() as peer:
        async with Conversation(service(peer), LLMContext()) as c:
            await c.speak()
            await asyncio.sleep(0.3)

    assert not peer.handshakes
    assert c.replies() == 0 and not c.errors()


@pytest.mark.asyncio
async def test_a_restored_conversation_preseeds_its_pending_user_turn():
    # The whole history is preseeded, the pending user turn too, and the reply
    # needs no developer instruction first.
    context = LLMContext(
        [
            {"role": "user", "content": "Hi there."},
            {"role": "assistant", "content": "Hello! How can I help?"},
            {"role": "user", "content": "What's the weather in Paris?"},
        ]
    )
    async with running_peer() as peer:
        async with Conversation(service(peer), context) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)

    assert peer.handshakes[0]["session"]["preseeded_history"] == [
        {"role": "user", "text": "Hi there."},
        {"role": "assistant", "text": "Hello! How can I help?"},
        {"role": "user", "text": "What's the weather in Paris?"},
    ]
    sent = [e for e in peer.received if e["type"] != "input_audio_buffer.append"]
    assert [e["type"] for e in sent[:1]] == ["response.create"]
    assert not peer.events("conversation.item.create")
    assert "You said: What's the weather in Paris?" in c.bot_text()
    assert not peer.errors and not c.errors()


@pytest.mark.asyncio
async def test_a_rejected_key_is_a_permanent_error_without_retries():
    async with running_peer(expected_api_key="right-key") as peer:
        llm = MetaRealtimeLLMService(api_key="wrong-key", url=peer.url)
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.errors())
            await c.speak(seconds=0.2, silence=0.2)
            await asyncio.sleep(0.2)

    errors = c.errors()
    assert len(errors) == 1 and "Invalid API key" in errors[0].error
    assert errors[0].category == ErrorCategory.AUTHENTICATION
    assert not llm.is_usable
    assert len(peer.handshakes) == 1


@pytest.mark.asyncio
async def test_failing_sessions_back_off_and_give_up_after_three(fast_retries):
    async with running_peer(reject_sessions=10) as peer:
        llm = service(peer)
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.speak(seconds=0.0, silence=1.0)  # audio throughout adds no attempts
            await c.wait(lambda: not llm.is_usable)
            await c.speak(seconds=0.0, silence=0.2)
            await asyncio.sleep(0.2)

    assert len(peer.handshakes) == 3
    times = peer.handshake_times
    assert all(later - earlier >= 0.04 for earlier, later in zip(times, times[1:]))
    errors = c.errors()
    assert len(errors) == 3
    assert "giving up after 3 failures in a row" in errors[-1].error


@pytest.mark.asyncio
async def test_a_session_that_ends_is_replaced_with_the_history(monkeypatch):
    # A one-second session counts as one that ran.
    monkeypatch.setattr(
        "pipecat.services.meta.realtime.llm.QuickFailureTracker",
        partial(QuickFailureTracker, min_stable_duration=0.5),
    )
    async with running_peer(session_max_seconds=1.0) as peer:
        llm = service(peer, system_instruction="You are a storyteller.")
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: ("assistant", GREETING) in c.messages())
            peer.options.session_max_seconds = None  # only the first session ends
            await c.wait(lambda: len(peer.handshakes) == 2, timeout=5)
            await c.speak()
            await c.wait(lambda: c.replies() >= 2)

    session = peer.handshakes[1]["session"]
    assert session["instructions"] == "You are a storyteller."
    assert session["preseeded_history"] == [OPENING_ENTRY, {"role": "assistant", "text": GREETING}]
    assert not c.errors()


@pytest.mark.asyncio
async def test_a_failed_session_is_retried(fast_retries):
    async with running_peer() as peer:
        llm = service(peer)
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            peer.options.crash_next_sessions = 1  # the first retry fails too
            await peer.crash_all()
            await c.wait(lambda: len(peer.handshakes) >= 3)
            await c.speak()
            await c.wait(lambda: c.replies() >= 2)

    assert llm.is_usable


@pytest.mark.asyncio
async def test_appended_user_and_assistant_messages_reach_the_next_session(log_lines):
    # The server takes no user or assistant text during a session: the messages
    # stay in the context, with a warning and no new session just for them, and
    # the next session preseeds them.
    async with running_peer() as peer:
        llm = service(peer, voice="first")
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: ("assistant", GREETING) in c.messages())
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[
                        {"role": "user", "content": "My name is Ada."},
                        {"role": "assistant", "content": "Nice to meet you, Ada."},
                    ],
                    run_llm=False,
                )
            )
            await c.wait(lambda: ("user", "My name is Ada.") in c.messages())
            await asyncio.sleep(0.2)
            assert len(peer.handshakes) == 1 and c.replies() == 1
            await c.send(
                LLMUpdateSettingsFrame(delta=MetaRealtimeLLMService.Settings(voice="second"))
            )
            await c.wait(lambda: len(peer.handshakes) == 2)

    assert not peer.events("conversation.item.create")
    assert peer.handshakes[1]["session"]["preseeded_history"] == [
        OPENING_ENTRY,
        {"role": "assistant", "text": GREETING},
        {"role": "user", "text": "My name is Ada."},
        {"role": "assistant", "text": "Nice to meet you, Ada."},
    ]
    assert len(_context_only_warnings(log_lines)) == 1
    assert not peer.errors and not c.errors()


def _context_only_warnings(log_lines: list[str]) -> list[str]:
    return [line for line in log_lines if "changes the context only" in line]


@pytest.mark.asyncio
async def test_a_typed_user_message_changes_the_context_only_and_gets_no_reply(log_lines):
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": "Tell me a joke."}], run_llm=True
                )
            )
            await c.wait(lambda: ("user", "Tell me a joke.") in c.messages())
            await asyncio.sleep(0.3)
            assert c.replies() == 1
            # Spoken turns still work.
            await c.speak()
            await c.wait(lambda: c.replies() >= 2)

    (warning,) = _context_only_warnings(log_lines)
    assert "can't add a user message" in warning
    # The text never reached the server, as an item or as an instruction.
    sent = json.dumps(peer.received)
    assert "Tell me a joke." not in sent
    assert not c.errors() and not peer.errors


@pytest.mark.asyncio
async def test_an_append_with_a_user_message_among_others_sends_none_of_them(log_lines):
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[
                        {"role": "developer", "content": "Mention that it's Friday."},
                        {"role": "user", "content": "Tell me a joke."},
                    ]
                )
            )
            await c.wait(lambda: ("user", "Tell me a joke.") in c.messages())
            await asyncio.sleep(0.2)

    assert len(_context_only_warnings(log_lines)) == 1
    assert not peer.events("conversation.item.create")
    assert not c.errors() and not peer.errors


@pytest.mark.asyncio
async def test_an_update_that_adds_a_developer_message_at_the_end_goes_in_as_an_instruction():
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            # The update keeps the first reply, so it is built once the context holds it.
            await c.wait(lambda: c.context.get_messages()[-1]["role"] == "assistant")
            note = {"role": "developer", "content": "Wish the user a good weekend."}
            await c.send(
                LLMMessagesUpdateFrame(messages=[*c.context.get_messages(), note], run_llm=True)
            )
            await c.wait(lambda: c.replies() >= 2)

    (item,) = [e["item"] for e in peer.events("conversation.item.create")]
    assert (item["role"], item["content"][0]["text"]) == (
        "developer",
        "Wish the user a good weekend.",
    )
    assert "Following instructions: Wish the user a good weekend." in c.bot_text()
    assert not c.errors() and not peer.errors


@pytest.mark.asyncio
async def test_an_update_that_removes_a_message_changes_the_context_only(log_lines):
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: ("assistant", GREETING) in c.messages())
            summary = {"role": "developer", "content": "The user was greeted."}
            await c.send(LLMMessagesUpdateFrame(messages=[summary], run_llm=True))
            await c.wait(lambda: c.messages() == [("developer", "The user was greeted.")])
            await asyncio.sleep(0.3)
            # The server's conversation is as it was, so there is nothing new to reply to.
            assert c.replies() == 1

    (warning,) = _context_only_warnings(log_lines)
    assert "can't remove messages" in warning
    assert not peer.events("conversation.item.create")
    assert len(peer.handshakes) == 1
    assert not c.errors() and not peer.errors


@pytest.mark.asyncio
async def test_appended_developer_messages_go_in_as_instructions():
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[{"role": "system", "content": "Mention that it's Friday."}],
                    run_llm=False,
                )
            )
            await c.wait(lambda: len(peer.events("conversation.item.create")) == 1)
            await asyncio.sleep(0.2)
            assert c.replies() == 1
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Wish the user a good weekend."}],
                    run_llm=True,
                )
            )
            await c.wait(lambda: c.replies() >= 2)

    items = [e["item"] for e in peer.events("conversation.item.create")]
    assert [(i["role"], i["content"][0]["text"]) for i in items] == [
        ("developer", "Mention that it's Friday."),
        ("developer", "Wish the user a good weekend."),
    ]
    assert "Following instructions: Wish the user a good weekend." in c.bot_text()
    assert not c.errors() and not peer.errors


@pytest.mark.asyncio
async def test_cancelling_a_reply_that_already_ended_is_not_an_error():
    async with running_peer(done_delay=0.6) as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: len(c.down.of(TTSAudioRawFrame)) == 10)
            await asyncio.sleep(0.1)  # the reply has ended; its response.done hasn't arrived
            await c.send(InterruptionFrame())
            await c.wait(lambda: peer.errors)
            await asyncio.sleep(0.6)

    assert len(peer.events("response.cancel")) == 1
    assert peer.errors[-1] == {"type": "server_error", "message": "No active response to cancel"}
    assert not c.errors()


@pytest.mark.asyncio
async def test_an_interruption_before_the_reply_starts_cancels_it():
    async with running_peer(created_delay=0.3) as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: peer.events("response.create"))
            await c.send(InterruptionFrame())  # before response.created
            await c.wait(lambda: len(peer.events("response.cancel")) == 2)
            await asyncio.sleep(0.3)

    first, second = peer.events("response.cancel")
    assert "response_id" not in first and second["response_id"]
    assert not c.down.of(TTSAudioRawFrame)
    assert not c.errors()


@pytest.mark.asyncio
async def test_audio_still_arriving_from_an_interrupted_reply_is_dropped():
    async with running_peer(reply_chunks=50, chunk_delay=0.02, audio_after_cancel=5) as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: len(c.down.of(TTSAudioRawFrame)) >= 3)
            await c.send(InterruptionFrame())
            await c.wait(lambda: peer.events("response.cancel"))
            await asyncio.sleep(0.3)

    assert len(c.down.of(TTSStartedFrame)) == len(c.down.of(TTSStoppedFrame)) == 1
    assert "late" not in c.bot_text()
    assert len(c.down.of(TTSAudioRawFrame)) < 50


@pytest.mark.asyncio
async def test_reset_conversation_opens_a_new_session_with_the_history():
    async with running_peer() as peer:
        llm = service(peer)
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: ("assistant", GREETING) in c.messages())
            await llm.reset_conversation()
            await c.wait(lambda: len(peer.handshakes) == 2)
            await asyncio.sleep(0.2)

    assert peer.handshakes[1]["session"]["preseeded_history"] == [
        OPENING_ENTRY,
        {"role": "assistant", "text": GREETING},
    ]
    assert c.replies() == 1  # the restored context ends with the bot's turn


@pytest.mark.asyncio
async def test_reset_conversation_speaks_first_when_the_context_ends_with_a_developer_message():
    # How an app restoring a saved conversation has the bot pick it up.
    async with running_peer() as peer:
        llm = service(peer)
        context = opening_context()
        async with Conversation(llm, context) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: ("assistant", GREETING) in c.messages())
            context.add_message({"role": "developer", "content": "Say it's restored."})
            await llm.reset_conversation()
            await c.wait(lambda: c.replies() >= 2)

    assert len(peer.handshakes) == 2
    assert "Following instructions: Say it's restored." in c.bot_text()
    assert peer.instructions_sent() == []


@pytest.mark.asyncio
async def test_a_settings_update_opens_a_new_session():
    async with running_peer() as peer:
        llm = service(peer, voice="first")
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: ("assistant", GREETING) in c.messages())
            await c.send(
                LLMUpdateSettingsFrame(
                    delta=MetaRealtimeLLMService.Settings(endpointing_delay_ms=300)
                )
            )
            await c.wait(lambda: c.errors())
            await c.send(
                LLMUpdateSettingsFrame(delta=MetaRealtimeLLMService.Settings(voice="second"))
            )
            await c.wait(lambda: len(peer.handshakes) == 2)

    voices = [h["session"]["audio"]["output"]["voice"] for h in peer.handshakes]
    assert voices == ["first", "second"]
    assert peer.handshakes[1]["session"]["preseeded_history"] == [
        OPENING_ENTRY,
        {"role": "assistant", "text": GREETING},
    ]
    assert "endpointing_delay_ms" in c.errors()[0].error
    assert llm.is_usable


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages",
    [[], [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]],
    ids=["empty", "ends_with_assistant"],
)
async def test_the_bot_waits_for_the_user_when_the_context_has_nothing_to_answer(messages):
    async with running_peer() as peer:
        async with Conversation(service(peer), LLMContext(messages)) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: len(peer.handshakes) == 1)
            await asyncio.sleep(0.2)
            assert c.replies() == 0
            await c.speak()
            await c.wait(lambda: c.replies() >= 1)

    assert len(peer.events("response.create")) == 0  # Muse answered the turn itself
    assert peer.instructions_sent() == []
    assert not peer.errors


@pytest.mark.asyncio
async def test_a_refused_reply_does_not_leave_the_service_stuck():
    context = LLMContext([{"role": "user", "content": "Hi"}])
    async with running_peer(reject_next_response_creates=1) as peer:
        async with Conversation(service(peer, system_instruction="Be brief."), context) as c:
            await c.send(LLMRunFrame())  # refused
            await c.wait(lambda: c.errors())
            await c.wait(lambda: c.replies() >= 1)  # the frames opened for it are closed
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[{"role": "system", "content": "Say you're still there."}],
                    run_llm=True,
                )
            )
            await c.wait(lambda: "Following instructions: Say you're still there." in c.bot_text())

    assert "Refused by the test" in c.errors()[0].error
    assert c.llm.is_usable


async def _first_handshake(context: LLMContext, **kwargs) -> dict[str, Any]:
    """The first handshake a service built with ``kwargs`` sends for ``context``."""
    async with running_peer() as peer:
        llm = MetaRealtimeLLMService(api_key=kwargs.pop("api_key", "k"), url=peer.url, **kwargs)
        async with Conversation(llm, context, workers=[_FakeBackend()]) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: peer.handshakes)
    return peer.handshakes[0]


@pytest.mark.asyncio
async def test_the_session_delegation_follows_the_delegation_given():
    async def session(tools, **kwargs):
        context = opening_context(tools=tools) if tools else opening_context()
        settings = MetaRealtimeLLMService.Settings(
            system_instruction="You are a weather bot.",
            delegation_instructions="Delegate weather.",
        )
        return (await _first_handshake(context, settings=settings, **kwargs))["session"]

    # Not given: Meta's backend for the context's functions, and none without functions.
    s = await session(weather_tools())
    assert s["delegation"]["type"] == "RESPONSES"
    assert "model" not in s["delegation"]["responses"]
    assert s["delegation"]["responses"]["tools"][0]["name"] == "get_weather"
    assert s["delegation_instructions"] == "Delegate weather."
    assert "delegation" not in await session(None)
    # Given, Responses delegation is configured even with no functions, with what's set.
    s = await session(
        None,
        delegation=MetaRealtimeLLMService.ResponsesDelegation(
            model="muse-ember-1.1",
            instructions="Answer weather questions.",
            reasoning_effort="low",
            parallel_tool_calls=False,
            max_tool_calls_per_answer=3,
        ),
    )
    assert s["delegation"] == {
        "type": "RESPONSES",
        "responses": {
            "model": "muse-ember-1.1",
            "instructions": "Answer weather questions.",
            "parallel_tool_calls": False,
            "max_tool_calls_per_answer": 3,
            "reasoning": {"effort": "low"},
        },
    }
    assert s["delegation_instructions"] == "Delegate weather."
    # Client delegation sends the context's functions nowhere: the backend has its own.
    s = await session(
        weather_tools(),
        delegation=MetaRealtimeLLMService.ClientDelegation(backend="backend"),
    )
    assert s["delegation"] == {"type": "CLIENT"}
    assert s["delegation_instructions"] == "Delegate weather."
    # The developer's instructions go as given.
    assert s["instructions"] == "You are a weather bot."


@pytest.mark.asyncio
async def test_with_delegation_off_the_functions_are_unused_with_a_warning(log_lines):
    async with running_peer() as peer:
        llm = service(peer, delegation=None, delegation_instructions="Delegate weather.")
        async with Conversation(llm, opening_context(tools=weather_tools())) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            # A new session warns no more.
            await c.send(
                LLMUpdateSettingsFrame(delta=MetaRealtimeLLMService.Settings(voice="other"))
            )
            await c.wait(lambda: len(peer.handshakes) == 2)

    for handshake in peer.handshakes:
        assert "delegation" not in handshake["session"]
        assert "delegation_instructions" not in handshake["session"]
    assert sum("the context's functions are unused" in line for line in log_lines) == 1
    assert sum("delegation_instructions is unused" in line for line in log_lines) == 1


@pytest.mark.asyncio
async def test_web_search_adds_the_built_in_tool_to_responses_delegation():
    async def tools(context):
        delegation = MetaRealtimeLLMService.ResponsesDelegation(web_search=True)
        handshake = await _first_handshake(context, delegation=delegation)
        return handshake["session"]["delegation"]["responses"]["tools"]

    # With functions, the built-in tool goes after them.
    with_functions = await tools(opening_context(tools=weather_tools()))
    assert [t.get("name") for t in with_functions] == ["get_weather", None]
    assert with_functions[-1] == {"type": "web_search"}
    # With none, it's the backend's only tool.
    assert await tools(opening_context()) == [{"type": "web_search"}]


@pytest.mark.asyncio
async def test_default_instructions_are_always_sent():
    for context in (opening_context(), opening_context(tools=weather_tools())):
        handshake = await _first_handshake(context)
        assert handshake["session"]["instructions"] == DEFAULT_INSTRUCTIONS


def test_values_past_the_server_limits_are_refused():
    Settings = MetaRealtimeLLMService.Settings
    limit = events.MAX_INSTRUCTIONS_CHARS
    MetaRealtimeLLMService(api_key="k", settings=Settings(system_instruction="x" * limit))
    with pytest.raises(ValueError, match="system_instruction"):
        MetaRealtimeLLMService(api_key="k", settings=Settings(system_instruction="x" * (limit + 1)))
    limit = events.MAX_DELEGATION_INSTRUCTIONS_CHARS
    MetaRealtimeLLMService(api_key="k", settings=Settings(delegation_instructions="x" * limit))
    with pytest.raises(ValueError, match="delegation_instructions"):
        MetaRealtimeLLMService(
            api_key="k", settings=Settings(delegation_instructions="x" * (limit + 1))
        )


@pytest.mark.asyncio
async def test_a_settings_update_past_a_limit_is_ignored_with_an_error():
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            too_long = "x" * (events.MAX_INSTRUCTIONS_CHARS + 1)
            await c.send(
                LLMUpdateSettingsFrame(
                    delta=MetaRealtimeLLMService.Settings(system_instruction=too_long)
                )
            )
            await c.wait(lambda: c.errors())

    assert "system_instruction is limited to" in c.errors()[0].error
    assert len(peer.handshakes) == 1


def test_it_declines_both_llm_with_backend_roles():
    llm = MetaRealtimeLLMService(api_key="k")
    for role in ("frontend", "backend"):
        objection = llm.llm_with_backend_role_objection(role)
        assert objection and "MetaRealtimeLLMService.ClientDelegation" in objection


@pytest.mark.asyncio
async def test_function_results_go_to_their_delegation_and_step_it_once_all_are_in():
    results = {"c1": {"t": 1}, "c2": "done", "c3": "early", "c4": "late"}
    results |= {"c5": "moot", "c6": "held", "c7": "next"}
    answer = {call_id: asyncio.Event() for call_id in results}

    async def f(params):
        if params.tool_call_id == "c1":
            await params.result_callback(
                {"half": True}, properties=FunctionCallResultProperties(is_final=False)
            )
        await answer[params.tool_call_id].wait()
        await params.result_callback(results[params.tool_call_id])

    def outputs() -> list[tuple[str, str]]:
        return [
            (e["item"]["call_id"], e["item"]["output"]["value"])
            for e in peer.events("delegation.item.create")
        ]

    async def settle():
        await asyncio.sleep(0.1)

    async with running_peer() as peer:
        llm = service(peer)
        llm.register_function("f", f, cancel_on_interruption=False)
        async with Conversation(llm, opening_context(tools=weather_tools("f"))) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)

            # d1's step called c1 and c2; d2's is still announcing its calls.
            for call_id, delegation_id in (("c1", "d1"), ("c2", "d1"), ("c3", "d2"), ("c4", "d2")):
                await peer.call_function(delegation_id, call_id, "f")
            await peer.end_step("d1")
            await settle()
            assert outputs() == []  # an intermediate result goes nowhere
            # Results are held until the step runs: live, Muse pairs them with
            # calls in the order they arrive, not by call_id.
            for call_id in ("c1", "c3", "c2"):
                answer[call_id].set()
                await settle()
            # The next step also steps d2, which has a result in and is still announcing calls.
            assert outputs() == []
            await peer.end_step("d2")
            await settle()
            assert outputs() == []
            answer["c4"].set()
            await c.wait(lambda: peer.events("delegation.response.create"))
            # In the order Muse made the calls, whatever order the results came in.
            assert outputs() == [
                ("c1", '{"t": 1}'),
                ("c2", '"done"'),
                ("c3", '"early"'),
                ("c4", '"late"'),
            ]
            # The step names no delegation: the server matches the results to their calls.
            assert peer.events("delegation.response.create") == [
                {"type": "delegation.response.create"}
            ]

            # A delegation that ends drops its open calls: their results have nowhere to go.
            await peer.call_function("d3", "c5", "f")
            await peer.end_step("d3", status="superseded")
            answer["c5"].set()
            await settle()
            # So does a result held for a delegation that then ends.
            await peer.call_function("d4", "c6", "f")
            answer["c6"].set()
            await settle()
            await peer.end_step("d4", status="superseded")
            await settle()
            assert len(outputs()) == 4
            # The next step sends only its own result.
            await peer.call_function("d5", "c7", "f")
            await peer.end_step("d5")
            answer["c7"].set()
            await c.wait(lambda: len(peer.events("delegation.response.create")) == 2)

    assert outputs()[4:] == [("c7", '"next"')]


@pytest.mark.asyncio
async def test_it_connects_to_meta_by_default(monkeypatch):
    urls: list[str] = []

    async def offline(url, **kwargs):
        urls.append(url)
        raise OSError("offline")

    monkeypatch.setattr(llm_module, "websocket_connect", offline)
    async with Conversation(MetaRealtimeLLMService(api_key="k"), opening_context()) as c:
        await c.send(LLMRunFrame())
        await c.wait(lambda: urls)

    assert urls[0] == "wss://api.meta.ai/v1/voice/realtime"


def test_defaults_and_validation():
    # Muse checks the voice itself.
    MetaRealtimeLLMService(api_key="k", settings=MetaRealtimeLLMService.Settings(voice="anything"))
    with pytest.raises(ValueError, match="endpointing_delay_ms"):
        MetaRealtimeLLMService(
            api_key="k", settings=MetaRealtimeLLMService.Settings(endpointing_delay_ms=300)
        )
    with pytest.raises(ValueError, match="turn_detection"):
        MetaRealtimeLLMService(api_key="k", turn_detection="server_vad")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_api_key_is_sent_bare():
    for api_key in ("LLM|1|secret", "Bearer LLM|1|secret"):
        handshake = await _first_handshake(opening_context(), api_key=api_key)
        assert handshake["authorization"] == {"access_token": "LLM|1|secret"}


@pytest.mark.asyncio
async def test_a_turn_muse_heard_no_speech_in_is_not_committed():
    # Muse ends the session over a commit with no speech since the last one.
    async with running_peer() as peer:
        llm = service(peer, turn_detection="manual_endpointing")
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak(seconds=0.0, silence=0.5)
            await c.send(UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())
            await asyncio.sleep(0.3)
            await c.speak()
            await c.send(UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())
            await c.wait(lambda: c.replies() >= 2)

    assert len(peer.events("input_audio_buffer.commit")) == 1
    assert len(peer.handshakes) == 1
    assert "You said: user turn 1" in c.bot_text()
    assert not peer.errors and not c.errors()


@pytest.mark.asyncio
async def test_a_turn_muse_could_not_transcribe_gets_no_reply():
    async with running_peer(fail_transcription=True) as peer:
        llm = service(peer, turn_detection="manual_endpointing")
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await c.send(UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())
            await c.wait(lambda: peer.events("input_audio_buffer.commit"))
            await asyncio.sleep(0.5)

    assert len(peer.events("response.create")) == 1
    assert not c.errors()


@pytest.mark.asyncio
async def test_an_appended_message_is_cut_to_what_an_item_takes():
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.send(
                LLMMessagesAppendFrame(messages=[{"role": "system", "content": "y" * 4500}])
            )
            await c.wait(lambda: len(peer.events("conversation.item.create")) == 1)

    assert peer.events("conversation.item.create")[0]["item"]["content"][0]["text"] == "y" * 3500
    assert not peer.errors


@pytest.mark.asyncio
async def test_audio_held_while_the_session_opens_reaches_muse_in_order(monkeypatch):
    send = ClientConnection.send

    async def congested_send(self, message, text=None):
        await asyncio.sleep(0.01)  # flow control on a congested link
        # websockets 16 and later take ``text`` by keyword only
        await (send(self, message) if text is None else send(self, message, text=text))

    monkeypatch.setattr(ClientConnection, "send", congested_send)
    # 20 ms frames at 24 kHz, each one different and too quiet to count as speech.
    frames = [
        struct.pack("<480h", *(((i * 7 + k) % 251) - 125 for k in range(480))) for i in range(100)
    ]
    async with running_peer(session_created_delay=0.3) as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            # Audio frames overtake the run frame, so they're sent once the session is opening.
            await c.wait(lambda: len(peer.handshakes) == 1)
            for frame in frames:
                await c.send(InputAudioRawFrame(frame, 24000, 1))
                await asyncio.sleep(0.01)
            await c.wait(lambda: len(peer.audio_received) == len(frames) * len(frames[0]))

    assert bytes(peer.audio_received) == b"".join(frames)


@pytest.mark.asyncio
async def test_a_developer_message_appended_while_the_session_opens_goes_in_as_an_instruction():
    async with running_peer(session_created_delay=0.3) as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: len(peer.handshakes) == 1)
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "The user's name is Ada."}],
                    run_llm=False,
                ),
                # Sent whole or not at all, as during a session.
                LLMMessagesAppendFrame(
                    messages=[
                        {"role": "developer", "content": "Ada is calling about her order."},
                        {"role": "user", "content": "Where is my order?"},
                    ],
                    run_llm=False,
                ),
            )
            await c.wait(lambda: c.replies() >= 1)

    assert peer.handshakes[0]["session"]["preseeded_history"] == [OPENING_ENTRY]
    assert peer.instructions_sent() == ["The user's name is Ada."]
    sent = [e["type"] for e in peer.received if e["type"] != "input_audio_buffer.append"]
    assert sent == ["conversation.item.create", "response.create"]
    assert not c.errors() and not peer.errors


@pytest.mark.asyncio
async def test_a_reply_asked_for_while_held_instructions_go_in_follows_them(monkeypatch):
    send = ClientConnection.send
    instruction_sent = asyncio.Event()
    link_drained = asyncio.Event()

    async def congested_send(self, message, text=None):
        # websockets 16 and later take ``text`` by keyword only
        await (send(self, message) if text is None else send(self, message, text=text))
        if '"conversation.item.create"' in message and not instruction_sent.is_set():
            instruction_sent.set()
            await link_drained.wait()  # flow control on a congested link

    monkeypatch.setattr(ClientConnection, "send", congested_send)
    async with running_peer(session_created_delay=0.3) as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: len(peer.handshakes) == 1)
            await c.send(
                *(
                    LLMMessagesAppendFrame(
                        messages=[{"role": "developer", "content": note}], run_llm=False
                    )
                    for note in ("Note A.", "Note B.")
                )
            )
            await c.wait(instruction_sent.is_set)
            asked = len(c.up.of(LLMContextFrame))
            await c.send(
                # Sent whole or not at all, as during a session.
                LLMMessagesAppendFrame(
                    messages=[
                        {"role": "developer", "content": "Ada is calling about her order."},
                        {"role": "user", "content": "Where is my order?"},
                    ],
                    run_llm=False,
                ),
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Late note."}], run_llm=True
                ),
            )
            # The reply request has passed the service.
            await c.wait(lambda: len(c.up.of(LLMContextFrame)) > asked)
            link_drained.set()
            await c.wait(lambda: c.replies() >= 1)

    assert peer.instructions_sent() == ["Note A.", "Note B.", "Late note."]
    sent = [e["type"] for e in peer.received if e["type"] != "input_audio_buffer.append"]
    assert sent == ["conversation.item.create"] * 3 + ["response.create"]
    assert c.bot_text() == "Following instructions: Late note."
    assert not c.errors() and not peer.errors


@pytest.mark.asyncio
async def test_a_message_appended_before_a_retry_is_preseeded_only(monkeypatch):
    monkeypatch.setattr(llm_module, "exponential_backoff_time", lambda *args, **kwargs: 0.3)
    async with running_peer(reject_sessions=1) as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.errors())
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "The user's name is Ada."}],
                    run_llm=False,
                )
            )
            await c.wait(lambda: c.replies() >= 1)

    assert peer.handshakes[1]["session"]["preseeded_history"] == [
        OPENING_ENTRY,
        {"role": "developer", "text": "The user's name is Ada."},
    ]
    assert peer.instructions_sent() == []


@pytest.mark.asyncio
async def test_a_developer_message_appended_after_reset_conversation_is_answered():
    async with running_peer() as peer:
        llm = service(peer)
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: ("assistant", GREETING) in c.messages())
            peer.options.session_created_delay = 0.3
            await llm.reset_conversation()
            await c.wait(lambda: len(peer.handshakes) == 2)
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "Say it's restored."}],
                    run_llm=True,
                )
            )
            await c.wait(lambda: c.replies() >= 2)

    assert "Following instructions: Say it's restored." in c.bot_text()
    assert not c.errors() and not peer.errors


@pytest.mark.asyncio
async def test_a_held_message_an_update_removes_is_not_sent():
    async with running_peer(session_created_delay=0.3) as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: len(peer.handshakes) == 1)
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[{"role": "developer", "content": "The user's name is Ada."}],
                    run_llm=False,
                ),
                LLMMessagesUpdateFrame(
                    messages=[{"role": "developer", "content": OPENING}], run_llm=False
                ),
            )
            await c.wait(lambda: c.replies() >= 1)

    assert peer.instructions_sent() == []
    assert c.bot_text() == GREETING


@pytest.mark.asyncio
async def test_only_the_latest_second_of_audio_is_held_while_a_session_opens():
    # The held audio goes at once when the session opens, and the server
    # closes a session whose audio arrives much faster than real time.
    frames = [bytes([i % 256, 0]) * 480 for i in range(100)]  # 2 s of 20 ms frames, too quiet
    held = b"".join(frames[50:])
    async with running_peer(session_created_delay=0.5) as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: len(peer.handshakes) == 1)
            for frame in frames:
                await c.send(InputAudioRawFrame(frame, 24000, 1))
            await c.wait(lambda: len(peer.audio_received) >= len(held))

    assert bytes(peer.audio_received[: len(held)]) == held


@pytest.mark.asyncio
async def test_reply_after_a_commit_waits_for_the_transcript():
    # live: a response.create sent before Muse has transcribed the committed turn is ignored
    async with running_peer(transcription_delay=0.3) as peer:
        llm = service(peer, turn_detection="manual_endpointing")
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await c.send(UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())
            await c.wait(lambda: c.replies() >= 2)
    creates = peer.events("response.create")
    assert len(creates) == 2  # none sent into the transcription window
    assert peer.instructions_sent() == []  # no nudge for the committed turn


@pytest.mark.asyncio
async def test_a_handshake_closed_as_a_policy_violation_is_an_authentication_error():
    async with running_peer(close_handshakes_with=1008) as peer:
        llm = service(peer)
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.errors())
            await c.speak(seconds=0.2, silence=0.2)
            await asyncio.sleep(0.2)

    errors = c.errors()
    assert len(errors) == 1 and "refused the session" in errors[0].error
    assert errors[0].category == ErrorCategory.AUTHENTICATION
    assert not llm.is_usable
    assert len(peer.handshakes) == 1


@pytest.mark.asyncio
async def test_a_handshake_closed_otherwise_is_retried(fast_retries):
    async with running_peer(close_handshakes_with=1011) as peer:
        llm = service(peer)
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: not llm.is_usable)

    assert len(peer.handshakes) == 3
    errors = c.errors()
    assert len(errors) == 3 and all("closed the connection" in e.error for e in errors)
    assert "giving up after 3 failures in a row" in errors[-1].error


def _server_frame(kind: str, **message) -> str:
    return json.dumps({"event_id": "evt_peer", "type": kind, "message": {"type": kind, **message}})


@pytest.mark.asyncio
async def test_a_malformed_event_is_logged_without_its_values(log_lines):
    transcript = "conversation.item.input_audio_transcription.completed"
    async with running_peer() as peer:
        llm = service(peer)
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await peer.send_raw(_server_frame(transcript, transcript=["what the zebra said"]))
            await c.wait(lambda: any("malformed" in line for line in log_lines))
            await c.speak()
            await c.wait(lambda: c.replies() >= 2)

    warning = next(line for line in log_lines if "malformed" in line)
    assert f"malformed {transcript} event (ValidationError)" in warning
    assert not any("zebra" in line for line in log_lines)
    assert not c.errors()


@pytest.mark.asyncio
async def test_an_error_handling_an_event_is_logged_and_the_session_goes_on(log_lines):
    async with running_peer() as peer:
        llm = service(peer)

        # The service reports an error event from the server as an error, which fails here.
        async def fail(**kwargs):
            raise RuntimeError("what the zebra said")

        llm.push_error = fail
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await peer.send_raw(
                _server_frame("error", error={"type": "server_error", "message": "Hiccup"})
            )
            await c.wait(lambda: any("error handling a error event" in x for x in log_lines))
            await c.speak()
            await c.wait(lambda: c.replies() >= 2)

    error = next(line for line in log_lines if "error handling a error event" in line)
    assert "| ERROR" in error and "(RuntimeError)" in error and "zebra" not in error
    traceback = next(line for line in log_lines if "error handler traceback" in line)
    assert "| DEBUG" in traceback and "RuntimeError" in traceback


@pytest.mark.asyncio
async def test_a_failed_send_is_an_error_but_a_closed_connection_is_not(monkeypatch):
    send = ClientConnection.send
    failures: list[Exception] = []

    async def failing_send(self, message, text=None):
        if failures and "conversation.item.create" in message:
            raise failures.pop()
        # websockets 16 and later take ``text`` by keyword only
        await (send(self, message) if text is None else send(self, message, text=text))

    def note(text: str) -> LLMMessagesAppendFrame:
        return LLMMessagesAppendFrame(messages=[{"role": "developer", "content": text}])

    monkeypatch.setattr(ClientConnection, "send", failing_send)
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            # The receive loop sees a close and opens a new session.
            failures.append(ConnectionClosed(None, None))
            await c.send(note("First note."))
            await c.wait(lambda: not failures)
            await asyncio.sleep(0.1)
            closed_errors = list(c.errors())
            failures.append(RuntimeError("write buffer full"))
            await c.send(note("Second note."))
            await c.wait(lambda: c.errors())

    assert not closed_errors
    assert [e.error for e in c.errors()] == ["Muse Realtime Voice send failed: write buffer full"]
