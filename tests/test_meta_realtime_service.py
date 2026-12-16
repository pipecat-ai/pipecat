#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""MetaRealtimeLLMService between the context aggregators, against a local Muse peer."""

import asyncio
import json
import struct
from typing import Any

import pytest
from loguru import logger
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMMessagesAppendFrame,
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
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.meta.realtime import events
from pipecat.services.meta.realtime import llm as llm_module
from pipecat.services.meta.realtime.llm import (
    DEFAULT_INSTRUCTIONS,
    MetaRealtimeLLMService,
)
from pipecat.utils.errors import ErrorCategory
from pipecat.workers.llm import BackendLLMWorker
from pipecat.workers.llm.backend_llm_worker import BackendError, BackendIdle, BackendOutput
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
    monkeypatch.setattr(llm_module, "_RETRY_MIN_WAIT_SECS", 0.05)
    monkeypatch.setattr(llm_module, "_RETRY_MAX_WAIT_SECS", 0.05)


@pytest.fixture
def log_lines():
    lines: list[str] = []
    handler_id = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    yield lines
    logger.remove(handler_id)


class _SentEvents:
    """Stands in for an open session's connection, recording what's sent."""

    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, data: str):
        self.sent.append(json.loads(data))

    def types(self) -> list[str]:
        return [event["type"] for event in self.sent]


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
    assert "The tool returned forecast 1; forecast 2." in c.bot_text()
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
    assert "The tool returned sunny; sunny." in c.bot_text()
    assert not peer.errors and not c.errors()


class _FakeBackendSession:
    """Stands in for the session with the backend: records what is sent, yields what a test feeds."""

    def __init__(self, worker, backend_name, *, timeout_secs=None):
        self.backend_name = backend_name
        self.timeout_secs = timeout_secs
        self.requests: list[str] = []
        self.closed = False
        self._events: asyncio.Queue = asyncio.Queue()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.closed = True
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self._events.get()
        if event is None:
            raise StopAsyncIteration
        return event

    async def send(self, request: str) -> str:
        self.requests.append(request)
        return "idle"

    def feed(self, *backend_events):
        for event in backend_events:
            self._events.put_nowait(event)


@pytest.fixture
def backend_sessions(monkeypatch) -> list[_FakeBackendSession]:
    """The sessions the service opens with its client-delegation backend, faked."""
    sessions: list[_FakeBackendSession] = []

    def make_session(worker, backend_name, *, timeout_secs=None):
        session = _FakeBackendSession(worker, backend_name, timeout_secs=timeout_secs)
        sessions.append(session)
        return session

    monkeypatch.setattr(llm_module, "_BackendSession", make_session)
    return sessions


def _items(peer, role: str) -> list[str]:
    return [
        e["item"]["content"][0]["text"]
        for e in peer.events("conversation.item.create")
        if e["item"]["role"] == role
    ]


@pytest.mark.asyncio
async def test_client_delegation_hands_the_backend_the_transcript_and_relays_its_answer(
    backend_sessions,
):
    delegated = []
    async with running_peer() as peer:
        llm = service(peer, delegation=MetaRealtimeLLMService.ClientDelegation(backend="backend"))

        @llm.event_handler("on_delegation_created")
        async def on_delegation_created(llm, event):
            delegated.append(event.delegation_id)

        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.speak()
            await c.wait(lambda: backend_sessions and backend_sessions[0].requests)
            session = backend_sessions[0]
            session.feed(
                BackendOutput(text="Checking the forecast.", prefers_spoken=False),
                BackendOutput(text="42 degrees and sunny.", prefers_spoken=True),
                BackendIdle(),
            )
            await c.wait(lambda: "The tool returned 42 degrees and sunny." in c.bot_text())

    assert peer.handshakes[0]["session"]["delegation"] == {"type": "CLIENT"}
    # With none set, the server's default delegation instructions apply.
    assert "delegation_instructions" not in peer.handshakes[0]["session"]
    assert session.backend_name == "backend"
    (request,) = session.requests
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


async def _delegate_once(peer, backend_sessions, **delegation) -> tuple[Conversation, Any]:
    """Run a conversation up to its first client delegation; the caller feeds the backend."""
    llm = service(
        peer, delegation=MetaRealtimeLLMService.ClientDelegation(backend="backend", **delegation)
    )
    c = Conversation(llm, opening_context())
    await c.__aenter__()
    await c.send(LLMRunFrame())
    await c.wait(lambda: c.replies() >= 1)
    await c.speak()
    await c.wait(lambda: backend_sessions and backend_sessions[0].requests)
    return c, backend_sessions[0]


@pytest.mark.asyncio
async def test_a_delegation_that_produced_nothing_spoken_still_answers(backend_sessions):
    async with running_peer() as peer:
        c, session = await _delegate_once(peer, backend_sessions)
        session.feed(BackendOutput(text="Thinking.", prefers_spoken=False), BackendIdle())
        await c.wait(lambda: "finished without an answer" in c.bot_text())
        await c.__aexit__(None, None, None)

    assert _items(peer, "delegation_output") == ["The delegated work finished without an answer."]


@pytest.mark.asyncio
async def test_a_backend_error_ends_the_delegation_with_a_spoken_note(backend_sessions):
    async with running_peer() as peer:
        c, session = await _delegate_once(peer, backend_sessions)
        session.feed(BackendError(error="the provider is down"))
        await c.wait(lambda: "could not be completed" in c.bot_text())
        await c.__aexit__(None, None, None)

    assert _items(peer, "delegation_output") == ["The delegated work could not be completed."]
    assert any("the provider is down" in e.error for e in c.errors())


@pytest.mark.asyncio
async def test_a_delegation_the_backend_takes_too_long_on_is_abandoned(backend_sessions):
    async with running_peer() as peer:
        c, session = await _delegate_once(peer, backend_sessions, timeout_secs=0.3)
        await c.wait(lambda: "could not be completed" in c.bot_text())
        await c.__aexit__(None, None, None)

    assert _items(peer, "delegation_output") == ["The delegated work could not be completed."]
    # Detaching stops the backend's work on it; the service attaches again for the next one.
    assert session.closed and len(backend_sessions) >= 2


@pytest.mark.asyncio
async def test_a_long_backend_answer_is_split_into_items_muse_takes(backend_sessions):
    sentence = "The forecast for the coming week is mild, with rain on and off. "
    answer = sentence * 80  # about 1,300 tokens
    async with running_peer() as peer:
        c, session = await _delegate_once(peer, backend_sessions)
        session.feed(BackendOutput(text=answer, prefers_spoken=True), BackendIdle())
        await c.wait(lambda: "The tool returned" in c.bot_text())
        await c.__aexit__(None, None, None)

    outputs = _items(peer, "delegation_output")
    assert len(outputs) == 2
    assert " ".join(outputs) == answer.strip()
    assert not peer.errors


@pytest.mark.asyncio
async def test_delegations_take_the_backend_one_at_a_time(backend_sessions):
    async with running_peer(delegation_turns={1, 2}) as peer:
        c, session = await _delegate_once(peer, backend_sessions)
        await c.wait(lambda: c.replies() >= 2)  # the bridge
        await c.speak()
        await c.wait(lambda: c.llm._queued_delegations)
        # The second waits until the backend has nothing left to do.
        assert len(session.requests) == 1
        session.feed(BackendOutput(text="62 and raining.", prefers_spoken=True), BackendIdle())
        await c.wait(lambda: len(session.requests) == 2)
        session.feed(BackendOutput(text="Boston is 55.", prefers_spoken=True), BackendIdle())
        await c.wait(lambda: "The tool returned Boston is 55." in c.bot_text())
        await c.__aexit__(None, None, None)

    second = session.requests[1]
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
async def test_a_session_that_ends_is_replaced_with_the_history():
    async with running_peer(session_max_seconds=1.0) as peer:
        llm = service(peer, system_instruction="You are a storyteller.")
        # A one-second session counts as one that ran.
        llm._session_failures.min_stable_duration = 0.5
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
async def test_appended_user_and_assistant_messages_reach_the_next_session():
    # The server takes no user or assistant text during a session: the messages
    # stay in the context, with no new session just for them, and the next
    # session preseeds them.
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
    assert not peer.errors and not c.errors()


@pytest.mark.asyncio
async def test_a_typed_user_message_that_asks_for_a_reply_is_a_non_fatal_error():
    async with running_peer() as peer:
        async with Conversation(service(peer), opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.send(
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": "Tell me a joke."}], run_llm=True
                )
            )
            await c.wait(lambda: c.errors())
            await asyncio.sleep(0.3)
            assert c.replies() == 1
            # Spoken turns still work.
            await c.speak()
            await c.wait(lambda: c.replies() >= 2)

    error = c.errors()[0]
    assert "takes the user's turns as speech" in error.error
    assert not error.fatal
    assert c.llm.is_usable
    # The text never reached the server, as an item or as an instruction.
    sent = json.dumps(peer.received)
    assert "Tell me a joke." not in sent
    assert not peer.errors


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


@pytest.mark.asyncio
async def test_the_session_delegation_follows_the_delegation_given():
    async def handshake(tools, **kwargs):
        llm = MetaRealtimeLLMService(
            api_key="k",
            settings=MetaRealtimeLLMService.Settings(
                system_instruction="You are a weather bot.",
                delegation_instructions="Delegate weather.",
            ),
            **kwargs,
        )
        llm._context = LLMContext(tools=tools) if tools is not None else None
        return (await llm._build_handshake()).session

    # Not given: Meta's backend for the context's functions, and none without functions.
    session = await handshake(weather_tools())
    assert session.delegation.type == "RESPONSES" and session.delegation.responses is not None
    assert session.delegation.responses.model is None
    assert session.delegation.responses.tools[0]["name"] == "get_weather"
    assert session.delegation_instructions == "Delegate weather."
    assert (await handshake(None)).delegation is None
    # Given, Responses delegation is configured even with no functions, with what's set.
    session = await handshake(
        None,
        delegation=MetaRealtimeLLMService.ResponsesDelegation(
            model="muse-ember-1.1",
            instructions="Answer weather questions.",
            reasoning_effort="low",
            parallel_tool_calls=False,
            max_tool_calls_per_answer=3,
        ),
    )
    assert session.delegation.model_dump(exclude_none=True) == {
        "type": "RESPONSES",
        "responses": {
            "model": "muse-ember-1.1",
            "instructions": "Answer weather questions.",
            "parallel_tool_calls": False,
            "max_tool_calls_per_answer": 3,
            "reasoning": {"effort": "low"},
        },
    }
    assert session.delegation_instructions == "Delegate weather."
    # Client delegation sends the context's functions nowhere: the backend has its own.
    session = await handshake(
        weather_tools(),
        delegation=MetaRealtimeLLMService.ClientDelegation(backend="backend"),
    )
    assert session.delegation.model_dump(exclude_none=True) == {"type": "CLIENT"}
    assert session.delegation_instructions == "Delegate weather."
    # The developer's instructions go as given.
    assert session.instructions == "You are a weather bot."


@pytest.mark.asyncio
async def test_with_delegation_off_the_functions_are_unused_with_a_warning(log_lines):
    llm = MetaRealtimeLLMService(
        api_key="k",
        settings=MetaRealtimeLLMService.Settings(delegation_instructions="Delegate weather."),
        delegation=None,
    )
    llm._context = LLMContext(tools=weather_tools())
    session = (await llm._build_handshake()).session
    await llm._build_handshake()

    assert session.delegation is None and session.delegation_instructions is None
    assert sum("the context's functions are unused" in line for line in log_lines) == 1
    assert sum("delegation_instructions is unused" in line for line in log_lines) == 1


@pytest.mark.asyncio
async def test_web_search_adds_the_built_in_tool_to_responses_delegation():
    async def delegation(tools):
        llm = MetaRealtimeLLMService(
            api_key="k", delegation=MetaRealtimeLLMService.ResponsesDelegation(web_search=True)
        )
        llm._context = LLMContext(tools=tools) if tools is not None else None
        return (await llm._build_handshake()).session.delegation

    # With functions, the built-in tool goes after them.
    tools = (await delegation(weather_tools())).responses.tools
    assert [t.get("name") for t in tools] == ["get_weather", None]
    assert tools[-1] == {"type": "web_search"}
    # With none, it's the backend's only tool.
    assert (await delegation(None)).responses.tools == [{"type": "web_search"}]


@pytest.mark.asyncio
async def test_default_instructions_are_always_sent():
    llm = MetaRealtimeLLMService(api_key="k")
    assert (await llm._build_handshake()).session.instructions == DEFAULT_INSTRUCTIONS
    llm._context = LLMContext(tools=weather_tools())
    assert (await llm._build_handshake()).session.instructions == DEFAULT_INSTRUCTIONS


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
    llm = MetaRealtimeLLMService(api_key="k")
    connection = _SentEvents()
    llm._websocket = connection  # type: ignore[assignment]

    async def run_nothing(*args):
        pass

    llm._run_delegated_call = run_nothing  # type: ignore[method-assign]

    def result(call_id, value, *, is_final=True):
        return FunctionCallResultFrame(
            function_name="f",
            tool_call_id=call_id,
            arguments={},
            result=value,
            properties=FunctionCallResultProperties(is_final=is_final),
        )

    def step_done(delegation_id, **fields):
        return events.DelegationResponseDoneEvent(
            type="delegation.response.done", delegation_id=delegation_id, **fields
        )

    # d1's step called c1 and c2; d2's is still announcing its calls.
    for call_id, delegation_id in (("c1", "d1"), ("c2", "d1"), ("c3", "d2"), ("c4", "d2")):
        await llm._handle_server_event(
            events.DelegationToolCallEvent(
                type="delegation.tool_call", delegation_id=delegation_id, call_id=call_id, name="f"
            )
        )
    await llm._handle_server_event(step_done("d1", status="completed"))

    await llm._send_function_call_result(result("c1", {"half": True}, is_final=False))
    assert connection.sent == []
    # Results are held until the step runs: live, Muse pairs them with calls in
    # the order they arrive, not by call_id.
    await llm._send_function_call_result(result("c1", {"t": 1}))
    await llm._send_function_call_result(result("c3", "early"))
    await llm._send_function_call_result(result("c2", "done"))
    # The next step also steps d2, which has a result in and is still announcing calls.
    assert connection.sent == []
    await llm._handle_server_event(step_done("d2", status="completed"))
    assert connection.sent == []
    await llm._send_function_call_result(result("c4", "late"))
    assert connection.types() == ["delegation.item.create"] * 4 + ["delegation.response.create"]
    # In the order Muse made the calls, whatever order the results came in.
    calls = [e["message"]["item"]["call_id"] for e in connection.sent[:4]]
    outputs = [e["message"]["item"]["output"]["value"] for e in connection.sent[:4]]
    assert calls == ["c1", "c2", "c3", "c4"]
    assert outputs == ['{"t": 1}', "done", "early", "late"]
    # The step names no delegation: the server matches the results to their calls.
    assert connection.sent[4]["message"] == {"type": "delegation.response.create"}

    # A delegation that ends drops its open calls: their results have nowhere to go.
    await llm._handle_server_event(
        events.DelegationToolCallEvent(
            type="delegation.tool_call", delegation_id="d3", call_id="c5", name="f"
        )
    )
    await llm._handle_server_event(step_done("d3", status="superseded"))
    await llm._send_function_call_result(result("c5", "moot"))
    assert len(connection.sent) == 5

    # So does a result held for a delegation that then ends.
    await llm._handle_server_event(
        events.DelegationToolCallEvent(
            type="delegation.tool_call", delegation_id="d4", call_id="c6", name="f"
        )
    )
    await llm._send_function_call_result(result("c6", "held"))
    await llm._handle_server_event(step_done("d4", status="superseded"))
    assert len(connection.sent) == 5 and not llm._held_results and not llm._call_numbers
    llm._websocket = None


def test_defaults_and_validation():
    llm = MetaRealtimeLLMService(api_key="k")
    assert llm._url == "wss://api.meta.ai/v1/voice/realtime"
    assert llm._settings.model == "muse-realtime-voice-1.0"
    # Muse checks the voice itself.
    MetaRealtimeLLMService(api_key="k", settings=MetaRealtimeLLMService.Settings(voice="anything"))
    with pytest.raises(ValueError, match="endpointing_delay_ms"):
        MetaRealtimeLLMService(
            api_key="k", settings=MetaRealtimeLLMService.Settings(endpointing_delay_ms=300)
        )
    with pytest.raises(ValueError, match="turn_detection"):
        MetaRealtimeLLMService(api_key="k", turn_detection="server_vad")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_access_token_is_sent_as_given():
    llm = MetaRealtimeLLMService(access_token="issued-secret")
    assert (await llm._build_handshake()).authorization.access_token == "issued-secret"
    llm = MetaRealtimeLLMService(api_key="k", access_token="issued-secret")
    assert (await llm._build_handshake()).authorization.access_token == "issued-secret"
    with pytest.raises(ValueError):
        MetaRealtimeLLMService()


@pytest.mark.asyncio
async def test_api_key_is_sent_bare():
    llm = MetaRealtimeLLMService(api_key="LLM|1|secret")
    assert (await llm._build_handshake()).authorization.access_token == "LLM|1|secret"
    llm = MetaRealtimeLLMService(api_key="Bearer LLM|1|secret")
    assert (await llm._build_handshake()).authorization.access_token == "LLM|1|secret"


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
            waiting_for_transcript = llm._reply_on_transcript

    assert not waiting_for_transcript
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
async def test_only_the_latest_second_of_audio_is_held_while_a_session_opens(monkeypatch):
    # The held audio goes at once when the session opens, and the server
    # closes a session whose audio arrives much faster than real time.
    llm = MetaRealtimeLLMService(api_key="k")
    monkeypatch.setattr(llm, "_start_session", lambda delay=0.0: True)
    frames = [bytes([i % 256, 0]) * 480 for i in range(100)]  # 2 s of 20 ms frames
    for frame in frames:
        await llm._send_user_audio(InputAudioRawFrame(frame, 24000, 1))

    assert llm_module._PENDING_AUDIO_BYTES == 24000 * 2
    assert bytes(llm._pending_audio) == b"".join(frames[50:])


@pytest.mark.asyncio
async def test_silence_keeps_an_idle_session_open_and_starts_no_turn(monkeypatch):
    monkeypatch.setattr(llm_module, "_IDLE_SILENCE_AFTER_SECS", 0.3)
    monkeypatch.setattr(llm_module, "_SILENCE_CHUNK_SECS", 0.05)
    loop = asyncio.get_running_loop()
    async with running_peer() as peer:
        llm = service(peer, turn_detection="manual_endpointing")
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await c.wait(lambda: peer.audio_bytes_received >= 24000 * 2 * 0.5)
            idle_for = loop.time() - peer.handshake_times[0]
            silence = bytes(peer.audio_received)
            # No speech in the silence, so push-to-talk commits nothing.
            await c.send(UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())
            await asyncio.sleep(0.2)
            commits_after_silence = len(peer.events("input_audio_buffer.commit"))
            # The user's audio resumes; its turn is committed and answered.
            await c.speak()
            await c.send(UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())
            await c.wait(lambda: c.replies() >= 2)

    assert silence and not any(silence)
    # Sent in real time, never faster.
    assert len(silence) <= (idle_for - 0.3) * 24000 * 2 * 1.1
    assert commits_after_silence == 0
    assert len(peer.events("input_audio_buffer.commit")) == 1
    assert len(peer.handshakes) == 1
    assert llm._idle_task is None
    assert not peer.errors and not c.errors()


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


@pytest.mark.asyncio
async def test_a_handshake_with_no_answer_is_retried(fast_retries, monkeypatch):
    monkeypatch.setattr(llm_module, "_HANDSHAKE_TIMEOUT_SECS", 0.1)
    async with running_peer(session_created_delay=0.5) as peer:
        llm = service(peer)
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: not llm.is_usable)

    assert len(peer.handshakes) == 3
    errors = c.errors()
    assert len(errors) == 3 and all("didn't open the session" in e.error for e in errors)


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
        handle = llm._handle_server_event

        async def fail_on_safety_violations(event):
            if isinstance(event, events.SafetyViolationEvent):
                raise RuntimeError("what the zebra said")
            await handle(event)

        llm._handle_server_event = fail_on_safety_violations
        async with Conversation(llm, opening_context()) as c:
            await c.send(LLMRunFrame())
            await c.wait(lambda: c.replies() >= 1)
            await peer.send_raw(_server_frame("safety_violation", violation_type="PROMPT"))
            await c.wait(lambda: any("error handling a safety_violation" in x for x in log_lines))
            await c.speak()
            await c.wait(lambda: c.replies() >= 2)

    error = next(line for line in log_lines if "error handling a safety_violation" in line)
    assert "| ERROR" in error and "(RuntimeError)" in error and "zebra" not in error
    traceback = next(line for line in log_lines if "safety_violation handler traceback" in line)
    assert "| DEBUG" in traceback and "RuntimeError" in traceback
    assert not c.errors()


class _FailingConnection:
    """Stands in for an open session's connection whose sends fail."""

    def __init__(self, error: Exception):
        self.error = error

    async def send(self, data: str):
        raise self.error


@pytest.mark.asyncio
async def test_a_failed_send_is_an_error_but_a_closed_connection_is_not():
    llm = MetaRealtimeLLMService(api_key="k")
    errors: list[dict] = []

    async def push_error(**kwargs):
        errors.append(kwargs)

    llm.push_error = push_error
    # The receive loop sees a close and opens a new session.
    llm._websocket = _FailingConnection(ConnectionClosed(None, None))
    await llm._send(events.ResponseCreateEvent())
    assert not errors
    llm._websocket = _FailingConnection(RuntimeError("write buffer full"))
    await llm._send(events.ResponseCreateEvent())
    llm._websocket = None
    assert len(errors) == 1
    assert errors[0]["error_msg"] == "Muse Realtime Voice send failed: write buffer full"
