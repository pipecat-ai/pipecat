#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for DeepgramFluxTTSService."""

import asyncio
import json
import time
import unittest
from contextlib import asynccontextmanager
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import pytest
import websockets
from loguru import logger
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    EndFrame,
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesTransformFrame,
    LLMTextFrame,
    PipelineFlushFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService, DeepgramFluxTTSSettings
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.workers.runner import WorkerRunner
from tests.websocket_service_helpers import (
    ConnectRecorder,
    FakeClock,
    LogRecorder,
    ModuleAsyncio,
    ServiceRun,
    WebsocketServer,
    wait_until,
)

AUDIO_CHUNK_1 = b"\x00\x01" * 512
AUDIO_CHUNK_2 = b"\x02\x03" * 512


def _flux_server_handler(
    captured: dict,
    *,
    warning_first: bool = False,
    end_turn: bool = True,
    reject_configure: bool = False,
    audio_delay: float = 0,
    last_chunk: bytes = AUDIO_CHUNK_2,
    interrupt_reply: dict | None = None,
    interrupt_reply_delay: float = 0,
):
    """Build a fake Flux TTS server handler following the documented turn flow.

    With ``end_turn=False`` the handler withholds SpeechMetadata, leaving the
    turn open the way it is while Flux is still synthesizing audio. With
    ``reject_configure=True`` it answers a Configure with ConfigureFailure.
    ``last_chunk`` is the turn's audio after Flushed, and ``interrupt_reply``
    answers an Interrupt ``interrupt_reply_delay`` seconds after it arrives.
    """

    async def reply_later(ws, message: dict):
        await asyncio.sleep(interrupt_reply_delay)
        try:
            await ws.send(json.dumps(message))
        except websockets.ConnectionClosed:
            pass

    async def handler(ws):
        replies = set()
        captured["request_path"] = ws.request.path
        captured.setdefault("request_paths", []).append(ws.request.path)
        captured["auth_header"] = ws.request.headers.get("Authorization")
        captured["socket"] = ws

        try:
            async for raw in ws:
                msg = json.loads(raw)
                captured["messages"].append(msg)
                if msg.get("type") == "Speak" and not captured.get("speech_started"):
                    captured["speech_started"] = True
                    await ws.send(
                        json.dumps(
                            {
                                "type": "Connected",
                                "request_id": "test-request",
                                "model_name": "flux-alexis-en",
                            }
                        )
                    )
                    if warning_first:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "Warning",
                                    "code": "TEXT_TRUNCATED",
                                    "description": "Input text was truncated.",
                                }
                            )
                        )
                    await ws.send(json.dumps({"type": "SpeechStarted", "speech_id": "dg_sp_test"}))
                elif msg.get("type") == "Configure" and reject_configure:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "ConfigureFailure",
                                "code": "SPEED_OUT_OF_RANGE",
                                "field": "speed",
                                "value": msg.get("speed"),
                                "description": "Speed must be between 0.5 and 1.5.",
                            }
                        )
                    )
                elif msg.get("type") == "Interrupt" and interrupt_reply:
                    reply = asyncio.create_task(reply_later(ws, interrupt_reply))
                    replies.add(reply)
                    reply.add_done_callback(replies.discard)
                elif msg.get("type") == "Flush":
                    await asyncio.sleep(audio_delay)
                    # Flux sends the flush ack before the turn's remaining
                    # audio; SpeechMetadata arrives only after all audio.
                    await ws.send(AUDIO_CHUNK_1)
                    await ws.send(json.dumps({"type": "Flushed", "speech_id": "dg_sp_test"}))
                    await ws.send(last_chunk)
                    if end_turn:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "SpeechMetadata",
                                    "speech_id": "dg_sp_test",
                                    "audio_duration_ms": 100,
                                    "input_character_count": 17,
                                    "billable_character_count": 17,
                                }
                            )
                        )
        except websockets.ConnectionClosed:
            pass

    return handler


@pytest.mark.asyncio
async def test_flux_tts_protocol_roundtrip():
    """Speak/Flush are sent, and audio (including post-Flushed audio) is emitted."""
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
        )

        down_frames, up_frames = await run_test(
            tts_service,
            frames_to_send=[
                TTSSpeakFrame(text="Hello from Flux."),
                SleepFrame(sleep=0.3),
                # The output transport sends this once playback ends; run_test
                # has no transport.
                BotStoppedSpeakingFrame(),
            ],
        )

    frame_types = [type(frame) for frame in down_frames]
    assert TTSStartedFrame in frame_types
    assert TTSAudioRawFrame in frame_types
    assert TTSStoppedFrame in frame_types
    assert not any(isinstance(frame, ErrorFrame) for frame in down_frames + up_frames)

    audio_frames = [frame for frame in down_frames if isinstance(frame, TTSAudioRawFrame)]
    assert all(frame.sample_rate == 24000 for frame in audio_frames)
    assert all(frame.num_channels == 1 for frame in audio_frames)
    # Audio sent after Flushed but before SpeechMetadata must not be dropped.
    assert b"".join(frame.audio for frame in audio_frames) == AUDIO_CHUNK_1 + AUDIO_CHUNK_2

    assert captured["auth_header"] == "Token test-key"
    query = parse_qs(urlparse(captured["request_path"]).query)
    assert query["model"] == ["flux-heather-en"]
    assert query["encoding"] == ["linear16"]
    assert query["sample_rate"] == ["24000"]

    types_sent = [m.get("type") for m in captured["messages"]]
    assert "Flush" in types_sent
    speak_msg = next(m for m in captured["messages"] if m.get("type") == "Speak")
    # In the default token streaming mode, text is sent verbatim.
    assert speak_msg["text"] == "Hello from Flux."


@pytest.mark.asyncio
async def test_flux_uninterruptible_speech_waits_for_audio_after_interruption():
    """An uninterruptible utterance survives barge-in before Flux returns its audio."""
    captured: dict = {"messages": []}
    async with serve(_flux_server_handler(captured, audio_delay=0.2), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        tts = DeepgramFluxTTSService(
            api_key="test-key", url=f"ws://{host}:{port}/v2/speak", sample_rate=24000
        )
        speech = TTSSpeakFrame("Mm-hmm.", append_to_context=False)
        speech.interruptible = False
        down, up = await asyncio.wait_for(
            run_test(
                tts,
                frames_to_send=[
                    speech,
                    SleepFrame(sleep=0.05),
                    VADUserStartedSpeakingFrame(),
                    InterruptionFrame(),
                    SleepFrame(sleep=0.3),
                    BotStoppedSpeakingFrame(),
                ],
            ),
            timeout=5,
        )
    assert not any(message["type"] == "Interrupt" for message in captured["messages"])
    assert not any(isinstance(frame, ErrorFrame) for frame in down + up)
    audio = [frame for frame in down if isinstance(frame, TTSAudioRawFrame)]
    assert b"".join(frame.audio for frame in audio) == AUDIO_CHUNK_1 + AUDIO_CHUNK_2
    text = [frame for frame in down if isinstance(frame, TTSTextFrame)]
    assert [frame.text for frame in text] == ["Mm-hmm."]
    assert all(not frame.interruptible for frame in audio + text)


@pytest.mark.asyncio
async def test_flux_tts_token_streaming_sends_tokens_verbatim():
    """In the default TOKEN mode, LLM tokens map 1:1 to Speak messages, unaltered."""
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
        )

        down_frames, up_frames = await run_test(
            tts_service,
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("Unbelieva"),
                LLMTextFrame("ble"),
                LLMTextFrame(" isn't it?"),
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert not any(isinstance(frame, ErrorFrame) for frame in down_frames + up_frames)
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down_frames)

    speak_texts = [m["text"] for m in captured["messages"] if m.get("type") == "Speak"]
    # No spaces may be inserted between tokens: Flux never strips whitespace
    # between Speak messages, so an added space would split words.
    assert speak_texts == ["Unbelieva", "ble", " isn't it?"]
    assert [m.get("type") for m in captured["messages"]].count("Flush") == 1


@pytest.mark.asyncio
async def test_flux_tts_sentence_mode_appends_trailing_space():
    """In SENTENCE mode a trailing space separates consecutive generations."""
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
            text_aggregation_mode=TextAggregationMode.SENTENCE,
        )

        down_frames, up_frames = await run_test(
            tts_service,
            frames_to_send=[
                TTSSpeakFrame(text="Hello from Flux."),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert not any(isinstance(frame, ErrorFrame) for frame in down_frames + up_frames)
    speak_msg = next(m for m in captured["messages"] if m.get("type") == "Speak")
    assert speak_msg["text"] == "Hello from Flux. "


@pytest.mark.asyncio
async def test_flux_tts_interruption_sends_interrupt_and_keeps_connection():
    """Interrupt reports the audio played, only when it has advanced, without reconnecting."""
    captured: dict = {"messages": []}
    handler = _flux_server_handler(captured, end_turn=False, audio_delay=0.3)

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
        )

        await run_test(
            tts_service,
            frames_to_send=[
                TTSSpeakFrame(text="Hello from Flux."),
                SleepFrame(sleep=0.5),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
                # Interrupted before any of its audio arrives, so no more has played.
                TTSSpeakFrame(text="Still here."),
                SleepFrame(sleep=0.1),
                InterruptionFrame(),
                # The server reads the Interrupt once its audio delay is over.
                SleepFrame(sleep=0.4),
            ],
        )

    assert len(captured["request_paths"]) == 1
    # The first turn's 42 ms of audio has all played.
    interrupts = [m for m in captured["messages"] if m.get("type") == "Interrupt"]
    assert interrupts == [
        {"type": "Interrupt", "playback_offset": {"type": "time_ms", "value": 42}},
        {"type": "Interrupt"},
    ]
    speak_texts = [m["text"] for m in captured["messages"] if m.get("type") == "Speak"]
    assert speak_texts == ["Hello from Flux.", "Still here."]


@pytest.mark.asyncio
async def test_flux_tts_interruption_leaves_no_active_audio_context():
    """A barge-in sends Interrupt and leaves no context for in-flight audio.

    Binary frames carry no speech_id, so audio is attributed to whichever
    context is active. Clearing it is what keeps audio the server generated
    before it processed the Interrupt out of the next turn.
    """
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured, end_turn=False), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
        )

        await run_test(
            tts_service,
            frames_to_send=[
                TTSSpeakFrame(text="Hello from Flux."),
                SleepFrame(sleep=0.2),
                InterruptionFrame(),
                SleepFrame(sleep=0.2),
            ],
        )

    assert any(m.get("type") == "Interrupt" for m in captured["messages"])
    assert tts_service.get_active_audio_context_id() is None
    assert not tts_service.get_audio_contexts()


@asynccontextmanager
async def _flux_session(**options):
    """Run Flux with a peer that only sends the messages the test asks it to."""
    server = WebsocketServer()
    recorder = ConnectRecorder()
    with recorder.patching():
        async with server.serving():
            tts = DeepgramFluxTTSService(
                api_key="test-key", url=server.uri, sample_rate=24000, **options
            )
            async with ServiceRun(tts).running() as run:
                yield run, server, recorder


async def _deliver(peer, *messages):
    """Wait for the receiver to read past the last injected message."""
    with LogRecorder().installed() as logs:
        for message in messages:
            await peer.send(message if isinstance(message, bytes) else json.dumps(message))
        await peer.send(json.dumps({"type": "SessionMetadata", "request_id": "drain-marker"}))
        await logs.wait_for("drain-marker")


@pytest.mark.asyncio
@pytest.mark.parametrize("late", ["audio", "metadata", "both"])
async def test_flux_tts_unspoken_turn_ignores_late_provider_output(late):
    """After a barge-in a reply without text must stay silent, and the next one must play."""
    async with _flux_session(max_consecutive_zero_audio_contexts=1) as (run, server, _):
        peer = await server.connection(0)
        await run.worker.queue_frame(TTSSpeakFrame("Cut off."))
        await peer.wait_received(2)
        await run.worker.queue_frame(InterruptionFrame())
        await peer.wait_received(3)
        assert [json.loads(m)["type"] for m in peer.received] == ["Speak", "Flush", "Interrupt"]

        # Flux need not acknowledge the interrupt before the next LLM response starts.
        await run.send(LLMFullResponseStartFrame())
        assert run.service.get_active_audio_context_id() is not None
        messages = []
        if late != "metadata":
            messages.append(AUDIO_CHUNK_1)
        if late != "audio":
            messages.append({"type": "SpeechMetadata", "speech_id": "cut-off"})
        await _deliver(peer, *messages)
        await run.send(LLMFullResponseEndFrame())
        assert not run.downstream.of_type(TTSAudioRawFrame, TTSStoppedFrame)
        assert not run.error_messages
        assert run.service.is_usable

        await run.worker.queue_frame(TTSSpeakFrame("Back again."))
        await peer.wait_received(5)
        assert [json.loads(m)["type"] for m in peer.received[3:]] == ["Speak", "Flush"]
        await _deliver(peer, AUDIO_CHUNK_2, {"type": "SpeechMetadata", "speech_id": "next"})
        assert await run.worker.flush_pipeline()
        assert [f.audio for f in run.downstream.of_type(TTSAudioRawFrame)] == [AUDIO_CHUNK_2]
        assert len(run.downstream.of_type(TTSStoppedFrame)) == 1
        assert not run.error_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [True, False])
async def test_flux_tts_silent_spoken_turn_still_reports_an_error(reply):
    """A real request that returns no audio still counts as a silent context."""
    async with _flux_session(stop_frame_timeout_s=0.5) as (run, server, _):
        peer = await server.connection(0)
        await run.worker.queue_frame(TTSSpeakFrame("Hello."))
        await peer.wait_received(2)
        if reply:
            await _deliver(peer, {"type": "SpeechMetadata"})
        await run.wait_errors(1)
        assert "completed with no audio" in run.error_messages[0]
        assert run.service.is_usable
        assert await run.worker.flush_pipeline()
        assert not run.downstream.of_type(TTSAudioRawFrame)


@pytest.mark.asyncio
async def test_flux_tts_late_completion_does_not_silence_an_open_spoken_turn():
    """A completion already in flight can arrive after the next turn's first Speak."""
    async with _flux_session() as (run, server, _):
        peer = await server.connection(0)
        await run.worker.queue_frame(TTSSpeakFrame("Cut off."))
        await peer.wait_received(2)
        await run.worker.queue_frame(InterruptionFrame())
        await peer.wait_received(3)
        await run.send(LLMFullResponseStartFrame())
        await run.worker.queue_frame(LLMTextFrame("Back again."))
        await peer.wait_received(4)
        assert json.loads(peer.received[-1])["type"] == "Speak"

        await _deliver(peer, {"type": "SpeechMetadata", "speech_id": "previous"})
        await wait_until(
            lambda: not run.service.get_audio_contexts(),
            "the playback queue to drain before the next turn's audio arrives",
        )
        await _deliver(peer, {"type": "SpeechStarted", "speech_id": "current"}, AUDIO_CHUNK_2)
        assert run.service.get_audio_contexts()
        await run.worker.queue_frame(LLMFullResponseEndFrame())
        await peer.wait_received(5)
        assert json.loads(peer.received[-1])["type"] == "Flush"
        await _deliver(peer, {"type": "SpeechMetadata", "speech_id": "current"})
        assert await run.worker.flush_pipeline()
        assert [f.audio for f in run.downstream.of_type(TTSAudioRawFrame)] == [AUDIO_CHUNK_2]


@pytest.mark.asyncio
async def test_flux_tts_accepts_audio_while_speak_send_is_pending():
    """The receiver can see audio before the first send finishes."""
    async with _flux_session() as (run, server, recorder):
        peer = await server.connection(0)
        socket = recorder.connections[0]
        send = socket.send

        async def speak(message):
            await send(message)
            if json.loads(message)["type"] == "Speak":
                await _deliver(peer, {"type": "Connected"}, AUDIO_CHUNK_1)

        with patch.object(socket, "send", speak):
            await run.worker.queue_frame(TTSSpeakFrame("Hello."))
            await peer.wait_received(2)
        await _deliver(peer, {"type": "SpeechMetadata"})
        assert await run.worker.flush_pipeline()
        assert [f.audio for f in run.downstream.of_type(TTSAudioRawFrame)] == [AUDIO_CHUNK_1]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
async def test_flux_tts_first_speak_send_failure_disowns_context(error):
    """A cancelled or failed first send leaves no speech for the provider to finish."""
    async with _flux_session() as (run, server, recorder):
        await run.send(LLMFullResponseStartFrame())
        context_id = run.service.get_active_audio_context_id()
        with patch.object(recorder.connections[0], "send", side_effect=error("send stopped")):
            result = run.service.run_tts("Hello", context_id)
            if error is asyncio.CancelledError:
                with pytest.raises(asyncio.CancelledError):
                    await anext(result)
            else:
                assert isinstance(await anext(result), ErrorFrame)
            await result.aclose()
        peer = await server.connection(0)
        await _deliver(peer, AUDIO_CHUNK_1, {"type": "SpeechMetadata"})
        await run.send(LLMFullResponseEndFrame())
        assert not run.downstream.of_type(TTSAudioRawFrame, TTSStoppedFrame)
        assert not peer.received


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True])
async def test_flux_tts_late_audio_after_playback_timeout(interrupt):
    """A late chunk can resume a spoken turn, unless the user interrupted it."""
    async with _flux_session(stop_frame_timeout_s=0.3) as (run, server, recorder):
        peer = await server.connection(0)
        await run.send(LLMFullResponseStartFrame())
        context_id = run.service.get_active_audio_context_id()
        await run.worker.queue_frame(LLMTextFrame("Hello."))
        await peer.wait_received(1)
        await _deliver(peer, AUDIO_CHUNK_1)
        await wait_until(
            lambda: (
                run.downstream.of_type(TTSAudioRawFrame) and not run.service.get_audio_contexts()
            ),
            "the first audio context to time out",
        )
        assert run.service.get_active_audio_context_id() == context_id
        if interrupt:
            await run.send(InterruptionFrame(), LLMFullResponseStartFrame())
        else:
            # A failed second send doesn't invalidate the already accepted first one.
            with patch.object(recorder.connections[0], "send", side_effect=OSError("later")):
                frames = [f async for f in run.service.run_tts("Later", context_id)]
                assert isinstance(frames[0], ErrorFrame)
        await _deliver(peer, AUDIO_CHUNK_2, {"type": "SpeechMetadata"})
        await run.send(LLMFullResponseEndFrame())
        audio = run.downstream.of_type(TTSAudioRawFrame)
        assert [f.audio for f in audio] == (
            [AUDIO_CHUNK_1] if interrupt else [AUDIO_CHUNK_1, AUDIO_CHUNK_2]
        )
        assert all(f.context_id == context_id for f in audio)
        assert not run.error_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("change_voice", [True, False])
async def test_flux_tts_new_connection_starts_without_earlier_speech(change_voice):
    """Both a settings change and automatic reconnection replace the speech session."""
    async with _flux_session() as (run, server, _):
        peer = await server.connection(0)
        await run.send(LLMFullResponseStartFrame())
        context_id = run.service.get_active_audio_context_id()
        assert [f async for f in run.service.run_tts("Hello", context_id)] == [None]
        await peer.wait_received(1)
        if change_voice:
            await run.send(
                TTSUpdateSettingsFrame(delta=DeepgramFluxTTSSettings(voice="flux-ava-en"))
            )
        else:
            await peer.close()
        replacement = await server.connection(1)
        await _deliver(replacement, AUDIO_CHUNK_1, {"type": "SpeechMetadata"})
        await run.send(LLMFullResponseEndFrame())
        assert not run.downstream.of_type(TTSAudioRawFrame, TTSStoppedFrame)
        assert not replacement.received


@pytest.mark.asyncio
async def test_flux_tts_completed_turn_is_not_interrupted():
    """A barge-in after the turn ended server-side sends no Interrupt.

    A context is removed once its SpeechMetadata arrives, so an interruption
    past that point has no turn left to cancel.
    """
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
        )

        await run_test(
            tts_service,
            frames_to_send=[
                TTSSpeakFrame(text="Hello from Flux."),
                SleepFrame(sleep=0.3),
                InterruptionFrame(),
                SleepFrame(sleep=0.2),
            ],
        )

    assert not any(m.get("type") == "Interrupt" for m in captured["messages"])


# Two seconds of 24 kHz audio, still playing when a test barges in.
LONG_AUDIO = b"\x00\x00" * 48000


async def _barge_in(speech: TTSSpeakFrame, **handler_kwargs) -> tuple[list[dict], list]:
    """Speak, barge in while the audio plays and return what Flux received and the frames."""
    captured: dict = {"messages": []}
    handler = _flux_server_handler(captured, last_chunk=LONG_AUDIO, **handler_kwargs)

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
        )

        down_frames, _ = await run_test(
            tts_service,
            frames_to_send=[
                speech,
                SleepFrame(sleep=0.3),
                InterruptionFrame(),
                SleepFrame(sleep=0.2),
            ],
        )

    return captured["messages"], down_frames


def _transforms(frames) -> list:
    return [frame.transform for frame in frames if isinstance(frame, LLMMessagesTransformFrame)]


@pytest.mark.asyncio
async def test_flux_tts_interrupts_a_finished_turn_that_is_still_playing():
    """A barge-in after Flux finished the turn, while its audio plays, still asks what was heard."""
    messages, _ = await _barge_in(TTSSpeakFrame("Hello from Flux."))

    (interrupt,) = [m for m in messages if m.get("type") == "Interrupt"]
    # About 300 ms of the two seconds have played.
    assert 0 < interrupt["playback_offset"]["value"] < 1500


@pytest.mark.asyncio
async def test_flux_tts_leaves_uninterruptible_speech_playing():
    """A barge-in while uninterruptible speech plays sends no Interrupt."""
    speech = TTSSpeakFrame("Transferring you now.")
    speech.interruptible = False

    messages, _ = await _barge_in(speech)

    assert not any(m.get("type") == "Interrupt" for m in messages)


@pytest.mark.asyncio
async def test_flux_tts_interruption_corrects_assistant_context():
    """Flux's spoken text replaces only the interrupted assistant message."""
    _, frames = await _barge_in(
        TTSSpeakFrame("Hello  from Flux."),
        interrupt_reply={
            "type": "SpeechInterrupted",
            "audio_played_ms": 300,
            "text_spoken": " Hello from ",
        },
    )

    (transform,) = _transforms(frames)
    earlier = {"role": "assistant", "content": "Earlier reply."}
    interrupted = {"role": "assistant", "content": "Hello from Flux. Another sentence."}
    user = {"role": "user", "content": "Wait, actually"}
    newer = {"role": "assistant", "content": "Sure, what would you like?"}
    corrected = {"role": "assistant", "content": "Hello from"}
    assert transform([earlier, interrupted]) == [earlier, corrected]
    assert transform([earlier]) == [earlier]
    # A late answer still corrects the reply before the user's next message,
    # never a newer reply.
    assert transform([interrupted, user]) == [corrected, user]
    assert transform([interrupted, user, newer]) == [interrupted, user, newer]


@pytest.mark.asyncio
async def test_flux_tts_interruption_without_spoken_words_keeps_the_message():
    """No whole word reported played leaves the interrupted message as it is."""
    _, frames = await _barge_in(
        TTSSpeakFrame("1,2,3,4,5,6,7,8,9,10"),
        interrupt_reply={"type": "SpeechInterrupted", "audio_played_ms": 300, "text_spoken": ""},
    )

    assert _transforms(frames) == []


@pytest.mark.asyncio
async def test_flux_tts_interrupted_speech_outside_context_corrects_nothing():
    """Speech kept out of the context is not corrected."""
    _, frames = await _barge_in(
        TTSSpeakFrame("Let me check.", append_to_context=False),
        interrupt_reply={
            "type": "SpeechInterrupted",
            "audio_played_ms": 300,
            "text_spoken": "Let ",
        },
    )

    assert _transforms(frames) == []


class _SendText(FrameProcessor):
    """Interrupts and flushes the way RTVI's ``send-text`` does before running the LLM."""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def interrupt_and_flush(self) -> bool:
        await self.broadcast_interruption()
        return await self.pipeline_worker.flush_pipeline(timeout=2.0)


_SPEECH_INTERRUPTED = {"type": "SpeechInterrupted", "audio_played_ms": 300, "text_spoken": "Hello "}


async def _flush_after_barge_in(
    *,
    flux_answers_after: float | None,
    flux_answer: dict = _SPEECH_INTERRUPTED,
    playing: bool = True,
) -> dict:
    """Speak, barge in and flush; return what the flush saw.

    Flux answers the Interrupt with ``flux_answer`` ``flux_answers_after`` seconds
    later (never when None). With ``playing=False`` the turn's audio has played
    out before the barge-in.
    """
    captured: dict = {"messages": []}
    handler = _flux_server_handler(
        captured,
        last_chunk=LONG_AUDIO if playing else AUDIO_CHUNK_2,
        interrupt_reply=flux_answer if flux_answers_after is not None else None,
        interrupt_reply_delay=flux_answers_after or 0,
    )
    context = LLMContext([{"role": "user", "content": "Tell me something."}])
    result = {}

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        tts_service = DeepgramFluxTTSService(
            api_key="test-key", url=f"ws://{host}:{port}/v2/speak", sample_rate=24000
        )
        send_text = _SendText()
        worker = PipelineWorker(
            Pipeline([send_text, tts_service, LLMContextAggregatorPair(context).assistant()]),
            cancel_on_idle_timeout=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        started = asyncio.Event()
        worker.event_handler("on_pipeline_started")(lambda *_: started.set())

        async def drive():
            await started.wait()
            await worker.queue_frame(TTSSpeakFrame("Hello from Flux."))
            await asyncio.sleep(0.3)
            start = time.monotonic()
            result["flushed"] = await send_text.interrupt_and_flush()
            result["waited"] = time.monotonic() - start
            result["assistant"] = context.messages[-1]["content"]
            await worker.queue_frame(EndFrame())

        await asyncio.wait_for(asyncio.gather(runner.run(), drive()), timeout=10)

    return result


@pytest.mark.asyncio
async def test_flux_tts_flush_after_barge_in_waits_for_spoken_text():
    """A flush after a barge-in settles once the context holds only the words played."""
    result = await _flush_after_barge_in(flux_answers_after=0.2)

    assert result["flushed"]
    assert result["assistant"] == "Hello"
    assert 0.15 < result["waited"] < 0.45


@pytest.mark.asyncio
async def test_flux_tts_flush_stops_waiting_when_flux_never_answers():
    """A flush waits for Flux's answer only so long."""
    result = await _flush_after_barge_in(flux_answers_after=None)

    assert result["flushed"]
    assert result["assistant"] == "Hello from Flux."
    assert 0.45 < result["waited"] < 0.8


@pytest.mark.asyncio
async def test_flux_tts_flush_settles_when_flux_ignores_the_interrupt():
    """An Interrupt Flux ignores, with no words to report, releases the flush at once."""
    result = await _flush_after_barge_in(
        flux_answers_after=0.1, flux_answer={"type": "Warning", "code": "NO_ACTIVE_SPEECH"}
    )

    assert result["flushed"]
    assert result["assistant"] == "Hello from Flux."
    assert 0.05 < result["waited"] < 0.4


class _FlushProbeRecorder(FrameProcessor):
    """Records the speech and the flushes that reach it on their first leg down."""

    def __init__(self):
        super().__init__()
        self.audio = b""
        self.words: list[str] = []
        self.flush_ids: list[int] = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, TTSAudioRawFrame):
                self.audio += frame.audio
            elif isinstance(frame, TTSTextFrame):
                self.words.append(frame.text)
            elif isinstance(frame, PipelineFlushFrame) and not frame.returning:
                self.flush_ids.append(frame.flush_id)
        await self.push_frame(frame, direction)


@pytest.mark.asyncio
async def test_flux_tts_flush_held_while_releasing_stays_held():
    """A flush held while earlier ones are being released waits for its own release.

    The second barge-in has to land while the first hold's timer is being
    cancelled, so the test makes it land there, from inside ``cancel_task``.
    The hold's timer and the playout clock run on a fake clock.
    """
    captured: dict = {"messages": []}
    clock = FakeClock()
    module = "pipecat.services.deepgram.flux.tts_base"
    flushes: list[asyncio.Task] = []

    async with serve(
        _flux_server_handler(captured, last_chunk=LONG_AUDIO), "127.0.0.1", 0
    ) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        tts_service = DeepgramFluxTTSService(
            api_key="test-key", url=f"ws://{host}:{port}/v2/speak", sample_rate=24000
        )
        send_text, recorder = _SendText(), _FlushProbeRecorder()
        worker = PipelineWorker(
            Pipeline([send_text, tts_service, recorder]), cancel_on_idle_timeout=False
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        started = asyncio.Event()
        worker.event_handler("on_pipeline_started")(lambda *_: started.set())

        def barge_in() -> asyncio.Task:
            # Each barge-in comes 100 ms of playback after the last.
            clock.advance(0.1)
            flushes.append(asyncio.create_task(send_text.interrupt_and_flush()))
            return flushes[-1]

        def interrupts() -> list[dict]:
            return [m for m in captured["messages"] if m.get("type") == "Interrupt"]

        cancel_task = tts_service.cancel_task

        async def barge_in_while_releasing(task, *args, **kwargs):
            if len(flushes) == 1:
                barge_in()
                # Held: its Interrupt is out, and its hold timer waits beside the first's.
                await wait_until(lambda: len(interrupts()) == 2, "the second Interrupt")
                await wait_until(lambda: len(clock.pending("sleep")) == 2, "the second hold")
            return await cancel_task(task, *args, **kwargs)

        async def drive():
            await started.wait()
            await worker.queue_frame(TTSSpeakFrame("Hello from Flux."))
            await wait_until(
                lambda: recorder.audio == AUDIO_CHUNK_1 + LONG_AUDIO and recorder.words,
                "the speech",
            )
            first = barge_in()
            await wait_until(lambda: clock.pending("sleep"), "the first hold")
            assert [timer.delay for timer in clock.pending("sleep")] == [0.5]
            assert recorder.flush_ids == []

            # Flux ignores the first Interrupt, which releases the first flush.
            with patch.object(tts_service, "cancel_task", side_effect=barge_in_while_releasing):
                await captured["socket"].send(
                    json.dumps({"type": "Warning", "code": "NO_ACTIVE_SPEECH"})
                )
                assert await first
                [second] = flushes[1:]
                assert len(recorder.flush_ids) == 1
                assert not second.done()
                # The second flush has its own hold timer.
                assert [timer.delay for timer in clock.pending("sleep")] == [0.5]

                # Flux answers the second Interrupt, which releases the second flush.
                await captured["socket"].send(json.dumps(_SPEECH_INTERRUPTED))
                assert await second
                assert len(recorder.flush_ids) == 2
                assert clock.pending("sleep") == []

            await worker.queue_frame(EndFrame())

        with (
            patch(f"{module}.asyncio", ModuleAsyncio(clock)),
            patch(f"{module}.monotonic", clock.monotonic),
        ):
            run = asyncio.create_task(runner.run())
            try:
                await asyncio.wait_for(drive(), timeout=10)
            finally:
                if not run.done():
                    await worker.cancel()
                await asyncio.wait_for(run, timeout=5)
                await asyncio.wait_for(asyncio.gather(*flushes, return_exceptions=True), 5)

    assert [m["type"] for m in captured["messages"]] == ["Speak", "Flush", "Interrupt", "Interrupt"]
    # 100 and 200 ms of playback; the first rounds down to whole milliseconds.
    assert [m["playback_offset"]["value"] for m in interrupts()] == [99, 200]


@pytest.mark.asyncio
async def test_flux_tts_flush_without_barge_in_is_not_held():
    """A flush with nothing playing, so no Interrupt sent, is not held."""
    result = await _flush_after_barge_in(flux_answers_after=0.2, playing=False)

    assert result["flushed"]
    assert result["waited"] < 0.1


@pytest.mark.asyncio
async def test_flux_tts_warning_is_not_fatal():
    """A server Warning is logged but does not produce an ErrorFrame."""
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured, warning_first=True), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
        )

        down_frames, up_frames = await run_test(
            tts_service,
            frames_to_send=[
                TTSSpeakFrame(text="Hello from Flux."),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
            ],
        )

    assert not any(isinstance(frame, ErrorFrame) for frame in down_frames + up_frames)
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down_frames)


@pytest.mark.asyncio
async def test_flux_tts_configure_failure_pushes_error():
    """A rejected settings update reaches application code as a non-fatal error."""
    captured: dict = {"messages": []}

    async with serve(
        _flux_server_handler(captured, reject_configure=True), "127.0.0.1", 0
    ) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
        )

        down_frames, up_frames = await run_test(
            tts_service,
            frames_to_send=[
                TTSSpeakFrame(text="Hello from Flux."),
                SleepFrame(sleep=0.3),
                BotStoppedSpeakingFrame(),
                TTSUpdateSettingsFrame(delta=DeepgramFluxTTSService.Settings(speed=1.1)),
                SleepFrame(sleep=0.3),
            ],
        )

    assert any(m.get("type") == "Configure" for m in captured["messages"])
    errors = [frame for frame in down_frames + up_frames if isinstance(frame, ErrorFrame)]
    assert errors, "ConfigureFailure should surface as an ErrorFrame"
    assert "SPEED_OUT_OF_RANGE" in errors[0].error


@pytest.mark.asyncio
async def test_flux_tts_query_params():
    """Connection config and settings appear as query parameters."""
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=8000,
            mip_opt_out=True,
            tag=["tag-a", "tag-b"],
            settings=DeepgramFluxTTSService.Settings(
                voice="flux-thalia-en",
                speed=1.05,
                expressivity=-1,
                normalize_volume=False,
            ),
        )

        await run_test(tts_service, frames_to_send=[])

    query = parse_qs(urlparse(captured["request_path"]).query)
    assert query["model"] == ["flux-thalia-en"]
    assert tts_service.settings.model == "flux-thalia-en"
    assert query["encoding"] == ["linear16"]
    assert query["sample_rate"] == ["8000"]
    assert query["speed"] == ["1.05"]
    assert query["expressivity"] == ["-1"]
    assert query["normalize_volume"] == ["false"]
    assert query["mip_opt_out"] == ["true"]
    assert query["tag"] == ["tag-a", "tag-b"]


@pytest.mark.asyncio
async def test_flux_tts_unset_voice_controls_are_omitted():
    """Speed, expressivity and normalize_volume are left out of the query string when unset."""
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
        )

        await run_test(tts_service, frames_to_send=[])

    query = parse_qs(urlparse(captured["request_path"]).query)
    assert "speed" not in query
    assert "expressivity" not in query
    assert "normalize_volume" not in query


async def _run_settings_update(
    delta: DeepgramFluxTTSSettings, **kwargs
) -> tuple[DeepgramFluxTTSService, dict]:
    """Connect to a fake Flux server, apply a settings update and return what it received."""
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=24000,
            **kwargs,
        )

        await run_test(
            tts_service,
            frames_to_send=[
                SleepFrame(sleep=0.1),
                TTSUpdateSettingsFrame(delta=delta),
                SleepFrame(sleep=0.2),
            ],
        )

    return tts_service, captured


@pytest.mark.asyncio
async def test_flux_tts_speed_update_sends_configure():
    """A speed change is applied on the open connection, without reconnecting."""
    tts_service, captured = await _run_settings_update(DeepgramFluxTTSService.Settings(speed=1.1))

    assert len(captured["request_paths"]) == 1
    assert captured["messages"] == [{"type": "Configure", "speed": 1.1}]
    assert tts_service.settings.speed == 1.1


@pytest.mark.asyncio
async def test_flux_tts_cleared_speed_configures_default_rate():
    """Clearing speed restores Flux's default rate explicitly."""
    _, captured = await _run_settings_update(
        DeepgramFluxTTSService.Settings(speed=None),
        settings=DeepgramFluxTTSService.Settings(speed=1.15),
    )

    assert captured["messages"] == [{"type": "Configure", "speed": 1.0}]


@pytest.mark.asyncio
async def test_flux_tts_expressivity_update_reconnects():
    """Expressivity is fixed for a connection, so a change reconnects."""
    tts_service, captured = await _run_settings_update(
        DeepgramFluxTTSService.Settings(expressivity=2)
    )

    assert len(captured["request_paths"]) == 2
    assert "expressivity" not in parse_qs(urlparse(captured["request_paths"][0]).query)
    assert parse_qs(urlparse(captured["request_paths"][1]).query)["expressivity"] == ["2"]
    assert captured["messages"] == []
    assert tts_service.settings.expressivity == 2


@pytest.mark.asyncio
async def test_flux_tts_unsupported_sample_rate_warns():
    """An unsupported sample rate is reported once, when connecting."""
    captured: dict = {"messages": []}

    async with serve(_flux_server_handler(captured), "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]

        tts_service = DeepgramFluxTTSService(
            api_key="test-key",
            url=f"ws://{host}:{port}/v2/speak",
            sample_rate=22050,
        )

        with patch.object(logger, "warning") as warning_spy:
            await run_test(tts_service, frames_to_send=[])

    assert any("22050" in str(call.args[0]) for call in warning_spy.call_args_list)
    query = parse_qs(urlparse(captured["request_path"]).query)
    assert query["sample_rate"] == ["22050"]


def _websocket_rejection(status_code: int, reason: str | None = None) -> InvalidStatus:
    """Build the exception `websockets` raises when a handshake is rejected."""
    headers = Headers({"dg-error": reason}) if reason else Headers()
    return InvalidStatus(Response(status_code, "", headers))


@pytest.mark.asyncio
async def test_flux_tts_refused_setting_makes_the_service_unusable(monkeypatch):
    """A setting Deepgram refuses won't be accepted on a retry, so the service gives up."""
    reason = "'expressivity' must be between -2 and 2. Got: 99."

    async def fake_websocket_connect(*args, **kwargs):
        raise _websocket_rejection(400, reason)

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )

    service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)
    connection_errors = []

    @service.event_handler("on_connection_error")
    async def on_connection_error(service, error):
        connection_errors.append(error)

    await run_test(service, frames_to_send=[])

    assert not service.is_usable
    assert connection_errors == [f"Deepgram refused the connection (HTTP 400): {reason}"]


@pytest.mark.asyncio
async def test_flux_tts_server_error_leaves_the_service_usable(monkeypatch):
    async def fake_websocket_connect(*args, **kwargs):
        raise _websocket_rejection(503)

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )

    service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)

    await run_test(service, frames_to_send=[])

    assert service.is_usable


if __name__ == "__main__":
    unittest.main()
