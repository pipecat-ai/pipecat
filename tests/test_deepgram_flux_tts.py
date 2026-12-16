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
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlparse

import pytest
import websockets
from loguru import logger
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response
from websockets.protocol import State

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
from pipecat.services.deepgram.flux import tts_base
from pipecat.services.deepgram.flux.tts import DeepgramFluxTTSService
from pipecat.services.tts_service import TextAggregationMode, TTSContext, TTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.workers.runner import WorkerRunner

AUDIO_CHUNK_1 = b"\x00\x01" * 512
AUDIO_CHUNK_2 = b"\x02\x03" * 512


def _flux_server_handler(
    captured: dict,
    *,
    warning_first: bool = False,
    end_turn: bool = True,
    reject_configure: bool = False,
    audio_delay: float = 0,
):
    """Build a fake Flux TTS server handler following the documented turn flow.

    With ``end_turn=False`` the handler withholds SpeechMetadata, leaving the
    turn open the way it is while Flux is still synthesizing audio. With
    ``reject_configure=True`` it answers a Configure with ConfigureFailure.
    """

    async def handler(ws):
        captured["request_path"] = ws.request.path
        captured["auth_header"] = ws.request.headers.get("Authorization")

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
                elif msg.get("type") == "Flush":
                    await asyncio.sleep(audio_delay)
                    # Flux sends the flush ack before the turn's remaining
                    # audio; SpeechMetadata arrives only after all audio.
                    await ws.send(AUDIO_CHUNK_1)
                    await ws.send(json.dumps({"type": "Flushed", "speech_id": "dg_sp_test"}))
                    await ws.send(AUDIO_CHUNK_2)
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
    """Interrupt reports played audio, excluding queued chunks, without reconnecting."""
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)

    websocket = AsyncMock()
    websocket.state = State.OPEN
    tts_service._websocket = websocket
    audio = TTSAudioRawFrame(b"\0" * 48000, 24000, 1)

    with (
        patch.object(tts_base, "monotonic", return_value=10.0) as clock,
        patch.object(TTSService, "push_frame", new=AsyncMock()),
        patch.object(tts_service, "_connect", new=AsyncMock()) as connect_spy,
        patch.object(tts_service, "_disconnect", new=AsyncMock()) as disconnect_spy,
    ):
        await tts_service.push_frame(audio)
        clock.return_value = 10.25
        await tts_service.push_frame(audio)
        clock.return_value = 10.5
        await tts_service.on_audio_context_interrupted("first-context")
        await tts_service._handle_message({"type": "SpeechInterrupted", "audio_played_ms": 500})
        await tts_service.on_audio_context_interrupted("silent-context")
        await tts_service._handle_message({"type": "Warning", "code": "NO_ACTIVE_SPEECH"})
        clock.return_value = 11.0
        await tts_service.push_frame(audio)
        clock.return_value = 11.25
        await tts_service.on_audio_context_interrupted("next-context")

    assert not disconnect_spy.called
    assert not connect_spy.called
    sent = [json.loads(call.args[0]) for call in websocket.send.call_args_list]
    assert sent == [
        {"type": "Interrupt", "playback_offset": {"type": "time_ms", "value": 500}},
        {"type": "Interrupt"},
        {"type": "Interrupt", "playback_offset": {"type": "time_ms", "value": 750}},
    ]


@pytest.mark.asyncio
async def test_flux_tts_interrupts_a_finished_turn_that_is_still_playing():
    """A barge-in after Flux finished the turn, while its audio plays, still asks what was heard."""
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)
    websocket = AsyncMock()
    websocket.state = State.OPEN
    tts_service._websocket = websocket
    text = TTSTextFrame("Hello from Flux.", text_type="sentence", context_id="turn")
    audio = TTSAudioRawFrame(b"\0" * 96000, 24000, 1, context_id="turn")

    with (
        patch.object(tts_base, "monotonic", return_value=10.0) as clock,
        patch.object(TTSService, "push_frame", new=AsyncMock()),
        patch.object(TTSService, "_handle_interruption", new=AsyncMock()),
    ):
        await tts_service.push_frame(text)
        await tts_service.push_frame(audio)
        await tts_service.on_audio_context_completed("turn")
        clock.return_value = 11.5
        await tts_service._handle_interruption(InterruptionFrame(), FrameDirection.DOWNSTREAM)

    sent = [json.loads(call.args[0]) for call in websocket.send.call_args_list]
    assert sent == [{"type": "Interrupt", "playback_offset": {"type": "time_ms", "value": 1500}}]


@pytest.mark.asyncio
async def test_flux_tts_leaves_uninterruptible_speech_playing():
    """A barge-in while uninterruptible speech plays sends no Interrupt."""
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)
    websocket = AsyncMock()
    websocket.state = State.OPEN
    tts_service._websocket = websocket
    tts_service._tts_contexts["turn"] = TTSContext(interruptible=False)
    text = TTSTextFrame("Transferring you now.", text_type="sentence", context_id="turn")
    audio = TTSAudioRawFrame(b"\0" * 96000, 24000, 1, context_id="turn")

    with (
        patch.object(tts_base, "monotonic", return_value=10.0) as clock,
        patch.object(TTSService, "push_frame", new=AsyncMock()),
        patch.object(TTSService, "_handle_interruption", new=AsyncMock()),
    ):
        await tts_service.push_frame(text)
        await tts_service.push_frame(audio)
        clock.return_value = 10.5
        await tts_service._handle_interruption(InterruptionFrame(), FrameDirection.DOWNSTREAM)

    assert not websocket.send.called


@pytest.mark.asyncio
async def test_flux_tts_interrupted_speech_outside_context_corrects_nothing():
    """Speech kept out of the context leaves the reply before it uncorrected."""
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)
    websocket = AsyncMock()
    websocket.state = State.OPEN
    tts_service._websocket = websocket
    reply = TTSTextFrame("Reply heard in full.", text_type="sentence", context_id="reply")
    filler = TTSTextFrame("Let me check.", text_type="sentence", context_id="filler")
    filler.append_to_context = False

    with (
        patch.object(tts_base, "monotonic", return_value=10.0) as clock,
        patch.object(TTSService, "push_frame", new=AsyncMock()) as push,
        patch.object(TTSService, "_handle_interruption", new=AsyncMock()),
    ):
        await tts_service.push_frame(reply)
        await tts_service.push_frame(TTSAudioRawFrame(b"\0" * 4800, 24000, 1, context_id="reply"))
        clock.return_value = 11.0
        await tts_service.push_frame(filler)
        await tts_service.push_frame(TTSAudioRawFrame(b"\0" * 96000, 24000, 1, context_id="filler"))
        clock.return_value = 11.5
        await tts_service._handle_interruption(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await tts_service._handle_message(
            {"type": "SpeechInterrupted", "audio_played_ms": 600, "text_spoken": "Let "}
        )

    sent = [json.loads(call.args[0]) for call in websocket.send.call_args_list]
    assert [message["type"] for message in sent] == ["Interrupt"]
    pushed = [call.args[0] for call in push.call_args_list]
    assert not any(isinstance(frame, LLMMessagesTransformFrame) for frame in pushed)


@pytest.mark.asyncio
async def test_flux_tts_interruption_without_spoken_words_keeps_the_message():
    """No whole word reported played leaves the interrupted message as it is."""
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)
    websocket = AsyncMock()
    websocket.state = State.OPEN
    tts_service._websocket = websocket
    text = TTSTextFrame("1,2,3,4,5,6,7,8,9,10", text_type="sentence", context_id="turn")
    audio = TTSAudioRawFrame(b"\0" * 96000, 24000, 1, context_id="turn")

    with (
        patch.object(tts_base, "monotonic", return_value=10.0) as clock,
        patch.object(TTSService, "push_frame", new=AsyncMock()) as push,
    ):
        await tts_service.push_frame(text)
        await tts_service.push_frame(audio)
        clock.return_value = 11.0
        await tts_service.on_audio_context_interrupted("turn")
        await tts_service._handle_message(
            {"type": "SpeechInterrupted", "audio_played_ms": 1000, "text_spoken": ""}
        )

    pushed = [call.args[0] for call in push.call_args_list]
    assert not any(isinstance(frame, LLMMessagesTransformFrame) for frame in pushed)


@pytest.mark.asyncio
async def test_flux_tts_interruption_corrects_assistant_context():
    """Flux's spoken text replaces only the matching interrupted assistant message."""
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)
    websocket = AsyncMock()
    websocket.state = State.OPEN
    tts_service._websocket = websocket
    text = TTSTextFrame("Hello  from Flux.", text_type="sentence", context_id="turn")
    other_text = TTSTextFrame("Earlier reply.", text_type="sentence", context_id="earlier")
    audio = TTSAudioRawFrame(b"\0" * 48000, 24000, 1, context_id="turn")
    earlier = {"role": "assistant", "content": "Earlier reply."}
    interrupted = {"role": "assistant", "content": "Hello from Flux. Another sentence."}
    context = LLMContext([earlier, interrupted])

    with (
        patch.object(tts_base, "monotonic", return_value=10.0) as clock,
        patch.object(TTSService, "push_frame", new=AsyncMock()) as push,
    ):
        await tts_service.push_frame(other_text)
        await tts_service.push_frame(text)
        await tts_service.push_frame(audio)
        clock.return_value = 10.5
        await tts_service.on_audio_context_interrupted("turn")
        await tts_service._handle_message(
            {"type": "SpeechInterrupted", "audio_played_ms": 500, "text_spoken": " Hello from "}
        )

    frame = push.call_args.args[0]
    assert isinstance(frame, LLMMessagesTransformFrame)
    assert frame.transform([earlier]) == [earlier]
    context.transform_messages(frame.transform)
    assert context.messages == [earlier, {"role": "assistant", "content": "Hello from"}]


@pytest.mark.asyncio
async def test_flux_tts_late_speech_interrupted_corrects_only_the_interrupted_turn():
    """A late SpeechInterrupted still corrects the reply after the user's next message, never a newer reply."""
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)
    websocket = AsyncMock()
    websocket.state = State.OPEN
    tts_service._websocket = websocket
    text = TTSTextFrame("Hello from Flux.", text_type="sentence", context_id="turn")
    audio = TTSAudioRawFrame(b"\0" * 48000, 24000, 1, context_id="turn")
    interrupted = {"role": "assistant", "content": "Hello from Flux. Another sentence."}
    user = {"role": "user", "content": "Wait, actually"}
    newer = {"role": "assistant", "content": "Sure, what would you like?"}

    with (
        patch.object(tts_base, "monotonic", return_value=10.0) as clock,
        patch.object(TTSService, "push_frame", new=AsyncMock()) as push,
    ):
        await tts_service.push_frame(text)
        await tts_service.push_frame(audio)
        clock.return_value = 10.5
        await tts_service.on_audio_context_interrupted("turn")
        await tts_service._handle_message(
            {"type": "SpeechInterrupted", "audio_played_ms": 500, "text_spoken": "Hello from "}
        )

    transform = push.call_args.args[0].transform
    assert transform([interrupted, user]) == [{**interrupted, "content": "Hello from"}, user]
    assert transform([interrupted, user, newer]) == [interrupted, user, newer]


class _SendText(FrameProcessor):
    """Interrupts and flushes the way RTVI's ``send-text`` does before running the LLM."""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def interrupt_and_flush(self) -> bool:
        await self.broadcast_interruption()
        return await self.pipeline_worker.flush_pipeline(timeout=2.0)


_SPEECH_INTERRUPTED = {"type": "SpeechInterrupted", "audio_played_ms": 500, "text_spoken": "Hello "}


async def _flush_after_barge_in(
    *,
    flux_answers_after: float | None,
    flux_answer: dict = _SPEECH_INTERRUPTED,
    playing: bool = True,
):
    """Barge in on a finished Flux turn and flush; return what the flush saw.

    Flux answers the Interrupt with ``flux_answer`` ``flux_answers_after`` seconds
    later (never when None).
    """
    context = LLMContext(
        [
            {"role": "user", "content": "Tell me something."},
            {"role": "assistant", "content": "Hello from Flux. Another sentence."},
        ]
    )
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)
    websocket = AsyncMock()
    websocket.state = State.OPEN

    async def send(raw: str):
        if json.loads(raw)["type"] != "Interrupt" or flux_answers_after is None:
            return

        async def answer():
            await asyncio.sleep(flux_answers_after)
            await tts_service._handle_message(flux_answer)

        asyncio.get_running_loop().create_task(answer())

    websocket.send.side_effect = send
    send_text = _SendText()
    worker = PipelineWorker(
        Pipeline([send_text, tts_service, LLMContextAggregatorPair(context).assistant()]),
        cancel_on_idle_timeout=False,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    started = asyncio.Event()
    worker.event_handler("on_pipeline_started")(lambda *_: started.set())
    result = {}

    async def drive():
        await started.wait()
        tts_service._websocket = websocket
        tts_service._played = tts_base._PlayedContext("turn", True, "Hello from Flux.")
        tts_service._audio_pushed_s = 2.0
        tts_service._playout_ends_at = time.monotonic() + (1.5 if playing else -1.0)
        start = time.monotonic()
        result["flushed"] = await send_text.interrupt_and_flush()
        result["waited"] = time.monotonic() - start
        result["assistant"] = context.messages[-1]["content"]
        await worker.queue_frame(EndFrame())

    with (
        patch.object(DeepgramFluxTTSService, "_connect", new=AsyncMock()),
        patch.object(DeepgramFluxTTSService, "_disconnect", new=AsyncMock()),
    ):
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
    """A flush waits for Flux's answer only so long, once per flush."""
    result = await _flush_after_barge_in(flux_answers_after=None)

    assert result["flushed"]
    assert result["assistant"] == "Hello from Flux. Another sentence."
    assert 0.45 < result["waited"] < 0.8


@pytest.mark.asyncio
async def test_flux_tts_flush_settles_when_flux_ignores_the_interrupt():
    """An Interrupt Flux ignores, with no words to report, releases the flush at once."""
    result = await _flush_after_barge_in(
        flux_answers_after=0.1, flux_answer={"type": "Warning", "code": "NO_ACTIVE_SPEECH"}
    )

    assert result["flushed"]
    assert result["assistant"] == "Hello from Flux. Another sentence."
    assert 0.05 < result["waited"] < 0.4


@pytest.mark.asyncio
async def test_flux_tts_flush_held_while_releasing_stays_held():
    """A probe held while earlier ones are being released waits for its own release."""
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000)
    first, second = PipelineFlushFrame(), PipelineFlushFrame()
    timer = asyncio.get_running_loop().create_future()

    def create_task(coroutine, name=None):
        coroutine.close()
        return timer

    async def cancel_task(task, timeout=None):
        # A second barge-in's flush arrives while the first hold's timer is cancelled.
        tts_service._hold_flush_probe(second)
        await asyncio.sleep(0)

    with (
        patch.object(TTSService, "push_frame", new=AsyncMock()) as push,
        patch.object(tts_service, "create_task", side_effect=create_task),
        patch.object(tts_service, "cancel_task", side_effect=cancel_task),
    ):
        tts_service._hold_flush_probe(first)
        await tts_service._release_flush_probes()

    assert [call.args[0] for call in push.call_args_list] == [first]
    assert tts_service._held_flush_probes == [second]
    assert tts_service._flush_hold_task is timer
    timer.cancel()


@pytest.mark.asyncio
async def test_flux_tts_flush_without_barge_in_is_not_held():
    """A flush with nothing playing, so no Interrupt sent, is not held."""
    result = await _flush_after_barge_in(flux_answers_after=0.2, playing=False)

    assert result["flushed"]
    assert result["waited"] < 0.1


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
    assert tts_service._settings.model == "flux-thalia-en"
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


def _connected_service(**kwargs) -> tuple[DeepgramFluxTTSService, AsyncMock]:
    """Build a service with a stub open websocket, without connecting."""
    tts_service = DeepgramFluxTTSService(api_key="test-key", sample_rate=24000, **kwargs)
    websocket = AsyncMock()
    websocket.state = State.OPEN
    tts_service._websocket = websocket
    return tts_service, websocket


@pytest.mark.asyncio
async def test_flux_tts_speed_update_sends_configure():
    """A speed change is applied on the open connection, without reconnecting."""
    tts_service, websocket = _connected_service()

    with (
        patch.object(tts_service, "_connect", new=AsyncMock()) as connect_spy,
        patch.object(tts_service, "_disconnect", new=AsyncMock()) as disconnect_spy,
    ):
        await tts_service._update_settings(DeepgramFluxTTSService.Settings(speed=1.1))

    assert not disconnect_spy.called
    assert not connect_spy.called
    sent = [json.loads(call.args[0]) for call in websocket.send.call_args_list]
    assert sent == [{"type": "Configure", "speed": 1.1}]
    assert tts_service._settings.speed == 1.1


@pytest.mark.asyncio
async def test_flux_tts_cleared_speed_configures_default_rate():
    """Clearing speed restores Flux's default rate explicitly."""
    tts_service, websocket = _connected_service(
        settings=DeepgramFluxTTSService.Settings(speed=1.15)
    )

    await tts_service._update_settings(DeepgramFluxTTSService.Settings(speed=None))

    sent = [json.loads(call.args[0]) for call in websocket.send.call_args_list]
    assert sent == [{"type": "Configure", "speed": 1.0}]


@pytest.mark.asyncio
async def test_flux_tts_expressivity_update_reconnects():
    """Expressivity is fixed for a connection, so a change reconnects."""
    tts_service, websocket = _connected_service()

    with (
        patch.object(tts_service, "_connect", new=AsyncMock()) as connect_spy,
        patch.object(tts_service, "_disconnect", new=AsyncMock()) as disconnect_spy,
    ):
        await tts_service._update_settings(DeepgramFluxTTSService.Settings(expressivity=2))

    assert disconnect_spy.called
    assert connect_spy.called
    assert not websocket.send.called
    assert tts_service._settings.expressivity == 2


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

    await service._connect_websocket()
    # Event handlers run as background tasks; let it finish.
    await asyncio.sleep(0)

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

    await service._connect_websocket()

    assert service.is_usable


if __name__ == "__main__":
    unittest.main()
