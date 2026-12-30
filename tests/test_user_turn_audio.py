#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Spoken user turns in an audio-capable cascade without an STT service."""

import asyncio
import base64
import io
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    UserAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
    UserTurnAudioConfig,
)
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.turns.user_mute import AlwaysUserMuteStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

# Feed VAD decisions explicitly at a rate without an automatic Silero analyzer.
RATE = 24000
FIRST = b"\x01\x00" * 480
SECOND = b"\x02\x00" * 480


def _audio(pcm, rate=RATE):
    return InputAudioRawFrame(audio=pcm, sample_rate=rate, num_channels=1)


def _turn(data):
    return [VADUserStartedSpeakingFrame(), _audio(data), VADUserStoppedSpeakingFrame()]


def _user(context, config, **kwargs):
    return LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            audio_turns=config,
            **kwargs,
            user_turn_strategies=UserTurnStrategies(
                stop=[
                    SpeechTimeoutUserTurnStopStrategy(
                        user_speech_timeout=0, wait_for_transcript=False
                    )
                ]
            ),
        ),
    )


def _pcm(message):
    assert message["role"] == "user"
    part = message["content"][-1]
    assert part["type"] == "input_audio"
    assert part["input_audio"]["format"] == "wav"
    with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"])), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (RATE, 1, 2)
        return audio.readframes(audio.getnframes())


class _Speech(TTSService):
    def __init__(self):
        super().__init__(
            settings=TTSSettings(model="test", voice="test", language=None),
            push_start_frame=True,
        )
        self.spoken = []

    async def run_tts(self, text, context_id):
        self.spoken.append(text.strip())
        yield TTSAudioRawFrame(
            audio=SECOND, sample_rate=RATE, num_channels=1, context_id=context_id
        )
        yield TTSStoppedFrame(context_id=context_id)


async def _stream(text):
    delta = SimpleNamespace(content=text, tool_calls=None)
    yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None, model=None)


def _model(create):
    client = AsyncMock()
    client.chat.completions.create.side_effect = create
    with patch.object(OpenAILLMService, "create_client", return_value=client):
        return OpenAILLMService(
            api_key="test",
            settings=OpenAILLMService.Settings(model="gpt-audio-1.5"),
            retry_on_timeout=True,
        )


@pytest.mark.asyncio
async def test_audio_turn_retries_one_wav_and_only_sends_the_answer_to_tts():
    requests = []

    async def create(**kwargs):
        requests.append(kwargs["messages"])
        if len(requests) == 1:
            raise TimeoutError()
        return _stream("Hello.")

    context = LLMContext()
    speech = _Speech()
    user = _user(context, UserTurnAudioConfig(pre_speech_secs=0.01))
    frames, _ = await run_test(
        Pipeline([user, _model(create), speech]),
        pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
        frames_to_send=[
            _audio(FIRST),
            *_turn(SECOND),
            WaitUntilFrame(condition=lambda: bool(speech.spoken)),
        ],
    )
    assert len(requests) == 2
    assert [_pcm(request[-1]) for request in requests] == [FIRST[-480:] + SECOND] * 2
    assert len(context.messages) == 1
    assert _pcm(context.messages[0]) == FIRST[-480:] + SECOND
    assert speech.spoken == ["Hello."]
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in frames)


@pytest.mark.asyncio
async def test_new_speech_interrupts_the_old_stream_without_mixing_the_two_turns():
    requests = []
    streaming = asyncio.Event()
    closed = asyncio.Event()

    async def hold():
        try:
            streaming.set()
            await asyncio.Event().wait()
            yield None
        finally:
            closed.set()

    async def create(**kwargs):
        requests.append(kwargs["messages"])
        return hold() if len(requests) == 1 else _stream("Second.")

    context = LLMContext()
    speech = _Speech()
    user = _user(context, UserTurnAudioConfig())
    frames, _ = await run_test(
        Pipeline([user, _model(create), speech]),
        pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
        frames_to_send=[
            *_turn(FIRST),
            WaitUntilFrame(condition=streaming.is_set),
            *_turn(SECOND),
            WaitUntilFrame(condition=lambda: closed.is_set() and bool(speech.spoken)),
        ],
    )
    assert len(requests) == 2
    assert [_pcm(message) for message in context.messages] == [FIRST, SECOND]
    assert _pcm(requests[0][-1]) == FIRST
    assert _pcm(requests[1][-1]) == SECOND
    assert speech.spoken == ["Second."]
    assert any(isinstance(frame, InterruptionFrame) for frame in frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_audio_is_opt_in_and_an_unfinished_turn_is_never_submitted(enabled):
    context = LLMContext()
    user = _user(context, UserTurnAudioConfig() if enabled else None, empty_user_turn=None)
    stops = []
    user.add_event_handler("on_user_turn_stopped", lambda *args: stops.append(True))
    frames, _ = await run_test(
        user,
        pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
        frames_to_send=[
            *_turn(FIRST),
            WaitUntilFrame(condition=lambda: bool(stops)),
            VADUserStartedSpeakingFrame(),
            _audio(SECOND),
        ],
    )
    assert len(context.messages) == int(enabled)
    assert sum(isinstance(frame, LLMContextFrame) for frame in frames) == int(enabled)
    if enabled:
        assert _pcm(context.messages[0]) == FIRST


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed_format", [True, False])
async def test_invalid_audio_turn_does_not_contaminate_the_next_one(mixed_format):
    context = LLMContext()
    config = UserTurnAudioConfig(pre_speech_secs=0, max_turn_secs=0.03)
    user = _user(context, config)
    stops = []
    user.add_event_handler("on_user_turn_stopped", lambda *args: stops.append(True))
    frames, _ = await run_test(
        user,
        pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            _audio(FIRST),
            _audio(SECOND, rate=16000 if mixed_format else RATE),
            VADUserStoppedSpeakingFrame(),
            WaitUntilFrame(condition=lambda: len(stops) == 1),
            *_turn(SECOND),
            WaitUntilFrame(condition=lambda: len(stops) == 2),
        ],
    )
    assert [_pcm(message) for message in context.messages] == [SECOND]
    assert sum(isinstance(frame, LLMContextFrame) for frame in frames) == 1


def _source(pcm, user_id, track):
    frame = UserAudioRawFrame(audio=pcm, sample_rate=RATE, num_channels=1, user_id=user_id)
    frame.transport_source = track
    return frame


@pytest.mark.asyncio
@pytest.mark.parametrize("in_prefix", [True, False])
@pytest.mark.parametrize("user_id,track", [("Bob", "mic"), ("Alice", "other")])
async def test_source_change_discards_the_turn_before_it_enters_history(in_prefix, user_id, track):
    context = LLMContext()
    user = _user(context, UserTurnAudioConfig())
    stops = []
    user.add_event_handler("on_user_turn_stopped", lambda *args: stops.append(True))
    start = VADUserStartedSpeakingFrame()
    first = _source(FIRST, "Alice", "mic")
    frames, _ = await run_test(
        user,
        pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
        frames_to_send=[
            BotStartedSpeakingFrame(),
            *([first, start] if in_prefix else [start, first]),
            _source(SECOND, user_id, track),
            VADUserStoppedSpeakingFrame(),
            WaitUntilFrame(condition=lambda: len(stops) == 1),
            VADUserStartedSpeakingFrame(),
            _source(SECOND, user_id, track),
            VADUserStoppedSpeakingFrame(),
            WaitUntilFrame(condition=lambda: len(stops) == 2),
        ],
    )
    assert [_pcm(message) for message in context.messages] == [SECOND]
    assert sum(isinstance(frame, LLMContextFrame) for frame in frames) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("silence", [True, False])
async def test_empty_turn_recovery_with_and_without_audio_input(enabled, silence):
    context = LLMContext()
    user = _user(context, UserTurnAudioConfig() if enabled else None)
    stopped = asyncio.Event()
    user.add_event_handler("on_user_turn_stopped", lambda *args: stopped.set())
    frames, _ = await run_test(
        user,
        pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
        frames_to_send=[
            BotStartedSpeakingFrame(),
            VADUserStartedSpeakingFrame(),
            *([_audio(bytes(len(FIRST)))] if silence else []),
            VADUserStoppedSpeakingFrame(),
            WaitUntilFrame(condition=stopped.is_set),
        ],
    )
    assert [m["role"] for m in context.messages] == ([] if enabled else ["developer"])
    assert sum(isinstance(frame, LLMContextFrame) for frame in frames) == int(not enabled)


@pytest.mark.asyncio
async def test_default_audio_turn_strategy_does_not_replay_discarded_silence():
    requests = []

    async def create(**kwargs):
        requests.append(kwargs["messages"])
        return _stream("Hello.")

    context = LLMContext()
    user = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(audio_turns=UserTurnAudioConfig()),
    )
    stops = []
    user.add_event_handler("on_user_turn_stopped", lambda *args: stops.append(True))
    await run_test(
        Pipeline([user, _model(create)]),
        pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
        frames_to_send=[
            *_turn(bytes(len(FIRST))),
            WaitUntilFrame(condition=lambda: len(stops) == 1),
            *_turn(SECOND),
            WaitUntilFrame(condition=lambda: len(stops) == 2 and bool(requests)),
        ],
    )
    assert len(requests) == 1
    assert [_pcm(message) for message in requests[0] if message["role"] == "user"] == [SECOND]


@pytest.mark.asyncio
async def test_mute_during_wav_encoding_discards_the_pending_message():
    context = LLMContext()
    user = _user(context, UserTurnAudioConfig(), user_mute_strategies=[AlwaysUserMuteStrategy()])
    encoding = asyncio.Event()
    muted = asyncio.Event()
    encoded = asyncio.Event()
    user.add_event_handler("on_user_mute_started", lambda *args: muted.set())
    create = LLMContext.create_audio_message

    async def hold(**kwargs):
        message = await create(**kwargs)
        encoding.set()
        await muted.wait()
        encoded.set()
        return message

    with patch.object(LLMContext, "create_audio_message", side_effect=hold):
        frames, _ = await run_test(
            user,
            pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
            frames_to_send=[
                *_turn(FIRST),
                WaitUntilFrame(condition=encoding.is_set),
                BotStartedSpeakingFrame(),
                WaitUntilFrame(condition=encoded.is_set),
                BotStoppedSpeakingFrame(),
            ],
        )
    assert not context.messages
    assert not any(isinstance(frame, LLMContextFrame) for frame in frames)


@pytest.mark.asyncio
async def test_audio_turn_runs_before_the_incomplete_turn_watchdog():
    context = LLMContext()
    requests = []
    timeouts = []
    user = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            audio_turns=UserTurnAudioConfig(),
            filter_incomplete_user_turns=True,
        ),
    )
    user.add_event_handler("on_user_turn_stop_timeout", lambda *args: timeouts.append(True))

    async def create(**kwargs):
        requests.append(kwargs["messages"])
        return _stream("● Hello.")

    await run_test(
        Pipeline([user, _model(create)]),
        pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
        frames_to_send=[
            *_turn(FIRST),
            # The ordinary speech timeout is 0.6 s. The stop watchdog is 5 s.
            WaitUntilFrame(condition=lambda: bool(requests), timeout=3.0),
        ],
    )
    assert not timeouts
    assert len(requests) == 1
    assert _pcm(requests[0][-1]) == FIRST
    assert [_pcm(message) for message in context.messages] == [FIRST]


@pytest.mark.asyncio
@pytest.mark.parametrize("during_encoding", [False, True])
async def test_late_transcript_cannot_become_the_next_audio_turn(during_encoding):
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.turns.user_start import VADUserTurnStartStrategy

    context = LLMContext()
    encoding = asyncio.Event()
    received = asyncio.Event()
    stops = []

    class ObservedUser(LLMUserAggregator):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, TranscriptionFrame):
                received.set()

    user = ObservedUser(
        context,
        params=LLMUserAggregatorParams(
            audio_turns=UserTurnAudioConfig(),
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                stop=[
                    SpeechTimeoutUserTurnStopStrategy(
                        user_speech_timeout=0, wait_for_transcript=False
                    )
                ],
            ),
        ),
    )
    user.add_event_handler("on_user_turn_stopped", lambda *args: stops.append(True))
    create = LLMContext.create_audio_message

    async def encode(**kwargs):
        message = await create(**kwargs)
        if during_encoding and not encoding.is_set():
            encoding.set()
            await received.wait()
        return message

    with patch.object(LLMContext, "create_audio_message", side_effect=encode):
        frames, _ = await run_test(
            user,
            pipeline_params=PipelineParams(audio_in_sample_rate=RATE),
            frames_to_send=[
                *_turn(FIRST),
                WaitUntilFrame(
                    condition=encoding.is_set if during_encoding else lambda: len(stops) == 1
                ),
                TranscriptionFrame(text="late first turn", user_id="", timestamp="now"),
                WaitUntilFrame(condition=lambda: received.is_set() and len(stops) == 1),
                *_turn(SECOND),
                WaitUntilFrame(condition=lambda: len(stops) == 2),
            ],
        )

    assert sum(isinstance(frame, LLMContextFrame) for frame in frames) == 2
    messages = [message for message in context.messages if message["role"] == "user"]
    assert len(messages) == 2
    assert _pcm(messages[1]) == SECOND
