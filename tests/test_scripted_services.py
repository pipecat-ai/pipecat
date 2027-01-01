#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the scripted STT, LLM, and TTS services in pipecat.tests.services."""

import pytest

from pipecat.frames.frames import (
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceMetadataFrame,
    LLMTextFrame,
    STTMetadataFrame,
    STTMuteFrame,
    TextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.settings import STTSettings
from pipecat.tests.services import (
    FunctionCall,
    ScriptedLLMService,
    ScriptedSTTService,
    ScriptedTTSService,
)
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language

SAMPLE_RATE = 16000


def _audio_frame(user_id: str | None = None) -> InputAudioRawFrame:
    pcm = b"\x00\x00" * 160
    if user_id is not None:
        return UserAudioRawFrame(
            audio=pcm, sample_rate=SAMPLE_RATE, num_channels=1, user_id=user_id
        )
    return InputAudioRawFrame(audio=pcm, sample_rate=SAMPLE_RATE, num_channels=1)


def _audio_duration_s(frames: list[TTSAudioRawFrame]) -> float:
    return sum(len(f.audio) // (2 * f.num_channels) / f.sample_rate for f in frames)


@pytest.mark.asyncio
async def test_scripted_stt_emits_transcripts_per_segment():
    stt = ScriptedSTTService(
        transcripts=["First turn.", "", "Third turn."],
        sample_rate=SAMPLE_RATE,
    )
    seen: list[TranscriptionFrame] = []

    class _TranscriptWatcher(BaseObserver):
        async def on_push_frame(self, data: FramePushed):
            if data.source is stt and isinstance(data.frame, TranscriptionFrame):
                seen.append(data.frame)

    down, _ = await run_test(
        stt,
        observers=[_TranscriptWatcher()],
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            _audio_frame(user_id="user-1"),
            VADUserStoppedSpeakingFrame(),
            WaitUntilFrame(condition=lambda: len(seen) == 1),
            VADUserStartedSpeakingFrame(),
            _audio_frame(user_id="user-1"),
            VADUserStoppedSpeakingFrame(),
            VADUserStartedSpeakingFrame(),
            _audio_frame(user_id="user-2"),
            VADUserStoppedSpeakingFrame(),
            # Extra segment after script is exhausted emits nothing.
            WaitUntilFrame(condition=lambda: len(seen) == 2),
            VADUserStartedSpeakingFrame(),
            _audio_frame(user_id="user-2"),
            VADUserStoppedSpeakingFrame(),
        ],
    )

    assert any(isinstance(f, STTMetadataFrame) and f.ttfs_p99_latency == 0.0 for f in down)
    transcripts = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert [(f.text, f.user_id, f.finalized) for f in transcripts] == [
        ("First turn.", "user-1", True),
        ("Third turn.", "user-2", True),
    ]


@pytest.mark.asyncio
async def test_scripted_stt_respects_mute_and_language():
    stt = ScriptedSTTService(
        transcripts=["Unmuted."],
        sample_rate=SAMPLE_RATE,
        settings=STTSettings(model="scripted", language=Language.FR),
    )

    down, _ = await run_test(
        stt,
        frames_to_send=[
            STTMuteFrame(mute=True),
            VADUserStartedSpeakingFrame(),
            _audio_frame(),
            VADUserStoppedSpeakingFrame(),
            STTMuteFrame(mute=False),
            VADUserStartedSpeakingFrame(),
            _audio_frame(),
            VADUserStoppedSpeakingFrame(),
        ],
    )

    transcripts = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert len(transcripts) == 1
    assert transcripts[0].text == "Unmuted."
    assert transcripts[0].language == Language.FR


@pytest.mark.asyncio
async def test_scripted_llm_text_replies_and_exhaustion():
    llm = ScriptedLLMService(replies=["Hello.", "", "Bye."])
    ctx = LLMContext()

    down, _ = await run_test(
        llm,
        frames_to_send=[
            LLMContextFrame(ctx),
            LLMContextFrame(ctx),
            LLMContextFrame(ctx),
            LLMContextFrame(ctx),
        ],
    )

    assert [type(f) for f in down] == [
        LLMServiceMetadataFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMFullResponseEndFrame,
    ]
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Hello.", "Bye."]
    assert len(llm.contexts) == 4


@pytest.mark.asyncio
async def test_scripted_llm_function_call_then_text():
    llm = ScriptedLLMService(
        replies=[
            FunctionCall("get_weather", {"city": "Paris"}),
            "It's sunny in Paris.",
        ]
    )

    async def get_weather(params: FunctionCallParams):
        await params.result_callback({"temp_c": 22, "city": params.arguments["city"]})

    llm.register_function("get_weather", get_weather)

    context = LLMContext([{"role": "user", "content": "Weather in Paris?"}])
    aggregators = LLMContextAggregatorPair(context)
    pipeline = Pipeline([aggregators.user(), llm, aggregators.assistant()])

    _, up = await run_test(
        pipeline,
        frames_to_send=[
            LLMContextFrame(context),
            WaitUntilFrame(condition=lambda: len(llm.contexts) == 2),
            SleepFrame(0.05),
        ],
    )

    assert any(isinstance(f, FunctionCallsStartedFrame) for f in up)
    assert any(
        isinstance(f, FunctionCallInProgressFrame)
        and f.function_name == "get_weather"
        and f.tool_call_id == "call_1"
        and f.arguments == {"city": "Paris"}
        for f in up
    )
    assert any(
        isinstance(f, FunctionCallResultFrame)
        and f.function_name == "get_weather"
        and f.result == {"temp_c": 22, "city": "Paris"}
        for f in up
    )
    assert any(
        m.get("role") == "assistant" and m.get("content") == "It's sunny in Paris."
        for m in context.get_messages()
    )
    # Turn 1 snapshot must not be mutated by later context updates.
    assert len(llm.contexts[0]) == 1
    assert any(m.get("role") == "tool" for m in llm.contexts[1])


@pytest.mark.asyncio
async def test_scripted_llm_parallel_calls_and_preamble():
    llm = ScriptedLLMService(
        replies=[
            [
                "Checking both. ",
                FunctionCall("lookup", {"id": 1}, tool_call_id="a"),
                FunctionCall("lookup", {"id": 2}),
            ],
            "All done.",
        ]
    )
    seen_ids: list[int] = []

    async def lookup(params: FunctionCallParams):
        seen_ids.append(params.arguments["id"])
        await params.result_callback({"ok": True})

    llm.register_function("lookup", lookup)

    context = LLMContext([{"role": "user", "content": "Check 1 and 2"}])
    aggregators = LLMContextAggregatorPair(context)
    pipeline = Pipeline([aggregators.user(), llm, aggregators.assistant()])
    llm_texts: list[str] = []

    class _TextWatcher(BaseObserver):
        async def on_push_frame(self, data: FramePushed):
            if data.source is llm and isinstance(data.frame, LLMTextFrame):
                llm_texts.append(data.frame.text)

    _, up = await run_test(
        pipeline,
        observers=[_TextWatcher()],
        frames_to_send=[
            LLMContextFrame(context),
            WaitUntilFrame(condition=lambda: len(llm.contexts) == 2),
            SleepFrame(0.05),
        ],
    )

    assert sorted(seen_ids) == [1, 2]
    in_progress = [f for f in up if isinstance(f, FunctionCallInProgressFrame)]
    assert sorted(f.tool_call_id for f in in_progress) == ["a", "call_1"]
    assert llm_texts == ["Checking both. ", "All done."]


@pytest.mark.asyncio
async def test_scripted_llm_run_inference():
    llm = ScriptedLLMService(
        replies=[
            "First.",
            ["Part ", FunctionCall("noop"), "two."],
            FunctionCall("noop"),
        ]
    )
    ctx = LLMContext([{"role": "user", "content": "hi"}])

    assert await llm.run_inference(ctx) == "First."
    assert await llm.run_inference(ctx) == "Part two."
    assert await llm.run_inference(ctx) is None
    assert await llm.run_inference(ctx) is None
    assert len(llm.contexts) == 4


@pytest.mark.asyncio
async def test_scripted_tts_silence_duration_and_context_lifecycle():
    tts = ScriptedTTSService(
        words_per_minute=150.0,
        sample_rate=SAMPLE_RATE,
        chunk_duration_s=0.1,
    )

    down, _ = await run_test(
        tts,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            TextFrame("One two three four five."),
            LLMFullResponseEndFrame(),
            SleepFrame(0.05),
        ],
    )

    started = [f for f in down if isinstance(f, TTSStartedFrame)]
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    texts = [f for f in down if isinstance(f, TTSTextFrame)]
    stopped = [f for f in down if isinstance(f, TTSStoppedFrame)]

    assert len(started) == 1
    assert len(stopped) == 1
    assert started[0].context_id
    assert stopped[0].context_id == started[0].context_id
    assert all(f.context_id == started[0].context_id for f in audio)
    assert all(f.audio == bytes(len(f.audio)) for f in audio)
    # 5 words at 150 WPM = 2.0 seconds.
    assert _audio_duration_s(audio) == pytest.approx(2.0, abs=0.001)
    assert [f.text for f in texts] == ["One two three four five."]
    assert texts[0].context_id == started[0].context_id
    assert tts.spoken_texts == ["One two three four five."]

    frame_types = [
        type(f)
        for f in down
        if isinstance(
            f,
            (
                LLMFullResponseStartFrame,
                TTSStartedFrame,
                TTSTextFrame,
                TTSStoppedFrame,
                LLMFullResponseEndFrame,
            ),
        )
    ]
    assert frame_types == [
        LLMFullResponseStartFrame,
        TTSStartedFrame,
        TTSTextFrame,
        TTSStoppedFrame,
        LLMFullResponseEndFrame,
    ]


@pytest.mark.asyncio
async def test_scripted_tts_tool_only_turn_and_speak_frame():
    tts = ScriptedTTSService(sample_rate=SAMPLE_RATE)

    down, _ = await run_test(
        tts,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMFullResponseEndFrame(),
            TTSSpeakFrame("Hello there."),
            SleepFrame(0.05),
        ],
    )

    boundaries = [
        f for f in down if isinstance(f, (LLMFullResponseStartFrame, LLMFullResponseEndFrame))
    ]
    assert [type(f) for f in boundaries] == [LLMFullResponseStartFrame, LLMFullResponseEndFrame]
    assert len([f for f in down if isinstance(f, TTSStartedFrame)]) == 1
    assert len([f for f in down if isinstance(f, TTSStoppedFrame)]) == 1
    assert _audio_duration_s([f for f in down if isinstance(f, TTSAudioRawFrame)]) == pytest.approx(
        0.8, abs=0.001
    )


def test_scripted_tts_rejects_non_positive_rates():
    with pytest.raises(ValueError, match="words_per_minute"):
        ScriptedTTSService(words_per_minute=0)
    with pytest.raises(ValueError, match="chunk_duration_s"):
        ScriptedTTSService(chunk_duration_s=-0.1)


@pytest.mark.asyncio
async def test_full_offline_pipeline_with_tool_call():
    stt = ScriptedSTTService(
        transcripts=["What's the weather in Paris?"],
        sample_rate=SAMPLE_RATE,
    )
    llm = ScriptedLLMService(
        replies=[
            FunctionCall("get_weather", {"city": "Paris"}),
            "It is sunny in Paris.",
        ]
    )
    tts = ScriptedTTSService(words_per_minute=150.0, sample_rate=SAMPLE_RATE)

    async def get_weather(params: FunctionCallParams):
        await params.result_callback({"forecast": "sunny"})

    llm.register_function("get_weather", get_weather)

    context = LLMContext()
    aggregators = LLMContextAggregatorPair(context)
    pipeline = Pipeline([stt, aggregators.user(), llm, tts, aggregators.assistant()])

    down, _ = await run_test(
        pipeline,
        pipeline_params=PipelineParams(
            audio_in_sample_rate=SAMPLE_RATE,
            audio_out_sample_rate=SAMPLE_RATE,
            enable_metrics=False,
            enable_usage_metrics=False,
        ),
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            _audio_frame(user_id="alice"),
            VADUserStoppedSpeakingFrame(),
            WaitUntilFrame(condition=lambda: tts.spoken_texts == ["It is sunny in Paris."]),
            SleepFrame(0.1),
        ],
    )

    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert _audio_duration_s(audio) == pytest.approx(2.0, abs=0.001)
    assert len(llm.contexts) == 2
    assert any(
        m.get("role") == "user" and "Paris" in m.get("content", "") for m in context.get_messages()
    )
    assert any(m.get("role") == "tool" for m in context.get_messages())
    assert any(
        m.get("role") == "assistant" and m.get("content") == "It is sunny in Paris."
        for m in context.get_messages()
    )
