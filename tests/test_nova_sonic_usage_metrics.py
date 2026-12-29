#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""AWS Nova Sonic reports token usage from its ``usageEvent`` stream events.

Nova Sonic emits a ``usageEvent`` whose ``details.delta`` carries the tokens
consumed since the previous event, split into speech/text buckets for input and
output. The service collapses those buckets into the modality-agnostic
``LLMTokenUsage`` (``prompt_tokens`` / ``completion_tokens``) and reports the
*delta* — not the cumulative ``details.total`` — so usage stays incremental per
event, matching the other speech-to-speech services.

The suite is skipped rather than failing collection when the optional AWS
dependencies aren't installed.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("aws_sdk_bedrock_runtime")

from aws_sdk_bedrock_runtime.models import (  # noqa: E402
    BidirectionalOutputPayloadPart,
    InvokeModelWithBidirectionalStreamOutputChunk,
)

from pipecat.frames.frames import (  # noqa: E402
    AggregatedTextFrame,
    ErrorFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData  # noqa: E402
from pipecat.pipeline.worker import PipelineParams  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.services.aws.nova_sonic.llm import AWSNovaSonicLLMService  # noqa: E402
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test  # noqa: E402


class FakeNovaSonicStream:
    """A bidirectional stream that answers with the given server events."""

    def __init__(self, events: list[dict]):
        self.input_stream = SimpleNamespace(send=self.send)
        self.received: asyncio.Queue = asyncio.Queue()
        for event in events:
            payload = json.dumps({"event": event}).encode("utf-8")
            self.received.put_nowait(
                InvokeModelWithBidirectionalStreamOutputChunk(
                    value=BidirectionalOutputPayloadPart(bytes_=payload)
                )
            )

    async def send(self, chunk):
        pass

    async def await_output(self):
        return None, self

    async def receive(self):
        return await self.received.get()

    async def close(self):
        pass


def _service(stream: FakeNovaSonicStream) -> AWSNovaSonicLLMService:
    class FakeStreamNovaSonic(AWSNovaSonicLLMService):
        def create_client(self):
            async def invoke_model_with_bidirectional_stream(_):
                return stream

            return SimpleNamespace(
                invoke_model_with_bidirectional_stream=invoke_model_with_bidirectional_stream
            )

    return FakeStreamNovaSonic(secret_access_key="test", access_key_id="test", region="us-east-1")


async def _reported_usage(events: list[dict]) -> list[LLMTokenUsage]:
    """Run a session that receives the events; return the token usage it reported."""
    service = _service(FakeNovaSonicStream(events))
    frames, up_frames = await run_test(
        service,
        frames_to_send=[LLMContextFrame(context=LLMContext()), SleepFrame(sleep=0.1)],
        pipeline_params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )
    assert not any(isinstance(f, ErrorFrame) for f in up_frames)
    return [
        data.value
        for f in frames
        if isinstance(f, MetricsFrame)
        for data in f.data
        if isinstance(data, LLMUsageMetricsData)
    ]


def _usage_event(input_text: int, output_speech: int) -> dict:
    return {
        "usageEvent": {
            "details": {
                "delta": {
                    "input": {"speechTokens": 0, "textTokens": input_text},
                    "output": {"speechTokens": output_speech, "textTokens": 0},
                },
            },
        }
    }


def test_can_generate_metrics():
    # Without this, start_llm_usage_metrics is a no-op and nothing is emitted.
    service = _service(FakeNovaSonicStream([]))
    assert service.can_generate_metrics()


@pytest.mark.asyncio
async def test_usage_event_reports_collapsed_delta():
    # A real usageEvent: delta is the increment for this event, total is the
    # cumulative session count. We report the delta, collapsing speech + text.
    usage = await _reported_usage(
        [
            {
                "usageEvent": {
                    "details": {
                        "delta": {
                            "input": {"speechTokens": 0, "textTokens": 3},
                            "output": {"speechTokens": 20, "textTokens": 0},
                        },
                        "total": {
                            "input": {"speechTokens": 288, "textTokens": 3443},
                            "output": {"speechTokens": 694, "textTokens": 203},
                        },
                    },
                }
            }
        ]
    )

    (tokens,) = usage
    assert tokens.prompt_tokens == 3  # 0 speech + 3 text
    assert tokens.completion_tokens == 20  # 20 speech + 0 text
    assert tokens.total_tokens == 23


@pytest.mark.asyncio
async def test_usage_event_with_no_tokens_is_skipped():
    # A zero-token delta (e.g. an event carrying no new usage) must not emit
    # an empty metrics frame. The event after it shows it was read.
    usage = await _reported_usage([_usage_event(0, 0), _usage_event(1, 2)])

    assert [(u.prompt_tokens, u.completion_tokens) for u in usage] == [(1, 2)]


@pytest.mark.asyncio
async def test_usage_event_with_missing_details_is_safe():
    # A malformed/partial usageEvent must not raise and must not emit. The
    # event after it shows the stream is still being read.
    usage = await _reported_usage([{"usageEvent": {}}, _usage_event(1, 2)])

    assert [(u.prompt_tokens, u.completion_tokens) for u in usage] == [(1, 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_spoken_transcript_follows_audio_unless_interrupted(interrupted):
    def text_start(stage):
        return {
            "contentStart": {
                "role": "ASSISTANT",
                "type": "TEXT",
                "additionalModelFields": json.dumps({"generationStage": stage}),
            }
        }

    events = [
        text_start("SPECULATIVE"),
        {"textOutput": {"content": "Hello there."}},
        {"contentEnd": {"stopReason": "END_OF_CONTENT"}},
    ]
    if interrupted:
        events.extend([text_start("FINAL"), {"contentEnd": {"stopReason": "INTERRUPTED"}}])

    # A subsequent audio block must not replay a completed or interrupted segment.
    audio_start = {"contentStart": {"role": "ASSISTANT", "type": "AUDIO"}}
    events.extend(
        [
            audio_start,
            {"audioOutput": {"content": "AAA="}},
            {"contentEnd": {"stopReason": "END_OF_CONTENT"}},
            audio_start,
            {"contentEnd": {"stopReason": "END_TURN"}},
            {"completionEnd": {}},
        ]
    )
    stream = FakeNovaSonicStream(events)
    frames, upstream = await run_test(
        _service(stream),
        frames_to_send=[
            LLMContextFrame(context=LLMContext()),
            WaitUntilFrame(condition=stream.received.empty),
        ],
    )
    assert not any(isinstance(f, ErrorFrame) for f in upstream)
    assert any(isinstance(f, TTSAudioRawFrame) for f in frames)
    if interrupted:
        assert any(isinstance(f, InterruptionFrame) for f in frames)
        assert not any(isinstance(f, TTSTextFrame) for f in frames)
        return

    llm_text, announcement, audio, spoken = [
        f for f in frames if isinstance(f, (LLMTextFrame, AggregatedTextFrame, TTSAudioRawFrame))
    ]
    assert isinstance(llm_text, LLMTextFrame)
    assert type(announcement) is AggregatedTextFrame
    assert isinstance(audio, TTSAudioRawFrame)
    assert isinstance(spoken, TTSTextFrame)
    assert llm_text.text == announcement.text == spoken.text == "Hello there."
    assert not llm_text.append_to_context and not announcement.append_to_context
    assert spoken.append_to_context
    assert announcement.will_be_spoken and spoken.will_be_spoken
    assert spoken.segment_id == announcement.id
