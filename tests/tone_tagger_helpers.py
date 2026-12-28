#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A scripted model for Pipecat Tone's tagger, and the label space a tagger resolves.

``FakeTaggerModel`` stands in for ``PipecatToneTaggerModel``: it answers each
sentence from a script, with labels of the shape the real model returns, and
records the turn, earlier sentences and sentence it was asked about. The turn
is what the tagger built for the reply, so a test reads the label space it
resolved from it.
"""

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

from pipecat.expressive.expression import (
    ExpressionCapabilities,
    ExpressionDelivery,
    ExpressionSound,
)
from pipecat.expressive.policy import ExpressionPolicy
from pipecat.expressive.processors.tone_tagger import PipecatToneTagger
from pipecat.expressive.processors.tone_tagger.model import PipecatToneTaggerModel
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSMetadataFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import run_test


@dataclass(frozen=True)
class Span:
    """A delivery for some words, by offsets in the sentence, as the model labels it."""

    start: int
    end: int
    delivery: str


@dataclass
class SentenceLabels:
    """One sentence's labels, with the fields the model's labels have."""

    delivery: str | None = None
    spans: list[Span] = field(default_factory=list)
    emphasis: list[tuple[int, int]] = field(default_factory=list)
    sound_before: str | None = None
    sound_after: str | None = None


class FakeTaggerModel:
    """Labels each sentence from a script, keyed by the sentence."""

    def __init__(
        self,
        labels: dict[str, SentenceLabels] | None = None,
        breaths_per_reply: int | None = None,
        error: Exception | None = None,
        breath_kinds: dict[str, float] | None = None,
    ):
        self.labels = labels or {}
        self.breaths_per_reply = breaths_per_reply
        self.breath_kinds = breath_kinds or {}
        self.calls: list[tuple[Any, list[str], str]] = []
        self.error = error

    def tag(self, turn: Any, earlier: list[str], sentence: str) -> SentenceLabels:
        self.calls.append((turn, earlier, sentence))
        if self.error:
            raise self.error
        return self.labels.get(sentence, SentenceLabels())


async def unshared_model(key, load):
    """Load a model without sharing it with other tests."""
    return load()


async def label_space(
    capabilities: ExpressionCapabilities,
    policy: ExpressionPolicy,
    *,
    service_name: str = "tts",
    vocabulary: dict[ExpressionDelivery | ExpressionSound, list[str]] | None = None,
) -> Any:
    """The label space a tagger resolves for a TTS service and a policy, read off its turn."""
    model = FakeTaggerModel()
    with (
        patch.object(PipecatToneTaggerModel, "download", lambda **kwargs: model),
        patch(
            "pipecat.expressive.processors.tone_tagger.processor.load_shared_model",
            unshared_model,
        ),
    ):
        await run_test(
            PipecatToneTagger(vocabulary=vocabulary),
            frames_to_send=[
                TTSMetadataFrame(service_name=service_name, expression=capabilities),
                LLMFullResponseStartFrame(),
                LLMTextFrame("Hi."),
                LLMFullResponseEndFrame(),
            ],
            pipeline_params=PipelineParams(
                enable_expressive_conversation=True, expression_policy=policy
            ),
        )
    ((turn, _, _),) = model.calls
    return turn.space
