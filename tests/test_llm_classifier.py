#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for LLMClassifier.

A scripted LLM service stands in for the model: ``run_inference()`` returns
the next scripted reply, so the tests exercise the question rendering, the
JSON parsing and the results.
"""

import asyncio
import base64
import os

import pytest

from pipecat.classifiers.base_classifier import (
    ChoiceQuestion,
    ClassifierError,
    ClassifierImage,
    ScoreQuestion,
    YesNoQuestion,
)
from pipecat.classifiers.llm.classifier import LLMClassifier
from pipecat.metrics.metrics import ProcessingMetricsData
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService


class _ScriptedLLM(LLMService):
    """Answers run_inference() with the next scripted reply and records the request."""

    def __init__(self, *replies: str | None):
        super().__init__()
        self._replies = list(replies)
        self.requests: list[tuple[str, str | None]] = []
        self.schemas: list[dict | None] = []

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict | None = None,
    ) -> str | None:
        content = context.messages[-1]["content"]
        assert isinstance(content, str)
        self.requests.append((content, system_instruction))
        self.schemas.append(response_schema)
        return self._replies.pop(0)


class _NoInferenceLLM(LLMService):
    pass


class _FailingLLM(LLMService):
    """Fails run_inference() the way a provider client does."""

    async def run_inference(self, context, **kwargs) -> str | None:
        raise RuntimeError("connection reset")


class _SilentLLM(LLMService):
    """Never answers run_inference()."""

    async def run_inference(self, context, **kwargs) -> str | None:
        await asyncio.Event().wait()
        return None


def _classifier(*replies: str | None, **kwargs) -> tuple[LLMClassifier, _ScriptedLLM]:
    llm = _ScriptedLLM(*replies)
    return LLMClassifier(llm=llm, **kwargs), llm


@pytest.mark.asyncio
async def test_yes_no_answers_from_the_json_reply():
    classifier, _ = _classifier('{"greeting": {"probability": 0.93}}')
    results = await classifier.yes_no(
        "Hello?", {"greeting": YesNoQuestion(instructions="a greeting?")}
    )
    assert results["greeting"].probability == 0.93


@pytest.mark.asyncio
async def test_choice_answers_with_a_probability_per_option():
    classifier, _ = _classifier(
        '{"turn": {"choice": "short", "probabilities": {"short": 0.8, "complete": 0.2}}}'
    )
    question = ChoiceQuestion(
        instructions="is the turn over?",
        options={"complete": "finished", "short": "cut off", "long": "needs time"},
    )
    results = await classifier.choice("I'd like to", {"turn": question})

    assert results["turn"].choice == "short"
    assert results["turn"].probabilities == {"complete": 0.2, "short": 0.8, "long": 0.0}
    assert results["turn"].confidence == 0.8


@pytest.mark.asyncio
async def test_score_answers_from_a_probability_per_level():
    classifier, _ = _classifier('{"mood": {"probabilities": {"0": 0.0, "1": 0.3, "2": 0.7}}}')
    question = ScoreQuestion(instructions="how upset?", levels=["calm", "impatient", "frustrated"])
    results = await classifier.score("This is the third time!", {"mood": question})

    assert results["mood"].score == pytest.approx(1.7)
    assert results["mood"].confidence == 0.7
    assert [(l.level, l.probability) for l in results["mood"].levels] == [
        ("calm", 0.0),
        ("impatient", 0.3),
        ("frustrated", 0.7),
    ]
    assert results["mood"].probability("frustrated") == 0.7


@pytest.mark.asyncio
async def test_score_probabilities_are_scaled_to_sum_to_one():
    classifier, _ = _classifier('{"mood": {"probabilities": {"0": 0.5, "1": 1.0}}}')
    question = ScoreQuestion(instructions="how upset?", levels=["calm", "upset"])
    results = await classifier.score("hmm", {"mood": question})

    assert [l.probability for l in results["mood"].levels] == pytest.approx([1 / 3, 2 / 3])
    assert results["mood"].score == pytest.approx(2 / 3)


@pytest.mark.asyncio
async def test_a_score_without_any_probability_is_an_error():
    classifier, _ = _classifier('{"mood": {"probabilities": {}}}')
    question = ScoreQuestion(instructions="how upset?", levels=["calm", "upset"])
    with pytest.raises(ClassifierError):
        await classifier.score("hmm", {"mood": question})


@pytest.mark.asyncio
async def test_several_questions_go_in_one_call():
    classifier, llm = _classifier(
        '{"greeting": {"probability": 0.9}, "mood": {"probabilities": {"0": 1.0, "1": 0.0}}}'
    )
    results = await classifier.ask(
        "Hello there!",
        {
            "greeting": YesNoQuestion(instructions="a greeting?"),
            "mood": ScoreQuestion(instructions="how upset?", levels=["calm", "upset"]),
        },
    )

    assert len(llm.requests) == 1
    assert results["greeting"].probability == 0.9
    assert results["mood"].score == 0.0


@pytest.mark.asyncio
async def test_the_question_is_rendered_with_its_options_and_the_reply_shape():
    classifier, llm = _classifier('{"which": {"choice": "a"}}')
    await classifier.choice(
        {"assistant": "Where to?", "user": "japan"},
        {"which": ChoiceQuestion(instructions="which?", options={"a": "first", "b": None})},
    )

    message, instructions = llm.requests[0]
    assert message.startswith('Input:\n{\n  "assistant": "Where to?"')
    assert 'Question "which": which?' in message
    assert "- a: first\n- b\n" in message
    assert 'Reply with one JSON object of this shape: {"which": <answer to "which">}' in message
    assert instructions is not None and "single JSON object" in instructions


@pytest.mark.asyncio
async def test_yes_and_no_meanings_are_written_into_the_question():
    classifier, llm = _classifier('{"q": {"probability": 0.1}}')
    await classifier.yes_no(
        "Hello?",
        {"q": YesNoQuestion(instructions="is this a voicemail?", yes="a recording", no="a person")},
    )
    message, _ = llm.requests[0]
    assert "Yes means: a recording" in message
    assert "No means: a person" in message


@pytest.mark.asyncio
async def test_custom_instructions_reach_the_llm():
    classifier, llm = _classifier('{"q": {"probability": 0.5}}', instructions="Decide.")
    await classifier.yes_no("hi", {"q": YesNoQuestion(instructions="?")})
    assert llm.requests[0][1] == "Decide."


@pytest.mark.asyncio
async def test_a_fenced_reply_is_parsed():
    classifier, _ = _classifier('Sure:\n```json\n{"q": {"probability": 0.4}}\n```\n')
    results = await classifier.yes_no("hi", {"q": YesNoQuestion(instructions="?")})
    assert results["q"].probability == 0.4


@pytest.mark.asyncio
async def test_the_reply_schema_has_one_answer_per_question():
    classifier, llm = _classifier(
        '{"q": {"probability": 0.5}, "w": {"choice": "a", "probabilities": {"a": 1, "b": 0}}}'
    )
    await classifier.ask(
        "hi",
        {
            "q": YesNoQuestion(instructions="?"),
            "w": ChoiceQuestion(instructions="?", options={"a": "", "b": None}),
        },
    )

    schema = llm.schemas[0]
    assert schema is not None
    assert schema["required"] == ["q", "w"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["q"]["required"] == ["probability"]
    choice = schema["properties"]["w"]["properties"]
    assert choice["choice"]["enum"] == ["a", "b"]
    assert choice["probabilities"]["required"] == ["a", "b"]


@pytest.mark.asyncio
async def test_the_score_schema_asks_for_a_probability_per_level():
    classifier, llm = _classifier('{"mood": {"probabilities": {"0": 0.5, "1": 0.5}}}')
    await classifier.score("hi", {"mood": ScoreQuestion(instructions="?", levels=["a", "b"])})

    schema = llm.schemas[0]
    assert schema is not None
    assert schema["properties"]["mood"]["required"] == ["probabilities"]
    assert schema["properties"]["mood"]["properties"]["probabilities"]["required"] == ["0", "1"]


@pytest.mark.asyncio
async def test_a_choice_without_probabilities_has_no_confidence():
    classifier, _ = _classifier('{"q": {"choice": "b"}}')
    results = await classifier.choice(
        "hi", {"q": ChoiceQuestion(instructions="?", options={"a": "", "b": ""})}
    )
    assert results["q"].choice == "b"
    assert results["q"].confidence == 0.0
    assert results["q"].probabilities == {"a": 0.0, "b": 0.0}


@pytest.mark.asyncio
async def test_a_lone_answer_without_its_name_is_accepted():
    classifier, _ = _classifier('{"choice": "b", "probabilities": {"a": 0.2, "b": 0.8}}')
    results = await classifier.choice(
        "hi", {"q": ChoiceQuestion(instructions="?", options={"a": "", "b": ""})}
    )
    assert results["q"].choice == "b"


@pytest.mark.asyncio
async def test_a_failed_llm_call_is_a_classifier_error():
    classifier = LLMClassifier(llm=_FailingLLM())
    with pytest.raises(ClassifierError, match="connection reset"):
        await classifier.yes_no("hi", {"q": YesNoQuestion(instructions="?")})


class _SchemaRejectingLLM(LLMService):
    """Rejects run_inference() while a response schema is given; answers without one."""

    def __init__(self, reply: str | None, retry_error: Exception | None = None):
        super().__init__()
        self._reply = reply
        self._retry_error = retry_error
        self.schemas: list[dict | None] = []

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict | None = None,
    ) -> str | None:
        self.schemas.append(response_schema)
        if response_schema is not None:
            raise RuntimeError("Error code: 501 - structured output is unavailable")
        if self._retry_error is not None:
            raise self._retry_error
        return self._reply


class _CountingFailingLLM(LLMService):
    """Fails run_inference() with an unrelated error, counting the calls."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    async def run_inference(self, context, **kwargs) -> str | None:
        self.calls += 1
        raise RuntimeError("connection reset")


@pytest.mark.asyncio
async def test_a_schema_rejection_is_asked_again_without_the_schema():
    llm = _SchemaRejectingLLM('{"greeting": {"probability": 0.9}}')
    classifier = LLMClassifier(llm=llm)
    results = await classifier.yes_no(
        "Hello?", {"greeting": YesNoQuestion(instructions="a greeting?")}
    )
    assert results["greeting"].probability == 0.9
    assert len(llm.schemas) == 2
    assert llm.schemas[0] is not None
    assert llm.schemas[1] is None


@pytest.mark.asyncio
async def test_an_unrelated_failure_is_not_retried():
    llm = _CountingFailingLLM()
    classifier = LLMClassifier(llm=llm)
    with pytest.raises(ClassifierError, match="connection reset"):
        await classifier.yes_no("hi", {"q": YesNoQuestion(instructions="?")})
    assert llm.calls == 1


@pytest.mark.asyncio
async def test_a_failed_schema_free_retry_is_a_classifier_error():
    llm = _SchemaRejectingLLM(None, retry_error=RuntimeError("boom"))
    classifier = LLMClassifier(llm=llm)
    with pytest.raises(ClassifierError, match="failed to answer: boom"):
        await classifier.yes_no("hi", {"q": YesNoQuestion(instructions="?")})


@pytest.mark.asyncio
async def test_a_text_reply_is_an_error():
    classifier, _ = _classifier("I think yes.")
    with pytest.raises(ClassifierError, match="JSON object"):
        await classifier.yes_no("hi", {"q": YesNoQuestion(instructions="?")})


@pytest.mark.asyncio
async def test_a_missing_answer_is_an_error():
    classifier, _ = _classifier('{"other": {"probability": 0.5}}')
    with pytest.raises(ClassifierError, match="no answer for 'a'"):
        await classifier.yes_no(
            "hi", {"a": YesNoQuestion(instructions="?"), "b": YesNoQuestion(instructions="?")}
        )


@pytest.mark.asyncio
async def test_a_choice_outside_the_options_is_an_error():
    classifier, _ = _classifier('{"q": {"choice": "c"}}')
    with pytest.raises(ClassifierError, match="not an option"):
        await classifier.choice(
            "hi", {"q": ChoiceQuestion(instructions="?", options={"a": "", "b": ""})}
        )


@pytest.mark.asyncio
async def test_a_reply_that_does_not_come_in_time_is_an_error():
    classifier = LLMClassifier(llm=_SilentLLM(), timeout=0.05)
    with pytest.raises(ClassifierError, match="did not answer within"):
        await classifier.yes_no("hello", {"answer": YesNoQuestion(instructions="a greeting?")})


@pytest.mark.asyncio
async def test_a_service_without_run_inference_is_an_error():
    classifier = LLMClassifier(llm=_NoInferenceLLM())
    with pytest.raises(ClassifierError, match="one-shot"):
        await classifier.yes_no("hi", {"q": YesNoQuestion(instructions="?")})


@pytest.mark.asyncio
async def test_every_call_reports_its_time_without_tokens():
    classifier, _ = _classifier('{"answer": {"probability": 0.9}}')
    reported = asyncio.Event()
    seen: list = []

    @classifier.event_handler("on_metrics")
    async def on_metrics(classifier, data):
        seen.extend(data)
        reported.set()

    await classifier.yes_no("hello", {"answer": YesNoQuestion(instructions="a greeting?")})
    await asyncio.wait_for(reported.wait(), 1)

    (processing,) = seen
    assert isinstance(processing, ProcessingMetricsData)
    assert processing.processor == classifier.name
    assert processing.model is None
    assert processing.value >= 0


@pytest.mark.asyncio
async def test_a_named_classifier_reports_metrics_under_its_name():
    classifier, _ = _classifier('{"answer": {"probability": 0.9}}', name="voicemail")
    reported = asyncio.Event()
    seen: list = []

    @classifier.event_handler("on_metrics")
    async def on_metrics(classifier, data):
        seen.extend(data)
        reported.set()

    await classifier.yes_no("hello", {"answer": YesNoQuestion(instructions="a greeting?")})
    await asyncio.wait_for(reported.wait(), 1)

    assert classifier.name == "voicemail"
    assert seen[0].processor == "voicemail"


class _RecordingLLM(LLMService):
    """Answers run_inference() with one reply and keeps the message it was sent."""

    def __init__(self, reply: str):
        super().__init__()
        self._reply = reply
        self.contents: list = []

    async def run_inference(self, context: LLMContext, **kwargs) -> str | None:
        self.contents.append(context.messages[-1]["content"])
        return self._reply


@pytest.mark.asyncio
async def test_images_go_to_the_llm_before_the_questions():
    llm = _RecordingLLM('{"red": {"probability": 0.9}}')
    classifier = LLMClassifier(llm=llm)
    image = ClassifierImage(data=b"jpeg bytes", content_type="image/jpeg")
    question = {"red": YesNoQuestion(instructions="is there a red circle?")}
    assert classifier.supports_images

    results = await classifier.yes_no("A camera frame.", question, inputs=[image, image])
    await classifier.yes_no("No frame.", question)

    assert results["red"].probability == 0.9
    with_images, without_images = llm.contents
    url = f"data:image/jpeg;base64,{base64.b64encode(b'jpeg bytes').decode()}"
    assert with_images[:2] == [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    assert with_images[2]["type"] == "text"
    assert "A camera frame." in with_images[2]["text"]
    assert isinstance(without_images, str)


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
@pytest.mark.asyncio
async def test_a_vision_llm_answers_a_question_about_an_image():
    import io

    from PIL import Image, ImageDraw

    from pipecat.services.openai.llm import OpenAILLMService

    def circle(color: str) -> ClassifierImage:
        image = Image.new("RGB", (640, 480), "white")
        ImageDraw.Draw(image).ellipse((220, 140, 420, 340), fill=color)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
        return ClassifierImage(data=buffer.getvalue(), content_type="image/jpeg")

    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(model="gpt-4.1-mini"),
    )
    classifier = LLMClassifier(llm=llm, timeout=30)
    question = {"red": YesNoQuestion(instructions="Is there a red circle in the image?")}

    red = await classifier.yes_no("A camera frame.", question, inputs=[circle("red")])
    blue = await classifier.yes_no("A camera frame.", question, inputs=[circle("blue")])

    assert red["red"].is_yes
    assert not blue["red"].is_yes
