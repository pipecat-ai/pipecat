#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import io
import json
import os
import ssl
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from PIL import Image, ImageDraw

from pipecat.classifiers.base_classifier import (
    ChoiceQuestion,
    ClassifierError,
    ClassifierImage,
    ScoreQuestion,
    YesNoQuestion,
    YesNoResult,
)
from pipecat.classifiers.typesafe.jev.classifier import JEV_MAX_CHOICE_OPTIONS, JevClassifier
from pipecat.classifiers.typesafe.jev.client import JevClient
from pipecat.metrics.metrics import LLMUsageMetricsData, ProcessingMetricsData
from pipecat.utils.asyncio.task_manager import TaskManager

USAGE = {"input_tokens": 12, "output_tokens": 3}


@contextmanager
def _http_clients(handler: Callable | None = None) -> Iterator[list[Any]]:
    """Collect the httpx clients built inside, each keeping the arguments it was built with.

    A ``handler`` answers their requests instead of the network.
    """
    built = []

    class RecordedClient(httpx.AsyncClient):
        def __init__(self, **kwargs):
            self.arguments = kwargs
            if handler:
                kwargs = {**kwargs, "transport": httpx.MockTransport(handler)}
            super().__init__(**kwargs)
            built.append(self)

    with patch.object(httpx, "AsyncClient", RecordedClient):
        yield built


def _client(handler: Callable[[httpx.Request], httpx.Response], **kwargs) -> JevClient:
    """A client whose requests ``handler`` answers instead of Jev."""
    with _http_clients(handler):
        return JevClient(api_key="key", **kwargs)


def _circle(color: str) -> ClassifierImage:
    """A camera-sized JPEG with a circle in the middle."""
    image = Image.new("RGB", (640, 480), "white")
    ImageDraw.Draw(image).ellipse((220, 140, 420, 340), fill=color)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return ClassifierImage(data=buffer.getvalue(), content_type="image/jpeg")


def _reply(answer: dict) -> httpx.Response:
    return httpx.Response(
        200, json={"model": "jev-1.16.0", "answers": {"answer": answer}, "usage": USAGE}
    )


class TestJevClient:
    @pytest.mark.asyncio
    async def test_sends_one_question_with_auth(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers["Authorization"]
            seen["body"] = json.loads(request.content)
            return _reply({"type": "noul", "noul": 0.9})

        client = _client(handler)
        answers, usage = await client.ask(
            "hello", {"answer": {"type": "noul", "instructions": "a greeting?"}}
        )
        answer = answers["answer"]

        assert answer == {"type": "noul", "noul": 0.9}
        assert (usage.input_tokens, usage.output_tokens) == (12, 3)
        assert seen["url"] == "https://api.typesafe.ai/v1/systemone"
        assert seen["auth"] == "Bearer key"
        assert seen["body"] == {
            "model": "jev-1.16.0",
            "state": "hello",
            "questions": {"answer": {"type": "noul", "instructions": "a greeting?"}},
        }
        await client.close()

    @pytest.mark.asyncio
    async def test_counts_tokens_over_requests(self):
        client = _client(lambda request: _reply({"type": "noul", "noul": 0.5}))
        await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.ask("b", {"answer": {"type": "noul", "instructions": "?"}})

        assert client.usage.input_tokens == 24
        assert client.usage.output_tokens == 6
        await client.close()

    @pytest.mark.asyncio
    async def test_retries_when_busy(self, monkeypatch):
        statuses = iter([429, 529])
        waits = []

        async def no_sleep(seconds):
            waits.append(seconds)

        monkeypatch.setattr("pipecat.classifiers.typesafe.jev.client.asyncio.sleep", no_sleep)

        def handler(request: httpx.Request) -> httpx.Response:
            status = next(statuses, None)
            if status is not None:
                return httpx.Response(status)
            return _reply({"type": "noul", "noul": 0.7})

        client = _client(handler)
        answer = (await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}}))[0][
            "answer"
        ]

        assert answer["noul"] == 0.7
        assert waits == [0.25, 0.5]
        await client.close()

    @pytest.mark.asyncio
    async def test_gives_up_after_max_retries(self, monkeypatch):
        async def no_sleep(seconds):
            pass

        monkeypatch.setattr("pipecat.classifiers.typesafe.jev.client.asyncio.sleep", no_sleep)
        client = _client(lambda request: httpx.Response(429), max_retries=2)

        with pytest.raises(ClassifierError, match="busy"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_sends_assets_with_the_images_header(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["header"] = request.headers.get("TypeSafe-Danger-Zone-Images")
            seen["body"] = json.loads(request.content)
            return _reply({"type": "noul", "noul": 0.9})

        client = _client(handler)
        asset = {"type": "image", "format": "jpg", "data_base64": "anBlZw=="}
        await client.ask(
            {"images": ["ref-1"], "state": "a frame"},
            {"answer": {"type": "noul", "instructions": "a person?"}},
            {"ref-1": asset},
        )

        assert seen["header"] == "true"
        assert seen["body"]["assets"] == {"ref-1": asset}
        await client.close()

    @pytest.mark.asyncio
    async def test_no_images_header_without_assets(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["header"] = request.headers.get("TypeSafe-Danger-Zone-Images")
            seen["body"] = json.loads(request.content)
            return _reply({"type": "noul", "noul": 0.9})

        client = _client(handler)
        await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}}, {})

        assert seen["header"] is None
        assert "assets" not in seen["body"]
        await client.close()

    @pytest.mark.asyncio
    async def test_rejected_request_is_an_error(self):
        client = _client(lambda request: httpx.Response(401))

        with pytest.raises(ClassifierError, match="401"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_rejected_request_error_carries_jev_reason(self):
        reply = {"detail": {"error_type": "api_usage_error", "message": "Invalid image request."}}
        client = _client(lambda request: httpx.Response(400, json=reply))

        with pytest.raises(ClassifierError, match=r"HTTP 400: Invalid image request\.$"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_rejected_request_error_carries_a_plain_reason(self):
        client = _client(lambda request: httpx.Response(413, json={"detail": "Too large."}))

        with pytest.raises(ClassifierError, match=r"HTTP 413: Too large\.$"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_rejected_request_without_a_reason_reports_the_status(self):
        client = _client(lambda request: httpx.Response(422, json={"detail": [{"loc": ["x"]}]}))

        with pytest.raises(ClassifierError, match=r"HTTP 422$"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_a_reply_that_is_not_json_is_an_error(self):
        client = _client(lambda request: httpx.Response(200, text="<html>busy</html>"))

        with pytest.raises(ClassifierError, match="not valid JSON"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_a_reply_that_is_not_an_object_is_an_error(self):
        client = _client(lambda request: httpx.Response(200, json=["answers"]))

        with pytest.raises(ClassifierError, match="not a JSON object"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_a_reply_without_answers_is_an_error(self):
        client = _client(lambda request: httpx.Response(200, json={"model": "jev-1.16.0"}))

        with pytest.raises(ClassifierError, match="no answers"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_usage_that_is_not_an_object_is_ignored(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"answers": {"answer": {"type": "noul", "noul": 0.5}}, "usage": "none"}
            )

        client = _client(handler)
        await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})

        assert client.usage.input_tokens == 0
        await client.close()

    @pytest.mark.asyncio
    async def test_unreachable_is_an_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        client = _client(handler)

        with pytest.raises(ClassifierError, match="failed"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_a_broken_tls_connection_is_an_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise ssl.SSLError("bad record mac")

        client = _client(handler)

        with pytest.raises(ClassifierError, match="failed"):
            await client.ask("a", {"answer": {"type": "noul", "instructions": "?"}})
        await client.close()

    @pytest.mark.asyncio
    async def test_a_broken_tls_connection_at_connect_is_an_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise ssl.SSLError("bad record mac")

        client = _client(handler)

        with pytest.raises(ClassifierError, match="could not connect"):
            await client.connect()
        await client.close()

    def test_needs_an_api_key(self):
        with pytest.raises(ValueError):
            JevClient(api_key="")


class TestJevClassifier:
    @pytest.mark.asyncio
    async def test_yes_no(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["answer"]
            return _reply({"type": "noul", "noul": 0.95})

        classifier = JevClassifier(client=_client(handler))
        result = (
            await classifier.yes_no(
                "Please leave a message",
                {"answer": YesNoQuestion(instructions="is this a voicemail greeting?")},
            )
        )["answer"]

        assert result.probability == 0.95
        assert seen["question"] == {"type": "noul", "instructions": "is this a voicemail greeting?"}
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_yes_no_with_what_counts_as_each_answer(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["answer"]
            return _reply({"type": "noul", "noul": 0.2})

        classifier = JevClassifier(client=_client(handler))
        (
            await classifier.yes_no(
                "Hello?",
                {
                    "answer": YesNoQuestion(
                        instructions="is this a voicemail greeting?",
                        yes="a recorded greeting or carrier message",
                        no="a person talking",
                    )
                },
            )
        )["answer"]

        assert seen["question"] == {
            "type": "noul",
            "instructions": "is this a voicemail greeting?",
            "criteria": {
                "true": "a recorded greeting or carrier message",
                "false": "a person talking",
            },
        }
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_choice(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["answer"]
            return _reply(
                {
                    "type": "choice",
                    "choice": "short",
                    "probabilities": {"complete": 0.1, "short": 0.88},
                    "confidence": 0.8,
                }
            )

        classifier = JevClassifier(client=_client(handler))
        options = {
            "complete": "the turn is over",
            "short": "a brief pause",
            "long": "asked for time",
        }
        result = (
            await classifier.choice(
                "I think, um",
                {
                    "answer": ChoiceQuestion(
                        instructions="is the user's turn over?", options=options
                    )
                },
            )
        )["answer"]

        assert result.choice == "short"
        assert result.probabilities == {"complete": 0.1, "short": 0.88, "long": 0.0}
        assert result.confidence == 0.8
        assert seen["question"] == {
            "type": "choice",
            "instructions": "is the user's turn over?",
            "criteria": options,
        }
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_too_many_options_is_an_error_before_any_request(self):
        sent = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return _reply({"type": "choice", "choice": "o0", "confidence": 1.0})

        classifier = JevClassifier(client=_client(handler))
        options = {f"o{i}": None for i in range(JEV_MAX_CHOICE_OPTIONS + 1)}
        with pytest.raises(ClassifierError, match="at most 255 options"):
            await classifier.choice(
                "hmm", {"answer": ChoiceQuestion(instructions="?", options=options)}
            )
        assert sent == []
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_a_choice_outside_the_options_is_an_error(self):
        classifier = JevClassifier(
            client=_client(
                lambda request: _reply({"type": "choice", "choice": "maybe", "confidence": 0.8})
            )
        )
        question = ChoiceQuestion(instructions="?", options={"yes": None, "no": None})
        with pytest.raises(ClassifierError, match="not an option"):
            await classifier.choice("hmm", {"answer": question})
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_an_unusable_probability_is_an_error(self):
        classifier = JevClassifier(
            client=_client(
                lambda request: _reply(
                    {
                        "type": "choice",
                        "choice": "yes",
                        "probabilities": {"yes": "high", "no": 0.1},
                        "confidence": 0.8,
                    }
                )
            )
        )
        question = ChoiceQuestion(instructions="?", options={"yes": None, "no": None})
        with pytest.raises(ClassifierError, match="unusable probability"):
            await classifier.choice("hmm", {"answer": question})
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_score_keys_probabilities_by_level(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["answer"]
            return _reply(
                {
                    "type": "score",
                    "score": 1.05,
                    "legend": {"0": "calm", "1": "frustrated", "2": "angry"},
                    "probabilities": {"0": 0.0, "1": 0.95, "2": 0.05},
                    "confidence": 0.92,
                }
            )

        classifier = JevClassifier(client=_client(handler))
        levels = ["calm", "frustrated", "angry"]
        result = (
            await classifier.score(
                "This is the third time!",
                {"answer": ScoreQuestion(instructions="how upset is the user?", levels=levels)},
            )
        )["answer"]

        assert result.score == 1.05
        assert [(l.level, l.probability) for l in result.levels] == [
            ("calm", 0.0),
            ("frustrated", 0.95),
            ("angry", 0.05),
        ]
        assert result.probability("frustrated") == 0.95
        assert result.confidence == 0.92
        assert seen["question"] == {
            "type": "score",
            "instructions": "how upset is the user?",
            "criteria": levels,
        }
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_missing_answer_field_is_an_error(self):
        classifier = JevClassifier(client=_client(lambda request: _reply({"type": "noul"})))

        with pytest.raises(ClassifierError, match="noul"):
            (await classifier.yes_no("a", {"answer": YesNoQuestion(instructions="?")}))["answer"]
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_images_are_referenced_ahead_of_the_state(self):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _reply({"type": "noul", "noul": 0.99})

        classifier = JevClassifier(client=_client(handler))
        png = ClassifierImage(data=b"png bytes", content_type="image/png")
        jpeg = ClassifierImage(data=b"jpeg bytes", content_type="image/jpeg")
        question = {"answer": YesNoQuestion(instructions="is there a red circle?")}
        assert classifier.supports_images

        await classifier.yes_no("a camera frame", question, inputs=[png, jpeg])
        await classifier.yes_no("no frame", question)

        body = json.loads(requests[0].content)
        references = body["state"]["images"]
        assert body["state"] == {"images": references, "state": "a camera frame"}
        assert len(set(references)) == 2
        assert body["assets"] == {
            references[0]: {
                "type": "image",
                "format": "png",
                "data_base64": base64.b64encode(b"png bytes").decode(),
            },
            references[1]: {
                "type": "image",
                "format": "jpg",
                "data_base64": base64.b64encode(b"jpeg bytes").decode(),
            },
        }
        assert requests[0].headers["TypeSafe-Danger-Zone-Images"] == "true"
        body = json.loads(requests[1].content)
        assert body["state"] == "no frame"
        assert "assets" not in body
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_an_image_jev_cannot_read_is_an_error_before_any_request(self):
        sent = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return _reply({"type": "noul", "noul": 0.5})

        classifier = JevClassifier(client=_client(handler))
        webp = ClassifierImage(data=b"webp bytes", content_type="image/webp")

        with pytest.raises(ClassifierError, match="PNG or JPEG images, got image/webp"):
            await classifier.yes_no(
                "a frame", {"answer": YesNoQuestion(instructions="?")}, inputs=[webp]
            )
        assert sent == []
        await classifier.client.close()

    def test_needs_a_key_or_a_client(self):
        with pytest.raises(ValueError):
            JevClassifier()

    def test_a_client_of_its_own_takes_the_model_endpoint_and_timeout(self):
        with _http_clients() as built:
            classifier = JevClassifier(
                api_key="k", model="jev-x", base_url="https://jev.test", timeout=1.5
            )
        assert classifier.client.model == "jev-x"
        assert str(built[0].base_url) == "https://jev.test"
        assert built[0].timeout.read == 1.5

    @pytest.mark.asyncio
    async def test_cleanup_closes_only_an_owned_client(self):
        with _http_clients() as built:
            owned = JevClassifier(api_key="key")
        await owned.cleanup()
        assert built[0].is_closed

        with _http_clients() as built:
            shared = JevClient(api_key="key")
        classifier = JevClassifier(client=shared)
        await classifier.cleanup()
        assert not built[0].is_closed
        await shared.close()


@pytest.mark.skipif(not os.getenv("TYPESAFE_API_KEY"), reason="TYPESAFE_API_KEY not set")
class TestJevLive:
    @pytest.mark.asyncio
    async def test_three_questions(self):
        classifier = JevClassifier(api_key=os.environ["TYPESAFE_API_KEY"])
        try:
            greeting = "Hi, you've reached Sam. I can't take your call right now, leave a message."
            yes_no = (
                await classifier.yes_no(
                    greeting,
                    {"answer": YesNoQuestion(instructions="is this a voicemail greeting?")},
                )
            )["answer"]
            assert yes_no.probability > 0.5

            choice = (
                await classifier.choice(
                    "I'd like to book a table for, um",
                    {
                        "answer": ChoiceQuestion(
                            instructions="is the user's turn over?",
                            options={
                                "complete": "the user finished",
                                "short": "a brief pause",
                                "long": "asked for time",
                            },
                        )
                    },
                )
            )["answer"]
            assert choice.choice in ("complete", "short", "long")
            assert abs(sum(choice.probabilities.values()) - 1.0) < 0.05

            score = (
                await classifier.score(
                    "This is the third time I call and nobody helps me!",
                    {
                        "answer": ScoreQuestion(
                            instructions="how upset is the user?",
                            levels=["calm", "impatient", "frustrated", "asking for a person"],
                        )
                    },
                )
            )["answer"]
            assert 0 <= score.score <= 3
            assert classifier.client.usage.input_tokens > 0
        finally:
            await classifier.cleanup()

    @pytest.mark.asyncio
    async def test_a_question_about_an_image(self):
        classifier = JevClassifier(api_key=os.environ["TYPESAFE_API_KEY"])
        question = {"red": YesNoQuestion(instructions="Is there a red circle in the image?")}
        try:
            red = await classifier.yes_no("A camera frame.", question, inputs=[_circle("red")])
            blue = await classifier.yes_no("A camera frame.", question, inputs=[_circle("blue")])
            assert red["red"].is_yes
            assert not blue["red"].is_yes
        finally:
            await classifier.cleanup()


class TestJevClientConnection:
    @pytest.mark.asyncio
    async def test_keeps_idle_connections_open_between_questions(self):
        with _http_clients() as built:
            client = JevClient(api_key="key")
        assert built[0].arguments["limits"].keepalive_expiry == 240.0
        await client.close()

    @pytest.mark.asyncio
    async def test_setup_opens_the_connection(self):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((request.method, request.url.path))
            return httpx.Response(200, json={"models": []})

        classifier = JevClassifier(client=_client(handler))
        await classifier.setup(TaskManager())

        assert seen == [("GET", "/v1/models")]
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_a_failed_connect_at_setup_is_only_a_warning(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        classifier = JevClassifier(client=_client(handler))
        await classifier.setup(TaskManager())
        await classifier.client.close()


class TestJevClassifierStructuredQuestions:
    @pytest.mark.asyncio
    async def test_choice_with_structured_and_empty_descriptions(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["answer"]
            return _reply(
                {"type": "choice", "choice": "b", "probabilities": {"b": 1.0}, "confidence": 1.0}
            )

        classifier = JevClassifier(client=_client(handler))
        options = {"a": {"examples": ["hi", "hello"]}, "b": None}
        result = (
            await classifier.choice(
                "hey",
                {
                    "answer": ChoiceQuestion(
                        instructions={"question": "which?", "note": "casual"}, options=options
                    )
                },
            )
        )["answer"]

        assert result.choice == "b"
        assert seen["question"] == {
            "type": "choice",
            "instructions": {"question": "which?", "note": "casual"},
            "criteria": options,
        }
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_score_with_structured_levels_keys_probabilities_by_their_json(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return _reply(
                {
                    "type": "score",
                    "score": 1.0,
                    "probabilities": {"0": 0.1, "1": 0.9},
                    "confidence": 0.9,
                }
            )

        classifier = JevClassifier(client=_client(handler))
        levels = [{"level": "calm"}, {"level": "angry", "signs": ["shouting"]}]
        result = (
            await classifier.score(
                "This is the third time!",
                {"answer": ScoreQuestion(instructions="how upset?", levels=levels)},
            )
        )["answer"]

        assert [l.level for l in result.levels] == levels
        assert result.probability({"level": "calm"}) == 0.1
        assert result.probability({"signs": ["shouting"], "level": "angry"}) == 0.9
        with pytest.raises(KeyError):
            result.probability({"level": "elated"})
        await classifier.client.close()


class TestJevClassifierSeveralQuestions:
    @pytest.mark.asyncio
    async def test_ask_sends_every_question_in_one_request(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "model": "jev-1.16.0",
                    "answers": {
                        "greeting": {"type": "noul", "noul": 0.9},
                        "mood": {
                            "type": "score",
                            "score": 0.2,
                            "probabilities": {"0": 0.8, "1": 0.2},
                            "confidence": 0.8,
                        },
                    },
                    "usage": USAGE,
                },
            )

        classifier = JevClassifier(client=_client(handler))
        results = await classifier.ask(
            "Hello there!",
            {
                "greeting": YesNoQuestion(instructions="is this a greeting?"),
                "mood": ScoreQuestion(instructions="how upset?", levels=["calm", "upset"]),
            },
        )

        assert set(seen["body"]["questions"]) == {"greeting", "mood"}
        assert results["greeting"].probability == 0.9
        assert results["mood"].score == 0.2
        assert results["mood"].probability("calm") == 0.8
        assert results["mood"].probability("upset") == 0.2
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_typed_method_takes_several_questions_of_its_kind(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "a": {"type": "noul", "noul": 0.1},
                        "b": {"type": "noul", "noul": 0.7},
                    },
                    "usage": USAGE,
                },
            )

        classifier = JevClassifier(client=_client(handler))
        results = await classifier.yes_no(
            "hi", {"a": YesNoQuestion(instructions="a?"), "b": YesNoQuestion(instructions="b?")}
        )

        assert {name: r.probability for name, r in results.items()} == {"a": 0.1, "b": 0.7}
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_a_missing_answer_is_an_error(self):
        classifier = JevClassifier(
            client=_client(lambda request: _reply({"type": "noul", "noul": 0.5}))
        )
        with pytest.raises(ClassifierError, match="no answer for other"):
            await classifier.ask(
                "hi",
                {
                    "answer": YesNoQuestion(instructions="?"),
                    "other": YesNoQuestion(instructions="?"),
                },
            )
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_a_shared_client_connects_once(self):
        connects = []

        def handler(request: httpx.Request) -> httpx.Response:
            connects.append(request.url.path)
            return httpx.Response(200, json={"models": []})

        client = _client(handler)
        first, second = JevClassifier(client=client), JevClassifier(client=client)
        task_manager = TaskManager()
        await asyncio.gather(first.setup(task_manager), second.setup(task_manager))
        await first.setup(task_manager)

        assert connects == ["/v1/models"]
        await client.close()


class TestResults:
    def test_yes_when_yes_is_likelier(self):
        assert YesNoResult(probability=0.5).is_yes
        assert YesNoResult(probability=0.9).is_yes
        assert not YesNoResult(probability=0.49).is_yes


class TestMetrics:
    @pytest.mark.asyncio
    async def test_every_call_reports_its_time_and_tokens(self):
        client = _client(lambda request: _reply({"type": "noul", "noul": 0.9}))
        classifier = JevClassifier(client=client)
        await classifier.setup(TaskManager())
        reported = asyncio.Event()
        seen: list = []

        @classifier.event_handler("on_metrics")
        async def on_metrics(classifier, data):
            seen.extend(data)
            reported.set()

        await classifier.yes_no("hello", {"answer": YesNoQuestion(instructions="a greeting?")})
        await asyncio.wait_for(reported.wait(), 1)

        processing, usage = seen
        assert isinstance(processing, ProcessingMetricsData)
        assert processing.processor == classifier.name
        assert processing.model == classifier.model
        assert processing.value >= 0
        assert isinstance(usage, LLMUsageMetricsData)
        assert (usage.value.prompt_tokens, usage.value.completion_tokens) == (12, 3)
        assert usage.value.total_tokens == 15
        await classifier.cleanup()
        await client.close()

    @pytest.mark.asyncio
    async def test_a_named_classifier_reports_metrics_under_its_name(self):
        client = _client(lambda request: _reply({"type": "noul", "noul": 0.9}))
        classifier = JevClassifier(client=client, name="voicemail")
        reported = asyncio.Event()
        seen: list = []

        @classifier.event_handler("on_metrics")
        async def on_metrics(classifier, data):
            seen.extend(data)
            reported.set()

        await classifier.yes_no("hello", {"answer": YesNoQuestion(instructions="a greeting?")})
        await asyncio.wait_for(reported.wait(), 1)

        assert classifier.name == "voicemail"
        assert all(item.processor == "voicemail" for item in seen)
        await client.close()
