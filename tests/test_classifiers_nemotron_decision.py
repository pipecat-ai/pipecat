#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import io
import json
import os
import ssl
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from unittest.mock import patch

import httpx
import pytest
from PIL import Image

from pipecat.classifiers.base_classifier import (
    ChoiceQuestion,
    ClassifierAudio,
    ClassifierError,
    ClassifierImage,
    ScoreQuestion,
    YesNoQuestion,
)
from pipecat.classifiers.nvidia.nemotron_decision.classifier import (
    NEMOTRON_DECISION_MAX_OPTIONS,
    NEMOTRON_DECISION_MAX_QUESTIONS,
    NemotronDecisionClassifier,
)
from pipecat.classifiers.nvidia.nemotron_decision.client import (
    DEFAULT_MODEL,
    NemotronDecisionClient,
)
from pipecat.extensions.voicemail.voicemail_detector import VOICEMAIL_QUESTION, VoicemailDetector
from pipecat.frames.frames import (
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData, ProcessingMetricsData
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_stop.classifier_user_turn_stop_strategy import TURN_COMPLETION_QUESTION
from pipecat.utils.asyncio.task_manager import TaskManager

USAGE = {"input_tokens": 12, "output_tokens": 0}
NOUL = {"answer": {"type": "noul", "instructions": "?"}}


class FakeHttpx:
    """The ``httpx`` module, with every client it makes answered by a handler.

    Records the arguments and the client of each ``AsyncClient`` it makes.
    """

    def __init__(self, handler: Callable):
        self.transport = httpx.MockTransport(handler)
        self.made: list[tuple[dict, httpx.AsyncClient]] = []

    def __getattr__(self, name: str):
        return getattr(httpx, name)

    def AsyncClient(self, **kwargs) -> httpx.AsyncClient:
        """Make a real client that sends its requests to the handler."""
        client = httpx.AsyncClient(**kwargs, transport=self.transport)
        self.made.append((kwargs, client))
        return client


@contextmanager
def _served_by(handler: Callable) -> Iterator[FakeHttpx]:
    """Answer with ``handler`` the requests of the clients made inside the block."""
    fake = FakeHttpx(handler)
    with patch("pipecat.classifiers.nvidia.nemotron_decision.client.httpx", fake):
        yield fake


def _client(handler: Callable, **kwargs) -> NemotronDecisionClient:
    """A client whose requests ``handler`` answers instead of the server."""
    kwargs.setdefault("api_key", "key")
    with _served_by(handler):
        return NemotronDecisionClient(**kwargs)


def _reply(answers: dict, usage: dict | None = USAGE) -> httpx.Response:
    body: dict = {"model": DEFAULT_MODEL, "answers": answers}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _noul(probability: float) -> dict:
    return {
        "type": "noul",
        "noul": probability,
        "probabilities": {"yes": probability, "no": 1 - probability},
        "confidence": max(probability, 1 - probability),
    }


def _failure(status: int, message: str, param: str | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        json={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": None,
            }
        },
    )


def _models(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"object": "list", "data": [{"id": DEFAULT_MODEL}]})


class TestNemotronDecisionClient:
    @pytest.mark.asyncio
    async def test_sends_questions_to_the_systemone_endpoint_with_auth(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers["Authorization"]
            seen["body"] = json.loads(request.content)
            return _reply({"answer": _noul(0.9)})

        client = _client(handler)
        answers, usage = await client.ask(
            "hello", {"answer": {"type": "noul", "instructions": "a greeting?"}}
        )

        assert answers["answer"]["noul"] == 0.9
        assert (usage.input_tokens, usage.output_tokens) == (12, 0)
        assert seen["url"] == "https://integrate.api.nvidia.com/v1/systemone"
        assert seen["auth"] == "Bearer key"
        assert seen["body"] == {
            "model": "nvidia/nemotron-3.5-decision-8b",
            "state": "hello",
            "questions": {"answer": {"type": "noul", "instructions": "a greeting?"}},
        }
        await client.close()

    @pytest.mark.asyncio
    async def test_the_base_url_and_model_pick_where_questions_go(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["model"] = json.loads(request.content)["model"]
            return _reply({"answer": _noul(0.9)})

        client = _client(
            handler,
            base_url="https://api.deepinfra.com/v1",
            model="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
        )
        await client.ask("a", NOUL)

        assert seen == {
            "url": "https://api.deepinfra.com/v1/systemone",
            "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
        }
        await client.close()

    @pytest.mark.asyncio
    async def test_a_self_hosted_server_needs_no_api_key(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("Authorization")
            return _reply({"answer": _noul(0.4)})

        client = _client(handler, api_key=None, base_url="http://localhost:30000/v1")
        answers, _ = await client.ask("a", NOUL)

        assert answers["answer"]["noul"] == 0.4
        assert seen == {"url": "http://localhost:30000/v1/systemone", "auth": None}
        await client.close()

    @pytest.mark.parametrize(
        "base_url", ["https://integrate.api.nvidia.com/v1", "https://integrate.api.nvidia.com/v1/"]
    )
    def test_nvidias_api_catalog_needs_an_api_key(self, base_url):
        with pytest.raises(ValueError, match="API key"):
            NemotronDecisionClient(base_url=base_url)
        with pytest.raises(ValueError, match="API key"):
            NemotronDecisionClient(api_key="", base_url=base_url)

    @pytest.mark.asyncio
    async def test_answers_are_matched_to_questions_by_name(self):
        client = _client(lambda request: _reply({"b": _noul(0.2), "a": _noul(0.8)}))
        answers, _ = await client.ask(
            "x",
            {
                "a": {"type": "noul", "instructions": "a?"},
                "b": {"type": "noul", "instructions": "b?"},
            },
        )

        assert list(answers) == ["a", "b"]
        assert answers["a"]["noul"] == 0.8
        assert answers["b"]["noul"] == 0.2
        await client.close()

    @pytest.mark.asyncio
    async def test_counts_tokens_over_requests(self):
        client = _client(lambda request: _reply({"answer": _noul(0.5)}))
        await client.ask("a", NOUL)
        await client.ask("b", NOUL)

        assert client.usage.input_tokens == 24
        assert client.usage.output_tokens == 0
        await client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("usage", [None, "lots", {"input_tokens": "12"}])
    async def test_usage_that_is_missing_or_unusable_counts_as_zero(self, usage):
        client = _client(lambda request: _reply({"answer": _noul(0.5)}, usage=usage))
        _, request_usage = await client.ask("a", NOUL)

        assert (request_usage.input_tokens, request_usage.output_tokens) == (0, 0)
        await client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("busy", [429, 503])
    async def test_retries_when_busy(self, monkeypatch, busy):
        statuses = iter([busy, busy])
        waits = []

        async def no_sleep(seconds):
            waits.append(seconds)

        monkeypatch.setattr(
            "pipecat.classifiers.nvidia.nemotron_decision.client.asyncio.sleep", no_sleep
        )

        def handler(request: httpx.Request) -> httpx.Response:
            status = next(statuses, None)
            if status is not None:
                return _failure(status, "Rate limit reached")
            return _reply({"answer": _noul(0.7)})

        client = _client(handler)
        answers, _ = await client.ask("a", NOUL)

        assert answers["answer"]["noul"] == 0.7
        assert waits == [0.25, 0.5]
        await client.close()

    @pytest.mark.asyncio
    async def test_waits_as_long_as_retry_after_asks(self, monkeypatch):
        statuses = iter([429])
        waits = []

        async def no_sleep(seconds):
            waits.append(seconds)

        monkeypatch.setattr(
            "pipecat.classifiers.nvidia.nemotron_decision.client.asyncio.sleep", no_sleep
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if next(statuses, None):
                return httpx.Response(429, headers={"Retry-After": "1.5"})
            return _reply({"answer": _noul(0.7)})

        client = _client(handler)
        await client.ask("a", NOUL)

        assert waits == [1.5]
        await client.close()

    @pytest.mark.asyncio
    async def test_gives_up_when_retry_after_runs_past_the_timeout(self, monkeypatch):
        async def no_sleep(seconds):
            pass

        monkeypatch.setattr(
            "pipecat.classifiers.nvidia.nemotron_decision.client.asyncio.sleep", no_sleep
        )
        client = _client(
            lambda request: httpx.Response(429, headers={"Retry-After": "30"}), timeout=5
        )

        with pytest.raises(ClassifierError, match="busy .* after 1 attempts"):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    async def test_gives_up_after_max_retries_with_the_servers_reason(self, monkeypatch):
        async def no_sleep(seconds):
            pass

        monkeypatch.setattr(
            "pipecat.classifiers.nvidia.nemotron_decision.client.asyncio.sleep", no_sleep
        )
        client = _client(lambda request: _failure(429, "Rate limit reached"), max_retries=2)

        with pytest.raises(
            ClassifierError, match=r"busy \(HTTP 429: Rate limit reached\) after 3 attempts"
        ):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    async def test_a_rejected_request_carries_nvidias_reason(self):
        client = _client(
            lambda request: _failure(
                400, "Noul question must have criteria or instructions", "questions.q.noul"
            )
        )

        with pytest.raises(
            ClassifierError,
            match="rejected the request: HTTP 400: Noul question must have criteria or instructions",
        ):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body, reason",
        [
            ({"detail": "Too many options"}, "HTTP 422: Too many options"),
            ({"message": "Model is loading"}, "HTTP 422: Model is loading"),
            ({"error": "bad request"}, "HTTP 422: bad request"),
            ({"detail": [{"loc": ["body", "state"], "msg": "field required"}]}, "HTTP 422: [{"),
        ],
    )
    async def test_a_self_hosted_servers_reason_is_read_too(self, body, reason):
        client = _client(lambda request: httpx.Response(422, json=body))

        with pytest.raises(
            ClassifierError, match=f"rejected the request: {reason}".replace("[", r"\[")
        ):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    async def test_a_rejected_request_without_a_reason_has_only_the_status(self):
        client = _client(lambda request: httpx.Response(500, text="oops"))

        with pytest.raises(ClassifierError, match=r"rejected the request: HTTP 500$"):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    async def test_a_reply_that_is_not_json_is_an_error(self):
        client = _client(lambda request: httpx.Response(200, text="not json"))

        with pytest.raises(ClassifierError, match="not valid JSON"):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    async def test_a_reply_that_is_not_an_object_is_an_error(self):
        client = _client(lambda request: httpx.Response(200, json=[1, 2]))

        with pytest.raises(ClassifierError, match="not a JSON object"):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("answers", [None, [], "yes"])
    async def test_a_reply_without_answers_is_an_error(self, answers):
        client = _client(lambda request: httpx.Response(200, json={"answers": answers}))

        with pytest.raises(ClassifierError, match="no answers"):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    async def test_a_question_left_unanswered_is_an_error(self):
        client = _client(lambda request: _reply({"a": _noul(0.5), "c": "nope"}))

        with pytest.raises(ClassifierError, match="no answer for b, c"):
            await client.ask(
                "x",
                {
                    "a": {"type": "noul", "instructions": "a?"},
                    "b": {"type": "noul", "instructions": "b?"},
                    "c": {"type": "noul", "instructions": "c?"},
                },
            )
        await client.close()

    @pytest.mark.asyncio
    async def test_unreachable_is_an_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused")

        client = _client(handler)
        with pytest.raises(ClassifierError, match="request failed: ConnectError"):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    async def test_a_broken_tls_connection_is_an_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise ssl.SSLError("bad record mac")

        client = _client(handler)
        with pytest.raises(ClassifierError, match="request failed"):
            await client.ask("a", NOUL)
        await client.close()

    @pytest.mark.asyncio
    async def test_a_slow_server_is_an_error_within_the_timeout(self):
        async def handler(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(5)
            return _reply({"answer": _noul(0.5)})

        client = _client(handler, timeout=0.05)

        with pytest.raises(ClassifierError, match=r"did not answer within 0.05s"):
            await asyncio.wait_for(client.ask("a", NOUL), 1)
        await client.close()

    @pytest.mark.asyncio
    async def test_connect_lists_the_models(self):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((request.method, request.url.path, request.headers["Authorization"]))
            return _models(request)

        client = _client(handler)
        await client.connect()

        assert seen == [("GET", "/v1/models", "Bearer key")]
        await client.close()

    @pytest.mark.asyncio
    async def test_connect_sends_only_once(self):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            return _models(request)

        client = _client(handler)
        await asyncio.gather(client.connect(), client.connect())
        await client.connect()

        assert len(seen) == 1
        await client.close()

    @pytest.mark.asyncio
    async def test_a_refused_connect_carries_nvidias_reason(self):
        client = _client(lambda request: _failure(401, "Authentication failed"))

        with pytest.raises(
            ClassifierError, match="refused the connection: HTTP 401: Authentication failed"
        ):
            await client.connect()
        await client.close()

    @pytest.mark.asyncio
    async def test_a_broken_tls_connection_at_connect_is_an_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise ssl.SSLError("bad record mac")

        client = _client(handler)
        with pytest.raises(ClassifierError, match="could not connect"):
            await client.connect()
        await client.close()

    @pytest.mark.asyncio
    async def test_close_releases_the_connection_pool(self):
        with _served_by(_models) as http:
            client = NemotronDecisionClient(api_key="key")
        await client.connect()
        await client.close()

        [(_, made)] = http.made
        assert made.is_closed

    @pytest.mark.asyncio
    async def test_keeps_idle_connections_open_between_questions(self):
        with _served_by(_models) as http:
            client = NemotronDecisionClient(api_key="key", timeout=4)

        [(kwargs, _)] = http.made
        assert kwargs == {
            "base_url": "https://integrate.api.nvidia.com/v1",
            "headers": {"Authorization": "Bearer key"},
            "timeout": 4,
            "http2": True,
            "limits": httpx.Limits(keepalive_expiry=240.0),
        }
        await client.close()


class TestNemotronDecisionClassifier:
    @pytest.mark.asyncio
    async def test_yes_no(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["body"] = json.loads(request.content)
            return _reply({"voicemail": _noul(0.93)})

        classifier = NemotronDecisionClassifier(client=_client(handler))
        results = await classifier.yes_no(
            "Hi, you've reached Sam, leave a message after the tone.",
            {"voicemail": YesNoQuestion(instructions="Is this a voicemail greeting?")},
        )

        assert results["voicemail"].probability == 0.93
        assert results["voicemail"].is_yes
        assert seen["body"]["state"] == "Hi, you've reached Sam, leave a message after the tone."
        assert seen["body"]["questions"] == {
            "voicemail": {"type": "noul", "instructions": "Is this a voicemail greeting?"}
        }
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_yes_no_with_both_answers_described_sends_criteria(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["refund"]
            return _reply({"refund": _noul(0.2)})

        classifier = NemotronDecisionClassifier(client=_client(handler))
        result = await classifier.yes_no(
            "I'd like to change my address.",
            {
                "refund": YesNoQuestion(
                    instructions="Does the customer want money back?",
                    yes="asks for a refund or a credit",
                    no="anything else",
                )
            },
        )

        assert not result["refund"].is_yes
        assert seen["question"] == {
            "type": "noul",
            "instructions": "Does the customer want money back?",
            "criteria": {"true": "asks for a refund or a credit", "false": "anything else"},
        }
        await classifier.client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "yes, no, instructions",
        [
            ("asks for a person", None, "Escalate?\nYes means: asks for a person"),
            (None, "is happy with the bot", "Escalate?\nNo means: is happy with the bot"),
        ],
    )
    async def test_yes_no_with_one_answer_described_says_so_in_the_instructions(
        self, yes, no, instructions
    ):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["q"]
            return _reply({"q": _noul(0.6)})

        classifier = NemotronDecisionClassifier(client=_client(handler))
        await classifier.yes_no("x", {"q": YesNoQuestion(instructions="Escalate?", yes=yes, no=no)})

        assert seen["question"] == {"type": "noul", "instructions": instructions}
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_structured_state_instructions_and_criteria_are_sent_as_json(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["body"] = json.loads(request.content)
            return _reply({"q": _noul(0.5)})

        transcript = [
            {"role": "assistant", "content": "How can I help?"},
            {"role": "user", "content": "My card was declined."},
        ]
        classifier = NemotronDecisionClassifier(client=_client(handler))
        await classifier.yes_no(
            transcript,
            {
                "q": YesNoQuestion(
                    instructions={"question": "Is this about payments?", "about": "the user"},
                    yes=["card", "invoice"],
                    no={"other": True},
                )
            },
        )

        assert seen["body"]["state"] == json.dumps(transcript, indent=2)
        question = seen["body"]["questions"]["q"]
        assert json.loads(question["instructions"]) == {
            "question": "Is this about payments?",
            "about": "the user",
        }
        assert json.loads(question["criteria"]["true"]) == ["card", "invoice"]
        assert json.loads(question["criteria"]["false"]) == {"other": True}
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_non_ascii_text_in_structured_data_is_sent_as_written(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["body"] = json.loads(request.content)
            return _reply({"q": _noul(0.5)})

        classifier = NemotronDecisionClassifier(client=_client(handler))
        question = YesNoQuestion(instructions={"question": "क्या बुकिंग हो गई?"})
        await classifier.yes_no({"user": "六点的餐桌"}, {"q": question})

        assert "六点的餐桌" in seen["body"]["state"]
        assert "क्या बुकिंग हो गई?" in seen["body"]["questions"]["q"]["instructions"]
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_choice(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["department"]
            return _reply(
                {
                    "department": {
                        "type": "choice",
                        "choice": "billing",
                        "probabilities": {"billing": 0.91, "technical": 0.06, "other": 0.03},
                        "confidence": 0.91,
                    }
                }
            )

        classifier = NemotronDecisionClassifier(client=_client(handler))
        results = await classifier.choice(
            "I was charged twice for March.",
            {
                "department": ChoiceQuestion(
                    instructions="Which team should take this call?",
                    options={
                        "billing": "invoices, payments, refunds",
                        "technical": {"covers": ["bugs", "outages"]},
                        "other": None,
                    },
                )
            },
        )

        result = results["department"]
        assert result.choice == "billing"
        assert result.confidence == 0.91
        assert result.probabilities == {"billing": 0.91, "technical": 0.06, "other": 0.03}
        assert seen["question"] == {
            "type": "choice",
            "instructions": "Which team should take this call?",
            "criteria": {
                "billing": "invoices, payments, refunds",
                "technical": json.dumps({"covers": ["bugs", "outages"]}, indent=2),
                "other": "other",
            },
        }
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_options_left_out_of_the_probabilities_count_as_zero(self):
        classifier = NemotronDecisionClassifier(
            client=_client(
                lambda request: _reply(
                    {
                        "q": {
                            "type": "choice",
                            "choice": "a",
                            "probabilities": {"a": 1.0},
                            "confidence": 1.0,
                        }
                    }
                )
            )
        )
        results = await classifier.choice(
            "x", {"q": ChoiceQuestion(instructions="?", options={"a": None, "b": None})}
        )

        assert results["q"].probabilities == {"a": 1.0, "b": 0.0}
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_a_choice_outside_the_options_is_an_error(self):
        classifier = NemotronDecisionClassifier(
            client=_client(
                lambda request: _reply(
                    {
                        "q": {
                            "type": "choice",
                            "choice": "sales",
                            "probabilities": {},
                            "confidence": 1,
                        }
                    }
                )
            )
        )

        with pytest.raises(ClassifierError, match="chose 'sales' for 'q', which is not an option"):
            await classifier.choice(
                "x", {"q": ChoiceQuestion(instructions="?", options={"a": None, "b": None})}
            )
        await classifier.client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("probabilities", [{"a": "high", "b": 0.1}, {"a": None, "b": 0.1}])
    async def test_an_unusable_probability_is_an_error(self, probabilities):
        classifier = NemotronDecisionClassifier(
            client=_client(
                lambda request: _reply(
                    {
                        "q": {
                            "type": "choice",
                            "choice": "a",
                            "probabilities": probabilities,
                            "confidence": 0.9,
                        }
                    }
                )
            )
        )

        with pytest.raises(ClassifierError, match="unusable probability"):
            await classifier.choice(
                "x", {"q": ChoiceQuestion(instructions="?", options={"a": None, "b": None})}
            )
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_score_keys_probabilities_by_level_position(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["mood"]
            return _reply(
                {
                    "mood": {
                        "type": "score",
                        "score": 1.7,
                        "legend": {"0": "calm", "1": "frustrated", "2": "angry"},
                        "probabilities": {"0": 0.05, "1": 0.2, "2": 0.75},
                        "confidence": 0.75,
                    }
                }
            )

        classifier = NemotronDecisionClassifier(client=_client(handler))
        levels = ["calm", "frustrated", {"level": "angry", "signs": ["shouting"]}]
        results = await classifier.score(
            "If this isn't fixed today I'm cancelling!",
            {"mood": ScoreQuestion(instructions="How upset is the customer?", levels=levels)},
        )

        result = results["mood"]
        assert result.score == 1.7
        assert result.confidence == 0.75
        assert [level.level for level in result.levels] == levels
        assert [level.probability for level in result.levels] == [0.05, 0.2, 0.75]
        assert result.probability("calm") == 0.05
        assert result.probability({"level": "angry", "signs": ["shouting"]}) == 0.75
        assert seen["question"] == {
            "type": "score",
            "instructions": "How upset is the customer?",
            "criteria": [
                "calm",
                "frustrated",
                json.dumps({"level": "angry", "signs": ["shouting"]}, indent=2),
            ],
        }
        await classifier.client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "question, answer, field",
        [
            (YesNoQuestion(instructions="?"), {"type": "noul"}, "noul"),
            (YesNoQuestion(instructions="?"), {"type": "noul", "noul": "likely"}, "noul"),
            (
                ChoiceQuestion(instructions="?", options={"a": None}),
                {"type": "choice", "choice": "a", "probabilities": {"a": 1.0}},
                "confidence",
            ),
            (
                ScoreQuestion(instructions="?", levels=["low", "high"]),
                {"type": "score", "probabilities": {"0": 0.5, "1": 0.5}, "confidence": 0.5},
                "score",
            ),
        ],
    )
    async def test_a_missing_answer_field_is_an_error(self, question, answer, field):
        classifier = NemotronDecisionClassifier(
            client=_client(lambda request: _reply({"q": answer}))
        )

        with pytest.raises(ClassifierError, match=f"no usable '{field}'"):
            await classifier.ask("x", {"q": question})
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_ask_sends_every_question_in_one_request(self):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            return _reply(
                {
                    "voicemail": _noul(0.1),
                    "turn": {
                        "type": "choice",
                        "choice": "complete",
                        "probabilities": {"complete": 0.8, "incomplete": 0.2},
                        "confidence": 0.8,
                    },
                    "mood": {
                        "type": "score",
                        "score": 0.3,
                        "probabilities": {"0": 0.7, "1": 0.3},
                        "confidence": 0.7,
                    },
                }
            )

        classifier = NemotronDecisionClassifier(client=_client(handler))
        results = await classifier.ask(
            "Yes, that works for me.",
            {
                "voicemail": YesNoQuestion(instructions="voicemail?"),
                "turn": ChoiceQuestion(
                    instructions="turn over?", options={"complete": None, "incomplete": None}
                ),
                "mood": ScoreQuestion(instructions="upset?", levels=["calm", "upset"]),
            },
        )

        assert len(requests) == 1
        assert [q["type"] for q in requests[0]["questions"].values()] == [
            "noul",
            "choice",
            "score",
        ]
        assert not results["voicemail"].is_yes
        assert results["turn"].choice == "complete"
        assert results["mood"].score == 0.3
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_the_turn_completion_question_fits_the_wire_format(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["question"] = json.loads(request.content)["questions"]["turn"]
            options = list(TURN_COMPLETION_QUESTION.options)
            return _reply(
                {
                    "turn": {
                        "type": "choice",
                        "choice": options[0],
                        "probabilities": {option: 1 / len(options) for option in options},
                        "confidence": 0.5,
                    }
                }
            )

        classifier = NemotronDecisionClassifier(client=_client(handler))
        results = await classifier.choice(
            "I'd go to Japan because I", {"turn": TURN_COMPLETION_QUESTION}
        )

        assert seen["question"]["type"] == "choice"
        assert list(seen["question"]["criteria"]) == list(TURN_COMPLETION_QUESTION.options)
        assert all(isinstance(text, str) for text in seen["question"]["criteria"].values())
        assert results["turn"].choice in TURN_COMPLETION_QUESTION.options
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_a_typed_method_refuses_a_question_of_another_kind_in_the_reply(self):
        classifier = NemotronDecisionClassifier(
            client=_client(lambda request: _reply({"q": _noul(0.5)}))
        )

        with pytest.raises(ClassifierError, match="expected a ChoiceResult"):
            await classifier.choice("x", {"q": YesNoQuestion(instructions="?")})  # type: ignore[dict-item]
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_too_many_questions_is_an_error_before_any_request(self):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _reply({})

        classifier = NemotronDecisionClassifier(client=_client(handler))
        questions = {
            f"q{index}": YesNoQuestion(instructions="?")
            for index in range(NEMOTRON_DECISION_MAX_QUESTIONS + 1)
        }

        with pytest.raises(ClassifierError, match="at most 512 questions per request, got 513"):
            await classifier.yes_no("x", questions)
        assert requests == []
        await classifier.client.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "question",
        [
            ChoiceQuestion(
                instructions="?",
                options={str(index): None for index in range(NEMOTRON_DECISION_MAX_OPTIONS + 1)},
            ),
            ScoreQuestion(
                instructions="?",
                levels=[str(index) for index in range(NEMOTRON_DECISION_MAX_OPTIONS + 1)],
            ),
        ],
    )
    async def test_too_many_options_is_an_error_before_any_request(self, question):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _reply({})

        classifier = NemotronDecisionClassifier(client=_client(handler))

        with pytest.raises(ClassifierError, match="at most 256 options or levels, got 257 for 'q'"):
            await classifier.ask("x", {"q": question})
        assert requests == []
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_the_most_options_allowed_is_sent(self):
        options = {str(index): None for index in range(NEMOTRON_DECISION_MAX_OPTIONS)}

        def handler(request: httpx.Request) -> httpx.Response:
            return _reply(
                {
                    "q": {
                        "type": "choice",
                        "choice": "0",
                        "probabilities": {"0": 1.0},
                        "confidence": 1.0,
                    }
                }
            )

        classifier = NemotronDecisionClassifier(client=_client(handler))
        results = await classifier.choice(
            "x", {"q": ChoiceQuestion(instructions="?", options=options)}
        )

        assert len(results["q"].probabilities) == NEMOTRON_DECISION_MAX_OPTIONS
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_it_cannot_see_images_or_hear_audio(self):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _reply({})

        classifier = NemotronDecisionClassifier(client=_client(handler))
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), "red").save(buffer, format="PNG")
        question = {"q": YesNoQuestion(instructions="?")}

        assert not classifier.supports_images
        assert not classifier.supports_audio
        with pytest.raises(ClassifierError, match="cannot see images"):
            await classifier.yes_no("x", question, inputs=[ClassifierImage(data=buffer.getvalue())])
        with pytest.raises(ClassifierError, match="cannot hear audio"):
            await classifier.yes_no(
                "x", question, inputs=[ClassifierAudio(audio=b"\0" * 32000, sample_rate=16000)]
            )
        assert requests == []
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_a_rejected_request_is_a_classifier_error(self):
        classifier = NemotronDecisionClassifier(
            client=_client(lambda request: _failure(422, "Rejected by content screening"))
        )

        with pytest.raises(ClassifierError, match="HTTP 422: Rejected by content screening"):
            await classifier.yes_no("x", {"q": YesNoQuestion(instructions="?")})
        await classifier.client.close()

    def test_needs_an_api_key_for_nvidias_api_catalog(self):
        with pytest.raises(ValueError, match="API key"):
            NemotronDecisionClassifier()

    @pytest.mark.asyncio
    async def test_a_self_hosted_server_needs_no_api_key(self):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((str(request.url), request.headers.get("Authorization")))
            return _models(request)

        with _served_by(handler):
            classifier = NemotronDecisionClassifier(base_url="http://localhost:8000/v1")
        await classifier.client.connect()

        assert seen == [("http://localhost:8000/v1/models", None)]
        await classifier.cleanup()

    @pytest.mark.asyncio
    async def test_a_client_of_its_own_takes_the_model_base_url_and_timeout(self):
        seen = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append((str(request.url), json.loads(request.content)["model"]))
            await asyncio.sleep(5)
            return _reply({"answer": _noul(0.5)})

        with _served_by(handler) as http:
            classifier = NemotronDecisionClassifier(
                api_key="key",
                model="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
                base_url="https://api.deepinfra.com/v1",
                timeout=0.05,
            )

        assert classifier.model == "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
        [(kwargs, _)] = http.made
        assert kwargs["timeout"] == 0.05
        with pytest.raises(ClassifierError, match=r"did not answer within 0.05s"):
            await asyncio.wait_for(
                classifier.yes_no("x", {"answer": YesNoQuestion(instructions="?")}), 1
            )
        assert seen == [
            (
                "https://api.deepinfra.com/v1/systemone",
                "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
            )
        ]
        await classifier.cleanup()

    def test_the_default_model_is_nemotron_decision(self):
        assert NemotronDecisionClassifier(api_key="key").model == "nvidia/nemotron-3.5-decision-8b"

    @pytest.mark.asyncio
    async def test_cleanup_closes_only_an_owned_client(self):
        with _served_by(_models) as http:
            owned = NemotronDecisionClassifier(api_key="key")
            shared = NemotronDecisionClient(api_key="key")
        [(_, owned_http), (_, shared_http)] = http.made

        await owned.cleanup()
        assert owned_http.is_closed

        classifier = NemotronDecisionClassifier(client=shared)
        await classifier.cleanup()
        assert not shared_http.is_closed
        await shared.close()

    @pytest.mark.asyncio
    async def test_setup_opens_the_connection(self):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            return _models(request)

        classifier = NemotronDecisionClassifier(client=_client(handler))
        await classifier.setup(TaskManager())

        assert seen == ["/v1/models"]
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_a_failed_connect_at_setup_is_only_a_warning(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        classifier = NemotronDecisionClassifier(client=_client(handler))
        await classifier.setup(TaskManager())
        await classifier.client.close()

    @pytest.mark.asyncio
    async def test_a_shared_client_connects_once(self):
        connects = []

        def handler(request: httpx.Request) -> httpx.Response:
            connects.append(request.url.path)
            return _models(request)

        client = _client(handler)
        first = NemotronDecisionClassifier(client=client)
        second = NemotronDecisionClassifier(client=client)
        task_manager = TaskManager()
        await asyncio.gather(first.setup(task_manager), second.setup(task_manager))
        await first.setup(task_manager)

        assert len(connects) == 1
        await client.close()

    @pytest.mark.asyncio
    async def test_every_call_reports_its_time_and_tokens(self):
        client = _client(lambda request: _reply({"answer": _noul(0.9)}))
        classifier = NemotronDecisionClassifier(client=client, name="escalation")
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
        assert (processing.processor, processing.model) == ("escalation", DEFAULT_MODEL)
        assert isinstance(usage, LLMUsageMetricsData)
        assert (usage.value.prompt_tokens, usage.value.completion_tokens) == (12, 0)
        assert usage.value.total_tokens == 12
        await client.close()

    @pytest.mark.asyncio
    async def test_reads_a_reply_from_llama_server(self):
        """llama.cpp's llama-server, run locally, sends its own model name and a bare noul."""
        reply = {
            "model": "nemotron-decision",
            "answers": {
                "route": {
                    "type": "choice",
                    "choice": "billing",
                    "probabilities": {"billing": 0.9993, "technical": 0.0003, "sales": 0.0004},
                    "confidence": 0.9989,
                },
                "angry": {"type": "noul", "noul": 0.5402},
                "urgency": {
                    "type": "score",
                    "score": 0.1619,
                    "legend": {"0": "can wait", "1": "today", "2": "right now"},
                    "probabilities": {"0": 0.8617, "1": 0.1147, "2": 0.0236},
                    "confidence": 0.7572,
                },
            },
            "usage": {"input_tokens": 428, "output_tokens": 0},
        }
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("Authorization")
            return httpx.Response(200, json=reply)

        client = _client(handler, api_key=None, base_url="http://127.0.0.1:8080/v1")
        classifier = NemotronDecisionClassifier(client=client)
        results = await classifier.ask(
            "Customer: I was charged twice this month and I want a refund.",
            {
                "route": ChoiceQuestion(
                    instructions="Which team?",
                    options={"billing": None, "technical": None, "sales": None},
                ),
                "angry": YesNoQuestion(instructions="Is the customer angry?"),
                "urgency": ScoreQuestion(
                    instructions="How urgent?", levels=["can wait", "today", "right now"]
                ),
            },
        )

        assert seen == {"url": "http://127.0.0.1:8080/v1/systemone", "auth": None}
        assert results["route"].choice == "billing"
        assert results["angry"].probability == 0.5402
        assert results["urgency"].score == 0.1619
        assert [level.probability for level in results["urgency"].levels] == [
            0.8617,
            0.1147,
            0.0236,
        ]
        assert client.usage.input_tokens == 428
        await client.close()

    @pytest.mark.asyncio
    async def test_reads_llama_servers_reason_for_a_rejection(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": 400,
                        "message": 'questions.q: "type" must be one of: choice, score, noul',
                        "type": "invalid_request_error",
                    }
                },
            )

        client = _client(handler, api_key=None, base_url="http://127.0.0.1:8080/v1")
        classifier = NemotronDecisionClassifier(client=client)
        with pytest.raises(ClassifierError, match="must be one of: choice, score, noul"):
            await classifier.yes_no("a", {"q": YesNoQuestion(instructions="?")})
        await client.close()


# Long enough for the detector's silence timer and its voicemail handler to fire.
VERDICT_SETTLE = 1.0


def _said(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="", timestamp="")


def _voicemail_server(*replies: str | httpx.Response, asked: list) -> Callable:
    """A server answering the voicemail question with ``replies``, one per request.

    Each request's body is added to ``asked``. A reply is the option to choose,
    or a response to send as it is.
    """
    pending = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _models(request)
        asked.append(json.loads(request.content))
        reply = pending.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        probabilities = {option: float(option == reply) for option in VOICEMAIL_QUESTION.options}
        return _reply(
            {
                "voicemail": {
                    "type": "choice",
                    "choice": reply,
                    "probabilities": probabilities,
                    "confidence": 1.0,
                }
            }
        )

    return handler


def _voicemail_detector(
    handler: Callable,
) -> tuple[VoicemailDetector, NemotronDecisionClient, dict]:
    """A detector asking Nemotron through ``handler``, and the verdicts it fires."""
    client = _client(handler)
    detector = VoicemailDetector(
        classifier=NemotronDecisionClassifier(client=client),
        decision_timeout=0.2,
        voicemail_response_delay=0.1,
    )
    fired: dict[str, int] = {"voicemail": 0, "conversation": 0}

    @detector.event_handler("on_voicemail_detected")
    async def on_voicemail(processor):
        fired["voicemail"] += 1

    @detector.event_handler("on_conversation_detected")
    async def on_conversation(processor):
        fired["conversation"] += 1

    return detector, client, fired


class TestNemotronDecisionVoicemail:
    """``VoicemailDetector`` deciding with Nemotron, from what speech-to-text heard."""

    @pytest.mark.asyncio
    async def test_detects_a_voicemail_greeting_from_the_transcript(self):
        asked: list = []
        greeting = "Hi, you've reached Dana. Please leave a message after the beep."
        detector, client, fired = _voicemail_detector(_voicemail_server("voicemail", asked=asked))

        await run_test(
            detector,
            frames_to_send=[_said(greeting), SleepFrame(VERDICT_SETTLE)],
            start_timeout=5.0,
        )

        assert fired == {"voicemail": 1, "conversation": 0}
        assert asked == [
            {
                "model": DEFAULT_MODEL,
                "state": greeting,
                "questions": {
                    "voicemail": {
                        "type": "choice",
                        "instructions": VOICEMAIL_QUESTION.instructions,
                        "criteria": dict(VOICEMAIL_QUESTION.options),
                    }
                },
            }
        ]
        await client.close()

    @pytest.mark.asyncio
    async def test_detects_a_person(self):
        asked: list = []
        detector, client, fired = _voicemail_detector(
            _voicemail_server("conversation", asked=asked)
        )

        await run_test(
            detector,
            frames_to_send=[_said("Hello? Who's calling?"), SleepFrame(VERDICT_SETTLE)],
            start_timeout=5.0,
        )

        assert fired == {"voicemail": 0, "conversation": 1}
        await client.close()

    @pytest.mark.asyncio
    async def test_asks_again_as_the_greeting_goes_on(self):
        """'Hi, this is Sam' could be a person; the rest of the greeting decides."""
        asked: list = []
        detector, client, fired = _voicemail_detector(
            _voicemail_server("conversation", "voicemail", asked=asked)
        )

        await run_test(
            detector,
            frames_to_send=[
                UserStartedSpeakingFrame(),
                _said("Hi, this is Sam."),
                SleepFrame(0.2),
                _said("I'm not available right now. Leave a message."),
                UserStoppedSpeakingFrame(),
                SleepFrame(VERDICT_SETTLE),
            ],
            start_timeout=5.0,
        )

        assert [body["state"] for body in asked] == [
            "Hi, this is Sam.",
            "Hi, this is Sam. I'm not available right now. Leave a message.",
        ]
        assert fired == {"voicemail": 1, "conversation": 0}
        await client.close()

    @pytest.mark.asyncio
    async def test_a_rejected_request_lets_the_call_go_on(self):
        """With no answer, the detector assumes a person, so the bot still speaks."""
        asked: list = []
        detector, client, fired = _voicemail_detector(
            _voicemail_server(_failure(500, "internal error"), asked=asked)
        )

        await run_test(
            detector,
            frames_to_send=[_said("Hello?"), SleepFrame(VERDICT_SETTLE)],
            start_timeout=5.0,
        )

        assert len(asked) == 1
        assert fired == {"voicemail": 0, "conversation": 1}
        await client.close()


def _live_classifier() -> NemotronDecisionClassifier:
    """A classifier asking NVIDIA's API catalog, or the self-hosted server named in the env."""
    base_url = os.getenv("NEMOTRON_DECISION_BASE_URL")
    if base_url:
        return NemotronDecisionClassifier(
            api_key=os.getenv("NVIDIA_API_KEY"),
            base_url=base_url,
            model=os.getenv("NEMOTRON_DECISION_MODEL", DEFAULT_MODEL),
        )
    return NemotronDecisionClassifier(api_key=os.environ["NVIDIA_API_KEY"])


@pytest.mark.skipif(
    not (os.getenv("NVIDIA_API_KEY") or os.getenv("NEMOTRON_DECISION_BASE_URL")),
    reason="NVIDIA_API_KEY or NEMOTRON_DECISION_BASE_URL not set",
)
class TestNemotronDecisionLive:
    @pytest.mark.asyncio
    async def test_three_questions(self):
        classifier = _live_classifier()
        try:
            await classifier.client.connect()
            results = await classifier.ask(
                "Hi, you've reached Sam. I can't take your call right now, leave a message.",
                {
                    "voicemail": YesNoQuestion(instructions="Is this a voicemail greeting?"),
                    "turn": ChoiceQuestion(
                        instructions="Is the speaker's turn over?",
                        options={"complete": "finished", "short": "a brief pause"},
                    ),
                    "mood": ScoreQuestion(
                        instructions="How upset is the speaker?",
                        levels=["calm", "impatient", "angry"],
                    ),
                },
            )
            assert results["voicemail"].probability > 0.5
            assert results["turn"].choice in ("complete", "short")
            assert abs(sum(results["turn"].probabilities.values()) - 1.0) < 0.05
            assert 0 <= results["mood"].score <= 2
            assert results["mood"].probability("calm") > results["mood"].probability("angry")
            assert classifier.client.usage.input_tokens > 0
        finally:
            await classifier.cleanup()

    @pytest.mark.asyncio
    async def test_routes_a_support_call(self):
        classifier = _live_classifier()
        transcript = [
            {"role": "assistant", "content": "Thanks for calling Acme. How can I help?"},
            {"role": "user", "content": "I was charged twice for March. I want my money back."},
        ]
        try:
            results = await classifier.ask(
                transcript,
                {
                    "department": ChoiceQuestion(
                        instructions="Which team should take this call?",
                        options={
                            "billing": "invoices, payments, refunds",
                            "technical": "bugs, outages, errors",
                            "sales": "pricing, new contracts",
                        },
                    ),
                    "refund": YesNoQuestion(
                        instructions="Does the customer want money back?",
                        yes="asks for a refund, a credit, or a charge to be reversed",
                        no="anything else",
                    ),
                },
            )
            assert results["department"].choice == "billing"
            assert results["refund"].is_yes
        finally:
            await classifier.cleanup()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "heard, expected",
        [
            ("Hi, you've reached Dana. Please leave a message after the beep.", "voicemail"),
            ("The mailbox is full and cannot accept any messages at this time.", "voicemail"),
            ("The number you have dialed is not in service.", "voicemail"),
            ("Thank you for calling. Our office is currently closed.", "voicemail"),
            ("Hello?", "conversation"),
            ("Yeah, this is Dana, who's calling?", "conversation"),
            ("Bright Smile Dental, this is Karen, how can I help you?", "conversation"),
        ],
    )
    async def test_answers_the_voicemail_question(self, heard, expected):
        classifier = _live_classifier()
        try:
            results = await classifier.choice(heard, {"voicemail": VOICEMAIL_QUESTION})
            assert results["voicemail"].choice == expected
        finally:
            await classifier.cleanup()

    @pytest.mark.asyncio
    async def test_a_greeting_reads_as_voicemail_once_it_says_so(self):
        classifier = _live_classifier()
        heard = [
            "Hi, this is Sam.",
            "Hi, this is Sam. I'm not available right now.",
            "Hi, this is Sam. I'm not available right now. Leave a message and I'll call you back.",
        ]
        try:
            answers = [
                (await classifier.choice(text, {"voicemail": VOICEMAIL_QUESTION}))["voicemail"]
                for text in heard
            ]
            assert answers[0].choice == "conversation"
            assert answers[-1].choice == "voicemail"
            assert answers[0].probabilities["voicemail"] < answers[-1].probabilities["voicemail"]
        finally:
            await classifier.cleanup()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "heard, verdict",
        [
            ("Hi, you've reached Dana. Please leave a message after the beep.", "voicemail"),
            ("Hello? Who's this?", "conversation"),
        ],
    )
    async def test_voicemail_detector_decides(self, heard, verdict):
        detector = VoicemailDetector(
            classifier=_live_classifier(), decision_timeout=0.5, voicemail_response_delay=0.1
        )
        fired = []

        @detector.event_handler("on_voicemail_detected")
        async def on_voicemail(processor):
            fired.append("voicemail")

        @detector.event_handler("on_conversation_detected")
        async def on_conversation(processor):
            fired.append("conversation")

        await run_test(detector, frames_to_send=[_said(heard), SleepFrame(3.0)], start_timeout=10.0)

        assert fired == [verdict]


class TestNemotronDecisionJudge:
    """The eval suites' ``evals.judges.nemotron_classifier`` factory."""

    @staticmethod
    def _factory():
        judges = pytest.importorskip("evals.judges")
        return judges.nemotron_classifier

    @pytest.mark.asyncio
    async def test_asks_nvidias_api_catalog_with_the_key_from_the_env(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-key")
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((str(request.url), request.headers.get("Authorization")))
            return _models(request)

        with _served_by(handler):
            classifier = self._factory()({})
        await classifier.client.connect()

        assert classifier.model == DEFAULT_MODEL
        assert seen == [("https://integrate.api.nvidia.com/v1/models", "Bearer nvapi-key")]
        await classifier.cleanup()

    def test_needs_a_key_for_nvidias_api_catalog(self, monkeypatch):
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        with pytest.raises(ValueError, match="set NVIDIA_API_KEY"):
            self._factory()({})

    @pytest.mark.asyncio
    async def test_a_self_hosted_endpoint_needs_no_key(self, monkeypatch):
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((str(request.url), request.headers.get("Authorization")))
            return _models(request)

        with _served_by(handler):
            classifier = self._factory()(
                {"endpoint": "http://localhost:30000/v1/", "model": "nemotron-decision"}
            )
        await classifier.client.connect()

        assert classifier.model == "nemotron-decision"
        assert seen == [("http://localhost:30000/v1/models", None)]
        await classifier.cleanup()
