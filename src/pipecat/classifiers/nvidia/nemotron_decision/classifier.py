#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Classifier backed by NVIDIA Nemotron Decision.

:class:`NemotronDecisionClassifier` turns each question into a request and
each reply into a result, through a
:class:`~pipecat.classifiers.nvidia.nemotron_decision.client.NemotronDecisionClient`.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from loguru import logger

from pipecat.classifiers.base_classifier import (
    BaseClassifier,
    ChoiceQuestion,
    ChoiceResult,
    ClassifierError,
    ClassifierInput,
    ClassifierQuestion,
    ClassifierResult,
    ScoreLevel,
    ScoreQuestion,
    ScoreResult,
    YesNoQuestion,
    YesNoResult,
)
from pipecat.classifiers.nvidia.nemotron_decision.client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    NemotronDecisionClient,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.string import json_text

#: The most questions Nemotron Decision takes in one request.
NEMOTRON_DECISION_MAX_QUESTIONS = 512

#: The most options a choice question, or levels a score question, can have.
NEMOTRON_DECISION_MAX_OPTIONS = 256


class NemotronDecisionClassifier(BaseClassifier):
    """Answers questions by asking NVIDIA Nemotron Decision.

    Nemotron Decision is an open model that scores the options it is given in
    one forward pass instead of writing text, so it answers in tens of
    milliseconds: fast enough to decide something on every turn of a voice
    conversation. It reads text only.

    Structured state, instructions and descriptions are sent as JSON. Build
    one with an API key to ask NVIDIA's API catalog, with a ``base_url`` to ask
    a model you run yourself (llama.cpp's ``llama-server``, SGLang or vLLM), or
    pass a
    :class:`NemotronDecisionClient` to share one between several classifiers.
    A client the classifier created is closed in :meth:`cleanup`; a shared one
    is left to whoever made it.

    One request takes up to :data:`NEMOTRON_DECISION_MAX_QUESTIONS` questions,
    and a choice or score question up to :data:`NEMOTRON_DECISION_MAX_OPTIONS`
    options or levels.

    Example::

        classifier = NemotronDecisionClassifier(api_key=os.getenv("NVIDIA_API_KEY"))

        # A model you run yourself, here with llama.cpp's llama-server. No key needed.
        classifier = NemotronDecisionClassifier(base_url="http://localhost:8080/v1")
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        client: NemotronDecisionClient | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        **kwargs,
    ):
        """Initialize the classifier.

        Args:
            api_key: NVIDIA API key, when the classifier should have a client
                of its own that asks NVIDIA's API catalog.
            client: A client to share. Without one, the classifier makes its
                own from ``api_key``, ``model``, ``base_url`` and ``timeout``.
            model: The decision model a client of its own asks.
            base_url: Where a client of its own sends its questions: NVIDIA's
                API catalog by default, or a self-hosted server.
            timeout: Seconds a client of its own waits for an answer, retries
                included.
            **kwargs: Additional arguments passed to the parent class.

        Raises:
            ValueError: If there is no client, and no API key for NVIDIA's API
                catalog.
        """
        super().__init__(**kwargs)
        self._owns_client = client is None
        self._client = client or NemotronDecisionClient(
            api_key=api_key, model=model, base_url=base_url, timeout=timeout
        )

    @property
    def client(self) -> NemotronDecisionClient:
        """The client this classifier asks through."""
        return self._client

    async def setup(self, task_manager: BaseTaskManager):
        """Open the connection to the server ahead of the first question.

        A connection that cannot be opened now is only a warning: the first
        question opens it itself.

        Args:
            task_manager: The task manager of the owner.
        """
        await super().setup(task_manager)
        try:
            await self._client.connect()
        except ClassifierError as e:
            logger.warning(f"{self}: {e}")

    async def cleanup(self):
        """Close the client if this classifier created it."""
        await super().cleanup()
        if self._owns_client:
            await self._client.close()

    @property
    def model(self) -> str:
        """The decision model the questions go to."""
        return self._client.model

    async def _ask(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, ClassifierQuestion],
        inputs: Sequence[ClassifierInput] = (),
    ) -> tuple[dict[str, ClassifierResult], LLMTokenUsage]:
        """Answer the questions in one request."""
        self._check_limits(questions)
        answers, usage = await self._client.ask(
            self._text(state), {name: self._to_wire(q) for name, q in questions.items()}
        )
        results = {
            name: self._from_wire(name, question, answers[name])
            for name, question in questions.items()
        }
        return results, LLMTokenUsage(
            prompt_tokens=usage.input_tokens,
            completion_tokens=usage.output_tokens,
            total_tokens=usage.input_tokens + usage.output_tokens,
        )

    def _check_limits(self, questions: Mapping[str, ClassifierQuestion]):
        """Raise a ClassifierError if the request is more than the model takes in one."""
        if len(questions) > NEMOTRON_DECISION_MAX_QUESTIONS:
            raise ClassifierError(
                f"Nemotron Decision takes at most {NEMOTRON_DECISION_MAX_QUESTIONS} questions "
                f"per request, got {len(questions)}"
            )
        for name, question in questions.items():
            if isinstance(question, ChoiceQuestion):
                count = len(question.options)
            elif isinstance(question, ScoreQuestion):
                count = len(question.levels)
            else:
                continue
            if count > NEMOTRON_DECISION_MAX_OPTIONS:
                raise ClassifierError(
                    f"Nemotron Decision takes at most {NEMOTRON_DECISION_MAX_OPTIONS} "
                    f"options or levels, got {count} for {name!r}"
                )

    def _to_wire(self, question: ClassifierQuestion) -> dict[str, Any]:
        """A question in the ``systemone`` format."""
        instructions = self._text(question.instructions)
        if isinstance(question, YesNoQuestion):
            wire: dict[str, Any] = {"type": "noul", "instructions": instructions}
            if question.yes is not None and question.no is not None:
                wire["criteria"] = {
                    "true": self._text(question.yes),
                    "false": self._text(question.no),
                }
            elif question.yes is not None or question.no is not None:
                # The criteria describe both answers, so a description of one
                # goes in the instructions.
                lines = [instructions]
                if question.yes is not None:
                    lines.append(f"Yes means: {self._text(question.yes)}")
                if question.no is not None:
                    lines.append(f"No means: {self._text(question.no)}")
                wire["instructions"] = "\n".join(lines)
            return wire
        if isinstance(question, ChoiceQuestion):
            return {
                "type": "choice",
                "instructions": instructions,
                # Each option needs a description; one without says itself.
                "criteria": {
                    option: option if description is None else self._text(description)
                    for option, description in question.options.items()
                },
            }
        return {
            "type": "score",
            "instructions": instructions,
            "criteria": [self._text(level) for level in question.levels],
        }

    def _from_wire(
        self, name: str, question: ClassifierQuestion, answer: dict[str, Any]
    ) -> ClassifierResult:
        """A result built from the model's answer to the question."""
        if isinstance(question, YesNoQuestion):
            # ``noul`` is the probability of yes.
            return YesNoResult(probability=self._number(answer, "noul"))
        if isinstance(question, ChoiceQuestion):
            choice = str(answer.get("choice", ""))
            if choice not in question.options:
                raise ClassifierError(
                    f"Nemotron Decision chose {choice!r} for {name!r}, which is not an option"
                )
            return ChoiceResult(
                choice=choice,
                probabilities=self._probabilities(answer, list(question.options)),
                confidence=self._number(answer, "confidence"),
            )
        # Level probabilities are keyed by position: "0" for the lowest level.
        positions = [str(index) for index in range(len(question.levels))]
        probabilities = self._probabilities(answer, positions)
        return ScoreResult(
            score=self._number(answer, "score"),
            levels=[
                ScoreLevel(level=level, probability=probabilities[position])
                for level, position in zip(question.levels, positions)
            ],
            confidence=self._number(answer, "confidence"),
        )

    def _text(self, value: Any) -> str:
        """Text for the model: a string as is, structured data as JSON."""
        return value if isinstance(value, str) else json_text(value, indent=2)

    def _number(self, answer: dict[str, Any], key: str) -> float:
        """The number the model gave under ``key``, or a ClassifierError if it did not."""
        try:
            return float(answer[key])
        except (KeyError, TypeError, ValueError) as e:
            raise ClassifierError(f"Nemotron Decision reply has no usable '{key}'") from e

    def _probabilities(self, answer: dict[str, Any], keys: list[str]) -> dict[str, float]:
        """The probability the model gave for each key, 0 for the ones it left out."""
        given = answer.get("probabilities")
        given = given if isinstance(given, dict) else {}
        try:
            return {key: float(given.get(key, 0.0)) for key in keys}
        except (TypeError, ValueError) as e:
            raise ClassifierError(
                f"Nemotron Decision reply has an unusable probability: {e}"
            ) from e
