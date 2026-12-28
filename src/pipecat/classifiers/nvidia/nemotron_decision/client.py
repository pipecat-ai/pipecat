#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""HTTP client for NVIDIA Nemotron Decision.

One :class:`NemotronDecisionClient` holds one HTTP/2 connection pool, adds the
auth header, retries when the server is busy, and counts the tokens every
request used. Several
:class:`~pipecat.classifiers.nvidia.nemotron_decision.classifier.NemotronDecisionClassifier`
instances can share one.

The client speaks the ``systemone`` format, which NVIDIA's API catalog serves
and which llama.cpp (``llama-server``), SGLang and vLLM serve for a model
you run yourself.
"""

import asyncio
import json
import time
from collections.abc import Mapping
from typing import Any

from loguru import logger
from pydantic import BaseModel

from pipecat.classifiers.base_classifier import ClassifierError
from pipecat.utils.network import exponential_backoff_time

try:
    import httpx
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Nemotron Decision, you need to `uv add "pipecat-ai[nvidia]"`.')
    raise ImportError(f"Missing module: {e}") from e

#: The server answers a request with this status when the caller is rate limited.
_TOO_MANY_REQUESTS = 429
#: The server answers a request with this status when it is temporarily overloaded.
_OVERLOADED = 503
#: How long an idle connection is kept open, in seconds. Questions come with
#: gaps between them, and a connection that has closed in the meantime costs a
#: new TLS handshake on the next one.
_KEEPALIVE_EXPIRY = 240.0

#: Where NVIDIA's API catalog serves the model.
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
#: The decision model to ask.
DEFAULT_MODEL = "nvidia/nemotron-3.5-decision-8b"
#: Seconds to wait for an answer, retries included, before giving up.
DEFAULT_TIMEOUT = 10.0


class NemotronDecisionUsage(BaseModel):
    """Tokens Nemotron Decision used: for one request, or over every request.

    :attr:`NemotronDecisionClient.usage` holds the total over every request.

    Parameters:
        input_tokens: Tokens read.
        output_tokens: Tokens generated. The model scores options rather than
            writing text, so this is usually 0.
    """

    input_tokens: int = 0
    output_tokens: int = 0


class NemotronDecisionClient:
    """HTTP client for the Nemotron Decision ``systemone`` endpoint.

    Holds one HTTP/2 connection pool, so many small requests share a
    connection and can be in flight at the same time. The connection is kept
    open between questions, so a gap between them does not cost a new TLS
    handshake. Retries with backoff when the server answers 429 or 503, waiting
    at least as long as its ``Retry-After`` asks, within one time bound for the
    whole request. Counts the tokens every request used in :attr:`usage`.
    Errors carry the reason the server gave.

    :meth:`connect` opens the connection ahead of the first question, and
    :meth:`close` releases it.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = 3,
    ):
        """Initialize the client.

        Args:
            api_key: NVIDIA API key. Required for NVIDIA's API catalog; a
                self-hosted server that checks no key needs none.
            base_url: Where the model is served: NVIDIA's API catalog by
                default, or a server you run yourself, such as llama.cpp's
                ``llama-server`` at ``http://localhost:8080/v1`` or SGLang at
                ``http://localhost:30000/v1``.
            model: The decision model to ask.
            timeout: Seconds to wait for an answer, retries included, before
                giving up.
            max_retries: How many times to retry a request the server refused
                because it was busy.
        """
        if not api_key and base_url.rstrip("/") == DEFAULT_BASE_URL:
            raise ValueError("NemotronDecisionClient needs an API key for NVIDIA's API catalog")
        self._model = model
        self._timeout = timeout
        self._max_retries = max_retries
        self._usage = NemotronDecisionUsage()
        self._connected = False
        self._connect_lock = asyncio.Lock()
        self._http = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=timeout,
            http2=True,
            limits=httpx.Limits(keepalive_expiry=_KEEPALIVE_EXPIRY),
        )

    @property
    def model(self) -> str:
        """The decision model the questions go to."""
        return self._model

    @property
    def usage(self) -> NemotronDecisionUsage:
        """Tokens used so far, over every request."""
        return self._usage

    async def connect(self):
        """Open the connection to the server.

        Lists the server's models, a cheap request that asks nothing. Connects
        once: a client shared by several classifiers is asked by each of them,
        and only the first call sends anything.

        Raises:
            ClassifierError: If the server could not be reached or refused the
                request.
        """
        async with self._connect_lock:
            if self._connected:
                return
            try:
                response = await self._http.get("/models")
            except (httpx.HTTPError, OSError) as e:
                # A broken TLS connection can come through as an ssl.SSLError.
                raise ClassifierError(f"could not connect to Nemotron Decision: {e!r}") from e
            if response.status_code != 200:
                raise ClassifierError(
                    f"Nemotron Decision refused the connection: {self._failure(response)}"
                )
            self._connected = True

    async def close(self):
        """Close the connection pool."""
        self._connected = False
        await self._http.aclose()

    async def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]]
    ) -> tuple[dict[str, dict[str, Any]], NemotronDecisionUsage]:
        """Send questions about one state and return the model's answers.

        Args:
            state: What the questions are about, as text.
            questions: The questions by name, each in the ``systemone`` format:
                a ``type`` of ``noul``, ``choice`` or ``score``,
                ``instructions``, and ``criteria``.

        Returns:
            The answers by the same names, in the ``systemone`` format, and the
            tokens the request used.

        Raises:
            ClassifierError: If the server rejected the request, kept refusing
                it because it was busy, could not be reached, did not answer
                in time, or left a question unanswered.
        """
        body = {"model": self._model, "state": state, "questions": dict(questions)}
        try:
            data = await asyncio.wait_for(self._post(body), self._timeout)
        except TimeoutError as e:
            raise ClassifierError(
                f"Nemotron Decision did not answer within {self._timeout:g}s"
            ) from e
        usage = data.get("usage")
        request_usage = (
            NemotronDecisionUsage(
                input_tokens=_count(usage.get("input_tokens")),
                output_tokens=_count(usage.get("output_tokens")),
            )
            if isinstance(usage, dict)
            else NemotronDecisionUsage()
        )
        self._usage.input_tokens += request_usage.input_tokens
        self._usage.output_tokens += request_usage.output_tokens
        answers = data.get("answers")
        if not isinstance(answers, dict):
            raise ClassifierError("Nemotron Decision reply has no answers")
        missing = [name for name in questions if not isinstance(answers.get(name), dict)]
        if missing:
            raise ClassifierError(f"Nemotron Decision reply has no answer for {', '.join(missing)}")
        return {name: answers[name] for name in questions}, request_usage

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        """Send the request, retrying while the server is busy, and return the reply."""
        deadline = time.monotonic() + self._timeout
        attempt = 0
        while True:
            attempt += 1
            try:
                response = await self._http.post("/systemone", json=body)
            except (httpx.HTTPError, OSError) as e:
                # Some httpx errors, such as a timeout, carry no message, and a
                # broken TLS connection can come through as an ssl.SSLError.
                raise ClassifierError(f"Nemotron Decision request failed: {e!r}") from e
            if response.status_code in (_TOO_MANY_REQUESTS, _OVERLOADED):
                wait = max(
                    exponential_backoff_time(attempt, min_wait=0.25, max_wait=2.0, multiplier=0.25),
                    _retry_after(response),
                )
                if attempt > self._max_retries or time.monotonic() + wait > deadline:
                    raise ClassifierError(
                        f"Nemotron Decision is busy ({self._failure(response)}) "
                        f"after {attempt} attempts"
                    )
                logger.debug(
                    f"Nemotron Decision answered {response.status_code}, retrying in {wait}s"
                )
                await asyncio.sleep(wait)
                continue
            if response.status_code != 200:
                raise ClassifierError(
                    f"Nemotron Decision rejected the request: {self._failure(response)}"
                )
            try:
                data = response.json()
            except ValueError as e:
                raise ClassifierError(f"Nemotron Decision reply is not valid JSON: {e}") from e
            if not isinstance(data, dict):
                raise ClassifierError("Nemotron Decision reply is not a JSON object")
            return data

    def _failure(self, response: httpx.Response) -> str:
        """A failed response's HTTP status and the reason the server gave.

        NVIDIA's API catalog writes the reason under ``error.message``; a
        self-hosted server may write it under ``message`` or ``detail``.
        """
        status = f"HTTP {response.status_code}"
        try:
            data = response.json()
        except ValueError:
            return status
        message = None
        if isinstance(data, dict):
            error = data.get("error")
            if isinstance(error, dict):
                message = error.get("message")
            elif isinstance(error, str):
                message = error
            message = message or data.get("message") or data.get("detail")
        if not message:
            return status
        # A validation failure can come back as structured data.
        reason = message if isinstance(message, str) else json.dumps(message)
        return f"{status}: {reason}"


def _retry_after(response: httpx.Response) -> float:
    """The seconds the server's ``Retry-After`` header asks to wait, or 0."""
    try:
        return max(float(response.headers.get("Retry-After", 0)), 0.0)
    except ValueError:
        return 0.0


def _count(value: Any) -> int:
    """A token count from the reply, or 0 if there is none."""
    return value if isinstance(value, int) else 0
