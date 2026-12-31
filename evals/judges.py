#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The classifiers the eval suites judge with, named by ``judge.eval.factory:``.

A factory takes the ``judge.eval:`` block and returns the classifier that
decides the verdicts. The suites run from the repository root (``run.sh``
goes there), so a block names one as ``evals.judges.<name>``.
"""

import os

from pipecat.classifiers.base_classifier import BaseClassifier
from pipecat.classifiers.cloudflare.clef.classifier import ClefClassifier
from pipecat.classifiers.cloudflare.clef.client import DEFAULT_MODEL as CLEF_DEFAULT_MODEL
from pipecat.classifiers.google.decisions.classifier import GoogleDecisionsClassifier
from pipecat.classifiers.google.decisions.client import DEFAULT_MODEL as GOOGLE_DEFAULT_MODEL
from pipecat.classifiers.nvidia.nemotron_decision.classifier import NemotronDecisionClassifier
from pipecat.classifiers.nvidia.nemotron_decision.client import (
    DEFAULT_BASE_URL as NEMOTRON_DEFAULT_BASE_URL,
)
from pipecat.classifiers.nvidia.nemotron_decision.client import (
    DEFAULT_MODEL as NEMOTRON_DEFAULT_MODEL,
)
from pipecat.classifiers.openai.decisions.classifier import OpenAIDecisionsClassifier
from pipecat.classifiers.openai.decisions.client import (
    DEFAULT_BASE_URL as OPENAI_DEFAULT_BASE_URL,
)
from pipecat.classifiers.openai.decisions.client import (
    DEFAULT_MODEL as OPENAI_DEFAULT_MODEL,
)
from pipecat.classifiers.typesafe.jev.classifier import JevClassifier
from pipecat.classifiers.typesafe.jev.client import DEFAULT_BASE_URL, DEFAULT_MODEL
from pipecat.classifiers.zoom.decisions.classifier import ZoomDecisionsClassifier
from pipecat.classifiers.zoom.decisions.client import DEFAULT_MODEL as ZOOM_DEFAULT_MODEL

# Seconds to wait for a classifier to answer a question. Jev, Clef, Nemotron
# Decision, and OpenAI's, Google's and Zoom's Decisions APIs answer in a few
# hundred milliseconds, so a question still waiting this long is one to ask again.
TIMEOUT = 2.5


def typesafe_classifier(config: dict) -> BaseClassifier:
    """TypeSafe's Jev, a hosted classifier that answers in a few hundred milliseconds.

    Args:
        config: The ``judge.eval:`` block, with an optional ``model`` and
            ``endpoint``; the client's defaults otherwise. The API key comes
            from ``TYPESAFE_API_KEY``.

    Returns:
        The classifier.

    Raises:
        ValueError: If there is no ``TYPESAFE_API_KEY``.
    """
    api_key = os.environ.get("TYPESAFE_API_KEY")
    if not api_key:
        raise ValueError("Judging with Jev needs an API key: set TYPESAFE_API_KEY.")
    return JevClassifier(
        api_key=api_key,
        model=config.get("model") or DEFAULT_MODEL,
        base_url=str(config.get("endpoint") or DEFAULT_BASE_URL).rstrip("/"),
        timeout=TIMEOUT,
    )


def cloudflare_classifier(config: dict) -> BaseClassifier:
    """Cloudflare's Clef, a classifier on Workers AI that answers in a few hundred milliseconds.

    Args:
        config: The ``judge.eval:`` block, with an optional ``model``
            (``clef`` or ``clef-flash``). The account comes from
            ``CLOUDFLARE_ACCOUNT_ID`` and the API token from
            ``CLOUDFLARE_API_KEY``.

    Returns:
        The classifier.

    Raises:
        ValueError: If ``CLOUDFLARE_ACCOUNT_ID`` or ``CLOUDFLARE_API_KEY`` is
            not set.
    """
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    api_key = os.environ.get("CLOUDFLARE_API_KEY")
    if not account_id or not api_key:
        raise ValueError(
            "Judging with Clef needs an account and a token: "
            "set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_KEY."
        )
    return ClefClassifier(
        account_id=account_id,
        api_key=api_key,
        model=config.get("model") or CLEF_DEFAULT_MODEL,
        timeout=TIMEOUT,
    )


def openai_classifier(config: dict) -> BaseClassifier:
    """OpenAI's Decisions API, a classifier that answers in a few hundred milliseconds.

    Args:
        config: The ``judge.eval:`` block, with an optional ``model`` and
            ``endpoint``; the client's defaults otherwise. The API key comes
            from ``OPENAI_API_KEY``.

    Returns:
        The classifier.

    Raises:
        ValueError: If there is no ``OPENAI_API_KEY``.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Judging with OpenAI Decisions needs an API key: set OPENAI_API_KEY.")
    return OpenAIDecisionsClassifier(
        api_key=api_key,
        model=config.get("model") or OPENAI_DEFAULT_MODEL,
        base_url=str(config.get("endpoint") or OPENAI_DEFAULT_BASE_URL).rstrip("/"),
        timeout=TIMEOUT,
    )


def google_classifier(config: dict) -> BaseClassifier:
    """Google's Decisions API, a classifier that answers in a few hundred milliseconds.

    Args:
        config: The ``judge.eval:`` block, with an optional ``model``; the
            client's default otherwise. The API key comes from
            ``GOOGLE_API_KEY``.

    Returns:
        The classifier.

    Raises:
        ValueError: If there is no ``GOOGLE_API_KEY``.
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Judging with Google Decisions needs an API key: set GOOGLE_API_KEY.")
    return GoogleDecisionsClassifier(
        api_key=api_key,
        model=config.get("model") or GOOGLE_DEFAULT_MODEL,
        timeout=TIMEOUT,
    )


def zoom_classifier(config: dict) -> BaseClassifier:
    """Zoom's Decisions API, a classifier that answers in a few hundred milliseconds.

    Args:
        config: The ``judge.eval:`` block, with an optional ``model``
            (``zoom-decisions`` or ``zoom-decisions-pro``); the client's
            default otherwise. The API key comes from ``ZOOM_AI_API_KEY``.

    Returns:
        The classifier.

    Raises:
        ValueError: If there is no ``ZOOM_AI_API_KEY``.
    """
    api_key = os.environ.get("ZOOM_AI_API_KEY")
    if not api_key:
        raise ValueError("Judging with Zoom Decisions needs an API key: set ZOOM_AI_API_KEY.")
    return ZoomDecisionsClassifier(
        api_key=api_key,
        model=config.get("model") or ZOOM_DEFAULT_MODEL,
        timeout=TIMEOUT,
    )


def nemotron_classifier(config: dict) -> BaseClassifier:
    """NVIDIA Nemotron Decision, an open classifier that answers in tens of milliseconds.

    Args:
        config: The ``judge.eval:`` block, with an optional ``model`` and
            ``endpoint`` (a self-hosted server's base URL, such as
            ``http://localhost:8080/v1`` for llama.cpp's ``llama-server``);
            NVIDIA's API catalog and its model
            otherwise. The API key comes from ``NVIDIA_API_KEY``.

    Returns:
        The classifier.

    Raises:
        ValueError: If NVIDIA's API catalog is asked and there is no
            ``NVIDIA_API_KEY``.
    """
    base_url = str(config.get("endpoint") or NEMOTRON_DEFAULT_BASE_URL).rstrip("/")
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key and base_url == NEMOTRON_DEFAULT_BASE_URL:
        raise ValueError("Judging with Nemotron Decision needs an API key: set NVIDIA_API_KEY.")
    return NemotronDecisionClassifier(
        api_key=api_key,
        model=config.get("model") or NEMOTRON_DEFAULT_MODEL,
        base_url=base_url,
        timeout=TIMEOUT,
    )
