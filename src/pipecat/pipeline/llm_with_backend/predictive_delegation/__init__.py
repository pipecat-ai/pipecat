#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Predictive delegation, an optimization that can speed up responses that need the backend.

Pass a :class:`PredictiveDelegation` as
``LLMWithBackend(predictive_delegation=...)`` to turn it on. Normally, a
text frontend spends a whole inference deciding to call ``delegate`` before
the backend can start. Predictive delegation uses a fast yes/no classifier
to determine whether it needs to wait for that inference or can go ahead and
trigger an early backend delegation.

How it works: when a user's turn ends, the frontend runs in parallel (i.e.
in a race) with the classifier (see :mod:`pipecat.classifiers`) that decides
whether the turn needs the backend.

- If the classifier says "yes" before the frontend has produced output:

  - the frontend's inference is cancelled;
  - a ``delegate`` call to the backend is made right away, in its place.

- Otherwise, the frontend handles the turn as usual, having waited for
  nothing (note that it may still choose to ``delegate``).

The race is decided inside the frontend, by an LLM extension
(:class:`~pipecat.pipeline.llm_with_backend.predictive_delegation.llm_extension.PredictiveDelegationRaceLLMExtension`),
which sees the frontend's inference start and its first output.
"""

from pipecat.pipeline.llm_with_backend.predictive_delegation.predictive_delegation import (
    PredictiveDelegation,
)

__all__ = ["PredictiveDelegation"]
