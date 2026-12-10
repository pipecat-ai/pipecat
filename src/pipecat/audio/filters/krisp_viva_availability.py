#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Optional Krisp noise reduction: use it when it's installed and configured.

This module imports without ``krisp_audio``, so a bot can ask whether Krisp is
usable, or build a :class:`~pipecat.audio.filters.krisp_viva_filter.KrispVivaFilter`
only when it is, and run without one otherwise.

Example::

    from pipecat.audio.filters.krisp_viva_availability import krisp_viva_filter_if_available

    params = TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        audio_in_filter=krisp_viva_filter_if_available(),
    )
"""

import importlib.util
import os
from typing import Any

from loguru import logger

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter


def _krisp_viva_filter_unavailable_reason(model_path: str | None = None) -> str | None:
    """Why a Krisp filter can't be built, or None when it can."""
    if importlib.util.find_spec("krisp_audio") is None:
        return "krisp_audio is not installed"
    path = (
        model_path
        or os.getenv("KRISP_VIVA_FILTER_MODEL_PATH")
        or os.getenv("KRISP_VIVA_MODEL_PATH")
    )
    if not path:
        return "KRISP_VIVA_FILTER_MODEL_PATH is not set"
    if not path.endswith(".kef") or not os.path.isfile(path):
        return f"no .kef model file at {path}"
    return None


def is_krisp_viva_filter_available(model_path: str | None = None) -> bool:
    """Whether a Krisp noise reduction filter can be built.

    True when ``krisp_audio`` is installed and a ``.kef`` model file exists at
    ``model_path``, or at the path in ``KRISP_VIVA_FILTER_MODEL_PATH`` when no
    path is given. The license is checked by the Krisp SDK when the filter
    starts, and a licensing error is logged then.

    Args:
        model_path: Path to the Krisp noise reduction model file. When None,
            the environment variable is used.

    Returns:
        Whether :func:`krisp_viva_filter_if_available` will return a filter.
    """
    return _krisp_viva_filter_unavailable_reason(model_path) is None


def krisp_viva_filter_if_available(**kwargs: Any) -> BaseAudioFilter | None:
    """Build a Krisp noise reduction filter, or return None when Krisp isn't usable.

    When Krisp isn't installed or has no model file, this logs the reason at
    info level and returns None, so the bot runs without noise reduction. A
    model or configuration Krisp rejects is logged as a warning and also
    returns None.

    Args:
        **kwargs: Arguments for
            :class:`~pipecat.audio.filters.krisp_viva_filter.KrispVivaFilter`.

    Returns:
        A ``KrispVivaFilter``, or None.
    """
    reason = _krisp_viva_filter_unavailable_reason(kwargs.get("model_path"))
    if reason:
        logger.info(f"Krisp noise reduction off: {reason}.")
        return None
    try:
        from pipecat.audio.filters.krisp_viva_filter import KrispVivaFilter

        return KrispVivaFilter(**kwargs)
    except Exception as e:
        logger.warning(f"Krisp noise reduction off: the filter could not be created: {e}")
        return None
