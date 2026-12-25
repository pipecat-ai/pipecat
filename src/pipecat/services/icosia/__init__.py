#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""ICOSIA (ICO-1) real-time avatar video service for Pipecat."""

from pipecat.services.icosia.api import (
    DEFAULT_BASE_URL,
    IcosiaApi,
    IcosiaApiError,
    IcosiaLiveKitConfig,
    IcosiaSession,
    IcosiaSessionParams,
    IcosiaSessionReadyInfo,
)
from pipecat.services.icosia.client import ICOSIA_SAMPLE_RATE, IcosiaCallbacks, IcosiaClient
from pipecat.services.icosia.video import IcosiaVideoService, IcosiaVideoSettings

__all__ = [
    "DEFAULT_BASE_URL",
    "ICOSIA_SAMPLE_RATE",
    "IcosiaApi",
    "IcosiaApiError",
    "IcosiaCallbacks",
    "IcosiaClient",
    "IcosiaLiveKitConfig",
    "IcosiaSession",
    "IcosiaSessionParams",
    "IcosiaSessionReadyInfo",
    "IcosiaVideoService",
    "IcosiaVideoSettings",
]
