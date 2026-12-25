#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The User-Agent the Fish Audio services send."""

from pipecat import version as pipecat_version

USER_AGENT = f"pipecat/{pipecat_version()}"
