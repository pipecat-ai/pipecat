#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared pytest configuration for the Pipecat test suite."""

import dotenv
import pytest

from pipecat.utils import log_config
from pipecat.utils.deprecation import _warned_sites


def pytest_configure(config):
    """Keep a developer's ``.env`` out of the test session.

    Modules that call ``load_dotenv()`` at import scope would otherwise pull the
    repository's ``.env`` into ``os.environ`` while pytest collects the suite,
    before any test runs. Tests would then see whichever variables that
    developer happens to have set, and behave differently than they do in CI.

    Collection imports test modules after this hook, so a module binding the
    name with ``from dotenv import load_dotenv`` picks up the stub.
    """
    dotenv.load_dotenv = lambda *args, **kwargs: False


@pytest.fixture(autouse=True)
def reset_deprecated_read_warnings():
    """Let every test see a deprecated field read for the first time.

    ``warn_deprecated()`` warns once per call site for the life of the
    process. Tests that assert on those warnings reach them through shared
    source lines — a fixture processor's ``setup()``, say — so each test starts
    from an empty record.
    """
    _warned_sites.clear()


@pytest.fixture(autouse=True)
def reset_llm_context_log_mode(monkeypatch):
    """Let every test read ``PIPECAT_LOG_LLM_CONTEXT`` afresh.

    The mode is read from the environment once per process, so a test that
    sets the variable would otherwise get whichever mode an earlier test read.
    """
    monkeypatch.setattr(log_config, "_llm_context_log_mode", None)
