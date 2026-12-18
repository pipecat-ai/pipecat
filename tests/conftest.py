#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared pytest configuration for the Pipecat test suite."""

import sys

import dotenv
import pytest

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
def reset_auto_start_ollama():
    """Keep the eval CLI's Ollama auto-start out of other tests.

    ``_eval_callback`` sets ``pipecat.evals.services.AUTO_START_OLLAMA`` for
    the process, so a test invoking ``eval_app`` would leave every later test
    in the worker running the real Ollama preflight when it builds an Ollama
    service.
    """
    yield
    services = sys.modules.get("pipecat.evals.services")
    if services is not None:
        services.AUTO_START_OLLAMA = False


@pytest.fixture(autouse=True)
def reset_deprecated_read_warnings():
    """Let every test see a deprecated field read for the first time.

    ``warn_deprecated()`` warns once per call site for the life of the
    process. Tests that assert on those warnings reach them through shared
    source lines — a fixture processor's ``setup()``, say — so each test starts
    from an empty record.
    """
    _warned_sites.clear()
