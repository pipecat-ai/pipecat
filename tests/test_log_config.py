#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how ``PIPECAT_LOG_LLM_CONTEXT`` is read, through the lines LLM services log."""

import io

import pytest
from loguru import logger

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService
from pipecat.utils.env import InvalidEnvVarValueError
from pipecat.utils.log_config import reset_llm_context_log_mode

LLM_CONTEXT_LOG_ENV_VAR = "PIPECAT_LOG_LLM_CONTEXT"

MESSAGES = [{"role": "user", "content": "What's the weather?"}]


class LoggingLLMService(LLMService):
    """Logs the line a service logs when it generates a response."""

    def generate_response(self):
        self._log_llm_response(LLMContext(messages=MESSAGES))


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    # The mode is read from the environment once per process, so each test
    # starts with the variable unset and the mode forgotten.
    monkeypatch.delenv(LLM_CONTEXT_LOG_ENV_VAR, raising=False)
    reset_llm_context_log_mode()
    yield
    reset_llm_context_log_mode()


def _logs_context() -> bool:
    """Whether a new service's response line includes the context."""
    sink = io.StringIO()
    handler_id = logger.add(sink, level="DEBUG", format="{message}")
    try:
        LoggingLLMService().generate_response()
    finally:
        logger.remove(handler_id)
    return str(MESSAGES) in sink.getvalue()


def test_defaults_to_full():
    assert _logs_context()


@pytest.mark.parametrize("raw", ["", "   "])
def test_empty_env_var_defaults_to_full(monkeypatch, raw):
    monkeypatch.setenv(LLM_CONTEXT_LOG_ENV_VAR, raw)
    assert _logs_context()


@pytest.mark.parametrize("raw, full", [(" Off ", False), ("FULL", True)])
def test_reads_env_var(monkeypatch, raw, full):
    monkeypatch.setenv(LLM_CONTEXT_LOG_ENV_VAR, raw)
    assert _logs_context() == full


def test_invalid_env_var_raises(monkeypatch):
    monkeypatch.setenv(LLM_CONTEXT_LOG_ENV_VAR, "verbose")
    with pytest.raises(InvalidEnvVarValueError) as exc_info:
        LoggingLLMService()
    assert exc_info.value.name == LLM_CONTEXT_LOG_ENV_VAR
    assert exc_info.value.value == "verbose"


def test_env_var_read_once(monkeypatch):
    monkeypatch.setenv(LLM_CONTEXT_LOG_ENV_VAR, "off")
    assert not _logs_context()
    monkeypatch.setenv(LLM_CONTEXT_LOG_ENV_VAR, "full")
    assert not _logs_context()
