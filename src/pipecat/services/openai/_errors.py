#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Internal error classification for OpenAI service integrations."""

from openai import APIError, BadRequestError

from pipecat.utils.errors import ErrorCategory, extract_http_status_code


def classify_stream_error(code: str | None) -> ErrorCategory | None:
    """Classify a provider error reported inside a successful HTTP stream."""
    if code == "rate_limit_exceeded":
        return ErrorCategory.RATE_LIMIT
    if code == "server_error":
        return ErrorCategory.SERVER
    return None


def stream_error_code(exception: BaseException) -> str | None:
    """Return the code of an SDK error that has no HTTP status."""
    if isinstance(exception, APIError) and extract_http_status_code(exception) is None:
        return exception.code
    return None


def classify_openai_error(exception: BaseException) -> ErrorCategory | None:
    """Classify OpenAI SDK errors with a missing or misleading HTTP status.

    A content filter (Azure OpenAI's, or an OpenAI-compatible moderation
    proxy's) rejects a request with an HTTP 400 whose ``code`` is
    ``content_filter``, which is ``ErrorCategory.CONTENT_FILTERED`` rather than
    the permanent ``INVALID_REQUEST`` the status code maps to.

    Args:
        exception: The exception to classify.

    Returns:
        The category, or None to fall back to the status code.
    """
    if isinstance(exception, BadRequestError) and exception.code == "content_filter":
        return ErrorCategory.CONTENT_FILTERED
    return classify_stream_error(stream_error_code(exception))
