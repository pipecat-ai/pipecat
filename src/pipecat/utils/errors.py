#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Error classification shared by services.

Provides a provider-agnostic vocabulary for *why* an operation failed, so that
callers can tell a transient failure (worth retrying) from a permanent one
(retrying will never help).
"""

import socket
from enum import Enum

from websockets.exceptions import ConnectionClosed
from websockets.frames import CloseCode

__all__ = [
    "ErrorCategory",
    "classify_http_exception",
    "classify_http_status_code",
    "extract_http_status_code",
]


class ErrorCategory(Enum):
    """Why an operation failed, independent of the provider that failed it.

    Parameters:
        UNKNOWN: The cause could not be determined.
        AUTHENTICATION: Credentials are missing or invalid.
        AUTHORIZATION: Credentials are valid but lack access to the resource.
        INVALID_REQUEST: The request itself is malformed or names something that
            doesn't exist, such as an unknown model or voice.
        RATE_LIMIT: Too many requests were sent in too short a window.
        QUOTA: The account's credit or usage allowance is exhausted.
        CONNECTIVITY: The service could not be reached.
        SERVER: The provider reported an internal failure.
        APPLICATION: The application failed, not the provider. Reported by a
            service on behalf of code it invoked — a tool handler, say — or for
            application-supplied content a provider rejected once the service
            has repaired its context (e.g. removed the rejected file message).
            Either way the failure says nothing about the service's own health.
        CONTENT_FILTERED: The provider's content policy rejected the request's
            content. The failure is about that content, not the service's
            health, but no response is coming for the request.
    """

    UNKNOWN = "unknown"
    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    INVALID_REQUEST = "invalid_request"
    RATE_LIMIT = "rate_limit"
    QUOTA = "quota"
    CONNECTIVITY = "connectivity"
    SERVER = "server"
    APPLICATION = "application"
    CONTENT_FILTERED = "content_filtered"

    @property
    def is_permanent(self) -> bool:
        """Whether the failure will keep recurring until something changes.

        A permanent failure gives the same result every time it is retried:
        the credentials stay rejected, the request stays malformed. Only new
        credentials or settings can clear it, so retrying is pointless.
        """
        return self in _PERMANENT_CATEGORIES


_PERMANENT_CATEGORIES = frozenset(
    {
        ErrorCategory.AUTHENTICATION,
        ErrorCategory.AUTHORIZATION,
        ErrorCategory.INVALID_REQUEST,
    }
)

_HTTP_STATUS_CODE_CATEGORIES = {
    400: ErrorCategory.INVALID_REQUEST,
    401: ErrorCategory.AUTHENTICATION,
    402: ErrorCategory.QUOTA,
    403: ErrorCategory.AUTHORIZATION,
    404: ErrorCategory.INVALID_REQUEST,
    422: ErrorCategory.INVALID_REQUEST,
    429: ErrorCategory.RATE_LIMIT,
}

_CONNECTIVITY_EXCEPTIONS = (ConnectionError, TimeoutError, socket.gaierror)

# Other close codes stay unclassified: policy and protocol codes mean
# different things per provider, and 4000-4999 are each provider's own.
_WEBSOCKET_CLOSE_CODE_CATEGORIES = {
    CloseCode.GOING_AWAY: ErrorCategory.CONNECTIVITY,
    CloseCode.ABNORMAL_CLOSURE: ErrorCategory.CONNECTIVITY,
    CloseCode.INTERNAL_ERROR: ErrorCategory.SERVER,
    CloseCode.SERVICE_RESTART: ErrorCategory.SERVER,
    CloseCode.TRY_AGAIN_LATER: ErrorCategory.SERVER,
    CloseCode.BAD_GATEWAY: ErrorCategory.SERVER,
}


def classify_http_status_code(status_code: int) -> ErrorCategory:
    """Classify an HTTP status code.

    Args:
        status_code: The HTTP status code reported by the provider.

    Returns:
        The matching category, or `ErrorCategory.UNKNOWN` if the code carries
        no provider-independent meaning.
    """
    category = _HTTP_STATUS_CODE_CATEGORIES.get(status_code)
    if category:
        return category
    if 500 <= status_code < 600:
        return ErrorCategory.SERVER
    return ErrorCategory.UNKNOWN


def extract_http_status_code(exception: BaseException) -> int | None:
    """Extract an HTTP status code from an exception, if it carries one.

    Recognizes the attribute shapes used by the HTTP and websocket libraries
    services build on: a ``response`` holding ``status_code`` (httpx,
    ``websockets.exceptions.InvalidStatus``) or ``status`` (aiohttp), and those
    same attributes directly on the exception (provider SDKs).

    Args:
        exception: The exception to inspect.

    Returns:
        The status code, or None if the exception doesn't carry one.
    """
    response = getattr(exception, "response", None)
    candidates = (
        getattr(response, "status_code", None),
        getattr(response, "status", None),
        getattr(exception, "status_code", None),
        getattr(exception, "status", None),
    )
    for candidate in candidates:
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return candidate
    return None


def classify_http_exception(exception: BaseException) -> ErrorCategory:
    """Classify an exception by the HTTP status code it carries.

    A closed websocket is classified by its close code: a dropped connection
    or a peer going away is connectivity, a server failure or restart is
    server, and any other code is unknown.

    Args:
        exception: The exception to classify.

    Returns:
        The matching category, or `ErrorCategory.UNKNOWN` when the exception is
        not recognized. Providers that raise SDK-specific exceptions carrying no
        status code need their own classification.
    """
    status_code = extract_http_status_code(exception)
    if status_code is not None:
        return classify_http_status_code(status_code)
    if isinstance(exception, _CONNECTIVITY_EXCEPTIONS):
        return ErrorCategory.CONNECTIVITY
    if isinstance(exception, ConnectionClosed):
        return _classify_websocket_close(exception)
    return ErrorCategory.UNKNOWN


def _classify_websocket_close(exception: ConnectionClosed) -> ErrorCategory:
    """Classify a closed websocket by the close frame the peer sent.

    No close frame from the peer means the connection dropped.
    """
    if exception.rcvd is None:
        return ErrorCategory.CONNECTIVITY
    return _WEBSOCKET_CLOSE_CODE_CATEGORIES.get(exception.rcvd.code, ErrorCategory.UNKNOWN)
