#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Track the request a service switcher is answering, to retry it after a failover."""

from dataclasses import dataclass

from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.pipeline.service_switcher import ServiceSwitcherStrategy
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


@dataclass
class _ServiceSwitcherRequest:
    """A request the active service of a switcher is answering.

    Parameters:
        frame: The frame that asked for the work.
        direction: The direction the frame travelled.
        service: The service that was active when the frame arrived.
        answered: Whether the service has started answering it.
    """

    frame: Frame
    direction: FrameDirection
    service: FrameProcessor
    answered: bool = False


@dataclass
class _FailedRequestDoneFrame(Frame):
    """Queued behind a failed request on the service that failed it.

    A service handles frames in order, so when this frame comes out of it, the
    service is done with the request: it has pushed everything for it. The
    request can then be sent to the new active service.

    Parameters:
        request: The request that failed.
        target: The service the switcher failed over to.
    """

    request: _ServiceSwitcherRequest
    target: FrameProcessor


class _ServiceSwitcherRequestTracker:
    """Tracks the request a switcher's active service is answering, to retry it after a failover.

    The switcher decides what a request is, what answers it and how to send it
    again; the tracker keeps the request and decides when a retry is due.

    A retry goes through three steps:

    1. :meth:`find_failed_request` finds the request an error leaves
       unanswered.
    2. :meth:`wait_until_failed_service_finishes` queues a frame behind it on
       the failed service, once the switcher has failed over. There is no time
       limit: a service stuck on the request holds the frame until it gives
       up. The failed service is inactive, so an interruption doesn't reach
       it; it makes the request outdated instead, and the retry is dropped
       when the frame comes out.
    3. When that frame comes out of the failed service,
       :meth:`is_failed_service_finished` recognizes it and
       :meth:`request_to_retry` returns the request, unless an interruption or
       another switch since the failure has made it outdated. The switcher
       then sends it again, and passes the frame it sends to
       :meth:`remember_retry`, so :meth:`should_drop_retry` can drop it if it
       becomes outdated before the switcher processes it.
    """

    def __init__(self, strategy: ServiceSwitcherStrategy):
        """Initialize the tracker.

        Args:
            strategy: The switcher's strategy, which knows the active service.
        """
        self._strategy = strategy
        self._request: _ServiceSwitcherRequest | None = None
        # Only one retry is pending at a time: a new one replaces it.
        self._retry: tuple[int, _ServiceSwitcherRequest, FrameProcessor] | None = None

    @property
    def tracked_request(self) -> _ServiceSwitcherRequest | None:
        """The request the active service is answering, if any."""
        return self._request

    def track_request(self, frame: Frame, direction: FrameDirection):
        """Track a new request, for the service active now.

        Args:
            frame: The frame that asks for the work.
            direction: The direction the frame travels.
        """
        self._request = _ServiceSwitcherRequest(frame, direction, self._strategy.active_service)

    def forget_request(self):
        """Stop tracking the request, such as after an interruption."""
        self._request = None

    def mark_request_answered(self):
        """Record that the active service has started answering the request."""
        if self._request:
            self._request.answered = True

    def find_failed_request(self, frame: Frame) -> _ServiceSwitcherRequest | None:
        """The request an error leaves unanswered, if any.

        Args:
            frame: A frame pushed out of the switcher.

        Returns:
            The request, if the frame is a non-fatal error from the service
            answering it that leaves that service unable to do its job before
            it started answering; None otherwise.
        """
        request = self._request
        if (
            not isinstance(frame, ErrorFrame)
            or frame.fatal
            or request is None
            or request.answered
            or frame.processor is not request.service
            or request.service.is_usable
        ):
            return None
        return request

    async def wait_until_failed_service_finishes(self, request: _ServiceSwitcherRequest):
        """Queue a frame behind the failed request, if the switcher failed over.

        Args:
            request: The request that failed.
        """
        target = self._strategy.active_service
        if target is request.service:
            return
        await request.service.queue_frame(_FailedRequestDoneFrame(request=request, target=target))

    @staticmethod
    def is_failed_service_finished(frame: Frame) -> bool:
        """Whether a frame is the one queued behind a failed request.

        The switcher consumes it rather than pushing it on.

        Args:
            frame: A frame pushed out of the switcher.
        """
        return isinstance(frame, _FailedRequestDoneFrame)

    def request_to_retry(self, frame: Frame) -> _ServiceSwitcherRequest | None:
        """The request to send again, now that the failed service is done with it.

        Args:
            frame: A frame for which :meth:`is_failed_service_finished` is true.

        Returns:
            The request, or None if it has become outdated.
        """
        if not isinstance(frame, _FailedRequestDoneFrame):
            return None
        if self._is_outdated(frame.request, frame.target):
            return None
        return frame.request

    def remember_retry(self, frame: Frame, request: _ServiceSwitcherRequest):
        """Remember the frame that sends a request again, to check it on arrival.

        Args:
            frame: The frame the switcher is about to queue.
            request: The request it sends again.
        """
        self._retry = (frame.id, request, self._strategy.active_service)

    def should_drop_retry(self, frame: Frame) -> bool:
        """Whether a frame sends a request again that has become outdated since.

        Args:
            frame: A frame the switcher is processing.
        """
        if self._retry is None or self._retry[0] != frame.id:
            return False
        _, request, target = self._retry
        self._retry = None
        return self._is_outdated(request, target)

    def _is_outdated(self, request: _ServiceSwitcherRequest, target: FrameProcessor) -> bool:
        """Whether an interruption or another switch since the failure leaves a retry unwanted."""
        return self._request is not request or self._strategy.active_service is not target
