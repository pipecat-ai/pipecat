#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Base AI service implementation.

Provides the foundation for all AI services in the Pipecat framework, including
model management, settings handling, and frame processing lifecycle methods.
"""

from collections.abc import AsyncGenerator, Mapping
from dataclasses import fields
from typing import Any

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    ServiceMetadataFrame,
    ServiceSwitcherRequestMetadataFrame,
    StartFrame,
)
from pipecat.metrics.metrics import MetricsData
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.services.settings import ServiceSettings
from pipecat.utils.deprecation import warn_deprecated


class AIService(FrameProcessor):
    """Base class for all AI services.

    Provides common functionality for AI services including model management,
    settings handling, session properties, and frame processing lifecycle.
    Subclasses should implement specific AI functionality while leveraging
    this base infrastructure.
    """

    def __init__(self, settings: ServiceSettings | None = None, **kwargs):
        """Initialize the AI service.

        Args:
            settings: The runtime-updatable settings for the AI service.
            **kwargs: Additional arguments passed to the parent FrameProcessor.
                A ``Settings`` field or alias passed here is ignored with a
                warning; set it through ``settings`` instead.
        """
        self._warn_settings_passed_as_kwargs(settings, kwargs)
        super().__init__(**kwargs)
        self._settings: ServiceSettings = (
            settings
            # Here in case subclass doesn't implement more specific settings
            # (which hopefully should be rare)
            or ServiceSettings()
        )
        self._sync_model_name_to_metrics()
        self._session_properties: dict[str, Any] = {}
        self._tracing_enabled: bool = False
        self._tracing_context = None
        self._provider_session_id: str | None = None

    @property
    def settings(self) -> ServiceSettings:
        """The service's current settings, for reading.

        Change them with a
        :class:`~pipecat.frames.frames.ServiceUpdateSettingsFrame`, so the
        service applies the change and its metrics keep the model in sync.
        """
        return self._settings

    def _sync_model_name_to_metrics(self):
        """Sync the current AI model name (in `self._settings.model`) for usage in metrics.

        We don't store model name here because there's already a single source
        of truth for it in `self._settings.model`. This method is just for
        syncing the model name to the metrics data.
        """
        model = self._settings.model
        self.set_core_metrics_data(
            MetricsData(processor=self.name, model=model if isinstance(model, str) else "")
        )

    @staticmethod
    def _extract_request_id_from_headers(headers: Mapping[str, str] | None) -> str | None:
        """Extract a provider request ID from HTTP or WebSocket response headers.

        Args:
            headers: Response headers mapping (case-insensitive or plain dict).

        Returns:
            The first matching request ID header value, or None.
        """
        if not headers:
            return None
        header_names = ("x-request-id", "request-id", "dg-request-id", "x-amzn-requestid")
        for name in header_names:
            value = headers.get(name)
            if value:
                return value
        # Fallback for plain dicts with mixed-case keys
        lower_map = {str(k).lower(): v for k, v in headers.items()}
        for name in header_names:
            value = lower_map.get(name)
            if value:
                return value
        return None

    def _set_provider_session_id(self, session_id: str | None) -> None:
        """Record the provider's connection or session ID for tracing spans.

        Args:
            session_id: Provider session or connection ID, or None to clear.
        """
        self._provider_session_id = session_id or None

    def _record_provider_request_id(
        self,
        request_id: str | None,
        *,
        context_id: str | None = None,
        response_id: str | None = None,
    ) -> None:
        """Record a provider request or response ID on the active tracing span.

        Tracing decorators (``@traced_tts``, ``@traced_stt``, ``@traced_llm``,
        and ``@traced_realtime_llm``) wrap this method to attach provider IDs
        to OpenTelemetry spans.

        Args:
            request_id: Provider request ID from headers or response payloads.
            context_id: Optional TTS audio context ID for correlating async chunks.
            response_id: Optional provider response/completion ID (e.g. LLM).
        """
        pass

    def service_metadata_frame(self) -> ServiceMetadataFrame | None:
        """The metadata frame this service broadcasts at start, or None.

        Override to return a populated
        :class:`~pipecat.frames.frames.ServiceMetadataFrame` (or a subtype such as
        ``STTMetadataFrame``) describing this service for downstream processors, for
        example the ``user_turn_strategies`` an STT with server-side end-of-turn
        detection recommends. Return None to broadcast nothing.

        Returns:
            The metadata frame to broadcast, or None.
        """
        return None

    async def broadcast_service_metadata(self):
        """Broadcast this service's metadata frame, if any."""
        frame = self.service_metadata_frame()
        if frame:
            await self.broadcast_frame_instance(frame)

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._tracing_enabled = setup.enable_tracing
        self._tracing_context = setup.tracing_context

    async def start(self, frame: StartFrame):
        """Start the AI service.

        Called when the service should begin processing. Subclasses should
        override this method to perform service-specific initialization.

        Args:
            frame: The start frame containing initialization parameters.
        """
        self._settings.validate_complete()

    async def stop(self, frame: EndFrame):
        """Stop the AI service on a graceful end (``EndFrame``).

        Runs in frame order, after pending frames drain. Override for graceful
        shutdown behavior, such as flushing in-flight work before stopping.

        Args:
            frame: The end frame.
        """
        pass

    async def cancel(self, frame: CancelFrame):
        """Cancel the AI service immediately (``CancelFrame``).

        Runs at once, ahead of any queued frames, to abort active work fast (for
        example, stop producing audio now). Override only for that time-sensitive
        subset.

        Args:
            frame: The cancel frame.
        """
        pass

    async def _update_settings(self, delta: ServiceSettings) -> dict[str, Any]:
        """Apply a settings delta and return the changed fields.

        The delta is applied to ``_settings`` and a dict mapping each changed
        field name to its **pre-update** value is returned.  The ``model``
        field is handled specially: when it changes, ``set_model_name`` is
        called.

        Concrete services should override this method (calling ``super()``)
        to react to specific changed fields (e.g. reconnect on voice change).

        Args:
            delta: A delta-mode settings object.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        changed = self._settings.apply_update(delta)

        if "model" in changed:
            self._sync_model_name_to_metrics()

        if changed:
            logger.info(f"{self.name}: updated settings fields: {set(changed)}")
            # New settings may be the ones that make the service work, so give
            # it another chance rather than leaving it permanently written off.
            await self.set_usable(True)

        return changed

    def _warn_settings_passed_as_kwargs(
        self, settings: ServiceSettings | None, kwargs: dict[str, Any]
    ) -> None:
        """Warn about, and remove, ``Settings`` names passed as constructor kwargs.

        Nothing from ``AIService`` up to ``BaseObject`` takes an argument named
        like a ``Settings`` field or alias, so one that gets this far would be
        dropped without a word and the default used instead. A service that
        still accepts such a name as a deprecated ``__init__`` parameter
        consumes it before it gets here.

        Args:
            settings: The settings the subclass passed up, used for its
                ``Settings`` class when the service declares none.
            kwargs: The remaining constructor kwargs. Matching entries are
                removed.
        """
        settings_cls = getattr(type(self), "Settings", None) or type(settings or ServiceSettings())
        field_names = {f.name for f in fields(settings_cls)}
        aliases: dict[str, str] = settings_cls._aliases

        misplaced = sorted(name for name in kwargs if name in field_names or name in aliases)
        if not misplaced:
            return

        service = type(self).__name__
        canonical = ", ".join(f"{aliases.get(name, name)}=..." for name in misplaced)
        names = ", ".join(f"`{name}`" for name in misplaced)
        logger.warning(
            f"{service}: {names} passed to the constructor will be ignored. "
            f"Use `settings={service}.Settings({canonical})` instead."
        )
        for name in misplaced:
            kwargs.pop(name)

    def _warn_init_param_moved_to_settings(
        self,
        param_name: str,
        settings_field: str | None = None,
        stacklevel: int = 3,
        deprecated_since: str = "0.0.105",
    ):
        """Warn that an ``__init__`` param has moved to ``Settings``.

        Emits a ``DeprecationWarning`` directing users to the canonical
        ``settings=ServiceClass.Settings(field=...)`` API.

        Args:
            param_name: Name of the deprecated ``__init__`` parameter.
            settings_field: The corresponding field on the ``Settings``
                dataclass, if different from *param_name*.  When ``None``
                the message omits the field hint.
            stacklevel: Stack depth for the warning.  Default ``3`` targets
                the caller's caller (i.e. user code that instantiated the
                service).
            deprecated_since: The release that deprecated the parameter.
        """
        service = type(self).__name__
        field = f"{settings_field}=..." if settings_field else "..."
        warn_deprecated(
            f"`{service}({param_name}=...)` is deprecated since {deprecated_since} and will be "
            f"removed in 2.0.0. Use `settings={service}.Settings({field})` instead. If both "
            "are provided, `settings` takes precedence.",
            stacklevel=stacklevel,
        )

    def _warn_unhandled_updated_settings(self, unhandled):
        """Log a warning for settings changes that won't take effect at runtime.

        Convenience helper for ``_update_settings`` overrides.  Accepts any
        iterable of field names (a ``dict``, ``set``, ``dict_keys``, etc.).

        Args:
            unhandled: Field names that changed but are not applied.
        """
        if unhandled:
            fields = ", ".join(sorted(unhandled))
            logger.warning(f"{self.name}: runtime update of [{fields}] is not currently supported")

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame and broadcast service metadata once the service starts.

        Args:
            frame: The frame to push.
            direction: The direction to push the frame.
        """
        await super().push_frame(frame, direction)

        # Broadcast metadata after StartFrame goes downstream, so downstream sees
        # StartFrame first.
        if isinstance(frame, StartFrame):
            await self.broadcast_service_metadata()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and handle service lifecycle.

        Automatically handles StartFrame, EndFrame, and CancelFrame by calling
        the appropriate lifecycle methods.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            await self._start(frame)
        elif isinstance(frame, EndFrame):
            await self._stop(frame)
        elif isinstance(frame, CancelFrame):
            await self._cancel(frame)
        elif isinstance(frame, ServiceSwitcherRequestMetadataFrame):
            await self.broadcast_service_metadata()

    async def process_generator(self, generator: AsyncGenerator[Frame | None, None]):
        """Process frames from an async generator.

        Takes an async generator that yields frames and processes each one,
        handling error frames specially by pushing them as errors.

        Args:
            generator: An async generator that yields Frame objects or None.
        """
        async for f in generator:
            if f:
                if isinstance(f, ErrorFrame):
                    await self.push_error_frame(f)
                else:
                    await self.push_frame(f)

    async def _start(self, frame: StartFrame):
        try:
            await self.start(frame)
        except Exception as e:
            logger.error(f"{self}: exception processing {frame}: {e}")

    async def _stop(self, frame: EndFrame):
        try:
            await self.stop(frame)
        except Exception as e:
            logger.error(f"{self}: exception processing {frame}: {e}")

    async def _cancel(self, frame: CancelFrame):
        try:
            await self.cancel(frame)
        except Exception as e:
            logger.error(f"{self}: exception processing {frame}: {e}")
