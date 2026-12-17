"""Semantic Kernel instrumentation plugin for Respan."""

from __future__ import annotations

import importlib
import logging
import os
import threading
from typing import Any

from opentelemetry import trace
from respan_tracing.core.tracer import RespanTracer

from respan_instrumentation_semantic_kernel._constants import (
    SEMANTIC_KERNEL_ENABLE_OTEL_DIAGNOSTICS_ENV,
    SEMANTIC_KERNEL_ENABLE_OTEL_DIAGNOSTICS_SENSITIVE_ENV,
    SEMANTIC_KERNEL_INSTRUMENTATION_NAME,
    SEMANTIC_KERNEL_MODEL_DIAGNOSTICS_LOGGER,
    SEMANTIC_KERNEL_MODEL_DIAGNOSTICS_MODULES,
    SEMANTIC_KERNEL_ROOT_MODULE,
)
from respan_instrumentation_semantic_kernel._native import (
    install_native_hooks,
    restore_native_hooks,
)
from respan_instrumentation_semantic_kernel._processor import (
    SemanticKernelLogRecordHandler,
    SemanticKernelSpanProcessor,
    insert_span_processor_before_export,
    remove_span_processor,
)

logger = logging.getLogger(__name__)

_UNSET = object()
_RUNTIME_LOCK = threading.RLock()
_ENV_LOCK = threading.RLock()
_RUNTIME_COUNT = 0
_RUNTIME_CONFIG: bool | None = None
_RUNTIME_OWNER: SemanticKernelInstrumentor | None = None


class SemanticKernelInstrumentor:
    """Respan instrumentor for Microsoft Semantic Kernel Python."""

    name = SEMANTIC_KERNEL_INSTRUMENTATION_NAME

    def __init__(self, *, capture_content: bool = True) -> None:
        self._capture_content = capture_content
        self._processor: SemanticKernelSpanProcessor | None = None
        self._log_handler: SemanticKernelLogRecordHandler | None = None
        self._is_instrumented = False
        self._previous_env: dict[str, str | object] = {}
        self._previous_settings: list[tuple[Any, str, Any, Any]] = []
        self._assigned_env: dict[str, str] = {}
        self._diagnostics_logger: logging.Logger | None = None
        self._previous_logger_level: int | None = None
        self._native_patches = []
        self._provider = None

    @staticmethod
    def _is_respan_tracing_enabled() -> bool:
        tracer = getattr(RespanTracer, "_instance", None)
        if tracer is None:
            return True
        return bool(getattr(tracer, "is_enabled", True))

    def activate(self) -> None:
        """Activate Semantic Kernel diagnostics and Respan span normalization."""
        global _RUNTIME_CONFIG, _RUNTIME_COUNT, _RUNTIME_OWNER

        if self._is_instrumented:
            return

        if not self._is_respan_tracing_enabled():
            logger.info(
                "Semantic Kernel instrumentation skipped because Respan tracing is disabled"
            )
            return

        try:
            importlib.import_module(SEMANTIC_KERNEL_ROOT_MODULE)
        except ImportError as exc:
            logger.warning(
                "Failed to activate Semantic Kernel instrumentation - missing dependency: %s",
                exc,
            )
            return

        with _RUNTIME_LOCK:
            if self._is_instrumented:
                return
            if _RUNTIME_COUNT:
                if (
                    _RUNTIME_OWNER is not None
                    and trace.get_tracer_provider() is not _RUNTIME_OWNER._provider
                ):
                    raise RuntimeError(
                        "Semantic Kernel instrumentation is active on another tracer provider"
                    )
                if _RUNTIME_CONFIG != self._capture_content:
                    raise ValueError(
                        "Semantic Kernel instrumentation is already active with "
                        "a different capture_content setting"
                    )
                _RUNTIME_COUNT += 1
                self._is_instrumented = True
                return

            tracer_provider = trace.get_tracer_provider()
            try:
                self._enable_semantic_kernel_diagnostics()
                self._native_patches = install_native_hooks(self._capture_content)
                self._provider = tracer_provider
                self._processor = SemanticKernelSpanProcessor(
                    capture_content=self._capture_content
                )
                insert_span_processor_before_export(tracer_provider, self._processor)
                if self._capture_content:
                    self._install_log_handler()
                self._is_instrumented = True
                _RUNTIME_CONFIG = self._capture_content
                _RUNTIME_COUNT = 1
                _RUNTIME_OWNER = self
                logger.info("Semantic Kernel instrumentation activated")
            except Exception:
                if self._processor is not None:
                    remove_span_processor(tracer_provider, self._processor)
                    self._processor.shutdown()
                self._processor = None
                restore_native_hooks(self._native_patches)
                self._native_patches = []
                self._provider = None
                self._remove_log_handler()
                self._restore_semantic_kernel_diagnostics()
                self._is_instrumented = False
                logger.exception("Failed to activate Semantic Kernel instrumentation")

    def deactivate(self) -> None:
        """Deactivate the instrumentation and restore local diagnostics settings."""
        global _RUNTIME_CONFIG, _RUNTIME_COUNT, _RUNTIME_OWNER

        with _RUNTIME_LOCK:
            if not self._is_instrumented:
                return
            self._is_instrumented = False
            _RUNTIME_COUNT = max(_RUNTIME_COUNT - 1, 0)
            if _RUNTIME_COUNT:
                return

            owner = _RUNTIME_OWNER
            if owner is not None:
                tracer_provider = owner._provider
                if owner._processor is not None:
                    remove_span_processor(tracer_provider, owner._processor)
                    owner._processor.shutdown()
                owner._processor = None
                owner._provider = None
                restore_native_hooks(owner._native_patches)
                owner._native_patches = []
                owner._remove_log_handler()
                owner._restore_semantic_kernel_diagnostics()
            _RUNTIME_OWNER = None
            _RUNTIME_CONFIG = None
            logger.info("Semantic Kernel instrumentation deactivated")

    def _enable_semantic_kernel_diagnostics(self) -> None:
        # Load cached settings under the application's original environment.
        # Loading after our env writes would restore our own temporary values.
        settings_objects = []
        for module_name in SEMANTIC_KERNEL_MODEL_DIAGNOSTICS_MODULES:
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                continue
            settings = getattr(module, "MODEL_DIAGNOSTICS_SETTINGS", None)
            if settings is not None:
                settings_objects.append(settings)
        self._set_env(SEMANTIC_KERNEL_ENABLE_OTEL_DIAGNOSTICS_ENV, "true")
        self._set_env(
            SEMANTIC_KERNEL_ENABLE_OTEL_DIAGNOSTICS_SENSITIVE_ENV,
            "true" if self._capture_content else "false",
        )
        for settings in settings_objects:
            self._set_setting(settings, "enable_otel_diagnostics", True)
            self._set_setting(
                settings, "enable_otel_diagnostics_sensitive", self._capture_content
            )

    def _restore_semantic_kernel_diagnostics(self) -> None:
        for settings, field_name, previous_value, assigned in reversed(
            self._previous_settings
        ):
            if getattr(settings, field_name) == assigned:
                setattr(settings, field_name, previous_value)
        self._previous_settings = []

        with _ENV_LOCK:
            for env_name, previous_value in self._previous_env.items():
                if os.environ.get(env_name) != self._assigned_env.get(env_name):
                    continue
                if previous_value is _UNSET:
                    os.environ.pop(env_name, None)
                else:
                    os.environ[env_name] = str(previous_value)
        self._previous_env = {}
        self._assigned_env = {}

    def _set_env(self, name: str, value: str) -> None:
        with _ENV_LOCK:
            if name not in self._previous_env:
                self._previous_env[name] = os.environ.get(name, _UNSET)
            self._assigned_env[name] = value
            os.environ[name] = value

    def _set_setting(self, settings: Any, field_name: str, value: bool) -> None:
        self._previous_settings.append(
            (settings, field_name, getattr(settings, field_name), value)
        )
        setattr(settings, field_name, value)

    def _install_log_handler(self) -> None:
        self._diagnostics_logger = logging.getLogger(
            SEMANTIC_KERNEL_MODEL_DIAGNOSTICS_LOGGER
        )
        self._previous_logger_level = self._diagnostics_logger.level
        self._diagnostics_logger.setLevel(logging.INFO)
        self._log_handler = SemanticKernelLogRecordHandler()
        self._log_handler.setLevel(logging.INFO)
        self._diagnostics_logger.addHandler(self._log_handler)

    def _remove_log_handler(self) -> None:
        if self._diagnostics_logger is not None and self._log_handler is not None:
            self._diagnostics_logger.removeHandler(self._log_handler)
        if (
            self._diagnostics_logger is not None
            and self._previous_logger_level is not None
            and self._diagnostics_logger.level == logging.INFO
        ):
            self._diagnostics_logger.setLevel(self._previous_logger_level)
        self._diagnostics_logger = None
        self._previous_logger_level = None
        self._log_handler = None
