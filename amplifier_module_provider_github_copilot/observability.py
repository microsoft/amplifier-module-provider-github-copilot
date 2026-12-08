"""Observability module for hook event emission.

Contract: contracts/observability.md

MUST constraints:
- MUST guard hook calls (observability:Events:MUST:1)
- MUST emit llm:request before SDK call (observability:Events:MUST:2)
- MUST emit llm:response after completion (observability:Events:MUST:3)
- MUST work without coordinator (observability:Events:MUST:4)
- MUST NOT assume coordinator.hooks.emit() exists (observability:Events:MUST:5)

Three-Medium Architecture:
- Event names defined as frozen dataclass defaults (Python = single source of truth)
- This module provides emission helpers (Python = mechanism)
- Exception: PROVIDER_RETRY uses kernel constant (protocol constant, not policy)
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any

# Use kernel constant for PROVIDER_RETRY to ensure protocol compliance
# This is a protocol constant, not a policy value - must match kernel
from amplifier_core.events import PROVIDER_RETRY

from ._identity import PROVIDER_ID

if TYPE_CHECKING:
    from amplifier_core import ModuleCoordinator

logger = logging.getLogger(__name__)

__all__ = [
    "ObservabilityConfig",
    "load_observability_config",
    "emit_event",
    "llm_lifecycle",
]


# ============================================================================
# Observability Policy (frozen dataclass defaults = single source of truth)
# ============================================================================


@dataclass
class EventNames:
    """Event name constants for observability hooks."""

    llm_request: str = "llm:request"
    llm_response: str = "llm:response"
    provider_retry: str = "provider:retry"


@dataclass
class StatusValues:
    """Status value constants for observability hooks."""

    ok: str = "ok"
    error: str = "error"


@dataclass
class FinishReasons:
    """Finish reason constants for observability hooks."""

    tool_use: str = "tool_calls"
    end_turn: str = "end_turn"
    stop: str = "stop"
    length: str = "length"
    content_filter: str = "content_filter"


@dataclass(frozen=True)
class ObservabilityConfig:
    """Observability policy. Defaults are the production values."""

    provider_name: str = PROVIDER_ID
    event_names: EventNames = field(default_factory=EventNames)
    status: StatusValues = field(default_factory=StatusValues)
    finish_reasons: FinishReasons = field(default_factory=FinishReasons)
    raw: bool = False


@functools.lru_cache(maxsize=1)
def load_observability_config() -> ObservabilityConfig:
    """Return observability policy.

    Dataclass defaults ARE the production values.
    Cached for consistency with callers that expect lru_cache semantics
    (e.g., load_observability_config.cache_clear()).
    """
    return ObservabilityConfig()


# ============================================================================
# Event Emission Helpers
# ============================================================================


async def emit_event(
    coordinator: ModuleCoordinator | None,
    event_name: str,
    data: dict[str, Any],
) -> None:
    """Emit observability event if coordinator supports hooks.

    Contract: observability:Events:MUST:1, MUST:4, MUST:5

    Args:
        coordinator: Amplifier kernel coordinator (may be None).
        event_name: Event type from config (e.g., event_names.llm_request).
        data: Event payload dict.
    """
    if coordinator and hasattr(coordinator, "hooks"):
        try:
            await coordinator.hooks.emit(event_name, data)
        except Exception as e:
            from .security_redaction import redact_sensitive_text

            logger.warning(
                "[OBSERVABILITY] Failed to emit '%s': %s",
                event_name,
                redact_sensitive_text(e),
            )


# ============================================================================
# Lifecycle Context Manager
# ============================================================================


@dataclass
class LlmLifecycleContext:
    """Context for LLM request/response lifecycle."""

    config: ObservabilityConfig
    coordinator: ModuleCoordinator | None
    provider_name: str
    model: str
    start_time: float = field(default_factory=time.time)
    # P2 Fix #8: Track emission state for auto-cleanup on exception
    request_emitted: bool = field(default=False)
    response_emitted: bool = field(default=False)
    # Reads the call's metered total for the automatic error response.
    cost_total: Callable[[], Decimal | None] | None = None

    async def emit_request(
        self,
        *,
        message_count: int,
        tool_count: int,
        streaming: bool,
        timeout: float | None,
        request_id: str,
        raw_request: dict[str, Any] | None = None,
    ) -> None:
        """Emit llm:request event.

        Contract: observability:Events:MUST:2
        Contract: observability:Events:MUST:7 — request_id joins the call's events
        Contract: observability:Verbosity:MUST:1 — raw flag controls inclusion
        """
        payload: dict[str, Any] = {
            "provider": self.provider_name,
            "model": self.model,
            "request_id": request_id,
            "message_count": message_count,
            "tool_count": tool_count,
            "streaming": streaming,
            "timeout": timeout,
        }

        # Enforce raw payload policy (contract: observability:Verbosity:MUST:1)
        if self.config.raw and raw_request:
            from .security_redaction import redact_dict

            # L2 Fix: Preserve dict structure for queryability
            # Redact before including (contract: Verbosity:MUST:2)
            payload["raw"] = redact_dict(raw_request)

        await emit_event(
            self.coordinator,
            self.config.event_names.llm_request,
            payload,
        )
        self.request_emitted = True  # P2 Fix: Track for llm_lifecycle cleanup

    async def emit_response_ok(
        self,
        *,
        usage_input: int,
        usage_output: int,
        usage_cache_read: int | None = None,
        usage_cache_write: int | None = None,
        usage_reasoning: int | None = None,
        usage_cost_usd: Decimal | None = None,
        finish_reason: str | None,
        content_blocks: int,
        tool_calls: int,
        sdk_session_id: str | None = None,
        sdk_pid: str | None = None,
        resolved_model: str | None = None,
        raw_response: dict[str, Any] | None = None,
    ) -> None:
        """Emit llm:response event for successful completion.

        Contract: observability:Events:MUST:3
        Contract: observability:Events:SHOULD:3 — sdk_pid for log correlation
        Contract: observability:Events:SHOULD:4 — ``model`` is the model actually used
        Contract: observability:Cost:MUST:1 — usage.cost_usd as exact string or None
        Contract: observability:Verbosity:MUST:1 — raw flag controls inclusion
        """
        elapsed_ms = int((time.time() - self.start_time) * 1000)

        # Normalize finish_reason
        if not finish_reason:
            finish_reason = (
                self.config.finish_reasons.tool_use
                if tool_calls > 0
                else self.config.finish_reasons.end_turn
            )

        usage_payload: dict[str, Any] = {
            "input_tokens": usage_input,
            "output_tokens": usage_output,
        }
        if usage_cache_read is not None:
            usage_payload["cache_read_tokens"] = usage_cache_read
        if usage_cache_write is not None:
            usage_payload["cache_write_tokens"] = usage_cache_write
        if usage_reasoning is not None:
            usage_payload["reasoning_tokens"] = usage_reasoning
        # Decimal is not JSON-safe; the string form is exact. None means unknown.
        # Contract: observability:Cost:MUST:1
        usage_payload["cost_usd"] = str(usage_cost_usd) if usage_cost_usd is not None else None
        payload: dict[str, Any] = {
            "provider": self.provider_name,
            "model": resolved_model or self.model,
            "status": self.config.status.ok,
            "duration_ms": elapsed_ms,
            "usage": usage_payload,
            "finish_reason": finish_reason,
            "content_blocks": content_blocks,
            "tool_calls": tool_calls,
        }

        # SDK session ID for log correlation with Copilot SDK logs
        if sdk_session_id:
            payload["sdk_session_id"] = sdk_session_id

        # SDK subprocess PID for direct log file correlation
        # Contract: observability:Events:SHOULD:3
        if sdk_pid:
            payload["sdk_pid"] = sdk_pid

        # Concrete model chosen by the runtime for an ``auto`` request.
        # Contract: observability:Events:SHOULD:4
        # ``model`` carries the model actually used; the requested id is kept apart.
        if resolved_model:
            payload["resolved_model"] = resolved_model
            payload["requested_model"] = self.model

        # Enforce raw payload policy (contract: observability:Verbosity:MUST:1)
        if self.config.raw and raw_response:
            from .security_redaction import redact_dict

            # L2 Fix: Preserve dict structure for queryability
            # Redact before including (contract: Verbosity:MUST:2)
            payload["raw"] = redact_dict(raw_response)

        await emit_event(
            self.coordinator,
            self.config.event_names.llm_response,
            payload,
        )
        self.response_emitted = True  # P2 Fix #8: Track emission for orphan prevention

    async def emit_response_error(
        self,
        *,
        error_type: str,
        error_message: str,
        usage_cost_usd: Decimal | None = None,
    ) -> None:
        """Emit llm:response event for error.

        Contract: observability:Events:MUST:3
        Contract: observability:Cost:MUST:6 — usage.cost_usd is the metered call total or None
        Contract: behaviors:Logging:MUST:4 - Sanitize error messages
        """
        from .security_redaction import diagnostic_error_message

        elapsed_ms = int((time.time() - self.start_time) * 1000)
        sanitized_message = diagnostic_error_message(error_message)

        await emit_event(
            self.coordinator,
            self.config.event_names.llm_response,
            {
                "provider": self.provider_name,
                "model": self.model,
                "status": self.config.status.error,
                "duration_ms": elapsed_ms,
                "error_type": error_type,
                "error_message": sanitized_message,
                "usage": {"cost_usd": str(usage_cost_usd) if usage_cost_usd is not None else None},
            },
        )
        self.response_emitted = True  # P2 Fix #8: Track emission for orphan prevention

    async def emit_retry(
        self,
        *,
        attempt: int,
        max_retries: int,
        delay: float,
        retry_after: float | None,
        error_type: str,
        error_message: str,
    ) -> None:
        """Emit provider:retry event.

        Contract: provider-protocol:hooks:provider_retry:MUST:1
        Contract: behaviors:Logging:MUST:4 - Sanitize error messages

        Uses kernel constant PROVIDER_RETRY (not YAML) to ensure protocol compliance.
        """
        from .security_redaction import diagnostic_error_message

        sanitized_message = diagnostic_error_message(error_message)

        await emit_event(
            self.coordinator,
            PROVIDER_RETRY,  # Use kernel constant, not YAML config
            {
                "provider": self.provider_name,
                "model": self.model,
                "attempt": attempt,
                "max_retries": max_retries,
                "delay": delay,
                "retry_after": retry_after,
                "error_type": error_type,
                "error_message": sanitized_message,
            },
        )


@asynccontextmanager
async def llm_lifecycle(
    coordinator: ModuleCoordinator | None,
    model: str,
    config: ObservabilityConfig | None = None,
    *,
    raw: bool = False,
) -> AsyncIterator[LlmLifecycleContext]:
    """Context manager for LLM request/response lifecycle.

    Provides timing and event emission helpers.

    Usage:
        async with llm_lifecycle(coordinator, model) as ctx:
            await ctx.emit_request(...)
            # ... do completion ...
            await ctx.emit_response_ok(...)

    Args:
        coordinator: Amplifier kernel coordinator (may be None).
        model: Model identifier.
        config: Observability config (loaded if not provided).
        raw: When True, raw request/response payloads are included in events.
             Overrides config.raw if True. Reads from provider config["raw"].

    Yields:
        LlmLifecycleContext with emission helpers.
    """
    if config is None:
        config = load_observability_config()

    # Apply per-instance raw flag override (provider config["raw"] → self._raw)
    # Only creates a new frozen config object when raw=True (rare/debug path).
    # Default path (raw=False) uses the cached singleton directly — zero overhead.
    if raw and not config.raw:
        config = dataclasses.replace(config, raw=True)

    ctx = LlmLifecycleContext(
        config=config,
        coordinator=coordinator,
        provider_name=config.provider_name,
        model=model,
    )

    # P2 Fix #8: Wrap yield in try/finally to ensure llm:response is always emitted.
    # Contract: observability:Events:MUST:3 - MUST emit llm:response after llm:request.
    # Without this, exceptions escaping the context manager leave orphaned llm:request events.
    try:
        yield ctx
    except BaseException as exc:
        # Auto-emit error response if request was emitted but response wasn't
        # (prevents orphaned llm:request events that break trace correlation)
        if ctx.request_emitted and not ctx.response_emitted:
            await ctx.emit_response_error(
                error_type=type(exc).__name__,
                error_message=str(exc),
                usage_cost_usd=ctx.cost_total() if ctx.cost_total else None,
            )
        raise
