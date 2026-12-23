"""Provider Orchestrator Module.

Thin orchestrator implementing Provider Protocol.
Delegates to specialized modules for all logic.

Contract: provider-protocol.md

MUST constraints:
- MUST implement Provider Protocol (4 methods + 1 property)
- MUST delegate tool parsing to tool_parsing module
- MUST delegate request adaptation to request_adapter module
- MUST delegate observability to observability module
- MUST NOT contain SDK imports (delegation only)
- MUST implement mount(), get_info(), list_models(), complete(), parse_tool_calls()

Three-Medium Architecture:
- Provider orchestrates control flow (Python = mechanism)
- Event names and policy values from config/ (YAML = policy)
- Contracts define requirements (Markdown = specification)
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from copy import copy
from dataclasses import dataclass, field
from decimal import Decimal
from inspect import iscoroutinefunction
from typing import Any, cast

from amplifier_core import (
    ChatRequest,
    ChatResponse,
    ConfigField,
    ModelInfo,
    ModuleCoordinator,
    ProviderInfo,
    ToolCall,
)
from amplifier_core.llm_errors import InvalidRequestError

from ._identity import PROVIDER_ID
from ._model_listing import (
    ModelFilters,
    build_family_tracks,
    is_model_pattern,
    resolve_model_pattern,
    selector_schema,
)
from .config_loader import (
    ProviderConfig,
    RetryConfig,
    calculate_backoff_delay,
    get_retry_after,
    is_retryable_error,
    load_models_config,
    load_retry_config,
    load_sdk_protection_config,
    load_streaming_config,
)
from .error_translation import (
    AbortError,
    LLMError,
    LLMTimeoutError,
    ProviderUnavailableError,
    load_error_config,
    translate_sdk_error,
)

# Event routing (moved from inline import per W-02 code review)
from .event_router import EventRouter
from .fake_tool_detection import (
    load_fake_tool_detection_config,
    log_detection,
    log_exhausted,
    log_retry,
    log_success,
    should_retry_for_fake_tool_calls,
)

# Model discovery and cache (dynamic SDK fetch)
from .model_cache import read_cache
from .models import discover_and_map_models, fetch_models

# Observability module for hook event emission (separation of concerns)
from .observability import (
    llm_lifecycle,
)

# Request adapter for ChatRequest conversion (separation of concerns)
# Include private functions for backward compat (tests import from provider.py)
from .request_adapter import (
    REASONING_EFFORT_LEVELS,
    _extract_content_block,  # pyright: ignore[reportPrivateUsage]
    _extract_message_content,  # pyright: ignore[reportPrivateUsage]
    build_request_payload_for_observability,
    build_response_payload_for_observability,
    convert_chat_request,
    request_timeout_seconds,
    resolve_provider_default_effort,
    response_format_plan,
    validate_context_tier,
    validate_reasoning_effort,
)
from .request_adapter import (
    extract_prompt_from_chat_request as _extract_prompt_from_chat_request,
)

# Contract: sdk-boundary:Membrane:MUST:1 — import from sdk_adapter package, not submodules
from .sdk_adapter import (
    CompletionConfig,
    CompletionRequest,
    CopilotClientWrapper,
    CopilotModelInfo,
    SDKCreateFn,
    SDKSession,
    SessionConfig,
    ToolCaptureHandler,
    extract_event_fields,
    resolve_effective_window,
)
from .security_redaction import diagnostic_error_message, image_error_scope, image_errors_enabled
from .session_cost import SessionCost
from .streaming import (
    MAX_EXTRACTION_DEPTH,
    AccumulatedResponse,
    DomainEvent,
    DomainEventType,
    EventConfig,
    StreamingAccumulator,
    extract_response_content,
    load_event_config,
    merge_usage_events,
    translate_event,
)
from .tool_parsing import parse_tool_calls

# Explicit exports for backward compatibility
__all__ = [
    # Provider class
    "GitHubCopilotProvider",
    # SDK types
    "CompletionRequest",
    "CompletionConfig",
    "SDKCreateFn",
    # Config loader re-exports
    "ProviderConfig",
    "RetryConfig",
    "load_models_config",
    "load_retry_config",
    "calculate_backoff_delay",
    "is_retryable_error",
    "get_retry_after",
    # Streaming re-exports
    "AccumulatedResponse",
    "DomainEvent",
    "StreamingAccumulator",
    "extract_response_content",
    "MAX_EXTRACTION_DEPTH",
    # Error translation re-exports
    "LLMError",
    "ProviderUnavailableError",
    # SDK types re-exports
    "SDKSession",
    "SessionConfig",
    # Private aliases (backward compat)
    "_load_models_config",
    "_is_retryable_error",
    "_get_retry_after",
    # Request adapter re-exports (backward compat)
    "_extract_prompt_from_chat_request",
    "_extract_message_content",
    "_extract_content_block",
]

# Re-export private names for backward compatibility with tests
_load_models_config = load_models_config
_is_retryable_error = is_retryable_error
_get_retry_after = get_retry_after

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _image_submission_guard(
    attachments: list[dict[str, Any]] | None,
    model: str,
) -> AsyncIterator[dict[str, bool]]:
    """Keep submission state outside timeout's cancellation-to-error boundary."""
    submitted = {"started": False}
    try:
        yield submitted
    except Exception as exc:
        if attachments and submitted["started"]:
            # Includes TimeoutError raised by asyncio.timeout.__aexit__ AFTER
            # its inner CancelledError handler and bounded abort/cleanup.
            translated = (
                copy(exc)
                if isinstance(exc, LLMError)
                else translate_sdk_error(
                    exc,
                    load_error_config(),
                    provider=PROVIDER_ID,
                    model=model,
                )
            )
            translated.retryable = False
            raise translated from None
        raise


def _parse_raw_flag(value: Any) -> bool:
    """Strictly parse a boolean flag from the provider config dict.

    Handles string inputs so that e.g. config={"raw": "false"} is not
    accidentally treated as True (bool("false") == True is a Python footgun).
    Reused verbatim for every boolean provider-config knob (``raw``,
    ``enable_long_context``).

    Args:
        value: Raw value from provider config dict.

    Returns:
        True only for bool True, string "true"/"1"/"yes", or other truthy non-string.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes")
    return bool(value)


def config_github_token(config: dict[str, Any]) -> str | None:
    """Return the instance's own configured credential, or None for ambient auth.

    Contract: sdk-boundary:Auth:MUST:4
    """
    token = config.get("github_token")
    if not token:
        return None
    text = str(token).strip()
    return text or None


def _config_int(value: Any, default: int) -> int:
    """Safely coerce a config value to int, falling back to default on error.

    None is treated as "not provided" and returns the default silently.
    Any other unparseable value logs a warning and returns the default.

    Args:
        value: Raw value from provider config dict.
        default: Fallback value if parsing fails.

    Returns:
        Parsed int, or default if value is None or unparseable.
    """
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.warning(
            "[PROVIDER] Invalid integer config value %r; using default %s",
            value,
            default,
        )
        return default


def _config_float(value: Any, default: float) -> float:
    """Safely coerce a config value to float, falling back to default on error.

    None is treated as "not provided" and returns the default silently.
    Any other unparseable value logs a warning and returns the default.

    Args:
        value: Raw value from provider config dict.
        default: Fallback value if parsing fails.

    Returns:
        Parsed float, or default if value is None or unparseable.
    """
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.warning(
            "[PROVIDER] Invalid float config value %r; using default %s",
            value,
            default,
        )
        return default


def _build_retry_config(config: dict[str, Any], defaults: RetryConfig) -> RetryConfig:
    """Build per-instance RetryConfig from provider config dict.

    User-facing keys
    - max_retries:     number of retries (0 = no retry). Stored as max_attempts = retries + 1.
    - min_retry_delay: minimum delay in seconds. Stored internally as base_delay_ms.
    - max_retry_delay: maximum delay in seconds. Stored internally as max_delay_ms.
    - retry_jitter:    jitter factor as float [0.0, 1.0].

    When a key is absent the corresponding field from defaults is used unchanged
    (no unit conversion on the default path avoids float round-trip arithmetic).

    Contract: behaviors:Retry:MUST:7

    Args:
        config: Provider config dict from mount/routing.
        defaults: Frozen RetryConfig with policy defaults from _policy.py.

    Returns:
        New frozen RetryConfig with per-instance overrides applied.
    """
    # max_retries (retries) → max_attempts (total attempts) = retries + 1.
    # max_retries=0 is valid: single attempt, no retry. Clamp negative to 0.
    raw_max_retries = config.get("max_retries")
    if raw_max_retries is not None:
        retries = max(_config_int(raw_max_retries, defaults.max_attempts - 1), 0)
        max_attempts = retries + 1
    else:
        max_attempts = defaults.max_attempts

    # Delay keys: user provides seconds, internal storage is milliseconds.
    # Only convert when the key is present to avoid float round-trip on default path.
    raw_min_delay = config.get("min_retry_delay")
    base_delay_ms = (
        int(_config_float(raw_min_delay, defaults.base_delay_ms / 1000.0) * 1000)
        if raw_min_delay is not None
        else defaults.base_delay_ms
    )

    raw_max_delay = config.get("max_retry_delay")
    max_delay_ms = (
        int(_config_float(raw_max_delay, defaults.max_delay_ms / 1000.0) * 1000)
        if raw_max_delay is not None
        else defaults.max_delay_ms
    )

    # Jitter: float [0.0, 1.0]. calculate_backoff_delay already clamps, no guard needed.
    jitter_factor = _config_float(config.get("retry_jitter"), defaults.jitter_factor)

    # Overloaded error multiplier: scales backoff for rate-limited / overloaded errors.
    # RetryPolicy.__post_init__ enforces >= 1.0; catch ValueError and use minimum-safe
    # value (1.0) so invalid user config degrades gracefully without retry storms.
    raw_odm = config.get("overloaded_delay_multiplier")
    overloaded_delay_multiplier = _config_float(raw_odm, defaults.overloaded_delay_multiplier)

    try:
        return RetryConfig(
            max_attempts=max_attempts,
            base_delay_ms=base_delay_ms,
            max_delay_ms=max_delay_ms,
            jitter_factor=jitter_factor,
            overloaded_delay_multiplier=overloaded_delay_multiplier,
        )
    except ValueError as exc:
        # overloaded_delay_multiplier < 1.0 — clamp to minimum-safe (1.0), NOT the
        # policy default (10.0), to avoid unexpected 10× backoff for bad configs.
        logger.warning("Invalid retry config (%s); using 1.0 for overloaded_delay_multiplier", exc)
        return RetryConfig(
            max_attempts=max_attempts,
            base_delay_ms=base_delay_ms,
            max_delay_ms=max_delay_ms,
            jitter_factor=jitter_factor,
            overloaded_delay_multiplier=1.0,
        )


# =============================================================================
# Per-Call Streaming State — Provider Streaming Contract
# Contract: provider-streaming-contract.md
# =============================================================================


@dataclass
class _StreamingContext:
    """Per-call streaming state for the five-event streaming contract.

    Lifecycle: one instance per _execute_sdk_completion call (not per self).
    Concurrent calls each get their own context — no shared state on the provider.

    Ordering guarantee: all events are put into _queue in call order via
    handle_delta() and close_current_block(). A single consumer coroutine
    (_run_stream_consumer) drains the queue sequentially, awaiting each emit.
    This guarantees block_start → deltas → block_end ordering even though the
    SDK fires synchronous callbacks.

    Contract: provider-streaming-contract.md
    """

    request_id: str
    block_index: int = -1
    current_block_type: str | None = None  # "text" | "thinking" | None (no open block)
    block_seq: int = 0
    partial_emitted: bool = False  # True after first block_start
    _queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = field(default_factory=asyncio.Queue)

    def handle_delta(self, text: str, block_type: str) -> None:
        """Handle one streaming delta token.

        On first token of a new block_type: emit block_end for any open block,
        then emit block_start for the new block. Then emit the appropriate delta.

        All values are captured synchronously — safe to call from an SDK callback.
        """
        if not text:
            return  # contract: empty fragments never emitted

        if self.current_block_type != block_type:
            # Close previous block if one is open
            if self.current_block_type is not None:
                self._put(
                    "llm:stream_block_end",
                    {
                        "request_id": self.request_id,
                        "block_index": self.block_index,
                        "block_type": self.current_block_type,
                    },
                )
            # Open the new block
            self.block_index += 1
            self.block_seq = 0
            self.current_block_type = block_type
            self._put(
                "llm:stream_block_start",
                {
                    "request_id": self.request_id,
                    "block_index": self.block_index,
                    "block_type": block_type,
                },
            )
            self.partial_emitted = True

        # Emit the delta event
        seq = self.block_seq  # capture by value before incrementing
        self.block_seq += 1
        # block_type is the function argument — captured by value into the payload dict.
        # Do NOT use self.current_block_type here; it is a mutable shared field that may
        # change before the FIFO consumer task processes this queue item.
        self._put(
            "llm:stream_block_delta",
            {
                "request_id": self.request_id,
                "block_index": self.block_index,
                "block_type": block_type,
                "sequence": seq,
                "text": text,
            },
        )

    def close_current_block(self) -> None:
        """Emit block_end for the currently open block, if any.

        Call this after TURN_COMPLETE or on content-type transition at the call
        site (not in handle_delta, since transition end is emitted there already).
        """
        if self.current_block_type is not None:
            self._put(
                "llm:stream_block_end",
                {
                    "request_id": self.request_id,
                    "block_index": self.block_index,
                    "block_type": self.current_block_type,
                },
            )
            self.current_block_type = None

    def signal_done(self) -> None:
        """Put the None sentinel. Consumer stops after draining remaining events."""
        self._queue.put_nowait(None)

    def _put(self, event_name: str, payload: dict[str, Any]) -> None:
        """Enqueue one event synchronously. Safe from SDK callback context."""
        self._queue.put_nowait((event_name, payload))


async def _run_stream_consumer(
    stream_ctx: _StreamingContext,
    coordinator: Any,
) -> None:
    """Ordered async consumer for the streaming event queue.

    Drains stream_ctx._queue one event at a time, awaiting each
    coordinator.hooks.emit() call. Stopping on the None sentinel guarantees
    that every event enqueued before signal_done() is delivered in order.

    Ordering guarantee: FIFO queue + single awaiting consumer = strict ordering.
    No lock needed — asyncio is single-threaded.

    Args:
        stream_ctx: The per-call streaming context with the event queue.
        coordinator: Amplifier ModuleCoordinator (or None for no-op).
    """
    hooks_available = coordinator is not None and hasattr(coordinator, "hooks")
    while True:
        item = await stream_ctx._queue.get()
        if item is None:
            break
        if coordinator is not None and hooks_available:
            event_name, payload = item
            try:
                await coordinator.hooks.emit(event_name, payload)
            except Exception as e:
                from .security_redaction import redact_sensitive_text

                logger.debug(
                    "[PROVIDER] Stream event '%s' emit failed: %s",
                    event_name,
                    redact_sensitive_text(e),
                )


class GitHubCopilotProvider:
    """Provider Protocol implementation for GitHub Copilot.

    Contract: provider-protocol.md

    This is a thin orchestrator that delegates to:
    - config_loader module for configuration
    - completion module for LLM calls
    - tool_parsing module for tool extraction

    Implements 4 methods + 1 property Provider Protocol:
    - name (property)
    - get_info()
    - list_models()
    - complete()
    - parse_tool_calls()
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        coordinator: ModuleCoordinator | None = None,
        *,
        client: CopilotClientWrapper | None = None,
        add_cost: Callable[[Decimal | None], None] | None = None,
    ) -> None:
        """Initialize provider.

        Args:
            config: Optional provider configuration.
            coordinator: Optional Amplifier kernel coordinator.
            client: Optional pre-created client for singleton injection.
                    If None, creates a new CopilotClientWrapper.
            add_cost: Optional callback receiving each completed call's USD cost
                    (``None`` when unknown); feeds the ``session.cost`` channel.

        """
        self.config = config or {}
        self._add_cost = add_cost
        self._model_filters = ModelFilters.parse(
            self.config.get("model_filters", {"latest_per_family": True, "hide_dated": True})
        )
        self.coordinator = coordinator
        self._client = (
            client
            if client is not None
            else CopilotClientWrapper(token=config_github_token(self.config))
        )
        self._provider_config = load_models_config()
        # Parse raw flag once at init — avoids bool("false")==True footgun at call time
        self._raw: bool = _parse_raw_flag(self.config.get("raw", False))
        # Reuse the bool parser (see _parse_raw_flag) — provider-level long-context
        # default; mirrors self._raw. Contract: provider-protocol:complete:MUST:13
        self._enable_long_context: bool = _parse_raw_flag(
            self.config.get("enable_long_context", False)
        )
        # Reuse the bool parser (see _parse_raw_flag) — avoids the same
        # bool("false")==True footgun for use_streaming; mirrors self._raw
        # and self._enable_long_context. Default stays True (unchanged).
        # Contract: provider-streaming-contract.md — use_streaming config
        self._use_streaming: bool = _parse_raw_flag(self.config.get("use_streaming", True))
        # Parse retry config once at init — allows per-instance user overrides
        self._retry_config: RetryConfig = _build_retry_config(self.config, load_retry_config())
        # Track pending streaming emit tasks for cleanup
        # Contract: streaming-contract:ProgressiveStreaming:SHOULD:3
        self._pending_emit_tasks: set[asyncio.Task[Any]] = set()
        # In-memory capability cache for the reasoning_effort gate hot path.
        # Kept separate from the authentic catalog; lazily populated by the first
        # _lookup_copilot_model_info() call or the first completion. None means
        # "never populated"; an empty list means "looked up disk, nothing there".
        self._copilot_models_cache: list[CopilotModelInfo] | None = None
        # One catalog attempt per instance (see warm_model_metadata).
        self._model_metadata_attempted = False
        # Live SDK model IDs strictly owned by list_models() for get_model_list_info()
        # family_tracks. Cleared on any list_models() error or empty result (including
        # empty filter selection). Never populated by complete() or warm_model_metadata().
        self._advertised_live_models: tuple[str, ...] = ()
        self._list_models_seq: int = 0
        self._advertised_list_seq: int = 0
        # Live SDK model IDs available for lazy wildcard resolution during inference
        # (populated by _resolve_model_pattern_async and non-empty list_models()).
        # Separate from _advertised_live_models so overlapping calls never corrupt state.
        self._inference_discovered_models: tuple[str, ...] = ()
        self._inference_discovery_seq: int = 0
        self._inference_discovered_seq: int = 0
        # Live SDK model IDs loaded by warm_model_metadata() (never from disk cache),
        # allowing get_info() to resolve a glob default_model without I/O.
        self._warmed_live_models: tuple[str, ...] = ()
        # Session-pinned glob pattern -> concrete model ID resolutions.
        self._resolved_model_patterns: dict[str, str] = {}
        self._pattern_resolution_lock = asyncio.Lock()
        # Contract: provider-protocol:complete:MUST:14
        # Provider-level reasoning_effort default, resolved lazily at call time
        # against the per-call model (mirrors _enable_long_context); the
        # apply/drop/forward/raise policy lives in resolve_provider_default_effort.
        # A non-str config value, the empty string, and the "model default"
        # sentinel (case-insensitive, trimmed) all normalise to None -- no
        # injection. The stored value is stripped but case is preserved so the
        # case-sensitive shape gate sees the operator input.
        _raw_reasoning_effort = self.config.get("reasoning_effort")
        _raw_reasoning_effort = (
            _raw_reasoning_effort.strip() if isinstance(_raw_reasoning_effort, str) else ""
        )
        self._reasoning_effort: str | None = (
            None
            if (not _raw_reasoning_effort or _raw_reasoning_effort.lower() == "model default")
            else _raw_reasoning_effort
        )

    @property
    def _effective_default_model(self) -> str:
        """Get effective default model respecting runtime config.

        Priority:
        1. self.config["default_model"] — runtime config from mount/routing matrix
        2. self._provider_config.defaults["model"] — YAML config

        Contract: Three-Medium Architecture — runtime config overrides YAML.
        Note: Does NOT mutate cached ProviderConfig (avoids race conditions
        when multiple sub-agents mount with different configs).
        """
        return self.config.get("default_model") or self._provider_config.defaults["model"]

    @property
    def name(self) -> str:
        """Return provider name.

        Contract: provider-protocol:name:MUST:1
        """
        return PROVIDER_ID

    def get_info(self) -> ProviderInfo:
        """Return provider metadata.

        Contract: provider-protocol:get_info:MUST:1
        Contract: provider-protocol:get_info:MUST:3 (config_fields)
        Contract: provider-protocol:get_info:MUST:4 (enable_long_context field)
        Contract: provider-protocol:get_info:MUST:5 (tier-selected budget window)
        Contract: provider-protocol:get_info:MUST:6 (reasoning_effort ConfigField)
        """
        cfg = self._provider_config
        # Copy before injecting — cfg.defaults is the process-wide lru_cached
        # singleton from load_models_config(); in-place mutation would poison it
        # for every other provider instance.
        defaults = dict(cfg.defaults)
        # Report the runtime-effective model, not the packaged static default —
        # get_info() MUST respect the same model selection priority as the rest
        # of the provider (behaviors:ModelSelection:MUST:1: request.model >
        # config["default_model"] > YAML). Set unconditionally (not inside the
        # `if info is not None:` branch below) so the reported model is correct
        # even on a cold cache, matching how context_window/max_output_tokens
        # are already corrected for the effective model just below.
        # Contract: provider-protocol:get_info:MUST:2
        effective_default = (
            self._resolve_model_sync_or_none(self._effective_default_model)
            or self._effective_default_model
        )
        defaults["model"] = effective_default
        configured_timeout = self.config.get("timeout", defaults["timeout"])
        defaults["timeout"] = None if configured_timeout is None else float(configured_timeout)
        # Report the default model's tier-selected PROMPT budget so Amplifier's
        # compaction math matches the active context tier. Cold cache (model not
        # yet discovered) keeps the static fallback from config/_models.py.
        info = self._lookup_copilot_model_info(effective_default)
        if info is not None:
            resolved = resolve_effective_window(info, self._enable_long_context)
            # 0 => pre-tier cache (unknown budget); keep the static window so the
            # display ceiling is never mistaken for a compaction budget.
            if resolved > 0:
                defaults["context_window"] = resolved
            # No >0 guard here, unlike context_window above: max_output_tokens is
            # always cache-populated and never a 0-sentinel. Add a guard if it ever
            # becomes tier-derived, or a 0 from an old cache would silently land.
            defaults["max_output_tokens"] = info.max_output_tokens
        return ProviderInfo(
            id=cfg.provider_id,
            display_name=cfg.display_name,
            credential_env_vars=cfg.credential_env_vars,
            capabilities=cfg.capabilities,
            defaults=defaults,
            config_fields=[
                ConfigField(
                    id="github_token",
                    display_name="GitHub Token",
                    field_type="secret",
                    # Prompt-text tightening only -- id/field_type/env_var/required unchanged.
                    prompt="GitHub token (or Copilot agent token)",
                    env_var="GITHUB_TOKEN",
                    required=True,
                ),
                ConfigField(
                    id="enable_long_context",
                    display_name="Long context tier by default",
                    field_type="boolean",
                    # Prompt-text tightening only -- id/field_type/default/required/
                    # requires_model unchanged.
                    prompt=(
                        "Use the long-context tier by default? "
                        "(ignored if the selected model doesn't support it)"
                    ),
                    required=False,
                    default="false",
                    requires_model=True,
                ),
                # Contract: provider-protocol:get_info:MUST:6 -- MUST appear immediately
                # after enable_long_context; choices list MUST NOT change.
                ConfigField(
                    id="reasoning_effort",
                    display_name="Default reasoning effort",
                    field_type="choice",
                    # Prompt-text tightening only -- id/field_type/choices/default/
                    # required/requires_model unchanged.
                    prompt=(
                        "Default reasoning effort "
                        "(ignored if the selected model doesn't support it)"
                    ),
                    choices=["model default", *REASONING_EFFORT_LEVELS],
                    required=False,
                    default="model default",
                    requires_model=True,
                ),
            ],
        )

    def get_model_list_info(self) -> dict[str, Any]:
        """Describe the selector extension without I/O or mutable policy aliases."""
        return {
            "version": 1,
            "source": "provider-api",
            "family_tracks": build_family_tracks(self._advertised_live_models),
            "filters_keyword": "filters",
            "filters_schema": selector_schema(),
            "default_filters": self._model_filters.as_dict(),
            "unfiltered": {},
            "override": "replace",
        }

    def _resolve_model_sync_or_none(self, model_id: str) -> str | None:
        """Synchronously resolve a glob model pattern from live in-memory session state only."""
        if not is_model_pattern(model_id):
            return model_id
        cached = self._resolved_model_patterns.get(model_id)
        if cached is not None:
            return cached
        for candidates in (self._inference_discovered_models, self._warmed_live_models):
            if candidates:
                return resolve_model_pattern(model_id, candidates)
        return None

    async def _resolve_model_pattern_async(
        self,
        model_id: str,
        *,
        timeout_seconds: float | None = None,
    ) -> str:
        """Resolve a glob model pattern lazily against live SDK models and pin for session.

        Reuses already-discovered live inference models on this provider instance if
        present, otherwise queries ``discover_and_map_models(self._client)`` once
        under an asyncio lock, and pins the resolved concrete model ID for the
        session lifetime. Does not populate advertised ``family_tracks``.

        Bounded end-to-end (lock acquisition + discovery) by ``timeout_seconds``
        (raising ``LLMTimeoutError`` on expiry) and translates ``CancelledError``
        to ``AbortError`` while releasing the lock cleanly.

        Fails closed with a non-retryable ``InvalidRequestError`` when no live model
        matches — never forwards a literal wildcard to the Copilot SDK.
        """
        cached = self._resolved_model_patterns.get(model_id)
        if cached is not None:
            return cached

        async def _resolve_locked() -> str:
            async with self._pattern_resolution_lock:
                cached_inner = self._resolved_model_patterns.get(model_id)
                if cached_inner is not None:
                    return cached_inner
                if not self._inference_discovered_models:
                    self._inference_discovery_seq += 1
                    discovery_seq = self._inference_discovery_seq
                    models = await discover_and_map_models(self._client)
                    discovered = tuple(dict.fromkeys(m.id for m in models))
                    if discovered and discovery_seq >= self._inference_discovered_seq:
                        self._inference_discovered_models = discovered
                        self._inference_discovered_seq = discovery_seq
                else:
                    discovered = self._inference_discovered_models
                resolved = resolve_model_pattern(model_id, discovered)
                if resolved is None:
                    raise InvalidRequestError(
                        f"Model pattern {model_id!r} matched no available models for this "
                        "GitHub Copilot account.",
                        provider=PROVIDER_ID,
                        model=model_id,
                        status_code=400,
                        retryable=False,
                    )
                self._resolved_model_patterns[model_id] = resolved
                logger.info(
                    "[PROVIDER] Resolved model pattern %r -> %r (session-pinned)",
                    model_id,
                    resolved,
                )
                return resolved

        try:
            return await asyncio.wait_for(_resolve_locked(), timeout=timeout_seconds)
        except TimeoutError as exc:
            raise LLMTimeoutError(
                f"Timed out resolving model pattern {model_id!r} after {timeout_seconds}s",
                provider=PROVIDER_ID,
                model=model_id,
                retryable=True,
            ) from exc
        except asyncio.CancelledError:
            # Contract: error-hierarchy:AbortError:MUST:1
            raise AbortError("Request cancelled", provider=PROVIDER_ID) from None

    async def list_models(self, *, filters: Mapping[str, object] | None = None) -> list[ModelInfo]:
        """Return a fresh bound-connection catalog, never cached success.

        None uses immutable configured defaults; an explicit mapping replaces
        them, including {} for all actual SDK IDs. Selection never gates inference.
        SDK auto is returned only when advertised. Errors remain typed and distinct
        from a genuine empty list. The SDK lifecycle and external ownership stay
        with the existing wrapper.
        """
        self._list_models_seq += 1
        list_seq = self._list_models_seq
        try:
            policy = self._model_filters if filters is None else ModelFilters.parse(filters)
            self._inference_discovery_seq += 1
            discovery_seq = self._inference_discovery_seq
            models = await discover_and_map_models(self._client)
        except BaseException:
            if list_seq >= self._advertised_list_seq:
                self._advertised_live_models = ()
                self._advertised_list_seq = list_seq
            raise
        by_id = {model.id: model for model in models}
        selected_ids = policy.select(list(by_id))
        if list_seq >= self._advertised_list_seq:
            self._advertised_live_models = tuple(by_id) if selected_ids else ()
            self._advertised_list_seq = list_seq
        if by_id and discovery_seq >= self._inference_discovered_seq:
            self._inference_discovered_models = tuple(by_id)
            self._inference_discovered_seq = discovery_seq
        return cast(list[ModelInfo], [by_id[model_id] for model_id in selected_ids])

    async def complete(
        self,
        request: ChatRequest,
        **kwargs: Any,
    ) -> ChatResponse:
        """Complete with task-local, payload-free image error diagnostics."""
        from .request_adapter import request_has_images

        image_request = request_has_images(request)
        failure: LLMError | None = None
        with image_error_scope(image_request):
            try:
                return await self._complete(request, **kwargs)
            except LLMError as exc:
                if not image_request:
                    raise
                # Keep classification/retry fields, not the private remote cause.
                # Raise outside the handler so Python cannot reattach its raw
                # context to the outward exception's formatted traceback.
                failure = copy(exc)
                failure.args = (diagnostic_error_message(exc),)
                failure.__cause__ = None
                failure.__context__ = None
                failure.__suppress_context__ = True
        assert failure is not None
        raise failure from None

    async def _complete(
        self,
        request: ChatRequest,
        **kwargs: Any,
    ) -> ChatResponse:
        """Execute completion lifecycle, returning ChatResponse.

        Contract: provider-protocol:complete:MUST:1

        Delegates to:
        - request_adapter module for request conversion
        - observability module for hook emission
        - completion module for SDK execution
        """
        # Convert request using request_adapter module (separation of concerns)
        internal_request = convert_chat_request(
            request,
            default_model=self._effective_default_model,
            options=kwargs,
        )

        # Load configs. Both load before any SDK call: the router runs inside SDK
        # callbacks whose exceptions are swallowed, so a missing file must raise here.
        event_config = load_event_config()
        load_error_config()

        # Effective model: request.model > runtime config > YAML default
        model = internal_request.model or self._effective_default_model

        # Pre-flight: a malformed timeout raises before any event.
        request_timeout = request_timeout_seconds(request)
        # Three-Medium: timeout from YAML config; a per-call request.timeout wins.
        # Contract: provider-protocol:complete:MUST:18
        configured_timeout = (
            request_timeout
            if request_timeout is not None
            else kwargs.get(
                "_timeout_seconds",
                self.config.get("timeout", self._provider_config.defaults["timeout"]),
            )
        )
        timeout_seconds = None if configured_timeout is None else float(configured_timeout)

        # Resolve glob model patterns lazily on first need against live SDK models
        # and pin for the session lifetime. Concrete model IDs pass through untouched
        # with zero extra SDK calls.
        if is_model_pattern(model):
            model = await self._resolve_model_pattern_async(
                model,
                timeout_seconds=timeout_seconds,
            )

        # Contract: provider-protocol:complete:MUST:20. Before the capability
        # gates below, which read the catalog (a cold cache would defer them to the
        # SDK), and bounded by the same effective timeout as the call so a stalled
        # catalog cannot hold it.
        await self.warm_model_metadata(timeout_seconds)

        # Contract: provider-protocol:complete:MUST:11. Layer-1 capability gate.
        # Skip the cache read when no effort was requested to keep the hot path
        # zero-overhead. Cache miss is non-fatal: validate_reasoning_effort
        # applies the provider fallback allowlist and defers per-model policy to
        # errors.yaml:P4. A well-formed caller value the resolved model cannot
        # consume is DROPPED to None with a WARNING (server falls back), symmetric
        # with the MUST:14 operator-default gate; only a malformed value stays fail-loud.
        #
        # Contract: observability:Events:MUST:6. Pre-flight ConfigurationError
        # raised here (malformed value only) is exempt from llm:request/llm:response
        # emission — the SDK was never touched, so the request/response pair
        # invariant does not apply. Caller-bug rejections and capability-mismatch
        # drops are tracked via INFO/WARNING logs and are categorically distinct
        # from in-flight failures (which the 5xx-class llm:response error events cover).
        if not internal_request.reasoning_effort:
            validated_reasoning_effort: str | None = None
        else:
            model_info = self._lookup_copilot_model_info(model)
            validated_reasoning_effort = validate_reasoning_effort(
                internal_request.reasoning_effort,
                model_info,
                model_id=model,
            )

        # Contract: provider-protocol:complete:MUST:14. Provider-level default —
        # when the caller OMITS reasoning_effort and a stored default is configured,
        # resolve it against the per-call model: apply where the model supports it,
        # drop to None where it does not (server falls back), forward-and-defer on
        # cache miss, and raise on a malformed default. Gated on the caller having
        # supplied nothing (falsy ``reasoning_effort`` — ``None`` or empty string;
        # ``CompletionRequest`` does not normalize ``""`` to ``None`` the way the
        # ChatRequest membrane does), so a caller value that MUST:11 dropped for an
        # incapable model does NOT spuriously re-trigger the operator default on the
        # same model (the raw truthy field, not the dropped result, is checked).
        # An explicit ``extended_thinking=False`` also skips the default: the caller
        # asked for no extra thinking on this call (typed effort still wins above).
        if (
            not internal_request.reasoning_effort
            and self._reasoning_effort is not None
            and kwargs.get("extended_thinking") is not False
        ):
            _default_model_info = self._lookup_copilot_model_info(model)
            validated_reasoning_effort = resolve_provider_default_effort(
                self._reasoning_effort,
                _default_model_info,
                model_id=model,
            )

        # Contract: provider-protocol:complete:MUST:13. Provider-level default —
        # when the caller omits context_tier and enable_long_context is on,
        # select "long_context" (caller value wins). Resolved to a transient
        # local; ChatRequest is not mutated. Selects the tier; does not unlock
        # capacity. The effective tier still flows through the MUST:12 gate below.
        requested_context_tier = internal_request.context_tier
        if requested_context_tier is None and self._enable_long_context:
            requested_context_tier = "long_context"

        # Contract: provider-protocol:complete:MUST:12. Static SDK-literal
        # membership gate. There is no per-model capability descriptor for
        # context tier, so this is a pure allowlist check; like MUST:11, a
        # pre-flight ConfigurationError is exempt from llm:request/llm:response
        # emission (observability:Events:MUST:6).
        if requested_context_tier is None:
            validated_context_tier: str | None = None
        else:
            validated_context_tier = validate_context_tier(
                requested_context_tier,
                model_id=model,
            )

        response_schema, format_degradation = response_format_plan(request)

        # Every billed attempt of this call (retries, discarded fake-tool attempt,
        # final answer) lands here and in the session total, so the llm:response cost
        # equals what session.cost gained for the call.
        # Contract: observability:Cost:MUST:4
        call_cost = SessionCost()

        def charge(cost: Decimal | None) -> None:
            call_cost.add(cost)
            if self._add_cost:
                self._add_cost(cost)

        # Create lifecycle context for observability (handles timing)
        # raw=self._raw passes per-instance flag parsed once in __init__
        async with llm_lifecycle(self.coordinator, model, raw=self._raw) as ctx:
            ctx.cost_total = call_cost.total
            # Real SDK path: use client wrapper with STREAMING
            retry_config = self._retry_config

            # Emit llm:request event (contract: observability:Events:MUST:2)
            # Contract: provider-streaming-contract.md — use_streaming config + metadata override
            # self._use_streaming parsed once in __init__ (see _parse_raw_flag) —
            # avoids the bool("false")==True footgun for a string config value.
            _meta = getattr(request, "metadata", None)
            _use_streaming: bool = self._use_streaming
            if isinstance(_meta, dict) and _meta.get("stream") is False:
                # Identity check per contract: `is False` not `==False`
                _use_streaming = False

            # One request_id per complete() call — shared across all retries
            # Contract: provider-streaming-contract.md — all five events share request_id
            request_id = str(uuid.uuid4())

            await ctx.emit_request(
                message_count=len(getattr(request, "messages", [])),
                tool_count=len(internal_request.tools) if internal_request.tools else 0,
                streaming=_use_streaming,
                timeout=timeout_seconds,
                request_id=request_id,
                raw_request=build_request_payload_for_observability(
                    model=model,
                    request=request,
                    internal_request=internal_request,
                ),
            )

            # Initialize accumulator before loop (for type checker)
            # Reset at start of each iteration to prevent content corruption on retry
            accumulator = StreamingAccumulator()

            for attempt in range(retry_config.max_attempts):
                # Bug fix: Reset accumulator for each attempt to prevent corruption
                # If first attempt partially streams then fails, retry must start fresh
                accumulator = StreamingAccumulator()
                try:
                    await self._execute_billed_completion(
                        charge=charge,
                        client=self._client,
                        model=model,
                        prompt=internal_request.prompt,
                        timeout=timeout_seconds,
                        event_config=event_config,
                        accumulator=accumulator,
                        tools=internal_request.tools or None,
                        attachments=internal_request.attachments or None,
                        system_message=internal_request.system_message,
                        max_tokens=internal_request.max_tokens,
                        reasoning_effort=validated_reasoning_effort,
                        context_tier=validated_context_tier,
                        request_id=request_id,
                        use_streaming=_use_streaming,
                        response_schema=response_schema,
                    )
                    break  # Success

                except LLMError as e:
                    if not is_retryable_error(e):
                        await ctx.emit_response_error(
                            error_type=type(e).__name__,
                            error_message=str(e),
                            usage_cost_usd=call_cost.total(),
                        )
                        raise

                    if attempt < retry_config.max_attempts - 1:
                        delay_ms = self._calculate_retry_delay(e, attempt, retry_config)
                        logger.info(
                            "[RETRY] Attempt %d/%d failed: %s. Retrying in %.0fms",
                            attempt + 1,
                            retry_config.max_attempts,
                            diagnostic_error_message(e),
                            delay_ms,
                        )
                        await ctx.emit_retry(
                            attempt=attempt + 1,
                            max_retries=retry_config.max_attempts,
                            delay=delay_ms / 1000,
                            retry_after=get_retry_after(e),
                            error_type=type(e).__name__,
                            error_message=str(e),
                        )
                        await asyncio.sleep(delay_ms / 1000)
                    else:
                        await ctx.emit_response_error(
                            error_type=type(e).__name__,
                            error_message=str(e),
                            usage_cost_usd=call_cost.total(),
                        )
                        raise

                except asyncio.CancelledError:
                    # C-2: asyncio.CancelledError is BaseException (not Exception).
                    # Bare `except Exception` misses it.  Translate to AbortError
                    # so the kernel receives a typed, non-retryable kernel error.
                    # Contract: error-hierarchy:AbortError:MUST:1
                    abort = AbortError("Request cancelled", provider=PROVIDER_ID)
                    await ctx.emit_response_error(
                        error_type=type(abort).__name__,
                        error_message=str(abort),
                        usage_cost_usd=call_cost.total(),
                    )
                    raise abort from None

                except Exception as e:
                    error_config_for_err = load_error_config()
                    translated = translate_sdk_error(
                        e, error_config_for_err, provider=PROVIDER_ID, model=model
                    )

                    if not is_retryable_error(translated):
                        await ctx.emit_response_error(
                            error_type=type(translated).__name__,
                            error_message=str(translated),
                            usage_cost_usd=call_cost.total(),
                        )
                        raise translated from e

                    if attempt < retry_config.max_attempts - 1:
                        delay_ms = self._calculate_retry_delay(translated, attempt, retry_config)
                        logger.info(
                            "[RETRY] Attempt %d/%d failed: %s. Retrying in %.0fms",
                            attempt + 1,
                            retry_config.max_attempts,
                            diagnostic_error_message(translated),
                            delay_ms,
                        )
                        await ctx.emit_retry(
                            attempt=attempt + 1,
                            max_retries=retry_config.max_attempts,
                            delay=delay_ms / 1000,
                            retry_after=get_retry_after(translated),
                            error_type=type(translated).__name__,
                            error_message=str(translated),
                        )
                        await asyncio.sleep(delay_ms / 1000)
                    else:
                        await ctx.emit_response_error(
                            error_type=type(translated).__name__,
                            error_message=str(translated),
                            usage_cost_usd=call_cost.total(),
                        )
                        raise translated from e

            # Fake tool call detection and retry
            ftd_config = load_fake_tool_detection_config()
            tools_available = bool(internal_request.tools)

            for correction_attempt in range(ftd_config.max_correction_attempts):
                should_retry, matched_pattern = should_retry_for_fake_tool_calls(
                    response_text=accumulator.text_content,
                    tool_calls=accumulator.tool_calls,
                    tools_available=tools_available,
                    config=ftd_config,
                )

                if not should_retry:
                    if correction_attempt > 0:
                        log_success(ftd_config, correction_attempt - 1)
                    break

                log_detection(
                    ftd_config,
                    accumulator.text_content,
                    matched_pattern,
                    accumulator.tool_calls,
                )
                log_retry(ftd_config, correction_attempt, ftd_config.max_correction_attempts)

                # The runtime bills the discarded attempt too.
                # Contract: observability:Cost:MUST:3
                discarded_usage = accumulator.to_chat_response().usage
                charge(discarded_usage.cost_usd if discarded_usage else None)

                corrected_prompt = (
                    internal_request.prompt + "\n\n[User]: " + ftd_config.correction_message
                )
                accumulator = StreamingAccumulator()

                try:
                    # Each correction opens a fresh SDK session. It has not seen
                    # the original image, so preserve the original detached blobs.
                    await self._execute_billed_completion(
                        charge=charge,
                        client=self._client,
                        model=model,
                        prompt=corrected_prompt,
                        timeout=timeout_seconds,
                        event_config=event_config,
                        accumulator=accumulator,
                        tools=internal_request.tools or None,
                        attachments=internal_request.attachments or None,
                        system_message=internal_request.system_message,
                        max_tokens=internal_request.max_tokens,
                        # Contract: provider-protocol:complete:MUST:11.
                        # Forward the same validated value the main path used
                        # so reasoning posture is uniform across the turn;
                        # the contract explicitly mandates BOTH call sites.
                        reasoning_effort=validated_reasoning_effort,
                        # Contract: provider-protocol:complete:MUST:12. Same
                        # validated tier on both call sites so the correction
                        # turn runs on the identical context window.
                        context_tier=validated_context_tier,
                        request_id=request_id,
                        use_streaming=_use_streaming,
                        response_schema=response_schema,
                    )
                except asyncio.CancelledError:
                    # C-2: Same guard for the fake-tool correction path.
                    # Contract: error-hierarchy:AbortError:MUST:1
                    abort = AbortError("Request cancelled", provider=PROVIDER_ID)
                    log_exhausted(ftd_config, correction_attempt + 1)
                    await ctx.emit_response_error(
                        error_type=type(abort).__name__,
                        error_message=str(abort),
                        usage_cost_usd=call_cost.total(),
                    )
                    raise abort from None

                except Exception as e:
                    # P1 Fix: Don't silently swallow exception - propagate to caller.
                    # Breaking here would return empty accumulator (silent data loss).
                    # Also emit error event to satisfy observability contract
                    # (llm:response MUST be emitted).
                    #
                    # Contract: error-hierarchy.md — MUST translate SDK errors to kernel errors.
                    # The correction path must use the same error translation as the main path.
                    error_config_for_correction = load_error_config()
                    translated = (
                        e
                        if isinstance(e, LLMError)
                        else translate_sdk_error(
                            e, error_config_for_correction, provider=PROVIDER_ID, model=model
                        )
                    )
                    log_exhausted(ftd_config, correction_attempt + 1)
                    await ctx.emit_response_error(
                        error_type=type(translated).__name__,
                        error_message=str(translated),
                        usage_cost_usd=call_cost.total(),
                    )
                    raise translated from e
            else:
                log_exhausted(ftd_config, ftd_config.max_correction_attempts)

            # Build response and emit success event
            response = accumulator.to_chat_response()
            if format_degradation is not None:
                response.degradation = format_degradation
            response_tool_calls = len(response.tool_calls) if response.tool_calls else 0
            response_cost = response.usage.cost_usd if response.usage else None
            charge(response_cost)
            if response.usage is not None:
                # The call total (retries and discarded attempts included), the
                # same figure as llm:response and session.cost.
                # Contract: observability:Cost:MUST:4
                response.usage.cost_usd = call_cost.total()
            # DEBUG: Log response details before returning to orchestrator
            logger.debug(
                "[COMPLETE] Returning response: finish_reason=%s, tool_calls=%d, "
                "content=%d, text_len=%d",
                response.finish_reason,
                response_tool_calls,
                len(response.content) if response.content else 0,
                len(response.text) if response.text else 0,
            )

            await ctx.emit_response_ok(
                usage_input=response.usage.input_tokens if response.usage else 0,
                usage_output=response.usage.output_tokens if response.usage else 0,
                usage_cache_read=response.usage.cache_read_tokens if response.usage else None,
                usage_cache_write=response.usage.cache_write_tokens if response.usage else None,
                usage_reasoning=response.usage.reasoning_tokens if response.usage else None,
                usage_cost_usd=call_cost.total(),
                finish_reason=response.finish_reason,
                content_blocks=len(response.content) if response.content else 0,
                tool_calls=response_tool_calls,
                sdk_session_id=accumulator.sdk_session_id,
                sdk_pid=accumulator.sdk_pid,
                resolved_model=(response.metadata or {}).get("github_copilot_resolved_model"),
                raw_response=build_response_payload_for_observability(
                    response=response,
                    tool_calls=response_tool_calls,
                ),
            )

        return response

    def _calculate_retry_delay(
        self,
        error: Exception,
        attempt: int,
        config: RetryConfig,
    ) -> float:
        """Calculate retry delay in milliseconds.

        Honors retry_after header if present, otherwise uses exponential backoff.
        Applies overloaded_delay_multiplier for errors that carry delay_multiplier > 1.0
        (set by error translation for overloaded/rate-limited error types per errors.yaml).
        The multiplied delay is capped at max_delay_ms * overloaded_delay_multiplier.

        Contract: behaviors:Retry:MUST:8
        """
        retry_after = get_retry_after(error)
        if retry_after is not None:
            # Server-provided Retry-After takes precedence over all computed delays.
            return retry_after * 1000
        delay_ms = calculate_backoff_delay(
            attempt=attempt,
            base_delay_ms=config.base_delay_ms,
            max_delay_ms=config.max_delay_ms,
            jitter_factor=config.jitter_factor,
        )
        # Apply policy multiplier when error is marked overloaded (delay_multiplier > 1.0).
        # Sentinel set post-construction by translate_sdk_error for mappings with overloaded=True.
        # Cap at max_delay_ms * multiplier: base is already capped by calculate_backoff_delay,
        # so this is equivalent to delay_ms * multiplier with an explicit upper bound.
        if getattr(error, "delay_multiplier", 1.0) > 1.0:
            delay_ms = min(
                delay_ms * config.overloaded_delay_multiplier,
                config.max_delay_ms * config.overloaded_delay_multiplier,
            )
        return delay_ms

    async def warm_model_metadata(
        self, timeout_seconds: float | None, *, at_mount: bool = False
    ) -> None:
        """Load per-model limits from the SDK catalog before the first inference.

        ``get_info()`` and the reasoning-effort gate read these limits
        synchronously, so they report generic fallbacks until something fills the
        in-memory cache. One attempt per provider instance, bounded by the
        completion timeout. A failure is non-fatal: the completion proceeds and
        the existing disk/fallback lookup applies. A failed mount-time attempt
        does not use up the attempt: the first completion tries once more.
        ``list_models()`` stays a fresh, cache-free probe.

        Contract: provider-protocol:complete:MUST:20
        Contract: provider-protocol:mount:MUST:8 (also called from mount())
        """
        if self._model_metadata_attempted or self._copilot_models_cache:
            return
        self._model_metadata_attempted = True
        try:
            models = await asyncio.wait_for(fetch_models(self._client), timeout_seconds)
        except asyncio.CancelledError:
            # A cancelled attempt did not learn anything: let the next call retry.
            # Contract: error-hierarchy:AbortError:MUST:1
            self._model_metadata_attempted = False
            raise AbortError("Request cancelled", provider=PROVIDER_ID) from None
        except Exception as exc:
            from .security_redaction import redact_sensitive_text

            logger.debug("[PROVIDER] Model metadata unavailable: %s", redact_sensitive_text(exc))
            self._model_metadata_attempted = not at_mount
            return
        if models:
            self._copilot_models_cache = models
            self._warmed_live_models = tuple(
                dict.fromkeys(
                    model_id
                    for m in models
                    if isinstance((model_id := getattr(m, "id", None)), str) and model_id
                )
            )

    def _lookup_copilot_model_info(self, model_id: str) -> CopilotModelInfo | None:
        """Resolve the capability descriptor for ``model_id`` without forcing
        a disk read on every ``complete()`` call.

        Lookup order:
        1. In-memory inference capability cache (independent of model listing).
        2. ``read_cache()`` once on first miss; result memoized.

        The in-memory cache lives for the process lifetime. Stale entries
        are non-fatal: a missing model defers final validation to
        ``errors.yaml:P4`` (same error class) after the universal SDK literal
        allowlist check.

        Contract: provider-protocol:complete:MUST:11
        """
        if self._copilot_models_cache is None:
            cached = read_cache()
            if cached is None:
                # Memoize the disk-miss as ``[]`` (NOT ``None``) so subsequent
                # calls in this process avoid redundant disk I/O on the
                # reasoning_effort hot path. The field-level docstring is the
                # contract: ``None`` means "never populated"; ``[]`` means
                # "looked up, nothing there." This negative memoization is a
                # missing-cache-file optimization.
                self._copilot_models_cache = []
                return None
            self._copilot_models_cache = list(cached)
        for info in self._copilot_models_cache:
            if info.id == model_id:
                return info
        return None

    async def _execute_billed_completion(
        self,
        accumulator: StreamingAccumulator,
        charge: Callable[[Decimal | None], None] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run one SDK completion; charge its metered cost whatever the outcome.

        Every API call the runtime meters is billed, including a call that then
        fails or is cancelled. A metered attempt is charged its usage amount; an
        attempt that produced output without a usage report is billed an unknown
        amount; one rejected before any output is unbilled.

        Contract: observability:Cost:MUST:3, observability:Cost:MUST:5
        """
        try:
            await self._execute_sdk_completion(accumulator=accumulator, **kwargs)
        except BaseException:
            charge = charge or self._add_cost
            if charge:
                if accumulator.usage:
                    charge(accumulator.metered_cost_usd)
                elif accumulator.output_started:
                    charge(None)
            raise

    async def _execute_sdk_completion(
        self,
        client: CopilotClientWrapper,
        model: str,
        prompt: str,
        timeout: float | None,
        event_config: EventConfig,
        accumulator: StreamingAccumulator,
        tools: list[Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
        system_message: str | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        context_tier: str | None = None,
        request_id: str | None = None,
        use_streaming: bool = True,
        response_schema: dict[str, Any] | None = None,
    ) -> None:
        """Execute a single SDK completion, draining events to accumulator.

        This is the core SDK interaction pattern extracted for reuse.
        Callers are responsible for error handling (retry vs break).

        Contract: provider-protocol:complete:MUST:1
        Contract: provider-protocol:complete:MUST:2 (tool forwarding)
        Contract: provider-protocol:complete:MUST:8 (attachment forwarding)
        Contract: sdk-protection:ToolCapture:MUST:1,2 (first_turn_only, deduplicate)
        Contract: sdk-protection:Session:MUST:3,4 (explicit_abort, abort_timeout)
        Contract: behaviors:Streaming:MUST:1 (TTFT warning)
        Contract: provider-streaming-contract.md (five-event streaming)
        """
        # Defense-in-depth fail-closed guard: never forward a raw glob pattern to the SDK.
        if is_model_pattern(model):
            raise InvalidRequestError(
                f"Model pattern {model!r} must be resolved before calling the GitHub Copilot SDK.",
                provider=PROVIDER_ID,
                model=model,
                status_code=400,
                retryable=False,
            )
        # DEBUG: Log entry point with key parameters
        logger.debug(
            "[SDK_COMPLETION] Starting: model=%s, prompt_len=%d, timeout=%s, "
            "tools=%d, attachments=%d, idle_events=%s, system_message_len=%d",
            model,
            len(prompt),
            timeout,
            len(tools) if tools else 0,
            len(attachments) if attachments else 0,
            event_config.idle_event_types,
            len(system_message) if system_message else 0,
        )
        # Load SDK protection config for tool capture and session management
        sdk_protection = load_sdk_protection_config()
        # Load streaming config for TTFT warning and bounded queue
        # Contract: behaviors:Streaming:MUST:1, MUST:4
        streaming_config = load_streaming_config()

        async with (
            _image_submission_guard(attachments, model) as submitted,
            asyncio.timeout(timeout),
        ):
            async with client.session(
                model=model,
                tools=tools,
                system_message=system_message,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                context_tier=context_tier,
            ) as sdk_session:
                # Capture SDK session ID for observability correlation
                accumulator.sdk_session_id = sdk_session.session_id
                # Capture SDK subprocess PID for log file correlation
                # Contract: observability:Events:SHOULD:3
                accumulator.sdk_pid = client.copilot_pid

                # Contract: behaviors:Streaming:MUST:4 — bounded queue, drop on full
                event_queue: asyncio.Queue[Any] = asyncio.Queue(
                    maxsize=streaming_config.event_queue_size
                )
                idle_event = asyncio.Event()
                error_holder: list[Exception] = []
                # TTFT tracking state (mutable container for closure)
                # Contract: behaviors:Streaming:MUST:1
                ttft_state: dict[str, Any] = {"checked": False, "start_time": 0.0}
                # Usage holder: captures usage directly to avoid race condition
                # SDK may send assistant.usage AFTER session.idle
                # Contract: streaming-contract:usage:MUST:1
                usage_holder: list[dict[str, Any]] = []

                def drain_events() -> None:
                    """Move every routed event into the accumulator.

                    Runs on every exit, so output the runtime sent before an error or
                    a cancellation still counts as started. Contract: observability:Cost:MUST:3
                    """
                    while not event_queue.empty():
                        sdk_event = event_queue.get_nowait()
                        event_dict: dict[str, Any]
                        if isinstance(sdk_event, dict):
                            event_dict = cast(dict[str, Any], sdk_event)
                        else:
                            event_dict = extract_event_fields(sdk_event)

                        domain_event = translate_event(event_dict, event_config)
                        if domain_event is not None:
                            accumulator.add(domain_event)

                def record_usage() -> None:
                    """Give the accumulator this attempt's usage, summed over its payloads.

                    Runs on every exit, so a metered attempt that then fails or is
                    cancelled is still charged. Contract: observability:Cost:MUST:5
                    """
                    if usage_holder:
                        accumulator.add(
                            DomainEvent(
                                type=DomainEventType.USAGE_UPDATE,
                                data=merge_usage_events(usage_holder),
                            )
                        )

                # Use extracted ToolCaptureHandler for tool capture
                # Contract: sdk-protection:ToolCapture:MUST:1,2
                tool_capture_handler = ToolCaptureHandler(
                    on_capture_complete=idle_event.set,
                    logger_prefix="[provider]",
                    config=sdk_protection.tool_capture,
                )

                # Create per-call streaming context (NOT on self — concurrent calls safe)
                # Contract: provider-streaming-contract.md
                stream_ctx: _StreamingContext | None = None
                consumer_task: asyncio.Task[None] | None = None
                if use_streaming and request_id:
                    stream_ctx = _StreamingContext(request_id=request_id)
                    # Start the ordered consumer BEFORE any SDK events arrive.
                    # The consumer awaits items from stream_ctx._queue sequentially,
                    # guaranteeing block_start → deltas → block_end ordering.
                    consumer_task = asyncio.get_running_loop().create_task(
                        _run_stream_consumer(stream_ctx, self.coordinator),
                        name=f"stream_consumer_{request_id[:8]}",
                    )

                # Create EventRouter for SDK event handling
                # Extracted from inline closure per Comprehensive Review P1.6
                # Contract: streaming-contract:abort-on-capture:MUST:1
                # Contract: behaviors:Streaming:MUST:1,4
                event_handler = EventRouter(
                    queue=event_queue,
                    idle_event=idle_event,
                    error_holder=error_holder,
                    usage_holder=usage_holder,
                    capture_handler=tool_capture_handler,
                    ttft_state=ttft_state,
                    ttft_threshold_ms=streaming_config.ttft_warning_ms,
                    event_config=event_config,
                    stream_ctx=stream_ctx,
                    image_request=image_errors_enabled() or bool(attachments),
                    model=model,
                )

                unsubscribe = sdk_session.on(event_handler)
                # The SDK's public send() acknowledges submission, so pipe failure
                # afterwards may not emit session.error. A separate public ping
                # watcher detects real connection failure without a generation deadline.
                connection_task: asyncio.Task[None] | None = None
                watch_connection = getattr(sdk_session, "wait_for_disconnect", None)
                if iscoroutinefunction(watch_connection):

                    async def watch() -> None:
                        try:
                            await watch_connection()
                        except Exception as exc:
                            if not idle_event.is_set():
                                error_holder.append(exc)
                                idle_event.set()

                    connection_task = asyncio.create_task(watch())
                try:
                    # Record TTFT start time before send
                    # Contract: behaviors:Streaming:MUST:1
                    ttft_state["start_time"] = time.time()
                    # SDK v0.3.0: send(prompt, attachments=...) replaces the
                    # legacy v0.2.x send({"prompt": ...}) dict shape.
                    # Contract: sdk-boundary:ImagePassthrough:MUST:7
                    logger.debug("[SDK_COMPLETION] Sending prompt to SDK session...")
                    submitted["started"] = True
                    # Only a real schema adds the kwarg, so plain sends stay unchanged.
                    send_options: dict[str, Any] = {}
                    if response_schema is not None:
                        send_options["response_schema"] = response_schema
                    await sdk_session.send(prompt, attachments=attachments, **send_options)
                    logger.debug("[SDK_COMPLETION] Prompt sent, waiting for idle_event...")
                    # Await idle_event directly — deadline is enforced by the enclosing
                    # async with asyncio.timeout(timeout): above.
                    # Contract: error-hierarchy:AbortError:MUST:2
                    # MUST NOT use asyncio.wait_for with the same deadline here.
                    # Duplicating the deadline splits cancel ownership: when both timeouts
                    # fire at the same absolute time, asyncio.timeout.__aexit__ may not
                    # hold sole ownership of the CancelledError and falls back to
                    # re-raising it, causing the C-2 guard to misclassify a server timeout
                    # as AbortError("Request cancelled") instead of LLMTimeoutError.
                    # The outer asyncio.timeout is the sole deadline mechanism for all
                    # awaits within _execute_sdk_completion, including this one.
                    await idle_event.wait()
                    logger.debug("[SDK_COMPLETION] idle_event received, draining queue...")

                    if error_holder:
                        # Error path: emit stream_aborted if we already started streaming
                        # Contract: provider-streaming-contract.md — aborted ONLY after partial emit
                        if stream_ctx is not None and stream_ctx.partial_emitted:
                            err = error_holder[0]
                            stream_ctx._put(
                                "llm:stream_aborted",
                                {
                                    "request_id": stream_ctx.request_id,
                                    "error": {
                                        "type": type(err).__name__,
                                        "msg": diagnostic_error_message(err),
                                    },
                                },
                            )
                        if stream_ctx is not None:
                            stream_ctx.signal_done()
                            if consumer_task is not None:
                                await consumer_task
                        raise error_holder[0]

                    # Add captured tools to accumulator FIRST, before draining event_queue
                    # CRITICAL: Must happen BEFORE TURN_COMPLETE sets is_complete=True,
                    # otherwise accumulator.add() will silently drop our tool_calls
                    if tool_capture_handler.captured_tools:
                        for tool in tool_capture_handler.captured_tools:
                            accumulator.add(
                                DomainEvent(
                                    type=DomainEventType.TOOL_CALL,
                                    data=tool,
                                )
                            )
                        logger.debug(
                            "[provider] Added %d captured tools to accumulator",
                            len(tool_capture_handler.captured_tools),
                        )

                        # Explicit abort after tool capture
                        # Contract: sdk-protection:Session:MUST:3,4
                        if sdk_protection.session.explicit_abort:
                            try:
                                await asyncio.wait_for(
                                    sdk_session.abort(),
                                    timeout=sdk_protection.session.abort_timeout_seconds,
                                )
                                logger.debug("[provider] Session aborted after tool capture")
                            except TimeoutError:
                                logger.warning(
                                    "[provider] Session abort timed out after %.1fs",
                                    sdk_protection.session.abort_timeout_seconds,
                                )
                            except Exception as e:
                                # Abort failure is non-critical - log and continue
                                from .security_redaction import redact_sensitive_text

                                logger.debug(
                                    "[provider] Session abort failed (non-critical): %s",
                                    redact_sensitive_text(e),
                                )

                    # Now drain remaining events (including TURN_COMPLETE)
                    drain_events()

                    # Usage can arrive after session.idle and one send can carry several
                    # payloads; the router's holder is merged once on exit (see finally).
                    # Contract: streaming-contract:usage:MUST:1, MUST:7
                    # DEBUG: Log completion summary
                    logger.debug(
                        "[SDK_COMPLETION] Complete: text_len=%d, tool_calls=%d, finish_reason=%s",
                        len(accumulator.text_content),
                        len(accumulator.tool_calls),
                        accumulator.finish_reason,
                    )
                    # Success path: close open block, flush consumer
                    # Contract: provider-streaming-contract.md — block_end before flush
                    if stream_ctx is not None:
                        stream_ctx.close_current_block()
                        stream_ctx.signal_done()
                        if consumer_task is not None:
                            await consumer_task
                except asyncio.CancelledError:
                    # User cancellation and explicit caller deadlines terminate
                    # native work too; cleanup bounds do not limit healthy generation.
                    try:
                        await asyncio.wait_for(
                            sdk_session.abort(),
                            timeout=sdk_protection.session.abort_timeout_seconds,
                        )
                    except Exception:
                        logger.debug("[provider] Abort during cancellation failed; disconnecting")
                    raise
                finally:
                    record_usage()
                    # Cost accounting must never replace the original error.
                    with suppress(Exception):
                        if not accumulator.tool_calls:
                            for tool in tool_capture_handler.captured_tools:
                                accumulator.add(
                                    DomainEvent(type=DomainEventType.TOOL_CALL, data=tool)
                                )
                        drain_events()
                    unsubscribe()
                    for task in (connection_task, consumer_task):
                        if task is not None:
                            task.cancel()
                            with suppress(asyncio.CancelledError):
                                await task

    # =========================================================================
    # Progressive Streaming Emission
    # Contract: streaming-contract:ProgressiveStreaming:SHOULD:1-4
    # =========================================================================

    def _emit_streaming_content(
        self,
        content: Any,
    ) -> None:
        """Emit streaming content for real-time UI updates.

        Fire-and-forget pattern: creates async task, doesn't block.
        Contract: streaming-contract:ProgressiveStreaming:SHOULD:1-4

        Args:
            content: Content block to emit (TextContent, ThinkingContent, ToolCallContent)
        """
        # SHOULD:4 — gracefully skip when no coordinator or hooks
        if not self.coordinator or not hasattr(self.coordinator, "hooks"):
            return

        # SHOULD:2 — fire-and-forget async emission
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(
                self._emit_content_async(content),
                name=f"emit_content_{id(content)}",
            )
            # SHOULD:3 — track pending tasks for cleanup
            self._pending_emit_tasks.add(task)
            task.add_done_callback(self._pending_emit_tasks.discard)
            # Handle errors silently to avoid blocking
            task.add_done_callback(self._handle_emit_task_exception)
        except RuntimeError:
            # No running loop - skip emission
            logger.debug("[PROVIDER] No running event loop for streaming emission")

    async def _emit_content_async(self, content: Any) -> None:
        """Async helper to emit content through hooks.

        Contract: streaming-contract:ProgressiveStreaming:SHOULD:1
        """
        # Guard against None coordinator (shouldn't happen due to _emit_streaming_content check)
        if self.coordinator is None:
            return
        try:
            # Serialize content to JSON-compatible dict
            # TextContent/ThinkingContent from amplifier_core have __dict__ with enum fields
            content_data: dict[str, Any]
            if hasattr(content, "__dict__"):
                content_data = {}
                content_vars = cast(dict[str, Any], vars(content))
                for k, v in content_vars.items():
                    # Convert enums to their value for JSON serialization
                    if hasattr(v, "value"):
                        content_data[k] = v.value
                    else:
                        content_data[k] = v
            else:
                content_data = {"value": content}

            await self.coordinator.hooks.emit(
                "llm:content_block",
                {
                    "provider": self.name,
                    "content": content_data,
                },
            )
        except Exception as e:
            from .security_redaction import redact_sensitive_text

            logger.debug("[PROVIDER] Content emit failed: %s", redact_sensitive_text(e))

    def _handle_emit_task_exception(self, task: asyncio.Task[Any]) -> None:
        """Handle exceptions from emit tasks silently.

        Prevents unhandled task exception warnings while still logging.
        """
        if task.cancelled():
            return
        exc = task.exception()
        if exc:
            from .security_redaction import redact_sensitive_text

            logger.debug("[PROVIDER] Emit task failed: %s", redact_sensitive_text(exc))

    async def cancel_emit_tasks(self) -> None:
        """Cancel and await all pending background emit tasks.

        Contract: streaming-contract:ProgressiveStreaming:SHOULD:3

        Separates task cancellation from client close so that mount() cleanup
        can cancel tasks without prematurely closing the shared client.
        """
        tasks_to_cancel = [t for t in self._pending_emit_tasks if not t.done()]
        for task in tasks_to_cancel:
            task.cancel()
        if tasks_to_cancel:
            # Bounded: cancelling a task is a REQUEST, not a guarantee. A task
            # that swallows CancelledError (or is blocked in a shielded await)
            # never completes, and this gather is on the mount()-cleanup path
            # -- so an unbounded drain hangs session cleanup exactly like an
            # unclosable client does. Abandon the stragglers and move on.
            # Contract: sdk-protection:Subprocess:MUST:8
            drain_timeout = load_sdk_protection_config().sdk.close_timeout_seconds
            try:
                await asyncio.wait_for(
                    asyncio.shield(asyncio.gather(*tasks_to_cancel, return_exceptions=True)),
                    timeout=drain_timeout,
                )
            except TimeoutError:
                logger.warning(
                    "[PROVIDER] %d emit task(s) did not finish cancelling "
                    "within %.1fs; abandoning them. Raise "
                    "'sdk.close_timeout_seconds' if a slow drain is expected.",
                    sum(1 for t in tasks_to_cancel if not t.done()),
                    drain_timeout,
                )
        self._pending_emit_tasks.clear()

    async def close(self) -> None:
        """Clean up provider resources.

        Contract: provider-protocol:close:MUST:1 — must clean up SDK resources
        Contract: sdk-boundary.md — provider must clean up SDK resources on close
        Contract: streaming-contract:ProgressiveStreaming:SHOULD:3 — clean up emit tasks

        Delegates to client.close() for SDK resource cleanup.
        Safe to call multiple times (idempotent).
        """
        await self.cancel_emit_tasks()

        if hasattr(self, "_client") and self._client:
            await self._client.close()

    def parse_tool_calls(self, response: ChatResponse) -> list[ToolCall]:
        """Extract tool calls from response.

        Contract: provider-protocol:parse_tool_calls:MUST:1 through MUST:4

        M-1 Fix: Type signature now matches kernel contract (ChatResponse).
        The underlying tool_parsing module uses defensive getattr() so it
        works with any response-like object, but the Provider interface
        is contract-compliant.

        Delegates to tool_parsing module.
        """
        return parse_tool_calls(response)
