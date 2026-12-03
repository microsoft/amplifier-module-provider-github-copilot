"""Event Router Module.

Extracted from provider.py per Comprehensive Code Review P1.6.
Handles SDK event routing with 5 concerns:
1. Idle detection
2. Error handling
3. Usage capture
4. Tool capture
5. Streaming emission

Contract: streaming-contract:abort-on-capture:MUST:1
Contract: behaviors:Streaming:MUST:1,4
Contract: streaming-contract:ProgressiveStreaming:SHOULD:1
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from .sdk_adapter import (
    ToolCaptureHandler,
    extract_event_type,
    extract_usage_data,
    is_error_event,
    is_idle_event,
    is_usage_event,
)

if TYPE_CHECKING:
    from .provider import _StreamingContext
    from .streaming import EventConfig

logger = logging.getLogger(__name__)


def _extract_delta_text(sdk_event: Any) -> str | None:
    """Extract text delta from an SDK streaming event.

    Contract: streaming-contract:ProgressiveStreaming:SHOULD:1

    Handles SDK v0.3.0 nested data structure:
    - event.data.delta_content for text deltas (object-style SDK events)
    - event["data"]["delta_content"] for dict-style events (tests and some SDK variants)
    - Direct string content as fallback

    Args:
        sdk_event: SDK SessionEvent object or dict

    Returns:
        Extracted text delta or None if not found
    """
    # Try nested data structure first (SDK v0.3.0 object-style)
    sdk_data = getattr(sdk_event, "data", None)
    if sdk_data is None and isinstance(sdk_event, dict):
        # Also handle dict-style events (used in tests and some SDK variants)
        sdk_data = sdk_event.get("data")  # type: ignore[union-attr]
    if sdk_data is not None:
        # Try attribute access (SDK objects)
        delta_content = getattr(sdk_data, "delta_content", None)
        if delta_content is None and isinstance(sdk_data, dict):
            # Also handle dict-style nested data
            delta_content = sdk_data.get("delta_content")  # type: ignore[union-attr]
        if delta_content and isinstance(delta_content, str):
            return delta_content

    # Fallback: check direct delta_content attribute
    delta_content = getattr(sdk_event, "delta_content", None)
    if delta_content is None and isinstance(sdk_event, dict):
        delta_content = sdk_event.get("delta_content")  # type: ignore[union-attr]
    if delta_content and isinstance(delta_content, str):
        return delta_content

    return None


class EventRouter:
    """Routes SDK events to appropriate handlers.

    Extracted from provider.py closure to improve code organization.
    Implements __call__ to be used as sdk_session.on() callback.

    Contract: streaming-contract:abort-on-capture:MUST:1
    Contract: behaviors:Streaming:MUST:1 (TTFT warning)
    Contract: behaviors:Streaming:MUST:4 (bounded queue, drop on full)
    """

    def __init__(
        self,
        *,
        queue: asyncio.Queue[Any],
        idle_event: asyncio.Event,
        error_holder: list[Exception],
        usage_holder: list[dict[str, Any]],
        capture_handler: ToolCaptureHandler,
        ttft_state: dict[str, Any],
        ttft_threshold_ms: int,
        event_config: EventConfig,
        emit_streaming_content: Callable[[Any], None] | None = None,
        stream_ctx: _StreamingContext | None = None,
        image_request: bool = False,
        model: str | None = None,
    ) -> None:
        """Initialize event router with all required dependencies.

        Args:
            queue: Bounded async queue for event processing
            idle_event: Event signaling session idle/completion
            error_holder: List to capture session errors
            usage_holder: List to capture usage data
            capture_handler: Tool capture handler instance
            ttft_state: Mutable dict for TTFT tracking
            ttft_threshold_ms: TTFT warning threshold
            event_config: Event classification config
            emit_streaming_content: Deprecated legacy callback. Prefer stream_ctx.
            stream_ctx: Per-call streaming context for the five-event contract.
                        If provided, stream events are routed here. If None, falls
                        back to emit_streaming_content (legacy path).
        """
        self._queue = queue
        self._idle = idle_event
        self._errors = error_holder
        self._usage = usage_holder
        self._capture_handler = capture_handler
        self._ttft = ttft_state
        self._ttft_threshold_ms = ttft_threshold_ms
        self._config = event_config
        self._emit_streaming = emit_streaming_content
        self._stream_ctx = stream_ctx
        self._image_request = image_request
        self._model = model

    def __call__(self, sdk_event: Any) -> None:
        """Handle incoming SDK event.

        This is the main entry point, called by sdk_session.on().
        Processes events in order of priority:
        1. Usage capture (race condition fix)
        2. Idle detection
        3. Error handling (CRITICAL)
        4. Tool capture (CRITICAL)
        5. Stream queueing (best-effort)
        6. TTFT check
        7. Progressive streaming

        Contract: streaming-contract:abort-on-capture:MUST:1
        Contract: behaviors:Streaming:MUST:4 (bounded queue, drop on full)
        """
        event_type = extract_event_type(sdk_event)

        # Classify event
        is_idle = is_idle_event(event_type, idle_events=self._config.idle_event_types)
        is_err = is_error_event(event_type, error_events=self._config.error_event_types)
        is_usage = is_usage_event(event_type, usage_events=self._config.usage_event_types)

        logger.debug(
            "[EVENT_ROUTER] type=%s, is_idle=%s, is_error=%s, is_usage=%s",
            event_type,
            is_idle,
            is_err,
            is_usage,
        )

        # 1. Capture usage immediately to avoid race condition
        # SDK sends assistant.usage AFTER session.idle in some cases
        # Contract: streaming-contract:usage:MUST:1, MUST:7 (every payload is kept)
        if is_usage:
            usage_data = extract_usage_data(sdk_event)
            if usage_data:  # pragma: no branch — usage events always have data
                self._usage.append(usage_data)
            # The holder is the only owner of usage: a queued copy would replace
            # the merged total when the queue is drained after it.
            return

        # 2. Idle detection
        if is_idle:
            logger.debug("[EVENT_ROUTER] IDLE DETECTED - setting idle_event")
            self._idle.set()

        # ═══════════════════════════════════════════════════════════════
        # CRITICAL PATH: Process errors and tool capture BEFORE queue
        # These MUST NOT be lost even if streaming queue overflows.
        # Contract: streaming-contract:abort-on-capture:MUST:1
        # ═══════════════════════════════════════════════════════════════

        # 3. Error handling (CRITICAL - must not be skipped)
        if is_err:
            self._handle_error(sdk_event)
            return  # Error events handled separately - don't queue (prevents orphan)

        # 4. Tool capture (CRITICAL - must not be skipped)
        # P2 Fix: Exclude usage events — they don't contain tool data.
        if not is_idle and not is_err and not is_usage:
            self._capture_handler.on_event(sdk_event)

        # ═══════════════════════════════════════════════════════════════
        # STREAMING PATH: Best-effort queue for progressive UI updates
        # OK to drop deltas if queue full - final response has complete text
        # Contract: behaviors:Streaming:MUST:4 (bounded queue, drop on full)
        # ═══════════════════════════════════════════════════════════════

        # 5. Queue event for processing
        try:
            self._queue.put_nowait(sdk_event)
        except asyncio.QueueFull:
            # Defensive: queue size is bounded, but overflow rare in practice
            logger.debug(
                "[STREAMING] Event queue full, dropping delta: %s",
                event_type,
            )
            return  # Skip streaming emission, but critical path already done

        # 6. TTFT check on first content event
        if event_type:
            self._check_ttft(event_type)

        # 7. Progressive streaming
        if event_type:
            self._emit_progressive_content(event_type, sdk_event)

    def _handle_error(self, sdk_event: Any) -> None:
        """Extract and record error from SDK event.

        Contract: behaviors:Logging:MUST:4 — redact sensitive data at source

        Note: SDK sends error EVENTS, not exceptions. We extract the message
        and wrap in Exception. The provider.py catch block translates this
        via translate_sdk_error() which pattern-matches the message to determine
        the appropriate kernel error type (e.g., ProviderUnavailableError).

        A-02 Review: Using generic Exception is intentional - we don't have an
        original SDK exception to preserve, only an event payload with a message.

        H-1 Fix: SDK error messages may contain tokens, credentials, or prompt
        fragments. Defense-in-depth requires redaction at SOURCE (here), not
        just the SINK (translate_sdk_error). If anyone calls str(error_holder[0])
        before translation, the message is already safe.
        """
        from .security_redaction import redact_sensitive_text

        logger.debug("[EVENT_ROUTER] ERROR DETECTED - setting idle_event")
        sdk_event_str = str(sdk_event)

        data: Any
        if isinstance(sdk_event, dict):
            typed_evt = cast(dict[str, Any], sdk_event)
            data = typed_evt.get("data")
        else:  # the SDK delivers a SessionEvent object; dicts come from recorded payloads
            data = getattr(sdk_event, "data", None)

        error_msg: str
        status_code: Any = None
        if data is None:
            error_msg = sdk_event_str
        elif isinstance(data, dict):
            typed_data = cast(dict[str, Any], data)
            msg_val = typed_data.get("message")
            error_msg = str(msg_val) if msg_val is not None else sdk_event_str
            status_code = typed_data.get("status_code")
        else:  # SessionErrorData object (status_code, error_code)
            error_msg = str(getattr(data, "message", sdk_event_str))
            status_code = getattr(data, "status_code", None)

        # H-1 Fix: Redact sensitive data before storing in error_holder
        # Contract: behaviors:Logging:MUST:4,7,8,9,10
        if self._image_request:
            # SDK callbacks may run in the long-lived RPC reader's context,
            # not the caller task's ContextVar scope. Classify before omission.
            from .error_translation import load_error_config, translate_sdk_error
            from .security_redaction import image_error_scope

            raw = Exception(error_msg)
            raw.status_code = status_code  # type: ignore[attr-defined]
            with image_error_scope(True):
                err = translate_sdk_error(raw, load_error_config(), model=self._model)
        else:
            safe_error_msg = redact_sensitive_text(error_msg)
            err = Exception(f"Session error: {safe_error_msg}")
            err.status_code = status_code  # type: ignore[attr-defined]
        self._errors.append(err)
        self._idle.set()

    def _check_ttft(self, event_type: str) -> None:
        """Check time to first token and warn if slow.

        Contract: behaviors:Streaming:MUST:1
        """
        if self._ttft["checked"]:
            return

        if event_type in self._config.content_event_types:
            self._ttft["checked"] = True
            elapsed_ms = (time.time() - self._ttft["start_time"]) * 1000
            if elapsed_ms > self._ttft_threshold_ms:
                logger.warning(
                    "[TTFT] Slow time to first token: %.0fms (threshold: %dms)",
                    elapsed_ms,
                    self._ttft_threshold_ms,
                )

    def _emit_progressive_content(self, event_type: str, sdk_event: Any) -> None:
        """Emit content deltas for real-time UI updates.

        Contract: streaming-contract:ProgressiveStreaming:SHOULD:1
        Contract: provider-streaming-contract.md (five-event contract)

        When stream_ctx is set, routes through the per-call _StreamingContext queue
        which guarantees block_start -> deltas -> block_end ordering via a single
        async consumer. When stream_ctx is None (non-streaming path or legacy tests),
        falls back to the emit_streaming_content callback if available.
        """
        if self._stream_ctx is not None:
            # New five-event contract path: put events into the ordered queue
            if event_type in self._config.text_content_types:
                delta_text = _extract_delta_text(sdk_event)
                if delta_text:
                    self._stream_ctx.handle_delta(delta_text, "text")
            elif event_type in self._config.thinking_content_types:
                delta_text = _extract_delta_text(sdk_event)
                if delta_text:
                    self._stream_ctx.handle_delta(delta_text, "thinking")
        elif self._emit_streaming is not None:
            # Legacy path: kept for backward compat with existing tests
            if event_type in self._config.text_content_types:
                delta_text = _extract_delta_text(sdk_event)
                if delta_text:
                    from amplifier_core import TextContent

                    self._emit_streaming(TextContent(text=delta_text))
            elif event_type in self._config.thinking_content_types:  # pragma: no cover
                # Thinking content only emitted by models with extended thinking
                delta_text = _extract_delta_text(sdk_event)
                if delta_text:
                    from amplifier_core import ThinkingContent

                    self._emit_streaming(ThinkingContent(text=delta_text))
