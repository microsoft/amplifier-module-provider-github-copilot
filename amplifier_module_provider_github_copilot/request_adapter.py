"""Request adapter for ChatRequest to CompletionRequest conversion.

Contract: provider-protocol:complete:MUST:1

This module handles the adaptation of Amplifier kernel ChatRequest
to internal CompletionRequest, preserving multi-turn context fidelity.

Separation of Concerns:
- Provider (provider.py) orchestrates the completion lifecycle
- This module handles request transformation (domain logic)
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping
from enum import Enum
from types import SimpleNamespace
from typing import Any, assert_never, cast

from amplifier_core import Degradation

# Single canonical import for ConfigurationError. Convention from config_loader.py
# / models.py / streaming.py: top-level only, never re-imported in function bodies.
from ._compat import ConfigurationError
from ._identity import PROVIDER_ID

# Contract: sdk-boundary:Membrane:MUST:1 — import from sdk_adapter package, not submodules
from .sdk_adapter import (
    CompletionRequest,
    CopilotModelInfo,
    convert_image_block_to_blob_attachment,
    extract_attachments_from_chat_request,
)
from .security_redaction import redact_sensitive_text

logger = logging.getLogger(__name__)

# Provider reasoning-effort levels in ascending intensity order. Single source
# of truth shared by the request-path fallback allowlist below and the
# provider's reasoning_effort ConfigField choices (kept in sync by
# test_reasoning_effort_choices_match_levels). The SDK's ReasoningEffort is an
# open str alias (v1.0.35), so this tuple is the provider's own static set and
# also covers "none", which the live list_models endpoint advertises.
REASONING_EFFORT_LEVELS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh", "max")

# Fallback allowlist used when the resolved CopilotModelInfo is unavailable
# (cache miss / unknown model). Membership mirrors REASONING_EFFORT_LEVELS.
_REASONING_EFFORT_FALLBACK_ALLOWLIST: frozenset[str] = frozenset(REASONING_EFFORT_LEVELS)

# Static allowlist for context_tier. Mirrors the public SDK annotation
# ``copilot.session.ContextTier = typing.Literal["default", "long_context"]``
# (verified against installed microsoft-copilot-sdk 2.0.6). Unlike reasoning_effort
# there is NO per-model capability descriptor, so this membership set is the only
# validation possible. Evergreen note: if the SDK Literal grows a tier, update
# this frozenset — pinned by test_context_tier.TestSDKSourceShape.
_CONTEXT_TIER_ALLOWLIST: frozenset[str] = frozenset({"default", "long_context"})

# Echo-redaction guard for ConfigurationError messages. Rejected values are
# rendered verbatim only if they match this token shape; anything else is
# replaced with "<redacted; len=N>". The pattern excludes every known
# credential shape (uppercase, hyphens, dots, '/', '=', '+', '%' all fail),
# so machine secrets cannot leak through error reflection. Digits are allowed
# inside the token to admit lowercase alphanumeric level tokens without
# false-redacting them; a leading digit is still rejected so PEM-style and
# numeric-prefix secrets are out. Human passphrases that happen to fit are
# out of scope: ChatRequest.reasoning_effort is typed str | None at the
# kernel boundary, so routing a secret through it is a caller bug.
# Anchored with \A...\Z (not ^...$) so a trailing newline cannot slip past the
# gate: Python's $ also matches just before a final '\n', which would let a
# token like "low\n" pass; \Z matches only the absolute end of the string.
_REASONING_EFFORT_TOKEN_RE = re.compile(r"\A[a-z][a-z0-9_]{0,15}\Z")

# Pattern matching synthetic role-marker format in user-controlled content.
# Matches [WORD] where WORD is 2+ uppercase letters/underscores.
# Contract: behaviors:Security:MUST:1 — OWASP A03: Injection prevention
_ROLE_INJECTION_PATTERN = re.compile(r"\[([A-Z][A-Z_]{1,})\]")

# Text inserted into synthetic tool-result messages when repair is needed.
# Verified safe: contains no uppercase bracket sequences ([WORD]) so
# _sanitize_content_for_injection is a clean no-op on this string.
_TOOL_SEQUENCE_REPAIR_MESSAGE = (
    "Tool result unavailable — the result for this tool call was lost. "
    "Please acknowledge this and continue."
)

# The SDK delivers the whole serialized conversation as one user message. Without
# this framing, models read the leading user request as the live instruction and
# repeat tool calls whose results are already in the history.
# Contract: provider-protocol:complete:MUST:15
HISTORY_PREAMBLE = (
    "The conversation so far follows, one block per message, each block starting "
    "with a role marker. Tool Call entries are tool calls you already made, and "
    "Tool Result entries are their completed results. Continue the conversation "
    "as the assistant from the last block."
)

_HISTORY_ROLES: frozenset[str] = frozenset({"assistant", "tool"})

_SUPPORTED_MESSAGE_ROLES: frozenset[str] = frozenset(
    {"user", "assistant", "system", "developer", "tool"}
)


def _sanitize_content_for_injection(text: str) -> str:
    """Escape role-marker sequences in user-controlled text.

    Prevents prompt injection via synthetic role delimiters such as
    [USER], [ASSISTANT], [SYSTEM]. Escapes [WORD] → \\[WORD\\] so
    the LLM does not interpret the sequence as a role boundary.

    Content is preserved — only the brackets are escaped.

    Contract: behaviors:Security:MUST:1
    """
    return _ROLE_INJECTION_PATTERN.sub(r"\\[\1\\]", text)


def _message_value(message: Any, key: str, default: Any = None) -> Any:
    """Read a message field without treating dicts as attribute-bearing objects."""
    if isinstance(message, dict):
        return message.get(key, default)
    return getattr(message, key, default)


def _message_role(message: Any) -> str:
    """Return a documented message role or fail before creating a prompt boundary."""
    role = _message_value(message, "role", "user")
    if not isinstance(role, str) or role not in _SUPPORTED_MESSAGE_ROLES:
        raise ConfigurationError("Unsupported message role.", provider=PROVIDER_ID)
    return role


def _tool_call_id(block: Any) -> Any:
    """Return an accepted content or field tool-call ID."""
    return _message_value(block, "id") or _message_value(block, "tool_call_id")


def _tool_result_id(block: Any) -> Any:
    """Return an accepted result-block tool-call ID."""
    return _message_value(block, "tool_call_id")


def _content_tool_result_ids(content: Any) -> set[str]:
    """Return IDs represented by supported tool-result content blocks."""
    blocks = content if isinstance(content, list) else [content]
    result_ids: set[str] = set()
    for block in blocks:
        if _message_value(block, "type") != "tool_result":
            continue
        result_id = _tool_result_id(block)
        if result_id:
            result_ids.add(str(result_id))
    return result_ids


def _validate_enclosing_tool_result_id(content: Any, enclosing_id: Any) -> None:
    """Reject a message-level result ID that conflicts with a result content block."""
    if not enclosing_id:
        return
    content_result_ids = _content_tool_result_ids(content)
    if content_result_ids and content_result_ids != {str(enclosing_id)}:
        raise ConfigurationError("Conflicting tool result IDs in message.", provider=PROVIDER_ID)


def _format_tool_result(tool_call_id: Any, output: str) -> str:
    """Serialize a string-content tool result with its enclosing-message correlation."""
    sanitized_id = _sanitize_content_for_injection(str(tool_call_id))
    sanitized_output = _sanitize_content_for_injection(output)
    return f"[Tool Result (id={sanitized_id}): {sanitized_output}]"


__all__ = [
    "convert_chat_request",
    "extract_prompt_from_chat_request",
    "extract_system_message",
    "build_request_payload_for_observability",
    "build_response_payload_for_observability",
    # Private exports for backward compatibility with tests
    "_extract_message_content",
    "_extract_content_block",
]


def _repair_tool_sequence(
    messages: list[Any],
) -> tuple[list[Any], int]:
    """Detect and repair malformed tool sequences by inserting synthetic results.

    Scans assistant messages for tool_call blocks that have no corresponding
    tool_result in any subsequent message. For each unmatched call, inserts a
    synthetic user message containing a tool_result block immediately after the
    offending assistant message. Returns a new list; original is not mutated.

    Detection is scoped to the current message list only (stateless). No
    cross-request state is needed because repair operates on a local copy.

    SDK kernel result format: role='tool' Message with tool_call_id attribute.
    Each Message.tool_call_id identifies the specific ToolCallBlock it answers.
    This is the Amplifier canonical format (verified: sessions 5fc69faf, 39ad7e88).

    Contract: provider-protocol:complete:MUST:9

    Args:
        messages: Ordered message list from the incoming ChatRequest.

    Returns:
        (repaired_messages, repair_count) — repaired list and number of
        synthetic results inserted. repair_count == 0 means no repair needed.
    """
    # Phase 1: collect call IDs (with source msg_index) and result IDs.
    # Content calls are canonical over field duplicates; each accepted ID is
    # represented exactly once in first-seen order.
    tool_calls: dict[str, int] = {}
    unnamed_calls: list[int] = []
    tool_result_ids: set[str] = set()

    for idx, msg in enumerate(messages):
        role = _message_role(msg)
        content = _message_value(msg, "content")

        # SDK kernel format: role='tool' Message carries a single tool result.
        # The tool_call_id is on the Message itself, not in content blocks.
        if role == "tool":
            result_id = _message_value(msg, "tool_call_id")
            _validate_enclosing_tool_result_id(content, result_id)
            if result_id:
                tool_result_ids.add(str(result_id))

        # Supported result blocks correlate their own IDs, including legacy
        # user-role result messages. Never recover metadata from string content.
        tool_result_ids.update(_content_tool_result_ids(content))

        if role != "assistant":
            continue

        content_call_ids = _content_tool_call_ids(content)
        blocks = content if isinstance(content, list) else []
        for block in blocks:
            if _message_value(block, "type") != "tool_call":
                continue
            call_id = _tool_call_id(block)
            if call_id:
                tool_calls.setdefault(str(call_id), idx)
            else:
                unnamed_calls.append(idx)

        field_calls = _message_value(msg, "tool_calls")
        if not isinstance(field_calls, list):
            continue
        for call in field_calls:
            call_id = _tool_call_id(call)
            if call_id and str(call_id) not in content_call_ids:
                tool_calls.setdefault(str(call_id), idx)

    # Phase 2: group unmatched calls by their source assistant message index.
    missing_by_idx: dict[int, list[str | None]] = {}
    for call_id, msg_idx in tool_calls.items():
        if call_id not in tool_result_ids:
            missing_by_idx.setdefault(msg_idx, []).append(call_id)
    for msg_idx in unnamed_calls:
        missing_by_idx.setdefault(msg_idx, []).append(None)

    if not missing_by_idx:
        return list(messages), 0

    # Phase 3: insert synthetic results in reverse index order so earlier
    # insertions don't shift the indices of later ones.
    repaired = list(messages)
    repair_count = 0

    for msg_idx in sorted(missing_by_idx.keys(), reverse=True):
        synthetic_blocks = [
            {"type": "tool_result", "tool_call_id": cid, "output": _TOOL_SEQUENCE_REPAIR_MESSAGE}
            if cid
            else {"type": "tool_result", "output": _TOOL_SEQUENCE_REPAIR_MESSAGE}
            for cid in missing_by_idx[msg_idx]
        ]
        repair_count += len(synthetic_blocks)
        repaired.insert(
            msg_idx + 1,
            SimpleNamespace(role="user", content=synthetic_blocks),
        )

    return repaired, repair_count


def request_timeout_seconds(request: Any) -> float | None:
    """Per-call deadline from ``ChatRequest.timeout``; None when not set.

    A number that cannot be a deadline (<= 0, not finite) is a caller bug and
    raises, symmetric with the other pre-flight request checks. A non-number is
    treated as unset (the typed field already rejects it).

    Contract: provider-protocol:complete:MUST:18
    """
    timeout = getattr(request, "timeout", None)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        return None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ConfigurationError(
            "timeout must be a positive, finite number of seconds.",
            provider=PROVIDER_ID,
        )
    return float(timeout)


def response_format_plan(request: Any) -> tuple[dict[str, Any] | None, Degradation | None]:
    """Map ``ChatRequest.response_format`` to the SDK per-send schema.

    Returns ``(schema, degradation)``. A JSON-schema format is enforced through
    the schema. JSON-object mode carries no schema, so it cannot be enforced:
    the call runs as plain text and the response is marked degraded. Text or
    unset needs nothing.

    Contract: provider-protocol:complete:MUST:19
    """
    response_format = getattr(request, "response_format", None)
    kind = getattr(response_format, "type", None)
    if kind == "json_schema":
        schema = getattr(response_format, "json_schema", None)
        if isinstance(schema, dict) and schema:
            return cast(dict[str, Any], schema), None
        kind = "json_schema (empty)"
    if kind in ("json", "json_schema (empty)"):
        return None, Degradation(
            requested=str(kind),
            actual="text",
            reason="Copilot SDK enforces only a JSON schema; output format is not guaranteed.",
        )
    return None, None


def _tool_choice_is_none(tool_choice: Any) -> bool:
    """True when ChatRequest.tool_choice asks for a tool-free turn."""
    if isinstance(tool_choice, dict):
        tool_choice = tool_choice.get("type")
    return tool_choice == "none"


def _str_option(options: Mapping[str, Any], key: str) -> str | None:
    """Non-empty string option, else None."""
    value = options.get(key)
    return value if isinstance(value, str) and value else None


def convert_chat_request(
    request: Any,
    *,
    default_model: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> CompletionRequest:
    """Convert kernel ChatRequest to internal CompletionRequest.

    Contract: provider-protocol:complete:MUST:1
    Contract: provider-protocol:complete:MUST:7 — Extract images from last user message
    Contract: provider-protocol:complete:MUST:8 — Include attachments in request
    Contract: provider-protocol:complete:MUST:9 — Repair malformed tool sequences
    Contract: provider-protocol:complete:MUST:17 — public complete() kwargs

    Args:
        request: Kernel ChatRequest (or CompletionRequest passthrough).
        default_model: Default model to use if not specified in request.
        options: Public ``complete()`` kwargs (``model``, ``reasoning_effort``,
            ``extended_thinking``). A typed request field wins when also set.

    Returns:
        CompletionRequest suitable for SDK execution.
    """
    # Passthrough if already CompletionRequest
    if isinstance(request, CompletionRequest):
        return request

    options = options or {}

    messages: list[Any] = getattr(request, "messages", [])

    # Contract: provider-protocol:complete:MUST:9 — repair malformed tool sequences
    # before prompt extraction so the LLM receives coherent message history.
    repaired_messages, repair_count = _repair_tool_sequence(messages)
    if repair_count:
        logger.warning(
            "Malformed tool sequence repaired: %d tool call(s) without matching "
            "tool result — synthetic results inserted before LLM call",
            repair_count,
        )

    # Extract prompt using repaired messages (system/attachments use original request)
    prompt = _extract_prompt_from_messages(repaired_messages)

    # Extract model and tools
    model = getattr(request, "model", None) or _str_option(options, "model") or default_model
    tools = getattr(request, "tools", []) or []
    # Contract: provider-protocol:complete:MUST:16 — tool_choice "none" offers no tools;
    # the messages (including tool history) still reach the prompt.
    if _tool_choice_is_none(getattr(request, "tool_choice", None)):
        tools = []

    # Extract attachments from last user message (images only)
    # Contract: sdk-boundary:ImagePassthrough:MUST:1
    attachments = extract_attachments_from_chat_request(request)

    # Extract system message for SDK session config (mode: replace)
    # CRITICAL: Without system_message, SDK uses default persona instead of bundle
    system_message = extract_system_message(request)

    # Extract max_output_tokens (per-session output cap, forwarded via SDK
    # ModelCapabilitiesOverride). Contract: provider-protocol:complete:MUST:10
    # NOTE: The canonical kernel field name is max_output_tokens (ChatRequest),
    # not max_tokens. Both Anthropic and OpenAI providers use request.max_output_tokens.
    max_tokens = getattr(request, "max_output_tokens", None)

    # reasoning_effort is forwarded verbatim to the SDK; capability validation
    # happens in provider.complete() via validate_reasoning_effort() once
    # CopilotModelInfo is resolved. Contract: provider-protocol:complete:MUST:11.
    # Empty string normalizes to None so downstream consumers can rely on `is
    # None` semantics. Non-str non-None raises: kernel ChatRequest types this
    # field as `str | None`, so other types are caller bugs that must surface.
    raw_reasoning_effort = getattr(request, "reasoning_effort", None)
    if raw_reasoning_effort is None or raw_reasoning_effort == "":
        raw_reasoning_effort = options.get("reasoning_effort")
    # extended_thinking is accepted but never maps to an effort: callers send it on
    # ordinary turns, so mapping it would override the operator's configured effort.
    if raw_reasoning_effort is None or raw_reasoning_effort == "":
        reasoning_effort: str | None = None
    elif isinstance(raw_reasoning_effort, str):
        reasoning_effort = raw_reasoning_effort
    else:
        raise ConfigurationError(
            f"reasoning_effort must be str or None; got {type(raw_reasoning_effort).__name__}.",
            provider=PROVIDER_ID,
        )

    # context_tier is read defensively via getattr: amplifier-core 1.6.0 ChatRequest
    # has no context_tier field, so this returns None today. When None, the provider
    # falls through to the enable_long_context config default (per MUST:13).
    # Membership validation happens in provider.complete() via validate_context_tier().
    # Contract: provider-protocol:complete:MUST:12. Empty string normalizes to
    # None (no tier requested); a non-str, non-None value is a caller bug and raises.
    raw_context_tier = getattr(request, "context_tier", None)
    if raw_context_tier is None or raw_context_tier == "":
        context_tier: str | None = None
    elif isinstance(raw_context_tier, str):
        context_tier = raw_context_tier
    else:
        raise ConfigurationError(
            f"context_tier must be str or None; got {type(raw_context_tier).__name__}.",
            provider=PROVIDER_ID,
        )

    return CompletionRequest(
        prompt=prompt,
        model=model,
        tools=tools,
        attachments=attachments,
        system_message=system_message,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        context_tier=context_tier,
    )


def _redact_token_for_log(value: str) -> str:
    """Render a short enum-like ``value`` safely for error messages and logs.

    Returns the value verbatim only when it matches the well-formed token
    pattern (lowercase ASCII letters / underscores, <= 16 chars). Anything
    else is replaced with ``<redacted; len=N>`` so an injected secret
    fragment cannot leak via a ConfigurationError text or log line. Shared by
    the reasoning_effort and context_tier validators.

    Contract: provider-protocol:complete:MUST:11 (defense in depth)
    """
    if _REASONING_EFFORT_TOKEN_RE.match(value):
        return repr(value)
    return f"<redacted; len={len(value)}>"


def _check_effort_shape(reasoning_effort: str, model_id: str) -> str:
    """Universal shape gate for a reasoning_effort token.

    Shared by ``validate_reasoning_effort`` (MUST:11, caller-supplied) and
    ``resolve_provider_default_effort`` (MUST:14, operator-configured default)
    so the case-sensitive allowlist check is single-sourced.

    The gate keys off the provider fallback allowlist
    (``_REASONING_EFFORT_FALLBACK_ALLOWLIST`` == ``REASONING_EFFORT_LEVELS``:
    ``none, low, medium, high, xhigh, max``). The SDK's ``ReasoningEffort`` is an
    open ``str`` alias, so this allowlist is the only static check. Any
    token outside that allowlist (mixed-case ``"High"``, typos, novel values,
    overlong strings) is rejected here regardless of model_info presence, so the
    contract's mixed-case rejection clause holds even when
    ``supported_reasoning_efforts`` is empty. Allowlisted values the model may
    still refuse are forwarded, deferred to the backend / ``errors.yaml`` P4
    backstop rather than rejected here.

    Returns:
        The redacted-safe rendering of the value, for reuse in later log and
        error messages by the caller.

    Raises:
        ConfigurationError: value not in the provider fallback allowlist.
    """
    safe = _redact_token_for_log(reasoning_effort)
    if reasoning_effort not in _REASONING_EFFORT_FALLBACK_ALLOWLIST:
        allowed = ", ".join(repr(v) for v in REASONING_EFFORT_LEVELS)
        raise ConfigurationError(
            f"reasoning_effort={safe} for model {redact_sensitive_text(model_id)!r} "
            f"is not in the provider fallback allowlist (case-sensitive). "
            f"Allowed values: {allowed}.",
            provider=PROVIDER_ID,
        )
    return safe


class _EffortDrop(Enum):
    """Why a resolved model cannot consume a requested ``reasoning_effort``.

    The single enumeration of capability-drop conditions, scope-independent and
    shared by both resolve scopes: the caller-scope :func:`validate_reasoning_effort`
    (MUST:11) and operator-scope :func:`resolve_provider_default_effort` (MUST:14),
    which drop the value and log. Adding a member forces every ``assert_never``
    guard to handle it (a compile-time type error otherwise), so the caller path
    and the operator-default path cannot diverge on the drop decision.
    """

    UNSUPPORTED = "unsupported"
    NOT_ADVERTISED = "not_advertised"


class _EffortScope(Enum):
    """Which contract governs a reasoning_effort resolution.

    Selects the two scope-specific behaviors of :func:`_resolve_effort`: the drop
    log level (``CALLER`` → WARNING per provider-protocol:complete:MUST:11,
    ``PROVIDER_DEFAULT`` → INFO per :MUST:14) and the caller/operator wording of
    the cache-miss and drop log lines. The resolve logic is otherwise identical
    across both scopes, so the two public gates cannot diverge.
    """

    CALLER = "caller"
    PROVIDER_DEFAULT = "provider_default"


def _classify_effort_drop(
    reasoning_effort: str,
    model_info: CopilotModelInfo,
) -> _EffortDrop | None:
    """Decide whether ``model_info`` drops this value, and why.

    The one place the capability *drop* decision lives, scope-independent: the
    check is purely a property of the resolved model, identical whether the value
    came from the caller (MUST:11) or the operator default (MUST:14). Returns
    ``None`` when the model can consume the value (forward it verbatim), else the
    drop reason. The WARNING/INFO drops in :func:`validate_reasoning_effort` and
    :func:`resolve_provider_default_effort` both derive their drop outcome from
    this result, so the caller and operator-default paths cannot fall out of sync.

    Precondition: ``reasoning_effort`` is truthy and ``model_info`` is not
    ``None``. Shape-validity is **not** required: the classifier makes only
    capability-membership checks.
    """
    if not model_info.supports_reasoning_effort:
        return _EffortDrop.UNSUPPORTED
    if (
        model_info.supported_reasoning_efforts
        and reasoning_effort not in model_info.supported_reasoning_efforts
    ):
        return _EffortDrop.NOT_ADVERTISED
    return None


def _resolve_effort(
    value: str | None,
    model_info: CopilotModelInfo | None,
    *,
    model_id: str,
    scope: _EffortScope,
) -> str | None:
    """Shared capability-aware reasoning_effort resolver for both scopes.

    Single-sources the identical resolve skeleton of the caller-scope
    :func:`validate_reasoning_effort` (provider-protocol:complete:MUST:11) and the
    operator-scope :func:`resolve_provider_default_effort` (:MUST:14): the
    empty-guard, the advertised-set early-accept (with its backend-token trust
    boundary), the shared :func:`_check_effort_shape` gate, the cache-miss
    Layer-2 forward, and the :func:`_classify_effort_drop` drop decision. The two
    public gates differ ONLY by ``scope``, which selects the two contract-mandated
    scope-specific behaviors: the drop log level (caller → WARNING per MUST:11,
    operator default → INFO per :MUST:14) and the caller/operator wording of the
    cache-miss and drop log lines. The forwarded value, the shape-gate raise, and
    the drop-to-``None`` decision are identical across scopes by construction, so
    the caller and operator-default gates cannot diverge.
    """
    if not value:
        return None

    # The resolved model's advertised capability is authoritative and may WIDEN
    # ALLOWLIST acceptance beyond the static fallback set: a token the live
    # endpoint advertises via list_models (e.g. "minimal" for gemini-3.5-flash,
    # outside the static fallback set) is accepted verbatim. Trust boundary:
    # supported_reasoning_efforts is backend-sourced (SDK list_models, persisted
    # through the on-disk model_cache), never caller-derived. Widening relaxes
    # only membership, NEVER lexical shape: the value must still match the
    # safe-token shape (_REASONING_EFFORT_TOKEN_RE), so a poisoned on-disk cache
    # advertising a malformed or secret-shaped token cannot bypass the shape
    # check nor be forwarded/logged verbatim. A shape-invalid advertised token
    # falls through to _check_effort_shape below and is rejected (value redacted)
    # exactly like any other malformed token.
    if (
        model_info is not None
        and model_info.supports_reasoning_effort
        and value in model_info.supported_reasoning_efforts
        and _REASONING_EFFORT_TOKEN_RE.match(value)
    ):
        return value

    safe = _check_effort_shape(value, model_id)
    # Defense-in-depth: redact model_id before logging. ChatRequest.model is
    # caller-controlled; a misrouted secret would otherwise reach the log.
    safe_model = redact_sensitive_text(model_id)

    if model_info is None:
        if scope is _EffortScope.CALLER:
            logger.info(
                "[REQUEST_ADAPTER] No CopilotModelInfo for model=%s; deferring "
                "final reasoning_effort validation to SDK backstop (Layer 2). "
                "reasoning_effort=%s",
                safe_model,
                safe,
            )
        else:
            logger.info(
                "[REQUEST_ADAPTER] No CopilotModelInfo for model=%s; forwarding "
                "provider default reasoning_effort=%s and deferring per-model "
                "validation to SDK backstop (Layer 2).",
                safe_model,
                safe,
            )
        return value

    drop = _classify_effort_drop(value, model_info)
    if drop is None:
        return value

    # Scope-specific per contract: caller drop → WARNING (MUST:11), operator
    # default drop → INFO (MUST:14); the label renders the identical caller /
    # operator wording of the original two messages.
    drop_log = logger.warning if scope is _EffortScope.CALLER else logger.info
    label = (
        "caller reasoning_effort"
        if scope is _EffortScope.CALLER
        else "provider default reasoning_effort"
    )
    if drop is _EffortDrop.UNSUPPORTED:
        drop_log(
            "[REQUEST_ADAPTER] Dropping %s=%s for model %s "
            "(supports_reasoning_effort=False); the field is omitted and the "
            "server falls back to its default.",
            label,
            safe,
            safe_model,
        )
        return None
    if drop is _EffortDrop.NOT_ADVERTISED:
        drop_log(
            "[REQUEST_ADAPTER] Dropping %s=%s for model %s "
            "(not in supported_reasoning_efforts); the field is omitted and the "
            "server falls back to its default.",
            label,
            safe,
            safe_model,
        )
        return None
    assert_never(drop)  # pragma: no cover — exhaustive over _EffortDrop


def validate_reasoning_effort(
    reasoning_effort: str | None,
    model_info: CopilotModelInfo | None,
    *,
    model_id: str,
) -> str | None:
    """Validate caller-supplied reasoning_effort against model capability.

    Contract: provider-protocol:complete:MUST:11

    Layer-1 pre-flight gate, called from ``provider.complete()`` after
    ``CopilotModelInfo`` lookup but before any SDK call. Returns the value to
    forward, or ``None`` when no effort was requested or the resolved model
    cannot consume the requested value.

    Validation lives here (not in the membrane) because the membrane
    deliberately knows nothing about model capability metadata.

    Behavior:
        * empty/None → returns ``None``
        * model_info present and the value is in the model's advertised
          ``supported_reasoning_efforts`` → returns the value verbatim. The
          advertised set is authoritative and may WIDEN acceptance beyond the
          static fallback allowlist: a well-formed token the live endpoint
          advertises (e.g. ``"minimal"`` for gemini-3.5-flash) is accepted even
          when it is absent from the static allowlist below.
        * value neither advertised by the model nor in the provider fallback
          allowlist ``{"none","low","medium","high","xhigh","max"}`` → raises
          (universal shape gate; rejects mixed-case and unknown tokens;
          value redacted in error message when it doesn't match the safe
          token shape)
        * model_info missing, value passes shape gate → returns value, defers
          final per-model policy to SDK Layer-2 backstop (``errors.yaml:P4``)
        * model_info present, ``supports_reasoning_effort=False`` → DROPS to
          ``None`` with a WARNING log (the field is omitted; the server falls
          back to its default)
        * model_info present, non-empty ``supported_reasoning_efforts`` excludes
          the value → DROPS to ``None`` with a WARNING log
        * model_info present, value accepted → returns value verbatim

    The drop-not-raise leniency for a capability mismatch is symmetric with
    ``resolve_provider_default_effort`` (MUST:14). A malformed value the model
    does not advertise (shape gate) stays fail-loud, because it is a
    model-independent typo.

    Args:
        reasoning_effort: Verbatim ``ChatRequest.reasoning_effort``.
        model_info: Resolved capability descriptor; ``None`` on cache miss.
        model_id: Effective model id, used in log/error messages.

    Returns:
        The validated string, or ``None`` when no effort was requested or the
        value was dropped for an incapable model.

    Raises:
        ConfigurationError: Value fails the universal shape gate (malformed or
            unknown token), independent of the resolved model.
    """
    return _resolve_effort(
        reasoning_effort, model_info, model_id=model_id, scope=_EffortScope.CALLER
    )


def resolve_provider_default_effort(
    provider_default: str | None,
    model_info: CopilotModelInfo | None,
    *,
    model_id: str,
) -> str | None:
    """Resolve the operator-configured provider-level reasoning_effort default.

    Contract: provider-protocol:complete:MUST:14

    Called from ``provider.complete()`` only when the caller supplied no
    ``reasoning_effort`` and a stored provider default is configured. Governs
    the operator-scope default only; the caller value stays governed by
    :func:`validate_reasoning_effort` (MUST:11). The two gates are symmetric —
    both derive the drop decision from the shared :func:`_classify_effort_drop`,
    drop a value the resolved model cannot consume to ``None``, and raise only on
    a malformed token — and differ only in log scope: the caller drop logs at
    WARNING, this operator-default drop at INFO.

    An operator default is best-effort per resolved model. When the resolved
    model advertises the value in its ``supported_reasoning_efforts`` it is
    applied verbatim — the advertised set is authoritative and may widen
    acceptance beyond the static fallback allowlist (symmetric with MUST:11). A
    value the model cannot consume (``supports_reasoning_effort`` false, or
    excluded from a non-empty ``supported_reasoning_efforts``) is dropped to
    ``None`` so the server falls back, rather than failing a request that never
    asked for effort. A malformed value the model does not advertise is still an
    operator misconfiguration and stays fail-loud on every model; a cache miss
    forwards the value and defers final
    validation to the SDK Layer-2 backstop (``errors.yaml:P4``), matching
    MUST:11.

    Returns the effort to forward, or ``None`` when unconfigured or dropped.
    Raises ``ConfigurationError`` only when the value fails the shape gate.
    """
    return _resolve_effort(
        provider_default,
        model_info,
        model_id=model_id,
        scope=_EffortScope.PROVIDER_DEFAULT,
    )


def validate_context_tier(
    context_tier: str | None,
    *,
    model_id: str,
) -> str | None:
    """Validate caller-supplied context_tier against the static SDK allowlist.

    Contract: provider-protocol:complete:MUST:12

    Pre-flight gate, called from ``provider.complete()`` before any SDK call.
    Returns the value unchanged on success; raises ``ConfigurationError`` on a
    membership violation.

    Unlike :func:`validate_reasoning_effort` there is no per-model capability
    descriptor for context tier (the SDK exposes no ``supports_context_tier`` /
    ``supported_context_tiers`` on any model type), so validation is membership
    against the static SDK literal allowlist
    ``{"default", "long_context"}`` only. The membrane forwards the verbatim
    string; the SDK ``ContextTier`` enum is never constructed here because it is
    a plain ``enum.Enum`` and is not JSON-serializable by the SDK's JSON-RPC
    sender.

    Behavior:
        * empty/None → returns ``None``
        * value not in ``{"default","long_context"}`` (including mixed-case and
          overlong values) → raises ``ConfigurationError`` with the rejected
          value redacted when it doesn't match the safe token shape

    Args:
        context_tier: Verbatim ``ChatRequest.context_tier``.
        model_id: Effective model id, used in error messages.

    Returns:
        The validated string, or ``None`` when no tier was requested.

    Raises:
        ConfigurationError: Value not in the SDK literal allowlist.
    """
    if not context_tier:
        return None

    if context_tier not in _CONTEXT_TIER_ALLOWLIST:
        safe = _redact_token_for_log(context_tier)
        allowed = ", ".join(repr(v) for v in sorted(_CONTEXT_TIER_ALLOWLIST))
        raise ConfigurationError(
            f"context_tier={safe} for model {redact_sensitive_text(model_id)!r} "
            f"is not in the SDK "
            f"literal allowlist (case-sensitive). Allowed values: {allowed}.",
            provider=PROVIDER_ID,
        )

    return context_tier


def extract_prompt_from_chat_request(request: Any) -> str:
    """Extract prompt from kernel ChatRequest preserving context fidelity.

    Preserves role information, tool calls, tool results, and all
    content types in multi-turn conversations.

    Contract: provider-protocol:complete:MUST:1

    Args:
        request: Kernel ChatRequest with messages attribute.

    Returns:
        Formatted prompt string with role markers and all content types.
    """
    messages: list[Any] = getattr(request, "messages", [])
    return _extract_prompt_from_messages(messages)


def _extract_prompt_from_messages(messages: list[Any]) -> str:
    """Format an ordered message list into a prompt string.

    Internal helper called by both extract_prompt_from_chat_request (public API)
    and convert_chat_request (which passes repaired messages instead of originals).

    Args:
        messages: Ordered message list (may include synthetic repair entries).

    Returns:
        Formatted prompt string with role markers and all content types.
    """
    if not messages:
        return ""

    formatted_parts: list[str] = []
    has_history = False

    for msg_index, msg in enumerate(messages):
        role = _message_role(msg)

        # C-4: Skip system messages — they are forwarded via SDK session_config
        # (system_message=..., mode="replace") to avoid dual-path injection.
        # Contract: sdk-boundary:Config:MUST:2
        if role == "system":
            continue

        content = _message_value(msg, "content", "")
        enclosing_result_id = _message_value(msg, "tool_call_id")
        if role == "tool":
            _validate_enclosing_tool_result_id(content, enclosing_result_id)

        # Format role marker
        role_marker = f"[{role.upper()}]"

        # Extract content based on type
        content_text = (
            _format_tool_result(enclosing_result_id, _extract_message_content(content))
            if role == "tool" and enclosing_result_id
            and not _content_tool_result_ids(content)
            else _extract_message_content(
                content, current_user=role == "user" and msg_index == len(messages) - 1
            )
        )
        content_call_ids = _content_tool_call_ids(content)
        field_calls: Any = getattr(msg, "tool_calls", None)
        if field_calls is None and isinstance(msg, dict):
            field_calls = cast(dict[str, Any], msg).get("tool_calls")
        field_call_text = _extract_field_tool_calls(field_calls, content_call_ids)

        message_parts = [part for part in (content_text, field_call_text) if part]
        if message_parts:
            message_text = "\n".join(message_parts)
            formatted_parts.append(f"{role_marker}\n{message_text}")
            has_history = has_history or role in _HISTORY_ROLES

    if has_history:
        formatted_parts.insert(0, HISTORY_PREAMBLE)
    return "\n\n".join(formatted_parts)


def _content_tool_call_ids(content: Any) -> set[str]:
    """Return IDs of content ToolCallBlocks so field duplicates stay singular."""
    blocks = content if isinstance(content, list) else [content]
    call_ids: set[str] = set()
    for block in blocks:
        block_type = _message_value(block, "type")
        if block_type != "tool_call":
            continue

        call_id = _tool_call_id(block)
        if call_id:
            call_ids.add(str(call_id))
    return call_ids


def _extract_field_tool_calls(tool_calls: Any, content_call_ids: set[str]) -> str:
    """Serialize accepted Core Message.tool_calls entries missing from content.

    Content ToolCallBlocks are canonical for a matching ID. A field entry with
    that ID is therefore omitted even if its name or arguments disagree: the
    provider cannot safely invent a second historical identity from conflict.
    """
    if not isinstance(tool_calls, list):
        return ""

    parts: list[str] = []
    emitted_call_ids: set[str] = set()
    for tool_call in tool_calls:
        call_id = _tool_call_id(tool_call)
        call_id_text = str(call_id) if call_id else ""
        if (
            not call_id_text
            or call_id_text in content_call_ids
            or call_id_text in emitted_call_ids
        ):
            continue
        emitted_call_ids.add(call_id_text)

        tool_name = (
            _message_value(tool_call, "name")
            or _message_value(tool_call, "tool_name")
            or _message_value(tool_call, "tool")
        )
        tool_arguments = _message_value(tool_call, "input")
        if tool_arguments is None:
            tool_arguments = _message_value(tool_call, "arguments", {})
        if tool_arguments is None:
            tool_arguments = {}

        serialized_arguments = _sanitize_content_for_injection(
            json.dumps(tool_arguments, ensure_ascii=False, separators=(",", ":"), default=str)
        )
        sanitized_id = _sanitize_content_for_injection(call_id_text)
        sanitized_name = _sanitize_content_for_injection(str(tool_name or "unknown"))
        parts.append(
            f"[Tool Call (id={sanitized_id}, name={sanitized_name}, "
            f"arguments={serialized_arguments})]"
        )
    return "\n".join(parts)


def _extract_message_content(content: Any, *, current_user: bool = False) -> str:
    """Extract text from message content of various types.

    Handles string, list of content blocks, and individual blocks.

    Args:
        content: Message content (string, list, or content block).

    Returns:
        Extracted text content.
    """
    if content is None:
        return ""

    # String content
    if isinstance(content, str):
        return _sanitize_content_for_injection(content)

    # List of content blocks
    if isinstance(content, list):
        parts: list[str] = []
        for block in cast(list[Any], content):
            block_text = _extract_content_block(block, current_user=current_user)
            if block_text:
                parts.append(block_text)
        return "\n".join(parts)

    # Single content block
    return _extract_content_block(content, current_user=current_user)


def _extract_content_block(block: Any, *, current_user: bool = False) -> str:
    """Extract text from a single content block.

    Handles TextContent, ThinkingContent, ToolCallContent,
    ToolResultContent, and dict representations.

    Args:
        block: Content block (dataclass or dict).

    Returns:
        Extracted text representation of the block.
    """
    if block is None:
        return ""

    # Helper to safely get from dict with proper typing
    def _get(key: str, default: Any = None) -> Any:
        if isinstance(block, dict):
            return cast(dict[str, Any], block).get(key, default)
        return default

    # Get block type
    block_type: str | None = getattr(block, "type", None) or _get("type")

    # CRITICAL: Check block_type FIRST before hasattr fallbacks.
    # ThinkingContent has a "text" attribute, so hasattr(block, "text") is True.
    # Bug fix: Check explicit types before hasattr fallbacks to prevent
    # ThinkingContent from being misclassified as TextContent.

    # ThinkingContent - extract thinking attribute with marker
    # Must check BEFORE TextContent because ThinkingContent also has text attr
    if block_type == "thinking" or (block_type is None and hasattr(block, "thinking")):
        thinking: str | None = getattr(block, "thinking", None) or _get("thinking")
        if thinking:
            # Contract: behaviors:Security:MUST:1 — sanitize thinking content
            # Thinking blocks are in scope: adversarial tool results can cause the model
            # to echo role markers in reasoning, which embeds them in subsequent prompt turns.
            return f"[Thinking: {_sanitize_content_for_injection(str(thinking))}]"
        return ""

    # TextContent - extract text attribute
    if block_type == "text" or (block_type is None and hasattr(block, "text")):
        text: str | None = getattr(block, "text", None) or _get("text")
        # Contract: behaviors:Security:MUST:1 — sanitize user content
        return _sanitize_content_for_injection(str(text)) if text else ""

    # ToolCallContent / ToolCallBlock — serialize historical calls into the
    # prompt. A ChatRequest contains previous assistant calls only in message
    # content; its top-level tools field contains definitions for the next
    # request, not historical calls. Omitting these blocks loses the call/result
    # relationship before the SDK's string-only send boundary.
    #
    # Fake-tool detection examines only newly accumulated SDK response text, not
    # this outbound prompt. History cannot directly create a tool request, though
    # a model may still echo it and trigger the normal correction path. The SDK
    # session is separately deny+destroy guarded.
    # ToolCallBlock.type is always "tool_call" (amplifier_core 1.6.1 verified).
    if block_type == "tool_call":
        tool_call_id: Any = getattr(block, "id", None) or getattr(block, "tool_call_id", None)
        tool_call_id = tool_call_id or _get("id") or _get("tool_call_id")
        tool_name: Any = getattr(block, "name", None) or getattr(block, "tool_name", None)
        tool_name = tool_name or _get("name") or _get("tool_name")

        # Kernel ToolCallBlock uses ``input``; ``arguments`` preserves the
        # legacy content type used by callers on older Core versions.
        tool_arguments: Any = getattr(block, "input", None)
        if tool_arguments is None:
            tool_arguments = _get("input")
        if tool_arguments is None:
            tool_arguments = getattr(block, "arguments", None)
        if tool_arguments is None:
            tool_arguments = _get("arguments")
        if tool_arguments is None:
            tool_arguments = {}

        serialized_arguments = _sanitize_content_for_injection(
            json.dumps(tool_arguments, ensure_ascii=False, separators=(",", ":"), default=str)
        )
        sanitized_id = _sanitize_content_for_injection(str(tool_call_id or "unknown"))
        sanitized_name = _sanitize_content_for_injection(str(tool_name or "unknown"))
        return (
            f"[Tool Call (id={sanitized_id}, name={sanitized_name}, "
            f"arguments={serialized_arguments})]"
        )

    # ToolResultContent - format tool result including tool_call_id for correlation
    # L-2: MUST include tool_call_id so the model can correlate results to calls.
    # Contract: provider-protocol:complete:MUST — preserve tool call IDs
    # ToolResultBlock.type is always "tool_result" (amplifier_core 1.3.3 verified).
    if block_type == "tool_result":
        output = _message_value(block, "output")
        tool_result_call_id = _message_value(block, "tool_call_id")
        # Null/falsey results are still results: retain their ID and error status.
        sanitized_output = _format_tool_output(output)
        status = _message_value(block, "is_error")
        if status is not None:
            sanitized_output = f"is_error={bool(status)}; {sanitized_output}"
        if tool_result_call_id:
            sanitized_id = _sanitize_content_for_injection(str(tool_result_call_id))
            return f"[Tool Result (id={sanitized_id}): {sanitized_output}]"
        return f"[Tool Result: {sanitized_output}]"

    # SDK blobs are detached from the prompt, not interleaved content parts.
    # Never claim an unavailable historical/tool image was delivered as pixels.
    if block_type == "image" or (
        block_type is None
        and (hasattr(block, "url") or hasattr(block, "source"))
        and not hasattr(block, "text")
        and not hasattr(block, "output")
    ):
        if current_user and convert_image_block_to_blob_attachment(block) is not None:
            return "[Image attached separately to this send; text/image interleaving unavailable]"
        reason = (
            "source cannot be sent as an SDK blob"
            if current_user else "this historical or tool position has no qualified pixel transport"
        )
        logger.warning("Image unavailable at original prompt position; no pixels supplied")
        return f"[Image unavailable: {reason}; no pixels supplied]"

    # Fallback - try common text attributes
    for attr in ("text", "content", "value"):
        val: Any = getattr(block, attr, None) or _get(attr)
        if val:
            # Contract: behaviors:Security:MUST:1 — sanitize all interpolated values.
            # This fallback covers unknown block types whose string representation
            # reaches the prompt. Defense-in-depth: any attacker-controlled content
            # block must go through the injection sanitizer regardless of type.
            return _sanitize_content_for_injection(str(val))

    return ""


def _is_tool_content_block(value: Any) -> bool:
    """Discriminate known block shapes in ToolResult.output (an Any field).

    A business record's type tag alone is not a Core block discriminator.
    Typed canonical objects were already validated at the request boundary.
    """
    kind = _message_value(value, "type")
    if not isinstance(value, dict):
        return kind in ("text", "image", "tool_result")
    keys = set(value)
    if kind == "text":
        return isinstance(value.get("text"), str) and keys <= {"type", "text", "visibility"}
    if kind == "image":
        # A source object establishes image intent even when Core's allowed
        # extras carry a name/detail/etc. Business type=image alone does not.
        return isinstance(value.get("source"), dict)
    if kind == "tool_result":
        return "output" in value and keys <= {
            "type", "output", "tool_call_id", "is_error", "visibility",
        }
    return False


def _format_tool_output(output: Any) -> str:
    """Keep known structured tool results textual without stringifying pixels."""
    if isinstance(output, str):
        return _sanitize_content_for_injection(output)
    if isinstance(output, list) and any(
        _is_tool_content_block(item)
        for item in cast(list[Any], output)
    ):
        return "\n".join(_format_tool_output(item) for item in cast(list[Any], output))
    if _is_tool_content_block(output):
        return _extract_content_block(output)
    if isinstance(output, dict):
        # Only known ToolResult carriers, not arbitrary business mappings.
        # Keep status/other fields and falsey values; never mutate saved history.
        carriers = {
            key: _format_tool_output(val)
            for key, val in output.items()
            if key in ("content", "output") and _contains_image(val)
        }
        if carriers:
            return _sanitize_content_for_injection(str({**output, **carriers}))
    dump = getattr(output, "model_dump", None)
    if callable(dump):
        return _format_tool_output(dump())
    return _sanitize_content_for_injection(str(output))


def _contains_image(value: Any) -> bool:
    """Recognize canonical blocks and known tool-result carriers only."""
    if isinstance(value, list):
        return any(_contains_image(item) for item in cast(list[Any], value))
    kind = _message_value(value, "type")
    if kind == "image" and _is_tool_content_block(value):
        return True
    if kind == "tool_result":
        return _contains_image(_message_value(value, "output"))
    if isinstance(value, dict) and kind is None:
        return any(_contains_image(value.get(key)) for key in ("content", "output"))
    return False


def request_has_images(request: Any) -> bool:
    """Diagnostic scope only, not admission, a registry or saved-history change."""
    if isinstance(request, CompletionRequest):
        return bool(request.attachments)
    return any(
        _contains_image(_message_value(message, "content"))
        for message in _message_value(request, "messages", []) or []
    )


def extract_system_message(request: Any) -> str | None:
    """Extract system message(s) from ChatRequest for SDK session config.

    The SDK handles system messages specially — they're passed to the session
    config with mode="replace" rather than included in the prompt.

    This is CRITICAL for Amplifier agent behavior:
    - Without system_message, SDK uses default "GitHub Copilot CLI" persona
    - With system_message, the Amplifier bundle persona takes precedence
    - Missing system_message causes agent to not follow bundle instructions

    If multiple system messages exist, they are joined with double newlines.

    Args:
        request: Kernel ChatRequest with messages attribute.

    Returns:
        Combined system message content, or None if not present.
    """
    messages: list[Any] = getattr(request, "messages", [])
    if not messages:
        return None

    system_parts: list[str] = []

    for msg in messages:
        role = _message_role(msg)
        if role != "system":
            continue

        content = _message_value(msg, "content", "")
        content_text = _extract_message_content(content)
        if content_text:
            system_parts.append(content_text)

    if not system_parts:
        return None

    if len(system_parts) > 1:
        logger.debug("[REQUEST_ADAPTER] Joining %d system messages into one", len(system_parts))

    system_message = "\n\n".join(system_parts)
    logger.debug("[REQUEST_ADAPTER] Extracted system_message (length=%d)", len(system_message))

    return system_message


# =============================================================================
# OBSERVABILITY PAYLOAD BUILDERS
# =============================================================================
# Contract: observability:Verbosity:MUST:1 — raw flag controls payload inclusion
# Separation of Concerns: Payload construction belongs in request_adapter.py,
# not inline in provider.py. Provider stays thin, calling these helpers.
# =============================================================================


def build_request_payload_for_observability(
    model: str,
    request: Any,
    internal_request: CompletionRequest,
) -> dict[str, Any]:
    """Build observability payload for llm:request event (raw=true debug mode).

    Contract: observability:Verbosity:MUST:1
    Contract: observability:Debug:MUST:1 — tool_schemas (full schema per tool)
    Contract: observability:Debug:MUST:2 — system_message_length
    Contract: observability:Debug:MUST:3 — prompt_length (NOT full prompt text)

    Tool Format Support:
        This function handles two tool specification formats:
        1. **Nested format** (OpenAI-style): {"function": {"name": "...", ...}}
           - Used by kernel ChatRequest when tools come from OpenAI-style schemas
        2. **Flat format** (Amplifier-native): {"name": "...", "parameters": {...}}
           - Used by Amplifier's internal ToolSpec model

        Both formats are valid and may appear depending on how the request
        was constructed. The SDK accepts either format.

    Args:
        model: The model being used for the request.
        request: The original kernel ChatRequest.
        internal_request: The converted internal CompletionRequest.

    Returns:
        Dict written under the 'raw' key in llm:request when raw=true.
        Passed through security_redaction.redact_dict() before emission.
    """
    tool_names: list[str] = []
    tool_schemas: list[dict[str, Any]] = []

    if internal_request.tools:
        for tool in internal_request.tools:
            name: str | None = None
            description: str | None = None
            parameters: dict[str, Any] | None = None

            # Format 1: ToolSpec object (Amplifier kernel passes these)
            # Has .name attribute directly (Pydantic BaseModel / dataclass / SimpleNamespace)
            # Contract: observability:Payload:SHOULD:2 — Type-safe tool name extraction
            if hasattr(tool, "name") and not isinstance(tool, dict):
                name_raw = getattr(tool, "name", None)
                if isinstance(name_raw, str):
                    name = name_raw
                desc_raw = getattr(tool, "description", None)
                if isinstance(desc_raw, str):
                    description = desc_raw[:300]  # truncate — descriptions can be large
                params_raw = getattr(tool, "parameters", None) or getattr(
                    tool, "input_schema", None
                )
                if isinstance(params_raw, dict):
                    parameters = params_raw

            # Format 2: Dict — check isinstance before .get()
            elif isinstance(tool, dict):
                # Subformat 2a: Nested (OpenAI-style) {"function": {"name": "..."}}
                func_raw = tool.get("function")  # type: ignore[reportUnknownMemberType,reportUnknownVariableType]
                if isinstance(func_raw, dict):
                    name_raw = func_raw.get("name")  # type: ignore[reportUnknownVariableType]
                    if isinstance(name_raw, str):
                        name = name_raw
                    desc_raw = func_raw.get("description")  # type: ignore[reportUnknownVariableType]
                    if isinstance(desc_raw, str):
                        description = desc_raw[:300]
                    params_raw = func_raw.get("parameters") or func_raw.get("input_schema")  # type: ignore[reportUnknownVariableType]
                    if isinstance(params_raw, dict):
                        parameters = params_raw
                # Subformat 2b: Flat (Amplifier-native) {"name": "..."}
                elif "name" in tool:
                    name_raw = tool.get("name")  # type: ignore[reportUnknownVariableType]
                    if isinstance(name_raw, str):
                        name = name_raw
                    desc_raw = tool.get("description")  # type: ignore[reportUnknownVariableType]
                    if isinstance(desc_raw, str):
                        description = desc_raw[:300]
                    params_raw = tool.get("parameters") or tool.get("input_schema")  # type: ignore[reportUnknownVariableType]
                    if isinstance(params_raw, dict):
                        parameters = params_raw

            if name:
                tool_names.append(name)
                schema: dict[str, Any] = {"name": name}
                if description:
                    schema["description"] = description
                if parameters is not None:
                    schema["parameters"] = parameters
                tool_schemas.append(schema)

    sys_msg = internal_request.system_message
    prompt = internal_request.prompt or ""

    return {
        # Analytics fields (always present — useful for summary views)
        "model": model,
        "message_count": len(getattr(request, "messages", [])),
        "tool_names": tool_names,
        "has_system_message": bool(sys_msg),
        # Correlates llm:request with truncation WARNING in streaming (finish_reason=length).
        # None when caller did not set max_output_tokens.
        "max_output_tokens": internal_request.max_tokens,
        # Debug fields (Contract: observability:Debug:MUST:1/2/3)
        # These are the reason raw=true exists: actual schemas, not just names.
        "tool_schemas": tool_schemas,
        "system_message_length": len(sys_msg) if sys_msg else 0,
        "prompt_length": len(prompt),
    }


def build_response_payload_for_observability(
    response: Any,
    tool_calls: int,
) -> dict[str, Any]:
    """Build observability payload for llm:response event.

    Contract: observability:Verbosity:MUST:1

    Args:
        response: The ChatResponse object.
        tool_calls: Number of tool calls in response.

    Returns:
        Dict suitable for raw_response parameter of emit_response_ok().
    """
    # Count content blocks safely
    # Contract: observability:Payload:SHOULD:1 — Type-safe content counting
    # Defense: content may be string in edge cases, which would return char count
    content_block_count = 0
    content = getattr(response, "content", None)
    if content is not None and isinstance(content, (list, tuple)) and not isinstance(content, str):
        content_block_count = len(content)  # type: ignore[arg-type]

    return {
        "text_length": len(response.text) if hasattr(response, "text") and response.text else 0,
        "content_block_count": content_block_count,
        "tool_calls": tool_calls,
        "finish_reason": getattr(response, "finish_reason", None),
    }
