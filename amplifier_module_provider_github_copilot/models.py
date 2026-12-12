"""Model discovery and type translation.

Contract: contracts/sdk-boundary.md (ModelDiscovery section)

Two-Medium Architecture:
- Python: Type translation logic (this module) + policy values (config/_models.py)
- Markdown: Requirements (contracts/sdk-boundary.md)

Type Translation Chain:
    SDK typed Model → CopilotModelInfo → amplifier_core.ModelInfo
    (copilot.rpc)     (isolation layer)   (kernel contract)
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from ._identity import PROVIDER_ID

if TYPE_CHECKING:
    from collections.abc import Sequence

# Import amplifier_core.ModelInfo (provided by Amplifier runtime)
try:
    from amplifier_core import (
        ModelInfo as AmplifierModelInfo,  # pyright: ignore[reportAssignmentType]
    )
    from amplifier_core import ProviderUnavailableError  # pyright: ignore[reportAssignmentType]
except ImportError:  # pragma: no cover
    # Fallback for standalone testing
    from pydantic import BaseModel, Field

    class AmplifierModelInfo(BaseModel):  # type: ignore[no-redef]
        """Fallback when amplifier_core unavailable."""

        id: str
        display_name: str
        context_window: int
        max_output_tokens: int
        capabilities: list[str] = Field(default_factory=list)
        defaults: dict[str, Any] = Field(default_factory=dict)

    class ProviderUnavailableError(Exception):  # type: ignore[no-redef]
        """Fallback when amplifier_core unavailable."""

        def __init__(self, message: str, *, provider: str = PROVIDER_ID) -> None:
            super().__init__(message)
            self.provider = provider


# =============================================================================
# Policy Values (from config/_models.py)
# Two-Medium Architecture: Python is the authoritative source for policy values
# Contract: behaviors:ConfigLoading:MUST:1
# =============================================================================


# Single import point for ConfigurationError (Three-Medium Architecture)
# Contract: sdk-boundary:Membrane:MUST:1 — Single import point for runtime dependencies
from amplifier_module_provider_github_copilot._compat import ConfigurationError

# Re-export fallback functions from config_loader for backward compatibility
# (They were moved there to fix circular import A-03)
from amplifier_module_provider_github_copilot.config_loader import (
    get_default_context_window,
    get_default_max_output_tokens,
)

# =============================================================================
# Re-export from sdk_adapter membrane (NOT direct module import)
# R6 Fix: Import via membrane __init__.py, not bypassing to model_translation.py
# Contract: sdk-boundary:ModelDiscovery:MUST:2
# =============================================================================
from .sdk_adapter import (  # noqa: E402
    CopilotModelInfo,
    ModelPricing,
    TokenRates,
    resolve_effective_window,
    sdk_model_to_copilot_model,
)


class CopilotAmplifierModelInfo(AmplifierModelInfo):
    """ModelInfo plus the descriptive price block the Amplifier CLI renders."""

    pricing_details: dict[str, Any] | None = None


# Re-export for backward compatibility
__all__ = [
    "CopilotModelInfo",
    "sdk_model_to_copilot_model",
    "resolve_effective_window",
    "copilot_model_to_amplifier_model",
    "fetch_models",
    "get_default_context_window",
    "get_default_max_output_tokens",
    "ConfigurationError",
]


# =============================================================================
# CopilotModelInfo → amplifier_core.ModelInfo Translation
# Contract: sdk-boundary:ModelDiscovery:MUST:3
# =============================================================================


def _format_long_millions(tokens: int) -> str:
    """Format a token count as a compact millions string: two decimals, trailing
    zeros stripped, always at least one fractional digit, suffixed "M".

    Contract: sdk-boundary:ModelDiscovery:MUST:3

    Examples:
        1_000_000  -> "1.0M"
        1_050_000  -> "1.05M"
        936_000 + 64_000 = 1_000_000  -> "1.0M"
        922_000 + 128_000 = 1_050_000 -> "1.05M"
    """
    millions = tokens / 1_000_000
    text = f"{millions:.2f}".rstrip("0").rstrip(".")
    if "." not in text:
        text += ".0"
    return f"{text}M"


def _rates_view(rates: TokenRates) -> dict[str, str]:
    return {
        "input": format(rates.input, "f"),
        "output": format(rates.output, "f"),
        "cache_read": format(rates.cache_read, "f"),
        "cache_write_5m": format(rates.cache_write_5m, "f"),
        "cache_write_1h": format(rates.cache_write_1h, "f"),
    }


def _pricing_details(pricing: ModelPricing | None) -> dict[str, Any] | None:
    """Build the ``pricing_details`` block the Amplifier CLI renders.

    Contract: sdk-boundary:ModelDiscovery:MUST:7
    """
    if pricing is None:
        return None
    details: dict[str, Any] = {
        "version": 1,
        "currency": "USD",
        "unit": "per_million_tokens",
        "basis": "standard_global",
        "modifiers": {},
    }
    if pricing.long_context is None:
        details["kind"] = "fixed"
        details["rates"] = _rates_view(pricing.standard)
    else:
        details["kind"] = "tiered"
        details["threshold_tokens"] = pricing.threshold_tokens
        details["threshold_basis"] = (
            "input_tokens+cache_read_input_tokens+cache_creation_input_tokens"
        )
        details["tiers"] = [
            {"up_to": pricing.threshold_tokens, "rates": _rates_view(pricing.standard)},
            {"above": pricing.threshold_tokens, "rates": _rates_view(pricing.long_context)},
        ]
    return details


_MODEL_TOKEN_SPLIT = re.compile(r"[-_/.:]+")
_LIGHTWEIGHT_TIER_TOKENS = frozenset({"haiku", "luna", "flash", "mini", "nano"})
_FLAGSHIP_TIER_TOKENS = frozenset(
    {"opus", "sonnet", "sol", "astra", "terra", "fable", "pro", "deep"}
)


def _tier_capability_tags(model: CopilotModelInfo) -> tuple[str, ...]:
    """Return lightweight/low-cost capability tags ("fast", "cheap") for a model.

    Prefers SDK-reported picker categories when present and falls back to
    conservative model-ID tier tokens when picker metadata is absent.
    Never tags the synthetic ``auto`` router or flagship/speed-tier models
    (e.g., ``gpt-5.6-sol-fast``, ``claude-opus-*``, ``gpt-6-astra``).
    """
    model_id = model.id.strip().casefold()
    if not model_id or model_id == "auto":
        return ()

    category = model.picker_category
    price = model.picker_price_category

    if category == "lightweight":
        return ("fast", "cheap") if price in (None, "low") else ("fast",)
    if category in ("powerful", "versatile"):
        return ("cheap",) if price == "low" else ()

    tokens = set(_MODEL_TOKEN_SPLIT.split(model_id))
    if not (tokens & _FLAGSHIP_TIER_TOKENS) and (tokens & _LIGHTWEIGHT_TIER_TOKENS):
        return ("fast",) if price in ("high", "very_high") else ("fast", "cheap")

    if price == "low":
        return ("cheap",)
    return ()


def copilot_model_to_amplifier_model(
    model: CopilotModelInfo, *, catalog: bool = False
) -> CopilotAmplifierModelInfo:
    """Translate CopilotModelInfo to amplifier_core.ModelInfo.
    Contract: sdk-boundary:ModelDiscovery:MUST:3
    - MUST translate CopilotModelInfo to amplifier_core.ModelInfo (kernel contract)
    - MUST map: id, display_name, context_window, max_output_tokens, capabilities

    Capabilities are built in this order:
        ["streaming", "tools"]
        + "vision" if supports_vision
        + "thinking" if supports_reasoning_effort
        + "reasoning=<levels> default=<d>" if supports_reasoning_effort and
          supported_reasoning_efforts is non-empty (default= omitted when None)
        + "long=<x>M" if context_window_long > context_window_default > 0
        + "fast" / "cheap" for lightweight/low-cost tiers (never "auto")

    Context column:
        context_window = context_window_default if context_window_default > 0
                         else context_window  (0-sentinel → fall back to ceiling)

    The defaults dict is preserved as-is (machine-readable source of truth).

    Args:
        model: CopilotModelInfo domain type

    Returns:
        amplifier_core.ModelInfo (what kernel expects from provider.list_models())
    """
    # Build capabilities list
    # Legacy inference/helper annotations stay unchanged. Authentic catalog
    # metadata advertises only SDK-reported flags; the SDK has no per-model
    # streaming flag. Provider-level streaming support is a separate contract.
    capabilities: list[str] = [] if catalog else ["streaming", "tools"]
    if catalog and model.supports_tools:
        capabilities.append("tools")

    if model.supports_vision:
        capabilities.append("vision")

    # Two complementary signals: "thinking" is the coarse boolean capability
    # flag (consumers that only test membership rely on it); "reasoning=<levels>"
    # below carries the granular level menu for richer consumers. Both emit.
    if model.supports_reasoning_effort:
        capabilities.append("thinking")

    # REASONING TOKEN: human-readable effort levels + default
    # Only emitted when supported_reasoning_efforts is non-empty (list is authoritative)
    if model.supports_reasoning_effort and model.supported_reasoning_efforts:
        effort_str = "/".join(model.supported_reasoning_efforts)
        if model.default_reasoning_effort is not None:
            capabilities.append(f"reasoning={effort_str} default={model.default_reasoning_effort}")
        else:
            capabilities.append(f"reasoning={effort_str}")

    # LONG TOKEN: emitted only for genuine long tier (long > default > 0)
    # The 0-sentinel (context_window_default == 0) means old/pre-tier cache → skip
    if (
        model.context_window_long > model.context_window_default
        and model.context_window_default > 0
        and (not catalog or model.max_output_tokens > 0)
    ):
        # long= advertises the long tier's TOTAL capacity (prompt budget +
        # max output), whereas the Context column below reports only the
        # default-tier prompt budget; the two bases are intentionally different.
        long_total = model.context_window_long + model.max_output_tokens
        capabilities.append(f"long={_format_long_millions(long_total)}")

    capabilities.extend(_tier_capability_tags(model))

    # Build defaults dict (model-specific config — machine-readable source of truth)
    defaults: dict[str, Any] = {}

    if model.default_reasoning_effort is not None:
        defaults["reasoning_effort"] = model.default_reasoning_effort

    if model.supported_reasoning_efforts:
        defaults["supported_reasoning_efforts"] = list(model.supported_reasoning_efforts)

    # Context column: use default-tier budget; fall back to ceiling on 0-sentinel
    context_window = (
        model.context_window_default if model.context_window_default > 0 else model.context_window
    )

    # Core ``pricing`` is one flat rate set, so tiered models leave it unset
    # rather than flattening a tier (``pricing_details`` carries both tiers).
    # Older Core versions lack the field.
    flat_pricing: dict[str, Any] = {}
    if (
        model.pricing is not None
        and model.pricing.long_context is None
        and "pricing" in AmplifierModelInfo.model_fields
    ):
        rates = model.pricing.standard
        flat_pricing["pricing"] = {
            "input_per_million": float(rates.input),
            "output_per_million": float(rates.output),
            "cache_read_per_million": float(rates.cache_read),
            "cache_write_per_million": float(rates.cache_write_5m),
            "currency": "USD",
        }

    return CopilotAmplifierModelInfo(
        id=model.id,
        display_name=model.name,
        context_window=context_window,
        max_output_tokens=model.max_output_tokens,
        capabilities=capabilities,
        defaults=defaults,
        pricing_details=_pricing_details(model.pricing),
        **flat_pricing,
    )


# =============================================================================
# SDK Fetch → CopilotModelInfo List
# Contract: sdk-boundary:ModelDiscovery:MUST:1
# =============================================================================


async def fetch_models(client: Any) -> list[CopilotModelInfo]:
    """Fetch models from SDK and translate to CopilotModelInfo.

    Contract: sdk-boundary:ModelDiscovery:MUST:1
    - MUST fetch models from SDK list_models() API

    Contract: behaviors:ModelDiscoveryError:MUST:1
    - MUST raise ProviderUnavailableError when SDK unavailable AND no cache

    Args:
        client: SDK CopilotClient or CopilotClientWrapper with list_models() method

    Returns:
        List of CopilotModelInfo domain types

    Raises:
        ProviderUnavailableError: When SDK call fails (behaviors:ModelDiscoveryError:MUST:1)
    """
    try:
        sdk_models: Sequence[Any] = await client.list_models()
        return [sdk_model_to_copilot_model(m) for m in sdk_models]
    except Exception as exc:
        # Contract: behaviors:ModelDiscoveryError:MUST:2
        # Error message MUST include reason for failure
        # Contract: behaviors:Logging:MUST:4 - Redact sensitive text
        from .security_redaction import redact_sensitive_text

        raise ProviderUnavailableError(
            f"Failed to fetch models from SDK: {redact_sensitive_text(exc)}. "
            "SDK connection unavailable, no cached models available.",
            provider=PROVIDER_ID,
        ) from exc


# =============================================================================
# Convenience: Full Translation Chain
# =============================================================================


async def fetch_and_map_models(
    client: Any,
) -> tuple[list[AmplifierModelInfo], list[CopilotModelInfo]]:
    """Fetch models from SDK and translate to amplifier_core.ModelInfo.

    Convenience function that chains:
        SDK ModelInfo → CopilotModelInfo → amplifier_core.ModelInfo

    Also returns raw CopilotModelInfo for caching to avoid double SDK fetch.

    Args:
        client: SDK CopilotClient or CopilotClientWrapper

    Returns:
        Tuple of:
        - List of amplifier_core.ModelInfo (what kernel expects)
        - List of CopilotModelInfo (for caching to disk)
    """
    copilot_models = await fetch_models(client)
    amplifier_models: list[AmplifierModelInfo] = [
        copilot_model_to_amplifier_model(m) for m in copilot_models
    ]
    return amplifier_models, copilot_models


_CATALOG_RETRY_DELAYS = (0.25, 0.75)  # seconds; bounds the catalog fetch to 3 attempts


async def discover_and_map_models(client: Any) -> list[AmplifierModelInfo]:
    """Map only a fresh SDK response, preserving typed discovery failures.

    Unlike the legacy fetch helpers, this path neither wraps typed authentication/
    network errors as generic unavailability nor allows cached inventory. Metadata
    policy defaults cannot invent limits on this catalog path. A transient
    (retryable) failure is retried within a short bound; the last typed error is
    raised, never an empty list.

    Contract: provider-protocol:list_models:MUST:3
    """
    import asyncio

    from .error_translation import LLMError

    for delay in _CATALOG_RETRY_DELAYS:
        try:
            return await _discover_once(client)
        except LLMError as exc:
            if not exc.retryable:
                raise
            await asyncio.sleep(delay)
    return await _discover_once(client)


async def _discover_once(client: Any) -> list[AmplifierModelInfo]:
    from .error_translation import LLMError, load_error_config, translate_sdk_error

    try:
        sdk_models = await client.list_models(force_refresh=True)
        models = [sdk_model_to_copilot_model(model, policy_defaults=False) for model in sdk_models]
        for model in models:
            if not isinstance(model.id, str) or not model.id.strip():
                raise ValueError("Malformed SDK model inventory: expected non-empty model ID")
        return [copilot_model_to_amplifier_model(model, catalog=True) for model in models]
    except LLMError:
        raise
    except Exception as exc:
        raise translate_sdk_error(exc, load_error_config()) from exc
