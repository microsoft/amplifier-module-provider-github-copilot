"""SDK Model Translation — Inside the Membrane.

Contract: sdk-boundary:ModelDiscovery:MUST:2

This module lives inside the SDK membrane and handles translation of
SDK ModelInfo objects to domain CopilotModelInfo objects.

Three-Medium Architecture:
- Python: Translation logic (this module)
- YAML: Fallback policy values (config/models.yaml)
- Markdown: Requirements (contracts/sdk-boundary.md)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any

# Import from config_loader to avoid circular import with models.py (A-03 fix)
from ..config._policy import load_billing_config
from ..config_loader import get_default_context_window, get_default_max_output_tokens

# =============================================================================
# Domain Types: catalog prices
# Contract: sdk-boundary:ModelDiscovery:MUST:7
# =============================================================================


@dataclass(frozen=True)
class TokenRates:
    """List-price USD per million tokens for one pricing tier."""

    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write_5m: Decimal
    cache_write_1h: Decimal


@dataclass(frozen=True)
class ModelPricing:
    """Catalog list prices; ``long_context`` applies above ``threshold_tokens``.

    The threshold counts the whole prompt: fresh input, cache reads and cache
    writes. ``long_context`` is None (and the threshold 0) for a single-rate model.
    """

    standard: TokenRates
    long_context: TokenRates | None = None
    threshold_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe form with exact Decimal strings (model cache)."""
        return {
            "standard": {k: str(v) for k, v in asdict(self.standard).items()},
            "long_context": (
                None
                if self.long_context is None
                else {k: str(v) for k, v in asdict(self.long_context).items()}
            ),
            "threshold_tokens": self.threshold_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelPricing:
        """Rebuild from ``to_dict`` output; raises on a malformed entry."""
        long_rates = data["long_context"]
        return cls(
            standard=TokenRates(**{k: Decimal(v) for k, v in data["standard"].items()}),
            long_context=(
                None
                if long_rates is None
                else TokenRates(**{k: Decimal(v) for k, v in long_rates.items()})
            ),
            threshold_tokens=int(data["threshold_tokens"]),
        )


# =============================================================================
# Domain Type: CopilotModelInfo (Isolation Layer)
# Contract: sdk-boundary:ModelDiscovery:MUST:2
# =============================================================================


@dataclass(frozen=True)
class CopilotModelInfo:
    """Internal representation between SDK and Amplifier domains.

    Isolates SDK type structure from Amplifier ModelInfo.
    Enables independent evolution of both interfaces.

    Contract: sdk-boundary:ModelDiscovery:MUST:2
    - MUST translate SDK ModelInfo to domain CopilotModelInfo (isolation layer)

    Attributes:
        id: Model identifier (e.g., "claude-opus-4.5")
        name: Human-readable display name
        context_window: SDK display ceiling (limits.max_context_window_tokens).
            Use for the model-list UI surface; this is NOT a compaction budget.
        max_output_tokens: Maximum output tokens per response
        supports_vision: Whether the model supports image inputs
        supports_reasoning_effort: Whether the model supports reasoning effort
        supported_reasoning_efforts: Tuple of supported reasoning effort levels
        default_reasoning_effort: Default reasoning effort level
        context_window_default: Default-tier prompt budget (max_prompt_tokens),
            from billing.token_prices.max_prompt_tokens ELSE limits.max_prompt_tokens.
            Feeds the compaction budget when the long tier is off. 0 => unknown.
        context_window_long: Long-tier prompt budget, from
            billing.token_prices.long_context.max_prompt_tokens ELSE context_window_default.
            0 => no long tier (enable_long_context becomes a no-op for the model).
        pricing: List prices from billing.token_prices (USD per million tokens),
            or None when the catalog does not carry a complete price set.
        picker_category: SDK model_picker_category value (e.g., "lightweight",
            "versatile", "powerful"), or None when omitted by the SDK.
        picker_price_category: SDK model_picker_price_category value (e.g.,
            "low", "medium", "high", "very_high"), or None when omitted.
    """

    id: str
    name: str
    context_window: int
    max_output_tokens: int
    supports_vision: bool = False
    supports_reasoning_effort: bool = False
    supported_reasoning_efforts: tuple[str, ...] = ()
    default_reasoning_effort: str | None = None
    context_window_default: int = 0
    context_window_long: int = 0
    supports_tools: bool = False
    pricing: ModelPricing | None = None
    picker_category: str | None = None
    picker_price_category: str | None = None


def _enum_str(value: Any) -> str | None:
    """Normalize an optional SDK enum or string value to lowercase text."""
    if value is None:
        return None
    raw = getattr(value, "value", value)
    return raw.lower() if isinstance(raw, str) and raw else None


def _token_rates(prices: Any, batch_size: int) -> TokenRates | None:
    """Convert one SDK price block (credits per batch) to USD per million tokens.

    Returns None when any price is missing. A model with a single cache-write
    price (everything except the 1-hour Anthropic tier) reports it for both
    cache-write columns rather than inventing a second figure.
    """
    cache_write = prices.cache_write_price
    one_hour = prices.cache_write1_h_price
    if one_hour is None:
        one_hour = cache_write
    fields = (prices.input_price, prices.output_price, prices.cache_read_price, cache_write)
    if any(value is None for value in fields):
        return None
    policy = load_billing_config()

    def usd(value: float) -> Decimal:
        return policy.usd_per_million_tokens(Decimal(str(value)), batch_size).normalize()

    return TokenRates(
        input=usd(prices.input_price),
        output=usd(prices.output_price),
        cache_read=usd(prices.cache_read_price),
        cache_write_5m=usd(cache_write),
        cache_write_1h=usd(one_hour),
    )


def _extract_pricing(token_prices: Any) -> ModelPricing | None:
    """Translate SDK ``billing.token_prices`` to domain ModelPricing.

    A long-context block with the same rates is no tier at all, so the model is
    reported as single-rate. A tier whose rates differ needs the default
    ``max_prompt_tokens`` as its threshold; without one the price is unknown.

    Contract: sdk-boundary:ModelDiscovery:MUST:7
    """
    batch_size = token_prices.batch_size
    if not batch_size or batch_size <= 0:
        return None
    standard = _token_rates(token_prices, batch_size)
    if standard is None:
        return None
    long_prices = token_prices.long_context
    if long_prices is None:
        return ModelPricing(standard)
    long_rates = _token_rates(long_prices, batch_size)
    if long_rates is None:
        return None
    if long_rates == standard:
        return ModelPricing(standard)
    threshold = token_prices.max_prompt_tokens
    if not threshold or threshold <= 0:
        return None
    return ModelPricing(standard, long_rates, threshold)


def resolve_effective_window(info: CopilotModelInfo, enable_long_context: bool) -> int:
    """Return the prompt-budget window for the active context tier.

    The long-tier budget is selected when ``enable_long_context`` is set,
    otherwise the default-tier budget. Returns 0 when the budget is unknown
    (a pre-tier cache read); the caller treats 0 as "keep the static policy
    window" so the display ceiling is never reported as a compaction budget.

    Contract: provider-protocol:get_info:MUST:5
    """
    return info.context_window_long if enable_long_context else info.context_window_default


# =============================================================================
# SDK ModelInfo → CopilotModelInfo Translation
# Contract: sdk-boundary:ModelDiscovery:MUST:2
# =============================================================================


def sdk_model_to_copilot_model(sdk_model: Any, *, policy_defaults: bool = True) -> CopilotModelInfo:
    """Translate SDK ModelInfo to domain CopilotModelInfo.

    Contract: sdk-boundary:ModelDiscovery:MUST:2
    - MUST extract context_window from SDK capabilities.limits.max_context_window_tokens
    - MUST prefer the SDK's advertised max_output_tokens when available;
      otherwise derive it as context_window - max_prompt_tokens

    This function lives inside the membrane (sdk_adapter/) because it directly
    accesses SDK object structure via duck-typing.

    Args:
        sdk_model: SDK ModelInfo object (from copilot.client)

    Returns:
        CopilotModelInfo domain type

    Note:
        Uses duck-typing for SDK type access (SDK objects have this structure).
        Fallback values from policy config when SDK returns None.
    """
    # Inference's legacy helpers retain conservative policy budgets. Authentic
    # catalog callers opt out: 0 is the kernel integer-field unknown sentinel,
    # not an invented limit (notably for the SDK's genuine auto route).
    default_context = get_default_context_window() if policy_defaults else 0
    default_output = get_default_max_output_tokens() if policy_defaults else 0
    # Extract capabilities using duck-typing (SDK type structure)
    # Guard against None capabilities (SDK may return partial model info)
    capabilities = sdk_model.capabilities
    supports_tools = False
    max_prompt_tokens: int | None = None
    if capabilities is None:
        # SDK returned no capabilities - use all defaults
        context_window = default_context
        max_output_tokens = default_output
        supports_vision = False
        supports_reasoning_effort = False
    else:
        limits = capabilities.limits
        supports = capabilities.supports

        # Guard against None limits/supports within capabilities
        if limits is None:
            context_window = default_context
            max_prompt_tokens = None
        else:
            # Extract limits with fallback to policy defaults from YAML
            # Contract: behaviors:ConfigLoading:MUST:1 — YAML authoritative
            context_window = limits.max_context_window_tokens
            max_prompt_tokens = limits.max_prompt_tokens

            # Typed RPC models use 0 for unknown windows (notably "auto").
            if context_window is None or context_window <= 0:
                context_window = default_context

        # Prefer the advertised output limit: it stays correct for models whose
        # prompt budget equals the context ceiling, where subtraction yields 0.
        advertised_output = getattr(limits, "max_output_tokens", None)
        if isinstance(advertised_output, int) and advertised_output > 0:
            max_output_tokens = advertised_output
        elif (
            policy_defaults
            and limits is not None
            and max_prompt_tokens is not None
            and context_window > 0
        ):
            max_output_tokens = context_window - max_prompt_tokens
        else:
            max_output_tokens = default_output

        # Ensure max_output_tokens is positive (safety check)
        if max_output_tokens <= 0:
            max_output_tokens = default_output

        # Extract supports flags with None guard
        if supports is None:
            supports_vision = False
            supports_reasoning_effort = False
        else:
            # Never populated today: the SDK parsers read "toolCalls" but the
            # runtime sends "tool_calls", so this stays None for every model.
            # Fixed upstream, this lights up with no change here (issue pending).
            supports_tools = getattr(supports, "tool_calls", None) is True
            supports_vision = supports.vision if supports.vision is not None else False
            supports_reasoning_effort = (
                supports.reasoning_effort if supports.reasoning_effort is not None else False
            )

    # Extract reasoning effort fields. ``getattr`` guards against SDK
    # versions/mocks/partial-shape objects that may omit these attributes;
    # without it an AttributeError on ``list_models()`` would kill model
    # discovery for the entire process and silently fall the cache to the
    # shape-only Layer-1 gate.
    supported_efforts = getattr(sdk_model, "supported_reasoning_efforts", None)
    supported_reasoning_efforts: tuple[str, ...] = ()
    if supported_efforts is not None:
        supported_reasoning_efforts = tuple(supported_efforts)
    default_reasoning_effort = getattr(sdk_model, "default_reasoning_effort", None)

    # Per-tier PROMPT budgets from the SDK billing surface. The SDK separates
    # the display ceiling (context_window, above) from the billed prompt budget
    # per tier; compaction needs the latter. billing is Optional and present
    # only on tiered models — None-walk each level (mirrors the limits reads).
    billing = getattr(sdk_model, "billing", None)
    billing_default: int | None = None
    billing_long: int | None = None
    pricing: ModelPricing | None = None
    if billing is not None:
        token_prices = billing.token_prices
        if token_prices is not None:
            billing_default = token_prices.max_prompt_tokens
            long_prices = token_prices.long_context
            if long_prices is not None:
                billing_long = long_prices.max_prompt_tokens
            pricing = _extract_pricing(token_prices)

    # Default-tier budget: billed prompt budget ELSE the limits' max_prompt_tokens
    # ELSE the static policy fallback. Long-tier budget collapses to default when
    # the model has no long_context billing entry.
    context_window_default = billing_default
    if context_window_default is None:
        context_window_default = max_prompt_tokens
    if context_window_default is None:
        context_window_default = default_context
    context_window_long = billing_long if billing_long is not None else context_window_default

    picker_category = _enum_str(getattr(sdk_model, "model_picker_category", None))
    picker_price_category = _enum_str(getattr(sdk_model, "model_picker_price_category", None))

    return CopilotModelInfo(
        id=sdk_model.id,
        name=sdk_model.name,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        supports_vision=supports_vision,
        supports_reasoning_effort=supports_reasoning_effort,
        supported_reasoning_efforts=supported_reasoning_efforts,
        default_reasoning_effort=default_reasoning_effort,
        context_window_default=context_window_default,
        context_window_long=context_window_long,
        supports_tools=supports_tools,
        pricing=pricing,
        picker_category=picker_category,
        picker_price_category=picker_price_category,
    )
