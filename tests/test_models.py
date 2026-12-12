"""
Tests for model discovery and type translation.

Contract: contracts/sdk-boundary.md (ModelDiscovery section)
Contract: contracts/behaviors.md (ModelDiscoveryError section)

Three-Medium Architecture:
- Python: Type translation logic (models.py)
- Python: Cache policy values (config/_policy.py)
- Markdown: Invariants (contracts/*.md)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

# =============================================================================
# SDK Mock Types (replicating SDK type structure for tests)
# These match the actual SDK types from github-copilot-sdk
# =============================================================================


@dataclass
class MockModelVisionLimits:
    """Mock SDK ModelVisionLimits."""

    supported_media_types: list[str] | None = None
    max_prompt_images: int | None = None
    max_prompt_image_size: int | None = None


@dataclass
class MockModelLimits:
    """Mock SDK ModelLimits."""

    max_prompt_tokens: int | None = None
    max_context_window_tokens: int | None = None
    max_output_tokens: int | None = None
    vision: MockModelVisionLimits | None = None


@dataclass
class MockModelSupports:
    """Mock SDK ModelSupports."""

    vision: bool = False
    reasoning_effort: bool = False


@dataclass
class MockModelCapabilities:
    """Mock SDK ModelCapabilities."""

    supports: MockModelSupports
    limits: MockModelLimits


@dataclass
class MockModelBillingTokenPricesLongContext:
    """Mock SDK ModelBillingTokenPricesLongContext.

    ``max_prompt_tokens`` is the long-context-tier prompt budget.
    """

    max_prompt_tokens: int | None = None
    input_price: float | None = None
    output_price: float | None = None
    cache_read_price: float | None = None
    cache_write_price: float | None = None
    cache_write1_h_price: float | None = None


@dataclass
class MockModelBillingTokenPrices:
    """Mock SDK ModelBillingTokenPrices.

    ``max_prompt_tokens`` is the default-tier prompt budget;
    ``long_context`` carries the long-tier prompt budget when the model is tiered.
    Prices are AI credits per ``batch_size`` tokens.
    """

    max_prompt_tokens: int | None = None
    long_context: MockModelBillingTokenPricesLongContext | None = None
    batch_size: int | None = None
    input_price: float | None = None
    output_price: float | None = None
    cache_read_price: float | None = None
    cache_write_price: float | None = None
    cache_write1_h_price: float | None = None


@dataclass
class MockModelBilling:
    """Mock SDK ModelBilling (lives on ModelInfo.billing)."""

    token_prices: MockModelBillingTokenPrices | None = None


@dataclass
class MockSDKModelInfo:
    """Mock SDK ModelInfo - replicates copilot.client.ModelInfo structure."""

    id: str
    name: str
    capabilities: MockModelCapabilities
    policy: Any = None
    billing: Any = None
    supported_reasoning_efforts: list[str] | None = None
    default_reasoning_effort: str | None = None


class _MockSDKClient:
    """Minimal stub for SDK client used in model discovery tests."""

    async def list_models(self) -> list[MockSDKModelInfo]: ...


# =============================================================================
# Test Fixtures
# =============================================================================


def make_sdk_model_info(
    model_id: str = "claude-sonnet-4-5",
    name: str = "Claude Sonnet 4.5",
    context_window: int = 200000,
    max_prompt_tokens: int | None = 168000,
    supports_vision: bool = True,
    supports_reasoning_effort: bool = False,
    supported_reasoning_efforts: list[str] | None = None,
    default_reasoning_effort: str | None = None,
    billing_context_max: int | None = None,
    billing_long_context_max: int | None = None,
    with_billing: bool = False,
) -> MockSDKModelInfo:
    """Create a mock SDK ModelInfo for testing.

    Billing seam: pass ``billing_context_max`` (and optionally
    ``billing_long_context_max``) to attach a tiered ``billing.token_prices``
    surface. ``with_billing=True`` attaches a billing object whose
    ``token_prices`` is None (the "billing present but no prices" shape).
    Leaving all billing args unset yields ``billing=None`` (untiered model).
    """
    billing: MockModelBilling | None = None
    if with_billing:
        billing = MockModelBilling(token_prices=None)
    elif billing_context_max is not None or billing_long_context_max is not None:
        long_context = (
            MockModelBillingTokenPricesLongContext(max_prompt_tokens=billing_long_context_max)
            if billing_long_context_max is not None
            else None
        )
        billing = MockModelBilling(
            token_prices=MockModelBillingTokenPrices(
                max_prompt_tokens=billing_context_max,
                long_context=long_context,
            )
        )
    return MockSDKModelInfo(
        id=model_id,
        name=name,
        capabilities=MockModelCapabilities(
            supports=MockModelSupports(
                vision=supports_vision,
                reasoning_effort=supports_reasoning_effort,
            ),
            limits=MockModelLimits(
                max_prompt_tokens=max_prompt_tokens,
                max_context_window_tokens=context_window,
            ),
        ),
        billing=billing,
        supported_reasoning_efforts=supported_reasoning_efforts,
        default_reasoning_effort=default_reasoning_effort,
    )


# =============================================================================
# Phase 1a: SDK ModelInfo → CopilotModelInfo (Isolation Layer)
# Contract: sdk-boundary:ModelDiscovery:MUST:2
# =============================================================================


class TestSDKToCopilotModelInfoTranslation:
    """Test translation from SDK ModelInfo to CopilotModelInfo.

    Contract: sdk-boundary:ModelDiscovery:MUST:2
    - MUST translate SDK ModelInfo to domain CopilotModelInfo
    """

    def test_copilot_model_to_internal_extracts_limits(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:2

        MUST extract context_window from SDK capabilities.limits.max_context_window_tokens.
        MUST derive max_output_tokens as context_window - max_prompt_tokens.
        """
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            sdk_model_to_copilot_model,
        )

        sdk_model = make_sdk_model_info(
            model_id="claude-sonnet-4-5",
            name="Claude Sonnet 4.5",
            context_window=200000,
            max_prompt_tokens=168000,
            supports_vision=True,
        )

        result = sdk_model_to_copilot_model(sdk_model)

        assert isinstance(result, CopilotModelInfo)
        assert result.id == "claude-sonnet-4-5"
        assert result.name == "Claude Sonnet 4.5"
        assert result.context_window == 200000
        # max_output_tokens = context_window - max_prompt_tokens
        assert result.max_output_tokens == 200000 - 168000  # 32000
        assert result.supports_vision is True

    @pytest.mark.parametrize(
        ("model_id", "context", "prompt", "advertised", "expected"),
        [
            ("claude-opus-5.5", 1_000_000, 1_000_000, 128_000, 128_000),
            ("gpt-5-mini", 264_000, 128_000, 64_000, 64_000),
            ("claude-opus-4.8", 1_000_000, 936_000, None, 64_000),
            ("auto", 0, None, None, 16_384),
        ],
    )
    def test_advertised_output_wins_over_window_subtraction(
        self, model_id: str, context: int, prompt: int | None, advertised: int | None, expected: int
    ) -> None:
        """The typed SDK RPC exposes an explicit limit even when window subtraction is wrong."""
        from amplifier_module_provider_github_copilot.models import sdk_model_to_copilot_model

        model = make_sdk_model_info(
            model_id=model_id, context_window=context, max_prompt_tokens=prompt
        )
        model.capabilities.limits.max_output_tokens = advertised
        result = sdk_model_to_copilot_model(model)
        assert result.max_output_tokens == expected
        if model_id == "auto":
            assert result.context_window == 128_000
            assert result.context_window_default == 128_000

    def test_copilot_model_to_internal_handles_missing_limits(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:2

        MUST handle None values in SDK limits gracefully with sensible defaults.
        """
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            sdk_model_to_copilot_model,
        )

        # Create model with None limits
        sdk_model = MockSDKModelInfo(
            id="test-model",
            name="Test Model",
            capabilities=MockModelCapabilities(
                supports=MockModelSupports(vision=False),
                limits=MockModelLimits(
                    max_prompt_tokens=None,
                    max_context_window_tokens=None,
                ),
            ),
        )

        result = sdk_model_to_copilot_model(sdk_model)

        from amplifier_module_provider_github_copilot.config_loader import (
            get_default_context_window,
            get_default_max_output_tokens,
        )

        assert isinstance(result, CopilotModelInfo)
        assert result.id == "test-model"
        # None limits → exact policy fallbacks (not merely "> 0").
        assert result.context_window == get_default_context_window()
        assert result.max_output_tokens == get_default_max_output_tokens()
        # No billing + None max_prompt_tokens → both tier budgets collapse to
        # the static prompt-budget fallback, and long == default.
        assert result.context_window_default == get_default_context_window()
        assert result.context_window_long == result.context_window_default

    def test_copilot_model_info_is_frozen(self) -> None:
        """CopilotModelInfo MUST be immutable (frozen dataclass)."""
        from amplifier_module_provider_github_copilot.models import CopilotModelInfo

        model = CopilotModelInfo(
            id="test",
            name="Test",
            context_window=100000,
            max_output_tokens=32000,
        )

        with pytest.raises(AttributeError):  # Frozen dataclass
            model.id = "modified"  # type: ignore[misc]

    def test_extracts_vision_capability(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:2

        MUST extract vision capability from SDK supports.vision.
        """
        from amplifier_module_provider_github_copilot.models import (
            sdk_model_to_copilot_model,
        )

        sdk_model_with_vision = make_sdk_model_info(supports_vision=True)
        sdk_model_without_vision = make_sdk_model_info(supports_vision=False)

        result_with = sdk_model_to_copilot_model(sdk_model_with_vision)
        result_without = sdk_model_to_copilot_model(sdk_model_without_vision)

        assert result_with.supports_vision is True
        assert result_without.supports_vision is False

    def test_extracts_reasoning_effort_capability(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:2

        MUST extract reasoning_effort capability from SDK supports.reasoning_effort.
        """
        from amplifier_module_provider_github_copilot.models import (
            sdk_model_to_copilot_model,
        )

        sdk_model = make_sdk_model_info(
            supports_reasoning_effort=True,
            supported_reasoning_efforts=["low", "medium", "high"],
            default_reasoning_effort="medium",
        )

        result = sdk_model_to_copilot_model(sdk_model)

        assert result.supports_reasoning_effort is True
        assert result.supported_reasoning_efforts == ("low", "medium", "high")
        assert result.default_reasoning_effort == "medium"


# =============================================================================
# Per-tier prompt-budget windows from SDK billing surface
# Contract: sdk-boundary:ModelDiscovery:MUST:2
# =============================================================================


class TestBillingTierWindows:
    """sdk_model_to_copilot_model derives per-tier prompt budgets from billing.

    The SDK exposes prompt budgets (max_prompt_tokens) per tier on
    ``billing.token_prices.max_prompt_tokens`` (default) and
    ``billing.token_prices.long_context.max_prompt_tokens`` (long). These are the
    numbers compaction must use; ``context_window`` (the 1M display ceiling)
    is NOT a budget. Mirrors live SDK shapes for opus-4.8 / opus-4.5 / mai.
    """

    def _translate(self, sdk_model: Any) -> Any:
        from amplifier_module_provider_github_copilot.models import (
            sdk_model_to_copilot_model,
        )

        return sdk_model_to_copilot_model(sdk_model)

    def test_tiered_model_reads_both_prompt_budgets(self) -> None:
        # opus-4.8 shape: 1M display ceiling, billed prompt budgets 200K/936K.
        sdk_model = make_sdk_model_info(
            model_id="claude-opus-4.8",
            name="Claude Opus 4.8",
            context_window=1_000_000,
            max_prompt_tokens=936_000,
            billing_context_max=200_000,
            billing_long_context_max=936_000,
        )

        result = self._translate(sdk_model)

        assert result.context_window_default == 200_000
        assert result.context_window_long == 936_000
        # Display ceiling is untouched (still the SDK total window).
        assert result.context_window == 1_000_000

    def test_dual_semantic_ceiling_differs_from_budget(self) -> None:
        # Locks the invariant: display ceiling != default prompt budget for a
        # tiered model. A future refactor collapsing them fails here loudly.
        sdk_model = make_sdk_model_info(
            model_id="claude-opus-4.8",
            context_window=1_000_000,
            max_prompt_tokens=936_000,
            billing_context_max=200_000,
            billing_long_context_max=936_000,
        )

        result = self._translate(sdk_model)

        assert result.context_window != result.context_window_default
        assert result.context_window_default == 200_000

    def test_no_billing_falls_back_to_max_prompt_tokens(self) -> None:
        # opus-4.5 shape: no billing surface => default budget is the limits'
        # max_prompt_tokens (168K), and long collapses to default.
        sdk_model = make_sdk_model_info(
            model_id="claude-opus-4.5",
            name="Claude Opus 4.5",
            context_window=200_000,
            max_prompt_tokens=168_000,
            billing_context_max=None,
            billing_long_context_max=None,
        )

        result = self._translate(sdk_model)

        assert result.context_window_default == 168_000
        assert result.context_window_long == 168_000

    def test_billing_without_long_context_collapses_long_to_default(self) -> None:
        # mai shape: billing present, default prompt budget set, no long tier.
        sdk_model = make_sdk_model_info(
            model_id="mai-code-1-flash-picker",
            name="MAI-Code-1-Flash",
            context_window=256_000,
            max_prompt_tokens=128_000,
            billing_context_max=128_000,
            billing_long_context_max=None,
        )

        result = self._translate(sdk_model)

        assert result.context_window_default == 128_000
        assert result.context_window_long == 128_000

    def test_claude_sonnet_5_default_tier_budget(self) -> None:
        # claude-sonnet-5 shape (README snapshot): 200K default-tier prompt
        # window, no separate long tier => long collapses to default. Anchors
        # the README claude-sonnet-5 row's Context column to the translation.
        sdk_model = make_sdk_model_info(
            model_id="claude-sonnet-5",
            name="Claude Sonnet 5",
            context_window=264_000,
            max_prompt_tokens=200_000,
            billing_context_max=None,
            billing_long_context_max=None,
        )

        result = self._translate(sdk_model)

        assert result.context_window_default == 200_000
        assert result.context_window_long == 200_000

    def test_billing_present_but_no_token_prices(self) -> None:
        # Defensive shape: billing object present, token_prices None => fall to
        # max_prompt_tokens for default, long collapses to default.
        sdk_model = make_sdk_model_info(
            model_id="weird-model",
            context_window=200_000,
            max_prompt_tokens=150_000,
            with_billing=True,
        )

        result = self._translate(sdk_model)

        assert result.context_window_default == 150_000
        assert result.context_window_long == 150_000

    def test_all_budgets_strictly_positive(self) -> None:
        # Regression guard: every reported budget must be > 0 across all billing shapes.
        for sdk_model in (
            make_sdk_model_info(
                model_id="a", billing_context_max=200_000, billing_long_context_max=936_000
            ),
            make_sdk_model_info(model_id="b", billing_context_max=None),
            make_sdk_model_info(model_id="c", with_billing=True),
        ):
            result = self._translate(sdk_model)
            assert result.context_window_default > 0
            assert result.context_window_long > 0


class TestCatalogPricing:
    """SDK ``billing.token_prices`` becomes USD-per-million list prices.

    SDK prices are AI credits per ``batch_size`` tokens; 1 credit = $0.01.
    Contract: sdk-boundary:ModelDiscovery:MUST:7
    """

    @staticmethod
    def _model(token_prices: MockModelBillingTokenPrices | None) -> Any:
        model = make_sdk_model_info(model_id="priced")
        model.billing = MockModelBilling(token_prices=token_prices)
        return model

    @staticmethod
    def _prices(**overrides: Any) -> MockModelBillingTokenPrices:
        values: dict[str, Any] = {
            "batch_size": 1_000_000,
            "input_price": 200.0,
            "output_price": 1000.0,
            "cache_read_price": 10.0,
            "cache_write_price": 250.0,
            "cache_write1_h_price": 400.0,
            "max_prompt_tokens": 200_000,
        }
        values.update(overrides)
        return MockModelBillingTokenPrices(**values)

    def test_single_rate_model(self) -> None:
        from decimal import Decimal

        from amplifier_module_provider_github_copilot.models import sdk_model_to_copilot_model

        pricing = sdk_model_to_copilot_model(self._model(self._prices())).pricing

        assert pricing is not None
        assert pricing.long_context is None
        assert pricing.standard.input == Decimal("2")
        assert pricing.standard.output == Decimal("10")
        assert pricing.standard.cache_read == Decimal("0.1")
        assert pricing.standard.cache_write_5m == Decimal("2.5")
        assert pricing.standard.cache_write_1h == Decimal("4")

    def test_rates_scale_with_batch_size(self) -> None:
        from decimal import Decimal

        from amplifier_module_provider_github_copilot.models import sdk_model_to_copilot_model

        # 200 credits per 500k tokens = $2 per 500k = $4 per million.
        pricing = sdk_model_to_copilot_model(self._model(self._prices(batch_size=500_000))).pricing

        assert pricing is not None
        assert pricing.standard.input == Decimal("4")
        assert pricing.standard.output == Decimal("20")

    def test_long_context_with_same_rates_is_not_a_tier(self) -> None:
        from amplifier_module_provider_github_copilot.models import sdk_model_to_copilot_model

        same = MockModelBillingTokenPricesLongContext(
            max_prompt_tokens=936_000,
            input_price=200.0,
            output_price=1000.0,
            cache_read_price=10.0,
            cache_write_price=250.0,
            cache_write1_h_price=400.0,
        )
        pricing = sdk_model_to_copilot_model(self._model(self._prices(long_context=same))).pricing

        assert pricing is not None
        assert pricing.long_context is None

    def test_tier_uses_default_prompt_budget_as_threshold(self) -> None:
        from decimal import Decimal

        from amplifier_module_provider_github_copilot.models import sdk_model_to_copilot_model

        longer = MockModelBillingTokenPricesLongContext(
            max_prompt_tokens=936_000,
            input_price=400.0,
            output_price=1500.0,
            cache_read_price=20.0,
            cache_write_price=500.0,
            cache_write1_h_price=800.0,
        )
        pricing = sdk_model_to_copilot_model(self._model(self._prices(long_context=longer))).pricing

        assert pricing is not None
        assert pricing.threshold_tokens == 200_000
        assert pricing.long_context is not None
        assert pricing.long_context.input == Decimal("4")
        assert pricing.long_context.output == Decimal("15")

    def test_absent_one_hour_price_reuses_cache_write_price(self) -> None:
        from decimal import Decimal

        from amplifier_module_provider_github_copilot.models import sdk_model_to_copilot_model

        pricing = sdk_model_to_copilot_model(
            self._model(self._prices(cache_write1_h_price=None))
        ).pricing

        assert pricing is not None
        assert pricing.standard.cache_write_1h == Decimal("2.5")

    @pytest.mark.parametrize(
        "overrides",
        [
            {"batch_size": None},
            {"cache_read_price": None},
            {"max_prompt_tokens": None, "long_context": "differs"},
        ],
        ids=["no-batch-size", "partial-prices", "tier-without-threshold"],
    )
    def test_incomplete_prices_are_unknown(self, overrides: dict[str, Any]) -> None:
        from amplifier_module_provider_github_copilot.models import sdk_model_to_copilot_model

        if overrides.get("long_context") == "differs":
            overrides = {
                **overrides,
                "long_context": MockModelBillingTokenPricesLongContext(
                    input_price=400.0,
                    output_price=1500.0,
                    cache_read_price=20.0,
                    cache_write_price=500.0,
                ),
            }

        assert sdk_model_to_copilot_model(self._model(self._prices(**overrides))).pricing is None

    def test_no_token_prices_is_unknown(self) -> None:
        # ``auto`` shape: billing present, token_prices None.
        from amplifier_module_provider_github_copilot.models import sdk_model_to_copilot_model

        assert sdk_model_to_copilot_model(self._model(None)).pricing is None
        assert sdk_model_to_copilot_model(make_sdk_model_info()).pricing is None

    def test_amplifier_model_exposes_both_price_fields(self) -> None:
        from amplifier_module_provider_github_copilot.models import (
            copilot_model_to_amplifier_model,
            sdk_model_to_copilot_model,
        )

        info = copilot_model_to_amplifier_model(
            sdk_model_to_copilot_model(self._model(self._prices()))
        )

        assert info.pricing_details == {
            "version": 1,
            "kind": "fixed",
            "currency": "USD",
            "unit": "per_million_tokens",
            "basis": "standard_global",
            "modifiers": {},
            "rates": {
                "input": "2",
                "output": "10",
                "cache_read": "0.1",
                "cache_write_5m": "2.5",
                "cache_write_1h": "4",
            },
        }
        core = getattr(info, "pricing", None)
        if "pricing" in type(info).model_fields:
            assert core is not None
            assert core.input_per_million == 2.0
            assert core.cache_write_per_million == 2.5

    def test_tiered_model_leaves_core_pricing_unset(self) -> None:
        from amplifier_module_provider_github_copilot.models import (
            copilot_model_to_amplifier_model,
            sdk_model_to_copilot_model,
        )

        longer = MockModelBillingTokenPricesLongContext(
            max_prompt_tokens=936_000,
            input_price=400.0,
            output_price=1500.0,
            cache_read_price=20.0,
            cache_write_price=500.0,
        )
        info = copilot_model_to_amplifier_model(
            sdk_model_to_copilot_model(self._model(self._prices(long_context=longer)))
        )

        details = info.pricing_details
        assert details is not None
        assert details["kind"] == "tiered"
        assert details["threshold_tokens"] == 200_000
        assert details["tiers"][0]["up_to"] == 200_000
        assert details["tiers"][1]["above"] == 200_000
        assert details["tiers"][1]["rates"]["input"] == "4"
        assert getattr(info, "pricing", None) is None

    def test_unpriced_model_has_no_price_fields(self) -> None:
        from amplifier_module_provider_github_copilot.models import (
            copilot_model_to_amplifier_model,
            sdk_model_to_copilot_model,
        )

        info = copilot_model_to_amplifier_model(sdk_model_to_copilot_model(self._model(None)))

        assert info.pricing_details is None
        assert getattr(info, "pricing", None) is None


class TestResolveEffectiveWindow:
    """resolve_effective_window picks the tier budget, guarding the 0 sentinel.

    Pure, sync, no SDK imports — the tier selection mechanism that get_info()
    delegates to. Contract: provider-protocol:get_info:MUST:5
    """

    def _info(self, default: int, long: int, ceiling: int = 1_000_000) -> Any:
        from amplifier_module_provider_github_copilot.models import CopilotModelInfo

        return CopilotModelInfo(
            id="m",
            name="M",
            context_window=ceiling,
            max_output_tokens=64_000,
            context_window_default=default,
            context_window_long=long,
        )

    def test_long_tier_selected_when_enabled(self) -> None:
        from amplifier_module_provider_github_copilot.models import (
            resolve_effective_window,
        )

        info = self._info(default=200_000, long=936_000)
        assert resolve_effective_window(info, enable_long_context=True) == 936_000

    def test_default_tier_selected_when_disabled(self) -> None:
        from amplifier_module_provider_github_copilot.models import (
            resolve_effective_window,
        )

        info = self._info(default=200_000, long=936_000)
        assert resolve_effective_window(info, enable_long_context=False) == 200_000

    def test_zero_sentinel_passes_through_for_static_fallback(self) -> None:
        from amplifier_module_provider_github_copilot.models import (
            resolve_effective_window,
        )

        # Old-cache / unknown shape: both budgets 0. The resolver returns the 0
        # sentinel verbatim so the caller (get_info) routes to the static policy
        # window instead of mistaking the display ceiling for a compaction budget.
        info = self._info(default=0, long=0, ceiling=128_000)
        assert resolve_effective_window(info, enable_long_context=False) == 0
        assert resolve_effective_window(info, enable_long_context=True) == 0


# =============================================================================
# Phase 1a: CopilotModelInfo → amplifier_core.ModelInfo (Kernel Contract)
# Contract: sdk-boundary:ModelDiscovery:MUST:3
# =============================================================================


class TestCopilotToAmplifierModelInfoTranslation:
    """Test translation from CopilotModelInfo to amplifier_core.ModelInfo.

    Contract: sdk-boundary:ModelDiscovery:MUST:3
    - MUST translate CopilotModelInfo to amplifier_core.ModelInfo (kernel contract)
    """

    def test_to_amplifier_model_info_maps_all_fields(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:3

        MUST translate CopilotModelInfo to amplifier_core.ModelInfo.
        MUST map: id, display_name, context_window, max_output_tokens, capabilities.
        """
        from amplifier_core import ModelInfo as AmplifierModelInfo

        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            copilot_model_to_amplifier_model,
        )

        copilot_model = CopilotModelInfo(
            id="claude-sonnet-4-5",
            name="Claude Sonnet 4.5",
            context_window=200000,
            max_output_tokens=32000,
            supports_vision=True,
            supports_reasoning_effort=False,
        )

        result = copilot_model_to_amplifier_model(copilot_model)

        assert isinstance(result, AmplifierModelInfo)
        assert result.id == "claude-sonnet-4-5"
        assert result.display_name == "Claude Sonnet 4.5"
        assert result.context_window == 200000
        assert result.max_output_tokens == 32000

    def test_capabilities_include_vision_when_supported(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:3

        MUST include 'vision' in capabilities list when model supports vision.
        """
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            copilot_model_to_amplifier_model,
        )

        model_with_vision = CopilotModelInfo(
            id="test",
            name="Test",
            context_window=100000,
            max_output_tokens=32000,
            supports_vision=True,
        )
        model_without_vision = CopilotModelInfo(
            id="test2",
            name="Test 2",
            context_window=100000,
            max_output_tokens=32000,
            supports_vision=False,
        )

        result_with = copilot_model_to_amplifier_model(model_with_vision)
        result_without = copilot_model_to_amplifier_model(model_without_vision)

        assert "vision" in result_with.capabilities
        assert "vision" not in result_without.capabilities

    def test_capabilities_include_thinking_when_reasoning_supported(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:3

        MUST include 'thinking' in capabilities when model supports reasoning effort.
        """
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            copilot_model_to_amplifier_model,
        )

        model_with_reasoning = CopilotModelInfo(
            id="test",
            name="Test",
            context_window=100000,
            max_output_tokens=32000,
            supports_reasoning_effort=True,
        )

        result = copilot_model_to_amplifier_model(model_with_reasoning)

        assert "thinking" in result.capabilities

    def test_all_models_have_streaming_and_tools_capabilities(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:3

        All GitHub Copilot models support streaming and tools.
        """
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            copilot_model_to_amplifier_model,
        )

        model = CopilotModelInfo(
            id="any-model",
            name="Any Model",
            context_window=100000,
            max_output_tokens=32000,
        )

        result = copilot_model_to_amplifier_model(model)

        assert "streaming" in result.capabilities
        assert "tools" in result.capabilities


# =============================================================================
# Phase 3: Provider.list_models() Dynamic Integration
# Contract: sdk-boundary:ModelDiscovery:MUST:1
# =============================================================================


class TestProviderListModelsDynamic:
    """Test that provider.list_models() uses SDK dynamically.

    Contract: sdk-boundary:ModelDiscovery:MUST:1
    - MUST fetch models from SDK list_models() API
    """

    @pytest.mark.asyncio
    async def test_provider_list_models_calls_fetch_models(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:1

        provider.list_models() MUST call the uncached catalog helper.
        This test verifies the provider uses dynamic SDK fetch, not static YAML.
        """
        from unittest.mock import patch

        from amplifier_core import ModelInfo as AmplifierModelInfo

        from amplifier_module_provider_github_copilot.provider import (
            GitHubCopilotProvider,
        )

        # Create provider
        provider = GitHubCopilotProvider()

        # Create a unique model that would only come from SDK
        # (different from any YAML config models)
        sdk_only_model = AmplifierModelInfo(
            id="sdk-unique-model-xyz",  # Not in any YAML config
            display_name="SDK-Only Model XYZ",
            context_window=999999,
            max_output_tokens=88888,
            capabilities=["streaming", "tools"],
            defaults={},
        )

        # Patch fetch_and_map_models to return our unique model
        # fetch_and_map_models now returns (amplifier_models, copilot_models) tuple
        with patch(
            "amplifier_module_provider_github_copilot.provider.discover_and_map_models"
        ) as mock_fetch:
            # Create matching CopilotModelInfo for the tuple
            from amplifier_module_provider_github_copilot.sdk_adapter.model_translation import (
                CopilotModelInfo,
            )

            copilot_model = CopilotModelInfo(
                id="sdk-unique-model-xyz",
                name="SDK-Only Model XYZ",
                context_window=999999,
                max_output_tokens=88888,
            )
            mock_fetch.return_value = [sdk_only_model]
            assert copilot_model.id == sdk_only_model.id

            result = await provider.list_models()

        # Verify fetch was called
        mock_fetch.assert_called_once()

        # Verify we got the SDK model, not YAML config
        assert len(result) == 1
        assert result[0].id == "sdk-unique-model-xyz"
        assert result[0].context_window == 999999

    @pytest.mark.asyncio
    async def test_provider_list_models_ignores_cache_on_sdk_failure(self) -> None:
        """A populated disk cache cannot mask failure of the authentic catalog."""
        from unittest.mock import patch

        from amplifier_core import ModelInfo as AmplifierModelInfo

        from amplifier_module_provider_github_copilot.models import CopilotModelInfo
        from amplifier_module_provider_github_copilot.provider import (
            GitHubCopilotProvider,
        )

        provider = GitHubCopilotProvider()

        # Cached model
        cached_model = CopilotModelInfo(
            id="cached-model",
            name="Cached Model",
            context_window=100000,
            max_output_tokens=16000,
        )

        # Simulate SDK failure + cache hit
        with (
            patch(
                "amplifier_module_provider_github_copilot.provider.discover_and_map_models",
                side_effect=Exception("SDK unavailable"),
            ),
            patch(
                "amplifier_module_provider_github_copilot.provider.read_cache",
                return_value=[cached_model],
            ),
            patch(
                "amplifier_module_provider_github_copilot.models.copilot_model_to_amplifier_model"
            ) as mock_convert,
        ):
            mock_convert.return_value = AmplifierModelInfo(
                id="cached-model",
                display_name="Cached Model",
                context_window=100000,
                max_output_tokens=16000,
                capabilities=["streaming", "tools"],
                defaults={},
            )

            with pytest.raises(Exception, match="SDK unavailable"):
                await provider.list_models()
            mock_convert.assert_not_called()

    @pytest.mark.asyncio
    async def test_provider_list_models_does_not_write_cache_on_success(self) -> None:
        """Successful catalog calls do not warm any legacy cache."""
        from unittest.mock import patch

        from amplifier_core import ModelInfo as AmplifierModelInfo

        from amplifier_module_provider_github_copilot.models import CopilotModelInfo
        from amplifier_module_provider_github_copilot.provider import (
            GitHubCopilotProvider,
        )

        provider = GitHubCopilotProvider()

        copilot_model = CopilotModelInfo(
            id="test-model",
            name="Test Model",
            context_window=200000,
            max_output_tokens=32000,
        )

        amplifier_model = AmplifierModelInfo(
            id="test-model",
            display_name="Test Model",
            context_window=200000,
            max_output_tokens=32000,
            capabilities=["streaming", "tools"],
            defaults={},
        )

        write_cache_called = False

        def mock_write_cache(models: Any) -> None:
            nonlocal write_cache_called
            write_cache_called = True

        # fetch_and_map_models now returns (amplifier_models, copilot_models) tuple
        # The provider uses copilot_models for caching directly
        with (
            patch(
                "amplifier_module_provider_github_copilot.provider.discover_and_map_models",
                return_value=[amplifier_model],
            ),
            patch(
                "amplifier_module_provider_github_copilot.model_cache.write_cache",
                side_effect=mock_write_cache,
            ),
        ):
            result = await provider.list_models()

        assert len(result) == 1
        assert not write_cache_called
        assert copilot_model.id == amplifier_model.id

    @pytest.mark.asyncio
    async def test_provider_list_models_raises_when_both_sdk_and_cache_fail(self) -> None:
        """Contract: behaviors:ModelDiscoveryError:MUST:1

        When SDK fails AND cache is empty, MUST raise ProviderUnavailableError.
        """
        from unittest.mock import patch

        from amplifier_core import ProviderUnavailableError

        from amplifier_module_provider_github_copilot.provider import (
            GitHubCopilotProvider,
        )

        provider = GitHubCopilotProvider()

        with (
            patch(
                "amplifier_module_provider_github_copilot.provider.discover_and_map_models",
                side_effect=ProviderUnavailableError("SDK unavailable"),
            ),
            patch(
                "amplifier_module_provider_github_copilot.provider.read_cache",
                return_value=None,  # Empty cache
            ),
        ):
            with pytest.raises(ProviderUnavailableError) as exc_info:
                await provider.list_models()

        assert "SDK unavailable" in str(exc_info.value)


# =============================================================================
# Phase 1e: CopilotClientWrapper.list_models()
# =============================================================================


class TestCopilotClientWrapperListModels:
    """Test CopilotClientWrapper.list_models() method.

    Contract: sdk-boundary:Models:MUST:1
    - SDK public typed rpc.models.list() preserves advertised max_output_tokens
    """

    @pytest.mark.asyncio
    async def test_client_wrapper_list_models_returns_sdk_models(self) -> None:
        """Contract: sdk-boundary:Models:MUST:1

        list_models() returns SDK typed model objects (translation happens elsewhere).
        """
        from amplifier_module_provider_github_copilot.sdk_adapter.client import (
            CopilotClientWrapper,
        )

        sdk_model = make_sdk_model_info(model_id="claude-opus-4.5", name="Claude Opus 4.5")
        mock_sdk_client = MagicMock()
        mock_sdk_client.rpc.models.list = AsyncMock(return_value=MagicMock(models=[sdk_model]))

        wrapper = CopilotClientWrapper(sdk_client=mock_sdk_client)
        result = await wrapper.list_models()

        assert len(result) == 1
        assert result[0].id == "claude-opus-4.5"
        assert result[0].name == "Claude Opus 4.5"
        mock_sdk_client.rpc.models.list.assert_awaited_once()
        mock_sdk_client.list_models.assert_not_called()

    @pytest.mark.asyncio
    async def test_client_wrapper_list_models_lazy_init(self) -> None:
        """Contract: sdk-boundary:Models:MUST:1

        list_models() should work with lazy-initialized client.
        """
        from amplifier_module_provider_github_copilot.sdk_adapter.client import (
            CopilotClientWrapper,
        )

        # Create wrapper without injected client
        wrapper = CopilotClientWrapper()

        # Inject a mock client directly to test the path
        mock_sdk_client = MagicMock()
        mock_sdk_client.rpc.models.list = AsyncMock(
            return_value=MagicMock(models=[make_sdk_model_info()])
        )
        wrapper._owned_client = mock_sdk_client  # type: ignore[attr-defined]

        result = await wrapper.list_models()

        mock_sdk_client.rpc.models.list.assert_awaited_once()
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_typed_model_list_is_cached_across_concurrent_calls(self) -> None:
        """One typed RPC per connected wrapper, like the SDK convenience API."""
        from amplifier_module_provider_github_copilot.sdk_adapter.client import (
            CopilotClientWrapper,
        )

        sdk_model = make_sdk_model_info()
        sdk = MagicMock()
        sdk.rpc.models.list = AsyncMock(return_value=MagicMock(models=[sdk_model]))
        wrapper = CopilotClientWrapper(sdk_client=sdk)

        results = await asyncio.gather(*(wrapper.list_models() for _ in range(5)))
        assert all(models == [sdk_model] for models in results)
        assert results[0] is not results[1]
        results[0].clear()
        assert (await wrapper.list_models()) == [sdk_model]
        sdk.rpc.models.list.assert_awaited_once()


# =============================================================================
# Phase 1a: SDK list_models() Integration
# Contract: sdk-boundary:ModelDiscovery:MUST:1
# =============================================================================


class TestFetchModelsFromSDK:
    """Test that models are fetched from SDK list_models() API.

    Contract: sdk-boundary:ModelDiscovery:MUST:1
    - MUST fetch models from SDK list_models() API
    """

    @pytest.mark.asyncio
    async def test_fetch_returns_copilot_model_info_list(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:2

        fetch_models MUST return list[CopilotModelInfo], not SDK types.
        """
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            fetch_models,
        )

        mock_client = MagicMock()
        mock_client.list_models = AsyncMock(return_value=[make_sdk_model_info()])

        result = await fetch_models(mock_client)

        assert len(result) == 1
        assert isinstance(result[0], CopilotModelInfo)


# =============================================================================
# Phase 1a: No Hardcoded Model Lists
# Contract: sdk-boundary:ModelDiscovery:MUST_NOT:1
# =============================================================================


class TestNoHardcodedModelLists:
    """Verify no hardcoded model lists exist in production code.

    Contract: sdk-boundary:ModelDiscovery:MUST_NOT:1
    - MUST NOT use hardcoded model lists in production code
    """

    def test_no_bundled_model_limits_dict(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST_NOT:1

        There MUST NOT be a BUNDLED_MODEL_LIMITS dict or similar hardcoded fallback.
        This is hardcoding disguised as a variable.
        """
        import amplifier_module_provider_github_copilot.provider as provider_module

        # These names indicate hardcoded model data
        forbidden_names = [
            "BUNDLED_MODEL_LIMITS",
            "MODEL_LIMITS",
            "HARDCODED_MODELS",
            "FALLBACK_MODELS",
            "STATIC_MODELS",
            "DEFAULT_MODELS_LIST",
        ]

        for name in forbidden_names:
            assert not hasattr(provider_module, name), (
                f"Found '{name}' in provider.py — contract "
                "sdk-boundary:ModelDiscovery:MUST_NOT:1 violated. "
                "Models must come from SDK, not hardcoded dicts."
            )

    def test_models_yaml_contains_policy_not_catalog(self) -> None:
        """Contract: ARCHITECTURE.md line 71

        models.yaml contains default model POLICY, not a model catalog.
        It should have defaults.model but NOT expose a models list field.
        """
        from amplifier_module_provider_github_copilot.config_loader import load_models_config

        models_config = load_models_config()

        # Should have defaults (policy) with correct default model
        assert models_config.defaults["model"] == "auto"

        # ProviderConfig no longer exposes a .models field — catalog comes from SDK
        assert not hasattr(models_config, "models"), (
            "ProviderConfig.models was removed — model catalog must come from SDK, "
            "not config. Contract: behaviors:ModelDiscoveryError:MUST_NOT:1"
        )


# =============================================================================
# Error Handling Tests
# Contract: behaviors:ModelDiscoveryError
# =============================================================================


class TestModelDiscoveryErrors:
    """Test error handling when SDK model discovery fails.

    Contract: behaviors:ModelDiscoveryError:MUST:1-2
    Contract: behaviors:ModelDiscoveryError:MUST_NOT:1
    """

    @pytest.mark.asyncio
    async def test_error_message_includes_reason(self) -> None:
        """Contract: behaviors:ModelDiscoveryError:MUST:2

        Error message MUST include reason for failure.
        """
        from amplifier_core import ProviderUnavailableError

        from amplifier_module_provider_github_copilot.models import fetch_models

        mock_client = MagicMock(spec=_MockSDKClient)
        mock_client.list_models = AsyncMock(side_effect=ConnectionError("Network unreachable"))

        with pytest.raises(ProviderUnavailableError) as exc_info:
            await fetch_models(mock_client)

        error_msg = str(exc_info.value)
        # Should contain the documented error message prefix
        # Contract: behaviors:ModelDiscoveryError:MUST:2
        assert "Failed to fetch models from SDK" in error_msg
        assert "SDK connection unavailable" in error_msg


# =============================================================================
# Three-Medium Architecture: Fail-Fast Configuration Loading
# Contract: behaviors:ConfigLoading:MUST:1
# =============================================================================


class TestConfigurationFailFast:
    """Test fail-fast behavior for configuration loading.

    Contract: behaviors:ConfigLoading:MUST:1
    Three-Medium Architecture: YAML is authoritative, fail-fast on missing.
    """

    def test_load_fallback_values_succeeds_with_valid_yaml(self) -> None:
        """Contract: behaviors:ConfigLoading:MUST:1

        Valid models.yaml should load fallback values successfully.
        """
        from amplifier_module_provider_github_copilot.models import (
            get_default_context_window,
            get_default_max_output_tokens,
        )

        # Should return values from models.yaml fallbacks section
        context_window = get_default_context_window()
        max_output_tokens = get_default_max_output_tokens()

        assert context_window == 128000, "Expected fallback context_window from YAML"
        assert max_output_tokens == 16384, "Expected fallback max_output_tokens from YAML"

    def test_configuration_error_raised_when_yaml_missing(self) -> None:
        """Contract: behaviors:ConfigLoading:MUST:1

        ConfigurationError raised when config/models.py is corrupted/missing data.
        Three-Medium Architecture: fail-fast, no hardcoded Python fallbacks.

        Updated: patches FALLBACKS = None to simulate broken installation.
        sys.modules patching does not intercept already-loaded relative imports;
        patch.object on the module attribute is the correct approach here.
        """
        from unittest.mock import patch

        from amplifier_module_provider_github_copilot._compat import ConfigurationError
        from amplifier_module_provider_github_copilot.config import (
            _models as _config_models,
        )
        from amplifier_module_provider_github_copilot.config_loader import (
            _load_model_fallback_values,  # pyright: ignore[reportPrivateUsage]
        )

        # Simulate broken installation: FALLBACKS is not a dict (e.g. None)
        with patch.object(_config_models, "FALLBACKS", None):
            _load_model_fallback_values.cache_clear()  # pyright: ignore[reportPrivateUsage]
            with pytest.raises(ConfigurationError) as exc_info:
                _load_model_fallback_values()  # pyright: ignore[reportPrivateUsage]

            assert "config/_models.py" in str(exc_info.value)

        # Clear cache after test to restore normal behavior
        _load_model_fallback_values.cache_clear()  # pyright: ignore[reportPrivateUsage]

    def test_configuration_error_raised_when_fallbacks_missing(self) -> None:
        """Contract: behaviors:ConfigLoading:MUST:1

        ConfigurationError raised when FALLBACKS dict has no required keys.

        Updated: patch config.models.FALLBACKS directly (not importlib.resources).
        """
        from unittest.mock import patch

        from amplifier_module_provider_github_copilot._compat import ConfigurationError
        from amplifier_module_provider_github_copilot.config import (
            _models as _config_models,
        )
        from amplifier_module_provider_github_copilot.config_loader import (
            _load_model_fallback_values,  # pyright: ignore[reportPrivateUsage]
        )

        # Clear cache before test
        _load_model_fallback_values.cache_clear()  # pyright: ignore[reportPrivateUsage]

        # Patch FALLBACKS to empty dict — all required keys missing
        with patch.object(_config_models, "FALLBACKS", {}):
            with pytest.raises(ConfigurationError) as exc_info:
                _load_model_fallback_values()  # pyright: ignore[reportPrivateUsage]

            assert "fallbacks" in str(exc_info.value)

        # Clear cache after test
        _load_model_fallback_values.cache_clear()  # pyright: ignore[reportPrivateUsage]

    def test_configuration_error_raised_when_required_keys_missing(self) -> None:
        """Contract: behaviors:ConfigLoading:MUST:1

        ConfigurationError raised when required key missing from FALLBACKS.

        Updated: patch config.models.FALLBACKS directly (not importlib.resources).
        """
        from unittest.mock import patch

        from amplifier_module_provider_github_copilot._compat import ConfigurationError
        from amplifier_module_provider_github_copilot.config import (
            _models as _config_models,
        )
        from amplifier_module_provider_github_copilot.config_loader import (
            _load_model_fallback_values,  # pyright: ignore[reportPrivateUsage]
        )

        # Clear cache before test
        _load_model_fallback_values.cache_clear()  # pyright: ignore[reportPrivateUsage]

        # Patch FALLBACKS with only context_window — max_output_tokens missing
        with patch.object(_config_models, "FALLBACKS", {"context_window": 128000}):
            with pytest.raises(ConfigurationError) as exc_info:
                _load_model_fallback_values()  # pyright: ignore[reportPrivateUsage]

            assert "max_output_tokens" in str(exc_info.value)

        # Clear cache after test
        _load_model_fallback_values.cache_clear()  # pyright: ignore[reportPrivateUsage]

    def test_configuration_error_raised_when_yaml_invalid(self) -> None:
        """Contract: behaviors:ConfigLoading:MUST:1

        ConfigurationError raised when FALLBACKS is not a dict (corrupted config).

        Updated: patch config.models.FALLBACKS to a non-dict value to trigger
        the isinstance(fallbacks, dict) guard in config_loader.py.
        """
        from unittest.mock import patch

        from amplifier_module_provider_github_copilot._compat import ConfigurationError
        from amplifier_module_provider_github_copilot.config import (
            _models as _config_models,
        )
        from amplifier_module_provider_github_copilot.config_loader import (
            _load_model_fallback_values,  # pyright: ignore[reportPrivateUsage]
        )

        # Clear cache before test
        _load_model_fallback_values.cache_clear()  # pyright: ignore[reportPrivateUsage]

        # Patch FALLBACKS to a non-dict (simulates corrupted/invalid config)
        with patch.object(_config_models, "FALLBACKS", "invalid_string"):
            with pytest.raises(ConfigurationError) as exc_info:
                _load_model_fallback_values()  # pyright: ignore[reportPrivateUsage]

            assert "config/_models.py" in str(exc_info.value)

        # Clear cache after test
        _load_model_fallback_values.cache_clear()  # pyright: ignore[reportPrivateUsage]


# =============================================================================
# Edge Cases: SDK Model Translation
# Contract: sdk-boundary:ModelDiscovery:MUST:2
# =============================================================================


class TestSDKModelEdgeCases:
    """Test edge cases in SDK model translation.

    Contract: sdk-boundary:ModelDiscovery:MUST:2
    """

    def test_negative_max_output_tokens_uses_fallback(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:2

        When derived max_output_tokens is <= 0, use fallback from YAML.
        Edge case: context_window < max_prompt_tokens
        """
        from amplifier_module_provider_github_copilot.models import (
            get_default_max_output_tokens,
            sdk_model_to_copilot_model,
        )

        # Create SDK model where context_window < max_prompt_tokens
        sdk_model = MockSDKModelInfo(
            id="test-model",
            name="Test Model",
            capabilities=MockModelCapabilities(
                supports=MockModelSupports(vision=False),
                limits=MockModelLimits(
                    max_context_window_tokens=100000,
                    max_prompt_tokens=150000,  # Greater than context_window!
                ),
            ),
        )

        result = sdk_model_to_copilot_model(sdk_model)

        # Should use fallback because 100000 - 150000 = -50000 <= 0
        assert result.max_output_tokens == get_default_max_output_tokens()
        assert result.max_output_tokens > 0

    def test_reasoning_effort_defaults_populated(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:3

        Reasoning effort fields should be included in defaults when present.
        """
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            copilot_model_to_amplifier_model,
        )

        model = CopilotModelInfo(
            id="claude-thinking",
            name="Claude Thinking",
            context_window=200000,
            max_output_tokens=32000,
            supports_vision=False,
            supports_reasoning_effort=True,
            supported_reasoning_efforts=("low", "medium", "high"),
            default_reasoning_effort="medium",
        )

        result = copilot_model_to_amplifier_model(model)

        assert "thinking" in result.capabilities
        assert result.defaults["reasoning_effort"] == "medium"
        assert result.defaults["supported_reasoning_efforts"] == ["low", "medium", "high"]


# =============================================================================
# Full Translation Chain: fetch_and_map_models
# Contract: sdk-boundary:ModelDiscovery:MUST:1,2,3
# =============================================================================


class TestFetchAndMapModels:
    """Test the full translation chain via fetch_and_map_models.

    Contract: sdk-boundary:ModelDiscovery:MUST:1,2,3

    Note: Uses real_model_discovery fixture to bypass autouse mock.
    """

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("real_model_discovery")
    async def test_fetch_and_map_returns_amplifier_models(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:1,2,3

        fetch_and_map_models chains: SDK → CopilotModelInfo → AmplifierModelInfo
        Returns tuple of (amplifier_models, copilot_models) for caching.
        """
        from amplifier_module_provider_github_copilot.models import fetch_and_map_models

        mock_client = MagicMock()
        mock_client.list_models = AsyncMock(
            return_value=[
                make_sdk_model_info(
                    model_id="claude-opus-4.5",
                    name="Claude Opus 4.5",
                    context_window=200000,
                    max_prompt_tokens=168000,
                    supports_vision=True,
                ),
            ]
        )

        amplifier_models, copilot_models = await fetch_and_map_models(mock_client)

        # Verify amplifier models
        assert len(amplifier_models) == 1
        model = amplifier_models[0]
        assert model.id == "claude-opus-4.5"
        assert model.display_name == "Claude Opus 4.5"
        # context_window now reflects the default-tier budget (context_window_default),
        # not the SDK display ceiling. For a model without billing, the default budget
        # equals max_prompt_tokens (168000), so the context column shows 168000.
        # Contract: sdk-boundary:ModelDiscovery:MUST:3 (context column = default-tier budget)
        assert model.context_window == 168000
        assert model.max_output_tokens == 32000  # 200000 - 168000
        assert "vision" in model.capabilities
        assert "streaming" in model.capabilities
        assert "tools" in model.capabilities

        # Verify copilot models (for caching)
        assert len(copilot_models) == 1
        assert copilot_models[0].id == "claude-opus-4.5"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("real_model_discovery")
    async def test_fetch_and_map_propagates_errors(self) -> None:
        """Contract: behaviors:ModelDiscoveryError:MUST:1

        fetch_and_map_models propagates SDK errors as ProviderUnavailableError.
        """
        from amplifier_core import ProviderUnavailableError

        from amplifier_module_provider_github_copilot.models import fetch_and_map_models

        mock_client = MagicMock()
        mock_client.list_models = AsyncMock(side_effect=ConnectionError("SDK unavailable"))

        with pytest.raises(ProviderUnavailableError):
            await fetch_and_map_models(mock_client)


# =============================================================================
# Test: model_translation edge cases
# Coverage: sdk_adapter/model_translation.py lines 90-93, 100-101, 123-124
# =============================================================================


class TestModelTranslationEdgeCases:
    """Test sdk_model_to_copilot_model with malformed SDK data.

    The SDK may return partial model info. Translation must handle None values.
    """

    def test_translate_sdk_model_with_none_capabilities(self) -> None:
        """SDK model with capabilities=None uses defaults.

        Coverage: model_translation.py lines 90-93
        """
        from types import SimpleNamespace

        from amplifier_module_provider_github_copilot.sdk_adapter.model_translation import (
            sdk_model_to_copilot_model,
        )

        # SDK model with no capabilities (complete shape)
        sdk_model = SimpleNamespace(
            id="test-model",
            name="Test Model",
            capabilities=None,
            billing=None,
            supported_reasoning_efforts=None,
            default_reasoning_effort=None,
        )

        result = sdk_model_to_copilot_model(sdk_model)

        assert result.id == "test-model"
        # Uses defaults from config when capabilities is None
        assert result.context_window > 0
        assert result.max_output_tokens > 0

    def test_translate_sdk_model_with_none_limits(self) -> None:
        """SDK model with capabilities.limits=None uses defaults.

        Coverage: model_translation.py lines 100-101
        """
        from types import SimpleNamespace

        from amplifier_module_provider_github_copilot.sdk_adapter.model_translation import (
            sdk_model_to_copilot_model,
        )

        # SDK model with capabilities but no limits
        sdk_model = SimpleNamespace(
            id="test-model",
            name="Test Model",
            capabilities=SimpleNamespace(
                limits=None,
                supports=SimpleNamespace(vision=True, reasoning_effort=False),
            ),
            billing=None,
            supported_reasoning_efforts=None,
            default_reasoning_effort=None,
        )

        result = sdk_model_to_copilot_model(sdk_model)

        assert result.id == "test-model"
        assert result.context_window > 0

    def test_translate_sdk_model_with_none_supports(self) -> None:
        """SDK model with capabilities.supports=None defaults to False.

        Coverage: model_translation.py lines 123-124
        """
        from types import SimpleNamespace

        from amplifier_module_provider_github_copilot.sdk_adapter.model_translation import (
            sdk_model_to_copilot_model,
        )

        # SDK model with capabilities but no supports
        sdk_model = SimpleNamespace(
            id="test-model",
            name="Test Model",
            capabilities=SimpleNamespace(
                limits=SimpleNamespace(
                    max_context_window_tokens=100000,
                    max_prompt_tokens=80000,
                ),
                supports=None,
            ),
            billing=None,
            supported_reasoning_efforts=None,
            default_reasoning_effort=None,
        )

        result = sdk_model_to_copilot_model(sdk_model)

        assert result.id == "test-model"
        # Vision/reasoning should default to False when supports is None
        assert result.supports_vision is False
        assert result.supports_reasoning_effort is False


# =============================================================================
# _format_long_millions helper
# Contract: sdk-boundary:ModelDiscovery:MUST:3
# =============================================================================


class TestFormatLongMillions:
    """Unit tests for the _format_long_millions rounding/formatting helper.

    Contract: sdk-boundary:ModelDiscovery:MUST:3
    """

    def _fmt(self, tokens: int) -> str:
        from amplifier_module_provider_github_copilot.models import _format_long_millions

        return _format_long_millions(tokens)

    def test_exactly_one_million(self) -> None:
        """1_000_000 tokens -> '1.0M'."""
        assert self._fmt(1_000_000) == "1.0M"

    def test_one_point_zero_five_million(self) -> None:
        """1_050_000 tokens -> '1.05M'."""
        assert self._fmt(1_050_000) == "1.05M"

    def test_opus_tier_sum_one_million(self) -> None:
        """936_000 + 64_000 = 1_000_000 -> '1.0M'."""
        assert self._fmt(936_000 + 64_000) == "1.0M"

    def test_gpt_tier_sum_one_point_zero_five_million(self) -> None:
        """922_000 + 128_000 = 1_050_000 -> '1.05M'."""
        assert self._fmt(922_000 + 128_000) == "1.05M"

    def test_just_under_one_million_rounds_to_one(self) -> None:
        """999_999 rounds to '1.0M' (two-decimal rounding, trailing zeros
        stripped, one fractional digit guaranteed)."""
        assert self._fmt(999_999) == "1.0M"

    def test_hundred_million_keeps_one_fractional_digit(self) -> None:
        """100_000_000 -> '100.0M' (integer result still carries '.0')."""
        assert self._fmt(100_000_000) == "100.0M"


# =============================================================================
# Tier-aware capabilities: reasoning= and long= tokens, context column
# Contract: sdk-boundary:ModelDiscovery:MUST:3
# =============================================================================


class TestTierAwareModelDisplay:
    """Tier-aware enrichment of the capabilities list and context column.

    Contract: sdk-boundary:ModelDiscovery:MUST:3
    - MUST map: id, display_name, context_window, max_output_tokens, capabilities
    - capabilities MUST include reasoning= and long= tokens derived from
      CopilotModelInfo SDK metadata; defaults dict MUST be preserved.
    """

    def _make(
        self,
        *,
        supports_vision: bool = False,
        supports_reasoning_effort: bool = False,
        supported_reasoning_efforts: tuple[str, ...] = (),
        default_reasoning_effort: str | None = None,
        context_window: int = 200_000,
        max_output_tokens: int = 32_000,
        context_window_default: int = 0,
        context_window_long: int = 0,
    ) -> Any:
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            copilot_model_to_amplifier_model,
        )

        model = CopilotModelInfo(
            id="test-model",
            name="Test Model",
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            supports_vision=supports_vision,
            supports_reasoning_effort=supports_reasoning_effort,
            supported_reasoning_efforts=supported_reasoning_efforts,
            default_reasoning_effort=default_reasoning_effort,
            context_window_default=context_window_default,
            context_window_long=context_window_long,
        )
        return copilot_model_to_amplifier_model(model)

    def test_reasoning_token_with_default(self) -> None:
        """Contract: sdk-boundary:ModelDiscovery:MUST:3
        reasoning= token MUST include all effort levels VERBATIM and default= suffix.
        """
        result = self._make(
            supports_reasoning_effort=True,
            supported_reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
            default_reasoning_effort="medium",
        )
        reasoning_tokens = [c for c in result.capabilities if c.startswith("reasoning=")]
        assert len(reasoning_tokens) == 1
        assert reasoning_tokens[0] == "reasoning=low/medium/high/xhigh/max default=medium"

    def test_reasoning_token_without_default(self) -> None:
        """When default_reasoning_effort is None, no ' default=' substring in token."""
        result = self._make(
            supports_reasoning_effort=True,
            supported_reasoning_efforts=("low", "medium", "high"),
            default_reasoning_effort=None,
        )
        reasoning_tokens = [c for c in result.capabilities if c.startswith("reasoning=")]
        assert len(reasoning_tokens) == 1
        assert " default=" not in reasoning_tokens[0]
        assert reasoning_tokens[0] == "reasoning=low/medium/high"

    def test_no_reasoning_token_non_reasoning_model(self) -> None:
        """Non-reasoning models: no 'reasoning=' element and no 'thinking' element."""
        result = self._make(supports_reasoning_effort=False)
        assert not any(c.startswith("reasoning=") for c in result.capabilities)
        assert "thinking" not in result.capabilities

    def test_no_reasoning_token_when_efforts_empty(self) -> None:
        """reasoning_effort=True but empty efforts list -> no reasoning= token.
        'thinking' still appears (it reflects supports_reasoning_effort flag).
        """
        result = self._make(
            supports_reasoning_effort=True,
            supported_reasoning_efforts=(),
        )
        assert not any(c.startswith("reasoning=") for c in result.capabilities)
        assert "thinking" in result.capabilities

    def test_genuine_long_tier_one_million(self) -> None:
        """Genuine long tier (long > default > 0): 936_000 + 64_000 = 1_000_000 -> 'long=1.0M'."""
        result = self._make(
            max_output_tokens=64_000,
            context_window_default=200_000,
            context_window_long=936_000,
        )
        long_tokens = [c for c in result.capabilities if c.startswith("long=")]
        assert len(long_tokens) == 1
        assert long_tokens[0] == "long=1.0M"

    def test_genuine_long_tier_one_point_zero_five_million(self) -> None:
        """Genuine long tier (long > default > 0): 922_000 + 128_000 = 1_050_000 -> 'long=1.05M'."""
        result = self._make(
            max_output_tokens=128_000,
            context_window_default=200_000,
            context_window_long=922_000,
        )
        long_tokens = [c for c in result.capabilities if c.startswith("long=")]
        assert len(long_tokens) == 1
        assert long_tokens[0] == "long=1.05M"

    def test_no_long_token_when_same_windows(self) -> None:
        """No long= token when context_window_long == context_window_default."""
        result = self._make(
            context_window_default=168_000,
            context_window_long=168_000,
        )
        assert not any(c.startswith("long=") for c in result.capabilities)

    def test_zero_sentinel_no_long_token(self) -> None:
        """context_window_default=0 is the 0-sentinel: no long= token,
        returned context_window falls back to ceiling (model.context_window).
        """
        result = self._make(
            context_window=128_000,
            context_window_default=0,
            context_window_long=0,
        )
        assert not any(c.startswith("long=") for c in result.capabilities)
        assert result.context_window == 128_000

    def test_zero_sentinel_with_positive_long_no_long_token(self) -> None:
        """context_window_default=0 (0-sentinel) MUST suppress long= even when
        context_window_long is positive — the ``context_window_default > 0``
        guard, not just ``long > default``, gates the token.

        Mutation check: dropping the ``and context_window_default > 0`` clause
        would emit a long= token here (long=900_000 > default=0) and turn this
        test red.
        """
        result = self._make(
            max_output_tokens=64_000,
            context_window=128_000,
            context_window_default=0,
            context_window_long=900_000,
        )
        assert not any(c.startswith("long=") for c in result.capabilities)
        assert result.context_window == 128_000

    def test_context_column_uses_default_budget(self) -> None:
        """Tiered model: returned .context_window is the DEFAULT-tier budget, not the ceiling."""
        result = self._make(
            context_window=200_000,
            context_window_default=168_000,
            context_window_long=168_000,
        )
        assert result.context_window == 168_000

    def test_streaming_tools_always_present(self) -> None:
        """All GitHub Copilot models MUST have 'streaming' and 'tools' capabilities."""
        result = self._make()
        assert "streaming" in result.capabilities
        assert "tools" in result.capabilities

    def test_vision_present_iff_supports_vision(self) -> None:
        """'vision' in capabilities iff supports_vision=True."""
        with_vision = self._make(supports_vision=True)
        without_vision = self._make(supports_vision=False)
        assert "vision" in with_vision.capabilities
        assert "vision" not in without_vision.capabilities

    def test_thinking_present_iff_supports_reasoning_effort(self) -> None:
        """'thinking' in capabilities iff supports_reasoning_effort=True."""
        with_r = self._make(supports_reasoning_effort=True)
        without_r = self._make(supports_reasoning_effort=False)
        assert "thinking" in with_r.capabilities
        assert "thinking" not in without_r.capabilities

    def test_defaults_dict_preserved_for_reasoning_model(self) -> None:
        """Regression: defaults dict MUST still carry reasoning fields.

        Contract: sdk-boundary:ModelDiscovery:MUST:3
        The capabilities string is the human-readable view; defaults is the
        machine-readable source of truth and MUST NOT be removed.
        """
        result = self._make(
            supports_reasoning_effort=True,
            supported_reasoning_efforts=("low", "medium", "high"),
            default_reasoning_effort="medium",
        )
        assert result.defaults.get("reasoning_effort") == "medium"
        assert result.defaults.get("supported_reasoning_efforts") == ["low", "medium", "high"]


class TestFastCheapCapabilityTags:
    """Fast/cheap capability tags in copilot_model_to_amplifier_model().

    Contract: sdk-boundary:ModelDiscovery:MUST:3
    """

    @pytest.mark.parametrize(
        "model_id",
        [
            "claude-haiku-4.5",
            "claude-haiku-5.5",
            "claude-3.5-haiku",
            "claude-3-5-haiku-20241022",
            "gpt-6-luna",
            "gpt-6.1-luna",
            "gpt-6-luna-2026-11-01",
            "gemini-2.5-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "mai-code-2-flash",
            "mai-code-2-flash-picker",
            "gpt-4o-mini",
            "gpt-4.1-mini",
            "gpt-5-mini",
            "gpt-6-mini",
            "gpt-6-codex-mini",
            "o3-mini",
            "o4-mini",
            "gpt-4.1-nano",
            "gpt-5-nano",
            "gpt-6-nano",
            "private/GPT-6-Mini",
        ],
    )
    @pytest.mark.parametrize("catalog", [False, True])
    def test_lightweight_models_tagged_fast_and_cheap(self, model_id: str, catalog: bool) -> None:
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            copilot_model_to_amplifier_model,
        )

        model = CopilotModelInfo(
            id=model_id,
            name=model_id,
            context_window=200_000,
            max_output_tokens=16_000,
        )
        result = copilot_model_to_amplifier_model(model, catalog=catalog)
        assert "fast" in result.capabilities
        assert "cheap" in result.capabilities

    @pytest.mark.parametrize(
        "model_id",
        [
            "auto",
            "gpt-5.6-sol-fast",
            "gpt-6-sol-fast",
            "claude-opus-4.8-fast",
            "claude-sonnet-5-fast",
            "gpt-6-astra-fast",
            "gpt-6-terra-fast",
            "claude-opus-5.5",
            "claude-sonnet-5.5",
            "claude-fable-5.1",
            "gpt-6.2-sol",
            "gpt-6.3-astra",
            "gpt-6-terra",
            "gpt-6-codex",
            "gemini-3-pro",
            "o4-mini-deep-research",
            "UnknownVendor-Canary",
        ],
    )
    @pytest.mark.parametrize("catalog", [False, True])
    def test_flagship_speed_tier_and_auto_not_tagged_fast_or_cheap(
        self, model_id: str, catalog: bool
    ) -> None:
        from amplifier_module_provider_github_copilot.models import (
            CopilotModelInfo,
            copilot_model_to_amplifier_model,
        )

        model = CopilotModelInfo(
            id=model_id,
            name=model_id,
            context_window=200_000,
            max_output_tokens=32_000,
        )
        result = copilot_model_to_amplifier_model(model, catalog=catalog)
        assert "fast" not in result.capabilities
        assert "cheap" not in result.capabilities

    def test_sdk_picker_categories_drive_fast_and_cheap_tags(self) -> None:
        from types import SimpleNamespace

        from copilot.rpc import ModelPickerCategory, ModelPickerPriceCategory

        from amplifier_module_provider_github_copilot.models import (
            copilot_model_to_amplifier_model,
            sdk_model_to_copilot_model,
        )

        # Lightweight category with low price -> fast + cheap, even on unfamiliar ID
        lightweight_low = make_sdk_model_info(model_id="grok-code-fast-1", name="Grok Code Fast")
        lightweight_low.model_picker_category = ModelPickerCategory.LIGHTWEIGHT  # type: ignore[attr-defined]
        lightweight_low.model_picker_price_category = ModelPickerPriceCategory.LOW  # type: ignore[attr-defined]
        mapped_low = copilot_model_to_amplifier_model(
            sdk_model_to_copilot_model(lightweight_low, policy_defaults=False), catalog=True
        )
        assert "fast" in mapped_low.capabilities
        assert "cheap" in mapped_low.capabilities

        # Lightweight category with medium price -> fast only (not cheap)
        lightweight_med = make_sdk_model_info(model_id="custom-swift-1", name="Custom Swift")
        lightweight_med.model_picker_category = ModelPickerCategory.LIGHTWEIGHT  # type: ignore[attr-defined]
        lightweight_med.model_picker_price_category = ModelPickerPriceCategory.MEDIUM  # type: ignore[attr-defined]
        mapped_med = copilot_model_to_amplifier_model(
            sdk_model_to_copilot_model(lightweight_med, policy_defaults=False), catalog=True
        )
        assert "fast" in mapped_med.capabilities
        assert "cheap" not in mapped_med.capabilities

        # Powerful category -> never fast, even if ID looks speed-tiered
        powerful = make_sdk_model_info(model_id="gpt-5.6-sol-fast", name="GPT 5.6 Sol Fast")
        powerful.model_picker_category = ModelPickerCategory.POWERFUL  # type: ignore[attr-defined]
        powerful.model_picker_price_category = ModelPickerPriceCategory.HIGH  # type: ignore[attr-defined]
        mapped_powerful = copilot_model_to_amplifier_model(
            sdk_model_to_copilot_model(powerful, policy_defaults=False), catalog=True
        )
        assert "fast" not in mapped_powerful.capabilities
        assert "cheap" not in mapped_powerful.capabilities

        # Versatile category with low price -> cheap only, not fast
        versatile_low = make_sdk_model_info(model_id="gpt-5-standard", name="GPT 5 Standard")
        versatile_low.model_picker_category = ModelPickerCategory.VERSATILE  # type: ignore[attr-defined]
        versatile_low.model_picker_price_category = ModelPickerPriceCategory.LOW  # type: ignore[attr-defined]
        mapped_versatile = copilot_model_to_amplifier_model(
            sdk_model_to_copilot_model(versatile_low, policy_defaults=False), catalog=True
        )
        assert "fast" not in mapped_versatile.capabilities
        assert "cheap" in mapped_versatile.capabilities

        # "auto" stays untagged even if SDK picker fields are populated
        auto_sdk = SimpleNamespace(
            id="auto",
            name="Auto",
            capabilities=None,
            model_picker_category=ModelPickerCategory.LIGHTWEIGHT,
            model_picker_price_category=ModelPickerPriceCategory.LOW,
        )
        mapped_auto = copilot_model_to_amplifier_model(
            sdk_model_to_copilot_model(auto_sdk, policy_defaults=False), catalog=True
        )
        assert mapped_auto.capabilities == []
