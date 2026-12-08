"""Retry, streaming, and cache policy defaults.

Python policy module — replaces the former config/retry.yaml YAML file.
Contract: behaviors.md
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class RetryPolicy:
    """Retry policy configuration.

    Contract: behaviors:Retry:MUST:1,2,3,7,8

    Field naming note: `max_attempts` is the total call count including the initial
    attempt. The user-facing config key is `max_retries` (= max_attempts - 1).
    Example: max_retries=2 → max_attempts=3 → one initial call + two retries.
    """

    max_attempts: int = 3  # total attempts including first; user-facing key: max_retries
    base_delay_ms: int = 1000
    max_delay_ms: int = 30000
    jitter_factor: float = 0.1
    overloaded_delay_multiplier: float = 10.0

    def __post_init__(self) -> None:
        """Validate field invariants on construction.

        frozen=True means fields cannot be mutated after __init__;
        __post_init__ can read fields and raise to reject invalid state.
        """
        if self.overloaded_delay_multiplier < 1.0:
            raise ValueError(
                f"overloaded_delay_multiplier must be >= 1.0, "
                f"got {self.overloaded_delay_multiplier!r}"
            )


@dataclass(frozen=True)
class StreamingConfig:
    """Streaming policy configuration.

    Contract: behaviors:Streaming:MUST:1,2

    Note: max_gap_warning_ms and max_gap_error_ms were previously defined in
    _policy.py but never read by any caller. They are intentionally omitted.
    """

    event_queue_size: int = 10000
    ttft_warning_ms: int = 15000


@dataclass(frozen=True)
class CacheConfig:
    """Model cache policy configuration.

    Contract: behaviors:ModelCache:SHOULD:2, SHOULD:4

    Note: max_stale_seconds is defined in the contract but not currently
    read by any caller. Included for contract compliance.
    """

    disk_ttl_seconds: int = 86400  # 24 hours
    max_stale_seconds: int = 604800  # 7 days
    cache_filename: str = "models_cache.json"
    # behaviors:ModelCache:SHOULD:4 — random factor in [-jitter, +jitter]
    # multiplied into the default TTL on each cache read to spread refresh
    # work across coexisting host processes. 0.0 disables. Caution: values
    # approaching 1.0 collapse the effective TTL toward zero (the lower
    # bound 1 - factor → 0; `int(nominal_ttl * _jitter())` is then clamped
    # at 0 via `max(0, ...)`, so every read becomes stale and degenerates
    # into a refresh storm). Recommended range: [0.0, 0.5].
    disk_ttl_jitter_factor: float = 0.1


@functools.lru_cache(maxsize=1)
def load_cache_config() -> CacheConfig:
    """Load cache policy (hardcoded defaults).

    Returns frozen CacheConfig. Cached for performance parity
    with the former YAML loader. Tests call .cache_clear().
    """
    return CacheConfig()


@functools.lru_cache(maxsize=1)
def load_retry_config() -> RetryPolicy:
    """Load retry policy (hardcoded defaults).

    Returns frozen RetryPolicy. Cached for performance parity
    with the former YAML loader. Tests call .cache_clear().
    """
    return RetryPolicy()


@functools.lru_cache(maxsize=1)
def load_streaming_config() -> StreamingConfig:
    """Load streaming policy (hardcoded defaults).

    Returns frozen StreamingConfig. Cached for performance parity
    with the former YAML loader. Tests call .cache_clear().
    """
    return StreamingConfig()


@dataclass(frozen=True)
class BillingPolicy:
    """Conversion from Copilot metered AI units to USD.

    Contract: streaming-contract:usage:MUST:6, sdk-boundary:ModelDiscovery:MUST:7

    GitHub meters Copilot usage in nano AI units (nano-AIU) and bills one AI
    credit per 10^9 nano-AIU at a list price of $0.01 USD per credit
    (https://docs.github.com/en/billing/concepts/product-billing/github-copilot-billing).
    The result is the list-price value of the usage; plan allowances can
    lower the amount actually billed.
    """

    nano_aiu_per_credit: Decimal = Decimal(10) ** 9
    usd_per_credit: Decimal = Decimal("0.01")
    tokens_per_million: int = 1_000_000

    def credits(self, nano_aiu: Decimal) -> Decimal:
        """Return AI credits for a nano-AIU amount."""
        return nano_aiu / self.nano_aiu_per_credit

    def usd(self, nano_aiu: Decimal) -> Decimal:
        """Return the list-price USD value for a nano-AIU amount."""
        return self.credits(nano_aiu) * self.usd_per_credit

    def usd_per_million_tokens(self, credits_per_batch: Decimal, batch_size: int) -> Decimal:
        """Return USD per million tokens for a catalog price in credits per batch."""
        return credits_per_batch * self.usd_per_credit * self.tokens_per_million / batch_size


@functools.lru_cache(maxsize=1)
def load_billing_config() -> BillingPolicy:
    """Load billing policy (hardcoded defaults).

    Returns frozen BillingPolicy. Cached for performance parity
    with the other loaders. Tests call .cache_clear().
    """
    return BillingPolicy()


__all__ = [
    "BillingPolicy",
    "CacheConfig",
    "RetryPolicy",
    "StreamingConfig",
    "load_billing_config",
    "load_cache_config",
    "load_retry_config",
    "load_streaming_config",
]
