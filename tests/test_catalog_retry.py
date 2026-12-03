"""Catalog discovery retries transient failures and never turns an error into [].

Contract: provider-protocol:list_models:MUST:3
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from amplifier_core.llm_errors import AuthenticationError, NetworkError

from amplifier_module_provider_github_copilot import models as models_module
from amplifier_module_provider_github_copilot.models import discover_and_map_models

# Read before the autouse fixture zeroes them.
_SHIPPED_DELAYS = models_module._CATALOG_RETRY_DELAYS  # pyright: ignore[reportPrivateUsage]


def _sdk_model() -> Any:
    return SimpleNamespace(
        id="gpt-x",
        name="GPT X",
        capabilities=SimpleNamespace(
            limits=SimpleNamespace(
                max_context_window_tokens=100000,
                max_prompt_tokens=90000,
                max_output_tokens=8000,
            ),
            supports=SimpleNamespace(vision=False, reasoning_effort=False),
        ),
        policy=None,
        billing=None,
        supported_reasoning_efforts=None,
        default_reasoning_effort=None,
    )


def _transient() -> Exception:
    return NetworkError("connection reset", provider="github-copilot", retryable=True)


class _FlakyClient:
    def __init__(self, failures: list[Exception]) -> None:
        self.failures = failures
        self.calls = 0

    async def list_models(self, *, force_refresh: bool = False) -> list[Any]:
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return [_sdk_model()]


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models_module, "_CATALOG_RETRY_DELAYS", (0, 0))


async def test_transient_failures_are_retried_then_succeed() -> None:
    client = _FlakyClient([_transient()] * 2)

    result = await discover_and_map_models(client)

    assert [m.id for m in result] == ["gpt-x"]
    assert client.calls == 3


async def test_persistent_transient_failure_raises_after_bounded_attempts() -> None:
    errors: list[Exception] = [_transient()] * 10
    client = _FlakyClient(errors)

    with pytest.raises(NetworkError):
        await discover_and_map_models(client)

    assert client.calls == len(models_module._CATALOG_RETRY_DELAYS) + 1  # pyright: ignore[reportPrivateUsage]


async def test_shipped_delays_pause_between_attempts_and_stay_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []

    async def record(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr(models_module, "_CATALOG_RETRY_DELAYS", _SHIPPED_DELAYS)
    monkeypatch.setattr("asyncio.sleep", record)
    client = _FlakyClient([_transient()] * 10)

    with pytest.raises(NetworkError):
        await discover_and_map_models(client)

    assert client.calls == 3
    assert len(slept) == 2 and all(d > 0 for d in slept)
    assert sum(slept) <= 2.0


async def test_non_retryable_failure_is_raised_immediately() -> None:
    client = _FlakyClient([AuthenticationError("denied", provider="github-copilot")])

    with pytest.raises(AuthenticationError):
        await discover_and_map_models(client)

    assert client.calls == 1
