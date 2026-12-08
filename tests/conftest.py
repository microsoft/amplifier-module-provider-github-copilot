"""Pytest configuration and shared fixtures for SDK integration tests.

Provides fixtures for Tier 6 (SDK assumption tests) and Tier 7 (live smoke tests).

All fixtures are typed for pyright strict mode compliance.
Windows event loop policy configured for asyncio subprocess compatibility.

P1-6 Security Fix: SKIP_SDK_CHECK is now guarded by _is_pytest_running() in
__init__.py and _imports.py, making it safe to use in tests while preventing
production misuse.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import pytest

from tests._sdk_version_gate import require_sdk

# P1-6 Security: SKIP_SDK_CHECK is guarded by _is_pytest_running() in production code.
# This allows tests to run without the SDK while preventing production misuse.
os.environ["SKIP_SDK_CHECK"] = "1"

# Store original function before any test patches run
import amplifier_module_provider_github_copilot.models as _models_module  # noqa: E402

_original_fetch_and_map_models = _models_module.fetch_and_map_models
_original_discover_and_map_models = _models_module.discover_and_map_models

# Windows event loop policy fix
# On Windows, the default ProactorEventLoop has issues with asyncio subprocesses.
# Use WindowsSelectorEventLoopPolicy instead.
if sys.platform == "win32":
    import asyncio

    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())  # pyright: ignore[reportAttributeAccessIssue]

# P1-6 Security Fix: Clear GitHub token env vars for non-live tests.
# This prevents the fail-closed security behavior from triggering when
# CopilotClient cannot be constructed and a token exists.
# Live tests (marked with @pytest.mark.live) should preserve their tokens.
_TOKEN_ENV_VARS = ("COPILOT_AGENT_TOKEN", "COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")
_saved_tokens: dict[str, str] = {}
for _var in _TOKEN_ENV_VARS:
    _val = os.environ.get(_var)
    if _val:
        _saved_tokens[_var] = _val
        del os.environ[_var]

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


# -- Platform-gated contract deselection --
#
# Repo policy (see fixtures below): tests run or fail, never skip. Platform-
# specific contract tests are therefore DESELECTED (not skipped) on the
# inapplicable OS so each platform's summary shows 0 skips. Deselection differs
# from skipif: a deselected item is never collected into the run, so it never
# appears in the skipped count — while remaining visible via the "N deselected"
# line and the explicit marker on the test.
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    is_win = sys.platform == "win32"
    deselected: list[pytest.Item] = []
    remaining: list[pytest.Item] = []
    for item in items:
        if item.get_closest_marker("windows_only") and not is_win:
            deselected.append(item)
        elif item.get_closest_marker("posix_only") and is_win:
            deselected.append(item)
        else:
            remaining.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = remaining


# -- Cache Clearing --


@pytest.fixture(autouse=True)
def isolate_model_cache(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sandbox the on-disk model cache for every test.

    Contract: filesystem-layout:Wiring:MUST:4 — every test must use a
    tmp `cache_home` instead of the developer's real cache. We patch
    `load_provider_paths` at the upstream binding so any code path that
    asks for `cache_home` (model_cache, future modules) lands in tmp.

    Why: a previous regression had ``test_provider_list_models_calls_fetch_models``
    patch ``fetch_and_map_models`` but not ``write_cache``, allowing the test
    fixture id ``sdk-unique-model-xyz`` to be written into the user's real cache
    and later returned by ``amplifier provider models`` as a fallback.
    """
    from amplifier_module_provider_github_copilot.config._paths import ProviderPaths

    sandbox = ProviderPaths(
        provider_home=tmp_path / "provider-home",
        cache_home=tmp_path / "cache-home",
    )
    # Patch every binding site so neither leaf nor upstream callers escape.
    monkeypatch.setattr(
        "amplifier_module_provider_github_copilot.config._paths.load_provider_paths",
        lambda: sandbox,
    )
    monkeypatch.setattr(
        "amplifier_module_provider_github_copilot.model_cache.load_provider_paths",
        lambda: sandbox,
    )


@pytest.fixture(autouse=True)
def clear_config_caches() -> None:
    """Clear LRU caches on config loaders between tests.

    Config loaders use @lru_cache for performance. Tests that manipulate
    config files or paths need fresh loads, not cached values.
    """
    from amplifier_module_provider_github_copilot.config_loader import (
        load_models_config,
        load_retry_config,
        load_sdk_protection_config,
        load_streaming_config,
    )
    from amplifier_module_provider_github_copilot.error_translation import (
        _load_error_config_cached,  # pyright: ignore[reportPrivateUsage]
    )
    from amplifier_module_provider_github_copilot.fake_tool_detection import (
        load_fake_tool_detection_config,
    )
    from amplifier_module_provider_github_copilot.model_cache import load_cache_config
    from amplifier_module_provider_github_copilot.streaming import (
        _load_event_config_cached,  # pyright: ignore[reportPrivateUsage]
    )

    load_models_config.cache_clear()
    load_retry_config.cache_clear()
    load_streaming_config.cache_clear()
    load_sdk_protection_config.cache_clear()
    load_cache_config.cache_clear()
    _load_error_config_cached.cache_clear()
    load_fake_tool_detection_config.cache_clear()
    _load_event_config_cached.cache_clear()


# -- Model Discovery Mock (for tests that don't test SDK integration) --

# Standalone test model list — reflects realistic SDK 0.2.0 models.
# Deliberately NOT sourced from config/_models.py: production list_models()
# uses the SDK, not config. Tests that assert specific model IDs must use this.
# tuple prevents accidental mutation by test code; inner dicts are read-only by convention.
_MOCK_SDK_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "claude-opus-4.5",
        "display_name": "Claude Opus 4.5",
        "context_window": 200000,
        "max_output_tokens": 32000,
        "capabilities": ["streaming", "tools", "vision"],
        "defaults": {},
    },
    {
        "id": "claude-sonnet-4",
        "display_name": "Claude Sonnet 4",
        "context_window": 216000,
        "max_output_tokens": 88000,
        "capabilities": ["streaming", "tools", "vision"],
        "defaults": {},
    },
)


@pytest.fixture
def real_model_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore real fetch_and_map_models for SDK integration tests.

    Use this fixture in tests that need to test actual SDK model discovery
    behavior, bypassing the autouse mock_model_discovery fixture.
    """
    monkeypatch.setattr(
        "amplifier_module_provider_github_copilot.models.fetch_and_map_models",
        _original_fetch_and_map_models,
    )
    monkeypatch.setattr(
        "amplifier_module_provider_github_copilot.provider.discover_and_map_models",
        _original_discover_and_map_models,
    )


@pytest.fixture(autouse=True)
def mock_model_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto-mock model discovery to return a standalone test model list.

    Production list_models() calls the SDK; this mock replaces that call
    with _MOCK_SDK_MODELS so unit tests run without a live SDK connection.

    Tests that specifically test SDK model discovery should use the
    `real_model_discovery` fixture to disable this mock.
    """
    from amplifier_core import ModelInfo

    from amplifier_module_provider_github_copilot.sdk_adapter.model_translation import (
        CopilotModelInfo,
    )

    async def mock_fetch_and_map_models(
        _client: object,
    ) -> tuple[list[ModelInfo], list[CopilotModelInfo]]:
        """Return standalone test models — not derived from config/_models.py."""
        amplifier_models = [
            ModelInfo(
                id=m["id"],
                display_name=m["display_name"],
                context_window=m["context_window"],
                max_output_tokens=m["max_output_tokens"],
                capabilities=m.get("capabilities", []),
                defaults=m.get("defaults", {}),
            )
            for m in _MOCK_SDK_MODELS
        ]
        copilot_models = [
            CopilotModelInfo(
                id=m["id"],
                name=m["display_name"],
                context_window=m["context_window"],
                max_output_tokens=m["max_output_tokens"],
            )
            for m in _MOCK_SDK_MODELS
        ]
        return amplifier_models, copilot_models

    async def mock_discover_and_map_models(client: object) -> list[ModelInfo]:
        mapped, _ = await mock_fetch_and_map_models(client)
        return mapped

    monkeypatch.setattr(
        "amplifier_module_provider_github_copilot.provider.discover_and_map_models",
        mock_discover_and_map_models,
    )
    monkeypatch.setattr(
        "amplifier_module_provider_github_copilot.models.fetch_and_map_models",
        mock_fetch_and_map_models,
    )


# -- Token Helpers --


def _get_github_token() -> str | None:
    """Get the first available GitHub token."""
    for var in ("COPILOT_AGENT_TOKEN", "COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        token = os.environ.get(var)
        if token:
            return token
    return None


# -- Fixtures --


@pytest.fixture(scope="function")
async def sdk_client(tmp_path_factory: pytest.TempPathFactory) -> AsyncIterator[Any]:
    """Function-scoped real SDK client for live tests.

    Fails if SDK not installed or no token available.
    Policy: Tests run and fail, never skip.

    SDK 2.x: uses grouped CopilotClient and create_session options; the
    permission handler is passed to create_session().

    Parity with production wiring (sdk_adapter/client.py):
      * env is built via scrub_sdk_env() so COPILOT_HOME / COPILOT_CLI_PATH
        cannot leak from the ambient shell into the SDK subprocess.
      * base_directory is an isolated tmp_path_factory directory per test
        — no cwd-relative shared state across runs or concurrent pytest
        invocations.
    """
    from amplifier_module_provider_github_copilot.sdk_adapter.client import scrub_sdk_env

    copilot = require_sdk()

    token = _get_github_token()
    if not token:
        pytest.fail(
            "No GITHUB_TOKEN available. Set COPILOT_GITHUB_TOKEN, GH_TOKEN, or GITHUB_TOKEN. "
            "Policy: tests run and fail, never skip."
        )

    client = copilot.CopilotClient(
        mode="coding-agent",
        runtime=copilot.RuntimeConnection.for_spawned_stdio(
            env=scrub_sdk_env(dict(os.environ)),
            base_directory=str(tmp_path_factory.mktemp("copilot-home")),
        ),
        github={"token": token},
        observability={"log_level": "info"},
    )
    await client.start()
    yield client
    await client.stop()


@pytest.fixture(scope="module")
def sdk_module() -> Any:
    """Import the copilot module, fail if not available or wrong version.

    Use this for Tier 6 tests that need SDK types but not a running client.
    Policy: Tests run and fail, never skip.
    """
    return require_sdk()


@pytest.fixture(autouse=True)
def _auto_restore_tokens_for_live_tests(  # pyright: ignore[reportUnusedFunction]
    request: pytest.FixtureRequest,
) -> Generator[None, None, None]:
    """Automatically restore tokens for @pytest.mark.live tests.

    P1-6 Security Fix: GitHub tokens are cleared at conftest import to prevent
    unit tests from accidentally using real credentials when client init fails closed.
    Live tests that need real credentials get tokens restored automatically.
    """
    # Check if test is marked as "live"
    if request.node.get_closest_marker("live"):  # pyright: ignore[reportUnknownMemberType]
        for var, val in _saved_tokens.items():
            os.environ[var] = val
        yield
        # Clear after test
        for var in _saved_tokens:
            if var in os.environ:
                del os.environ[var]
    else:
        yield
