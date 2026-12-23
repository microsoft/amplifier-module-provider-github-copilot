"""Tests for live-derived Track-latest family globs and family_tracks metadata."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from amplifier_core import ChatRequest, Message, ModuleCoordinator
from amplifier_core.llm_errors import InvalidRequestError

from amplifier_module_provider_github_copilot import mount
from amplifier_module_provider_github_copilot._model_listing import (
    FAMILY_TRACK_SPECS,
    build_family_tracks,
    is_model_pattern,
    resolve_model_pattern,
)
from amplifier_module_provider_github_copilot.error_translation import (
    AbortError,
    AuthenticationError,
    LLMTimeoutError,
)
from amplifier_module_provider_github_copilot.provider import GitHubCopilotProvider
from amplifier_module_provider_github_copilot.sdk_adapter import CopilotClientWrapper
from tests.fixtures.sdk_mocks import MockSDKSession, idle_event
from tests.test_models import make_sdk_model_info


def _request(
    text: str = "hello",
    *,
    model: str | None = None,
    timeout: float | None = None,
) -> ChatRequest:
    return ChatRequest(
        messages=[Message(role="user", content=text)],
        model=model,  # type: ignore[arg-type]
        timeout=timeout,
    )


class _RecordingClient:
    """Minimal CopilotClientWrapper stub recording live discovery and session calls."""

    copilot_pid: int | None = None

    def __init__(
        self,
        model_batches: list[list[str] | Exception],
        *,
        discovery_delay: float = 0.0,
    ) -> None:
        self._batches = list(model_batches)
        self._discovery_delay = discovery_delay
        self.list_models_calls: list[bool] = []
        self.session_calls: list[dict[str, Any]] = []

    async def list_models(self, *, force_refresh: bool = False) -> list[Any]:
        self.list_models_calls.append(force_refresh)
        if self._discovery_delay > 0:
            await asyncio.sleep(self._discovery_delay)
        if not self._batches:
            return []
        batch = self._batches.pop(0) if len(self._batches) > 1 else self._batches[0]
        if isinstance(batch, Exception):
            raise batch
        return [make_sdk_model_info(model_id=model_id) for model_id in batch]

    @asynccontextmanager
    async def session(self, **kwargs: Any) -> AsyncIterator[Any]:
        self.session_calls.append(kwargs)
        yield MockSDKSession(events=[idle_event()])

    def is_healthy(self) -> bool:
        return True

    async def close(self) -> None:
        return None


def _provider(
    client: _RecordingClient,
    *,
    default_model: str = "claude-sonnet-4.5",
    **extra_config: Any,
) -> GitHubCopilotProvider:
    provider = GitHubCopilotProvider(
        config={"default_model": default_model, **extra_config},
        client=client,  # type: ignore[arg-type]
    )
    # Mark metadata warm attempted so tests observe only explicit discovery calls
    # (list_models / pattern resolution) without incidental warm_model_metadata fetches.
    provider._model_metadata_attempted = True
    return provider


# ---------------------------------------------------------------------------
# Pure pattern detection & multi-vendor version parsing / ranking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("claude-opus-*", True),
        ("claude-sonnet-*", True),
        ("gpt-*-astra", True),
        ("gemini-*-flash", True),
        ("claude-opus-4.?", True),
        ("gpt-[56]*-astra", True),
        ("claude-sonnet-5.5", False),
        ("claude-opus-4.6", False),
        ("gpt-6.3-astra", False),
        ("gemini-4-neon", False),
        ("auto", False),
    ],
)
def test_is_model_pattern(model_id: str, expected: bool) -> None:
    assert is_model_pattern(model_id) is expected


@pytest.mark.parametrize(
    ("pattern", "candidates", "expected"),
    [
        # Claude dotted and dashed version formats
        (
            "claude-sonnet-*",
            ["claude-sonnet-4.5", "claude-sonnet-5.5", "claude-sonnet-5"],
            "claude-sonnet-5.5",
        ),
        (
            "claude-sonnet-*",
            ["claude-sonnet-5.5", "claude-sonnet-5-6"],
            "claude-sonnet-5-6",
        ),
        (
            "claude-opus-*",
            ["claude-opus-4.6", "claude-opus-4.10", "claude-opus-4-5"],
            "claude-opus-4.10",
        ),
        (
            "claude-opus-*",
            ["claude-opus-6-0", "claude-opus-6"],
            "claude-opus-6",
        ),
        (
            "claude-haiku-*",
            ["claude-haiku-4.5", "claude-haiku-5-5", "claude-haiku-5.4"],
            "claude-haiku-5-5",
        ),
        # GPT Astra / Sol / Luna
        (
            "gpt-*-astra",
            ["gpt-6-astra", "gpt-6.3-astra", "gpt-5.5-astra"],
            "gpt-6.3-astra",
        ),
        (
            "gpt-*-sol",
            ["gpt-5.9-sol", "gpt-5.10-sol", "gpt-6.2-sol"],
            "gpt-6.2-sol",
        ),
        (
            "gpt-*-luna",
            ["gpt-5.9-luna", "gpt-6-luna", "gpt-6.1-luna"],
            "gpt-6.1-luna",
        ),
        # Gemini Neon / Hydrogen / Flash / Pro
        (
            "gemini-*-neon",
            ["gemini-3.9-neon", "gemini-4-neon", "gemini-4.2-neon"],
            "gemini-4.2-neon",
        ),
        (
            "gemini-*-hydrogen",
            ["gemini-3.5-hydrogen", "gemini-4-hydrogen"],
            "gemini-4-hydrogen",
        ),
        (
            "gemini-*-flash",
            ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.10-flash"],
            "gemini-3.10-flash",
        ),
        (
            "gemini-*-pro",
            ["gemini-3-pro", "gemini-3.5-pro", "gemini-2.5-pro"],
            "gemini-3.5-pro",
        ),
        # Stable ALWAYS beats prerelease (preview / alpha / beta / exp),
        # even when the prerelease carries a higher version number.
        (
            "claude-sonnet-*",
            ["claude-sonnet-5.5", "claude-sonnet-5.6-preview"],
            "claude-sonnet-5.5",
        ),
        (
            "gpt-*-astra",
            ["gpt-6-astra", "gpt-6.1-astra-preview"],
            "gpt-6-astra",
        ),
        (
            "claude-sonnet-*",
            [
                "claude-sonnet-5.5-preview",
                "claude-sonnet-5.5-alpha",
                "claude-sonnet-5.5-beta",
                "claude-sonnet-5.5-exp",
                "claude-sonnet-5.5",
            ],
            "claude-sonnet-5.5",
        ),
        (
            "gpt-*-astra",
            ["gpt-6.3-astra-preview", "gpt-6.3-astra-beta", "gpt-6.3-astra"],
            "gpt-6.3-astra",
        ),
        (
            "gemini-*-pro",
            ["gemini-3.5-pro-exp", "gemini-3.5-pro-preview", "gemini-3.5-pro"],
            "gemini-3.5-pro",
        ),
        # Legacy 2-digit compact Claude shorthand (41 == 4.1) must not outrank 4.6
        (
            "claude-opus-*",
            ["claude-opus-41", "claude-opus-4.5", "claude-opus-4.6"],
            "claude-opus-4.6",
        ),
        (
            "claude-opus-*",
            ["claude-opus-4", "claude-opus-41"],
            "claude-opus-41",
        ),
        # Embedded "fast" in product name (grok-code-fast-1) is NOT dropped for grok-*,
        # while trailing -fast suffixes (grok-4.7-fast) remain excluded.
        (
            "grok-*",
            ["grok-code-fast-1"],
            "grok-code-fast-1",
        ),
        (
            "grok-*",
            ["grok-code-fast-1", "grok-4.7-fast"],
            "grok-code-fast-1",
        ),
        (
            "grok-code-*",
            ["grok-code-fast-1", "grok-code-fast-2"],
            "grok-code-fast-2",
        ),
        # Preview still resolves when it is the only matching candidate
        (
            "gemini-*-neon",
            ["gemini-4-neon-preview"],
            "gemini-4-neon-preview",
        ),
        # Undated base alias over dated snapshot (-YYYY-MM-DD and -YYYYMMDD)
        (
            "claude-sonnet-*",
            ["claude-sonnet-5.5-20260901", "claude-sonnet-5.5", "claude-sonnet-5.5-2026-10-01"],
            "claude-sonnet-5.5",
        ),
        (
            "gpt-*-astra",
            ["gpt-6.3-astra-2026-11-01", "gpt-6.3-astra"],
            "gpt-6.3-astra",
        ),
        (
            "gpt-*-astra",
            ["gpt-6.3-astra-2026-10-01", "gpt-6.3-astra-2026-11-01"],
            "gpt-6.3-astra-2026-11-01",
        ),
        (
            "claude-haiku-*",
            ["claude-haiku-5-5-20260101", "claude-haiku-5-5-20261101"],
            "claude-haiku-5-5-20261101",
        ),
        # Case-insensitive matching preserves exact endpoint ID casing
        (
            "CLAUDE-SONNET-*",
            ["claude-sonnet-5.5", "claude-opus-4.6"],
            "claude-sonnet-5.5",
        ),
        (
            "gpt-*-astra",
            ["GPT-6.3-Astra", "gpt-6.2-astra"],
            "GPT-6.3-Astra",
        ),
        # Explicit sub-tier patterns still match when requested explicitly
        (
            "gemini-*-flash-lite",
            ["gemini-3.5-flash-lite", "gemini-3.8-flash-lite", "gemini-3.8-flash"],
            "gemini-3.8-flash-lite",
        ),
        (
            "gpt-*-sol-fast",
            ["gpt-5.6-sol-fast", "gpt-6.2-sol-fast", "gpt-6.2-sol"],
            "gpt-6.2-sol-fast",
        ),
    ],
)
def test_resolve_model_pattern_ranking(pattern: str, candidates: list[str], expected: str) -> None:
    assert resolve_model_pattern(pattern, candidates) == expected
    # Deterministic regardless of input order
    assert resolve_model_pattern(pattern, list(reversed(candidates))) == expected


@pytest.mark.parametrize(
    ("pattern", "excluded_candidates"),
    [
        # -fast and -flash-lite must never accidentally match base tracks
        ("gpt-*-astra", ["gpt-6.3-astra-fast", "gpt-6.3-fast-astra"]),
        ("gpt-*-sol", ["gpt-5.6-sol-fast", "gpt-6.2-sol-fast"]),
        ("claude-opus-*", ["claude-opus-4.6-fast", "claude-opus-5.0-fast"]),
        ("claude-sonnet-*", ["claude-sonnet-5.5-fast"]),
        ("gemini-*-flash", ["gemini-3.5-flash-lite", "gemini-3.8-flash-lite-preview"]),
        # Media and non-chat variants must be excluded
        (
            "gemini-*-flash",
            [
                "gemini-3.8-flash-image",
                "gemini-3.8-flash-video",
                "gemini-3.8-flash-audio",
                "gemini-3.8-flash-tts",
            ],
        ),
        (
            "gpt-*-astra",
            [
                "gpt-6.3-astra-image",
                "gpt-6.3-astra-video",
                "gpt-6.3-astra-audio",
                "gpt-6.3-astra-tts",
                "gpt-6.3-astra-embedding",
                "gpt-6.3-astra-realtime",
                "gpt-6.3-astra-whisper",
                "gpt-6.3-astra-moderation",
            ],
        ),
        (
            "claude-sonnet-*",
            [
                "claude-sonnet-5.5-image",
                "claude-sonnet-5.5-audio",
                "claude-sonnet-5.5-embedding",
                "claude-sonnet-5.5-moderation",
            ],
        ),
    ],
)
def test_resolve_model_pattern_excludes_non_chat_and_sub_tier_variants(
    pattern: str, excluded_candidates: list[str]
) -> None:
    assert resolve_model_pattern(pattern, excluded_candidates) is None


def test_resolve_model_pattern_ignores_fast_and_lite_when_base_exists() -> None:
    assert (
        resolve_model_pattern("gpt-*-astra", ["gpt-6.2-astra", "gpt-6.3-astra-fast"])
        == "gpt-6.2-astra"
    )
    assert (
        resolve_model_pattern("gemini-*-flash", ["gemini-3.5-flash", "gemini-3.8-flash-lite"])
        == "gemini-3.5-flash"
    )
    assert (
        resolve_model_pattern("claude-opus-*", ["claude-opus-4.6", "claude-opus-5.0-fast"])
        == "claude-opus-4.6"
    )


def test_build_family_tracks_covers_all_ten_multivendor_tracks() -> None:
    live_ids = [
        "auto",
        "claude-opus-4.5",
        "claude-opus-4.6",
        "claude-opus-4.7-fast",
        "claude-sonnet-5.5",
        "claude-sonnet-5.5-20260901",
        "claude-haiku-4.5",
        "gpt-6.2-astra",
        "gpt-6.3-astra",
        "gpt-6.4-astra-fast",
        "gpt-5.10-sol",
        "gpt-6.2-sol",
        "gpt-6-luna",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.8-flash-image",
        "gemini-3-pro",
        "gemini-3.5-pro",
    ]
    tracks = build_family_tracks(live_ids)
    assert len(tracks) == len(FAMILY_TRACK_SPECS) == 10
    assert tracks == [
        {
            "id": "claude-opus-*",
            "family": "claude-opus",
            "display_name": "Latest Claude Opus",
            "resolved_model": "claude-opus-4.6",
            "source": "live",
        },
        {
            "id": "claude-sonnet-*",
            "family": "claude-sonnet",
            "display_name": "Latest Claude Sonnet",
            "resolved_model": "claude-sonnet-5.5",
            "source": "live",
        },
        {
            "id": "claude-haiku-*",
            "family": "claude-haiku",
            "display_name": "Latest Claude Haiku",
            "resolved_model": "claude-haiku-4.5",
            "source": "live",
        },
        {
            "id": "gpt-*-astra",
            "family": "gpt-astra",
            "display_name": "Latest GPT Astra",
            "resolved_model": "gpt-6.3-astra",
            "source": "live",
        },
        {
            "id": "gpt-*-sol",
            "family": "gpt-sol",
            "display_name": "Latest GPT Sol",
            "resolved_model": "gpt-6.2-sol",
            "source": "live",
        },
        {
            "id": "gpt-*-luna",
            "family": "gpt-luna",
            "display_name": "Latest GPT Luna",
            "resolved_model": "gpt-6-luna",
            "source": "live",
        },
        {
            "id": "gemini-*-neon",
            "family": "gemini-neon",
            "display_name": "Latest Gemini Neon",
            "resolved_model": "gemini-4-neon",
            "source": "live",
        },
        {
            "id": "gemini-*-hydrogen",
            "family": "gemini-hydrogen",
            "display_name": "Latest Gemini Hydrogen",
            "resolved_model": "gemini-4-hydrogen",
            "source": "live",
        },
        {
            "id": "gemini-*-flash",
            "family": "gemini-flash",
            "display_name": "Latest Gemini Flash",
            "resolved_model": "gemini-3.8-flash",
            "source": "live",
        },
        {
            "id": "gemini-*-pro",
            "family": "gemini-pro",
            "display_name": "Latest Gemini Pro",
            "resolved_model": "gemini-3.5-pro",
            "source": "live",
        },
    ]


# ---------------------------------------------------------------------------
# Strict live-only catalog rule for get_model_list_info()["family_tracks"]
# ---------------------------------------------------------------------------


def test_family_tracks_empty_before_live_discovery() -> None:
    client = _RecordingClient([["claude-sonnet-5.5", "gpt-6.3-astra"]])
    provider = _provider(client, default_model="claude-sonnet-*")

    info = provider.get_model_list_info()
    assert info["family_tracks"] == []
    assert client.list_models_calls == []


async def test_list_models_populates_live_only_tracks_before_filter_narrowing(
    real_model_discovery: None,
) -> None:
    client = _RecordingClient([["claude-sonnet-5.5", "gpt-6.3-astra", "gemini-3.5-flash-lite"]])
    provider = _provider(
        client,
        model_filters={"include": ["gpt-*"]},
    )

    # When user filters narrow list_models() to a non-empty subset (GPT-only),
    # family_tracks derives from the full live SDK catalog, and omits unmatched families.
    listed = await provider.list_models()
    assert [m.id for m in listed] == ["gpt-6.3-astra"]

    info = provider.get_model_list_info()
    assert info["family_tracks"] == [
        {
            "id": "claude-sonnet-*",
            "family": "claude-sonnet",
            "display_name": "Latest Claude Sonnet",
            "resolved_model": "claude-sonnet-5.5",
            "source": "live",
        },
        {
            "id": "gpt-*-astra",
            "family": "gpt-astra",
            "display_name": "Latest GPT Astra",
            "resolved_model": "gpt-6.3-astra",
            "source": "live",
        },
    ]
    # All emitted tracks have non-empty resolved_model and source == "live"
    assert all(t["resolved_model"] and t["source"] == "live" for t in info["family_tracks"])

    # Fresh copy isolation: mutating returned metadata must not affect provider state
    snapshot = deepcopy(info)
    info["family_tracks"][0]["resolved_model"] = "tampered"
    info["family_tracks"].clear()
    assert provider.get_model_list_info() == snapshot

    # Empty selected listing (e.g. filters={"include": []}) clears advertised family_tracks
    assert await provider.list_models(filters={"include": []}) == []
    assert provider.get_model_list_info()["family_tracks"] == []


async def test_failed_or_empty_list_models_clears_family_tracks(
    real_model_discovery: None,
) -> None:
    rpc = AsyncMock(
        return_value=SimpleNamespace(models=[make_sdk_model_info(model_id="claude-sonnet-5.5")])
    )
    wrapper = CopilotClientWrapper(
        sdk_client=SimpleNamespace(rpc=SimpleNamespace(models=SimpleNamespace(list=rpc)))
    )
    provider = GitHubCopilotProvider(client=wrapper)

    await provider.list_models()
    assert len(provider.get_model_list_info()["family_tracks"]) == 1

    # Failed list_models() clears tracks back to [] (never leaves stale tracks behind)
    rpc.side_effect = PermissionError("401 Unauthorized")
    with pytest.raises(AuthenticationError):
        await provider.list_models()
    assert provider.get_model_list_info()["family_tracks"] == []

    # Re-populate, then verify empty live catalog also clears tracks to []
    rpc.side_effect = None
    rpc.return_value = SimpleNamespace(models=[make_sdk_model_info(model_id="gpt-6.3-astra")])
    await provider.list_models()
    assert len(provider.get_model_list_info()["family_tracks"]) == 1

    rpc.return_value = SimpleNamespace(models=[])
    assert await provider.list_models() == []
    assert provider.get_model_list_info()["family_tracks"] == []


# ---------------------------------------------------------------------------
# Session-pinned lazy runtime resolution & fail-closed guarantees
# ---------------------------------------------------------------------------


async def test_session_pinning_on_first_complete_and_stability_across_later_listings(
    real_model_discovery: None,
) -> None:
    client = _RecordingClient(
        [
            ["claude-sonnet-5.5", "gpt-6.3-astra"],
            ["claude-sonnet-5.6", "gpt-6.4-astra"],
        ]
    )
    provider = _provider(client, default_model="claude-sonnet-*")

    # Before first complete(): no SDK discovery triggered yet
    assert client.list_models_calls == []
    assert provider.get_info().defaults["model"] == "claude-sonnet-*"

    # First complete() lazily discovers once and pins claude-sonnet-* -> claude-sonnet-5.5
    await provider.complete(_request("turn 1"))
    assert len(client.list_models_calls) == 1
    assert client.list_models_calls == [True]
    assert [c["model"] for c in client.session_calls] == ["claude-sonnet-5.5"]
    assert provider._resolved_model_patterns == {"claude-sonnet-*": "claude-sonnet-5.5"}
    assert provider.get_info().defaults["model"] == "claude-sonnet-5.5"

    # Second pattern reuses already-discovered models with ZERO extra discovery calls
    await provider.complete(_request("turn 2", model="gpt-*-astra"))
    assert len(client.list_models_calls) == 1
    assert [c["model"] for c in client.session_calls] == [
        "claude-sonnet-5.5",
        "gpt-6.3-astra",
    ]

    # Even if a later list_models() discovers newer versions (5.6 / 6.4),
    # the pinned patterns remain stable for the session lifetime!
    await provider.list_models()
    assert len(client.list_models_calls) == 2
    tracks = {t["id"]: t["resolved_model"] for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks == {"claude-sonnet-*": "claude-sonnet-5.6", "gpt-*-astra": "gpt-6.4-astra"}

    await provider.complete(_request("turn 3"))
    await provider.complete(_request("turn 4"), model="gpt-*-astra")
    assert len(client.list_models_calls) == 2
    assert [c["model"] for c in client.session_calls] == [
        "claude-sonnet-5.5",
        "gpt-6.3-astra",
        "claude-sonnet-5.5",
        "gpt-6.3-astra",
    ]


async def test_complete_reuses_models_already_discovered_by_list_models(
    real_model_discovery: None,
) -> None:
    client = _RecordingClient([["gemini-3.8-flash", "gemini-4-neon"]])
    provider = _provider(client, default_model="gemini-*-neon")

    await provider.list_models()
    assert len(client.list_models_calls) == 1

    # Both default_model and kwargs["model"] reuse the discovered live list without a 2nd RPC
    await provider.complete(_request("one"))
    await provider.complete(_request("two"), model="gemini-*-flash")
    assert len(client.list_models_calls) == 1
    assert [c["model"] for c in client.session_calls] == [
        "gemini-4-neon",
        "gemini-3.8-flash",
    ]


async def test_concurrent_first_completes_trigger_at_most_one_live_discovery(
    real_model_discovery: None,
) -> None:
    client = _RecordingClient([["claude-opus-4.6", "gpt-6.3-astra"]], discovery_delay=0.02)
    provider = _provider(client, default_model="claude-opus-*")

    await asyncio.gather(
        provider.complete(_request("a")),
        provider.complete(_request("b")),
        provider.complete(_request("c", model="gpt-*-astra")),
    )

    assert len(client.list_models_calls) == 1
    assert sorted(c["model"] for c in client.session_calls) == [
        "claude-opus-4.6",
        "claude-opus-4.6",
        "gpt-6.3-astra",
    ]


@pytest.mark.parametrize(
    ("default_model", "request_model", "kwarg_model", "expected_pattern"),
    [
        ("claude-nonexistent-*", None, None, "claude-nonexistent-*"),
        ("claude-sonnet-4.5", "gpt-*-astra", None, "gpt-*-astra"),
        ("claude-sonnet-4.5", None, "gemini-*-neon", "gemini-*-neon"),
    ],
)
async def test_unmatched_glob_fails_closed_with_non_retryable_invalid_request_error(
    real_model_discovery: None,
    default_model: str,
    request_model: str | None,
    kwarg_model: str | None,
    expected_pattern: str,
) -> None:
    client = _RecordingClient([["claude-sonnet-5.5", "gpt-6.3-astra-fast"]])
    provider = _provider(client, default_model=default_model)

    kwargs: dict[str, Any] = {"model": kwarg_model} if kwarg_model is not None else {}
    with pytest.raises(InvalidRequestError, match=expected_pattern.replace("*", r"\*")) as exc_info:
        await provider.complete(_request(model=request_model), **kwargs)

    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == 400
    assert exc_info.value.provider == "github-copilot"
    # NEVER pass a literal wildcard to the SDK
    assert client.session_calls == []


async def test_empty_live_catalog_fails_closed_for_glob(
    real_model_discovery: None,
) -> None:
    client = _RecordingClient([[]])
    provider = _provider(client, default_model="claude-sonnet-*")

    with pytest.raises(InvalidRequestError) as exc_info:
        await provider.complete(_request())

    assert exc_info.value.retryable is False
    assert client.session_calls == []


async def test_discovery_failure_during_glob_resolution_fails_closed_and_retries_cleanly(
    real_model_discovery: None,
) -> None:
    client = _RecordingClient(
        [
            PermissionError("401 Unauthorized"),
            ["claude-sonnet-5.5"],
        ]
    )
    provider = _provider(client, default_model="claude-sonnet-*")

    with pytest.raises(AuthenticationError):
        await provider.complete(_request("first"))
    assert client.session_calls == []
    assert provider.get_model_list_info()["family_tracks"] == []
    assert provider._resolved_model_patterns == {}

    # Subsequent call succeeds cleanly once auth recovers
    await provider.complete(_request("second"))
    assert [c["model"] for c in client.session_calls] == ["claude-sonnet-5.5"]
    assert provider._resolved_model_patterns == {"claude-sonnet-*": "claude-sonnet-5.5"}


async def test_execute_sdk_completion_rejects_raw_glob_defense_in_depth() -> None:
    from amplifier_module_provider_github_copilot.streaming import (
        StreamingAccumulator,
        load_event_config,
    )

    client = _RecordingClient([["claude-sonnet-5.5"]])
    provider = _provider(client)

    with pytest.raises(InvalidRequestError) as exc_info:
        await provider._execute_sdk_completion(
            client=client,  # type: ignore[arg-type]
            model="claude-sonnet-*",
            prompt="hello",
            timeout=5.0,
            event_config=load_event_config(),
            accumulator=StreamingAccumulator(),
        )
    assert exc_info.value.retryable is False
    assert client.session_calls == []


# ---------------------------------------------------------------------------
# Zero extra SDK calls for concrete models & non-blocking mount()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("default_model", "request_model", "kwarg_model", "expected_model"),
    [
        ("claude-sonnet-4.5", None, None, "claude-sonnet-4.5"),
        ("claude-sonnet-4.5", "gpt-6.3-astra", None, "gpt-6.3-astra"),
        ("claude-sonnet-4.5", None, "gemini-3.8-flash", "gemini-3.8-flash"),
        ("auto", None, None, "auto"),
    ],
)
async def test_concrete_model_ids_pass_through_with_zero_extra_discovery_calls(
    real_model_discovery: None,
    default_model: str,
    request_model: str | None,
    kwarg_model: str | None,
    expected_model: str,
) -> None:
    client = _RecordingClient([["claude-sonnet-9.9"]])
    provider = _provider(client, default_model=default_model)

    kwargs: dict[str, Any] = {"model": kwarg_model} if kwarg_model is not None else {}
    await provider.complete(_request(model=request_model), **kwargs)

    assert client.list_models_calls == []
    assert [c["model"] for c in client.session_calls] == [expected_model]
    assert provider._resolved_model_patterns == {}


async def test_mount_with_glob_default_model_does_not_trigger_live_pattern_discovery(
    real_model_discovery: None,
) -> None:
    coordinator = MagicMock(spec=ModuleCoordinator)
    coordinator.mount = AsyncMock()
    coordinator.register_contributor = MagicMock()

    discover_spy = AsyncMock(side_effect=AssertionError("mount() must not run pattern discovery"))
    with (
        patch(
            "amplifier_module_provider_github_copilot.provider.discover_and_map_models",
            discover_spy,
        ),
        patch.object(
            GitHubCopilotProvider,
            "warm_model_metadata",
            new=AsyncMock(return_value=None),
        ),
    ):
        cleanup = await mount(coordinator, config={"default_model": "claude-sonnet-*"})
        assert cleanup is not None
        try:
            discover_spy.assert_not_awaited()
            mounted_provider = coordinator.mount.call_args.args[1]
            assert isinstance(mounted_provider, GitHubCopilotProvider)
            assert mounted_provider.get_model_list_info()["family_tracks"] == []
            assert mounted_provider.get_info().defaults["model"] == "claude-sonnet-*"
        finally:
            await cleanup()


# ---------------------------------------------------------------------------
# Review regressions: catalog vs inference isolation, timeouts, cancellation,
# and real warm_model_metadata() coexistence
# ---------------------------------------------------------------------------


async def test_complete_with_wildcard_does_not_populate_family_tracks_before_list_models(
    real_model_discovery: None,
) -> None:
    client = _RecordingClient([["claude-sonnet-5.5", "gpt-6.3-astra"]])
    provider = _provider(client, default_model="claude-sonnet-*")

    await provider.complete(_request("turn 1"))
    assert [c["model"] for c in client.session_calls] == ["claude-sonnet-5.5"]
    assert provider._resolved_model_patterns == {"claude-sonnet-*": "claude-sonnet-5.5"}
    # Strictly owned by list_models(): complete() must NOT publish family_tracks.
    assert provider.get_model_list_info()["family_tracks"] == []

    # Only after a successful non-empty list_models() call are family_tracks advertised.
    listed = await provider.list_models()
    assert len(listed) == 2
    tracks = {t["id"]: t["resolved_model"] for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks == {"claude-sonnet-*": "claude-sonnet-5.5", "gpt-*-astra": "gpt-6.3-astra"}


async def test_empty_and_invalid_filter_list_models_clear_family_tracks_without_disturbing_pins(
    real_model_discovery: None,
) -> None:
    client = _RecordingClient(
        [
            ["claude-sonnet-5.5", "gpt-6.3-astra"],
            ["claude-sonnet-5.6", "gpt-6.4-astra"],
        ]
    )
    provider = _provider(client, default_model="claude-sonnet-*")

    # Pin claude-sonnet-* -> claude-sonnet-5.5 via complete(), then advertise tracks.
    await provider.complete(_request("turn 1"))
    assert provider._resolved_model_patterns == {"claude-sonnet-*": "claude-sonnet-5.5"}
    await provider.list_models()
    assert len(provider.get_model_list_info()["family_tracks"]) == 2

    # Empty selection returns [] AND clears family_tracks, while preserving session pins.
    assert await provider.list_models(filters={"include": []}) == []
    assert provider.get_model_list_info()["family_tracks"] == []
    assert provider._resolved_model_patterns == {"claude-sonnet-*": "claude-sonnet-5.5"}

    # Re-advertise, then pass an invalid filter -> raises ValueError AND clears family_tracks.
    await provider.list_models()
    assert len(provider.get_model_list_info()["family_tracks"]) == 2
    with pytest.raises(ValueError, match="unknown model filter key"):
        await provider.list_models(filters={"bogus": True})
    assert provider.get_model_list_info()["family_tracks"] == []
    assert provider._resolved_model_patterns == {"claude-sonnet-*": "claude-sonnet-5.5"}

    # Pinned model continues working with zero extra discovery calls.
    calls_before = len(client.list_models_calls)
    await provider.complete(_request("turn 2"))
    assert len(client.list_models_calls) == calls_before
    assert [c["model"] for c in client.session_calls] == [
        "claude-sonnet-5.5",
        "claude-sonnet-5.5",
    ]


async def test_delayed_wildcard_discovery_honors_request_timeout_and_releases_lock(
    real_model_discovery: None,
) -> None:
    client = _RecordingClient([["claude-sonnet-5.5"]], discovery_delay=0.5)
    provider = _provider(client, default_model="claude-sonnet-*")

    with pytest.raises(LLMTimeoutError) as exc_info:
        await provider.complete(_request("timed out", timeout=0.05))

    assert exc_info.value.provider == "github-copilot"
    assert exc_info.value.retryable is True
    assert client.session_calls == []
    assert not provider._pattern_resolution_lock.locked()

    # Once discovery responds promptly, subsequent calls acquire the lock and succeed.
    client._discovery_delay = 0.0
    await provider.complete(_request("recovered", timeout=1.0))
    assert [c["model"] for c in client.session_calls] == ["claude-sonnet-5.5"]


async def test_waiter_timeout_does_not_block_forever_behind_slow_wildcard_discovery(
    real_model_discovery: None,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class _GatedClient(_RecordingClient):
        async def list_models(self, *, force_refresh: bool = False) -> list[Any]:
            self.list_models_calls.append(force_refresh)
            started.set()
            await release.wait()
            return [make_sdk_model_info(model_id="claude-sonnet-5.5")]

    client = _GatedClient([])
    provider = _provider(client, default_model="claude-sonnet-*")

    holder = asyncio.create_task(provider.complete(_request("holder", timeout=5.0)))
    await asyncio.wait_for(started.wait(), timeout=2.0)

    # Second concurrent waiter with a short timeout must time out while waiting for the lock.
    with pytest.raises(LLMTimeoutError):
        await provider.complete(_request("waiter", timeout=0.05))

    # Release the holder and confirm it completes cleanly with a single discovery RPC.
    release.set()
    await holder
    assert len(client.list_models_calls) == 1
    assert [c["model"] for c in client.session_calls] == ["claude-sonnet-5.5"]


async def test_cancelling_complete_during_wildcard_discovery_raises_abort_error_and_releases_lock(
    real_model_discovery: None,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class _GatedClient(_RecordingClient):
        async def list_models(self, *, force_refresh: bool = False) -> list[Any]:
            self.list_models_calls.append(force_refresh)
            if not started.is_set():
                started.set()
                await release.wait()
            return [make_sdk_model_info(model_id="claude-sonnet-5.5")]

    client = _GatedClient([])
    provider = _provider(client, default_model="claude-sonnet-*")

    task = asyncio.create_task(provider.complete(_request("cancel me")))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    task.cancel()

    with pytest.raises(AbortError) as exc_info:
        await task
    assert exc_info.value.provider == "github-copilot"
    assert client.session_calls == []
    assert not provider._pattern_resolution_lock.locked()

    # Subsequent request acquires the released lock and succeeds cleanly.
    await provider.complete(_request("after cancel"))
    assert [c["model"] for c in client.session_calls] == ["claude-sonnet-5.5"]


async def test_wildcard_resolution_with_real_warm_model_metadata_and_get_info(
    real_model_discovery: None,
) -> None:
    # Real provider without setting _model_metadata_attempted = True
    sonnet = make_sdk_model_info(
        model_id="claude-sonnet-5.5",
        context_window=200000,
        max_prompt_tokens=168000,
        billing_context_max=168000,
    )
    sonnet.capabilities.limits.max_output_tokens = 64000

    class _DetailedClient(_RecordingClient):
        async def list_models(self, *, force_refresh: bool = False) -> list[Any]:
            self.list_models_calls.append(force_refresh)
            return [sonnet]

    client = _DetailedClient([])
    provider = GitHubCopilotProvider(
        config={"default_model": "claude-sonnet-*"},
        client=client,  # type: ignore[arg-type]
    )

    # Running real warm_model_metadata() lets get_info() resolve the glob default
    # and report live limits without I/O, while keeping family_tracks strictly empty.
    await provider.warm_model_metadata(timeout_seconds=5.0, at_mount=True)
    info = provider.get_info()
    assert info.defaults["model"] == "claude-sonnet-5.5"
    assert info.defaults["context_window"] == 168000
    assert info.defaults["max_output_tokens"] == 64000
    assert provider.get_model_list_info()["family_tracks"] == []

    # Fresh provider going straight to complete() runs both wildcard resolution and
    # real warm_model_metadata() together cleanly.
    fresh_client = _DetailedClient([])
    fresh_provider = GitHubCopilotProvider(
        config={"default_model": "claude-sonnet-*"},
        client=fresh_client,  # type: ignore[arg-type]
    )
    await fresh_provider.complete(_request("real warm + resolve"))
    assert [c["model"] for c in fresh_client.session_calls] == ["claude-sonnet-5.5"]
    assert fresh_provider._model_metadata_attempted is True
    assert fresh_provider.get_info().defaults["model"] == "claude-sonnet-5.5"
    assert fresh_provider.get_info().defaults["context_window"] == 168000
    assert fresh_provider.get_info().defaults["max_output_tokens"] == 64000
    assert fresh_provider.get_model_list_info()["family_tracks"] == []


async def test_overlapping_list_models_failure_does_not_corrupt_inference_resolution(
    real_model_discovery: None,
) -> None:
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    call_count = 0

    class _OverlappingClient(_RecordingClient):
        async def list_models(self, *, force_refresh: bool = False) -> list[Any]:
            nonlocal call_count
            self.list_models_calls.append(force_refresh)
            call_count += 1
            if call_count == 1:
                first_started.set()
                await release_first.wait()
                return [make_sdk_model_info(model_id="claude-sonnet-5.5")]
            raise PermissionError("401 Unauthorized")

    client = _OverlappingClient([])
    provider = _provider(client, default_model="claude-sonnet-*")

    complete_task = asyncio.create_task(provider.complete(_request("in-flight")))
    await asyncio.wait_for(first_started.wait(), timeout=2.0)

    # Overlapping list_models() fails while complete() discovery is in flight.
    with pytest.raises(AuthenticationError):
        await provider.list_models()
    assert provider.get_model_list_info()["family_tracks"] == []

    # Release complete() discovery: inference succeeds and pins cleanly without
    # re-populating advertised family_tracks.
    release_first.set()
    await complete_task
    assert [c["model"] for c in client.session_calls] == ["claude-sonnet-5.5"]
    assert provider._resolved_model_patterns == {"claude-sonnet-*": "claude-sonnet-5.5"}
    assert provider.get_model_list_info()["family_tracks"] == []


async def test_superseded_in_flight_discovery_pins_from_newer_accepted_catalog(
    real_model_discovery: None,
) -> None:
    """An older discovery finishing after a newer list_models() must not pin a stale model."""
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    call_count = 0

    class _OverlappingSuccessClient(_RecordingClient):
        async def list_models(self, *, force_refresh: bool = False) -> list[Any]:
            nonlocal call_count
            self.list_models_calls.append(force_refresh)
            call_count += 1
            if call_count == 1:
                first_started.set()
                await release_first.wait()
                return [make_sdk_model_info(model_id="claude-sonnet-4.5")]
            return [make_sdk_model_info(model_id="claude-sonnet-4.6")]

    client = _OverlappingSuccessClient([])
    provider = _provider(client, default_model="claude-sonnet-*")

    complete_task = asyncio.create_task(provider.complete(_request("in-flight")))
    await asyncio.wait_for(first_started.wait(), timeout=2.0)

    # Newer list_models() finishes first with 4.6 and wins the sequence guard.
    listed = await provider.list_models()
    assert [m.id for m in listed] == ["claude-sonnet-4.6"]

    # Older complete() discovery returns 4.5, but must resolve/pin against accepted 4.6.
    release_first.set()
    await complete_task
    assert [c["model"] for c in client.session_calls] == ["claude-sonnet-4.6"]
    assert provider._resolved_model_patterns == {"claude-sonnet-*": "claude-sonnet-4.6"}

    # Subsequent completion stays pinned to 4.6 with no extra discovery.
    await provider.complete(_request("follow-up"))
    assert [c["model"] for c in client.session_calls] == ["claude-sonnet-4.6", "claude-sonnet-4.6"]
    assert len(client.list_models_calls) == 2
