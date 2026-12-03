"""
Tests for token resolution precedence.

Contract: contracts/sdk-boundary.md
"""

from __future__ import annotations

import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestResolveTokenPrecedence:
    """AC-1: Test _resolve_token() precedence order."""

    def test_copilot_agent_token_takes_precedence(self) -> None:
        """COPILOT_AGENT_TOKEN takes precedence over GITHUB_TOKEN.

        # Contract: sdk-boundary:Auth:MUST:2
        """
        # Import inline to avoid module-level import issues
        from amplifier_module_provider_github_copilot.sdk_adapter import client

        with patch.dict(
            os.environ,
            {
                "COPILOT_AGENT_TOKEN": "agent-token",
                "GITHUB_TOKEN": "gh-token",
            },
            clear=True,
        ):
            result = client._resolve_token()  # pyright: ignore[reportPrivateUsage]
            assert result == "agent-token"

    def test_copilot_github_token_second_precedence(self) -> None:
        """COPILOT_GITHUB_TOKEN takes precedence over GH_TOKEN.

        # Contract: sdk-boundary:Auth:MUST:2
        """
        from amplifier_module_provider_github_copilot.sdk_adapter import client

        with patch.dict(
            os.environ,
            {
                "COPILOT_GITHUB_TOKEN": "copilot-gh-token",
                "GH_TOKEN": "gh-cli-token",
                "GITHUB_TOKEN": "gh-token",
            },
            clear=True,
        ):
            result = client._resolve_token()  # pyright: ignore[reportPrivateUsage]
            assert result == "copilot-gh-token"

    def test_gh_token_third_precedence(self) -> None:
        """GH_TOKEN takes precedence over GITHUB_TOKEN.

        # Contract: sdk-boundary:Auth:MUST:2
        """
        from amplifier_module_provider_github_copilot.sdk_adapter import client

        with patch.dict(
            os.environ,
            {
                "GH_TOKEN": "gh-cli-token",
                "GITHUB_TOKEN": "gh-token",
            },
            clear=True,
        ):
            result = client._resolve_token()  # pyright: ignore[reportPrivateUsage]
            assert result == "gh-cli-token"

    def test_github_token_fallback(self) -> None:
        """Falls back to GITHUB_TOKEN when others not set.

        # Contract: sdk-boundary:Auth:MUST:2
        """
        from amplifier_module_provider_github_copilot.sdk_adapter import client

        with patch.dict(os.environ, {"GITHUB_TOKEN": "gh-token"}, clear=True):
            result = client._resolve_token()  # pyright: ignore[reportPrivateUsage]
            assert result == "gh-token"

    def test_returns_none_when_no_token(self) -> None:
        """Returns None when no token environment variable is set.

        # Contract: sdk-boundary:Auth:MUST:2
        """
        from amplifier_module_provider_github_copilot.sdk_adapter import client

        with patch.dict(os.environ, {}, clear=True):
            result = client._resolve_token()  # pyright: ignore[reportPrivateUsage]
            assert result is None

    @pytest.mark.parametrize(
        ("env_vars", "expected"),
        [
            pytest.param(
                {"COPILOT_AGENT_TOKEN": "", "COPILOT_GITHUB_TOKEN": "next-token"},
                "next-token",
                id="agent_to_copilot_gh",
            ),
            pytest.param(
                {"COPILOT_GITHUB_TOKEN": "", "GH_TOKEN": "next-token"},
                "next-token",
                id="copilot_gh_to_gh_cli",
            ),
            pytest.param(
                {"GH_TOKEN": "", "GITHUB_TOKEN": "next-token"},
                "next-token",
                id="gh_cli_to_github",
            ),
            pytest.param(
                {"GITHUB_TOKEN": ""},
                None,
                id="github_empty_to_none",
            ),
        ],
    )
    def test_empty_string_token_falls_through(
        self, env_vars: dict[str, str], expected: str | None
    ) -> None:
        """Empty string token falls through to next in precedence order.

        # Contract: sdk-boundary:Auth:MUST:2
        """
        from amplifier_module_provider_github_copilot.sdk_adapter import client

        with patch.dict(os.environ, env_vars, clear=True):
            result = client._resolve_token()  # pyright: ignore[reportPrivateUsage]
            assert result == expected


# ---------------------------------------------------------------------------
# mount() auth-source logging — behavioral check through the real mount path.
# Contract: sdk-boundary:Auth:MUST:2
# ---------------------------------------------------------------------------


class TestLogAuthSource:
    """Verify mount() surfaces the resolver-selected auth path.

    Contract: sdk-boundary:Auth:MUST:2
    """

    _AUTH_VARS: tuple[str, ...] = (
        "COPILOT_AGENT_TOKEN",
        "COPILOT_GITHUB_TOKEN",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    )

    @staticmethod
    def _coordinator() -> MagicMock:
        from amplifier_core import ModuleCoordinator

        coordinator = MagicMock(spec=ModuleCoordinator)
        coordinator.mount = AsyncMock()
        return coordinator

    async def _mount_and_capture_auth_msg(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> str:
        """Run mount() and return the single 'Auth source' log message text.

        Caller MUST configure env vars with monkeypatch BEFORE calling this.
        Asserts exactly one Auth source record was emitted (structural guarantee,
        not a behaviour assertion — behaviour assertions are in each test).
        """
        import logging

        from amplifier_module_provider_github_copilot import mount

        dummy_client = object()
        with caplog.at_level(logging.INFO, logger="amplifier_module_provider_github_copilot"):
            with (
                patch(
                    "amplifier_module_provider_github_copilot._acquire_shared_client",
                    new=AsyncMock(return_value=dummy_client),
                ),
                patch(
                    "amplifier_module_provider_github_copilot._release_shared_client",
                    new=AsyncMock(),
                ),
            ):
                cleanup = await mount(self._coordinator(), config=None)

        assert callable(cleanup), "mount() must return a callable cleanup function"
        await cleanup()

        records = [r for r in caplog.records if "Auth source" in r.getMessage()]
        assert len(records) == 1, (
            f"Expected exactly 1 Auth source record, got {len(records)}: "
            f"{[r.getMessage() for r in caplog.records]}"
        )
        return records[0].getMessage()

    @pytest.mark.asyncio
    async def test_mount_logs_env_var_name_when_copilot_agent_token_set(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Contract: sdk-boundary:Auth:MUST:2

        COPILOT_AGENT_TOKEN set → mount logs it as the active source.
        Mutation check: removing COPILOT_AGENT_TOKEN check in _log_auth_source,
        or removing the call in mount(), turns this red.
        """
        for var in self._AUTH_VARS:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("COPILOT_AGENT_TOKEN", "sentinel-value-never-logged")

        msg = await self._mount_and_capture_auth_msg(caplog)

        assert "COPILOT_AGENT_TOKEN" in msg
        assert "sentinel-value-never-logged" not in msg  # never leak token value
        assert "cached OAuth" not in msg  # env var path must not report OAuth fallback

    @pytest.mark.asyncio
    async def test_mount_logs_cached_oauth_fallback_when_no_env_var(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Contract: sdk-boundary:Auth:MUST:2

        No env var set → mount logs cached-OAuth fallback after resolver miss.
        Guards against silent auth when a user relies on gh auth / VS Code cached OAuth.
        """
        for var in self._AUTH_VARS:
            monkeypatch.delenv(var, raising=False)

        msg = await self._mount_and_capture_auth_msg(caplog)

        assert "cached OAuth" in msg
        for var in self._AUTH_VARS:
            assert var in msg  # all four checked vars must appear as diagnostic signal

    @pytest.mark.asyncio
    async def test_mount_priority_order_copilot_agent_wins_over_github_token(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Contract: sdk-boundary:Auth:MUST:2

        Both env vars set → mount logs the higher-priority source only.
        """
        for var in self._AUTH_VARS:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("COPILOT_AGENT_TOKEN", "v1")
        monkeypatch.setenv("GITHUB_TOKEN", "v2")

        msg = await self._mount_and_capture_auth_msg(caplog)

        assert "COPILOT_AGENT_TOKEN" in msg
        assert "GITHUB_TOKEN (env var)" not in msg  # lower-priority must not appear as active

    @pytest.mark.asyncio
    async def test_mount_binds_config_token_without_touching_environ(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Contract: sdk-boundary:Auth:MUST:4

        A config github_token binds to this instance's client and never
        mutates os.environ (a second instance must not inherit it).
        """
        for var in self._AUTH_VARS:
            monkeypatch.delenv(var, raising=False)

        import amplifier_module_provider_github_copilot as _pkg

        dummy_client = object()
        acquire = AsyncMock(return_value=dummy_client)
        with (
            patch.object(_pkg, "_acquire_shared_client", new=acquire),
            patch.object(_pkg, "_release_shared_client", new=AsyncMock()),
        ):
            cleanup = await _pkg.mount(
                self._coordinator(), config={"github_token": "cfg-token-value"}
            )
        assert cleanup is not None
        await cleanup()

        acquire.assert_awaited_once_with("cfg-token-value")
        assert os.environ.get("GITHUB_TOKEN") is None

    @pytest.mark.asyncio
    async def test_wrapper_config_token_wins_over_env(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Any,
    ) -> None:
        """Contract: sdk-boundary:Auth:MUST:4

        The token bound at construction beats any ambient env var, and an
        unbound wrapper still falls back to the env resolver.
        """
        monkeypatch.setenv("GITHUB_TOKEN", "env-token")

        from amplifier_module_provider_github_copilot.config._paths import ProviderPaths
        from amplifier_module_provider_github_copilot.sdk_adapter import client as client_mod

        paths = ProviderPaths(provider_home=tmp_path / "home", cache_home=tmp_path / "cache")
        seen: list[Any] = []

        class _FakeSdkClient:
            def __init__(self, **kwargs: Any) -> None:
                seen.append(kwargs.get("github"))

            async def start(self) -> None:
                return None

        monkeypatch.setattr(client_mod, "CopilotClient", _FakeSdkClient)

        for token, expected in (("cfg-token", "cfg-token"), (None, "env-token")):
            seen.clear()
            wrapper = client_mod.CopilotClientWrapper(token=token, provider_paths=paths)
            await wrapper._ensure_client_initialized()  # pyright: ignore[reportPrivateUsage]
            assert seen == [{"token": expected}]

    @pytest.mark.asyncio
    async def test_distinct_tokens_get_distinct_shared_clients(self) -> None:
        """Contract: provider-protocol:mount:MUST:7

        Two bindings with different tokens never share a client; the same
        token shares one; the registry key never holds the raw token.
        """
        import amplifier_module_provider_github_copilot as _pkg

        _pkg._shared_clients.clear()  # pyright: ignore[reportPrivateUsage]
        made: dict[str | None, Any] = {}

        def _make(token: str | None = None) -> Any:
            c = MagicMock()
            c.is_healthy.return_value = True
            c.close = AsyncMock()
            made[token] = c
            return c

        try:
            with patch.object(_pkg, "CopilotClientWrapper", side_effect=_make):
                a1 = await _pkg._acquire_shared_client("token-A")  # pyright: ignore[reportPrivateUsage]
                a2 = await _pkg._acquire_shared_client("token-A")  # pyright: ignore[reportPrivateUsage]
                b = await _pkg._acquire_shared_client("token-B")  # pyright: ignore[reportPrivateUsage]
                ambient = await _pkg._acquire_shared_client()  # pyright: ignore[reportPrivateUsage]

            assert a1 is a2
            assert len({id(a1), id(b), id(ambient)}) == 3
            assert set(made) == {"token-A", "token-B", None}
            assert not any("token-" in str(k) for k in _pkg._shared_clients)  # pyright: ignore[reportPrivateUsage]

            # Releasing one binding must not close another's client.
            await _pkg._release_shared_client(b)  # pyright: ignore[reportPrivateUsage]
            made["token-B"].close.assert_awaited_once()
            made["token-A"].close.assert_not_called()
            made[None].close.assert_not_called()
        finally:
            _pkg._shared_clients.clear()  # pyright: ignore[reportPrivateUsage]

    def test_disposable_client_honors_config_token(self) -> None:
        """Contract: sdk-boundary:Auth:MUST:4

        The no-injected-client path builds its wrapper with the config token;
        disabled values (YAML false/0) mean ambient auth, not a token "False".
        """
        from amplifier_module_provider_github_copilot import provider as provider_mod

        def bound_token(config: dict[str, Any]) -> str | None:
            wrapper = provider_mod.GitHubCopilotProvider(config=config)._client  # pyright: ignore[reportPrivateUsage]
            return wrapper._token  # pyright: ignore[reportPrivateUsage]

        assert bound_token({"github_token": " cfg "}) == "cfg"
        assert bound_token({"github_token": False}) is None
        assert bound_token({"github_token": "  "}) is None

        assert provider_mod.config_github_token({"github_token": False}) is None
        assert provider_mod.config_github_token({"github_token": 0}) is None
        assert provider_mod.config_github_token({"github_token": "  "}) is None

    @pytest.mark.asyncio
    async def test_mount_succeeds_if_log_auth_source_raises(self) -> None:
        """A logging failure in _log_auth_source never blocks mount.

        Contract: provider-protocol:mount:MUST:2
        Cross-platform guard: broken log handler must not block users on any OS.
        Mutation check: remove try/except around _log_auth_source() in mount() → turns red.
        """
        import amplifier_module_provider_github_copilot as _pkg
        from amplifier_module_provider_github_copilot import mount

        dummy_client = object()
        with (
            patch.object(
                _pkg, "_log_auth_source", side_effect=RuntimeError("simulated log failure")
            ),
            patch(
                "amplifier_module_provider_github_copilot._acquire_shared_client",
                new=AsyncMock(return_value=dummy_client),
            ),
            patch(
                "amplifier_module_provider_github_copilot._release_shared_client",
                new=AsyncMock(),
            ),
        ):
            cleanup = await mount(self._coordinator(), config=None)

        assert callable(cleanup), "mount() must return a callable cleanup function"
        await cleanup()
