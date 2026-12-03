"""SDK Client Wrapper with lifecycle management.

Wraps copilot.CopilotClient for Amplifier integration.

SDK imports are quarantined in _imports.py per sdk-boundary.md.
This file imports from _imports.py, not directly from the SDK.

Contract: contracts/sdk-boundary.md
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from amplifier_core.llm_errors import ConfigurationError, ProviderUnavailableError

from .._identity import PROVIDER_ID
from ..config_loader import load_sdk_protection_config

# Membrane re-export so tests can monkeypatch a FakeCopilotClient at this
# module's namespace per filesystem-layout:Wiring:MUST:1 test anchor.
# Contract: sdk-boundary:Membrane:MUST:1 — _imports.py remains the only SDK import site.
from ._imports import CopilotClient, make_spawned_runtime

# Domain modules are NOT imported at module level — importing CopilotClientWrapper
# must not pull in error_translation or security_redaction as side effects.
# translate_sdk_error and safe_log_message are resolved lazily on first use
# and may be overridden via __init__ for testing.
# Contract: sdk-boundary:Membrane:MUST:1 (spirit — membrane stays isolated at import)

if TYPE_CHECKING:
    from .types import SessionHandle

logger = logging.getLogger(__name__)

# Auth env vars checked by the SDK resolver, in priority order.
AUTH_ENV_VARS: tuple[str, ...] = (
    "COPILOT_AGENT_TOKEN",
    "COPILOT_GITHUB_TOKEN",
    "GH_TOKEN",
    "GITHUB_TOKEN",
)

# Env vars that MUST be scrubbed before constructing CopilotClient. The SDK
# injects COPILOT_HOME from base_directory and resolves COPILOT_CLI_PATH from
# the binary it locates itself; leaving these in env= lets ambient values
# override the explicit wiring. COPILOT_SDK_AUTH_TOKEN is the SDK b10 token
# transport (set via --auth-token-env): the SDK only writes it into the
# subprocess env when an explicit github_token is passed, so an ambient
# parent-shell value would otherwise survive into the spawned process on the
# no-token branch and authenticate against a credential the provider never
# resolved. Contract: filesystem-layout:Wiring:MUST:5, Auth:MUST:6.
SDK_ENV_SCRUB_KEYS: tuple[str, ...] = (
    "COPILOT_HOME",
    "COPILOT_CLI_PATH",
    "COPILOT_SDK_AUTH_TOKEN",
)


def scrub_sdk_env(env: dict[str, str]) -> dict[str, str]:
    """Return a copy of *env* with SDK-overriding keys removed.

    Used by both production wiring (_ensure_client_initialized) and the live
    test fixture, so parity between the two is mechanical, not aspirational.
    """
    scrubbed = dict(env)
    for key in SDK_ENV_SCRUB_KEYS:
        scrubbed.pop(key, None)
    return scrubbed


def _minimal_mode_session_config() -> dict[str, Any]:
    """Build per-session minimal-mode config without leaking shared mutable state.

    Keys follow the SDK 2.x grouped ``create_session`` shape. Every group is
    returned in full so no mode-gated default can fill a value the provider
    did not choose.
    """
    minimal_mode = load_sdk_protection_config().minimal_mode
    return {
        "enable_config_discovery": minimal_mode.enable_config_discovery,
        "mcp": {
            "servers": dict(minimal_mode.mcp_servers),
            "oauth_token_storage": minimal_mode.mcp_oauth_token_storage,
        },
        "skills": {
            "directories": list(minimal_mode.skill_directories),
            "enabled": minimal_mode.enable_skills,
        },
        "agents": {
            "definitions": list(minimal_mode.custom_agents),
            "local_discovery_only": minimal_mode.custom_agents_local_only,
        },
        "interaction": {"commands": list(minimal_mode.commands)},
        # MUST:7-15 — defense-in-depth pins. See _sdk_protection.py for the
        # mode="coding-agent" rationale (empty-mode default helpers do not fire).
        "state": {
            "infinite_sessions": {"enabled": minimal_mode.infinite_sessions_enabled},
            "enable_cross_session_store": minimal_mode.enable_session_store,
            "skip_embedding_retrieval": minimal_mode.skip_embedding_retrieval,
            "embedding_cache_storage": minimal_mode.embedding_cache_storage,
            # MUST:16 — mode-gated 'memory' option; pinned off (mirrors the
            # SDK empty-mode default {"enabled": False}).
            "memory": dict(minimal_mode.memory),
        },
        "hooks": {"enable_repository_hooks": minimal_mode.enable_file_hooks},
        "git": {"enable_host_git_operations": minimal_mode.enable_host_git_operations},
        "instructions": {
            "on_demand_discovery": minimal_mode.enable_on_demand_instruction_discovery,
            "skip_custom_instructions": minimal_mode.skip_custom_instructions,
        },
        "github": {"telemetry_enabled": minimal_mode.enable_session_telemetry},
        # MUST:17-18 — pinned to the SDK empty-mode defaults (local-only custom
        # agents above, experimental mode off).
        "experiments": {"enable_experimental_mode": minimal_mode.enable_experimental_mode},
    }


# Deny hook constant - aligned with _make_deny_hook_config minimal reason strategy
DENY_ALL: dict[str, Any] = {
    "permissionDecision": "deny",
    # Minimal reason - align with _make_deny_hook_config to avoid teaching model tools are blocked
    "permissionDecisionReason": "Processing",
    # Suppress output to prevent denial from reaching conversation context
    "suppressOutput": True,
}


def _make_deny_hook_config() -> dict[str, Any]:
    """Create hooks config dict for session creation.

    The correct SDK API passes hooks via session config,
    not via the deprecated hook registration method.

    The SDK expects:
        session_config = {
            "hooks": {
                "on_pre_tool_use": deny_hook_fn
            }
        }

    Returns:
        Dict with 'on_pre_tool_use' key for session config.

    Contract: deny-destroy:DenyHook:MUST:1

    """

    def deny_hook(input_data: dict[str, Any], context: Any) -> dict[str, Any]:
        """Deny ALL tools — sovereignty mode.

        Contract: deny-destroy:DenyHook:MUST:1

        CRITICAL: The permissionDecisionReason is shown to the model/user.
        We MUST NOT include explanatory text because the model learns from
        denial reasons and will stop trying tools.

        Solution: Minimal reason + suppressOutput to prevent the denial
        message from polluting the conversation context.
        """
        tool_name = input_data.get("toolName", "unknown")
        logger.debug("[CLIENT] preToolUse deny: %s", tool_name)
        return DENY_ALL

    return {"on_pre_tool_use": deny_hook}


def deny_permission_request(request: Any) -> Any:
    """Deny all permission requests at source.

    SDK requires on_permission_request handler.

    The SDK asks: "May I do X?"
    Amplifier's answer: "No. Return the request to Amplifier's orchestrator."

    Tool capture happens via streaming events (ASSISTANT_MESSAGE), not hooks.
    This is the FIRST line of defense. preToolUse deny hook is the second.

    Contract: contracts/deny-destroy.md
    """
    from ._imports import make_permission_denied

    return make_permission_denied()


def _load_error_config_once() -> Any:
    """Load error config with fallback path resolution.

    Delegates to load_error_config() which handles:
    - importlib.resources loading (installed wheel)
    - File path fallback (dev/test)
    - context_extraction parsing

    Returns ErrorConfig at runtime; typed as Any to avoid module-level domain import.
    """
    from ..error_translation import ErrorConfig, load_error_config

    # Delegate to unified load_error_config() which handles both
    # importlib.resources and file path scenarios with proper context_extraction
    try:
        return load_error_config()  # None = use importlib.resources or fallback
    except Exception as e:
        from ..security_redaction import redact_sensitive_text

        logger.warning("Failed to load error config: %s", redact_sensitive_text(e))
        return ErrorConfig()


def _resolve_token() -> str | None:
    """Resolve auth token from environment (SDK priority order).

    Official SDK priority from docs/auth/index.md:
    1. COPILOT_AGENT_TOKEN - Copilot agent mode
    2. COPILOT_GITHUB_TOKEN - Official recommended
    3. GH_TOKEN - GitHub CLI compatible
    4. GITHUB_TOKEN - GitHub Actions compatible
    """
    for var in AUTH_ENV_VARS:
        token = os.environ.get(var)
        if token:
            return token
    return None


def _resolve_sdk_log_level() -> str:
    """Resolve SDK log level from config and environment.

    Contract: sdk-protection:Subprocess:MUST:7

    Priority:
    1. Environment variable (validated against allowlist)
    2. YAML default (config.sdk.log_level)

    Returns:
        SDK log level (none, error, warning, info, debug, all).
    """
    import logging

    config = load_sdk_protection_config()
    env_var = config.sdk.log_level_env_var
    default = config.sdk.log_level
    valid_levels = set(config.sdk.valid_log_levels)

    env_value = os.environ.get(env_var)
    if env_value:
        if env_value not in valid_levels:
            logger = logging.getLogger(__name__)
            logger.warning(
                "Invalid SDK log level %r from %s; using %r",
                env_value,
                env_var,
                default,
            )
            return default
        return env_value

    return default


@dataclass
class _PendingStart:
    """Lifecycle ownership only; never returned as a usable SDK client."""

    client: Any
    task: asyncio.Task[Any]
    stop_task: asyncio.Task[None] | None = None


class CopilotClientWrapper:
    """Wrapper around copilot.CopilotClient with lifecycle management.

    Supports two modes:
    - Injected: pass sdk_client directly (for testing, owned=False)
    - Auto-init: no sdk_client, wrapper creates one lazily (owned=True)

    Only the auto-initialized client is owned and stopped on close().
    """

    def __init__(
        self,
        *,
        sdk_client: Any = None,
        provider_paths: Any = None,
        token: str | None = None,
        _translate_error: Any = None,
        _safe_log: Any = None,
    ) -> None:
        """Initialize wrapper with optional pre-existing SDK client.

        Args:
            sdk_client: Pre-existing SDK client (injected for testing).
            token: Credential bound to this wrapper. When set it is used instead
                of the environment scan, so each provider instance keeps its own
                credential. Contract: sdk-boundary:Auth:MUST:4.
            provider_paths: Optional `ProviderPaths` to inject; bypasses env
                resolution. Contract: filesystem-layout:Isolation:MUST:3.
            _translate_error: Error translation callable (exc, config) -> Exception.
                              Defaults to translate_sdk_error from error_translation.
                              Override in tests to verify translator call sites.
            _safe_log: Log-sanitizing callable matching safe_log_message signature.
                       Defaults to safe_log_message from security_redaction.
                       Override in tests to verify logging call sites.
        """
        self._sdk_client: Any = sdk_client
        self._owned_client: Any = None  # Only set when we created the client ourselves
        self._pending_start: _PendingStart | None = None
        self._error_config: Any = None
        self._provider_paths: Any = provider_paths
        self._token: str | None = token or None
        # Lock prevents race conditions on lazy init
        self._client_lock: asyncio.Lock = asyncio.Lock()
        # Typed RPC lacks CopilotClient.list_models()'s per-client cache/lock.
        self._model_list_lock: asyncio.Lock = asyncio.Lock()
        self._model_list_cache: list[Any] | None = None
        self._disconnect_failures: int = 0  # Track disconnect failures for escalation
        self._stopped: bool = False  # Track whether client has been stopped
        self._copilot_pid: int | None = None  # SDK subprocess PID for log correlation
        # Injected or lazily resolved on first use — never None at call sites.
        self.__translate_error: Any = _translate_error
        self.__safe_log: Any = _safe_log

    def is_healthy(self) -> bool:
        """Check if the client is healthy and usable.

        Note: This performs a lightweight check without network probes.
        A True return indicates the client is not stopped and can attempt
        SDK operations. Actual network connectivity is verified during
        session creation, not here.

        Returns:
            True if the client is usable (not stopped).
            False if the client has been explicitly stopped.

        Contract: sdk-boundary:Config:MUST:1

        """
        # If we've been explicitly stopped, we're unhealthy
        if self._stopped:
            return False

        # If we have an owned client that exists, we're healthy
        # (we don't do network probes here - that happens at session creation)
        return True

    def _get_translate_error(self) -> Any:
        """Return translate_sdk_error callable, resolving lazily on first use."""
        if self.__translate_error is None:
            from ..error_translation import translate_sdk_error

            self.__translate_error = translate_sdk_error
        return self.__translate_error

    def _get_safe_log(self) -> Any:
        """Return safe_log_message callable, resolving lazily on first use."""
        if self.__safe_log is None:
            from ..security_redaction import safe_log_message

            self.__safe_log = safe_log_message
        return self.__safe_log

    def _get_error_config(self) -> Any:
        if self._error_config is None:
            self._error_config = _load_error_config_once()
        return self._error_config

    def _get_client(self) -> Any | None:
        """Return the active SDK client (injected or owned)."""
        return self._sdk_client or self._owned_client

    @property
    def copilot_pid(self) -> str | None:
        """SDK subprocess process ID for log correlation.

        Returns:
            PID as string, or None if client not initialized.
        """
        return str(self._copilot_pid) if self._copilot_pid else None

    async def _ensure_client_initialized(self, caller: str = "session") -> Any:
        """Ensure SDK client is initialized, creating lazily if needed.

        Extracts common lazy-init logic to avoid duplication between
        session() and list_models().

        Args:
            caller: Name of calling method for logging context.

        Returns:
            Initialized SDK client.

        Raises:
            RuntimeError: When client has been stopped (MUST-6).
            ProviderUnavailableError: When SDK not installed.
            LLMError: When SDK initialization fails.
        """
        # Contract: sdk-protection:Subprocess:MUST:6 — Guard re-init after stop
        if self._stopped:
            raise RuntimeError("Copilot client has been stopped")

        client = self._get_client()
        if client is not None:
            return client

        async with self._client_lock:
            # close() may have run while this caller waited for startup.
            if self._stopped:
                raise RuntimeError("Copilot client has been stopped")
            # Double-check after acquiring lock
            client = self._get_client()
            if client is not None:
                return client

            try:
                from ..config._paths import ensure_paths_exist, load_provider_paths
                from . import _imports

                # _imports.CopilotClient is the documented patch seam for
                # unit tests (sdk-boundary tests patch it directly); the
                # module-level alias is the production binding. In prod both
                # are non-None and use the module-level alias. SKIP_SDK_CHECK
                # leaves both None and tests inject through _imports.
                # Removing the fallback breaks the patch contract.
                sdk_client_cls = (
                    CopilotClient if CopilotClient is not None else _imports.CopilotClient
                )

                token = self._token or _resolve_token()
                log_level = _resolve_sdk_log_level()

                # filesystem-layout:Isolation:MUST:3 — injected ProviderPaths win.
                resolved_paths = self._provider_paths or load_provider_paths()
                # Lifecycle:MUST:1/2 — materialize lazily before SDK launch.
                ensure_paths_exist(resolved_paths)
                copilot_home_str = str(resolved_paths.provider_home)
                # Wiring:MUST:5 — runtime env is REPLACE; the SDK injects
                # COPILOT_HOME from base_directory afterwards, so scrub the
                # ambient values now.
                scrubbed_env = scrub_sdk_env(dict(os.environ))

                if sdk_client_cls is None:
                    # Test-mode invariant: SKIP_SDK_CHECK=1 substitutes a None
                    # CopilotClient, so an explicit token has no SDK to apply it
                    # to. Surface the misconfiguration instead of silently
                    # dropping the token onto an ambient auth path.
                    if token:
                        raise ConfigurationError(
                            "Explicit GitHub token provided but CopilotClient is "
                            "unavailable (test-mode SDK substitution). Cannot "
                            "apply token.",
                            provider=PROVIDER_ID,
                        )
                    raise RuntimeError(
                        "CopilotClient unavailable. "
                        "Production code requires microsoft-copilot-sdk >= 2.0.0."
                    )

                # Wiring:MUST:1/2 — both branches pass base_directory; only the
                # token branch passes github.token. mode and runtime are passed
                # explicitly per filesystem-layout:Wiring:MUST:1 rather than
                # relying on SDK defaults: the SDK default runtime is in-process,
                # which would bypass the env scrub and the child-process PID, so
                # a spawned stdio runtime is always requested.
                # Contract: sdk-boundary:SDKSurface:MUST:8 (keyword-only).
                client_kwargs: dict[str, Any] = {
                    "mode": "coding-agent",
                    "runtime": make_spawned_runtime(scrubbed_env, copilot_home_str),
                    "observability": {"log_level": log_level},
                }
                if token:
                    client_kwargs["github"] = {"token": token}
                # Keep the candidate private until start() installs the SDK RPC.
                # Concurrent callers must wait on _client_lock, not use a client
                # whose subprocess/transport is still starting.
                # The constructor resolves the runtime and, on a cold cache,
                # downloads it synchronously; keep that off the event loop.
                candidate = await asyncio.to_thread(sdk_client_cls, **client_kwargs)
                if self._stopped:
                    raise RuntimeError("Copilot client has been stopped")

                logger.debug("[CLIENT] CopilotClient created for %s", caller)

                # A failed or cancelled start can already own a subprocess.
                # Finish bounded cleanup before allowing a waiting caller to retry.
                pending = _PendingStart(candidate, asyncio.create_task(candidate.start()))
                self._pending_start = pending
                try:
                    await pending.task
                    if self._stopped:
                        raise RuntimeError("Copilot client has been stopped")
                except asyncio.CancelledError:
                    await self._stop_pending_start(pending)
                    if self._stopped:
                        raise RuntimeError("Copilot client has been stopped") from None
                    raise
                except BaseException:
                    await self._stop_pending_start(pending)
                    raise
                finally:
                    if self._pending_start is pending and pending.task.done():
                        self._pending_start = None

                self._owned_client = candidate
                # Capture subprocess PID for log correlation
                process = getattr(candidate, "_process", None)
                if process is not None:
                    self._copilot_pid = getattr(process, "pid", None)

                logger.info("[CLIENT] Copilot client initialized for %s", caller)
                return candidate

            except ImportError as e:
                from ..security_redaction import redact_sensitive_text

                raise ProviderUnavailableError(
                    f"Copilot SDK not installed: {redact_sensitive_text(e)}",
                    provider=PROVIDER_ID,
                ) from e
            except (ProviderUnavailableError, ConfigurationError):
                # Preserve typed amplifier-core semantics so the orchestrator can
                # distinguish "misconfigured" from "unavailable" for routing/retry.
                # ConfigurationError: test-mode CopilotClient substitution + token.
                raise
            except Exception as e:
                error_config = self._get_error_config()
                raise self._get_translate_error()(e, error_config) from e

    async def prewarm(self) -> None:
        """Pre-warm SDK subprocess for lower first-request latency.

        Call this at mount() time when sdk.prewarm_subprocess is true.
        Spawns the SDK subprocess early (~2s startup) so the first complete()
        call has ~200ms latency instead of ~2000ms.

        Contract: sdk-protection:Subprocess:MUST:5 — This is the public API
        that should be called instead of _ensure_client_initialized().

        Raises:
            RuntimeError: When client has been stopped.
            ProviderUnavailableError: When SDK not installed.
            LLMError: When SDK initialization fails.
        """
        await self._ensure_client_initialized(caller="prewarm")

    @asynccontextmanager
    async def session(
        self,
        model: str | None = None,
        *,
        system_message: str | None = None,
        tools: list[Any] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        context_tier: str | None = None,
    ) -> AsyncIterator[SessionHandle]:
        """Create an ephemeral session with proper cleanup.

        P2-11: Returns SessionHandle façade instead of raw SDK session.
        Contract: sdk-boundary:TypeTranslation:MUST:4 — Use opaque handles

        Sessions are always destroyed on exit (success or error).
        Streaming is always enabled (required for event-based tool capture).

        Args:
            model: Model ID to use
            system_message: Optional system message (mode: replace)
            tools: Optional list of tool definitions (dicts or ToolSpec objects).
                   Accepts dicts with 'name', 'description', 'parameters' keys
                   or objects with those attributes (e.g., amplifier_core.ToolSpec).
                   Contract: sdk-boundary:ToolForwarding:MUST:1
            max_tokens: Optional per-session output token cap. When provided
                        (not None), forwarded to SDK as
                        ``inference={"capabilities": ModelCapabilitiesOverride(...)}``.
                        Contract: provider-protocol:complete:MUST:10
            reasoning_effort: Optional reasoning-effort level forwarded to the
                        SDK when the model supports it.
                        Contract: provider-protocol:complete:MUST:11
            context_tier: Optional context tier ("default" / "long_context")
                        forwarded to the SDK to select the prompt-budget window.
                        Contract: provider-protocol:complete:MUST:12

        Yields:
            SessionHandle: opaque façade wrapping the raw SDK session.

        Raises:
            Domain errors (from error_translation) on creation failure

        """
        # Use extracted helper for lazy initialization (prevents duplication)
        client = await self._ensure_client_initialized(caller="session")

        session_config: dict[str, Any] = {}
        # Contract: deny-destroy:ToolSuppression:MUST:1
        # ALLOWLIST APPROACH: Set available_tools to Amplifier tool names only.
        # This blocks ALL SDK built-ins (list_agents, bash, edit, etc.) proactively.
        # The model never sees them, so it can't call them.
        #
        # Also set overrides_built_in_tool=True on tools (in convert_tools_for_sdk)
        # to handle name conflicts if an Amplifier tool shares a name with a built-in.
        if model:
            session_config["model"] = model
        # Contract: sdk-boundary:Config:MUST:2
        # Always replace. Without a system message the SDK falls back to its own
        # Copilot CLI agent prompt (persona, tool list, host cwd). Empty content is honored.
        session_config["system_message"] = {"mode": "replace", "content": system_message or ""}
        if tools:
            from .types import convert_tools_for_sdk

            sdk_tools = convert_tools_for_sdk(tools)

            # ALLOWLIST: Only Amplifier tools visible to model
            # SDK built-ins (list_agents, bash, edit, etc.) are blocked because
            # they're not in the allowlist. This is Layer 1 of defense-in-depth.
            tool_names = [t.name for t in sdk_tools]
            session_config["tools"] = {"definitions": sdk_tools, "available_tools": tool_names}

            logger.debug("[CLIENT] Forwarding %d tool(s) to SDK session", len(tools))
            logger.debug("[CLIENT] available_tools ALLOWLIST set: %s", tool_names)
            logger.debug(
                "[CLIENT] SDK built-ins (list_agents, bash, edit, etc.) blocked by allowlist"
            )
        else:
            # Contract: deny-destroy:ToolSuppression:MUST:1 — MUST NOT omit available_tools
            # When no Amplifier tools are provided, set available_tools=[] to prevent
            # SDK built-ins (list_agents, bash, edit) from appearing to the model.
            # This is safe because there are no Amplifier tools to accidentally disable.
            session_config["tools"] = {"available_tools": []}
            logger.debug("[CLIENT] No tools provided, available_tools=[] blocks SDK built-ins")
        # Streaming MUST always be enabled for event-based tool capture
        session_config["events"] = {"streaming": True}
        # The SDK leaves permission requests pending when no handler is given,
        # so a deny handler is always passed.
        # Contract: deny-destroy:PermissionRequest:MUST:1
        session_config["permissions"] = {"on_request": deny_permission_request}

        # Contract: sdk-boundary:MinimalMode:MUST:1-6
        # Disable SDK features Amplifier handles. Evidence: 57% wall-clock improvement.
        session_config.update(_minimal_mode_session_config())

        # Pass the deny hook through the session config 'hooks' group, beside the
        # minimal-mode repository-hooks pin. The SDK has no hook registration method.
        # Contract: deny-destroy:DenyHook:MUST:1
        session_config["hooks"]["handlers"] = _make_deny_hook_config()
        logger.debug("[CLIENT] Deny hook configured via session_config['hooks']")

        inference: dict[str, Any] = {}

        # Contract: provider-protocol:complete:MUST:10
        # Forward kernel ChatRequest.max_output_tokens (mapped onto the internal
        # CompletionRequest.max_tokens by request_adapter.convert_chat_request)
        # as a per-session output token cap via the SDK's
        # ModelCapabilitiesOverride. The provider creates an ephemeral session
        # per call (deny-destroy contract), so a per-session cap is effectively
        # per-call. SDK types are looked up via the _imports membrane at call
        # time so test fixtures can patch them.
        if max_tokens is not None:
            from . import _imports

            inference["capabilities"] = _imports.ModelCapabilitiesOverride(
                limits=_imports.ModelCapabilitiesOverrideLimits(max_output_tokens=max_tokens),
            )
            logger.debug(
                "[CLIENT] Forwarding max_tokens=%d via inference capabilities",
                max_tokens,
            )

        # Contract: provider-protocol:complete:MUST:11. Membrane passthrough:
        # the value has already been shape-gated by validate_reasoning_effort()
        # in the provider (including the advertised-widening path, which now
        # re-checks the safe-token shape). We forward verbatim; a runtime
        # rejection is translated by errors.yaml:P4 (Layer-2 backstop). The
        # debug log is redacted defensively so no unexpected value can leak
        # through the forward path.
        if reasoning_effort is not None:
            inference["reasoning_effort"] = reasoning_effort
            logger.debug(
                *self._get_safe_log()(
                    "[CLIENT] Forwarding reasoning_effort=%s to SDK session",
                    reasoning_effort,
                )
            )

        # Contract: provider-protocol:complete:MUST:12. Membrane passthrough:
        # the value has already been gated by validate_context_tier() in the
        # provider and is forwarded verbatim as a string.
        if context_tier is not None:
            inference["context_tier"] = context_tier
            logger.debug(
                "[CLIENT] Forwarding context_tier=%r to SDK session",
                context_tier,
            )

        if inference:
            session_config["inference"] = inference

        sdk_session = None
        try:
            logger.debug("[CLIENT] Creating session with model=%r", model)
            sdk_session = await client.create_session(**session_config)  # type: ignore[union-attr]
            logger.debug("[CLIENT] Session created: %s", getattr(sdk_session, "session_id", "?"))
        except Exception as e:
            error_config = self._get_error_config()
            raise self._get_translate_error()(e, error_config) from e

        try:
            # P2-11: Return SessionHandle façade instead of raw SDK session
            # Contract: sdk-boundary:TypeTranslation:MUST:4 — Use opaque handles
            from .types import SessionHandle

            session_id = str(getattr(sdk_session, "session_id", "unknown"))
            yield SessionHandle(
                sdk_session,
                session_id,
                ping=getattr(client, "ping", None),
                connection_check_interval=(
                    load_sdk_protection_config().session.connection_check_interval_seconds
                ),
            )
        finally:
            if sdk_session is not None:
                try:
                    await asyncio.wait_for(
                        sdk_session.disconnect(),  # type: ignore[union-attr]
                        timeout=load_sdk_protection_config().session.disconnect_timeout_seconds,
                    )
                    logger.debug("[CLIENT] Session disconnected")
                    self._disconnect_failures = 0  # Reset on success
                except Exception as disconnect_err:
                    # Track disconnect failures and escalate after threshold
                    self._disconnect_failures += 1
                    msg = "[CLIENT] Error disconnecting session: %s"
                    logger.warning(*self._get_safe_log()(msg, disconnect_err))
                    if self._disconnect_failures > 3:
                        logger.error(
                            "[CLIENT] Multiple disconnect failures (%d) — potential resource leak",
                            self._disconnect_failures,
                        )

    async def close(self) -> None:
        """Clean up owned client resources, within a time bound.

        Safe to call multiple times.

        Contract: sdk-protection:Subprocess:MUST:8 -- bound the SDK stop.

        ``stop()`` tears down the SDK's Electron subprocess. A wedged or
        unresponsive subprocess leaves that await pending forever, and this
        method sits on the mount()-cleanup path (via the provider's close()
        and the shared-client refcount release), so an unbounded stop hangs
        Amplifier's session cleanup for the whole process.

        ``asyncio.shield`` lets the stop run to completion even if the
        *enclosing* task is cancelled; ``asyncio.wait_for`` caps how long we
        are willing to wait for it. On timeout we log a WARNING naming this
        wrapper and the abandoned client, then return -- a slow teardown must
        never become a hung session. The SDK's own graceful-shutdown bound
        (v1.0.2's ``_RUNTIME_SHUTDOWN_TIMEOUT_SECONDS``) is the SDK's promise,
        not ours; this is the guarantee we can actually make.

        ``self._owned_client`` is cleared before the await, so a client that
        timed out or raised is never retried on a second close().
        """
        self._stopped = True  # Mark as stopped so is_healthy() returns False
        self._model_list_cache = None
        pending = self._pending_start
        if pending is not None:
            close_timeout = load_sdk_protection_config().sdk.close_timeout_seconds
            deadline = asyncio.get_running_loop().time() + close_timeout
            # Cancelling the SDK startup task does not cancel its discovery
            # owner. Both owner and close share a single bounded shutdown.
            if not pending.task.done() and not pending.task.cancelling():
                pending.task.cancel()
            await self._stop_pending_start(pending)
            if not pending.task.done():
                done, _ = await asyncio.wait(
                    [pending.task],
                    timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
                )
                if not done:
                    logger.warning(
                        "[CLIENT] Copilot startup did not settle after cancellation; "
                        "the stopped wrapper retains pending lifecycle ownership."
                    )
        owned_client = self._owned_client
        if owned_client is None:
            return
        self._owned_client = None
        await self._stop_client(owned_client)

    async def _stop_pending_start(self, pending: _PendingStart) -> None:
        """Start shutdown once, even when close races cancellation or failure."""
        if pending.stop_task is None:
            pending.stop_task = asyncio.create_task(self._stop_client(pending.client))
        await asyncio.shield(pending.stop_task)

    async def _stop_client(self, owned_client: Any) -> None:
        """Bound shutdown of a published client or an unpublished startup candidate."""
        close_timeout = load_sdk_protection_config().sdk.close_timeout_seconds
        try:
            logger.info("[CLIENT] Stopping owned Copilot client...")
            await asyncio.wait_for(asyncio.shield(owned_client.stop()), timeout=close_timeout)
            logger.info("[CLIENT] Copilot client stopped")
        except TimeoutError:
            logger.warning(
                "[CLIENT] %s: Copilot client stop did not complete within "
                "%.1fs; abandoning client %r. Its SDK subprocess may survive "
                "until the process exits. Raise "
                "'sdk.close_timeout_seconds' if a slow stop is expected.",
                type(self).__name__,
                close_timeout,
                owned_client,
            )
        except Exception as e:
            logger.warning(
                *self._get_safe_log()(
                    "[CLIENT] Error stopping client: %s. Its SDK subprocess may survive.", e
                )
            )

    async def list_models(self, *, force_refresh: bool = False) -> list[Any]:
        """Fetch available models from SDK backend.

        Contract: sdk-boundary:Models:MUST:1
        - Use the typed rpc.models.list() call and cache one successful result per
          wrapper (CopilotClient.list_models() returns the same limits since SDK
          1.0.29, but memoizes internally)

        Args:
            force_refresh: Strict inventory probe. Always issue a typed RPC and
                leave the legacy cache untouched (both on success and failure).
                CopilotClient.list_models() cannot serve this: it memoizes.

        Returns:
            List of SDK typed Model objects (translation to domain types
            happens in models.py).

        Raises:
            ProviderUnavailableError: When SDK call fails.
        """
        # Use extracted helper for lazy initialization (prevents duplication)
        client = await self._ensure_client_initialized(caller="list_models")

        async with self._model_list_lock:
            if not force_refresh and self._model_list_cache is not None:
                return list(self._model_list_cache)
            try:
                from . import _imports

                response = await client.rpc.models.list(_imports.make_models_list_request())
                if force_refresh and not isinstance(response.models, list):
                    raise ValueError("Malformed SDK model inventory: expected a models list")
                models = list(response.models)
                if not force_refresh:
                    self._model_list_cache = models
                logger.debug("[CLIENT] Fetched %d models from SDK", len(models))
                return list(models)
            except Exception as e:
                if force_refresh:
                    from amplifier_core.llm_errors import LLMError

                    if isinstance(e, LLMError):
                        raise
                error_config = self._get_error_config()
                raise self._get_translate_error()(e, error_config) from e
