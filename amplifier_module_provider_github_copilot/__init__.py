"""GitHub Copilot Provider for Amplifier.

Two-Medium Architecture:
- Python for mechanism AND policy (config/_*.py)
- Markdown for contracts (contracts/*.md)

YAML is reserved exclusively for SDK-correlated tabular data
(config/data/errors.yaml, events.yaml) — never for policy.

Contract: contracts/provider-protocol.md
"""

from __future__ import annotations

# Eager dependency check: ensure microsoft-copilot-sdk is installed.
# All SDK imports in this module are lazy (inside function bodies) so the module
# would otherwise import successfully without the SDK. That tricks Amplifier's
# provider discovery into thinking the module is fully functional, which prevents
# the automatic dependency-installation fallback from ever running.
# Using importlib.metadata avoids importing the SDK itself at module load time.
# Contract: sdk-boundary.md MUST:5
#
# SDK check bypass: test-only convenience guard — NOT a security boundary.
# Requires both env var AND pytest in sys.modules to reduce accidental misuse.
import asyncio
import os as _os
import threading
from importlib.metadata import PackageNotFoundError as _PkgNotFoundError
from importlib.metadata import version as _pkg_version

from packaging.version import InvalidVersion as _InvalidVersion
from packaging.version import Version as _Version

from ._identity import PROVIDER_ID

# Single source of truth for pytest detection — defined in _platform.py.
# Both __init__.py and sdk_adapter/_imports.py import from there.
from ._platform import is_pytest_running  # noqa: E402 (before SDK check block)

# Only skip SDK check if BOTH conditions are met:
# 1. SKIP_SDK_CHECK env var is set
# 2. pytest is actually running (convenience guard, NOT a security boundary)
_SKIP_SDK_CHECK = _os.environ.get("SKIP_SDK_CHECK") and is_pytest_running()


def _check_sdk_version(version_str: str) -> None:
    """Raise ImportError if the SDK version does not satisfy the support floor (>=2.0.0).

    The floor is the first ``microsoft-copilot-sdk`` release. The adapter calls
    ``CopilotClient(mode="coding-agent", runtime=..., ...)`` and passes the
    grouped ``create_session`` options (``tools``, ``state``, ``mcp``, ...),
    which exist from 2.0.0. Older installs are rejected here at import time so
    the user gets an actionable reinstall message instead of a deferred
    ``TypeError``.

    The exact pyproject pin (``==2.0.6``) is enforced separately by
    ``tests/_sdk_version_gate.py``; this guard only enforces the floor.

    Extracted for testability — module-level code that runs under
    SKIP_SDK_CHECK cannot be reached by unit tests; this function can be
    imported and tested directly.

    Contract: sdk-boundary:Membrane:MUST:5
    """
    if _parse_sdk_version(version_str) < _SDK_FLOOR:
        raise ImportError(
            f"microsoft-copilot-sdk=={version_str} is below the minimum supported "
            "version (>=2.0.0 required). "
            "Pinned target: ==2.0.6 (pyproject.toml). "
            "Reinstall with: pip install 'microsoft-copilot-sdk==2.0.6' "
            f"or: amplifier provider install --force {PROVIDER_ID}"
        )


_SDK_FLOOR: _Version = _Version("2.0.0")
_SDK_UNPARSEABLE: _Version = _Version("0.0.0a0")


def _parse_sdk_version(version_str: str) -> _Version:
    """Parse a microsoft-copilot-sdk PyPI release identifier (PEP 440).

    Uses ``packaging.version.Version`` for full PEP 440 coverage (pre/post/
    local/dev releases all ordered correctly). Unparseable input maps to a
    sentinel below every real release so the guard fails closed.
    """
    try:
        return _Version(version_str)
    except _InvalidVersion:
        return _SDK_UNPARSEABLE


if not _SKIP_SDK_CHECK:  # pragma: no cover
    try:
        _sdk_version = _pkg_version("microsoft-copilot-sdk")
    except _PkgNotFoundError as _e:
        # SDK required; tests only run with SDK installed
        raise ImportError(
            "Required dependency 'microsoft-copilot-sdk' is not installed. "
            "Install with:  pip install 'microsoft-copilot-sdk==2.0.6'"
        ) from _e
    # Contract: sdk-boundary:Membrane:MUST:5 — fail at import time on wrong version.
    _check_sdk_version(_sdk_version)

# E402: These imports are intentionally after SDK check - we verify SDK
# installation before importing modules that depend on it (Two-Medium Architecture).
import difflib  # noqa: E402
import hashlib  # noqa: E402
import logging  # noqa: E402
from collections.abc import Awaitable, Callable  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any, NoReturn  # noqa: E402

from amplifier_core import ModuleCoordinator  # noqa: E402

from .config_loader import load_sdk_protection_config  # noqa: E402
from .error_translation import AbortError  # noqa: E402
from .provider import GitHubCopilotProvider, config_github_token  # noqa: E402

# Contract: sdk-boundary:Membrane:MUST:1 — import from sdk_adapter package, not submodules
from .sdk_adapter import AUTH_ENV_VARS, CopilotClientWrapper  # noqa: E402
from .session_cost import SessionCost  # noqa: E402

# Contract: provider-protocol:public_api:MUST:1 — must match pyproject.toml [project].version
# Verified by tests/test_behaviors.py::TestPackageVersionConsistency
__version__ = "2.8.0"

# Amplifier module metadata
__amplifier_module_type__ = "provider"

# Type alias for cleanup function
CleanupFn = Callable[[], Awaitable[None]]

# ============================================================================
# Process-Level Singleton State
# ============================================================================
# The Copilot SDK subprocess consumes ~500MB (Electron-based). Without a
# process-level singleton, N sub-agents spawned by Amplifier's task tool
# each create their own CopilotClientWrapper → N × ~500MB memory.
#
# Clients are shared per credential: instances mounted with the same credential
# (or the ambient environment) share one client; a different credential gets its
# own. Contract: provider-protocol:mount:MUST:7

_shared_clients: dict[str | None, _SharedEntry] = {}
# threading.Lock (not asyncio.Lock) — safe across event loops
# asyncio.Lock is event-loop-scoped; awaiting it from a different loop raises
# RuntimeError. threading.Lock works correctly in all asyncio / multi-loop scenarios.
_state_lock = threading.Lock()
# Upper bound for loading per-model limits at mount (subprocess start + catalog).
_MOUNT_WARM_TIMEOUT_SECONDS = 10.0


@dataclass
class _SharedEntry:
    client: CopilotClientWrapper
    refcount: int


def _client_key(token: str | None) -> str | None:
    """Registry key for a credential: its digest, never the raw secret."""
    return hashlib.sha256(token.encode()).hexdigest() if token else None


async def _acquire_shared_client(token: str | None = None) -> CopilotClientWrapper:
    """Acquire a reference to the shared client for a credential, creating if needed.

    ``token`` is the instance's own configured credential; None means ambient
    (environment / cached login) auth.

    Uses threading.Lock (not asyncio.Lock) so multiple event loops can share
    the registry without triggering cross-loop RuntimeError.
    CopilotClientWrapper() construction is synchronous, so all state mutations
    fit inside the threading.Lock section. Async cleanup of an old unhealthy
    client happens OUTSIDE the lock to avoid holding it during I/O.

    Returns:
        The shared CopilotClientWrapper instance for this credential.

    Raises:
        TimeoutError: If lock cannot be acquired within 30 seconds.

    """
    key = _client_key(token)

    # Contract: sdk-protection:Singleton:MUST:8 — timeout sourced from YAML
    lock_timeout = load_sdk_protection_config().singleton.lock_timeout_seconds
    acquired = _state_lock.acquire(timeout=lock_timeout)
    if not acquired:
        raise TimeoutError(f"Failed to acquire shared client lock within {lock_timeout}s")

    result_client: CopilotClientWrapper | None = None
    old_client: CopilotClientWrapper | None = None

    try:
        entry = _shared_clients.get(key)
        if entry is not None:
            if entry.client.is_healthy():
                entry.refcount += 1
                result_client = entry.client
            else:
                # Unhealthy — stash for async close OUTSIDE lock
                logging.getLogger(__name__).warning(
                    "[SINGLETON] Existing client unhealthy, replacing..."
                )
                old_client = entry.client
                del _shared_clients[key]

        if result_client is None:
            # Create new client — constructor is sync; safe inside threading.Lock
            result_client = CopilotClientWrapper(token=token)
            _shared_clients[key] = _SharedEntry(result_client, 1)
    finally:
        _state_lock.release()

    # Close old unhealthy client outside lock (async operation)
    if old_client is not None:
        try:
            await old_client.close()
        except Exception as close_err:
            from .security_redaction import redact_sensitive_text

            logging.getLogger(__name__).warning(
                "[SINGLETON] Error closing unhealthy client: %s",
                redact_sensitive_text(close_err),
            )
        except BaseException:
            # Cancelled: the caller never receives the new client, so its
            # reference would never be released.
            await _release_shared_client(result_client)
            raise

    return result_client


async def _cancel_prewarm_task(task: asyncio.Task[None] | None) -> None:
    """Cancel one mount's prewarm task, if any, and await its termination.

    Idempotent; safe to call from both the success-path cleanup() closure and
    the mount() failure handler. Each mount owns its own task, so one mount's
    cleanup never cancels another's. Contract: sdk-protection:Subprocess:MUST:5.
    """
    if task is None or task.done():
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception:
        # _prewarm() at __init__.py:374-386 catches and logs Exception itself
        # (with redaction). By the time the task resolves here only
        # CancelledError or a re-raised non-Exception should surface; still,
        # log at DEBUG (not WARN) so a future regression that removes the
        # inner handler leaves a traceable signal without competing with
        # the original mount-failure WARN being handled by the caller.
        # Contract: sdk-protection:Subprocess:MUST:5.
        # Pinned by: tests/test_client_lifecycle.py::TestPrewarmSubprocess::
        #   test_cancel_prewarm_task_suppresses_inner_exception_branch.
        logging.getLogger(__name__).debug(
            "[CLEANUP] cancel-site suppressed non-CancelledError from prewarm task",
            exc_info=True,
        )


async def _release_shared_client(client: CopilotClientWrapper | None = None) -> None:
    """Release a reference to a shared client, closing when its count reaches 0.

    Call once per acquire. A client no longer in the registry is ignored, but
    a second call for a client that is still shared drops another holder's
    reference, so callers guard against releasing twice (see ``cleanup``).
    """
    client_to_close: CopilotClientWrapper | None = None

    with _state_lock:
        for key, entry in list(_shared_clients.items()):
            if entry.client is not client:
                continue
            entry.refcount -= 1
            if entry.refcount <= 0:
                logging.getLogger(__name__).info(
                    "[SINGLETON] Last reference released, closing shared client..."
                )
                client_to_close = entry.client
                del _shared_clients[key]
            break

    # Close outside lock (async operation)
    if client_to_close is not None:
        try:
            await client_to_close.close()
        except Exception as close_err:
            from .security_redaction import redact_sensitive_text

            logging.getLogger(__name__).warning(
                "[SINGLETON] Error closing shared client: %s",
                redact_sensitive_text(close_err),
            )


# Contract: config-key hygiene — the exact set of config keys this provider
# reads or otherwise recognizes as legitimate. Keep in sync with every
# `self.config.get(...)` (GitHubCopilotProvider, provider.py) and
# `config.get(...)` (_build_retry_config, provider.py) call site.
# Warn-only sweep at mount time (see _warn_unknown_config_keys below) --
# NEVER raises, so a typo'd or stale key does not block mount().
_KNOWN_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        # Read directly by GitHubCopilotProvider.__init__ (provider.py).
        "github_token",
        "default_model",
        "raw",
        "enable_long_context",
        "reasoning_effort",
        "use_streaming",
        "timeout",
        "model_filters",
        # Read directly by _build_retry_config (provider.py).
        "max_retries",
        "min_retry_delay",
        "max_retry_delay",
        "retry_jitter",
        "overloaded_delay_multiplier",
        # Not read by this module at all, but a legitimate, LIVE-consumed key:
        # read straight off this same config dict by the orchestrator's own
        # provider-selection logic (loop-streaming's _select_provider).
        # Flagging it as "unknown" would tell an operator to delete a
        # setting that is actively working.
        "priority",
        # Not read by this module; reserved by amplifier-app-cli's own
        # session-config passthrough schema.
        "extra_request_params",
    }
)

# Keys this provider does NOT recognize but that must never get the generic
# did-you-mean treatment -- either because a "correction" would be nonsensical
# or because implying a typo would be dishonest.
# "debug": present in ~9 of the maintainer's own test fixture configs;
# genuinely unread anywhere in this provider (no `config.get("debug", ...)`
# call exists). Not added to `_KNOWN_CONFIG_KEYS` above (it is not a key this
# provider reads) -- instead given an honest, targeted message so test output
# (and any real caller's logs) stays clean and truthful rather than guessing.
_TARGETED_UNKNOWN_KEY_MESSAGES: dict[str, str] = {
    "debug": "not read by this provider",
}


def _warn_unknown_config_keys(config: dict[str, Any]) -> None:
    """Warn (never raise) about config keys this provider does not recognize.

    A typo'd or stale option (e.g. ``us_streaming`` instead of
    ``use_streaming``) is silently inert today -- the config author gets no
    signal their setting had no effect. This surfaces it loudly at mount
    time: one combined warning naming every offender, each with a
    nearest-valid-key suggestion (via `difflib`) when one exists, EXCEPT for
    keys in `_TARGETED_UNKNOWN_KEY_MESSAGES`, which get their own honest
    message instead of a did-you-mean guess.

    Must stay quiet on every legitimate config: `_KNOWN_CONFIG_KEYS` is the
    full set of keys this provider (and its live orchestrator/app-cli
    collaborators) recognize. No false positives are acceptable here --
    when in doubt, a key belongs in that set, not flagged.

    Args:
        config: The provider's resolved config dict, as passed to mount().
    """
    unknown = sorted(set(config) - _KNOWN_CONFIG_KEYS)
    if not unknown:
        return
    described: list[str] = []
    for key in unknown:
        targeted = _TARGETED_UNKNOWN_KEY_MESSAGES.get(key)
        if targeted is not None:
            described.append(f"{key!r} ({targeted})")
            continue
        match = difflib.get_close_matches(key, _KNOWN_CONFIG_KEYS, n=1)
        if match:
            described.append(f"{key!r} (did you mean {match[0]!r}?)")
        else:
            described.append(repr(key))
    logging.getLogger(__name__).warning(
        "[MOUNT] Unrecognized config key(s) for provider-github-copilot: %s. "
        "These have no effect -- likely a typo or a stale/removed option. "
        "See the module README for the full list of accepted config keys.",
        ", ".join(described),
    )


def _log_auth_source(logger: logging.Logger, *, from_config: bool = False) -> None:
    """Emit a single INFO line identifying the active auth source at mount time.

    A credential configured on the instance wins; otherwise resolution mirrors
    the SDK's token resolver. If no env var is present, the SDK defers to the
    logged-in user's cached OAuth (VS Code / gh CLI login), so this path is
    still valid — we just surface it.

    Never logs token values. Only names (config key, env var) or a fixed fallback label.
    """
    if from_config:
        logger.info("[MOUNT] Auth source: github_token (provider config)")
        return
    for var in AUTH_ENV_VARS:
        if _os.environ.get(var):
            logger.info("[MOUNT] Auth source: %s (env var)", var)
            return
    logger.info(
        "[MOUNT] Auth source: no auth env var set; SDK will attempt cached OAuth"
        " / logged-in user auth (checked %s)",
        ", ".join(AUTH_ENV_VARS),
    )


async def mount(
    coordinator: ModuleCoordinator,
    config: dict[str, Any] | None = None,
) -> CleanupFn | None:
    """Mount the GitHub Copilot provider.

    Contract: provider-protocol.md

    Uses a process-level singleton for CopilotClientWrapper to prevent
    O(N) memory consumption from N concurrent sub-agents.

    Pre-warming (optional):
        When `sdk.prewarm_subprocess: true` in sdk_protection.yaml, the SDK
        subprocess is spawned at mount() time rather than first request time.
        This moves ~2s latency from user-visible first-request to invisible
        mount time. Fire-and-forget — mount() doesn't wait for completion.

    Args:
        coordinator: Amplifier kernel coordinator.
        config: Optional provider configuration.

    Returns:
        Cleanup callable on success.

    Raises:
        Exception: On mount failure (framework distinguishes failure from opt-out).

    """
    import logging

    logger = logging.getLogger(__name__)

    config = config or {}

    # Warn (never raise) about config keys this provider does not recognize.
    # Guarded: a logging failure must never block mount().
    try:
        _warn_unknown_config_keys(config)
    except Exception:  # pragma: no cover  # diagnostic only — never propagate out of mount()
        pass

    # The instance's own credential stays on the instance (and its shared client);
    # the process environment is never modified.
    # Contract: sdk-boundary:Auth:MUST:4
    token = config_github_token(config)

    # Eager auth-source resolution: emit one INFO line naming the active auth
    # source at mount time. Absence of all env vars is still a valid path
    # because the SDK falls back to the logged-in user's cached OAuth
    # (copilot-sdk sets use_logged_in_user = not bool(github_token)),
    # so we surface the active source rather than bailing.
    # Guarded: a logging failure on any platform must never block mount.
    try:
        _log_auth_source(logger, from_config=token is not None)
    except Exception:  # pragma: no cover  # diagnostic only — never propagate out of mount()
        pass

    shared_client: CopilotClientWrapper | None = None
    try:
        shared_client = await _acquire_shared_client(token)
        logger.info("[MOUNT] Acquired shared client (singleton)")
    except TimeoutError as e:
        from .security_redaction import redact_sensitive_text

        logger.error("[MOUNT] Failed to acquire shared client: %s", redact_sensitive_text(e))
        raise
    except Exception as e:
        from .security_redaction import redact_sensitive_text

        logger.error("[MOUNT] Error acquiring shared client: %s", redact_sensitive_text(e))
        raise

    # Pre-warming: spawn SDK subprocess early if enabled
    # Contract: sdk-protection:Subprocess:MUST:5 — Track prewarm task for cleanup
    prewarm_task: asyncio.Task[None] | None = None
    try:
        sdk_config = load_sdk_protection_config()
        if sdk_config.sdk.prewarm_subprocess:
            logger.info("[MOUNT] Pre-warming SDK subprocess (fire-and-forget)...")

            async def _prewarm() -> None:
                try:
                    # Use public prewarm() API instead of internal method
                    await shared_client.prewarm()  # type: ignore[union-attr]
                    logger.info("[MOUNT] Pre-warming complete")
                except Exception as prewarm_err:  # pragma: no cover
                    from .security_redaction import redact_sensitive_text

                    # Pre-warm failure is not fatal — first request will retry
                    logger.warning(
                        "[MOUNT] Pre-warming failed (will retry on first request): %s",
                        redact_sensitive_text(prewarm_err),
                    )

            prewarm_task = asyncio.create_task(_prewarm())
    except Exception as config_err:  # pragma: no cover
        from .security_redaction import redact_sensitive_text

        # Config load failure during prewarm check is not fatal
        logger.warning(
            "[MOUNT] Failed to check prewarm config: %s",
            redact_sensitive_text(config_err),
        )

    # The reference and the prewarm task belong to the returned cleanup(); until
    # it is returned, every exit (including cancellation) gives them back.
    handed_over = False
    try:
        logger.info("[MOUNT] Creating GitHubCopilotProvider...")
        # One running total per mount: the kernel may mount twice per session and
        # appends contributors, but only the provider that serves calls reports data.
        # Contract: observability:Cost:MUST:2
        session_cost = SessionCost()
        provider = GitHubCopilotProvider(
            config, coordinator, client=shared_client, add_cost=session_cost.add
        )
        logger.info(f"[MOUNT] Provider created: {provider.name}")

        # The kernel sizes the first turn from get_info() before complete() runs,
        # so per-model limits load now. Bounded; any failure keeps the static
        # fallback and never fails the mount.
        # Contract: provider-protocol:mount:MUST:8
        try:
            await provider.warm_model_metadata(_MOUNT_WARM_TIMEOUT_SECONDS, at_mount=True)
        except AbortError:
            raise
        except Exception as warm_err:  # pragma: no cover  # warm_model_metadata is non-fatal
            logger.debug("[MOUNT] Model metadata not loaded: %s", type(warm_err).__name__)

        logger.info("[MOUNT] Mounting to coordinator...")
        await coordinator.mount("providers", provider, name=PROVIDER_ID)
        coordinator.register_contributor(
            "session.cost", f"provider-{PROVIDER_ID}", session_cost.contribution
        )
        logger.info("[MOUNT] Provider mounted successfully")

        released = False

        async def cleanup() -> None:
            nonlocal released
            try:
                # Contract: sdk-protection:Subprocess:MUST:5 — Cancel prewarm task
                await _cancel_prewarm_task(prewarm_task)

                # Contract: streaming-contract:ProgressiveStreaming:SHOULD:3 — cancel tasks
                await provider.cancel_emit_tasks()
            finally:
                # Release our reference to the shared client, once, even when a
                # step above fails: a repeated cleanup must not consume another
                # mount's reference. provider.close() is NOT called here because
                # the shared client lifecycle is managed by the singleton.
                if not released:
                    released = True
                    await _release_shared_client(shared_client)

        handed_over = True
        return cleanup
    except Exception as e:
        # Contract: provider-protocol:mount:MUST:2 — raise on failure so the
        # framework can distinguish "provider broke" (exception) from "provider
        # chose not to load" (return None).  Do NOT silently return None here.
        from .security_redaction import redact_sensitive_text

        logger.error(
            "[MOUNT] Failed to mount GitHubCopilotProvider: %s: %s",
            type(e).__name__,
            redact_sensitive_text(e),
        )
        # Full traceback at DEBUG level — formatted and redacted before emission.
        # Contract: behaviors:Security:MUST:2 — raw exc_info logging bypasses redaction;
        # format to string first so redact_sensitive_text() can scrub tokens.
        import logging as _logging
        import traceback as _tb

        if logger.isEnabledFor(_logging.DEBUG):
            formatted_tb = "".join(_tb.format_exception(type(e), e, e.__traceback__))
            logger.debug(
                "[MOUNT] Mount failure traceback:\n%s",
                redact_sensitive_text(formatted_tb),
            )
        raise
    finally:
        if not handed_over:
            # Cancel prewarm before releasing the client it depends on.
            # Contract: sdk-protection:Subprocess:MUST:5
            try:
                await _cancel_prewarm_task(prewarm_task)
            finally:
                await _release_shared_client(shared_client)


# Contract: provider-protocol:public_api:MUST:1
__all__ = ["mount", "GitHubCopilotProvider"]


# =============================================================================
# Deprecation Shims for v2.0.0 Migration
# =============================================================================
# Provides helpful ImportError messages when users import symbols removed in v2.0.0.
# Contract: Follows Amplifier ecosystem's "additive evolution" philosophy.
# See MIGRATION.md for complete migration guide.


def __getattr__(name: str) -> NoReturn:
    """Raise ImportError with helpful migration message for removed v1.x symbols.

    This enables users upgrading from v1.x to get clear guidance on replacements
    instead of a generic "cannot import name" error.

    Example:
        >>> from amplifier_module_provider_github_copilot import CopilotSdkProvider
        ImportError: CopilotSdkProvider was removed in v2.0.0. Use GitHubCopilotProvider instead.
    """
    from ._deprecated import REMOVED_SYMBOLS

    if name in REMOVED_SYMBOLS:
        raise ImportError(REMOVED_SYMBOLS[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
