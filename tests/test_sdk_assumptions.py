"""Tier 6: SDK Assumption Tests - verify SDK types and shapes without API calls.

These tests import the real SDK, instantiate objects, and verify our structural
assumptions. They require the SDK to be installed but do NOT make API calls.

Contract references:
- contracts/sdk-boundary.md
- contracts/deny-destroy.md

Run: pytest -m sdk_assumption -v
"""

from __future__ import annotations

import importlib
import inspect
import typing
from pathlib import Path
from typing import Any, cast

import pytest

from tests._sdk_version_gate import require_sdk


@pytest.mark.sdk_assumption
class TestSDKImportAssumptions:
    """Verify SDK module structure matches our assumptions.

    AC-1: SDK Import Assumptions
    """

    def test_copilot_client_class_exists(self, sdk_module: Any) -> None:
        """We assume copilot.CopilotClient exists and is importable.

        # Contract: sdk-boundary:Lifecycle:MUST:1
        """
        assert isinstance(sdk_module.CopilotClient, type)

    def test_client_has_create_session(self, sdk_module: Any) -> None:
        """We assume CopilotClient has create_session method.

        # Contract: sdk-boundary:Session:MUST:1
        """
        assert inspect.iscoroutinefunction(sdk_module.CopilotClient.create_session)

    def test_create_session_accepts_provider_kwargs(self, sdk_module: Any) -> None:
        """Pin the kwargs the provider forwards to ``CopilotClient.create_session``.

        The provider's ``CopilotClientWrapper.session()`` builds a ``session_config``
        dict (sdk_adapter/client.py) and unpacks it via
        ``await client.create_session(**session_config)``. The receiving
        signature is broad (the SDK accepts ~30 keyword args), so a typo or an
        upstream rename on the provider side is only caught by the live SDK at
        runtime.

        This test pins the live SDK's parameter set against the kwargs the
        provider actually forwards, so an upstream rename (e.g.
        ``infinite_sessions`` → ``continuous_sessions``) fails LOUDLY here
        instead of escaping to live-smoke or production.

        # Contract: sdk-boundary:Session:MUST:1
        # Contract: deny-destroy:DenyHook:MUST:1 (hooks kwarg)
        # Contract: sdk-boundary:MinimalMode:MUST:1-6 (minimal-mode kwargs)
        """
        # Authoritative: every keyword the provider forwards must remain a real
        # parameter of CopilotClient.create_session in the installed SDK, and
        # every key inside a grouped option must remain a field of that group's
        # TypedDict.
        # Sources:
        #   - sdk_adapter/client.py session() body
        #   - sdk_adapter/client.py _minimal_mode_session_config()
        provider_forwarded_kwargs: dict[str, frozenset[str]] = {
            "model": frozenset(),
            "system_message": frozenset(),
            "enable_config_discovery": frozenset(),
            "tools": frozenset({"definitions", "available_tools"}),
            "events": frozenset({"streaming"}),
            "permissions": frozenset({"on_request"}),
            "hooks": frozenset({"handlers", "enable_repository_hooks"}),
            "inference": frozenset({"capabilities", "reasoning_effort", "context_tier"}),
            "mcp": frozenset({"servers", "oauth_token_storage"}),
            "skills": frozenset({"directories", "enabled"}),
            "agents": frozenset({"definitions", "local_discovery_only"}),
            "interaction": frozenset({"commands"}),
            "state": frozenset(
                {
                    "infinite_sessions",
                    "enable_cross_session_store",
                    "skip_embedding_retrieval",
                    "embedding_cache_storage",
                    "memory",
                }
            ),
            "git": frozenset({"enable_host_git_operations"}),
            "instructions": frozenset({"on_demand_discovery", "skip_custom_instructions"}),
            "github": frozenset({"telemetry_enabled"}),
            "experiments": frozenset({"enable_experimental_mode"}),
        }

        sig = inspect.signature(sdk_module.CopilotClient.create_session)
        sdk_param_names: set[str] = set(sig.parameters.keys())
        accepts_var_keyword: bool = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

        missing = sorted(set(provider_forwarded_kwargs) - sdk_param_names)
        # If the SDK exposes **kwargs, an unknown name is technically still
        # accepted at the signature level, but that defeats the purpose of the
        # pin: we want a rename to FAIL here, not be silently swallowed. So
        # require every forwarded keyword to be a NAMED parameter on the SDK.
        assert not missing, (
            "microsoft-copilot-sdk drift: CopilotClient.create_session no longer "
            "declares the following keyword(s) the provider forwards: "
            f"{missing}. Either the SDK renamed/removed them (update "
            "sdk_adapter/client.py to match) "
            "or the provider added a keyword that was never on the SDK "
            "(remove it from session_config). "
            f"(SDK accepts **kwargs: {accepts_var_keyword})"
        )

        hints = typing.get_type_hints(sdk_module.CopilotClient.create_session)
        missing_fields: list[str] = []
        for group, fields in provider_forwarded_kwargs.items():
            if not fields:
                continue
            (option_cls,) = (a for a in typing.get_args(hints[group]) if a is not type(None))
            declared = typing.get_type_hints(option_cls).keys()
            missing_fields.extend(f"{group}.{name}" for name in sorted(fields - declared))
        assert not missing_fields, (
            f"create_session option groups no longer declare: {missing_fields}. "
            "Update the provider's grouped session_config to match the SDK."
        )

    def test_client_has_start_stop(self, sdk_module: Any) -> None:
        """We assume CopilotClient has start() and stop() lifecycle methods.

        # Contract: sdk-boundary:Lifecycle:MUST:1
        """
        assert inspect.iscoroutinefunction(sdk_module.CopilotClient.start)
        assert inspect.iscoroutinefunction(sdk_module.CopilotClient.stop)

    def test_permission_decision_reject_importable(self) -> None:
        """The b10 rejection variant is constructed without a kind argument.

        Contract: sdk-boundary:SDKSurface:MUST:1b
        """
        require_sdk()
        rpc_mod = cast(Any, importlib.import_module("copilot.rpc"))

        rejection = rpc_mod.PermissionDecisionReject()

        assert rejection.kind == "reject"

    def test_constructor_is_keyword_only(self) -> None:
        """The b10 client constructor rejects positional config objects.

        Contract: sdk-boundary:SDKSurface:MUST:8
        """
        copilot = cast(
            Any,
            require_sdk(),
        )

        with pytest.raises(TypeError):
            copilot.CopilotClient("/positional/path")

    def test_constructor_accepts_documented_kwargs(self, tmp_path: Path) -> None:
        """The 2.x client constructor accepts the documented runtime kwargs.

        Contract: sdk-boundary:SDKSurface:MUST:8
        Contract: sdk-boundary:Auth:MUST:1
        """
        copilot = cast(
            Any,
            require_sdk(),
        )
        client_cls = cast(Any, copilot.CopilotClient)

        client = client_cls(
            mode="coding-agent",
            runtime=copilot.RuntimeConnection.for_spawned_stdio(
                env={"X": "1"}, base_directory=str(tmp_path)
            ),
            observability={"log_level": "info"},
            github={"token": "t"},
        )

        assert isinstance(client, client_cls)

    def test_model_info_capabilities_is_required(self, sdk_module: Any) -> None:
        """ModelInfo.capabilities must be a required field with no default.

        The SDK declares ``capabilities: ModelCapabilities`` (no default).
        If a future SDK adds a default of ``None``, code that reads
        ``model.capabilities.limits`` would start NoneType-erroring on
        defaulted instances.

        # Contract: sdk-boundary:SDKSurface:MUST:3
        """
        import dataclasses

        from copilot.rpc import Model  # type: ignore[import-untyped]

        fields_by_name = {f.name: f for f in dataclasses.fields(Model)}  # pyright: ignore[reportArgumentType]
        capabilities = fields_by_name["capabilities"]
        assert capabilities.default is dataclasses.MISSING
        assert capabilities.default_factory is dataclasses.MISSING

    def test_typed_model_retains_advertised_output_limit(self, sdk_module: Any) -> None:
        """The public typed SDK model preserves a limit its convenience API drops."""
        from copilot.rpc import Model  # type: ignore[import-untyped]

        from amplifier_module_provider_github_copilot.models import sdk_model_to_copilot_model

        model = Model.from_dict(
            {
                "id": "claude-opus-5.5",
                "name": "Claude Opus 5.5",
                "capabilities": {
                    "limits": {
                        "max_context_window_tokens": 1_000_000,
                        "max_prompt_tokens": 1_000_000,
                        "max_output_tokens": 128_000,
                    },
                    "supports": {},
                },
            }
        )
        assert model.capabilities.limits is not None
        assert model.capabilities.limits.max_output_tokens == 128_000
        assert sdk_model_to_copilot_model(model).max_output_tokens == 128_000


@pytest.mark.sdk_assumption
class TestModelBillingServerShapeTolerance:
    """Pin that ``ModelBilling.from_dict`` tolerates the live GitHub server
    shape — a ``billing`` payload that has ``restricted_to`` and
    ``token_prices`` but NO ``multiplier``.

    GitHub no longer emits ``multiplier`` in the upstream ``billing``
    payload. SDK v0.3.0 hard-required it and raised
    ``ValueError("Missing required field 'multiplier' in ModelBilling")``,
    which aborted the entire ``list_models()`` batch and broke
    ``amplifier init`` / ``amplifier provider models`` for fresh
    installs. SDK v1.0.0b4 made the field nullable and the parser
    tolerant.

    This test pins the tolerance at the SDK boundary so any future SDK
    that re-tightens the parser fails loudly here BEFORE shipping to
    users.

    Contract: sdk-boundary:SDKSurface:MUST:3
    """

    def test_model_billing_tolerates_server_shape_without_multiplier(self, sdk_module: Any) -> None:
        """The exact GitHub server-shape payload MUST parse without raising.

        Reproduces the live GitHub server-shape payload that aborted SDK
        v0.3.0's parser: a ``billing`` block with ``tokenPrices`` but no
        ``multiplier``. v1.0.0b4+ returns a
        ``ModelBilling`` with ``multiplier`` absent or ``None``.

        Contract: sdk-boundary:SDKSurface:MUST:7 — ModelBilling.from_dict
        tolerates the live server shape (tokenPrices, no
        multiplier) without raising; multiplier stays optional.
        """
        from copilot.rpc import ModelBilling  # type: ignore[import-untyped]

        # Exact shape captured from live `models.list` JSON-RPC response.
        live_server_shape = {
            "tokenPrices": {
                "batchSize": 1_000_000,
                "cacheReadPrice": 30_000_000_000,
                "inputPrice": 300_000_000_000,
                "outputPrice": 1_500_000_000_000,
            },
        }

        # MUST NOT raise — the whole point of the v1.0.0b4 fix.
        billing = ModelBilling.from_dict(live_server_shape)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue]
        assert getattr(billing.token_prices, "input_price", None) == 300_000_000_000

        # Multiplier MUST be absent / None (not invented as 0.0 or 1.0).
        multiplier = getattr(billing, "multiplier", None)  # pyright: ignore[reportUnknownArgumentType]
        assert multiplier is None, (
            f"ModelBilling.multiplier={multiplier!r} expected None "
            "when the server payload omits 'multiplier'. SDK must not "
            "invent a default — that would silently mis-bill consumers."
        )

    def test_model_info_from_dict_survives_billing_without_multiplier(
        self, sdk_module: Any
    ) -> None:
        """End-to-end: a full ``ModelInfo`` payload with the new billing
        shape must parse — proving ``list_models()`` will not abort on
        the first billing-having model in the batch.
        """
        from copilot.rpc import Model  # type: ignore[import-untyped]

        live_model_payload = {
            "id": "claude-sonnet-4.6",
            "name": "Claude Sonnet 4.6",
            "capabilities": {
                "family": "claude",
                "type": "chat",
                "tokenizer": "claude",
                "limits": {
                    "max_context_window_tokens": 200_000,
                    "max_output_tokens": 16_384,
                    "max_prompt_tokens": 200_000,
                },
                "supports": {
                    "streaming": True,
                    "tool_calls": True,
                    "parallel_tool_calls": True,
                },
            },
            "billing": {
                "tokenPrices": {
                    "batchSize": 1_000_000,
                    "cacheReadPrice": 30_000_000_000,
                    "inputPrice": 300_000_000_000,
                    "outputPrice": 1_500_000_000_000,
                },
            },
        }

        # MUST NOT raise — this is the exact path list_models() walks.
        model = Model.from_dict(live_model_payload)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue]
        model_id: str = getattr(model, "id", "")  # pyright: ignore[reportUnknownArgumentType]
        billing = getattr(model, "billing", None)  # pyright: ignore[reportUnknownArgumentType]
        from copilot.rpc import ModelBilling  # type: ignore[import-untyped]

        assert model_id == "claude-sonnet-4.6"
        # isinstance check IS the existence check (None is not a ModelBilling),
        # while also pinning the exact SDK type returned by from_dict — fails
        # loud if a future SDK swaps the return type.
        assert isinstance(billing, ModelBilling), (
            f"Expected ModelBilling instance; got {type(billing).__name__}: {billing!r}"
        )
        assert getattr(billing, "multiplier", None) is None  # pyright: ignore[reportUnknownArgumentType]


@pytest.mark.sdk_assumption
class TestPermissionRequestResultV030Schema:
    """SDK v0.3.0 introduced a breaking change to PermissionRequestResult.

    Previously (v0.2.x) the result carried multiple fields (kind, rules, feedback,
    message, path) and used kind values 'denied-by-rules' / 'approved'. The v0.3.0
    release reduced the result to kind-only, removed rules/feedback/message/path,
    and renamed the kind values to 'reject' / 'approve-once'.

    These tests pin the v0.3.0 schema we ship against, so any future SDK version
    that mutates this surface (additional fields, renamed kinds, removed kinds)
    fails LOUDLY before reaching production.

    Contract: sdk-boundary:SDKSurface:MUST:1
    """

    def test_kind_literal_contains_exactly_v030_values(self, sdk_module: Any) -> None:
        """PermissionDecisionReject.kind ClassVar MUST equal 'reject' (deny-destroy pin).

        SDK v1.0.0b10 (since b9) removes PermissionRequestResultKind; the discriminator is now
        a ClassVar on each concrete Union member of PermissionRequestResult.
        Pins the kind value the provider's deny-destroy path depends on.

        Contract: sdk-boundary:SDKSurface:MUST:1
        """
        from typing import get_args

        from copilot.rpc import PermissionDecisionReject  # type: ignore[import-untyped]
        from copilot.session import PermissionRequestResult  # type: ignore[import-untyped]

        members = get_args(PermissionRequestResult)
        member_names = {cls.__name__ for cls in members}
        assert "PermissionDecisionReject" in member_names, (
            f"PermissionDecisionReject missing from PermissionRequestResult Union. "
            f"Got: {sorted(member_names)}"
        )
        assert PermissionDecisionReject.kind == "reject", (
            f"PermissionDecisionReject.kind is {PermissionDecisionReject.kind!r}, "
            "expected 'reject'. The deny-destroy flow depends on this discriminator."
        )

    def test_factory_produces_sdk_accepted_reject_result(self, sdk_module: Any) -> None:
        """make_permission_denied() MUST construct a real SDK object with kind='reject'.

        End-to-end check: the factory's output is assignable to a real SDK
        PermissionRequestResult and carries the 'reject' kind. Also verifies
        feedback is None (silent-reject UX — no user-visible message on the wire).

        SKIP_SDK_CHECK is cleared and _imports is reloaded so the factory exercises
        the real SDK code path (conftest.py sets SKIP_SDK_CHECK=1 by default to keep
        the rest of the suite SDK-binary-free).

        Contract: sdk-boundary:SDKSurface:MUST:1
        Contract: deny-destroy:PermissionRequest:MUST:2
        """
        import dataclasses
        import importlib
        import os

        from copilot.session import PermissionRequestResult  # type: ignore[import-untyped]

        from amplifier_module_provider_github_copilot.sdk_adapter import _imports

        # Force the real SDK code path even though conftest set SKIP_SDK_CHECK=1
        original = os.environ.pop("SKIP_SDK_CHECK", None)
        try:
            importlib.reload(_imports)
            result = _imports.make_permission_denied()
        finally:
            if original is not None:
                os.environ["SKIP_SDK_CHECK"] = original
            importlib.reload(_imports)

        # Real SDK type, not the dict fallback (which is test-mode only)
        assert isinstance(result, PermissionRequestResult), (
            f"Factory returned {type(result).__name__}, expected PermissionRequestResult. "
            "Dict fallback should only occur in test mode (SKIP_SDK_CHECK=1)."
        )
        # Exact b10 kind for deny-destroy path
        assert result.kind == "reject", (
            f"Factory returned kind={result.kind!r}, expected 'reject'. "
            "v0.2.x used 'denied-by-rules' — never reintroduce."
        )
        # b10 silent-reject: feedback must be None (no user-visible message on the wire)
        assert result.feedback is None, (  # pyright: ignore[reportAttributeAccessIssue]
            f"Factory returned feedback={result.feedback!r}, expected None. "  # pyright: ignore[reportAttributeAccessIssue]
            "Silent-reject UX requires no feedback payload."
        )
        # b10: PermissionDecisionReject is a @dataclass; 'kind' is ClassVar (not a field),
        # 'feedback' is the only instance field.
        from copilot.rpc import (  # type: ignore[import-untyped]
            PermissionDecisionReject as _RejCls,
        )

        reject_cls: Any = _RejCls
        actual_fields = tuple(f.name for f in dataclasses.fields(reject_cls))
        assert actual_fields == ("feedback",), (
            f"PermissionDecisionReject dataclass fields={actual_fields!r}, "
            "expected exactly ('feedback',). "
            "'kind' is a ClassVar in b10 — SDK regressed if this changes."
        )

    def test_permission_decision_reject_to_dict_wire_shape(self, sdk_module: Any) -> None:
        """PermissionDecisionReject().to_dict() MUST emit {"kind": "reject"} — no feedback key.

        The dict-fallback in _imports.make_permission_denied (when SDK is absent)
        constructs exactly this payload; without this assertion an SDK minor-version
        bump that changes to_dict() to include ``"feedback": None`` (or omits
        ``kind``) would silently desynchronise the dict-fallback from the real
        SDK wire shape, regressing deny-destroy without a failing test.

        Contract: sdk-boundary:SDKSurface:MUST:1
        Contract: deny-destroy:PermissionRequest:MUST:2
        """
        from copilot.rpc import (  # type: ignore[import-untyped]
            PermissionDecisionReject,
        )

        result = PermissionDecisionReject().to_dict()

        assert result == {"kind": "reject"}, (
            f"PermissionDecisionReject().to_dict() returned {result!r}, "
            "expected exactly {'kind': 'reject'}. Silent-reject wire shape "
            "MUST omit feedback when None — the dict-fallback in "
            "_imports.make_permission_denied depends on this."
        )

    def test_permission_request_result_is_alias_not_constructor(self) -> None:
        """The b10 permission-request result alias cannot be constructed directly.

        Contract: sdk-boundary:SDKSurface:MUST:1a
        """
        require_sdk()
        session_mod = cast(Any, importlib.import_module("copilot.session"))

        with pytest.raises(TypeError):
            session_mod.PermissionRequestResult()


@pytest.mark.sdk_assumption
class TestReasoningEffortPin:
    """Pin ``CopilotClient.create_session(reasoning_effort=...)`` against the
    SDK ``ReasoningEffort`` type so SDK changes fail loudly here instead of
    silently weakening the provider's type contract.

    Contract: sdk-boundary:Session:MUST:1

    Mutation check: remove the ``reasoning_effort`` parameter from the SDK
    ``create_session`` signature and the annotation test goes red.
    """

    def test_create_session_reasoning_effort_annotation_is_literal(self, sdk_module: Any) -> None:
        """``create_session(inference={"reasoning_effort": ...})`` MUST be typed
        as ``ReasoningEffort | None`` so the provider's pre-validated value
        is type-compatible at the SDK boundary. If the SDK renames or removes
        the field, our Layer-1 vs Layer-2 split needs to be re-evaluated.
        """
        import inspect
        from types import UnionType
        from typing import Union, get_args, get_origin, get_type_hints

        sig = inspect.signature(sdk_module.CopilotClient.create_session)
        assert "inference" in sig.parameters, (
            "create_session lost the grouped 'inference' option. "
            f"Provider forwarding chain is broken. Available params: "
            f"{sorted(sig.parameters.keys())!r}"
        )
        (options_cls,) = (
            a
            for a in get_args(get_type_hints(sdk_module.CopilotClient.create_session)["inference"])
            if a is not type(None)
        )
        # Direct subscript — KeyError fails loud if the field is renamed or removed.
        ann = get_type_hints(options_cls)["reasoning_effort"]

        origin = get_origin(ann)
        assert origin in (Union, UnionType), (
            f"inference.reasoning_effort annotation is {ann!r}; expected ReasoningEffort | None."
        )
        members = set(get_args(ann)) - {type(None)}
        assert len(members) == 1, (
            f"inference.reasoning_effort union has unexpected members: "
            f"{members!r}; expected exactly ReasoningEffort | None."
        )
        (literal_type,) = members
        from copilot.client import ReasoningEffort  # type: ignore[import-untyped]

        assert literal_type is ReasoningEffort, (
            f"inference.reasoning_effort is {literal_type!r}; "
            f"expected copilot.client.ReasoningEffort. Provider Layer-1 "
            f"allowlist may need to follow the SDK's chosen Literal."
        )

    def test_reasoning_effort_levels_are_token_safe(self, sdk_module: Any) -> None:
        """Every REASONING_EFFORT_LEVELS member MUST be a bare lowercase token
        (``^[a-z]+$``). models.py joins these with '/' to build the
        ``reasoning=a/b/c`` capability string; a value containing '/' or
        whitespace would make that token ambiguous to parse.

        Contract: sdk-boundary:ModelDiscovery:MUST:3
        """
        import re

        from amplifier_module_provider_github_copilot.request_adapter import (
            REASONING_EFFORT_LEVELS,
        )

        bad = [v for v in REASONING_EFFORT_LEVELS if not re.fullmatch(r"[a-z]+", v)]
        assert not bad, (
            f"REASONING_EFFORT_LEVELS members must match ^[a-z]+$ so the "
            f"'/'-joined reasoning= token is unambiguous; offenders: {bad!r}"
        )

    def test_reasoning_effort_type_is_open_string(self, sdk_module: Any) -> None:
        """SDK ``ReasoningEffort`` MUST be a plain ``str`` alias (SDK v1.0.35).

        Since v1.0.35 the SDK no longer enumerates effort levels, so the
        provider allowlist (``REASONING_EFFORT_LEVELS``) is the only static
        shape gate and the server rejection (Layer-2) is the only per-model
        gate. The test goes red if the SDK reintroduces a Literal, signalling
        that the allowlist must be reconciled with the new member set.

        Contract: sdk-boundary:SDKSurface:MUST:3 (pin SDK type surface)
        """
        from copilot.client import ReasoningEffort  # type: ignore[import-untyped]

        assert ReasoningEffort is str, (
            f"ReasoningEffort is no longer a plain str; got {ReasoningEffort!r}. "
            f"Reconcile REASONING_EFFORT_LEVELS in request_adapter.py with the "
            f"new SDK type and sync contracts/provider-protocol.md MUST:11."
        )


@pytest.mark.sdk_assumption
class TestOverrideDataclassShapes:
    """Pin the override dataclass fields the provider constructs.

    The provider sets ``max_tokens`` via
    ``ModelCapabilitiesOverride(limits=ModelCapabilitiesOverrideLimits(max_output_tokens=N))``.

    Contract: sdk-boundary:SDKSurface:MUST:3
    """

    def test_capabilities_override_carries_output_limit(self, sdk_module: Any) -> None:
        import dataclasses

        override_fields = {f.name for f in dataclasses.fields(sdk_module.ModelCapabilitiesOverride)}
        limits_fields = {
            f.name for f in dataclasses.fields(sdk_module.ModelCapabilitiesOverrideLimits)
        }
        assert "limits" in override_fields, (
            f"ModelCapabilitiesOverride lost 'limits': {sorted(override_fields)}"
        )
        assert "max_output_tokens" in limits_fields, (
            f"ModelCapabilitiesOverrideLimits lost 'max_output_tokens': {sorted(limits_fields)}"
        )


@pytest.mark.sdk_assumption
class TestCopilotSessionSendSignaturePin:
    """``CopilotSession.send`` MUST accept exactly one positional argument
    (``prompt``) and nine keyword-only arguments (``attachments``,
    ``source``, ``mode``, ``agent_mode``, ``request_headers``,
    ``display_prompt``, ``client_turn_id``, ``response_schema``,
    ``max_tool_turns``). The provider's
    ``CopilotClientWrapper`` calls ``session.send(prompt, attachments=...)``;
    the in-tree mock at ``tests/fixtures/sdk_mocks.py`` mirrors the full
    surface so unit tests don't drift from production behaviour. If the SDK
    adds, removes, or renames a kwarg, the mock will silently absorb it
    (because the provider's call site uses named kwargs) and tests would
    stay green against a divergent contract.

    This is an SDK-import-boundary pin, not a behavioural assertion: it
    inspects the live ``CopilotSession.send`` signature and asserts the
    exact parameter set.

    Contract: sdk-boundary:SDKSurface:MUST:6
    Contract: sdk-boundary:Send:MUST:1

    Mutation check: rename ``mode`` → ``execution_mode`` on the SDK side
    and this test goes red because the parameter set no longer matches.
    """

    def test_send_signature_matches_v030_surface(self) -> None:
        from copilot.session import CopilotSession  # type: ignore[import-untyped]

        sig = inspect.signature(CopilotSession.send)
        # Drop ``self`` from the bound view.
        params = [p for name, p in sig.parameters.items() if name != "self"]

        positional_or_keyword = [
            p for p in params if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        ]
        keyword_only = [p for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY]
        var_positional = [p for p in params if p.kind == inspect.Parameter.VAR_POSITIONAL]
        var_keyword = [p for p in params if p.kind == inspect.Parameter.VAR_KEYWORD]

        positional_names = tuple(p.name for p in positional_or_keyword)
        assert positional_names == ("prompt",), (
            f"CopilotSession.send positional parameters drifted: {positional_names!r}; "
            f"expected ('prompt',). The provider call sites in "
            f"sdk_adapter/client.py and the mock in tests/fixtures/sdk_mocks.py "
            f"both rely on this shape."
        )

        keyword_names = frozenset(p.name for p in keyword_only)
        expected = frozenset(
            {
                "agent_mode",
                "attachments",
                "client_turn_id",
                "display_prompt",
                "max_tool_turns",
                "mode",
                "request_headers",
                "response_schema",
                "source",
            }
        )
        assert keyword_names == expected, (
            f"CopilotSession.send keyword-only parameters drifted.\n"
            f"  Expected: {sorted(expected)}\n"
            f"  Observed: {sorted(keyword_names)}\n"
            f"  Added:    {sorted(keyword_names - expected)}\n"
            f"  Removed:  {sorted(expected - keyword_names)}\n"
            f"Update tests/fixtures/sdk_mocks.py mock send() and the provider "
            f"call sites in sdk_adapter/client.py together."
        )

        # No *args or **kwargs are permitted on this method — that escape
        # hatch would silently absorb future SDK kwargs and defeat the pin.
        assert not var_positional, (
            f"CopilotSession.send grew a *args parameter: {var_positional!r}. "
            f"This breaks the named-kwarg pin and would hide drift."
        )
        assert not var_keyword, (
            f"CopilotSession.send grew a **kwargs parameter: {var_keyword!r}. "
            f"This breaks the named-kwarg pin and would hide drift."
        )


@pytest.mark.sdk_assumption
class TestSDKToolWrapperCoversSDKToolSurface:
    """``SDKToolWrapper`` MUST structurally cover the real SDK tool object.

    The provider does NOT subclass the SDK's ``copilot.tools.Tool``; it
    duck-types a frozen ``SDKToolWrapper`` and hands instances to
    ``create_session(tools=...)``. The SDK then reads attributes off each
    object when building the tool wire-definitions (``copilot/client.py``)
    and when registering handlers (``copilot/session.py``). If the SDK's
    ``Tool`` dataclass grows a field that those code paths read, a wrapper
    that lacks it raises ``AttributeError`` at runtime on every
    tool-forwarding turn — exactly the v1.0.2 ``tool.defer`` regression, missed
    by the mocked unit and tool-less live smoke suites and surfaced only by an
    E2E that exercises the real tool-definition build path.

    This guard makes the REAL SDK ``Tool`` dataclass the source of truth: the
    field read-set is derived from the live SDK, not hand-written in the test
    body, so a FUTURE SDK tool-field addition fails RED here (before E2E),
    forcing a conscious decision to forward it (add the field to the wrapper)
    or to record a reasoned not-forwarded deferral.

    Contract: sdk-boundary:ToolForwarding:MUST:2
    """

    def test_wrapper_covers_sdk_tool_read_surface(self, sdk_module: Any) -> None:
        import dataclasses

        from amplifier_module_provider_github_copilot.sdk_adapter.types import (
            SDKToolWrapper,
        )

        sdk_tool = sdk_module.tools.Tool
        assert dataclasses.is_dataclass(sdk_tool), (
            "copilot.tools.Tool is no longer a dataclass; this guard introspects "
            "its fields to mirror the SDK's tool read surface. Re-derive the "
            "wrapper coverage check against the new Tool definition."
        )

        sdk_fields = {f.name for f in dataclasses.fields(sdk_tool)}
        wrapper_fields = {f.name for f in dataclasses.fields(SDKToolWrapper)}

        # Explicit, reasoned deferrals: SDK ``Tool`` fields the provider has
        # consciously chosen NOT to mirror on the wrapper. Empty today — the
        # wrapper covers the SDK's entire field surface. Each future entry, if
        # added, MUST cite why the provider's tool-forwarding path never reads
        # that attribute (mirrors the deferral allowlist pattern in
        # test_sdk_boundary_contract.test_no_unpinned_sdk_mode_gated_capability).
        deferred: dict[str, str] = {}

        # Stale-allowlist hygiene: a deferral for a field the SDK has since
        # removed must not rot silently.
        assert set(deferred) <= sdk_fields, (
            f"Stale tool-field deferral allowlist entries no longer on the SDK "
            f"copilot.tools.Tool: {sorted(set(deferred) - sdk_fields)}. Remove "
            f"them from `deferred`."
        )

        missing = sdk_fields - wrapper_fields - set(deferred)
        assert not missing, (
            f"SDKToolWrapper is missing SDK tool field(s): {sorted(missing)}.\n"
            f"  SDK copilot.tools.Tool fields: {sorted(sdk_fields)}\n"
            f"  SDKToolWrapper fields:         {sorted(wrapper_fields)}\n"
            f"The SDK reads these attributes off each tool object when building "
            f"tool definitions (copilot/client.py) and registering handlers "
            f"(copilot/session.py). A wrapper missing any of them raises "
            f"AttributeError on every tool-forwarding turn (this is exactly how "
            f"the v1.0.2 `defer` field broke the provider). Either add the field "
            f"to SDKToolWrapper in sdk_adapter/types.py (default = SDK-parity "
            f"value, i.e. the one that reproduces pre-upgrade wire behavior) and "
            f"update contracts/sdk-boundary.md ToolForwarding, OR add an explicit "
            f"reasoned entry to `deferred` explaining why the forwarding path "
            f"never reads it."
        )

        # Belt-and-suspenders: the SDK could expose a read attribute via a
        # ``property`` rather than a dataclass field, which ``fields()`` would
        # not see. Assert a constructed wrapper instance actually answers every
        # SDK field name via attribute access (the real failure mode is an
        # AttributeError on getattr, not a missing dataclass field).
        instance = SDKToolWrapper(name="probe", description="probe")
        for field_name in sdk_fields - set(deferred):
            assert hasattr(instance, field_name), (
                f"SDKToolWrapper instance has no attribute {field_name!r} that "
                f"the SDK reads off tool objects; getattr would raise "
                f"AttributeError on a tool-forwarding turn."
            )
