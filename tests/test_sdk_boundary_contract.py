"""Boundary contract tests for SDK session configuration.

These tests verify the exact configuration dict that CopilotClientWrapper.session()
sends to client.create_session(). They use ConfigCapturingMock instead of MagicMock
to ensure we test what is SENT, not just that something was called.

Contract: contracts/sdk-boundary.md
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from amplifier_module_provider_github_copilot.sdk_adapter.client import (
    CopilotClientWrapper,
)
from tests.fixtures.config_capture import ConfigCapturingMock


class TestSessionConfigContract:
    """Verify the session_config dict sent to SDK matches our contract."""

    @pytest.mark.asyncio
    async def test_available_tools_empty_when_no_tools_provided(self) -> None:
        """available_tools MUST be set to [] when no Amplifier tools are provided.

        This prevents SDK built-in tools (list_agents, bash, edit, etc.) from
        appearing to the model. Setting available_tools=[] blocks all tools,
        which is correct when no Amplifier tools exist.

        Contract: deny-destroy:ToolSuppression:MUST:1 — MUST NOT omit available_tools
        Contract: sdk-boundary:ToolForwarding:MUST:3 — available_tools always set
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        async with wrapper.session(model="gpt-4o"):
            pass

        config = mock_client.last_config
        # Contract v1.2: available_tools MUST be set (not omitted)
        # When no tools provided, available_tools=[] prevents SDK built-ins from appearing
        assert "available_tools" in config["tools"], "available_tools MUST be set"
        assert config["tools"]["available_tools"] == [], (
            "available_tools MUST be [] when no tools"
        )

    @pytest.mark.asyncio
    async def test_available_tools_allowlist_when_tools_provided(self) -> None:
        """available_tools MUST be set to Amplifier tool names when tools are provided.

        This creates an allowlist - only the provided tools are visible to the model.
        SDK built-ins are blocked because they're not in the allowlist.

        Contract: deny-destroy:Allowlist:MUST:1 — available_tools = tool names
        Contract: deny-destroy:Allowlist:MUST:2 — allowlist blocks SDK built-ins
        Contract: sdk-boundary:ToolForwarding:MUST:1 — tools forwarded to session
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        # Provide some tools as dicts (simulating Amplifier's ToolSpec objects)
        empty_params: dict[str, Any] = {}
        tools: list[dict[str, Any]] = [
            {"name": "search", "description": "Search the web", "parameters": empty_params},
            {"name": "write_file", "description": "Write a file", "parameters": empty_params},
        ]

        async with wrapper.session(model="gpt-4o", tools=tools):
            pass

        config = mock_client.last_config
        # available_tools should be set to the allowlist of tool names
        assert "available_tools" in config["tools"], "available_tools MUST be set"
        assert config["tools"]["available_tools"] == ["search", "write_file"], (
            "available_tools must be the list of tool names"
        )

    @pytest.mark.asyncio
    async def test_system_message_uses_replace_mode(self) -> None:
        """System message MUST use replace mode.

        SDK ref: copilot/types.py SystemMessageConfig
        SDK ref: copilot/client.py line 522-524 (system_message handling)
        """
        # Contract: sdk-boundary:Config:MUST:2
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        async with wrapper.session(
            model="gpt-4o", system_message="You are the Amplifier assistant."
        ):
            pass

        config = mock_client.last_config
        assert config["system_message"]["mode"] == "replace"
        assert config["system_message"]["content"] == "You are the Amplifier assistant."

    @pytest.mark.asyncio
    async def test_system_message_replaced_with_empty_when_not_provided(self) -> None:
        """No caller system message still sends replace mode, so the SDK persona never leaks."""
        # Contract: sdk-boundary:Config:MUST:2
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        async with wrapper.session(model="gpt-4o"):
            pass

        config = mock_client.last_config
        assert config["system_message"] == {"mode": "replace", "content": ""}

    @pytest.mark.asyncio
    async def test_permission_handler_always_set(self) -> None:
        """Permission handler MUST be set on every session.

        Contract: deny-destroy:DenyHook:MUST:1
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        async with wrapper.session(model="gpt-4o"):
            pass

        config = mock_client.last_config
        assert callable(config["permissions"]["on_request"])

    @pytest.mark.asyncio
    async def test_streaming_always_enabled(self) -> None:
        """Streaming MUST be enabled for event-based tool capture."""
        # Contract: sdk-boundary:Config:MUST:4
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        async with wrapper.session(model="gpt-4o"):
            pass

        config = mock_client.last_config
        assert config["events"]["streaming"] is True

    @pytest.mark.asyncio
    async def test_model_passed_through(self) -> None:
        """Model parameter forwarded to SDK session config."""
        # Contract: sdk-boundary:Session:MUST:1
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        async with wrapper.session(model="claude-sonnet-4"):
            pass

        config = mock_client.last_config
        assert config["model"] == "claude-sonnet-4"

    @pytest.mark.asyncio
    async def test_deny_hook_registered_on_session(self) -> None:
        """Deny hook MUST be passed via session config 'hooks' key.

        Contract: deny-destroy:DenyHook:MUST:1
        Contract: sdk-boundary:Config:MUST:5
        Hooks are passed via session config, not method calls.
        """
        mock_client = ConfigCapturingMock()

        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        async with wrapper.session(model="gpt-4o"):
            pass

        # Verify deny hook was passed via session config
        config = mock_client.last_config
        assert "hooks" in config, "session config must include 'hooks' key"
        assert "on_pre_tool_use" in config["hooks"]["handlers"], (
            "hooks must include 'on_pre_tool_use'"
        )


class TestToolForwardingContract:
    """Verify tools from ChatRequest are forwarded to SDK session.

    Contract: sdk-boundary.md § Tool Forwarding Contract
    """

    @pytest.mark.asyncio
    async def test_tools_forwarded_to_session_config(self) -> None:
        """Tools MUST be forwarded to session_config["tools"].

        Contract: sdk-boundary:ToolForwarding:MUST:1
        Layer: CopilotClientWrapper.session() → SDK create_session()
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        # Amplifier tool format (simplified)
        tools: list[dict[str, object]] = [
            {"name": "bash", "description": "Run shell commands", "parameters": {}},
            {"name": "read_file", "description": "Read a file", "parameters": {}},
        ]

        async with wrapper.session(model="gpt-4o", tools=tools):
            pass

        config = mock_client.last_config
        assert "definitions" in config["tools"], "tools MUST be in session_config"
        # Verify tools are forwarded (count matches)
        assert len(config["tools"]["definitions"]) == len(tools), "All tools MUST be forwarded"

    @pytest.mark.asyncio
    async def test_tools_converted_to_sdk_format(self) -> None:
        """Tools MUST be converted to objects with SDK-required attributes.

        Contract: sdk-boundary:ToolForwarding:MUST:2

        SDK iterates tools and accesses these attributes:
        - tool.name
        - tool.description
        - tool.parameters
        - tool.overrides_built_in_tool
        - tool.skip_permission

        Without these attributes, SDK raises AttributeError.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        # Amplifier tool format (what kernel sends)
        tools: list[dict[str, object]] = [
            {"name": "bash", "description": "Run shell commands", "parameters": {"type": "object"}},
        ]

        async with wrapper.session(model="gpt-4o", tools=tools):
            pass

        config = mock_client.last_config
        assert "definitions" in config["tools"], "tools MUST be in session_config"

        # Verify each tool has SDK-required attributes
        for tool in config["tools"]["definitions"]:
            # Verify values are correct
            assert tool.name == "bash"
            assert tool.description == "Run shell commands"
            assert tool.parameters == {"type": "object"}
            # Contract: deny-destroy:ToolSuppression:MUST:2 (see sdk-boundary:ToolForwarding:MUST:2)
            assert tool.overrides_built_in_tool is True, (
                "overrides_built_in_tool MUST be True to avoid SDK 'conflicts with built-in' error"
            )
            assert tool.skip_permission is False
            assert tool.handler is None, "handler MUST be None (Amplifier handles tools)"
            # SDK v1.0.2 reads tool.defer when building tool definitions; None = not deferred.
            assert tool.defer is None, "defer MUST default to None (v1.0.1 wire parity)"

    @pytest.mark.asyncio
    async def test_toolspec_objects_converted_correctly(self) -> None:
        """ToolSpec objects (Pydantic BaseModel) MUST be handled correctly.

        Contract: sdk-boundary:ToolForwarding:MUST:2
        Evidence: amplifier_core.message_models.ToolSpec

        Amplifier kernel sends ToolSpec objects, not dicts. The converter
        MUST handle attribute access (tool.name) not dict access (tool["name"]).

        This test uses SimpleNamespace to simulate ToolSpec without importing
        amplifier_core, keeping tests isolated from external dependencies.
        """
        from types import SimpleNamespace

        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        # Simulate ToolSpec objects (Pydantic BaseModel with attributes)
        # ToolSpec has: name: str, parameters: dict, description: str | None
        toolspec_like = [
            SimpleNamespace(
                name="bash",
                description="Run shell commands",
                parameters={"type": "object", "properties": {}},
            ),
            SimpleNamespace(
                name="read_file",
                description="Read a file",
                parameters={"type": "object"},
            ),
        ]

        async with wrapper.session(model="gpt-4o", tools=toolspec_like):
            pass

        config = mock_client.last_config
        definitions = config["tools"]["definitions"]
        assert len(definitions) == 2, "All ToolSpec objects MUST be converted"

        # Verify SDK-required attributes are present
        tool = definitions[0]
        assert tool.name == "bash"
        assert tool.description == "Run shell commands"
        assert tool.parameters == {"type": "object", "properties": {}}
        assert tool.overrides_built_in_tool is True, (
            "overrides_built_in_tool MUST be True to avoid SDK 'conflicts with built-in' error"
        )
        assert tool.skip_permission is False
        assert tool.handler is None, "handler MUST be None for SDK to skip registration"
        assert tool.defer is None, "defer MUST default to None (v1.0.1 wire parity)"
        assert tool.metadata is None, "metadata MUST default to None (v1.0.7 wire parity)"
        assert tool.is_terminal is False, "is_terminal MUST default to False (v1.0.15 wire parity)"

    def test_wrapper_exposes_every_sdk_tool_field(self) -> None:
        """SDKToolWrapper MUST expose every field of the SDK's ``Tool`` dataclass.

        Contract: sdk-boundary:ToolForwarding:MUST:2

        The SDK reads each ``Tool`` attribute when it builds the wire definition
        (``copilot/session.py``). A wrapper missing one raises ``AttributeError``
        on every tool-forwarding turn, which the mocked suite and the tool-less
        live smoke tests do not exercise. Each SDK release that adds a ``Tool``
        field (``defer``, ``metadata``, ``is_terminal``, ``exposure``, ...) fails
        here first.
        """
        import dataclasses

        from copilot.tools import Tool  # type: ignore[import-untyped]

        from amplifier_module_provider_github_copilot.sdk_adapter.types import (
            convert_tools_for_sdk,
        )

        tools: list[dict[str, object]] = [
            {"name": "bash", "description": "Run shell commands", "parameters": {"type": "object"}},
            {"name": "read_file", "description": "Read a file", "parameters": None},
        ]
        sdk_fields = {f.name: f for f in dataclasses.fields(Tool)}  # pyright: ignore[reportArgumentType]

        for wrapper in convert_tools_for_sdk(tools):
            missing = sorted(name for name in sdk_fields if not hasattr(wrapper, name))
            assert not missing, f"SDKToolWrapper lacks SDK Tool attributes: {missing}"

            # Amplifier owns tool execution: every optional hint stays at the SDK
            # default so the wire definition omits its key.
            for name in (
                "defer",
                "metadata",
                "is_terminal",
                "namespace",
                "idempotent",
                "exposure",
                "only_overrides_built_in_tool",
                "skip_permission",
            ):
                assert getattr(wrapper, name) == sdk_fields[name].default, (
                    f"{name} MUST keep the SDK default so the wire key is omitted"
                )
            assert wrapper.handler is None
    @pytest.mark.asyncio
    async def test_execute_sdk_completion_accepts_tools_param(self) -> None:
        """_execute_sdk_completion MUST forward tools to SDK session.

        Contract: provider-protocol:complete:MUST:2
        Layer: Provider._execute_sdk_completion() → CopilotClientWrapper.session()

        This test behaviorally verifies tools are forwarded through the provider.
        """
        from types import SimpleNamespace

        from amplifier_module_provider_github_copilot.provider import (
            GitHubCopilotProvider,
        )
        from tests.fixtures.sdk_mocks import MockCopilotClientWrapper, text_delta_event

        # Contract: sdk-boundary:Session:MUST:1 (all config forwarded through boundary)
        mock_client = MockCopilotClientWrapper(events=[text_delta_event("ok")])
        provider = GitHubCopilotProvider(client=mock_client)  # type: ignore[arg-type]

        # Simulate tool passed via ChatRequest
        tool = SimpleNamespace(
            name="test_tool",
            description="A test tool",
            parameters={"type": "object"},
        )
        request = SimpleNamespace(
            messages=[SimpleNamespace(role="user", content="test")],
            model="gpt-4o",
            tools=[tool],
            attachments=None,
            system_message=None,
        )

        await provider.complete(request)  # type: ignore[arg-type]

        # Behavioral proof: MockCopilotClientWrapper.session() recorded tools
        assert mock_client.last_tools is not None  # narrowed for pyright
        assert len(mock_client.last_tools) == 1, "Exactly one tool MUST be forwarded"

    @pytest.mark.asyncio
    async def test_no_definitions_when_tools_not_provided(self) -> None:
        """No custom tool definitions when caller doesn't provide tools."""
        # Contract: sdk-boundary:Session:MUST:1
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        async with wrapper.session(model="gpt-4o"):
            pass

        config = mock_client.last_config
        assert "definitions" not in config["tools"], (
            "tool definitions should be absent when not provided"
        )

    @pytest.mark.asyncio
    async def test_tools_and_available_tools_not_conflated(self) -> None:
        """definitions (custom) and available_tools (built-in allowlist) are separate.

        Contract: sdk-boundary:ToolForwarding:MUST:4

        available_tools IS set to Amplifier tool names to create an allowlist of
        those tools, preventing SDK built-in tools (like list_agents) from being
        visible to the model.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        tools: list[dict[str, object]] = [
            {"name": "bash", "description": "Run shell commands", "parameters": {}}
        ]

        async with wrapper.session(model="gpt-4o", tools=tools):
            pass

        group = mock_client.last_config["tools"]
        # available_tools SHOULD be set to just the Amplifier tool names
        assert group["available_tools"] == ["bash"], (
            "available_tools must equal Amplifier tool names"
        )
        # definitions should be custom tools (converted to SDK-compatible format)
        sdk_tools = group["definitions"]
        assert len(sdk_tools) == len(tools), "All custom tools MUST be forwarded"
        assert sdk_tools[0].name == "bash", "Tool name MUST be preserved"


class TestConfigInvariants:
    """Configuration invariants that must ALWAYS hold."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["gpt-4", "gpt-4o", "claude-sonnet-4", None])
    async def test_invariants_hold_for_any_model(self, model: str | None) -> None:
        """Config invariants hold regardless of model selection."""
        # Contract: sdk-boundary:Config:MUST:1,3,4
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        kwargs: dict[str, object] = {}
        if model:
            kwargs["model"] = model

        async with wrapper.session(**kwargs):  # type: ignore[arg-type]
            pass

        config = mock_client.last_config
        # Streaming is required for event capture; available_tools MUST be set
        # (empty when no tools) so SDK built-ins stay hidden.
        assert config["events"]["streaming"] is True
        assert config["tools"]["available_tools"] == []
        assert callable(config["permissions"]["on_request"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "system_message",
        [
            "You are helpful",
            "Custom persona",
            None,
        ],
    )
    async def test_invariants_hold_with_system_message_variations(
        self, system_message: str | None
    ) -> None:
        """Config invariants hold regardless of system message."""
        # Contract: sdk-boundary:Config:MUST:1,2,4
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        kwargs: dict[str, object] = {"model": "gpt-4o"}
        if system_message:
            kwargs["system_message"] = system_message

        async with wrapper.session(**kwargs):  # type: ignore[arg-type]
            pass

        config = mock_client.last_config
        # Contract v1.2: available_tools MUST be set (not omitted)
        # When no tools provided, available_tools=[] prevents SDK built-ins
        assert config["tools"]["available_tools"] == []
        assert config["events"]["streaming"] is True

    @pytest.mark.asyncio
    async def test_no_unexpected_keys_in_config(self) -> None:
        """Session config should only contain known SDK option groups.

        Guards against typos or wrong key names that SDK silently ignores.
        Every top-level key is a keyword of ``CopilotClient.create_session``;
        nested keys are pinned in test_sdk_assumptions.py.
        """
        # Contract: sdk-boundary:Config:MUST:6
        from copilot import client as sdk_client_module  # type: ignore[import-untyped]

        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)

        async with wrapper.session(
            model="gpt-4o", system_message="test", reasoning_effort="high"
        ):
            pass

        config = mock_client.last_config
        params = inspect.signature(sdk_client_module.CopilotClient.create_session).parameters
        unknown_keys = set(config) - set(params)
        assert unknown_keys == set(), (
            f"Unknown keys in session config: {unknown_keys}. "
            f"These may be typos that the SDK silently ignores."
        )


_SET = "set"

# Why a ``create_session`` option the provider never sends is safe to leave at
# the runtime default. Each reason names the control that makes it so.
_WAIVERS: dict[str, str] = {
    "label": "Identifier or label with no capability effect; the SDK generates a session id.",
    "cwd": (
        "Runtime default. The instruction and skill controls "
        "(instructions.skip_custom_instructions, skills.enabled) are pinned off, and the "
        "live canary (MinimalMode:MUST:19) checks that no working-directory file text "
        "reaches a response."
    ),
    "home": (
        "Reads from the runtime home, which is the isolated provider_home "
        "(filesystem-layout:Wiring:MUST:1), never the host user's."
    ),
    "allowlist": (
        "Adds or tunes a tool. tools.available_tools (deny-destroy:ToolSuppression:MUST:1) "
        "hides every tool outside the Amplifier allowlist, built-in and MCP alike. Tool search "
        "does not hide forwarded tools: a live request with 40 forwarded tools still returned "
        "the call to a late one."
    ),
    "denied": (
        "Every permission request and tool use is denied (permissions.on_request and the "
        "pre-tool-use deny hook), so there is nothing for a mode or sandbox to govern."
    ),
    "no_prompt": (
        "The tools that raise this interaction (ask_user, shell, plan mode) are hidden by "
        "the allowlist, and the provider supplies no handler."
    ),
    "skills_off": "skills.enabled is pinned off, so there is nothing to select, filter or provide.",
    "no_agents": (
        "Agent tools are hidden by the allowlist, and agents.definitions is pinned empty and "
        "local-only."
    ),
    "no_mcp": (
        "No MCP server is configured (mcp.servers is pinned empty), so there is nothing to "
        "authenticate, disable or render."
    ),
    "opt_in": (
        "Opt-in or host-supplied input (handler, credential, policy, canvas, extension, "
        "discovery root, BYOK route). The provider supplies none and the SDK sends nothing "
        "for an omitted option; authentication is set on the client."
    ),
    "tuning": "Output tuning inside the model call; grants no file, tool or network access.",
    "no_loop": (
        "Tool execution is denied, so there is no runtime tool loop to bound; autopilot is "
        "an opt-in policy."
    ),
    "budget": (
        "Opt-in session credit budget. The provider creates one ephemeral session per call and "
        "leaves the budget unset; Amplifier owns spend limits."
    ),
    "no_commit": (
        "Only adds a Co-authored-by instruction for commits; no commit-capable tool is "
        "exposed (allowlist)."
    ),
    "no_discovery": (
        "Refreshes the instruction discovery cache; skip_custom_instructions is pinned, so "
        "nothing is loaded."
    ),
    "no_session_end": (
        "Only times local sessionEnd hooks; none can run (no handler, repository hooks pinned "
        "off, host hooks confined to the isolated provider_home)."
    ),
    "no_files": (
        "No file tool is exposed (allowlist); the provider grants no extra directories or "
        "trust, and change tracking is opt-in."
    ),
}

# group -> reason -> options. Group "" holds the top-level scalar options.
# ``_SET`` means the provider sends the option itself (pinned or per request).
_CREATE_SESSION_OPTIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "": {
        _SET: ("model", "system_message", "enable_config_discovery"),
        "label": ("session_id", "name", "client_name"),
        "cwd": ("working_directory",),
        "home": ("config_directory",),
        "no_session_end": ("session_lifecycle_mode",),
        "opt_in": (
            "diagnostics",
            "cloud",
            "extension_paths",
        ),
    },
    "extension_sources": {"opt_in": ("user", "project", "plugins", "session")},
    "permissions": {_SET: ("on_request",), "denied": ("sandbox", "mode")},
    "inference": {
        _SET: ("reasoning_effort", "context_tier", "capabilities"),
        "tuning": ("allow_multiple_tool_calls", "reasoning_summary", "enable_citations"),
        "opt_in": ("providers", "models", "default_provider"),
    },
    "experiments": {_SET: ("enable_experimental_mode",), "opt_in": ("flags", "assignments")},
    "tools": {
        _SET: ("definitions", "available_tools"),
        "allowlist": (
            "search",
            "image_generation",
            "excluded_tools",
            "manage_schedule_enabled",
        ),
        "denied": ("large_output",),
    },
    "interaction": {
        _SET: ("commands",),
        "no_prompt": (
            "on_user_input_request",
            "on_shell_authentication_request",
            "ask_user_variant",
            "on_elicitation_request",
            "on_exit_plan_mode_request",
        ),
        "opt_in": ("on_auto_mode_switch_request", "auto_mode_recovery"),
    },
    "hooks": {
        _SET: ("handlers", "enable_repository_hooks"),
        "home": ("enable_host_hooks",),
        "opt_in": ("directories",),
    },
    "filesystem": {
        "no_files": ("additional_directories", "track_file_changes", "trust_working_directory")
    },
    "github": {
        _SET: ("telemetry_enabled",),
        "allowlist": ("mcp",),
        "opt_in": ("capi", "token", "token_provider", "fetch_managed_settings", "interactive_user"),
    },
    "agents": {
        _SET: ("definitions", "local_discovery_only"),
        "no_agents": ("excluded_builtin_agents", "included_builtin_agents", "default", "selected"),
        "opt_in": ("directories",),
    },
    "execution": {"no_loop": ("max_tool_turns", "autopilot"), "budget": ("limits",)},
    "instructions": {
        _SET: ("skip_custom_instructions", "on_demand_discovery"),
        "no_discovery": ("refresh_custom_instructions",),
        "opt_in": ("organization_text", "directories"),
    },
    "git": {_SET: ("enable_host_git_operations",), "no_commit": ("coauthor_enabled",)},
    "events": {
        _SET: ("streaming",),
        "no_agents": ("include_sub_agent_streaming_events",),
        "opt_in": ("on_event",),
    },
    "mcp": {
        _SET: ("servers", "oauth_token_storage"),
        "no_mcp": (
            "auth_client_id_metadata_url",
            "disabled_servers",
            "on_auth_request",
            "enable_apps",
        ),
    },
    "state": {
        _SET: (
            "embedding_cache_storage",
            "skip_embedding_retrieval",
            "enable_cross_session_store",
            "infinite_sessions",
            "memory",
        ),
        "opt_in": ("create_session_fs_provider",),
    },
    "skills": {
        _SET: ("enabled", "directories"),
        "skills_off": ("included_builtin_skills", "provider", "disabled_skills"),
    },
    "plugins": {"opt_in": ("directories",)},
    "canvases": {"opt_in": ("definitions", "request_renderer", "provider", "handler")},
    "extensions": {"opt_in": ("enabled", "sdk_path", "identity")},
    "policy": {
        "opt_in": (
            "excluded_managed_settings",
            "enforce_managed_model_defaults",
            "managed_settings",
        )
    },
}


class TestCreateSessionOptionClassification:
    """Every SDK ``create_session`` option is set by the provider or waived with a reason."""

    @staticmethod
    def _sdk_options() -> dict[str, set[str]]:
        """Top-level options mapped to their group keys (empty for scalar options)."""
        import typing  # noqa: PLC0415

        from copilot import CopilotClient  # type: ignore[import-untyped]  # noqa: PLC0415

        hints = typing.get_type_hints(CopilotClient.create_session)
        options: dict[str, set[str]] = {}
        for name in inspect.signature(CopilotClient.create_session).parameters:
            if name == "self":
                continue
            members = [a for a in typing.get_args(hints[name]) if a is not type(None)]
            group = members[0] if members else hints[name]
            options[name] = (
                set(typing.get_type_hints(group))
                if len(members) == 1 and typing.is_typeddict(group)
                else set()
            )
        return options

    def test_every_sdk_option_is_classified(self) -> None:
        """Contract: sdk-boundary:Config:MUST:7 — a new SDK option fails here until classified."""
        sdk = self._sdk_options()
        groups = {g for g in _CREATE_SESSION_OPTIONS if g}
        scalars = {name for opts in _CREATE_SESSION_OPTIONS[""].values() for name in opts}

        assert set(sdk) == scalars | groups, (
            f"Unclassified or stale create_session options: "
            f"{set(sdk) ^ (scalars | groups)}. Set it, or waive it with a reason."
        )
        for group in groups:
            classified = {n for opts in _CREATE_SESSION_OPTIONS[group].values() for n in opts}
            assert sdk[group] == classified, (
                f"{group}: unclassified or stale options {sdk[group] ^ classified}."
            )
        for group, reasons in _CREATE_SESSION_OPTIONS.items():
            assert set(reasons) <= {_SET} | set(_WAIVERS), f"{group}: unknown waiver reason"

    @pytest.mark.asyncio
    async def test_provider_sets_exactly_the_classified_options(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Contract: sdk-boundary:Config:MUST:7 — the set column matches what is sent."""
        from amplifier_module_provider_github_copilot.sdk_adapter import _imports

        monkeypatch.setattr(_imports, "ModelCapabilitiesOverrideLimits", dict)
        monkeypatch.setattr(_imports, "ModelCapabilitiesOverride", dict)
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        tools = [{"name": "bash", "description": "Run", "parameters": {}}]

        async with wrapper.session(
            model="gpt-4o",
            system_message="persona",
            tools=tools,
            max_tokens=256,
            reasoning_effort="high",
            context_tier="long_context",
        ):
            pass

        scalars = {n for opts in _CREATE_SESSION_OPTIONS[""].values() for n in opts}
        sent: set[tuple[str, str]] = set()
        for top, value in mock_client.last_config.items():
            if top in scalars:
                sent.add(("", top))
            else:
                sent.update((top, key) for key in value)
        expected = {
            (group, key)
            for group, reasons in _CREATE_SESSION_OPTIONS.items()
            for key in reasons.get(_SET, ())
        }
        assert sent == expected, f"Sent vs classified as set differ: {sent ^ expected}"


class TestRuntimeSDKTypeLeak:
    """sdk-boundary:TypeTranslation:MUST:1 — Runtime SDK type leak assertion.

    Verifies at RUNTIME (not AST) that SDK types do not leak through the membrane.
    This complements test_sdk_boundary_quarantine.py (static AST checks).
    """

    def test_session_handle_is_domain_type_not_sdk(self) -> None:
        """sdk-boundary:TypeTranslation:MUST:1 — SessionHandle is a domain class.

        The module attribute for SessionHandle must point to our sdk_adapter,
        not to the Copilot SDK package.

        Contract: sdk-boundary:TypeTranslation:MUST:1
        """
        from amplifier_module_provider_github_copilot.sdk_adapter import SessionHandle

        # Domain type: __module__ must NOT point to the SDK (copilot.*)
        module = getattr(SessionHandle, "__module__", "")
        assert module.startswith("amplifier_module_provider_github_copilot"), (
            f"SessionHandle must be defined in amplifier_module_provider_github_copilot, "
            f"got __module__={module!r} — possible SDK type leak"
        )

    def test_all_exported_classes_are_domain_types(self) -> None:
        """Contract: sdk-boundary:Types:MUST:1 — Public class exports are domain types.

        All class objects in sdk_adapter.__all__ must be defined in our package,
        not imported directly from the Copilot SDK.
        """
        import amplifier_module_provider_github_copilot.sdk_adapter as sdk_adapter_mod

        sdk_package_prefix = "copilot"
        our_package_prefix = "amplifier_module_provider_github_copilot"

        leaked: list[str] = []
        for name in sdk_adapter_mod.__all__:
            obj = getattr(sdk_adapter_mod, name, None)
            if obj is None or not isinstance(obj, type):
                continue  # Skip non-class exports (functions, type aliases)
            mod = getattr(obj, "__module__", "") or ""
            if mod.startswith(sdk_package_prefix) and not mod.startswith(our_package_prefix):
                leaked.append(f"{name} (__module__={mod!r})")

        assert not leaked, "SDK types leaked into sdk_adapter public API at runtime:\n" + "\n".join(
            leaked
        )

    @pytest.mark.asyncio
    async def test_session_context_manager_yields_domain_type(self) -> None:
        """Contract: sdk-boundary:Types:MUST:3 — session() yields domain type, not SDK object.

        At runtime, the yielded value must be SessionHandle (domain), not the raw SDK session.
        """
        from unittest.mock import AsyncMock

        from amplifier_module_provider_github_copilot.sdk_adapter import SessionHandle

        mock_sdk_session = AsyncMock()
        mock_sdk_session.session_id = "sess-type-test"
        mock_sdk_session.disconnect = AsyncMock()

        mock_sdk_client = AsyncMock()
        mock_sdk_client.create_session = AsyncMock(return_value=mock_sdk_session)

        wrapper = CopilotClientWrapper(sdk_client=mock_sdk_client)

        async with wrapper.session(model="gpt-4") as handle:
            # Must be SessionHandle (domain type), not the raw AsyncMock
            assert isinstance(handle, SessionHandle), (
                f"session() must yield SessionHandle (domain type), "
                f"got {type(handle).__name__!r} — SDK type leak"
            )
            # The raw SDK session must NOT be directly accessible (encapsulated)
            assert handle is not mock_sdk_session, (
                "session() must not yield the raw SDK session object directly"
            )


class TestMinimalModeConfig:
    """SDK minimal mode settings enforcement.

    Contract: sdk-boundary:MinimalMode:MUST:1-6

    Verifies every MinimalMode MUST clause is reflected in the session config
    dict sent to create_session(). Each test is independently mutation-detectable:
    removing the corresponding line in client.py makes exactly that test fail.
    """

    @pytest.mark.asyncio
    async def test_infinite_sessions_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:1

        SDK compaction is disabled. Amplifier manages context.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["state"]["infinite_sessions"] == {"enabled": False}

    @pytest.mark.asyncio
    async def test_config_discovery_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:2

        SDK config discovery is disabled. Amplifier provides all config.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config.get("enable_config_discovery") is False

    @pytest.mark.asyncio
    async def test_mcp_servers_empty(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:3

        mcp_servers is set to empty dict. Amplifier routes all tools.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["mcp"]["servers"] == {}

    @pytest.mark.asyncio
    async def test_skill_directories_empty(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:4

        skills.directories is set to empty list. Amplifier has its own skills system.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["skills"]["directories"] == []

    @pytest.mark.asyncio
    async def test_custom_agents_empty(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:5

        agents.definitions is set to empty list. Amplifier orchestrates agents.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["agents"]["definitions"] == []

    @pytest.mark.asyncio
    async def test_commands_empty(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:6

        interaction.commands is set to empty list. Amplifier handles slash commands.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["interaction"]["commands"] == []

    @pytest.mark.asyncio
    async def test_enable_session_store_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:7 (b10).

        Cross-session persistent store disabled — sessions are ephemeral per
        complete() call (deny-destroy). Direct subscript: missing key fails loud.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["state"]["enable_cross_session_store"] is False

    @pytest.mark.asyncio
    async def test_enable_skills_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:8 (b10).

        SDK skills loader off (stronger than empty skill_directories at MUST:4).
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["skills"]["enabled"] is False

    @pytest.mark.asyncio
    async def test_enable_file_hooks_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:9 (b10).

        SDK file-hook discovery off — Amplifier registers a single deny-all hook.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["hooks"]["enable_repository_hooks"] is False

    @pytest.mark.asyncio
    async def test_enable_host_git_operations_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:10 (b10).

        Host-git delegation off — Amplifier never delegates git to the SDK.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["git"]["enable_host_git_operations"] is False

    @pytest.mark.asyncio
    async def test_enable_on_demand_instruction_discovery_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:11 (b10).

        On-demand instruction scans off — complements enable_config_discovery=False (MUST:2).
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["instructions"]["on_demand_discovery"] is False

    @pytest.mark.asyncio
    async def test_skip_custom_instructions_enabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:20.

        Runtime instruction-file loading is off. The SDK defaults this only in
        mode="empty", so the pin is what keeps repository files out of the prompt.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["instructions"]["skip_custom_instructions"] is True

    @pytest.mark.asyncio
    async def test_embedding_retrieval_skipped(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:12 (b10).

        SDK embedding-based retrieval skipped — Amplifier owns context construction.
        Pinned because mode="coding-agent" does not apply the SDK's empty-mode
        default (which would otherwise be True).
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["state"]["skip_embedding_retrieval"] is True

    @pytest.mark.asyncio
    async def test_embedding_cache_storage_in_memory(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:13 (b10).

        Embedding cache kept in RAM — no on-disk residue across ephemeral session.
        Pinned for the same mode="coding-agent" reason as MUST:12. String field:
        equality (==), not identity (is) — short-string interning is a CPython
        implementation detail, not a contract.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["state"]["embedding_cache_storage"] == "in-memory"

    @pytest.mark.asyncio
    async def test_mcp_oauth_token_storage_in_memory(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:15 (b10).

        MCP OAuth token storage kept in RAM — no on-disk token residue across
        the ephemeral session boundary. Pinned for the same mode="coding-agent"
        reason as the other mode-gated capabilities: the SDK applies its
        in-memory default only in ``empty`` mode, so without this pin the
        runtime default applies. The pin is independent of ``mcp.servers``.
        String field: equality (==), not identity (is).
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["mcp"]["oauth_token_storage"] == "in-memory"

    @pytest.mark.asyncio
    async def test_memory_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:16 (v1.0.2).

        SDK memory feature pinned OFF — Amplifier owns context and persistence,
        and sessions are ephemeral per ``complete()`` call. The SDK defaults
        ``state.memory`` to ``{"enabled": False}`` ONLY when ``mode == "empty"``.
        Our adapter ships ``mode="coding-agent"``, so this explicit pin IS the
        wire shape. Value-level assertion (==): the emitted payload must mirror
        the SDK empty-mode default dict exactly, not merely be present.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["state"]["memory"] == {"enabled": False}

    @pytest.mark.asyncio
    async def test_custom_agents_local_only_enabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:17 (v1.0.15).

        Custom-agent loading pinned to local definitions only; Amplifier
        orchestrates agents (complements MUST:5 ``agents.definitions=[]``).
        The SDK defaults ``agents.local_discovery_only`` to ``True`` ONLY when
        ``mode == "empty"``, so this explicit pin IS the wire shape. Identity
        assertion (``is True``).
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["agents"]["local_discovery_only"] is True

    @pytest.mark.asyncio
    async def test_enable_experimental_mode_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:18 (v1.0.15).

        SDK experimental features pinned OFF. The SDK defaults
        ``experiments.enable_experimental_mode`` to ``False`` ONLY when
        ``mode == "empty"``; under ``mode="coding-agent"`` the runtime decides
        when omitted, so this explicit pin IS the wire shape. Identity
        assertion (``is False``).
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["experiments"]["enable_experimental_mode"] is False

    @pytest.mark.asyncio
    async def test_enable_session_telemetry_disabled(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:14 (b10).

        SDK-internal session telemetry off — Amplifier owns observability.
        Telemetry is on by default for GitHub-authenticated sessions (our
        token path); without this pin, leaving the option unset lets the
        runtime emit telemetry.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        assert config["github"]["telemetry_enabled"] is False

    @pytest.mark.asyncio
    async def test_minimal_mode_pin_set_complete(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:1-20 superset closure.

        Every MUST clause MUST be represented in the emitted session config —
        guards against accidental field removal or rename silently dropping a pin.
        """
        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config
        required: dict[str, set[str]] = {
            "mcp": {"servers", "oauth_token_storage"},
            "skills": {"directories", "enabled"},
            "agents": {"definitions", "local_discovery_only"},
            "interaction": {"commands"},
            "state": {
                "infinite_sessions",
                "enable_cross_session_store",
                "skip_embedding_retrieval",
                "embedding_cache_storage",
                "memory",
            },
            "hooks": {"enable_repository_hooks"},
            "git": {"enable_host_git_operations"},
            "instructions": {"on_demand_discovery", "skip_custom_instructions"},
            "github": {"telemetry_enabled"},
            "experiments": {"enable_experimental_mode"},
        }
        assert "enable_config_discovery" in config
        missing = {
            f"{group}.{key}"
            for group, keys in required.items()
            for key in keys - set(config.get(group, {}))
        }
        assert missing == set(), (
            f"MinimalMode pins missing from session config: {missing}. "
            f"Every MUST:1-20 clause must round-trip through the emit dict."
        )

    @pytest.mark.asyncio
    async def test_no_unpinned_sdk_mode_gated_capability(self) -> None:
        """Contract: sdk-boundary:MinimalMode:MUST:1-15 SDK-introspection closure.

        The static superset test above hardcodes the pin list, so it can never
        catch a NEW mode-gated capability that a future SDK introduces. This
        test instead enumerates the SDK at runtime: every ``_<option>_default``
        helper in ``copilot._mode`` that takes ``(mode, supplied)`` is a
        mode-gated capability default. Under ``mode="coding-agent"`` each
        returns ``None`` (deferring to the runtime default), so the provider
        MUST pin it to own the wire shape. ``grouped_path`` maps each helper to
        its grouped ``create_session`` location; an unmapped helper fails here
        and forces a conscious pin-or-defer decision.
        """
        import importlib  # noqa: PLC0415

        # Private SDK module — introspected at runtime; intentionally not
        # imported statically, so load it dynamically.
        _mode = importlib.import_module("copilot._mode")

        grouped_path: dict[str, tuple[str, str]] = {
            "enable_session_telemetry": ("github", "telemetry_enabled"),
            "skip_embedding_retrieval": ("state", "skip_embedding_retrieval"),
            "memory": ("state", "memory"),
            "enable_on_demand_instruction_discovery": ("instructions", "on_demand_discovery"),
            "enable_file_hooks": ("hooks", "enable_repository_hooks"),
            "enable_host_git_operations": ("git", "enable_host_git_operations"),
            "enable_session_store": ("state", "enable_cross_session_store"),
            "enable_skills": ("skills", "enabled"),
            "custom_agents_local_only": ("agents", "local_discovery_only"),
            "enable_experimental_mode": ("experiments", "enable_experimental_mode"),
            "mcp_oauth_token_storage": ("mcp", "oauth_token_storage"),
            "embedding_cache_storage": ("state", "embedding_cache_storage"),
        }

        discovered: dict[str, object] = {}
        for name, fn in inspect.getmembers(_mode, inspect.isfunction):
            if not name.endswith("_default"):
                continue
            # Excludes the generic ``_empty_mode_bool_default`` wrapper.
            if list(inspect.signature(fn).parameters) != ["mode", "supplied"]:
                continue
            kwarg = name[1 : -len("_default")]
            # A real mode-gated default: concrete value under empty mode,
            # ``None`` under coding-agent (defers to the runtime).
            assert fn("empty", None) is not None, (
                f"{name} is not a mode-gated default (empty mode returned None)"
            )
            assert fn("coding-agent", None) is None, (
                f"{name} does not defer under coding-agent; introspection "
                f"assumption broken — re-derive the pin set."
            )
            discovered[kwarg] = fn("empty", None)

        unmapped = set(discovered) - set(grouped_path)
        assert not unmapped, (
            f"SDK mode-gated capabilities with no known grouped path: {sorted(unmapped)}. "
            f"Pin each in config/_sdk_protection.py + sdk_adapter/client.py and add it "
            f"to grouped_path."
        )
        assert set(grouped_path) <= set(discovered), (
            f"Stale grouped_path entries no longer in the SDK: "
            f"{set(grouped_path) - set(discovered)}"
        )

        mock_client = ConfigCapturingMock()
        wrapper = CopilotClientWrapper(sdk_client=mock_client)
        async with wrapper.session(model="gpt-4o"):
            pass
        config = mock_client.last_config

        for kwarg, empty_default in discovered.items():
            group, key = grouped_path[kwarg]
            # MinimalMode mirrors the SDK's own empty-mode default for every
            # capability — value-level assertion, not mere key presence.
            assert config[group][key] == empty_default, (
                f"{group}.{key} pinned to {config[group][key]!r} but SDK empty-mode "
                f"default is {empty_default!r}; MinimalMode must mirror it."
            )

    @pytest.mark.asyncio
    async def test_minimal_mode_mutation_does_not_leak_between_sessions(self) -> None:
        """Minimal-mode collections must be copied per session.

        The protection config is cached process-wide. If create_session() or other
        downstream code mutates the lists/dicts inside session_config, that mutation
        must not contaminate later sessions.
        """

        class MutatingClient:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            async def create_session(self, **kwargs: Any) -> object:
                self.calls.append(
                    {
                        "mcp_servers": dict(kwargs["mcp"]["servers"]),
                        "skill_directories": list(kwargs["skills"]["directories"]),
                        "custom_agents": list(kwargs["agents"]["definitions"]),
                        "commands": list(kwargs["interaction"]["commands"]),
                    }
                )
                kwargs["mcp"]["servers"]["mutated"] = True
                kwargs["skills"]["directories"].append("/tmp/mutated-skill")
                kwargs["agents"]["definitions"].append("mutated-agent")
                kwargs["interaction"]["commands"].append("/mutated")

                class SessionStub:
                    session_id = "mutating-session"

                    async def disconnect(self) -> None:
                        return None

                return SessionStub()

        client = MutatingClient()
        wrapper = CopilotClientWrapper(sdk_client=client)

        async with wrapper.session(model="gpt-4o"):
            pass
        async with wrapper.session(model="gpt-4o"):
            pass

        second = client.calls[1]
        assert second["mcp_servers"] == {}
        assert second["skill_directories"] == []
        assert second["custom_agents"] == []
        assert second["commands"] == []


class TestSessionEventPattern:
    """Verify provider uses session.on() + send() + unsubscribe() pattern.

    Contract: sdk-boundary:Events:MUST:1

    The provider MUST register an event handler via on() BEFORE calling send(),
    then call the returned unsubscribe function in the finally block.

    Replaces the source-scan tests deleted from test_sdk_api_conformance.py.
    Behavioral proof: MockSDKSession.send() delivers events only to registered
    handlers — if on() is skipped, no text arrives and response.text_content == "".
    """

    @pytest.mark.asyncio
    async def test_provider_registers_handler_before_send_and_unsubscribes(
        self,
    ) -> None:
        """Provider MUST call on() before send(), then unsubscribe() in finally.

        Contract: sdk-boundary:Events:MUST:1
        Contract: deny-destroy:NoExecution:MUST:1
        Contract: deny-destroy:NoExecution:MUST:2

        Behavioral proof via MockSDKSession semantics:
        - send() delivers events ONLY to handlers registered via on().
          If on() is skipped: _handlers empty → no events → text_content == "".
        - After completion, _handlers is empty → unsubscribe() was called.
        - last_prompt is str → send(prompt=str, ...) was called.
        """
        from types import SimpleNamespace

        from amplifier_module_provider_github_copilot.provider import (
            GitHubCopilotProvider,
        )
        from tests.fixtures.sdk_mocks import (
            MockCopilotClientWrapper,
            MockSDKSession,
            text_delta_event,
        )

        expected_text = "response from sdk"
        mock_client = MockCopilotClientWrapper(events=[text_delta_event(expected_text)])
        provider = GitHubCopilotProvider(client=mock_client)  # type: ignore[arg-type]

        # SimpleNamespace avoids MagicMock-without-spec; provider uses getattr() access
        request = SimpleNamespace(
            messages=[SimpleNamespace(role="user", content="test event pattern")],
            model="gpt-4o",
            tools=None,
            attachments=None,
            system_message=None,
        )

        response = await provider.complete(request)  # type: ignore[arg-type]

        session = mock_client._session  # type: ignore[attr-defined]
        assert isinstance(session, MockSDKSession), (
            "provider.complete() MUST create a session via client.session()"
        )

        # Proves send(prompt: str) was called — last_prompt set only during send()
        assert isinstance(session.last_prompt, str), (
            f"session.send() MUST be called with a str prompt. "
            f"Got {type(session.last_prompt).__name__!r}."
        )

        # Proves unsubscribe() was called in finally — handlers removed after completion
        assert len(session._handlers) == 0, (
            f"unsubscribe() MUST be called in finally block. "
            f"{len(session._handlers)} handler(s) remain — possible resource leak."
        )

        # Proves on() was called BEFORE send():
        # text_delta_event delivered → handler was registered when send() ran.
        # If on() were skipped: _handlers empty → no events → content is empty list.
        from amplifier_core import TextBlock

        assert len(response.content) == 1, (
            f"on() MUST be called before send() so handler receives text_delta events. "
            f"content list must have exactly 1 TextBlock, got {len(response.content)}."
        )
        block = response.content[0]
        assert isinstance(block, TextBlock), (
            f"Expected TextBlock from text_delta_event, got {type(block).__name__!r}."
        )
        assert block.text == expected_text, (
            f"TextBlock.text must equal delivered event text. "
            f"Expected {expected_text!r}, got {block.text!r}."
        )

    @pytest.mark.asyncio
    async def test_send_uses_string_prompt_not_dict(self) -> None:
        """session.send() MUST be called with (prompt: str), not send({"prompt": ...}).

        Contract: sdk-boundary:Send:MUST:1

        SDK v0.2.0 changed from send({"prompt": ...}) to send(prompt, attachments=...).
        This test catches reversion to the dict-based API.
        """
        from types import SimpleNamespace

        from amplifier_module_provider_github_copilot.provider import (
            GitHubCopilotProvider,
        )
        from tests.fixtures.sdk_mocks import MockCopilotClientWrapper, MockSDKSession

        mock_client = MockCopilotClientWrapper(events=[])
        provider = GitHubCopilotProvider(client=mock_client)  # type: ignore[arg-type]

        request = SimpleNamespace(
            messages=[SimpleNamespace(role="user", content="check prompt type")],
            model="gpt-4o",
            tools=None,
            attachments=None,
            system_message=None,
        )

        await provider.complete(request)  # type: ignore[arg-type]

        session = mock_client._session  # type: ignore[attr-defined]
        assert isinstance(session, MockSDKSession)

        # SDK v0.2.0: send(prompt: str, attachments=...) — prompt is a plain str.
        # Old API: send({"prompt": ...}) — a dict. last_prompt being str catches reversion.
        assert isinstance(session.last_prompt, str), (
            f"session.send() MUST receive a str prompt (sdk-boundary:Send:MUST:1). "
            f"Got {type(session.last_prompt).__name__!r}. "
            "Reversion to send(dict) would produce a non-str last_prompt."
        )


# ---------------------------------------------------------------------------
# SessionHandle method coverage (types.py lines 93, 110, 114, 118)
# ---------------------------------------------------------------------------


class TestSessionHandleMethods:
    """Direct unit tests for SessionHandle façade methods.

    Contract: sdk-boundary:TypeTranslation:MUST:4 — domain handle hides SDK session.
    These tests verify the façade correctly delegates without leaking SDK types.
    """

    def test_on_delegates_to_raw_session(self) -> None:
        """SessionHandle.on() delegates to raw_session.on() and returns its result.

        Contract: sdk-boundary:TypeTranslation:MUST:3 — SessionHandle wraps raw SDK
        session; raw session must not be directly exposed to callers.
        Contract: sdk-boundary:Events:MUST:1
        Mutation check: remove the delegation → handlers never registered, no events.
        """
        from unittest.mock import MagicMock

        from amplifier_module_provider_github_copilot.sdk_adapter.types import SessionHandle

        raw = MagicMock()
        raw.on.return_value = "unsub-fn"
        handle = SessionHandle(raw_session=raw, session_id="test-session")

        def handler(event: object) -> None:
            pass

        result = handle.on(handler)
        raw.on.assert_called_once_with(handler)
        assert result == "unsub-fn"

    @pytest.mark.asyncio
    async def test_send_with_attachments_passes_attachments_kwarg(self) -> None:
        """SessionHandle.send() with attachments calls raw_session.send(prompt, attachments=...).

        Contract: sdk-boundary:ImagePassthrough:MUST:7
        Mutation check: swap the `if attachments` branch → attachments always omitted,
        vision content silently dropped.
        """
        from unittest.mock import AsyncMock, MagicMock

        from amplifier_module_provider_github_copilot.sdk_adapter.types import SessionHandle

        raw = MagicMock()
        raw.send = AsyncMock()
        handle = SessionHandle(raw_session=raw, session_id="test")

        attachments = [{"type": "blob", "data": "abc123", "mimeType": "image/png"}]
        await handle.send("Hello", attachments=attachments)

        raw.send.assert_awaited_once_with("Hello", attachments=attachments)

    @pytest.mark.asyncio
    async def test_send_without_attachments_omits_attachments_kwarg(self) -> None:
        """SessionHandle.send() without attachments calls raw_session.send(prompt) only.

        Mutation check: always pass attachments kwarg → SDK receives empty list where
        it expects the kwarg to be absent, may behave differently.
        """
        from unittest.mock import AsyncMock, MagicMock

        from amplifier_module_provider_github_copilot.sdk_adapter.types import SessionHandle

        raw = MagicMock()
        raw.send = AsyncMock()
        handle = SessionHandle(raw_session=raw, session_id="test")

        await handle.send("Hello")

        raw.send.assert_awaited_once_with("Hello")

    @pytest.mark.asyncio
    async def test_abort_delegates_to_raw_session(self) -> None:
        """SessionHandle.abort() delegates to raw_session.abort().

        Contract: sdk-protection:Session:MUST:3 — explicit abort after tool capture.
        Mutation check: remove the delegation → session never aborted, SDK keeps running.
        """
        from unittest.mock import AsyncMock, MagicMock

        from amplifier_module_provider_github_copilot.sdk_adapter.types import SessionHandle

        raw = MagicMock()
        raw.abort = AsyncMock()
        handle = SessionHandle(raw_session=raw, session_id="test")

        await handle.abort()

        raw.abort.assert_awaited_once()

    def test_public_surface_includes_connection_wait_without_raw_sdk_access(self) -> None:
        """The connection waiter extends the narrow façade; raw SDK stays private.

        Contract: sdk-boundary:Types:MUST:4 — `_raw_session` is private; no
        public attribute or accessor exposes it.
        Contract: sdk-boundary:Types:MUST:5 — public surface is exactly on,
        send, abort, wait_for_disconnect, session_id.
        Contract: sdk-boundary:Types:MUST:6 — no connect/disconnect/destroy/
        close; lifecycle is owned by client.session().
        Mutation check: add a public `raw` accessor or a `connect` method →
        the surface set diverges (MUST:4/5) or hasattr succeeds (MUST:6).
        """
        from unittest.mock import MagicMock

        from amplifier_module_provider_github_copilot.sdk_adapter.types import SessionHandle

        raw = MagicMock()
        raw.session_id = "sess-surface"
        handle = SessionHandle(raw_session=raw, session_id="sess-surface")

        public = {name for name in dir(handle) if not name.startswith("_")}
        assert public == {"on", "send", "abort", "wait_for_disconnect", "session_id"}, (
            "SessionHandle public surface must be exactly "
            f"{{on, send, abort, wait_for_disconnect, session_id}}, got {sorted(public)}"
        )

        # MUST:4 — the raw SDK session is stored only in the private slot and
        # is not reachable via any public attribute or accessor.
        assert "_raw_session" in SessionHandle.__slots__

        # MUST:6 — the façade owns no lifecycle methods.
        for lifecycle in ("connect", "disconnect", "destroy", "close"):
            assert not hasattr(handle, lifecycle), (
                f"SessionHandle must not expose lifecycle method {lifecycle!r}; "
                "lifecycle is owned by client.session()"
            )


class TestSDKImportError:
    """sdk-boundary:Membrane:MUST:5 — Missing SDK raises ProviderUnavailableError.

    Migrated from test_sdk_boundary.py.
    """

    @pytest.mark.asyncio
    async def test_sdk_import_error_raises_provider_unavailable(self) -> None:
        """Missing SDK raises ProviderUnavailableError or other LLMError.

        Contract: sdk-boundary:Membrane:MUST:5
        """
        import sys
        from unittest.mock import patch

        from amplifier_module_provider_github_copilot.error_translation import LLMError
        from amplifier_module_provider_github_copilot.sdk_adapter.client import (
            CopilotClientWrapper,
        )

        copilot_module = sys.modules.pop("copilot", None)
        try:
            with patch.dict(sys.modules, {"copilot": None}):
                wrapper = CopilotClientWrapper()

                with pytest.raises(LLMError):
                    async with wrapper.session():
                        pass  # pragma: no cover
        finally:
            if copilot_module is not None:
                sys.modules["copilot"] = copilot_module


class TestTypeTranslationEventHandlers:
    """sdk-boundary:TypeTranslation:MUST:2 — handlers receive typed SessionEvent objects.

    This contract was lost when test_sdk_mocks.py was deleted. The SDK session dispatch
    mechanism MUST convert any event representation into typed SessionEvent instances
    before invoking registered handlers — raw dicts must never reach callbacks.
    """

    @pytest.mark.asyncio
    async def test_handler_receives_session_event_not_dict(self) -> None:
        """sdk-boundary:TypeTranslation:MUST:2 — on() handlers receive typed SessionEvent.

        Verifies that typed SessionEvent inputs flow through to handlers as SessionEvent
        instances — no unexpected transformation or wrapping occurs in the dispatch path.
        Complements test_dict_event_converted_to_session_event_before_dispatch which
        tests the conversion path from raw dict inputs.

        Contract: sdk-boundary:TypeTranslation:MUST:2
        """
        from tests.fixtures.sdk_mocks import MockSDKSession, SessionEvent, text_delta_event

        received: list[object] = []
        session = MockSDKSession(
            session_id="type-check-session",
            events=[text_delta_event("hello")],
        )
        session.on(lambda e: received.append(e))

        await session.send("test prompt")

        # Includes text_delta + auto-injected SESSION_IDLE
        untyped = [e for e in received if not isinstance(e, SessionEvent)]
        assert not untyped, (
            f"TypeTranslation:MUST:2 — all dispatched events must be SessionEvent instances. "
            f"Got {len(untyped)} non-SessionEvent events out of {len(received)} total."
        )

    @pytest.mark.asyncio
    async def test_dict_event_converted_to_session_event_before_dispatch(self) -> None:
        """sdk-boundary:TypeTranslation:MUST:2 — dict events converted before handler dispatch.

        Even when MockSDKSession receives raw dicts (legacy format), handlers MUST
        receive typed SessionEvent objects, never the raw dict. This verifies the
        _to_session_event() boundary translation is applied before dispatch.

        Mutation check: skip _to_session_event() for dict inputs → dict reaches handler,
        event.type and event.data attribute access raise AttributeError.
        """
        from tests.fixtures.sdk_mocks import MockSDKSession, SessionEvent

        received: list[object] = []
        raw_dict_event: dict[str, Any] = {"type": "assistant.message_delta", "text": "chunk"}
        session = MockSDKSession(
            session_id="dict-conversion-session",
            events=[raw_dict_event],
        )
        session.on(lambda e: received.append(e))

        await session.send("test prompt")

        for event in received:
            assert isinstance(event, SessionEvent), (
                f"TypeTranslation:MUST:2 — dict event must be converted to SessionEvent before "
                f"dispatch. Handler received {type(event).__name__!r} — raw dict leak detected."
            )


class TestConfigImmutability:
    """Protection configs are frozen dataclasses supporting sdk-protection invariants.

    ToolCaptureConfig supports sdk-protection:ToolCapture:MUST:1,2 (first-turn-only and
    deduplication policy). SessionProtectionConfig supports sdk-protection:Session:MUST:3,4
    (explicit abort and abort timeout). Both use @dataclass(frozen=True) — these tests catch
    accidental removal of frozen=True, which would allow callers to mutate shared config
    objects and silently break session isolation between requests.
    """

    def test_tool_capture_config_first_turn_only_is_immutable(self) -> None:
        """frozen=True — ToolCaptureConfig.first_turn_only raises FrozenInstanceError on write.

        Mutation check: remove frozen=True from ToolCaptureConfig → assignment silently
        succeeds, this assertion fails, regression caught.
        """
        from dataclasses import FrozenInstanceError

        from amplifier_module_provider_github_copilot.config._sdk_protection import (
            ToolCaptureConfig,
        )

        config = ToolCaptureConfig()
        with pytest.raises(FrozenInstanceError):
            config.first_turn_only = False  # type: ignore[misc]

    def test_tool_capture_config_deduplicate_is_immutable(self) -> None:
        """frozen=True — ToolCaptureConfig.deduplicate raises FrozenInstanceError on write."""
        from dataclasses import FrozenInstanceError

        from amplifier_module_provider_github_copilot.config._sdk_protection import (
            ToolCaptureConfig,
        )

        config = ToolCaptureConfig()
        with pytest.raises(FrozenInstanceError):
            config.deduplicate = False  # type: ignore[misc]

    def test_tool_capture_config_first_turn_only_is_strict_bool(self) -> None:
        """ToolCaptureConfig.first_turn_only must be exactly bool, not truthy int.

        Strict type() check (not isinstance) catches int(1) or other truthy values
        that would pass isinstance but break type-narrowing callers.
        """
        from amplifier_module_provider_github_copilot.config._sdk_protection import (
            ToolCaptureConfig,
        )

        config = ToolCaptureConfig()
        assert type(config.first_turn_only) is bool, (
            f"ToolCaptureConfig.first_turn_only must be exactly bool, "
            f"got {type(config.first_turn_only).__name__!r}"
        )

    def test_session_protection_config_explicit_abort_is_immutable(self) -> None:
        """frozen=True — SessionProtectionConfig.explicit_abort raises FrozenInstanceError on write.

        Mutation check: remove frozen=True from SessionProtectionConfig → assignment
        silently succeeds, session abort policy becomes mutable across callers.
        """
        from dataclasses import FrozenInstanceError

        from amplifier_module_provider_github_copilot.config._sdk_protection import (
            SessionProtectionConfig,
        )

        config = SessionProtectionConfig()
        with pytest.raises(FrozenInstanceError):
            config.explicit_abort = False  # type: ignore[misc]

    def test_session_protection_config_abort_timeout_is_immutable(self) -> None:
        """frozen=True — SessionProtectionConfig.abort_timeout_seconds raises FrozenInstanceError.

        Mutation check: remove frozen=True → assignment silently succeeds.
        """
        from dataclasses import FrozenInstanceError

        from amplifier_module_provider_github_copilot.config._sdk_protection import (
            SessionProtectionConfig,
        )

        config = SessionProtectionConfig()
        with pytest.raises(FrozenInstanceError):
            config.abort_timeout_seconds = 0.0  # type: ignore[misc]

    def test_session_protection_config_explicit_abort_is_strict_bool(self) -> None:
        """SessionProtectionConfig.explicit_abort must be exactly bool."""
        from amplifier_module_provider_github_copilot.config._sdk_protection import (
            SessionProtectionConfig,
        )

        config = SessionProtectionConfig()
        assert type(config.explicit_abort) is bool, (
            f"SessionProtectionConfig.explicit_abort must be exactly bool, "
            f"got {type(config.explicit_abort).__name__!r}"
        )
