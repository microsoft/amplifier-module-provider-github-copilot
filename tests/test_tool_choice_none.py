"""tool_choice="none" offers no tools to the SDK (text-only finalization turn).

Contract: provider-protocol:complete:MUST:16
Contract: deny-destroy:ToolSuppression:MUST:3
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from amplifier_core import ChatRequest
from amplifier_core.message_models import Message, ToolCallBlock, ToolSpec

from amplifier_module_provider_github_copilot.request_adapter import convert_chat_request
from tests._sdk_version_gate import require_sdk

require_sdk()

_TOOL = ToolSpec(
    name="bash",
    description="Run a command.",
    parameters={"type": "object", "properties": {"command": {"type": "string"}}},
)
_CALL = ToolCallBlock(id="c1", name="bash", input={"command": "echo hi"})
_HISTORY = [
    Message(role="user", content="Run echo hi"),
    Message(role="assistant", content=[_CALL]),
    Message(role="tool", tool_call_id="c1", content="hi-output"),
]


def _request(choice: Any) -> ChatRequest:
    return ChatRequest(model="test-model", messages=_HISTORY, tools=[_TOOL], tool_choice=choice)


class TestToolChoiceNone:
    @pytest.mark.parametrize("choice", ["none", {"type": "none"}])
    def test_none_offers_no_tools_but_keeps_history(self, choice: Any) -> None:
        out = convert_chat_request(_request(choice))

        assert out.tools == []
        assert "name=bash" in out.prompt
        assert "hi-output" in out.prompt

    @pytest.mark.parametrize("choice", [None, "auto", "required", {"type": "tool", "name": "bash"}])
    def test_other_choices_keep_tools(self, choice: Any) -> None:
        out = convert_chat_request(_request(choice))

        assert [t.name for t in out.tools] == ["bash"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("choice", ["none", {"type": "none"}])
    async def test_empty_allowlist_reaches_the_sdk_wire(self, choice: Any, tmp_path: Path) -> None:
        """session.create carries tools.availableTools == [] (never omitted).

        An omitted allowlist would enable the SDK built-ins; an explicit empty
        one enables none.
        """
        from tests.test_image_passthrough import (  # pyright: ignore[reportPrivateUsage]
            _real_sdk_provider,
        )

        provider, peer = _real_sdk_provider(tmp_path, ["done"])
        await provider.complete(_request(choice))

        creates = [m["params"] for m in peer.messages if m["method"] == "session.create"]
        assert creates, "no session.create reached the SDK wire"
        assert creates[0]["tools"]["availableTools"] == []
