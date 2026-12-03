"""Public complete() kwargs: model=, reasoning_effort=, extended_thinking=.

Contract: provider-protocol:complete:MUST:17
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from amplifier_core import ChatRequest
from amplifier_core.message_models import Message

from amplifier_module_provider_github_copilot.request_adapter import convert_chat_request
from tests._sdk_version_gate import require_sdk

require_sdk()


def _request(**fields: Any) -> ChatRequest:
    fields.setdefault("model", None)
    return ChatRequest(messages=[Message(role="user", content="hi")], **fields)  # type: ignore[arg-type]


class TestPublicKwargs:
    def test_kwargs_fill_what_the_request_leaves_empty(self) -> None:
        out = convert_chat_request(
            _request(),
            default_model="auto",
            options={"model": "claude-sonnet-5.5", "reasoning_effort": "high"},
        )

        assert out.model == "claude-sonnet-5.5"
        assert out.reasoning_effort == "high"

    def test_typed_request_fields_win_over_kwargs(self) -> None:
        out = convert_chat_request(
            _request(model="typed-model", reasoning_effort="low"),
            default_model="auto",
            options={"model": "kwarg-model", "reasoning_effort": "high"},
        )

        assert out.model == "typed-model"
        assert out.reasoning_effort == "low"

    @pytest.mark.parametrize(
        "options,expected",
        [
            ({"extended_thinking": True}, None),
            ({"extended_thinking": False}, None),
            ({"extended_thinking": True, "reasoning_effort": "high"}, "high"),
        ],
    )
    def test_extended_thinking_never_sets_an_effort(
        self, options: dict[str, Any], expected: str | None
    ) -> None:
        out = convert_chat_request(_request(), default_model="auto", options=options)

        assert out.reasoning_effort == expected

    @pytest.mark.asyncio
    async def test_kwargs_reach_the_sdk_wire(self, tmp_path: Path) -> None:
        from tests.test_image_passthrough import (  # pyright: ignore[reportPrivateUsage]
            _real_sdk_provider,
        )

        provider, peer = _real_sdk_provider(tmp_path, ["done"])
        await provider.complete(_request(), model="claude-sonnet-5.5")

        creates = [m["params"] for m in peer.messages if m["method"] == "session.create"]
        assert creates[0]["model"] == "claude-sonnet-5.5"
