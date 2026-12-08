"""ChatRequest.response_format: JSON schema reaches the SDK; otherwise degraded.

Contract: provider-protocol:complete:MUST:19
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from amplifier_core import (
    ChatRequest,
    ResponseFormatJson,
    ResponseFormatJsonSchema,
    ResponseFormatText,
)
from amplifier_core.message_models import (
    Message,
)

from tests._sdk_version_gate import require_sdk

require_sdk()

_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def _request(response_format: Any) -> ChatRequest:
    fields: dict[str, Any] = {
        "model": "auto",
        "messages": [Message(role="user", content="hi")],
        "response_format": response_format,
    }
    return ChatRequest(**fields)


def _sends(peer: Any) -> list[dict[str, Any]]:
    return [m["params"] for m in peer.messages if m["method"] == "session.send"]


@pytest.mark.asyncio
async def test_json_schema_is_enforced_through_the_sdk_send(tmp_path: Path) -> None:
    from tests.test_image_passthrough import (  # pyright: ignore[reportPrivateUsage]
        _real_sdk_provider,
    )

    provider, peer = _real_sdk_provider(tmp_path, ['{"answer": "x"}'])
    response = await provider.complete(_request(ResponseFormatJsonSchema(json_schema=_SCHEMA)))

    assert _sends(peer)[0]["responseFormat"]["jsonSchema"]["schema"] == _SCHEMA
    assert response.degradation is None


@pytest.mark.asyncio
async def test_json_object_mode_cannot_be_enforced_and_is_marked(tmp_path: Path) -> None:
    from tests.test_image_passthrough import (  # pyright: ignore[reportPrivateUsage]
        _real_sdk_provider,
    )

    provider, peer = _real_sdk_provider(tmp_path, ["{}"])
    response = await provider.complete(_request(ResponseFormatJson()))

    assert "responseFormat" not in _sends(peer)[0]
    assert response.degradation is not None
    assert (response.degradation.requested, response.degradation.actual) == ("json", "text")


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", [None, ResponseFormatText()])
async def test_text_or_unset_format_changes_nothing(tmp_path: Path, response_format: Any) -> None:
    from tests.test_image_passthrough import (  # pyright: ignore[reportPrivateUsage]
        _real_sdk_provider,
    )

    provider, peer = _real_sdk_provider(tmp_path, ["hi"])
    response = await provider.complete(_request(response_format))

    assert "responseFormat" not in _sends(peer)[0]
    assert response.degradation is None


def test_json_schema_without_a_schema_is_degraded_not_silently_dropped() -> None:
    from types import SimpleNamespace

    from amplifier_module_provider_github_copilot.request_adapter import response_format_plan

    request = SimpleNamespace(response_format=SimpleNamespace(type="json_schema", json_schema={}))
    schema, degradation = response_format_plan(request)

    assert schema is None
    assert degradation is not None
    assert (degradation.requested, degradation.actual) == ("json_schema (empty)", "text")
