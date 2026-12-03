"""ChatRequest.timeout is the per-call deadline.

Contract: provider-protocol:complete:MUST:18
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from amplifier_core import ChatRequest
from amplifier_core.message_models import Message

from amplifier_module_provider_github_copilot._compat import ConfigurationError
from amplifier_module_provider_github_copilot.error_translation import LLMError
from tests._sdk_version_gate import require_sdk

require_sdk()


def _request(timeout: Any) -> ChatRequest:
    fields: dict[str, Any] = {
        "model": "auto",
        "messages": [Message(role="user", content="hi")],
        "timeout": timeout,
    }
    return ChatRequest(**fields)


@pytest.mark.asyncio
async def test_request_timeout_beats_the_provider_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_image_passthrough import (  # pyright: ignore[reportPrivateUsage]
        _real_sdk_provider,
    )

    provider, peer = _real_sdk_provider(tmp_path, [])
    original = peer.request

    async def request(method: str, params: dict[str, Any], **kwargs: Any) -> Any:
        if method == "session.send":
            return {"messageId": "acknowledged-but-no-idle"}
        return await original(method, params, **kwargs)

    monkeypatch.setattr(peer, "request", request)
    # Without the fix the stall lasts the provider-level deadline (20 s).
    started = time.monotonic()
    with pytest.raises(LLMError) as raised:
        await provider.complete(_request(0.02), _timeout_seconds=20)

    assert type(raised.value).__name__ == "LLMTimeoutError"
    assert time.monotonic() - started < 10


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan")])
async def test_unusable_timeout_is_rejected_before_any_sdk_work(
    tmp_path: Path, bad: float
) -> None:
    from tests.test_image_passthrough import (  # pyright: ignore[reportPrivateUsage]
        _real_sdk_provider,
    )

    provider, peer = _real_sdk_provider(tmp_path, ["done"])

    with pytest.raises(ConfigurationError):
        await provider.complete(_request(bad))

    assert not peer.messages
