"""Tests for metered cost: SDK usage -> Usage.cost_usd -> ``session.cost`` channel.

Contract: streaming-contract:usage:MUST:6, observability:Cost:MUST:1,2,3
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from amplifier_core import ModuleCoordinator
from amplifier_core.llm_errors import AbortError, ConfigurationError, LLMError

from amplifier_module_provider_github_copilot.config._policy import load_billing_config
from amplifier_module_provider_github_copilot.sdk_adapter.event_helpers import (
    extract_usage_data,
)
from amplifier_module_provider_github_copilot.session_cost import SessionCost
from amplifier_module_provider_github_copilot.streaming import (
    DomainEvent,
    DomainEventType,
    StreamingAccumulator,
)
from tests.fixtures.sdk_mocks import (
    MockSDKSession,
    SessionEvent,
    SessionEventData,
    SessionEventType,
    error_event,
    idle_event,
    text_delta_event,
)

NANO_AIU = 4_200_000_000  # 4.2 AI credits


def _usage_dict(status: str | None, nano: int | None = NANO_AIU) -> dict[str, Any]:
    data: dict[str, Any] = {"input_tokens": 10, "output_tokens": 5, "cost": 1.5}
    if status is not None:
        data["ai_credits_status"] = status
    if nano is not None:
        data["copilot_usage"] = {"total_nano_aiu": nano}
    return {"data": data}


class TestBillingPolicy:
    """Contract: streaming-contract:usage:MUST:6"""

    def test_converts_nano_aiu_exactly_at_list_price(self) -> None:
        policy = load_billing_config()
        assert policy.credits(Decimal(NANO_AIU)) == Decimal("4.2")
        assert policy.usd(Decimal(NANO_AIU)) == Decimal("0.042")


class TestExtractMeteredCost:
    """Contract: streaming-contract:usage:MUST:6"""

    def test_complete_status_yields_amount_and_multiplier(self) -> None:
        usage = extract_usage_data(_usage_dict("complete"))
        assert usage is not None
        assert usage["total_nano_aiu"] == Decimal(NANO_AIU)
        assert usage["premium_request_multiplier"] == 1.5

    @pytest.mark.parametrize("status", ["partial", "unavailable", None])
    def test_incomplete_status_is_unknown_not_zero(self, status: str | None) -> None:
        usage = extract_usage_data(_usage_dict(status))
        assert usage is not None
        assert usage["total_nano_aiu"] is None

    @pytest.mark.parametrize("nano", [float("nan"), float("inf"), -5])
    def test_unusable_amount_is_unknown_not_money(self, nano: Any) -> None:
        usage = extract_usage_data(_usage_dict("complete", nano))
        assert usage is not None
        assert usage["total_nano_aiu"] is None

    def test_sdk_object_event_with_enum_status(self) -> None:
        from enum import Enum

        class Status(Enum):
            COMPLETE = "complete"

        event = SessionEvent(
            type=SessionEventType.ASSISTANT_USAGE,
            data=SessionEventData(
                input_tokens=10,
                output_tokens=5,
                ai_credits_status=Status.COMPLETE,  # type: ignore[arg-type]
                copilot_usage=SimpleNamespace(total_nano_aiu=float(NANO_AIU)),
                cost=2.0,
            ),
        )
        usage = extract_usage_data(event)
        assert usage is not None
        assert usage["total_nano_aiu"] == Decimal(NANO_AIU)
        assert usage["premium_request_multiplier"] == 2.0


class TestUsageCostAndExtras:
    """Contract: streaming-contract:usage:MUST:6"""

    def _response_usage(self, status: str | None) -> Any:
        usage = extract_usage_data(_usage_dict(status))
        acc = StreamingAccumulator()
        acc.usage = usage
        response = acc.to_chat_response()
        assert response.usage is not None
        return response.usage

    def test_complete_call_reports_exact_decimal_cost(self) -> None:
        usage = self._response_usage("complete")
        assert usage.cost_usd == Decimal("0.042")
        assert usage.ai_credits == "4.2"
        assert usage.premium_request_multiplier == 1.5

    def test_unmetered_call_has_no_cost(self) -> None:
        usage = self._response_usage("unavailable")
        assert usage.cost_usd is None
        assert "ai_credits" not in usage.model_dump()


class TestSessionCost:
    """Contract: observability:Cost:MUST:2,3"""

    def test_no_calls_means_no_contribution(self) -> None:
        assert SessionCost().contribution() is None

    def test_sums_known_costs_exactly(self) -> None:
        total = SessionCost()
        total.add(Decimal("0.1"))
        total.add(Decimal("0.2"))
        assert total.contribution() == {"cost_usd": "0.3"}

    def test_unknown_call_makes_total_unknown(self) -> None:
        total = SessionCost()
        total.add(Decimal("0.1"))
        total.add(None)
        assert total.contribution() == {"cost_usd": None}


class _MeteredUsageSession(MockSDKSession):
    """Fires one metered ``assistant.usage`` event, then ``session.idle``."""

    nano_aiu: float = float(NANO_AIU)
    status: str = "complete"

    async def send(self, prompt: str, **_: Any) -> str:
        usage = SessionEvent(
            type=SessionEventType.ASSISTANT_USAGE,
            data=SessionEventData(
                input_tokens=10,
                output_tokens=5,
                ai_credits_status=self.status,  # type: ignore[arg-type]
                copilot_usage=SimpleNamespace(total_nano_aiu=self.nano_aiu),
                cost=1.0,
            ),
        )
        for event in (usage, idle_event()):
            for handler in self._handlers:
                handler(event)
        return "message-id"


def _provider_and_request(
    session_class: Any, coordinator: Any, total: SessionCost
) -> tuple[Any, Any]:
    from amplifier_module_provider_github_copilot.provider import GitHubCopilotProvider
    from tests.fixtures.sdk_mocks import MockCopilotClientWrapper

    provider = GitHubCopilotProvider(
        config={},
        coordinator=coordinator,
        client=MockCopilotClientWrapper(session_class=session_class),  # type: ignore[arg-type]
        add_cost=total.add,
    )
    request = MagicMock(
        messages=[MagicMock(role="user", content="hi")],
        model="gpt-4o",
        tools=None,
        attachments=None,
        max_output_tokens=None,
        reasoning_effort=None,
        context_tier=None,
    )
    return provider, request


class TestCompleteReportsCost:
    """Contract: observability:Cost:MUST:1,2"""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "nano", "expected"),
        [
            ("complete", float(NANO_AIU), Decimal("0.042")),
            ("complete", 0.0, Decimal("0")),
            ("unavailable", 0.0, None),
        ],
    )
    async def test_call_cost_reaches_response_event_and_session_total(
        self, status: str, nano: float, expected: Decimal | None
    ) -> None:
        session_class = type(
            "Session", (_MeteredUsageSession,), {"nano_aiu": nano, "status": status}
        )
        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(session_class, coordinator, total)

        response = await provider.complete(request)

        assert response.usage is not None
        assert response.usage.cost_usd == expected
        emitted = [
            c.args[1]["usage"]
            for c in coordinator.hooks.emit.call_args_list
            if c.args[0] == "llm:response"
        ]
        reported = [u["cost_usd"] for u in emitted]
        assert [None if c is None else Decimal(c) for c in reported] == [expected]
        contribution = total.contribution()
        assert contribution is not None
        total_cost = contribution["cost_usd"]
        assert (None if total_cost is None else Decimal(total_cost)) == expected


class TestFailedCallCost:
    """Contract: observability:Cost:MUST:3

    A call that fails after the runtime began producing output is billed without
    a usage report, so the session total becomes unknown. A call rejected before
    any output is unbilled and leaves the total untouched.
    """

    @staticmethod
    def _provider(session_class: Any) -> tuple[Any, Any, SessionCost]:
        total = SessionCost()
        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        provider, request = _provider_and_request(session_class, coordinator, total)
        return provider, request, total

    @pytest.mark.asyncio
    async def test_error_after_output_makes_total_unknown(self) -> None:
        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                for event in (text_delta_event("partial"), error_event("boom")):
                    for handler in self._handlers:
                        handler(event)
                return "message-id"

        provider, request, total = self._provider(Session)
        total.add(Decimal("0.01"))

        with pytest.raises(LLMError):
            await provider.complete(request)

        assert total.contribution() == {"cost_usd": None}

    @pytest.mark.asyncio
    async def test_tool_request_then_error_makes_total_unknown(self) -> None:
        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                tool_request = SessionEvent(
                    type=SessionEventType.ASSISTANT_MESSAGE,
                    data=SessionEventData(
                        tool_requests=[{"tool_call_id": "c1", "name": "t", "arguments": {}}]
                    ),
                )
                for event in (tool_request, error_event("boom")):
                    for handler in self._handlers:
                        handler(event)
                return "message-id"

        provider, request, total = self._provider(Session)
        total.add(Decimal("0.01"))

        with pytest.raises(LLMError):
            await provider.complete(request)

        assert total.contribution() == {"cost_usd": None}

    @pytest.mark.asyncio
    async def test_error_before_output_keeps_known_total(self) -> None:
        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                for handler in self._handlers:
                    handler(error_event("boom"))
                return "message-id"

        provider, request, total = self._provider(Session)
        total.add(Decimal("0.01"))

        with pytest.raises(LLMError):
            await provider.complete(request)

        assert total.contribution() == {"cost_usd": "0.01"}

    @pytest.mark.asyncio
    async def test_cancel_after_output_makes_total_unknown_and_still_aborts(self) -> None:
        streaming = asyncio.Event()

        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                for handler in self._handlers:
                    handler(text_delta_event("partial"))
                streaming.set()
                return "message-id"

        provider, request, total = self._provider(Session)
        total.add(Decimal("0.01"))

        call = asyncio.create_task(provider.complete(request))
        await streaming.wait()
        call.cancel()

        with pytest.raises(AbortError):
            await call

        assert total.contribution() == {"cost_usd": None}


class TestDiscardedFakeToolAttemptCost:
    """Contract: observability:Cost:MUST:3"""

    @pytest.mark.asyncio
    async def test_discarded_attempt_is_added_to_session_total(self) -> None:
        attempts = 0

        class Session(_MeteredUsageSession):
            async def send(self, prompt: str, **_: Any) -> str:
                nonlocal attempts
                attempts += 1
                text = "Use [Tool Call: read_file] now" if attempts == 1 else "done"
                for handler in self._handlers:
                    handler(text_delta_event(text))
                return await super().send(prompt)

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)
        request.tools = [{"name": "read_file", "description": "Read file"}]

        await provider.complete(request)

        assert attempts == 2
        assert total.contribution() == {"cost_usd": str(2 * Decimal("0.042"))}


def _response_costs(coordinator: Any) -> list[str | None]:
    return [
        c.args[1]["usage"]["cost_usd"]
        for c in coordinator.hooks.emit.call_args_list
        if c.args[0] == "llm:response"
    ]


class TestResponseEventCarriesWholeCallCost:
    """Contract: observability:Cost:MUST:4

    The llm:response cost is what session.cost gained for the call, so a replay of
    llm:response events equals the session total.
    """

    @pytest.mark.asyncio
    async def test_discarded_attempt_cost_is_in_the_response_event(self) -> None:
        attempts = 0

        class Session(_MeteredUsageSession):
            async def send(self, prompt: str, **_: Any) -> str:
                nonlocal attempts
                attempts += 1
                text = "Use [Tool Call: read_file] now" if attempts == 1 else "done"
                for handler in self._handlers:
                    handler(text_delta_event(text))
                return await super().send(prompt)

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)
        request.tools = [{"name": "read_file", "description": "Read file"}]

        await provider.complete(request)

        assert _response_costs(coordinator) == [str(2 * Decimal("0.042"))]
        assert total.contribution() == {"cost_usd": _response_costs(coordinator)[0]}

    @pytest.mark.asyncio
    async def test_retry_after_billed_failure_makes_the_response_cost_unknown(self) -> None:
        from amplifier_core.llm_errors import NetworkError

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(_MeteredUsageSession, coordinator, total)
        real = provider._execute_sdk_completion  # pyright: ignore[reportPrivateUsage]
        calls = 0

        async def flaky(**kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            if calls > 1:
                await real(**kwargs)
                return
            kwargs["accumulator"].add(
                DomainEvent(
                    type=DomainEventType.CONTENT_DELTA,
                    data={"text": "partial"},
                    block_type="TEXT",
                )
            )
            raise NetworkError("reset", provider="p", retryable=True)

        provider._execute_sdk_completion = flaky  # pyright: ignore[reportPrivateUsage]
        provider._calculate_retry_delay = lambda *_: 0.0  # type: ignore[method-assign]  # pyright: ignore[reportPrivateUsage]

        await provider.complete(request)

        assert calls == 2
        assert _response_costs(coordinator) == [None]
        assert total.contribution() == {"cost_usd": None}


class TestMeteredAttemptIsAlwaysCharged:
    """Contract: observability:Cost:MUST:5, streaming-contract:usage:MUST:7

    One send can bill several runtime API calls (the runtime re-asks on its own
    when a response is cut off by the output limit), and a metered attempt is
    charged even when it later fails.
    """

    @pytest.mark.asyncio
    async def test_every_usage_payload_of_one_send_is_charged(self) -> None:
        class Session(_MeteredUsageSession):
            async def send(self, prompt: str, **_: Any) -> str:
                for output_tokens in (256, 146):
                    usage = SessionEvent(
                        type=SessionEventType.ASSISTANT_USAGE,
                        data=SessionEventData(
                            input_tokens=965,
                            output_tokens=output_tokens,
                            ai_credits_status="complete",  # type: ignore[arg-type]
                            copilot_usage=SimpleNamespace(total_nano_aiu=float(NANO_AIU)),
                        ),
                    )
                    for handler in self._handlers:
                        handler(usage)
                return await super().send(prompt)

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)

        response = await provider.complete(request)

        # super().send adds a third metered payload; tokens come from the last one.
        expected = str(3 * Decimal("0.042"))
        assert response.usage is not None
        assert response.usage.cost_usd == Decimal(expected)
        assert _response_costs(coordinator) == [expected]
        assert total.contribution() == {"cost_usd": expected}

    @pytest.mark.asyncio
    async def test_unmetered_payload_among_metered_makes_the_cost_unknown(self) -> None:
        class Session(_MeteredUsageSession):
            async def send(self, prompt: str, **_: Any) -> str:
                partial = SessionEvent(
                    type=SessionEventType.ASSISTANT_USAGE,
                    data=SessionEventData(
                        input_tokens=10,
                        output_tokens=5,
                        ai_credits_status="partial",  # type: ignore[arg-type]
                    ),
                )
                for handler in self._handlers:
                    handler(partial)
                return await super().send(prompt)

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)

        await provider.complete(request)

        assert _response_costs(coordinator) == [None]
        assert total.contribution() == {"cost_usd": None}

    @pytest.mark.asyncio
    async def test_usage_is_charged_when_send_itself_raises(self) -> None:
        class Session(_MeteredUsageSession):
            async def send(self, prompt: str, **_: Any) -> str:
                await super().send(prompt)
                raise ConfigurationError("rejected", provider="p")

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)

        with pytest.raises(ConfigurationError):
            await provider.complete(request)

        assert total.contribution() == {"cost_usd": str(Decimal("0.042"))}

    @pytest.mark.asyncio
    async def test_metered_attempt_that_then_errors_is_charged(self) -> None:
        sends = 0

        class Session(_MeteredUsageSession):
            async def send(self, prompt: str, **_: Any) -> str:
                nonlocal sends
                sends += 1
                usage = SessionEvent(
                    type=SessionEventType.ASSISTANT_USAGE,
                    data=SessionEventData(
                        input_tokens=10,
                        output_tokens=5,
                        ai_credits_status="complete",  # type: ignore[arg-type]
                        copilot_usage=SimpleNamespace(total_nano_aiu=float(NANO_AIU)),
                    ),
                )
                for event in (usage, error_event("boom")):
                    for handler in self._handlers:
                        handler(event)
                return "message-id"

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)
        provider._calculate_retry_delay = lambda *_: 0.0  # type: ignore[method-assign]  # pyright: ignore[reportPrivateUsage]

        with pytest.raises(LLMError):  # noqa: B017, PT011 - any provider error type
            await provider.complete(request)

        assert sends >= 1
        assert total.contribution() == {"cost_usd": str(sends * Decimal("0.042"))}


def _total_usd(total: SessionCost) -> Decimal:
    contribution = total.contribution()
    assert contribution is not None
    cost = contribution["cost_usd"]
    assert cost is not None
    return Decimal(cost)


class TestUsageHasOneOwner:
    """Contract: streaming-contract:usage:MUST:7

    The router's usage holder is the only source of the attempt's usage. A usage
    payload that is also queued must never replace the merged total, whichever
    way the attempt ends and however late the payload arrives. Runs with the real
    SDK event object and with the plain-dict shape the event translation accepts.
    """

    @pytest.fixture(params=["sdk-object", "dict"], autouse=True)
    def _shape(self, request: pytest.FixtureRequest) -> None:
        self.shape: str = request.param

    def _usage(self, nano: float) -> Any:
        payload = {
            "model": "claude-sonnet-4.5",
            "inputTokens": 10,
            "outputTokens": 5,
            "aiCreditsStatus": "complete",
            "copilotUsage": {"totalNanoAiu": nano, "tokenDetails": []},
        }
        if self.shape == "dict":
            return {
                "type": "assistant.usage",
                "data": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "ai_credits_status": "complete",
                    "copilot_usage": {"total_nano_aiu": nano},
                },
            }
        from copilot.session_events import session_event_from_dict

        return session_event_from_dict(
            {
                "id": "00000000-0000-0000-0000-000000000001",
                "timestamp": "2026-01-01T00:00:00Z",
                "type": "assistant.usage",
                "data": payload,
            }
        )

    def _fire(self, session: Any, *events: Any) -> None:
        for event in events:
            for handler in session._handlers:  # pyright: ignore[reportPrivateUsage]
                handler(event)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("late", [False, True], ids=["before-idle", "after-idle"])
    async def test_success_total_is_the_sum(self, late: bool) -> None:
        owner = self

        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                owner._fire(self, owner._usage(1e9), text_delta_event("hi"))
                if late:
                    owner._fire(self, idle_event())
                    asyncio.get_running_loop().call_soon(owner._fire, self, owner._usage(2e9))
                else:
                    owner._fire(self, owner._usage(2e9), idle_event())
                return "message-id"

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)

        response = await provider.complete(request)

        assert response.usage is not None
        assert response.usage.cost_usd == Decimal("0.03")
        assert _total_usd(total) == Decimal("0.03")

    @pytest.mark.asyncio
    async def test_error_exit_total_is_the_sum(self) -> None:
        owner = self
        sends = 0

        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                nonlocal sends
                sends += 1
                owner._fire(self, owner._usage(1e9), owner._usage(2e9), error_event("boom"))
                return "message-id"

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)
        provider._calculate_retry_delay = lambda *_: 0.0  # type: ignore[method-assign]  # pyright: ignore[reportPrivateUsage]

        with pytest.raises(LLMError):
            await provider.complete(request)

        assert sends >= 1
        assert _total_usd(total) == sends * Decimal("0.03")

    @pytest.mark.asyncio
    async def test_cancel_exit_total_is_the_sum(self) -> None:
        sent = asyncio.Event()
        owner = self

        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                owner._fire(self, owner._usage(1e9), owner._usage(2e9), text_delta_event("hi"))
                sent.set()
                return "message-id"

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)

        call = asyncio.create_task(provider.complete(request))
        await sent.wait()
        call.cancel()
        with pytest.raises(AbortError):
            await call

        # Output without a usage report would make the total unknown; both reports
        # arrived, so the total is the exact sum.
        assert _total_usd(total) == Decimal("0.03")


class TestFinalCallTruthInTheResponse:
    """Contract: streaming-contract:usage:MUST:7, FinishReason:MUST:7,
    observability:Cost:MUST:4,6, observability:Events:MUST:8
    """

    @staticmethod
    def _usage(out: int, reasoning: int | None, inp: int, nano: float, reason: str | None) -> Any:
        return SessionEvent(
            type=SessionEventType.ASSISTANT_USAGE,
            data=SessionEventData(
                input_tokens=inp,
                output_tokens=out,
                reasoning_tokens=reasoning,
                finish_reason=reason,
                ai_credits_status="complete",  # type: ignore[arg-type]
                copilot_usage=SimpleNamespace(total_nano_aiu=nano),
            ),
        )

    def test_merge_sums_generated_tokens_and_keeps_the_last_input(self) -> None:
        from amplifier_module_provider_github_copilot.streaming import merge_usage_events

        first = {"input_tokens": 147, "output_tokens": 256, "reasoning_tokens": 256}
        last = {"input_tokens": 420, "output_tokens": 0, "reasoning_tokens": None}

        merged = merge_usage_events([first, last])

        assert (merged["input_tokens"], merged["output_tokens"]) == (420, 256)
        assert (merged["reasoning_tokens"], merged["total_tokens"]) == (256, 676)

    def test_merge_leaves_reasoning_unknown_when_no_call_reports_it(self) -> None:
        from amplifier_module_provider_github_copilot.streaming import merge_usage_events

        merged = merge_usage_events(
            [
                {"input_tokens": 1, "output_tokens": 2, "reasoning_tokens": None},
                {"input_tokens": 1, "output_tokens": 3, "reasoning_tokens": None},
            ]
        )

        assert merged["reasoning_tokens"] is None
        assert merged["output_tokens"] == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["length", "content_filter"])
    async def test_empty_answer_reports_the_runtime_reason_not_stop(self, reason: str) -> None:
        usage = self._usage(0, None, 420, float(NANO_AIU), reason)

        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                for event in (usage, idle_event()):
                    for handler in self._handlers:
                        handler(event)
                return "message-id"

        provider, request = _provider_and_request(Session, MagicMock(), SessionCost())

        response = await provider.complete(request)

        assert response.finish_reason == reason

    @pytest.mark.asyncio
    async def test_a_normal_stop_stays_stop(self) -> None:
        usage = self._usage(5, None, 10, float(NANO_AIU), "stop")

        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                for event in (text_delta_event("ok"), usage, idle_event()):
                    for handler in self._handlers:
                        handler(event)
                return "message-id"

        provider, request = _provider_and_request(Session, MagicMock(), SessionCost())

        assert (await provider.complete(request)).finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_response_and_event_carry_reasoning_tokens_and_the_call_total(self) -> None:
        attempts = 0

        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                nonlocal attempts
                attempts += 1
                text = "Use [Tool Call: read_file] now" if attempts == 1 else "done"
                events = (
                    text_delta_event(text),
                    TestFinalCallTruthInTheResponse._usage(7, 3, 10, float(NANO_AIU), "stop"),
                    idle_event(),
                )
                for event in events:
                    for handler in self._handlers:
                        handler(event)
                return "message-id"

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        total = SessionCost()
        provider, request = _provider_and_request(Session, coordinator, total)
        request.tools = [{"name": "read_file", "description": "Read file"}]

        response = await provider.complete(request)

        both = Decimal("0.042") * 2
        assert response.usage is not None
        assert response.usage.cost_usd == both
        assert response.usage.reasoning_tokens == 3
        emitted = [
            c.args[1]["usage"]
            for c in coordinator.hooks.emit.call_args_list
            if c.args[0] == "llm:response"
        ]
        assert emitted[0]["reasoning_tokens"] == 3
        assert emitted[0]["cost_usd"] == str(both)

    @pytest.mark.asyncio
    async def test_error_response_event_carries_the_call_cost(self) -> None:
        class Session(_MeteredUsageSession):
            async def send(self, prompt: str, **_: Any) -> str:
                await super().send(prompt)
                raise ConfigurationError("rejected", provider="p")

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        provider, request = _provider_and_request(Session, coordinator, SessionCost())

        with pytest.raises(ConfigurationError):
            await provider.complete(request)

        assert _response_costs(coordinator) == [str(Decimal("0.042"))]

    @pytest.mark.asyncio
    async def test_error_response_event_cost_is_null_when_nothing_was_billed(self) -> None:
        class Session(MockSDKSession):
            async def send(self, prompt: str, **_: Any) -> str:
                for handler in self._handlers:
                    handler(error_event("boom"))
                return "message-id"

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()
        provider, request = _provider_and_request(Session, coordinator, SessionCost())
        provider._calculate_retry_delay = lambda *_: 0.0  # type: ignore[method-assign]  # pyright: ignore[reportPrivateUsage]

        with pytest.raises(LLMError):
            await provider.complete(request)

        assert _response_costs(coordinator) == [None]

    @pytest.mark.asyncio
    async def test_automatic_error_response_carries_the_call_cost(self) -> None:
        from amplifier_module_provider_github_copilot.observability import llm_lifecycle

        coordinator = MagicMock()
        coordinator.hooks.emit = AsyncMock()

        with pytest.raises(asyncio.CancelledError):
            async with llm_lifecycle(coordinator, "m") as ctx:
                ctx.cost_total = lambda: Decimal("0.042")
                await ctx.emit_request(
                    message_count=1,
                    tool_count=0,
                    streaming=True,
                    timeout=None,
                    request_id="r",
                )
                raise asyncio.CancelledError

        assert _response_costs(coordinator) == [str(Decimal("0.042"))]

    def test_usage_with_only_a_finish_reason_is_kept(self) -> None:
        from amplifier_module_provider_github_copilot.sdk_adapter.event_helpers import (
            extract_usage_data,
        )

        event = SessionEvent(
            type=SessionEventType.ASSISTANT_USAGE,
            data=SessionEventData(finish_reason="content_filter"),
        )

        extracted = extract_usage_data(event)

        assert extracted is not None
        assert extracted["finish_reason"] == "content_filter"


class TestMountRegistersSessionCost:
    """Contract: observability:Cost:MUST:2"""

    @pytest.mark.asyncio
    async def test_two_mounts_do_not_double_count(self) -> None:
        """The kernel mounts twice per session and appends contributors; only the
        provider that serves calls may report data.
        """
        import amplifier_module_provider_github_copilot as module

        coordinator = MagicMock(spec=ModuleCoordinator)
        coordinator.mount = AsyncMock()
        add_costs: list[Any] = []

        def make_provider(*_: Any, add_cost: Any, **__: Any) -> MagicMock:
            add_costs.append(add_cost)
            return MagicMock(name="provider")

        with (
            patch.object(module, "GitHubCopilotProvider", side_effect=make_provider),
            patch.object(module, "_acquire_shared_client", AsyncMock()),
            patch.object(module, "_release_shared_client", AsyncMock()),
        ):
            await module.mount(coordinator)
            await module.mount(coordinator)

        registrations = coordinator.register_contributor.call_args_list
        assert [c.args[:2] for c in registrations] == [
            ("session.cost", "provider-github-copilot")
        ] * 2

        add_costs[1](Decimal("0.042"))  # only the second mount's provider serves calls
        contributions = [c.args[2]() for c in registrations]
        assert [c for c in contributions if c is not None] == [{"cost_usd": "0.042"}]
