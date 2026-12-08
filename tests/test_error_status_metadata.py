"""Translated errors carry HTTP status and retry metadata; 403 is distinct from 401.

Contract: error-hierarchy:Translation:MUST:4
"""

from __future__ import annotations

from uuid import UUID

import pytest
from amplifier_core.llm_errors import (
    AccessDeniedError,
    AuthenticationError,
    ConfigurationError,
    ContextLengthError,
    LLMTimeoutError,
    NotFoundError,
    ProviderUnavailableError,
    RateLimitError,
)

from amplifier_module_provider_github_copilot.error_translation import (
    load_error_config,
    translate_sdk_error,
)


class _CarriesMetadata(Exception):
    def __init__(self, message: str, *, status_code: object, retry_after: object) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


@pytest.mark.parametrize(
    "message,error_type,status",
    [
        ("request failed: 401 unauthorized", AuthenticationError, 401),
        ("request failed: 403 forbidden", AccessDeniedError, 403),
        ("request failed: 429 rate limit hit", RateLimitError, 429),
        ("CAPIError: 404 model not found", NotFoundError, 404),
        ("HTTP/1.1 403 Forbidden", AccessDeniedError, 403),
        ("CAPIError: 429 Too Many Requests from billing API; Retry after 15", RateLimitError, 429),
        ("JSON-RPC Error -32603: 429 Too Many Requests", RateLimitError, 429),
        ("model not found", NotFoundError, None),
        ("request failed with 401", AuthenticationError, 401),
        ("HTTP 401", AuthenticationError, 401),
        ("Request failed with status 401: Bad credentials", AuthenticationError, 401),
        ("401 Unauthorized", AuthenticationError, 401),
        ("HTTP 403 Forbidden: Resource not accessible", AccessDeniedError, 403),
        ("CAPIError: 404 Not Found", NotFoundError, 404),
        ("CAPIError: 429 Too Many Requests. Retry after 30 seconds", RateLimitError, 429),
        (
            "HTTP 429 Too Many Requests: request rate exceeds the limit; Retry after 15",
            RateLimitError,
            429,
        ),
    ],
)
def test_mapped_errors_carry_their_http_status(
    message: str, error_type: type[Exception], status: int | None
) -> None:
    error = translate_sdk_error(RuntimeError(message), load_error_config())

    assert type(error) is error_type
    assert error.status_code == status


@pytest.mark.parametrize(
    "message,error_type",
    [
        ("Output token limit 8192 exceeds the advertised maximum of 401", ConfigurationError),
        ("prompt is too long: 208468 tokens > 200000 maximum, limit 403", ContextLengthError),
        ("Timeout after 401 seconds waiting for session.idle", LLMTimeoutError),
        ("Request failed: 401ms waiting for stream", ProviderUnavailableError),
        ("internal error id=a401b7 while handling stream", ProviderUnavailableError),
        ("Request failed with 401 seconds elapsed waiting for session.idle", LLMTimeoutError),
    ],
)
def test_a_number_inside_other_text_is_not_an_http_status(
    message: str, error_type: type[Exception]
) -> None:
    error = translate_sdk_error(RuntimeError(message), load_error_config())

    assert type(error) is error_type
    assert error.status_code is None


@pytest.mark.parametrize(
    "message",
    [
        "Error: 429 prompt is too long: 208468 tokens > 200000 maximum",
        "CAPIError: 400 prompt is too long: 205666 tokens > 200000 maximum",
        "Execution failed: Error: Failed to get response from the AI model; retried 5 times "
        "(total retry wait time: 5.63 seconds) Last error: CAPIError: 400\n"
        "prompt is too long: 205666 tokens > 200000 maximum",
        "HTTP 429: context length exceeded",
    ],
)
def test_a_context_length_phrase_wins_over_a_status_in_the_message(message: str) -> None:
    error = translate_sdk_error(RuntimeError(message), load_error_config())

    assert type(error) is ContextLengthError
    assert error.retryable is False


def test_access_denied_still_counts_as_an_authentication_failure() -> None:
    error = translate_sdk_error(RuntimeError("403 permission denied"), load_error_config())

    assert isinstance(error, AuthenticationError)


def test_status_and_retry_after_on_the_exception_win() -> None:
    raised = _CarriesMetadata("429 rate limit, Retry after 5", status_code=503, retry_after=30)

    error = translate_sdk_error(raised, load_error_config())

    assert (error.status_code, error.retry_after) == (503, 30.0)


def test_message_retry_after_is_kept_when_the_exception_has_none() -> None:
    error = translate_sdk_error(RuntimeError("429 rate limit. Retry after 7"), load_error_config())

    assert error.retry_after == 7.0


@pytest.mark.parametrize("bad", [True, "403", 99, 700])
def test_unusable_carried_status_is_ignored(bad: object) -> None:
    raised = _CarriesMetadata("403 permission denied", status_code=bad, retry_after=None)

    assert translate_sdk_error(raised, load_error_config()).status_code == 403


@pytest.mark.parametrize("bad", [True, "5", float("nan"), -1])
def test_unusable_carried_retry_after_is_ignored(bad: object) -> None:
    raised = _CarriesMetadata("403 permission denied", status_code=None, retry_after=bad)

    assert translate_sdk_error(raised, load_error_config()).retry_after is None


def _route_session_error(data: object, *, image_request: bool = False) -> Exception:
    import asyncio

    from copilot._generated.session_events import SessionEvent, SessionEventType

    from amplifier_module_provider_github_copilot.event_router import EventRouter
    from amplifier_module_provider_github_copilot.sdk_adapter.tool_capture import ToolCaptureHandler
    from amplifier_module_provider_github_copilot.streaming import load_event_config

    errors: list[Exception] = []
    router = EventRouter(
        queue=asyncio.Queue(),
        idle_event=asyncio.Event(),
        error_holder=errors,
        usage_holder=[],
        capture_handler=ToolCaptureHandler(on_capture_complete=None),
        ttft_state={"checked": False, "start_time": 0.0},
        ttft_threshold_ms=15000,
        event_config=load_event_config(),
        image_request=image_request,
    )
    router(
        SessionEvent(
            data=data,  # type: ignore[arg-type]
            id=UUID(int=1),
            timestamp=None,  # type: ignore[arg-type]
            type=SessionEventType.SESSION_ERROR,
        )
    )
    return errors[0]


@pytest.mark.parametrize(
    "status,message,error_type,retryable",
    [
        (429, "Slow down please", RateLimitError, True),
        (403, "Blocked by policy", AccessDeniedError, False),
        (401, "Token no longer valid", AuthenticationError, False),
    ],
)
@pytest.mark.parametrize("image_request", [False, True])
def test_session_error_status_decides_the_error_type(
    status: int, message: str, error_type: type[Exception], retryable: bool, image_request: bool
) -> None:
    """Contract: error-hierarchy:Translation:MUST:4,5. The status is on the event,
    not in its text; before the fix 429 became a non-retryable ProviderUnavailableError.
    """
    from copilot._generated.session_events import SessionErrorData

    data = SessionErrorData(error_type="x", message=message, status_code=status, error_code="y")
    raised = _route_session_error(data, image_request=image_request)

    error = translate_sdk_error(raised, load_error_config()) if not image_request else raised

    assert type(error) is error_type
    assert (error.status_code, error.retryable) == (status, retryable)  # type: ignore[attr-defined]


@pytest.mark.parametrize("status", [None, 400])
def test_session_error_without_a_mapped_status_is_classified_on_its_text(
    status: int | None,
) -> None:
    from copilot._generated.session_events import SessionErrorData

    data = SessionErrorData(
        error_type="x",
        message="Error: 429 prompt is too long: 208468 tokens > 200000 maximum",
        status_code=status,
        error_code="y",
    )

    error = translate_sdk_error(_route_session_error(data), load_error_config())

    assert type(error) is ContextLengthError
    assert error.retryable is False
    assert error.status_code == status


def test_session_error_with_a_structured_429_stays_a_rate_limit() -> None:
    from copilot._generated.session_events import SessionErrorData

    data = SessionErrorData(
        error_type="x",
        message="Error: 429 prompt is too long: 208468 tokens > 200000 maximum",
        status_code=429,
        error_code="y",
    )

    error = translate_sdk_error(_route_session_error(data), load_error_config())

    assert type(error) is RateLimitError
    assert error.status_code == 429


def test_own_status_beats_a_misleading_message_number() -> None:
    raised = _CarriesMetadata("failed: 403 in text", status_code=429, retry_after=None)

    assert type(translate_sdk_error(raised, load_error_config())) is RateLimitError


def test_unmapped_own_status_is_not_overruled_by_a_number_in_the_message() -> None:
    raised = _CarriesMetadata("upstream said HTTP 429", status_code=418, retry_after=None)

    error = translate_sdk_error(raised, load_error_config())

    assert type(error) is not RateLimitError
