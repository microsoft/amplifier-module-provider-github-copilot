"""Type stubs for amplifier-core package.

These stubs satisfy pyright strict mode.
The actual types come from the amplifier-core package at runtime.
"""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal, Protocol

from .llm_errors import AbortError as AbortError
from .llm_errors import AccessDeniedError as AccessDeniedError
from .llm_errors import AuthenticationError as AuthenticationError
from .llm_errors import ConfigurationError as ConfigurationError
from .llm_errors import ContentFilterError as ContentFilterError
from .llm_errors import ContextLengthError as ContextLengthError
from .llm_errors import InvalidRequestError as InvalidRequestError
from .llm_errors import InvalidToolCallError as InvalidToolCallError
from .llm_errors import LLMError as LLMError
from .llm_errors import LLMTimeoutError as LLMTimeoutError
from .llm_errors import NetworkError as NetworkError
from .llm_errors import NotFoundError as NotFoundError
from .llm_errors import ProviderUnavailableError as ProviderUnavailableError
from .llm_errors import QuotaExceededError as QuotaExceededError
from .llm_errors import RateLimitError as RateLimitError
from .llm_errors import StreamError as StreamError

# Re-export submodule stubs
from .message_models import Message as Message
from .message_models import ModelDumpMixin
from .message_models import ToolResultBlock as ToolResultBlock
from .message_models import ToolSpec as ToolSpec

@dataclass
class ModelInfo:
    """Information about an LLM model."""
    id: str
    name: str | None = None
    display_name: str | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    supports_tools: bool = False
    supports_vision: bool = False
    supports_streaming: bool = True
    family: str | None = None
    vendor: str | None = None
    capabilities: list[str] | None = None
    defaults: dict[str, Any] | None = None


@dataclass
class ProviderInfo:
    """Information about an LLM provider."""
    id: str
    display_name: str
    credential_env_vars: list[str]
    capabilities: list[str]
    defaults: dict[str, Any]
    config_fields: list[ConfigField]


@dataclass
class ConfigField:
    """Configuration field definition."""
    id: str
    display_name: str
    field_type: str
    prompt: str
    env_var: str | None = None
    required: bool = False
    default: str | None = None
    choices: list[str] | None = None
    show_when: dict[str, str] | None = None
    requires_model: bool = False
    description: str | None = None


@dataclass
class ChatRequest(ModelDumpMixin):
    """Request for chat completion."""
    model: str
    messages: list[Any]
    tools: list[Any] | None = None
    tool_choice: str | Any | None = None
    max_tokens: int | None = None
    max_output_tokens: int | None = None
    reasoning_effort: str | None = None
    temperature: float | None = None
    routing_model: str | None = None
    attachments: list[Any] | None = None
    response_format: ResponseFormat | None = None
    timeout: float | None = None


@dataclass
class ResponseFormatText:
    type: Literal["text"] = "text"


@dataclass
class ResponseFormatJson:
    type: Literal["json"] = "json"


@dataclass
class ResponseFormatJsonSchema:
    json_schema: dict[str, Any]
    type: Literal["json_schema"] = "json_schema"
    strict: bool | None = None


ResponseFormat = ResponseFormatText | ResponseFormatJson | ResponseFormatJsonSchema


@dataclass
class Degradation:
    requested: str
    actual: str
    reason: str


@dataclass
class ChatResponse(ModelDumpMixin):
    """Response from chat completion."""
    content: list[Any]
    tool_calls: list[ToolCall] | None = None
    usage: Usage | None = None
    finish_reason: str | None = None
    metadata: dict[str, Any] | None = None
    degradation: Degradation | None = None
    # Additional fields used by tests/streaming
    content_blocks: list[Any] | None = None
    text: str | None = None


@dataclass
class ToolCall:
    """Tool call in a response."""
    id: str
    name: str
    arguments: str | dict[str, Any]


class ToolCallBlock(ModelDumpMixin):
    """Tool call block for ChatResponse.content (ContentBlockUnion member, Pydantic BaseModel).

    NOTE: Field is 'input', NOT 'arguments'. ToolCall has 'arguments'.
    These are two separate types with different field names and different purposes.
    """
    type: str  # Literal["tool_call"] discriminator
    id: str
    name: str
    input: dict[str, Any]

    def __init__(
        self,
        *,
        type: str = "tool_call",
        id: str,
        name: str,
        input: dict[str, Any],
        **kwargs: Any,
    ) -> None: ...


class TextBlock(ModelDumpMixin):
    """Text block for Pydantic context persistence (Pydantic BaseModel)."""
    type: str
    text: str

    def __init__(self, *, text: str, type: str = "text", **kwargs: Any) -> None: ...


class ThinkingBlock(ModelDumpMixin):
    """Thinking block for Pydantic context persistence (Pydantic BaseModel)."""
    type: str
    thinking: str
    signature: str | None

    def __init__(
        self,
        *,
        thinking: str,
        type: str = "thinking",
        signature: str | None = None,
        **kwargs: Any,
    ) -> None: ...


@dataclass
class Usage:
    """Token usage statistics."""
    input_tokens: int
    output_tokens: int
    total_tokens: int
    reasoning_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    cost_usd: Decimal | None
    def __init__(
        self,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        reasoning_tokens: int | None = ...,
        cache_read_tokens: int | None = ...,
        cache_write_tokens: int | None = ...,
        cost_usd: Decimal | None = ...,
        **extra: Any,
    ) -> None: ...


@dataclass
class TextContent:
    """Text content block for streaming UI."""
    text: str


@dataclass
class ThinkingContent:
    """Thinking/reasoning content block for streaming UI."""
    text: str
    signature: str | None = None


@dataclass
class ToolCallContent:
    """Tool call content block for streaming UI."""
    id: str
    name: str
    arguments: str | dict[str, Any]


class HooksProtocol(Protocol):
    """Protocol for hook emission."""
    async def emit(self, event: str, data: dict[str, Any]) -> None: ...


class ModuleCoordinator:
    """Coordinator for provider module lifecycle."""

    hooks: HooksProtocol

    async def mount(
        self,
        category: str,
        module: Any,
        *,
        name: str | None = None,
    ) -> None: ...
    def register_contributor(
        self, channel: str, name: str, callback: Callable[[], Any]
    ) -> None: ...
    async def unmount(self) -> None: ...


__all__ = [
    # Core types
    "ModelInfo",
    "ProviderInfo",
    "ConfigField",
    "ChatRequest",
    "ChatResponse",
    "Message",
    "ToolSpec",
    "ToolResultBlock",
    "ToolCall",
    "ToolCallBlock",
    "TextBlock",
    "ThinkingBlock",
    "Usage",
    "TextContent",
    "ThinkingContent",
    "ToolCallContent",
    "ModuleCoordinator",
    "HooksProtocol",
    # Error types (re-exported from llm_errors)
    "AbortError",
    "AccessDeniedError",
    "AuthenticationError",
    "ConfigurationError",
    "ContentFilterError",
    "ContextLengthError",
    "InvalidRequestError",
    "InvalidToolCallError",
    "LLMError",
    "LLMTimeoutError",
    "NetworkError",
    "NotFoundError",
    "ProviderUnavailableError",
    "QuotaExceededError",
    "RateLimitError",
    "StreamError",
]
