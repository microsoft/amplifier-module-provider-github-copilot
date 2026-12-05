"""Type stubs for amplifier_core.message_models module."""

from typing import Any, Literal

class ModelDumpMixin:
    """Pydantic v2 serialization surface shared by the core models."""
    def model_dump(self, **kwargs: Any) -> dict[str, Any]: ...

class Message(ModelDumpMixin):
    """Message in a chat conversation (Pydantic model)."""
    role: str
    content: str | list[Any]

    def __init__(self, *, role: str, content: str | list[Any], **kwargs: Any) -> None: ...


class TextBlock(ModelDumpMixin):
    """Text block in a message (Pydantic model)."""
    type: Literal["text"]
    text: str
    visibility: Literal["internal", "developer", "user"] | None

    def __init__(self, *, text: str, type: str = "text", **kwargs: Any) -> None: ...


class ThinkingBlock(ModelDumpMixin):
    """Thinking/reasoning block in a message (Pydantic model)."""
    type: Literal["thinking"]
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


class ToolCallBlock(ModelDumpMixin):
    """Tool call block in a message (ContentBlockUnion member)."""
    type: str  # Literal["tool_call"] discriminator
    id: str
    name: str
    input: dict[str, Any]  # NOTE: 'input', not 'arguments' (that's ToolCall)

    def __init__(
        self,
        *,
        type: str = "tool_call",
        id: str,
        name: str,
        input: dict[str, Any],
        **kwargs: Any,
    ) -> None: ...


class ToolResultBlock(ModelDumpMixin):
    """Tool execution result."""
    type: Literal["tool_result"]
    tool_call_id: str
    output: Any

    def __init__(self, *, tool_call_id: str, output: Any, **kwargs: Any) -> None: ...


class ToolSpec(ModelDumpMixin):
    """Tool specification for LLM."""
    name: str
    parameters: dict[str, Any]
    description: str | None

    def __init__(
        self,
        *,
        name: str,
        parameters: dict[str, Any],
        description: str | None = None,
    ) -> None: ...


class ToolCall(ModelDumpMixin):
    """Tool call object (goes in ChatResponse.tool_calls, NOT in content).

    NOTE: Field is 'arguments', NOT 'input'. ToolCallBlock has 'input'.
    """
    id: str
    name: str
    arguments: dict[str, Any]

    def __init__(self, *, id: str, name: str, arguments: dict[str, Any], **kwargs: Any) -> None: ...


__all__ = [
    "Message",
    "TextBlock",
    "ThinkingBlock",
    "ToolCallBlock",
    "ToolCall",
    "ToolSpec",
    "ToolResultBlock",
    "ModelDumpMixin",
]
