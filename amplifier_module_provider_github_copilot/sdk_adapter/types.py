"""Domain types for SDK adapter.

These types are the ONLY types that cross the SDK boundary.
SDK types MUST NOT leak outside this module.

Contract: contracts/sdk-boundary.md
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionConfig:
    """Configuration for creating an SDK session.

    Internal convenience type; the SDK's actual session config uses different shapes
    (e.g., system_message: {mode, content}).

    Field Mapping (this dataclass -> SDK session config):
    - model -> session_config["model"]
    - system_prompt -> session_config["system_message"]["content"] (with mode="replace")
    - max_tokens -> inference={"capabilities": ModelCapabilitiesOverride(
                       limits=ModelCapabilitiesOverrideLimits(max_output_tokens=N)
                   )} in create_session

    See client.py:session() for the actual SDK session config construction.

    Attributes:
        model: The model identifier (e.g., "gpt-4", "claude-opus-4.5").
        system_prompt: Optional system prompt. Transformed by client.py into
            SDK's system_message dict with mode="replace".
        max_tokens: Optional maximum tokens for responses.

    Contract: contracts/sdk-boundary.md

    """

    model: str
    system_prompt: str | None = None
    max_tokens: int | None = None


# SDKSession is intentionally an opaque type alias.
# Domain code should not access SDK session internals.
# In the skeleton, we use Any; real implementation will wrap SDK session.
SDKSession = Any


# ============================================================================
# Session Handle (Façade for SDK Session)
# P2-11: SDK membrane - return façade, not raw SDK session
# Contract: sdk-boundary:Membrane:MUST:2, sdk-boundary:TypeTranslation:MUST:4
# ============================================================================


class SessionHandle:
    """Façade for SDK session that hides SDK internals.

    P2-11: This class is the ONLY interface provider.py should use to interact
    with SDK sessions. It ensures SDK types don't leak through the membrane.

    Contract: sdk-boundary:TypeTranslation:MUST:4 — Use opaque handles, not SDK objects

    Attributes:
        _raw_session: Internal SDK session (NEVER expose directly)
        session_id: Opaque string identifier for the session
    """

    __slots__ = ("_raw_session", "session_id", "_ping", "_connection_check_interval")

    def __init__(
        self,
        raw_session: Any,
        session_id: str | None = None,
        *,
        ping: Callable[[], Awaitable[Any]] | None = None,
        connection_check_interval: float = 1.0,
    ) -> None:
        """Create a session handle wrapping a raw SDK session.

        Args:
            raw_session: The raw SDK session object (kept private).
            session_id: Optional session identifier for logging.
        """
        self._raw_session = raw_session
        self.session_id = session_id or getattr(raw_session, "session_id", "unknown")
        self._ping = ping
        self._connection_check_interval = connection_check_interval

    async def wait_for_disconnect(self) -> None:
        """Watch real SDK connection errors without imposing any response deadline.

        Copilot's public ping uses the JSON-RPC client's unlimited default wait.
        A slow ping is not treated as failure. Pipe closure or a failed write
        raises; a successful ping merely schedules the next check. Cancellation
        removes any pending SDK request through its normal finally cleanup.
        """
        if self._ping is None:
            await asyncio.Event().wait()
            return
        while True:
            await self._ping()
            await asyncio.sleep(self._connection_check_interval)

    def on(self, handler: Callable[[Any], None]) -> Callable[[], None]:
        """Subscribe to session events.

        Args:
            handler: Callback function to receive events.

        Returns:
            Unsubscribe function.
        """
        return self._raw_session.on(handler)  # type: ignore[no-any-return]

    async def send(
        self,
        prompt: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> None:
        """Send a message to the session.

        Args:
            prompt: The text prompt to send.
            attachments: Optional list of attachment dicts.
            response_schema: Optional JSON schema the reply must conform to.
        """
        kwargs: dict[str, Any] = {}
        if attachments:
            kwargs["attachments"] = attachments
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
        await self._raw_session.send(prompt, **kwargs)

    async def abort(self) -> None:
        """Abort the session."""
        await self._raw_session.abort()

    def __repr__(self) -> str:
        """String representation for debugging."""
        return f"SessionHandle(session_id={self.session_id!r})"


# ============================================================================
# Completion Types
# ============================================================================


@dataclass
class CompletionRequest:
    """Request for LLM completion.

    Attributes:
        prompt: The prompt text to send.
        model: Optional model override.
        tools: Tool definitions for the completion (ToolSpec objects or dicts).
        attachments: Image attachments (BlobAttachment dicts) for vision models.
        system_message: Optional system message for SDK session (mode: replace).
        max_tokens: Maximum tokens in response.
        reasoning_effort: Reasoning effort hint forwarded to SDK
            ``create_session`` per ``provider-protocol:complete:MUST:11``.
        context_tier: Context-window tier hint forwarded to SDK
            ``create_session`` per ``provider-protocol:complete:MUST:12``.

    """

    prompt: str
    model: str | None = None
    # Note: Using default_factory=list is conventional but pyright strict requires annotation.
    # Runtime type is Any because Amplifier kernel passes ToolSpec objects, not dicts.
    tools: list[Any] = field(default_factory=list)  # type: ignore[misc]
    attachments: list[dict[str, Any]] = field(default_factory=list)  # type: ignore[misc]
    system_message: str | None = None
    max_tokens: int | None = None
    # Contract: provider-protocol:complete:MUST:11. Kernel reasoning_effort
    # forwarded as opaque str. Validation: validate_reasoning_effort() in
    # request_adapter, called from provider before the SDK call.
    reasoning_effort: str | None = None
    # Contract: provider-protocol:complete:MUST:12. Kernel context_tier
    # forwarded as opaque str. Validation: validate_context_tier() in
    # request_adapter, called from provider before the SDK call.
    context_tier: str | None = None


@dataclass
class CompletionConfig:
    """Configuration for completion lifecycle.

    Attributes:
        session_config: SDK session configuration.
        event_config: Event translation configuration.
        error_config: Error translation configuration.

    """

    session_config: SessionConfig | None = None
    event_config: Any | None = None  # EventConfig from streaming
    error_config: Any | None = None  # ErrorConfig from error_translation


# Type alias for SDK session creation function
SDKCreateFn = Callable[[SessionConfig], Awaitable[SDKSession]]


# ============================================================================
# Tool Conversion
# ============================================================================


@dataclass(frozen=True)
class SDKToolWrapper:
    """Wrapper to provide SDK-compatible attribute access for Amplifier tools.

    The SDK accesses these attributes in TWO code paths:

    1. session.py: Building the wire tool definition
       - every field of ``copilot.tools.Tool`` (see the attribute block below)

    2. session.py: Registering tool handlers locally
       - tool.handler (checked with 'if not tool.handler: continue')

    handler=None is intentional: Amplifier handles tool execution at kernel layer,
    not provider layer. The SDK's 'if not tool.handler: continue' skips registration.

    Contract: sdk-boundary:ToolForwarding:MUST:2
    """

    name: str
    description: str
    parameters: dict[str, Any] | None = None
    overrides_built_in_tool: bool = False
    skip_permission: bool = False
    handler: Any = None  # SDK checks this; None means skip handler registration
    # SDK v1.0.2 reads tool.defer when building tool definitions
    # (copilot/client.py: `if tool.defer is not None: definition["defer"] = tool.defer`).
    # Mirrors the SDK's own copilot.tools.Tool.defer field type. None = not deferred:
    # the key is omitted from the wire payload, which is the exact pre-v1.0.2 behavior.
    # Amplifier pre-loads all tools (kernel-layer execution), so the SDK's lazy
    # tool-search deferral stays off. Without this attribute the SDK raises
    # AttributeError on every tool-forwarding turn.
    # Contract: sdk-boundary:ToolForwarding:MUST:2
    defer: Literal["auto", "never"] | None = None
    # SDK v1.0.7 reads tool.metadata when building tool definitions in BOTH
    # create_session and resume (copilot/client.py:
    # `if tool.metadata is not None: definition["metadata"] = tool.metadata`,
    # immediately after the `defer` block). Mirrors the SDK's own
    # copilot.tools.Tool.metadata field type. None = no metadata: the key is
    # omitted from the wire payload, which is the exact pre-v1.0.7 behavior.
    # Amplifier carries no provider-side tool metadata (kernel-layer execution),
    # so this stays None. Without this attribute the SDK raises AttributeError
    # on every tool-forwarding turn.
    # Contract: sdk-boundary:ToolForwarding:MUST:2
    metadata: dict[str, Any] | None = None
    # SDK v1.0.15 reads tool.is_terminal when building tool definitions in BOTH
    # create_session and resume (copilot/client.py:
    # `if tool.is_terminal: definition["isTerminal"] = True`, immediately after
    # the `metadata` block). Mirrors the SDK's own copilot.tools.Tool.is_terminal
    # field type. False = the key is omitted from the wire payload, which is the
    # exact pre-v1.0.15 behavior. A terminal tool asks the runtime to end the
    # agent turn after a successful call; the provider never asks for that,
    # because Amplifier's orchestrator owns tool execution and the SDK never
    # executes a forwarded tool (deny-destroy:NoExecution:MUST:3). Without this
    # attribute the SDK raises AttributeError on every tool-forwarding turn.
    # Contract: sdk-boundary:ToolForwarding:MUST:2
    is_terminal: bool = False
    # The SDK reads these four attributes when building the wire definition
    # (copilot/session.py `_tool_to_wire_definition`). The defaults
    # (None / False) omit the keys; Amplifier owns tool execution, so none of
    # these hints apply. Without the attributes every tool-forwarding turn
    # raises AttributeError.
    # Contract: sdk-boundary:ToolForwarding:MUST:2
    namespace: Any = None
    idempotent: bool = False
    exposure: Any = None
    only_overrides_built_in_tool: bool = False


def convert_tools_for_sdk(tools: list[Any]) -> list[SDKToolWrapper]:
    """Convert Amplifier tools to SDK-compatible wrapper objects.

    Handles both:
    - ToolSpec objects (Pydantic BaseModel with .name, .description, .parameters attributes)
    - Dict representations (for testing or legacy code)

    Args:
        tools: List of Amplifier tools. Each tool can be:
            - ToolSpec object (from amplifier_core.message_models)
            - Dict with keys: name, description, parameters

    Returns:
        List of SDKToolWrapper objects with SDK-required attributes.

    Contract: sdk-boundary:ToolForwarding:MUST:2

    """
    result: list[SDKToolWrapper] = []
    for tool in tools:
        # Handle both ToolSpec objects (attribute access) and dicts
        if hasattr(tool, "name"):
            # ToolSpec or similar object with attributes
            name = str(tool.name)
            description = str(getattr(tool, "description", "") or "")
            parameters = getattr(tool, "parameters", None)
        else:
            # Dict fallback (for tests or legacy code)
            name = str(tool.get("name", ""))
            description = str(tool.get("description", ""))
            parameters = tool.get("parameters")

        wrapper = SDKToolWrapper(
            name=name,
            description=description,
            parameters=parameters,
            # Contract: deny-destroy:ToolSuppression:MUST:2, sdk-boundary:ToolForwarding:MUST:2
            # Set True so SDK allows user tool to override built-in with same name.
            # Without this, tools like "bash" cause "conflicts with built-in" error.
            overrides_built_in_tool=True,
            skip_permission=False,  # Amplifier handles permissions at kernel layer
            # defer intentionally left at its default (None): Amplifier pre-loads
            # all tools at the kernel layer, so the SDK's lazy tool-search
            # deferral has no meaning here. None omits the "defer" key from the
            # wire payload (exact pre-v1.0.2 behavior). Do NOT wire this to a
            # value unless kernel-side lazy tool loading is added.
            # Contract: sdk-boundary:ToolForwarding:MUST:2
        )
        result.append(wrapper)
    return result


# ============================================================================
# Image/Attachment Passthrough
# Contract: contracts/sdk-boundary.md § Image/Attachment Passthrough
# ============================================================================


def convert_image_block_to_blob_attachment(image_block: Any) -> dict[str, Any] | None:
    """Convert amplifier-core ImageBlock to SDK BlobAttachment.

    The provider acts as a pure transport layer for images. No capability
    validation, no filtering, no modification of image data.

    Args:
        image_block: An ImageBlock object with a `source` dict containing:
            - type: "base64" (only supported type)
            - media_type: MIME type (e.g., "image/png")
            - data: Base64-encoded image data

    Returns:
        A BlobAttachment dict for SDK session.send(), or None if:
        - source.type is not "base64" (URL images not supported)
        - data is empty or missing

    Contract Anchors:
        - sdk-boundary:ImagePassthrough:MUST:2 — Convert ImageBlock to BlobAttachment
        - sdk-boundary:ImagePassthrough:MUST:3 — Skip non-base64 images
        - sdk-boundary:ImagePassthrough:MUST:4 — Skip empty image data
        - sdk-boundary:ImagePassthrough:MUST:6 — No image content modification

    """
    # Get source dict from ImageBlock
    source: Any = (
        image_block.get("source") if isinstance(image_block, dict)
        else getattr(image_block, "source", None)
    )
    if not isinstance(source, dict):
        return None

    # Only base64 images are supported (not URL)
    if source.get("type") != "base64":
        return None

    # Get data - must be non-empty
    data: Any = source.get("data")
    if not isinstance(data, str) or not data:
        return None

    # Build BlobAttachment (SDK format)
    # No modification of data - pure passthrough
    media_type: str = str(source.get("media_type", "image/png"))
    return {
        "type": "blob",
        "data": data,  # Pass through unchanged
        "mimeType": media_type,
    }


def extract_attachments_from_chat_request(request: Any) -> list[dict[str, Any]]:
    """Attach only direct images in the FINAL message, when its role is user.

    Detached SDK attachments carry no original role/message index. This is a
    provider placement policy, not a claim that the vendor cannot see history.
    Unsupported positions receive unavailable text in request_adapter instead.
    """
    def value(obj: Any, key: str, default: Any = None) -> Any:
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

    messages = value(request, "messages", [])
    if not messages or value(messages[-1], "role") != "user":
        return []
    content = value(messages[-1], "content")
    if not isinstance(content, list):
        return []
    attachments: list[dict[str, Any]] = []
    for block in cast(list[Any], content):
        if value(block, "type") == "image":
            attachment = convert_image_block_to_blob_attachment(block)
            if attachment is not None:
                attachments.append(attachment)
    return attachments
