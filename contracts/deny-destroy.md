# Contract: Deny + Destroy Pattern

## Version
- **Current:** 1.4 (SDK 2.0 grouped options)
- **Module Reference:** amplifier_module_provider_github_copilot/sdk_adapter/client.py
- **Status:** Non-Negotiable Constraint
- **History:**
  - **1.4** — SDK `microsoft-copilot-sdk` 2.0: `create_session` options are grouped. `available_tools` is now `tools.available_tools` and `on_permission_request` is now `permissions.on_request`; names below use the grouped paths. Behavior is unchanged.
  - **1.3** — Clarified ToolSuppression: `available_tools=[]` required when NO tools provided, allowlist when tools provided
  - **1.2** — Fixed ToolSuppression for WITH-tools case: documented `overrides_built_in_tool=True` approach
  - **1.1** — Fixed path from `modules/provider-core/session_factory.py` to actual location

---

## Overview

The Deny + Destroy pattern is the provider's defining commitment to Amplifier's sovereignty. It ensures that the Copilot SDK never executes tools — only Amplifier's orchestrator does.

This prevents the "Two Orchestrators" problem: the SDK has its own agent loop, Amplifier has its own orchestrator. If the provider allows the SDK to execute tools, it creates a hidden second brain that conflicts with Amplifier's control.

---

## Non-Negotiable Constraints

These constraints are extracted from GOLDEN_VISION_V2.md and are **NEVER configurable**:

### 1. preToolUse Deny Hook
- **MUST:** Install a `preToolUse` deny hook on every SDK session
- **MUST:** The hook returns `DENY` for all tool execution requests
- **MUST NOT:** Allow any configuration to disable this hook
- **MUST NOT:** Have any code path that skips hook installation

### 2. Session Ephemerality
- **MUST:** Create a new session for each `complete()` call
- **MUST:** Destroy the session immediately after the first turn completes
- **MUST NOT:** Reuse sessions across `complete()` calls
- **MUST NOT:** Accumulate state in sessions

### 3. No SDK Tool Execution
- **MUST:** Capture tool requests from SDK events (ASSISTANT_MESSAGE)
- **MUST:** Return tool requests to Amplifier's orchestrator
- **MUST NOT:** Allow the SDK's internal agent loop to execute tools
- **MUST NOT:** Allow the SDK to retry after tool denial

### 4. SDK Built-in Tool Handling

The SDK exposes built-in tools (list_agents, bash, view, edit, etc.) to the LLM by default.
These tools crash or cause infinite loops when called because they are handled by
Node.js runtime code that expects a different calling convention.

**When Amplifier tools are provided:**
- **MUST:** Set `tools.available_tools` to the list of Amplifier tool names (allowlist strategy)
- **MUST:** Set `overrides_built_in_tool=True` on all user tools (excludes SDK built-ins with same name)
- **MUST NOT:** Set `tools.available_tools=[]` (empty list disables ALL tools including Amplifier's)
- **MUST NOT:** Omit `tools.available_tools` (allows SDK built-ins like `list_agents` to appear)

**When NO Amplifier tools are provided:**
- **MUST:** Set `tools.available_tools=[]` (explicitly empty to block SDK built-ins)
- **MUST NOT:** Omit `tools.available_tools` (allows SDK built-ins to appear)

This is FOUR lines of defense in the Deny+Destroy pattern:
1. **permissions.on_request** → deny all permission requests (first barrier)
2. **preToolUse hook** → deny all tool execution (second barrier)
3. **tools.available_tools allowlist** → only Amplifier tools visible to model (third barrier)
4. **overrides_built_in_tool=True** → user tools override conflicting SDK built-ins (naming conflict prevention)

---

## Architectural Rationale

From GOLDEN_VISION_V2.md:

> The provider's job is translation — converting between the Amplifier protocol and the Copilot SDK. Every design decision must answer: "Does this add translation capability or framework complexity?" If the latter, remove it.
>
> The provider does not manage retry logic (kernel policy), context windows (orchestrator concern), tool execution (always denied), or model selection preferences (consumer policy). It translates requests into SDK sessions, SDK events into domain events, and SDK errors into domain exceptions.

---

## Behavioral Requirements

### Session Creation
- **Precondition:** `complete()` called with ChatRequest
- **Postcondition:** Fresh SDK session created with deny hook installed
- **Invariant:** No session exists before `complete()` or after it returns

### Tool Denial
- **Precondition:** SDK emits tool execution request
- **Postcondition:** Request is denied, tool calls captured for return
- **Invariant:** No tool ever executes inside the SDK

### Session Destruction
- **Precondition:** First turn complete (text or tool calls received)
- **Postcondition:** Session destroyed, resources released
- **Invariant:** Session lifetime is bounded to a single `complete()` call

---

## Test Anchors

### DenyHook

| Anchor | Clause |
|--------|--------|
| `deny-destroy:DenyHook:MUST:1` | preToolUse hook installed on every session |
| `deny-destroy:DenyHook:MUST:2` | Hook returns DENY for all tool requests |
| `deny-destroy:DenyHook:MUST:3` | No configuration disables the hook |

### Ephemeral

| Anchor | Clause |
|--------|--------|
| `deny-destroy:Ephemeral:MUST:1` | New session per complete() call |
| `deny-destroy:Ephemeral:MUST:2` | Session destroyed after first turn |
| `deny-destroy:Ephemeral:MUST:3` | No session reuse |

### NoExecution

| Anchor | Clause |
|--------|--------|
| `deny-destroy:NoExecution:MUST:1` | Tool requests captured from events |
| `deny-destroy:NoExecution:MUST:2` | Tool requests returned to orchestrator |
| `deny-destroy:NoExecution:MUST:3` | SDK never executes tools |

### ToolSuppression

| Anchor | Clause |
|--------|--------|
| `deny-destroy:ToolSuppression:MUST:1` | tools.available_tools set to Amplifier tool names (allowlist) when tools provided |
| `deny-destroy:ToolSuppression:MUST:2` | overrides_built_in_tool=True (see sdk-boundary:ToolForwarding:MUST:2) |
| `deny-destroy:ToolSuppression:MUST:3` | tools.available_tools=[] when NO Amplifier tools provided (blocks SDK built-ins) |

### Allowlist

| Anchor | Clause |
|--------|--------|
| `deny-destroy:Allowlist:MUST:1` | tools.available_tools = list of Amplifier tool names |
| `deny-destroy:Allowlist:MUST:2` | SDK built-ins (list_agents, bash, edit) not in allowlist |

### PermissionRequest

| Anchor | Clause |
|--------|--------|
| `deny-destroy:PermissionRequest:MUST:1` | Install permissions.on_request handler on session creation |
| `deny-destroy:PermissionRequest:MUST:2` | Handler returns kind="reject" for ALL requests |

### SessionLifecycle

| Anchor | Clause |
|--------|--------|
| `deny-destroy:SessionLifecycle:MUST:1` | Session creation/destruction works with deny hooks and permission handler |

---

## Why This Is Never Configurable

From GOLDEN_VISION_V2.md Non-Negotiable Constraints:

> 6. **Deny + Destroy is NEVER configurable.** This is mechanism, not policy. No YAML knob. *(From Config-First Skeptic's warning about knob-creep)*

The pattern exists to preserve Amplifier's sovereignty over:
- Tool execution decisions
- Context management
- Session persistence
- Agent delegation

Any configuration that would allow the SDK to execute tools would break Amplifier's core value proposition.

---

## Implementation Notes

The deny hook must be installed via `session_config["hooks"]` at creation time:

```python
# Actual implementation: sdk_adapter/client.py _make_deny_hook_config()
def _make_deny_hook_config() -> dict[str, Any]:
    def deny_hook(tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        return {"action": "DENY", "reason": ""}
    return {"on_pre_tool_use": deny_hook}
```

Session destruction must use the SDK's proper cleanup mechanism to avoid resource leaks.

---

## References

- GOLDEN_VISION_V2.md § "The Deny + Destroy Pattern"
- GOLDEN_VISION_V2.md § "Non-Negotiable Constraints"
- contracts/provider-protocol.md
