# Contract: Observability

## Version
- **Current:** 2.5 (error `llm:response` carries `usage.cost_usd` (Cost:MUST:6); success `llm:response` carries `reasoning_tokens` (Events:MUST:8); `ChatResponse.usage.cost_usd` is the call total (Cost:MUST:4).)
- **Prior:** 2.4 (Cost:MUST:4 wording: only successful calls replay to the session total; the error `llm:response` carries no cost.)
- **Prior:** 2.3 (Cost:MUST:3: output the runtime sent before an error or cancellation counts as started.)
- **Prior:** 2.2 (a metered attempt is charged even when it later fails; Cost:MUST:5.)
- **Prior:** 2.1 (Debug:MUST:4: raw `llm:response` carries no message content.)
- **Prior:** 2.0 (`llm:response` `usage.cost_usd` is the whole-call cost: retries and the discarded fake-tool attempt are included; Cost:MUST:4.)
- **Prior:** 1.9 (`llm:response` `model` is the model actually used; `requested_model` added for `auto`; Events:SHOULD:4.)
- **Prior:** 1.8 (the discarded fake-tool attempt counts toward the session cost; Cost:MUST:3.)
- **Prior:** 1.7 (cost reporting: `llm:response` `usage.cost_usd` and the `session.cost` contributor; Cost:MUST:1-3.)
- **Prior:** 1.6 (`llm:response` carries `resolved_model` for `auto` requests; Events:SHOULD:4.)
- **Prior:** 1.5 (`llm:request` carries the per-call `request_id` that the stream_block events already use, so the kernel adopts it and every event of the call joins on one id; Events:MUST:7.)
- **Prior:** 1.4 (reasoning_effort drop reclassified as best-effort: a value the resolved model cannot consume is dropped to `None` with a WARNING (caller) / INFO (operator) log and the `reasoningEffort` field omitted on the wire, not a pre-flight `ConfigurationError`; malformed tokens still raise. Event-emission policy unchanged.)
- **Earlier:** 1.3 (Raw Debug Payload Defined)
- **Module Reference:** provider, completion
- **Config:** No file — `raw` flag is a provider `config:` key (see behaviors:Retry:MUST:7 for config key format)
- **Status:** IMPLEMENTED (event emission)
- **Note:** Event emission implemented. OTEL spans deferred to future version.

---

## Overview

This contract defines observability policy for provider instrumentation. Observability is BOTH a provider and kernel concern with clear boundaries:
- **Kernel** owns generic `gen_ai.chat` spans (request/response boundary)
- **Provider** owns internal spans (SDK session, retry, vendor-specific)

---

## Event Emission Policy

### MUST Constraints

1. **MUST** guard hook calls: `if self.coordinator and hasattr(self.coordinator, 'hooks')`
2. **MUST** emit `llm:request` event BEFORE SDK session.send()
3. **MUST** emit `llm:response` event AFTER accumulator completes
4. **MUST** work without coordinator (standalone mode)
5. **MUST NOT** assume coordinator.hooks.emit() exists
6. **MUST NOT** emit `llm:request`/`llm:response` for a pre-flight
   `ConfigurationError` raised before any SDK interaction. The request/response
   pair invariant frames *the SDK call*, not the public `complete()`
   invocation. The sole pre-flight raise on this path is the universal shape
   gate (`_check_effort_shape`) rejecting a malformed or unknown
   `reasoning_effort` token: the SDK was never reached, so there is no
   `llm:request` to pair and no `llm:response` error to emit. A well-formed
   token the resolved model cannot consume (`supports_reasoning_effort=False`,
   or absent from `supported_reasoning_efforts`) is NOT a raise — it is
   DROPPED to `None` with a log (WARNING for a caller-scope drop, INFO for an
   operator-default drop; the field is omitted; the server falls
   back), and the SDK call proceeds and emits the usual pair. Operators
   tracking dropped-effort rates consume the INFO/WARNING log channel
   (`[REQUEST_ADAPTER]` prefix) rather than diff `llm:request_count -
   llm:response_count`. See `provider-protocol:complete:MUST:11` for the
   pre-flight shape gate that owns this exemption.
7. **MUST** put the per-call `request_id` in the `llm:request` payload — the same
   id the call's `stream_block*` events carry. The kernel adopts an explicit
   `request_id` and echoes it on the terminal `llm:response` / `provider:error`
   (and on `provider:retry`), so one id joins every event of the call. Retries
   within one `complete()` share it.
8. **MUST** include `reasoning_tokens` in the `usage` payload of a successful `llm:response` when the runtime reported it; absent when `None`.

### SHOULD Constraints

1. **SHOULD** include correlation IDs for tracing
2. **SHOULD** include model ID in all events
3. **SHOULD** include `sdk_pid` in `llm:response` for SDK log file correlation (`<provider_home>/logs/process-*-{pid}.log`; `provider_home` is governed by `filesystem-layout:Paths:MUST:1`, defaulting to `~/.amplifier-provider-github-copilot/`)
4. **SHOULD** report in `llm:response` the model actually used. For an `auto` request, `model` is the concrete model the runtime chose (from `assistant.usage`); `requested_model` keeps the requested id (`auto`) and `resolved_model` repeats the chosen id for compatibility. When the SDK reports no resolved model, `model` stays `auto` and both extra fields are omitted. Explicit model requests omit both extra fields and `model` is the requested id. The chosen id is also on `ChatResponse.metadata["github_copilot_resolved_model"]`. `llm:request` keeps `model` as the requested id.

---

## OTEL Policy

### Status: DEFERRED

OpenTelemetry span support is deferred to a future version. The `otel:` config section was removed from observability.yaml as dead code.

When implementing OTEL support:

1. **MUST** be opt-in via config (NOT auto-detect from package presence)
2. **MUST** gracefully degrade when opentelemetry not installed
3. **MUST** use `gen_ai.*` semantic conventions for spans
4. **MUST** redact sensitive data in span events
5. **MUST NOT** create `gen_ai.chat` boundary spans (kernel responsibility)

### Provider-Internal Spans (Future)

Provider MAY create internal spans for:
- SDK session lifecycle
- Retry attempts
- Event translation timing
- Vendor-specific metrics

---

## Verbosity Policy

Following the verbosity collapse principle:

1. **MUST** use single `raw: false` flag (not tiered debug modes)
2. **MUST** apply security redaction before including raw payloads
3. **MUST NOT** create separate `:debug` or `:raw` event suffixes

## Raw Payload Content Policy (Debug Mode)

When `raw=true`, the `llm:request` event payload **MUST** include:

1. **MUST** include `tool_schemas` — list of dicts, one per tool, each containing `name` (str) and
   `parameters` (dict schema). This is the primary debugging value: it lets you verify the exact
   schema sent to the SDK when tool calls fail or behave unexpectedly.
   - `description` SHOULD be included when present, truncated to 300 chars.
   - MUST use isinstance/hasattr guards for both ToolSpec object and dict tool formats.

2. **MUST** include `system_message_length` (int) — character count of the system message passed
   to the SDK session, or 0 if none. Allows verification that a system message was sent without
   including its full content in the event log.

3. **MUST** include `prompt_length` (int) — character count of the formatted prompt string.
   MUST NOT include the full prompt text (user data, unbounded size).

4. **MUST NOT** include message content (text or content blocks) in the `llm:response` raw payload; it
   carries `text_length`, `content_block_count`, `tool_calls` and `finish_reason` only. Consumers that
   rebuild transcripts from `raw.content` (for example context-intelligence reconstruct) must read the
   session transcript instead; content is private and `raw` is a debug flag, not a data channel.

**Why not include full prompt/system_message content:**
- Prompts are user data and can be 100k+ characters in multi-turn sessions
- System messages contain bundle persona instructions (large, config-level data)
- Length is sufficient to diagnose "message not sent" vs "message too large" class of bugs

---

## Config Schema

The `raw` flag is set in the provider's `config:` block (Amplifier provider YAML), not in a
separate observability config file. No `observability.yaml` exists.

```yaml
# Example (provider config block in the Amplifier bundle YAML)
provider: github-copilot
config:
  raw: true   # NEVER commit — debug only
```

**Note:** `events.enabled`, `otel:`, and `logging:` were removed as dead config — the Python
implementation never parsed these values.

---

## Cost Reporting

The `usage` payload of `llm:response` and the kernel `session.cost` channel report the USD value of the metered usage. The amount comes from the runtime's `assistant.usage` event (see `streaming-contract:usage:MUST:6`), never from token counts times a price.

1. **MUST** include `cost_usd` in the `usage` payload of every successful `llm:response` as an exact decimal string, or `None` when the cost is unknown. `None` never means free.
2. **MUST** register one `session.cost` contributor named `provider-github-copilot` per `mount()`, backed by a total owned by that mount. The kernel may mount a provider more than once per session and appends contributors; a per-mount total means only the provider instance that serves calls reports data, so the session total is never counted twice.
3. **MUST** return `None` from the contributor before any call completes, and `{"cost_usd": None}` once any call had an unknown cost: a partial sum is not a session cost. A call that fails or is cancelled after the runtime began producing output (any content, thinking or tool-call event it sent, whether or not the caller consumed it) is billed without a usage report, so it counts as unknown; a call rejected before any output is unbilled and leaves the total unchanged. The discarded first attempt of a fake-tool correction is billed too, so its cost (or unknown) is added before the retry.
4. **MUST** report in `llm:response` `usage.cost_usd` and in the returned `ChatResponse.usage.cost_usd` the sum of every billed attempt of that call: transient-retry attempts that failed after output, the discarded fake-tool attempt, and the final answer. An attempt with unknown cost makes the call cost `None`. Token counts stay those of the final answer.
5. **MUST** charge an attempt whose metered usage arrived, whatever happens after: an error or cancellation after the usage report does not drop it. Only an attempt that produced output but no usage report is unknown (clause 3); an attempt with neither is unbilled. The runtime can bill several API calls inside one send (it re-asks on its own when a response hits the output limit), so every `assistant.usage` payload of the attempt counts (`streaming-contract:usage:MUST:7`).
6. **MUST** include `usage.cost_usd` in the error `llm:response` too: the metered total of the call so far as an exact string, or `None` when unknown or nothing was billed, so a consumer replaying events does not mark the session incomplete.

---

## Test Anchors

| Anchor | Clause |
|--------|--------|
| `observability:Events:MUST:1` | Guard hook calls |
| `observability:Events:MUST:2` | Emit llm:request before send |
| `observability:Events:MUST:3` | Emit llm:response after complete |
| `observability:Events:MUST:4` | Work without coordinator (standalone mode) |
| `observability:Events:MUST:5` | MUST NOT assume coordinator.hooks.emit() exists |
| `observability:Events:MUST:6` | Pre-flight ConfigurationError exempt from request/response emission |
| `observability:Events:MUST:7` | llm:request carries the call's request_id (joins stream_block events) |
| `observability:Events:SHOULD:3` | Include sdk_pid in llm:response |
| `observability:Events:SHOULD:4` | llm:response `model` is the model actually used; `requested_model`/`resolved_model` for `auto` |
| `observability:Cost:MUST:1` | llm:response usage.cost_usd is an exact string or None |
| `observability:Cost:MUST:2` | One `session.cost` contributor per mount, with a per-mount total |
| `observability:Cost:MUST:3` | Unknown cost makes the total unknown; no data before the first call |
| `observability:Cost:MUST:4` | `llm:response` and `ChatResponse` `usage.cost_usd` are the sum of every billed attempt of the call (it equals the `session.cost` gain); any unknown attempt makes it `None` |
| `observability:Cost:MUST:5` | A metered attempt is charged even if it later errors or is cancelled; all usage payloads of one send are summed |
| `observability:Cost:MUST:6` | Error `llm:response` carries `usage.cost_usd` (call total so far, or `None`) |
| `observability:Events:MUST:8` | Success `llm:response` usage carries `reasoning_tokens` when reported |
| `observability:Verbosity:MUST:1` | Single raw flag |
| `observability:Debug:MUST:1` | raw=true → tool_schemas list in llm:request raw payload |
| `observability:Debug:MUST:2` | raw=true → system_message_length int in llm:request raw payload |
| `observability:Debug:MUST:3` | raw=true → prompt_length int in llm:request raw payload |
| `observability:Debug:MUST:4` | raw `llm:response` payload has counts, lengths and finish reason only; no message content |
| `observability:Payload:SHOULD:1` | Type-safe content counting |
| `observability:Payload:SHOULD:2` | Type-safe tool name extraction |
| `observability:Redaction:SHOULD:1` | Redaction audit trail |

**Deferred anchors (for future OTEL implementation):**
- `observability:OTEL:MUST:1` — Opt-in via config
- `observability:OTEL:MUST:2` — Graceful degradation

---

## Payload Building Policy

### SHOULD Constraints

1. **SHOULD** use isinstance guards when counting content blocks to handle edge cases where `response.content` may be a string instead of a sequence. This prevents returning character count instead of block count.

```python
# CORRECT: Defensive content counting
from collections.abc import Sequence

if content is not None and isinstance(content, Sequence) and not isinstance(content, str):
    content_block_count = len(content)
```

2. **SHOULD** use hasattr/isinstance guards when extracting tool names. Amplifier kernel passes `ToolSpec` objects (Pydantic models with `.name` attribute), not dicts. Never call `.get()` without first checking `isinstance(tool, dict)`.

```python
# CORRECT: Defensive tool name extraction
for tool in tools:
    if hasattr(tool, "name") and not isinstance(tool, dict):
        name = getattr(tool, "name", None)  # ToolSpec object
    elif isinstance(tool, dict):
        name = tool.get("name")  # Dict fallback
```

---

## Redaction Audit Trail (E2)

### Status: CONTRACT DEFINED, IMPLEMENTATION DEFERRED

### SHOULD Constraints

1. **SHOULD** provide audit trail when redaction occurs, enabling security auditing without exposing secrets.

### Proposed API (Not Yet Implemented)

The `security_redaction.py` module SHOULD support optional audit trail:

```python
@dataclass
class RedactionResult:
    """Result of redaction with optional audit trail."""
    text: str
    redaction_count: int = 0
    secret_types_found: frozenset[str] = field(default_factory=frozenset)
    
    @property
    def redacted(self) -> bool:
        """True if any redaction occurred."""
        return self.redaction_count > 0
```

### Usage Example

```python
# Current (no audit trail)
safe_text = redact_sensitive_text(raw_text)

# Future (with audit trail)
result = redact_sensitive_text_with_audit(raw_text)
if result.redacted:
    logger.debug(
        "Redacted %d secrets, types: %s",
        result.redaction_count,
        result.secret_types_found,
    )
safe_text = result.text
```

### Deferred Rationale

This change requires:
1. API design coordination with amplifier-core (event schema)
2. New test infrastructure for audit trail verification
3. Careful balance between audit detail and information leakage

The contract is defined; implementation is deferred to a dedicated session.
