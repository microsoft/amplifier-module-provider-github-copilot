# Architecture

GitHub Copilot provider for [Amplifier](https://github.com/microsoft/amplifier).

## Module Structure

```
amplifier_module_provider_github_copilot/
├── __init__.py           # Entry point: mount(), get_info()
├── _compat.py            # Compatibility layer: ConfigurationError fallback
├── _platform.py          # Test-runner detection helper
├── provider.py           # Provider class: list_models(), complete()
├── event_router.py       # SDK event routing (extracted from provider.py)
├── streaming.py          # SDK event → domain event translation
├── error_translation.py  # SDK error → kernel error mapping
├── config_loader.py      # Policy re-export hub + model fallback helpers
├── models.py             # Data structures, Amplifier ↔ SDK translation
├── request_adapter.py    # ChatRequest → internal request conversion
├── observability.py      # Hook event emission, timing
├── tool_parsing.py       # Tool call extraction from response
├── fake_tool_detection.py # Detect/correct fake tool calls
├── model_cache.py        # SDK model list caching
├── security_redaction.py # Sensitive data redaction
├── config/               # Policy modules + SDK-correlated YAML data
│   ├── _models.py        # Provider metadata, model defaults (Two-Medium)
│   ├── _policy.py        # Retry, streaming, cache policy (Two-Medium)
│   ├── _sdk_protection.py # Tool capture, session, singleton policy (Two-Medium)
│   └── data/             # SDK-correlated tabular data (YAML only for these)
│       ├── errors.yaml   # Error pattern → kernel class mappings
│       └── events.yaml   # SDK event type → domain event mappings
└── sdk_adapter/          # SDK isolation layer (THE MEMBRANE)
    ├── __init__.py       # Public API exports (membrane boundary)
    ├── _imports.py       # SDK imports quarantine (ONLY SDK imports here)
    ├── client.py         # Session lifecycle (create, send, close)
    ├── types.py          # Domain types for boundary crossing
    ├── extract.py        # SDK event → domain type extraction
    ├── event_helpers.py  # Event classification and translation
    ├── tool_capture.py   # Tool capture handler (sdk-protection.md)
    └── model_translation.py # SDK ModelInfo → CopilotModelInfo
```

## Key Design Decisions

### SDK Isolation

All `microsoft-copilot-sdk` imports are quarantined in `sdk_adapter/_imports.py`. Domain code never imports SDK types directly. This isolates the codebase from SDK version changes.

### SDK Client Registry

Provider instances that use the same credential share one `CopilotClientWrapper`; an instance configured with a different `github_token` gets its own. Each client is created on first `mount()` for its credential and released when the last instance using it is cleaned up, ensuring efficient shared resource management across concurrent sub-agents. The registry is keyed by a hash of the token, never the token.

Governed by: `config/_sdk_protection.py` (singleton policy), `sdk_adapter/client.py`

### Session Lifecycle

A fresh SDK session is created for each `complete()` call and torn down when the call returns. This provides clean, independent context for each request.

The shared SDK client and disk model cache persist across requests intentionally — these are not session state. Only the conversation session is ephemeral.

Governed by: `sdk_adapter/client.py`

### Tool Isolation

Only tools explicitly passed by Amplifier's orchestrator in the `ChatRequest` are available within each session. When no tools are provided, `available_tools=[]` is set explicitly to block any SDK built-ins from appearing.

Tool execution is the orchestrator's responsibility — the provider never executes tools directly. Incoming tool calls are returned to Amplifier as structured `tool_call` content blocks.

Contract: `contracts/deny-destroy.md`

### Two-Medium Architecture

Policy values live in Python config modules, not YAML:
- Error pattern mappings: `config/data/errors.yaml` (SDK-correlated — kept as YAML)
- Event type mappings: `config/data/events.yaml` (SDK-correlated — kept as YAML)
- Model defaults, timeouts: `config/_models.py`
- Retry/streaming/cache policy: `config/_policy.py`
- Tool capture, session, singleton policy: `config/_sdk_protection.py`

### Error Translation

SDK errors are translated to `amplifier_core.llm_errors.*` types via config-driven pattern matching. `ConfigurationError` is the only custom exception (for config loading failures).

## Contracts

The `contracts/` directory contains behavioral specifications:

| Contract | Purpose |
|----------|---------|
| `provider-protocol.md` | Provider interface requirements (4 methods + 1 property) |
| `sdk-boundary.md` | SDK isolation rules (THE MEMBRANE) |
| `deny-destroy.md` | Deny + Destroy pattern (no SDK tool execution) |
| `sdk-protection.md` | Tool capture, deduplication, session cleanup |
| `sdk-response.md` | SDK response extraction rules |
| `error-hierarchy.md` | Error translation spec |
| `streaming-contract.md` | Streaming behavior + EventRouter |
| `event-vocabulary.md` | Domain events (BRIDGE, CONSUME, DROP) |
| `behaviors.md` | Retry policy, streaming timing policy |
| `observability.md` | Hook events, OTEL policy |
