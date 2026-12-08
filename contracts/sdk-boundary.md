# Contract: SDK Boundary (The Membrane)

## Version
- **Current:** 1.21 (SDKSurface:MUST:6 wording; ModelDiscovery:MUST:5 listed in the clause tables; SDK `microsoft-copilot-sdk` 2.0.6 - distribution renamed; `CopilotClient` requires `mode` and takes a spawned-stdio `runtime=`; `create_session` options are grouped; `copilot.generated.*` is private)
- **Module Reference:** amplifier_module_provider_github_copilot/sdk_adapter/
- **Status:** Non-Negotiable Constraint
- **Update (v1.21):** 2026-12-05 - SDKSurface:MUST:6 said the provider passes none of the optional send kwargs; it passes `response_schema` for JSON-schema requests; ModelDiscovery:MUST:5 was in the body but missing from the clause tables. Wording only.
- **Update (v1.20):** 2026-12-03 - ModelDiscovery:MUST:7 added: the catalog's own list prices (`billing.token_prices`) are translated to `ModelPricing` and exposed as `pricing_details` (plus core `pricing` for single-rate models), so `amplifier provider models` shows a price. Models without a complete price set (for example `auto`, whose price depends on the model it resolves to) stay unpriced.
- **Update (v1.19):** 2026-12-03 - Config:MUST:7 added: every option of the SDK's `create_session` is classified as set by the provider or waived with a named reason, and a test fails on any option that is not classified. Before this, MinimalMode pinned the options already known to be mode-gated, so a new SDK option with a permissive default could pass unnoticed. No behavior change.
- **Update (v1.18):** 2026-12-03 - Models:MUST:1 wording corrected: `CopilotClient.list_models()` has returned `max_output_tokens` since SDK 1.0.29, so it no longer "loses" the limit. The provider keeps the typed `rpc.models.list()` call because `list_models()` memoizes and cannot serve the `force_refresh` probe. No behavior change.
- **Update (v1.17):** 2026-12-02 - SDK moved from `github-copilot-sdk` 1.0.35 to `microsoft-copilot-sdk` 2.0.6 (same `copilot` import package; the two distributions collide on `site-packages/copilot`, so uninstall the old one first). (1) Import Quarantine: the `copilot.generated.*` package is now private (`copilot._generated`); the public `copilot.rpc` re-exports what the membrane needs (`PermissionDecisionReject`, `ModelCapabilitiesOverrideLimits`, `ModelsListRequest`), so the `copilot.generated` carve-out is gone and no generated import is permitted. `ModelLimitsOverride` is replaced by `ModelCapabilitiesOverrideLimits`. (2) `CopilotClient.__init__` is keyword-only and `mode` is required; the provider passes `mode="coding-agent"` (was `copilot-cli`) and a spawned-stdio `runtime=` built by the membrane helper `make_spawned_runtime()` (`RuntimeConnection.for_spawned_stdio(env=..., base_directory=...)`), `observability={"log_level": ...}`, and `github={"token": ...}` when a token resolves. The 2.0 default runtime is in-process, so the explicit spawned runtime is what keeps the scrubbed env, the process id, and the bounded stop. (3) `create_session` options are grouped; each flat kwarg named in this contract maps to its group as listed in the MinimalMode and ToolForwarding sections (for example `available_tools` -> `tools.available_tools`, `on_permission_request` -> `permissions.on_request`, `reasoning_effort` and `model_capabilities` -> `inference`). (4) ToolForwarding: `copilot.tools.Tool` gained `exposure` and `only_overrides_built_in_tool`, which the SDK reads when building the wire definition; `SDKToolWrapper` mirrors both with SDK defaults (`None` / `False`). (5) Model translation reads the prompt budget from `billing.token_prices.max_prompt_tokens` (was `context_max`). (6) `SessionEventType` gained three members, all DROP in `events.yaml`. (7) MinimalMode:MUST:19 added: a live canary proves the runtime loads no instruction or skill files from the working directory. (8) The hand-written `typings/copilot` stubs are removed: the SDK ships `py.typed`, the stubs had drifted from the real surface, and pyright results are identical without them. SDKSurface:MUST:2 (`ReasoningEffort` identity) and MUST:5 (`workspace_path` cached property) only kept those stubs honest, so both are retired. (9) MinimalMode:MUST:20 added: `instructions.skip_custom_instructions=True`. The SDK defaults it only in `mode="empty"`. Repro with the pin off, no system message, a working directory holding `AGENTS.md`, `CLAUDE.md` and `.github/copilot-instructions.md` each with a distinct marker word, and the prompt "What is 2+2? Reply with just the number.": `claude-sonnet-5.5` echoed all three markers in 5 of 5 runs and `auto` in 4 of 5; with the pin on, every run answered "4". A request that carries a system message did not show the leak. (10) Binary Resolution retired: the 2.0 wheel is pure Python with no `copilot/bin`, and the SDK downloads, verifies and marks its own runtime executable on first client start (cached under `~/.cache/copilot-sdk`). Clauses MUST:1-9 describe a pre-start locate-and-chmod step that no longer has a binary to act on, so the step, its helpers (`_permissions.py`, `_spec_utils.py`, and all of `_platform.py` except `is_pytest_running`) and their tests are removed. MUST:10 (typed errors are not re-translated) is unchanged. Clause numbers are not reused.
- **Update (v1.16):** 2026-12-02 - SDK bumped v1.0.15 -> v1.0.35. (1) ToolForwarding: the SDK's `copilot.tools.Tool` gained `namespace` (experimental tool-discovery grouping, default `None`) and `idempotent: bool = False` (retry-safety hint); the SDK reads both in `_tool_to_wire_definition` (`session.py`) for every tool definition. The duck-typed `SDKToolWrapper` lacked them, so every tool-forwarding turn raised `AttributeError` (the `defer` / `metadata` / `is_terminal` failure mode). Both were added with SDK-default values (`None` / `False` omit the `namespace` / `idempotent` wire keys); the provider sets neither because Amplifier pre-loads all tools and owns their execution. The v1.0.35 builder also always emits `hasHandler` (false for the wrapper, which carries no handler). (2) SDKSurface:MUST:6: `CopilotSession.send` gained keyword-only `client_turn_id`; the provider passes none (default `None`, omitted from the wire). (3) `copilot.session.ReasoningEffort` is now a plain `str` alias rather than a `Literal`; see provider-protocol:complete:MUST:11.
- **Update (v1.15):** 2026-09-29 - SDK bumped v1.0.7 -> v1.0.15 (bundled CLI 1.0.89). (1) ToolForwarding: the SDK's `copilot.tools.Tool` gained `is_terminal: bool = False` (installed v1.0.15 `tools.py:93`: a successful call to a terminal tool ends the agent turn); the SDK reads it when building tool wire-definitions on BOTH paths, create (`client.py:2617-2618`) and resume (`client.py:3407-3408`): `if tool.is_terminal: definition["isTerminal"] = True`. The duck-typed `SDKToolWrapper` lacked it, so every tool-forwarding turn would raise `AttributeError` (the `defer` / `metadata` failure mode). `SDKToolWrapper.is_terminal` added, defaulting to `False` (omits the wire key = pre-v1.0.15 payload). The provider never marks a tool terminal: Amplifier's orchestrator owns tool execution and the SDK never executes a forwarded tool (deny-destroy:NoExecution:MUST:3). (2) MinimalMode: v1.0.15 adds mode-gated empty-mode default helpers `_custom_agents_local_only_default` (`_mode.py:254-259`, empty default `True`) and `_enable_experimental_mode_default` (`_mode.py:262-267`, empty default `False`). Under `mode="copilot-cli"` both return `None`, so they are pinned to the SDK empty-mode defaults (MUST:17-18). (3) SDKSurface:MUST:6: `CopilotSession.send` gained keyword-only `source` and `response_schema`; the provider passes neither. (4) New `CopilotClient.__init__` kwargs (`builtin_plugin_directories`, `extension_launch_provider`, `installation_confirmation_handler`, `client_info`) are left unset: with `None` nothing is registered at startup, and an unhandled `installations.confirm` request is answered with an error by the SDK (`installation_confirmation.py`), which fails closed. SDKSurface:MUST:8 is an "at least" set, so no clause change.
- **Update (v1.14):** 2026-07-22 — ToolForwarding hardened for v1.0.7. The SDK's `copilot.tools.Tool` gained a `metadata: dict[str, Any] | None` field (installed v1.0.7 `tools.py:78`, docstring `tools.py:186`: "Opaque, host-defined metadata associated with the tool definition"); the SDK reads it when building tool wire-definitions on BOTH paths — create (`client.py:2182-2183`) and resume (`client.py:2858-2859`): `if tool.metadata is not None: definition["metadata"] = tool.metadata`. The provider's duck-typed `SDKToolWrapper` lacked it, so every tool-forwarding turn would raise `AttributeError: 'SDKToolWrapper' object has no attribute 'metadata'` — the exact `defer` failure mode from v1.12, reachable only by an E2E that exercises the real tool-definition builder (not the mocked unit suite or tool-less live smoke). `SDKToolWrapper.metadata` added, defaulting to `None` (omits the wire key = byte-identical pre-v1.0.7 payload); Amplifier attaches no host-defined tool metadata. The existing Tier-6 structural guard (`test_sdk_assumptions.py`) already fails RED on any unmirrored SDK `Tool` field; a v1.0.7 wire-omission regression test (`tests/test_sdk_boundary_contract.py::test_wrapper_survives_sdk_v107_tool_definition_build`) additionally pins that `metadata is None` omits the key. Also: 6 new v1.0.7 SDK session-event types classified as DROP (config-driven), pinned to exact DROP in `tests/test_event_classifications.py`.
- **Update:** 2026-06-21 — Client Lifecycle annotated with the v1.0.2 graceful-shutdown teardown-latency observation. A real-world WSL E2E probe of the provider's `close()`→SDK `stop()` path shows a clean teardown takes ~12s ONCE PER LIFECYCLE: the graceful runtime-shutdown RPC acks in <1s (`client.py:1455` success branch, not `:1462` fail), then the drained CLI process does not self-exit so the bounded `wait(timeout=10)` (`client.py:1491-1496`) elapses and `terminate()` (`:1498`) reaps it — bounded, deterministic, zero orphans, no SIGKILL, NOT per-turn (runtime reused across turns). SDK-owned behavior; provider only calls `stop()`. No source change.
- **Update (v1.12):** 2026-06-21 — ToolForwarding hardened for v1.0.2. The SDK's `copilot.tools.Tool` gained a `defer: Literal["auto","never"] | None` field (installed v1.0.2 `tools.py:65`); the SDK reads it when building tool wire-definitions (`client.py:1810-1811` and `:2391-2392`: `if tool.defer is not None: definition["defer"] = tool.defer`). The provider's duck-typed `SDKToolWrapper` lacked it, so every tool-forwarding turn raised `AttributeError: 'SDKToolWrapper' object has no attribute 'defer'` — a real production blocker not reached by the mocked unit suite or the tool-less live smoke suite (neither exercises the real tool-definition builder). `SDKToolWrapper.defer` added, defaulting to `None` (omits the wire key = byte-identical pre-v1.0.2 payload); Amplifier pre-loads all tools at the kernel layer, so the SDK's lazy tool-search deferral stays off. A new Tier-6 structural guard introspects the real `copilot.tools.Tool` field set against the wrapper so a FUTURE SDK tool-field addition fails RED before E2E.
- **Update (v1.11):** 2026-06-21 — SDK bumped b10 → v1.0.2 (GA, 1.0.1, 1.0.2). MinimalMode extended from MUST:1-15 to MUST:1-16: v1.0.2 adds a mode-gated `memory` session capability whose empty-mode default helper `_memory_default` (installed v1.0.2 `_mode.py:264-276`) returns `{"enabled": False}` only when `mode == "empty"`; our adapter ships `mode="copilot-cli"`, so leaving `memory` unset hands session-memory control to the bundled CLI. Pinned to `{"enabled": False}` (MUST:16). The b10→v1.0.2 span is non-breaking per the SDK diff analysis + freeze-diff battery: the only production wire-shape change is the `memory` emit plus three config-driven event drops (see event-vocabulary 1.4). v1.0.2 also lands a graceful runtime shutdown on the once-per-lifecycle `stop()` path, bounded by `_RUNTIME_SHUTDOWN_TIMEOUT_SECONDS=10` (NOT per-turn).
- **Update (v1.10):** 2026-06-01 — MinimalMode extended from MUST:1-6 to MUST:1-15. b10 added 8 new `create_session` kwargs gating SDK-internal capabilities (session store, skills loader, file hooks, host git, on-demand instruction discovery, embedding retrieval, embedding cache storage, MCP OAuth token storage), plus the pre-existing b9 `enable_session_telemetry` consolidated here. Helpers at b10 `_mode.py:185-258` only collapse `None` to defaults when `mode == "empty"`; our adapter ships `mode="copilot-cli"` (`sdk_adapter/client.py:419-424`), so leaving any kwarg unset hands control to the bundled CLI. Explicit pin is a real wire-shape change, not intent-pinning. v1.10 pins the 9th mode-gated default (`mcp_oauth_token_storage`) and corrects the v1.9 claim that `mcp_servers={}` foreclosed its wire-emit — it does not; the emit is independent at b10 `client.py:1863-1865`. v1.8 SDKSurface clauses verified byte-compatible against b10 — no production source change beyond the 9 MinimalMode emits.
- **History:**
  - **1.17** - SDK `microsoft-copilot-sdk` 2.0.6: Import Quarantine MUST:5-7 updated (distribution name; `ModelCapabilitiesOverrideLimits` replaces `ModelLimitsOverride`; `copilot.generated.*` carve-out removed, public `copilot.rpc` imports used). Auth/MinimalMode/Session/ToolForwarding clauses re-expressed against the grouped `create_session` options and the `mode="coding-agent"` / spawned `runtime=` constructor; `SDKToolWrapper` gained `exposure` and `only_overrides_built_in_tool`. Guards: `tests/test_sdk_boundary_quarantine.py::test_private_generated_package_is_never_imported`; `tests/test_sdk_assumptions.py::TestSDKToolWrapperCoversSDKToolSurface`; `tests/test_sdk_boundary_contract.py`. Companion event change: 3 new explicit DROP entries in `events.yaml`. BinaryResolution:MUST:1-9 retired (pure-Python wheel; the SDK downloads and prepares its own runtime); MUST:10 kept. MinimalMode:MUST:19-20 added.
  - **1.16** - SDK v1.0.35: ToolForwarding:MUST:2 extended (`SDKToolWrapper.namespace: Any = None` and `SDKToolWrapper.idempotent: bool = False`, mirroring `copilot.tools.Tool`; `None` / `False` omit the wire keys). SDKSurface:MUST:6 extended with `client_turn_id`. Guards: `tests/test_sdk_assumptions.py::TestSDKToolWrapperCoversSDKToolSurface` fails RED without the new fields; `TestCopilotSessionSendSignaturePin` pins the `send` kwargs. Companion event change: 17 new explicit DROP entries in `events.yaml`.
  - **1.15** - SDK v1.0.15: ToolForwarding:MUST:2 extended (`SDKToolWrapper.is_terminal: bool = False`, mirroring `copilot.tools.Tool.is_terminal`, read at `client.py:2617-2618` create and `:3407-3408` resume; `False` omits the `"isTerminal"` wire key). MinimalMode:MUST:17 (`custom_agents_local_only=True`) and MUST:18 (`enable_experimental_mode=False`) added for the two new v1.0.15 mode-gated helpers. Pinning `custom_agents_local_only` makes the SDK send one post-create `session.options.update` RPC per session (`_post_create_options_patch` returns a non-empty patch in copilot-cli mode when any option is non-None). SDKSurface:MUST:6 extended with `source` / `response_schema`. Guards: the Tier-6 field-set introspection (`tests/test_sdk_assumptions.py::TestSDKToolWrapperCoversSDKToolSurface`) fails RED without `is_terminal`; `tests/test_sdk_boundary_contract.py::test_wrapper_survives_sdk_v1015_tool_definition_build` replays the v1.0.15 definition loop and pins `is_terminal is False => key omitted`; `test_no_unpinned_sdk_mode_gated_capability` enforces MUST:17-18. Companion event change: 30 new explicit DROP entries in `events.yaml` (10 more covered by the existing `permission.*` / `skill.*` / `subagent.*` wildcards).
  - **1.14** — SDK v1.0.7: ToolForwarding:MUST:2 extended — `SDKToolWrapper` gains `metadata: dict[str, Any] | None = None`, mirroring the SDK's own `copilot.tools.Tool.metadata` (installed v1.0.7 `tools.py:78`). The SDK reads `tool.metadata` building tool wire-definitions on BOTH the create (`client.py:2182-2183`) and resume (`client.py:2858-2859`) paths; the duck-typed wrapper lacking it would raise `AttributeError` on every tool-forwarding turn — the identical failure mode to `defer` (v1.12), unreachable by the mocked unit suite or tool-less live smoke, only by an E2E exercising the real tool-definition builder. `None` default omits the `"metadata"` wire key (byte-identical pre-v1.0.7 payload); Amplifier attaches no opaque host-defined tool metadata. Guards: the durable Tier-6 field-set introspection (`tests/test_sdk_assumptions.py`) fails RED on any future unmirrored SDK `Tool` field; `tests/test_sdk_boundary_contract.py::test_wrapper_survives_sdk_v107_tool_definition_build` replays the v1.0.7 definition loop and pins `metadata is None ⇒ key omitted`. Companion event change: 6 new v1.0.7 session-event types classified DROP (config-driven, event-vocabulary), pinned to exact DROP in `tests/test_event_classifications.py`.
  - **1.13** — SDK v1.0.2: Client Lifecycle annotated (no source change) with the observed graceful-shutdown teardown cost from the real-world WSL E2E. Provider `close()`→SDK `stop()` takes ~12s ONCE PER LIFECYCLE: graceful runtime-shutdown RPC acked <1s (`client.py:1455` success branch, `runtime shutdown complete`; the `:1462` fail branch never fires), then the drained CLI process does not self-exit so the bounded `wait(timeout=_RUNTIME_SHUTDOWN_TIMEOUT_SECONDS=10)` (`client.py:1491-1496`) elapses and `terminate()` (`:1498`) reaps it. Bounded, deterministic, zero orphans, no SIGKILL. Runtime reused across turns so the cost is lifecycle-end only, never per-turn. SDK-owned; the provider only invokes `stop()`.
  - **1.12** — SDK v1.0.2: ToolForwarding:MUST:2 extended — `SDKToolWrapper` gains `defer: Literal["auto","never"] | None = None`, mirroring the SDK's own `copilot.tools.Tool.defer` (installed v1.0.2 `tools.py:65`). The SDK reads `tool.defer` building tool wire-definitions (`client.py:1810-1811`, `:2391-2392`); the duck-typed wrapper lacking it raised `AttributeError` on every tool-forwarding turn — a real blocker not reachable by the mocked unit suite or the tool-less live smoke suite, only by an E2E that exercises the real tool-definition builder. `None` default omits the `"defer"` wire key (byte-identical pre-v1.0.2 payload); Amplifier pre-loads tools at the kernel layer so lazy tool-search deferral has no meaning here. Durable guard added: `tests/test_sdk_assumptions.py::TestSDKToolWrapperCoversSDKToolSurface` introspects the real `Tool` dataclass field set (⊆ wrapper, `require_sdk`-gated, allowlist+hygiene), so a future SDK tool-field addition fails RED before E2E rather than crashing a live turn.
  - **1.11** — SDK v1.0.2: MinimalMode:MUST:16 added — `memory={"enabled": False}`, the 10th SDK mode-gated capability default. Identical in mode-gating pattern to MUST:13/MUST:15: under `mode="copilot-cli"` the helper `_memory_default` (installed v1.0.2 `_mode.py:264-276`) returns its empty-mode value ONLY when `mode == "empty"`, so the bundled-CLI default applies unless pinned. The empty-mode value is a dict `{"enabled": False}` (as in MUST:1's `infinite_sessions`, NOT the `"in-memory"` string of MUST:13/15). Pinned to mirror the SDK's own empty-mode default; Amplifier owns all context/memory and runs ephemeral per-`complete()` sessions (deny-destroy). The b10→v1.0.2 span (GA, 1.0.1, 1.0.2) is non-breaking per the SDK diff analysis + freeze-diff battery; the sole production wire-shape change is the `memory` emit (plus three config-driven event drops, event-vocabulary 1.4). v1.0.2 shifted the `_mode.py` line ranges, so MUST:16's offsets are version-tagged and not contiguous with the b10 block.
  - **1.10** — SDK v1.0.0b10: MinimalMode:MUST:15 added — `mcp_oauth_token_storage="in-memory"`, the 9th and final SDK mode-gated capability default. Corrects the v1.9 rationale that scoped this switch out: the `mcpOAuthTokenStorage` wire-emit (b10 `client.py:1863-1865`) is an INDEPENDENT `if mcp_oauth_token_storage is not None` block, NOT gated by the `mcpServers` emit (b10 `client.py:1860-1861`), so `mcp_servers={}` (MUST:3) does not foreclose it. Under `mode="copilot-cli"` the helper `_mcp_oauth_token_storage_default` (b10 `_mode.py:251-258`) returns `None` — byte-identical in shape to `_embedding_cache_storage_default` (b10 `_mode.py:201-208`, MUST:13) — so the bundled-CLI default applies unless pinned. Pinned `"in-memory"` to mirror the SDK's own empty-mode default and MUST:13. The only reason there was no live exposure at v1.9 is one level up (no MCP servers ⇒ no OAuth flow), a silent coupling now removed. Closure hardened: `test_no_unpinned_sdk_mode_gated_capability` runtime-enumerates the `_mode` mode-gated helpers so a future 10th default fails loudly. `manage_schedule_enabled` / `coauthor_enabled` remain out of scope — see the MinimalMode Out-of-scope subsection.
  - **1.9** — SDK v1.0.0b10: MinimalMode:MUST:7-14 added (`enable_session_store=False`, `enable_skills=False`, `enable_file_hooks=False`, `enable_host_git_operations=False`, `enable_on_demand_instruction_discovery=False`, `skip_embedding_retrieval=True`, `embedding_cache_storage="in-memory"`, `enable_session_telemetry=False`). Mode-mismatch rationale: b10 `_mode.py:175-182` `_empty_mode_bool_default` returns `empty_default` ONLY when `mode == "empty"`; our adapter mode is `copilot-cli`. Wire emit at b10 `client.py:1852-1905` only serializes a kwarg when non-`None`. Sub-clauses recorded in MinimalMode constraint + test-anchor tables. Telemetry is pinned `False` because b10 `client.py:1651-1656` documents telemetry as ON-by-default for GitHub-authenticated sessions (our auth path); leaving the kwarg unset would silently opt the provider in. (`mcp_oauth_token_storage` is addressed separately at v1.10 — see above.)
  - **1.8** — SDK v1.0.0b9: SDKSurface:MUST:6 corrected — `copilot.session.CopilotSession.send` accepts four keyword-only kwargs (`attachments`, `mode`, `agent_mode`, `request_headers`), not three. Anchor: b9 `session.py:L1154-L1160`. Test fixture at `tests/fixtures/sdk_mocks.py:L184-L192` already mirrored this shape; only the contract clause was stale. No production source change.
  - **1.7** — SDK v1.0.0b9: `SubprocessConfig` removed (b7) — confirmed absent from b9 `copilot/__init__.py:L1-L274` and `copilot/client.py:L100-L115`; `CopilotClient.__init__` is keyword-only (b9 `client.py:L1051-L1067`); `PermissionRequestResult` is the type alias `PermissionDecision | PermissionNoResult` (b9 `session.py:L270`); permission-denial uses `PermissionDecisionReject()` imported from `copilot.generated.rpc` (b9 `session.py:L29-L57` imports the variant; b9 root `__init__.py:L94, L203` re-exports the alias but not the variants).
  - **1.6** — SDK v1.0.0b4: `ModelBilling.multiplier` is now `float | None = None`; `ModelBilling.from_dict` no longer raises when `multiplier` is absent. Fresh installs and the model-discovery / configure-wizard paths (`amplifier init`, `amplifier provider models`, `provider edit`) were hard-broken on v0.3.0 once GitHub stopped emitting `multiplier`. The `complete()` runtime path was unaffected. New regression tests under `SDKSurface:MUST:7` pin the tolerance so any future SDK re-tightening fails loudly here.
  - **1.5** — `SessionHandle` reframed as a façade delegating `on`/`send`/`abort` to a private `_raw_session`; lifecycle (`connect`/`disconnect`/`destroy`) owned by `client.session()` (`sdk_adapter/client.py`). Four normative bullets registered as `Types:MUST:4..7` covering `_raw_session` privacy, narrow surface, no lifecycle on handle, and construction-time `session_id` capture. Anchor IDs `:1..:3` unchanged.
  - **1.4** — SDK v0.3.0: `PermissionRequestResult` fields `rules`/`feedback`/`message`/`path` removed; kind literals renamed (`denied-by-rules` → `reject`, etc.). Fallback chains collapsed to direct imports (`copilot` for SubprocessConfig, `copilot.session` for PermissionRequestResult). `make_permission_denied()` factory added to `_imports.py`; `client.py` now expresses intent only.
  - **1.3** — SDK v0.2.1: copilot/types.py deleted. Multi-level fallback required for any type that lived there.
  - **1.2** — SDK v0.2.0 API: SubprocessConfig, create_session kwargs, send(prompt)

---

## Overview

The SDK Adapter is **THE MEMBRANE** — the only place in the codebase where SDK imports are allowed. No SDK type crosses this boundary. Domain code never imports from SDK.

This contract ensures the provider remains testable, maintainable, and isolated from SDK changes.

---

## The Import Quarantine

### MUST Constraints

1. **MUST** confine ALL SDK imports to `sdk_adapter/` package
2. **SHOULD** consolidate SDK imports into ONE file (`_imports.py`)
   > **Note:** Currently SDK imports are spread across multiple files in sdk_adapter/. Target: create _imports.py to quarantine all SDK imports.
3. **MUST NOT** allow SDK imports in ANY module outside `sdk_adapter/`
4. **MUST NOT** export SDK types from `sdk_adapter/__init__.py`
5. **MUST** fail at import time with a clear error if `microsoft-copilot-sdk` is not installed (eager dependency check)
6. **MUST** use direct imports for the currently pinned SDK version. Multi-level fallback chains are only needed when supporting a version range that spans a breaking import reorganisation. With `==2.0.6`, the canonical locations are: `CopilotClient`, `RuntimeConnection` and `ModelCapabilitiesOverride` from the `copilot` root (`CopilotClient.__init__` is keyword-only per `SDKSurface:MUST:8`); `PermissionRequestResult` from `copilot.session` (type alias `PermissionDecision | PermissionNoResult` — NOT a constructor); `PermissionDecisionReject`, `ModelCapabilitiesOverrideLimits` and `ModelsListRequest` from `copilot.rpc`. If an import moves in a future version, update the pin AND the import together.
7. **MUST NOT** import from `copilot.generated.*` or `copilot._generated` anywhere. The SDK treats the generated package as private; every symbol the membrane needs is re-exported from a public module (see MUST:6).
8. **MUST** encapsulate SDK constructor calls — including field names and Literal values — inside `_imports.py`. Other modules call factories (e.g., `make_permission_denied()`), not SDK constructors directly.

### SDK Version History (Import Changes)

#### SDK v0.3.0 — `PermissionRequestResult` reduced to kind-only; kind literals renamed

| Field | v0.2.2 | v0.3.0 |
|-------|--------|--------|
| `kind` | `"denied-by-rules"`, `"approved"`, … (6 values) | `"approve-once"`, `"reject"`, `"user-not-available"`, `"no-result"` |
| `rules` | present | **removed** |
| `feedback` | present | **removed** |
| `message` | present | **removed** |
| `path` | present | **removed** |

`SubprocessConfig` added `session_idle_timeout_seconds: int | None` (optional, unused by provider).

#### SDK v0.2.1 (2026-03-20) — `copilot.types` deleted (PR #871, brettcannon)

`copilot/types.py` was removed. Types redistributed to semantically owning modules:

| Type | v0.2.0 location | v0.2.1-b6 location | b10 status |
|------|-----------------|---------------------|------------|
| `PermissionRequestResult` | `copilot.types` | `copilot.session` | Type alias in `copilot.session` |
| `PermissionHandler` | `copilot.types` | `copilot.session` | `copilot.session` |
| `SubprocessConfig` | `copilot.types` | `copilot.client` | Removed in b7 |
| Tool types | `copilot.types` | `copilot.tools` | `copilot.tools` |

### Directory Structure

```
sdk_adapter/
├── __init__.py          # Exports ONLY domain types and the client wrapper
├── _imports.py          # THE ONLY FILE with SDK imports (quarantined)
├── types.py             # Domain type definitions (SessionHandle, DomainEvent, SessionConfig)
├── client.py            # SDK session lifecycle (create, send, close)
├── extract.py           # SDK event → domain type extraction
├── event_helpers.py     # Event classification and translation helpers
├── tool_capture.py      # Tool capture handler (sdk-protection.md)
└── model_translation.py # SDK ModelInfo → CopilotModelInfo translation
```

---

## Membrane API Pattern

The `sdk_adapter/` package exposes a **public API** via `__init__.py`. All other modules are internal.

### MUST Constraints

1. **MUST** import from `sdk_adapter` (the package), NOT from `sdk_adapter._imports` (internal)
2. **MUST** re-export any utilities needed by domain code via `sdk_adapter/__init__.py`
3. **MUST NOT** allow domain code to reach into private modules (`_imports.py`)

### Example

**WRONG — Bypasses membrane:**
```python
# ❌ Domain code reaching into private module
from amplifier_module_provider_github_copilot.sdk_adapter._imports import CopilotClientWrapper
```

**RIGHT — Uses membrane API:**
```python
# ✓ Domain code uses public API
from amplifier_module_provider_github_copilot.sdk_adapter import CopilotClientWrapper
```

### Rationale

- **Encapsulation**: Internal restructuring doesn't break domain code
- **Testability**: Single mock target for SDK utilities
- **Discoverability**: `__init__.py` documents the public API

### Test Anchors

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:Membrane:MUST:1` | Import from sdk_adapter, not _imports |
| `sdk-boundary:Membrane:MUST:2` | Re-export utilities via __init__.py |
| `sdk-boundary:Membrane:MUST:3` | No domain code imports from _imports |

---

## Type Translation Rules

### MUST Constraints

1. **MUST** translate SDK types to domain types at the boundary
2. **MUST** use decomposition, not wrapping
3. **MUST NOT** pass SDK types through the boundary
4. **MUST** expose only opaque domain handles (façade objects whose private state is hidden behind a stable, narrow surface) — never raw SDK object references

### Decomposition Pattern

**WRONG — Wrapping:**
```python
# ❌ SDK type leaks through wrapper
class SessionWrapper:
    def __init__(self, sdk_session: CopilotSession):
        self._session = sdk_session  # SDK type stored
```

**RIGHT — Decomposition (façade + decomposed events):**
```python
# ✓ Façade hides the SDK session; raw reference is private
class SessionHandle:
    __slots__ = ("_raw_session", "session_id", "_ping", "_connection_check_interval")

    def __init__(self, raw_session: Any, session_id: str | None = None) -> None:
        self._raw_session = raw_session  # private — never exposed
        self.session_id = session_id or getattr(raw_session, "session_id", "unknown")

    def on(self, handler: Callable[[Any], None]) -> Callable[[], None]: ...
    async def send(self, prompt: str, *, attachments: list[dict[str, Any]] | None = None) -> None: ...
    async def abort(self) -> None: ...

# ✓ SDK event decomposed to domain primitives
@dataclass
class DomainEvent:
    type: str
    data: dict[str, Any]  # Decomposed, not SDK object
```

---

## Domain Types

### SessionHandle

```python
# Façade class wrapping the raw SDK session.
# NOT a string alias and NOT a registry-keyed entry — both patterns
# leak SDK-session ownership across the membrane (see "Why not a
# string alias?" rationale below).
class SessionHandle:
    __slots__ = ("_raw_session", "session_id")
    # on / send / abort delegate to the private _raw_session
```

- `Types:MUST:4` — **MUST** keep `_raw_session` private: no public attribute, no accessor returning it (`sdk_adapter/types.py:74,83`).
- `Types:MUST:5` — **MUST** expose only `on(handler) → unsubscribe`, `await send(prompt, *, attachments=None)`, `await abort()`, `await wait_for_disconnect()`, plus the attribute `session_id: str`. The connection waiter uses an injected public SDK `ping` callable and raises only for real transport failures; it must never convert elapsed time into failure or expose the raw client/session.
- `Types:MUST:6` — **MUST NOT** expose lifecycle (`connect` / `disconnect` / `destroy` / `close`) on the handle; lifecycle is owned by the `client.session()` async context manager in `sdk_adapter/client.py`.
- `Types:MUST:7` — **MUST** assign `session_id` exactly once in `__init__` from the raw SDK session (`copilot.session.CopilotSession.session_id`); provider code MUST NOT reassign it. Callers **SHOULD** treat it as read-only — `__slots__` constrains attribute names but does not block reassignment of declared slots; a `__setattr__` guard or `frozen` dataclass is tracked as a code-level follow-up.

> **Why not a string alias?** A string-only handle forces an internal SDK-session registry, which leaks lifetime ownership across the membrane and complicates abort/cleanup. The façade pattern colocates the raw reference with its narrow surface, keeps the membrane self-contained, and matches the implementation at `sdk_adapter/types.py:61-120`. See `TypeTranslation:MUST:3` and `TypeTranslation:MUST:4`.

### DomainEvent

```python
@dataclass
class DomainEvent:
    type: str  # "CONTENT_DELTA", "TOOL_CALL", etc.
    data: dict[str, Any]
```

- **MUST** be a pure Python dataclass
- **MUST NOT** contain SDK event objects
- **MUST** use primitive types and dicts

---

## SDK Event Structure (v0.1.33+)

**Reference:** SDK SessionEvent structure from microsoft-copilot-sdk

This section documents the **actual** SDK event structure for use in mocks and tests.
Provider code MUST extract content from these locations:

### SessionEvent Envelope

```python
@dataclass
class SessionEvent:
    data: Data              # Event payload (all fields nested here)
    id: UUID               # Unique event identifier
    timestamp: datetime    # ISO 8601 timestamp
    type: SessionEventType # Enum discriminator
    ephemeral: bool | None # True for transient events
    parent_id: UUID | None # Previous event in chain
```

### Content Location by Event Type

| SDK Event Type | Content Field | Python Accessor |
|----------------|---------------|-----------------|
| `assistant.message_delta` | `deltaContent` | `event.data.delta_content` |
| `assistant.reasoning_delta` | `deltaContent` | `event.data.delta_content` |
| `assistant.message` | `content` | `event.data.content` |
| `assistant.reasoning` | `content` | `event.data.content` |

### CRITICAL: There is NO `event.text` Field

**WRONG (fabricated):**
```python
text = event.text  # ❌ This field does not exist
```

**RIGHT (real SDK):**
```python
text = event.data.delta_content  # ✓ For streaming deltas
text = event.data.content        # ✓ For complete messages
```

### Mock Fixture Pattern

Test fixtures MUST match this structure:

```python
@dataclass
class MockData:
    delta_content: str | None = None
    content: str | None = None
    message_id: str | None = None
    reasoning_id: str | None = None

@dataclass  
class MockSDKEvent:
    type: str
    data: MockData
```

### Test Anchors

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:EventShape:MUST:1` | Mock events have nested data attribute |
| `sdk-boundary:EventShape:MUST:2` | delta_content in data, not event.text |
| `sdk-boundary:EventShape:MUST:3` | Test mocks match SDK structure |

---

### SessionConfig

```python
@dataclass
class SessionConfig:
    """Field names reflect SDK reality, not aspirational contract naming.
    
    SDK uses 'system_prompt' not 'system_message'.
    """
    model: str
    system_prompt: str | None = None  # Becomes SDK system_message.content
    max_tokens: int | None = None
```

- **MUST** use primitives (str, dict, list)
- **MUST NOT** use SDK config types
- **NOTE**: Actual SDK session config uses `system_message: {mode, content}` dict,
  not a simple string. The SessionConfig dataclass captures intent; client.py
  transforms it to SDK format.

---

## Tool Forwarding Contract

The SDK has **three separate parameters** for tool configuration:

| Parameter | Type | Purpose |
|-----------|------|---------|
| `tools.definitions` | `list[Tool]` | **Custom tool definitions** — Amplifier's tools for the LLM |
| `tools.available_tools` | `list[str]` | Built-in tool **name allowlist** — empty list disables all SDK built-ins |
| `tools.excluded_tools` | `list[str]` | Built-in tool **name denylist** — ignored if `available_tools` is set |

### MUST Constraints

1. **MUST** forward `ChatRequest.tools` to the SDK session as `tools.definitions` (omitted when no tools are provided)
2. **MUST** convert Amplifier `ToolSpec` objects to SDK-compatible objects with required attributes
3. **MUST** set `tools.available_tools` to the list of Amplifier tool names (allowlist strategy per deny-destroy:Allowlist:MUST:1)
4. **MUST** set `overrides_built_in_tool=True` on all user tools (per deny-destroy:ToolSuppression:MUST:2)
5. **MUST NOT** confuse `tools.definitions` (custom definitions) with `tools.available_tools` (built-in allowlist)

### SDK Tool Format

The SDK iterates tools and accesses **attributes** (not dict keys):

```python
for tool in tools:
    definition = {"name": tool.name, "description": tool.description}
    if tool.parameters:
        definition["parameters"] = tool.parameters
    if tool.overrides_built_in_tool:  # ← MUST exist as attribute
        definition["overridesBuiltInTool"] = True
    if tool.skip_permission:          # ← MUST exist as attribute
        definition["skipPermission"] = True
    if tool.defer is not None:        # ← SDK v1.0.2 reads tool.defer (client.py:1810-1811, :2391-2392)
        definition["defer"] = tool.defer
    if tool.metadata is not None:     # ← SDK v1.0.7 reads tool.metadata (client.py:2182-2183, :2858-2859)
        definition["metadata"] = tool.metadata
    if tool.is_terminal:              # ← SDK v1.0.15 reads tool.is_terminal (client.py:2617-2618, :3407-3408)
        definition["isTerminal"] = True
    # SDK v1.0.35+ builds the definition in session.py `_tool_to_wire_definition`
    # and also reads tool.namespace, tool.idempotent, tool.exposure and
    # tool.only_overrides_built_in_tool (None / False => key omitted)
```

**Required attributes on each tool object:**
- `name: str` — tool name
- `description: str` — tool description
- `parameters: dict | None` — JSON Schema (optional)
- `overrides_built_in_tool: bool` — set to `True` to avoid SDK "conflicts with built-in" error for tools like "bash" (we disable built-ins via available_tools=[] anyway)
- `skip_permission: bool` — set to `False` (Amplifier handles permissions)
- `handler: None` — **MUST exist** (SDK checks handler attribute); set to `None` so SDK skips handler registration (Amplifier handles tools at kernel layer)
- `defer: Literal["auto", "never"] | None` — **MUST exist** (SDK v1.0.2 reads `tool.defer` when building tool definitions); set to `None` so the `defer` key is omitted from the wire payload (exact pre-v1.0.2 behavior). Amplifier pre-loads all tools at the kernel layer, so the SDK's lazy tool-search deferral stays off. Mirrors the SDK's own `copilot.tools.Tool.defer` field.
- `metadata: dict[str, Any] | None` — **MUST exist** (SDK v1.0.7 reads `tool.metadata` when building tool definitions — `client.py:2182-2183` create, `:2858-2859` resume); set to `None` so the `metadata` key is omitted from the wire payload (exact pre-v1.0.7 behavior). Opaque host-defined tool metadata; Amplifier attaches none. Mirrors the SDK's own `copilot.tools.Tool.metadata` field (installed v1.0.7 `tools.py:78`).
- `is_terminal: bool` - **MUST exist** (SDK v1.0.15 reads `tool.is_terminal` when building tool definitions: `client.py:2617-2618` create, `:3407-3408` resume); set to `False` so the `isTerminal` key is omitted from the wire payload (exact pre-v1.0.15 behavior). A terminal tool ends the agent turn after a successful call; the provider never requests that, because Amplifier's orchestrator owns tool execution (deny-destroy:NoExecution:MUST:3). Mirrors the SDK's own `copilot.tools.Tool.is_terminal` field (installed v1.0.15 `tools.py:93`).
- `namespace: Any` - **MUST exist** (SDK v1.0.35 reads `tool.namespace` when building tool definitions, `session.py` `_tool_to_wire_definition`); set to `None` so the key is omitted from the wire payload. Experimental tool-discovery grouping; Amplifier pre-loads all tools, so it is never set. Mirrors `copilot.tools.Tool.namespace`.
- `idempotent: bool` - **MUST exist** (SDK v1.0.35 reads `tool.idempotent` in the same builder); set to `False` so the key is omitted from the wire payload. A retry-safety hint for the runtime; the SDK never executes a forwarded tool (deny-destroy:NoExecution:MUST:3), so it carries no meaning here. Mirrors `copilot.tools.Tool.idempotent`.
- `exposure: Any` - **MUST exist** (SDK 2.0 reads `tool.exposure` in the same builder); set to `None` so the key is omitted from the wire payload. Mirrors `copilot.tools.Tool.exposure`; Amplifier pre-loads all tools, so it is never set.
- `only_overrides_built_in_tool: bool` - **MUST exist** (SDK 2.0 reads it in the same builder); set to `False` so the key is omitted from the wire payload. The provider already marks its tools with `overrides_built_in_tool=True`; this narrower variant is never requested. Mirrors `copilot.tools.Tool.only_overrides_built_in_tool`.

**Implementation:** Use `SDKToolWrapper` dataclass from `sdk_adapter/types.py`:
```python
# sdk_adapter/types.py — SDKToolWrapper and convert_tools_for_sdk()
@dataclass
class SDKToolWrapper:
    name: str
    description: str
    parameters: dict[str, Any] | None = None
    overrides_built_in_tool: bool = False
    skip_permission: bool = False
    handler: Any = None  # SDK checks this; None skips handler registration
    defer: Literal["auto", "never"] | None = None  # SDK v1.0.2 reads tool.defer; None = not deferred (omitted from wire)
    metadata: dict[str, Any] | None = None  # SDK v1.0.7 reads tool.metadata; None = omitted from wire (pre-v1.0.7 payload)
    is_terminal: bool = False  # SDK v1.0.15 reads tool.is_terminal; False = omitted from wire (pre-v1.0.15 payload)
    namespace: Any = None  # SDK v1.0.35 reads tool.namespace; None = key omitted from wire
    idempotent: bool = False  # SDK v1.0.35 reads tool.idempotent; False = key omitted from wire
    exposure: Any = None  # SDK 2.0 reads tool.exposure; None = key omitted from wire
    only_overrides_built_in_tool: bool = False  # SDK 2.0 reads it; False = key omitted from wire

def convert_tools_for_sdk(tools: list[Any]) -> list[SDKToolWrapper]:
    # Handles both ToolSpec objects (attribute access) and dicts
    ...
```

**Why not SDK `Tool` dataclass?** SDK `Tool` requires a `handler: ToolHandler` callable
with actual implementation. Amplifier tools have handlers at the kernel layer, not the
provider layer. `SDKToolWrapper` with `handler=None` provides required attributes
without importing SDK types, and causes SDK to skip handler registration.

### Why This Matters

Without tool definitions in `tools.definitions`:
- The LLM has no tool definitions to invoke
- LLM writes fake tool patterns as text (`<function_calls>`, `[Tool Call:]`)
- Provider returns raw text instead of structured `tool_calls`
- Foundation cannot render `🔧 Using tool:` formatting

### Input Tool Formats

The provider accepts tools from ChatRequest in two formats:

1. **Nested format** (OpenAI-style): `{"function": {"name": "...", "description": "...", "parameters": {...}}}`
   - Used when tools originate from OpenAI-compatible schemas
   
2. **Flat format** (Amplifier-native): `{"name": "...", "description": "...", "parameters": {...}}`
   - Used by Amplifier's internal `ToolSpec` Pydantic model (see `message_models.py`)

Both formats are valid and the provider handles them transparently during conversion to SDK format (SimpleNamespace objects).

### Test Anchors

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:ToolForwarding:MUST:1` | tools from ChatRequest forwarded as tools.definitions |
| `sdk-boundary:ToolForwarding:MUST:2` | Amplifier tools converted to SDK format |
| `sdk-boundary:ToolForwarding:MUST:3` | available_tools set to tool names allowlist when tools provided; empty list when no tools |
| `sdk-boundary:ToolForwarding:MUST:4` | tools and available_tools not conflated |

---

## Translation Functions

### Event Translation

```python
def translate_sdk_event(sdk_event: Any, config: EventConfig) -> DomainEvent | None:
    """
    Translate SDK event to domain event.
    
    - MUST classify per config (BRIDGE/CONSUME/DROP)
    - MUST return None for DROP events
    - MUST NOT expose SDK event internals
    """
```

### Error Translation

```python
def translate_sdk_error(exc: Exception, config: ErrorConfig) -> LLMError:
    """
    Translate SDK exception to domain exception.
    
    - MUST NOT raise (always returns)
    - MUST preserve original in .original attribute
    - MUST use config patterns (no hardcoded mappings)
    """
```

---

## Session Configuration Contract

The options passed to `client.create_session()` MUST satisfy these constraints. SDK 2.0 groups them; names below use `group.option` form.

### MUST Constraints

1. **MUST** set `tools.available_tools` to the list of Amplifier tool names (allowlist)
2. **MUST** always send `system_message.mode: "replace"`, with empty content when the caller gave no system message. The provider is a dumb pipe: the SDK's default agent prompt (persona, tool list, host cwd) MUST never reach the model.
3. **MUST** set `permissions.on_request` on every session. The SDK leaves requests pending when it is omitted, so the deny handler is always passed.
4. **MUST** set `events.streaming: true` for event-based tool capture
5. **MUST** pass the deny hook via `hooks.handlers.on_pre_tool_use` at creation time (NOT registered after)
6. **MUST NOT** pass options that `create_session` does not accept
7. **MUST** classify every option of the SDK's `create_session` as either set by the provider (pinned or per request) or waived with a named reason (a control that makes the runtime default safe, or an opt-in input the provider never supplies). An option the SDK adds later is unclassified and MUST fail the build until it is classified.
### Rationale

- **tools.available_tools=<tool_names>**: SDK exposes built-in tools (list_agents, bash, view, edit) by default. Setting `available_tools` to the list of Amplifier tool names creates an allowlist—only those tools are visible to the model. This prevents SDK built-ins from appearing in completions. Note: `available_tools=[]` would disable ALL tools including Amplifier's, so we use a non-empty allowlist.
- **mode="replace"**: With "append", SDK injects "You are GitHub Copilot CLI..." before our system message. With "replace", our bundle persona takes precedence.
- **permissions.on_request**: We deny all permission requests as the first line of defense.
- **events.streaming=true**: Required for event-based tool capture. Non-streaming mode cannot capture tool calls.

---

## SDK Minimal Mode Configuration

**Purpose:** Disable SDK features that Amplifier handles, reducing overhead and ensuring Amplifier is the true orchestrator.

**Evidence:** Sessions `7db2b5f7-28e8-49ca-aa6c-562a65331ec4` (baseline) and `2fa58db6-7a30-4d78-8bf8-e9ad3f4c54bf` showed 57% wall-clock improvement (12.5s → 5.4s) and elimination of compaction processing.

**Option names (SDK 2.0).** The constraint table keeps the original flat option names for traceability. `create_session` takes them grouped:

| Flat name | Passed as |
|-----------|-----------|
| `infinite_sessions`, `enable_session_store`, `skip_embedding_retrieval`, `embedding_cache_storage`, `memory` | `state.infinite_sessions`, `state.enable_cross_session_store`, `state.skip_embedding_retrieval`, `state.embedding_cache_storage`, `state.memory` |
| `enable_config_discovery` | `enable_config_discovery` (unchanged) |
| `mcp_servers`, `mcp_oauth_token_storage` | `mcp.servers`, `mcp.oauth_token_storage` |
| `skill_directories`, `enable_skills` | `skills.directories`, `skills.enabled` |
| `custom_agents`, `custom_agents_local_only` | `agents.definitions`, `agents.local_discovery_only` |
| `commands` | `interaction.commands` |
| `enable_file_hooks` | `hooks.enable_repository_hooks` |
| `enable_host_git_operations` | `git.enable_host_git_operations` |
| `enable_on_demand_instruction_discovery` | `instructions.on_demand_discovery` |
| `skip_custom_instructions` | `instructions.skip_custom_instructions` |
| `enable_session_telemetry` | `github.telemetry_enabled` |
| `enable_experimental_mode` | `experiments.enable_experimental_mode` |

The "pinned because `mode="copilot-cli"`" rationale below now reads `mode="coding-agent"`: the SDK's mode-gated default helpers still fire only when `mode == "empty"`, so every value stays pinned explicitly.

### Constraints

| ID | Constraint | Rationale |
|----|------------|--------|
| sdk-boundary:MinimalMode:MUST:1 | `infinite_sessions` MUST be set to `{"enabled": False}` | Disables SDK compaction — Amplifier handles context management |
| sdk-boundary:MinimalMode:MUST:2 | `enable_config_discovery` MUST be set to `False` | Prevents SDK from scanning for .mcp.json and AGENTS.md — Amplifier provides all config |
| sdk-boundary:MinimalMode:MUST:3 | `mcp_servers` MUST be set to `{}` | Explicit empty — Amplifier routes all tools |
| sdk-boundary:MinimalMode:MUST:4 | `skill_directories` MUST be set to `[]` | Explicit empty — Amplifier has its own skills system |
| sdk-boundary:MinimalMode:MUST:5 | `custom_agents` MUST be set to `[]` | Explicit empty — Amplifier orchestrates agents |
| sdk-boundary:MinimalMode:MUST:6 | `commands` MUST be set to `[]` | Explicit empty — Amplifier handles slash commands |
| sdk-boundary:MinimalMode:MUST:7 | `enable_session_store` MUST be set to `False` | Disables SDK cross-session persistent store — ephemeral per-`complete()` sessions (deny-destroy contract). Pinned because `mode="copilot-cli"` does not invoke the empty-mode default helper at b10 `_mode.py`. |
| sdk-boundary:MinimalMode:MUST:8 | `enable_skills` MUST be set to `False` | Disables SDK skills loader — Amplifier has its own skills system. Stronger than `skill_directories=[]` (MUST:4); pinned for the same reason. |
| sdk-boundary:MinimalMode:MUST:9 | `enable_file_hooks` MUST be set to `False` | Disables SDK file-hook discovery (AGENTS.md walkers) — Amplifier registers a single deny-all hook explicitly. |
| sdk-boundary:MinimalMode:MUST:10 | `enable_host_git_operations` MUST be set to `False` | Disables SDK host-git delegation — Amplifier never delegates git to the SDK; deny-hook already blocks every tool. |
| sdk-boundary:MinimalMode:MUST:11 | `enable_on_demand_instruction_discovery` MUST be set to `False` | Disables SDK on-demand instruction scans — additional scan suppression complementing `enable_config_discovery=False` (MUST:2). |
| sdk-boundary:MinimalMode:MUST:12 | `skip_embedding_retrieval` MUST be set to `True` | Disables SDK embedding-based workspace retrieval — Amplifier owns retrieval/context. Pinned because `mode="copilot-cli"` does not invoke the empty-mode default helper at b10 `_mode.py:193-198`. |
| sdk-boundary:MinimalMode:MUST:13 | `embedding_cache_storage` MUST be set to `"in-memory"` | Prevents persistent disk cache of workspace embeddings — aligns with deny-destroy / ephemeral session. Pinned because `mode="copilot-cli"` does not invoke the empty-mode default helper at b10 `_mode.py:201-208`. |
| sdk-boundary:MinimalMode:MUST:14 | `enable_session_telemetry` MUST be set to `False` | Disables SDK-internal session telemetry — Amplifier owns observability. Pinned because b10 `client.py:1651-1656` documents telemetry as ON-by-default for GitHub-authenticated sessions and our `COPILOT_AGENT_TOKEN` path IS that path; without pin, leaving kwarg `None` lets the bundled CLI emit telemetry by default. |
| sdk-boundary:MinimalMode:MUST:15 | `mcp_oauth_token_storage` MUST be set to `"in-memory"` | Keeps MCP OAuth tokens in RAM — no on-disk token residue across the ephemeral session boundary. Pinned because `mode="copilot-cli"` does not invoke the empty-mode default helper at b10 `_mode.py:251-258`; the wire-emit (b10 `client.py:1863-1865`) is INDEPENDENT of the `mcpServers` emit (`client.py:1860-1861`), so `mcp_servers={}` (MUST:3) does NOT foreclose it. |
| sdk-boundary:MinimalMode:MUST:16 | `memory` MUST be set to `{"enabled": False}` | Disables the SDK v1.0.2 mode-gated session-memory capability — Amplifier owns all context/memory; aligns with deny-destroy / ephemeral per-`complete()` sessions. Pinned because `mode="copilot-cli"` does not invoke the empty-mode default helper at installed v1.0.2 `_mode.py:264-276` (`_memory_default` returns `{"enabled": False}` only when `mode == "empty"`). |
| sdk-boundary:MinimalMode:MUST:17 | `custom_agents_local_only` MUST be set to `True` | Restricts custom-agent loading to local definitions; Amplifier orchestrates agents (complements MUST:5). Pinned because `mode="copilot-cli"` does not invoke the empty-mode default helper at installed v1.0.15 `_mode.py:254-259` (`_custom_agents_local_only_default` returns `True` only when `mode == "empty"`). The non-None value is also applied by one post-create `session.options.update` RPC. |
| sdk-boundary:MinimalMode:MUST:18 | `enable_experimental_mode` MUST be set to `False` | Disables SDK experimental features; Amplifier needs a stable runtime surface. Pinned because `mode="copilot-cli"` does not invoke the empty-mode default helper at installed v1.0.15 `_mode.py:262-267` (`_enable_experimental_mode_default` returns `False` only when `mode == "empty"`); otherwise the runtime decides. |
| sdk-boundary:MinimalMode:MUST:20 | `skip_custom_instructions` MUST be set to `True` | Stops the runtime from loading `AGENTS.md`, `CLAUDE.md` and `.github/copilot-instructions.md` into the prompt. The SDK defaults it only when `mode == "empty"`; under `mode="coding-agent"` a request without a system message surfaced those files. Requests that carry a system message (`mode="replace"`) were never affected. |
| sdk-boundary:MinimalMode:MUST:19 | A `complete()` run from a working directory holding agent-instruction and skill files (`AGENTS.md`, `.github/copilot-instructions.md`, `CLAUDE.md`, `.claude/skills`, `.agents/skills`) MUST NOT surface their content | Copilot is a plain model pipe and Amplifier is the only harness. The pins above are the mechanism; this is the end-to-end guard, so a runtime that starts loading repository context on its own fails on the next SDK bump. |

### Test Anchors

| Anchor | Clause | Test Location |
|--------|--------|---------------|
| `sdk-boundary:MinimalMode:MUST:1` | infinite_sessions disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_infinite_sessions_disabled` |
| `sdk-boundary:MinimalMode:MUST:2` | config discovery disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_config_discovery_disabled` |
| `sdk-boundary:MinimalMode:MUST:3` | mcp_servers empty | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_mcp_servers_empty` |
| `sdk-boundary:MinimalMode:MUST:4` | skill_directories empty | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_skill_directories_empty` |
| `sdk-boundary:MinimalMode:MUST:5` | custom_agents empty | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_custom_agents_empty` |
| `sdk-boundary:MinimalMode:MUST:6` | commands empty | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_commands_empty` |
| `sdk-boundary:MinimalMode:MUST:7` | enable_session_store disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_enable_session_store_disabled` |
| `sdk-boundary:MinimalMode:MUST:8` | enable_skills disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_enable_skills_disabled` |
| `sdk-boundary:MinimalMode:MUST:9` | enable_file_hooks disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_enable_file_hooks_disabled` |
| `sdk-boundary:MinimalMode:MUST:10` | enable_host_git_operations disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_enable_host_git_operations_disabled` |
| `sdk-boundary:MinimalMode:MUST:11` | enable_on_demand_instruction_discovery disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_enable_on_demand_instruction_discovery_disabled` |
| `sdk-boundary:MinimalMode:MUST:12` | embedding retrieval skipped | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_embedding_retrieval_skipped` |
| `sdk-boundary:MinimalMode:MUST:13` | embedding cache in-memory | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_embedding_cache_storage_in_memory` |
| `sdk-boundary:MinimalMode:MUST:14` | session telemetry disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_enable_session_telemetry_disabled` |
| `sdk-boundary:MinimalMode:MUST:15` | mcp oauth token storage in-memory | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_mcp_oauth_token_storage_in_memory` |
| `sdk-boundary:MinimalMode:MUST:16` | memory disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_memory_disabled` |
| `sdk-boundary:MinimalMode:MUST:17` | custom agents local-only | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_custom_agents_local_only_enabled` |
| `sdk-boundary:MinimalMode:MUST:18` | experimental mode disabled | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_enable_experimental_mode_disabled` |
| `sdk-boundary:MinimalMode:MUST:20` | custom instructions skipped | `tests/test_sdk_boundary_contract.py::TestMinimalModeConfig::test_skip_custom_instructions_enabled` |
| `sdk-boundary:MinimalMode:MUST:19` | no ambient repository context (live) | `tests/test_live_smoke.py::TestNoAmbientHarnessContext::test_complete_ignores_instruction_and_skill_files_in_cwd` |

### Out of scope (mode-gated defaults not pinned)

Flat kwarg names and `_mode.py` / `client.py` offsets in this subsection are the
historical (b10 to v1.0.15) record; at SDK 2.0.6 the same options live under the
grouped paths in the mapping table above, and the conclusions are unchanged.

The 12 pins above cover every SDK mode-gated capability default reached through
`create_session` — the `_<kwarg>_default(mode, supplied)` helpers in b10
`_mode.py:185-258`, plus v1.0.2's `_memory_default` (`_mode.py:264-276`; v1.0.2
shifted the `_mode.py` line ranges, so these offsets are version-tagged and not
contiguous with the b10 block), plus v1.0.15's `_custom_agents_local_only_default`
and `_enable_experimental_mode_default` (`_mode.py:254-267`). Two related SDK
defaults are deliberately NOT pinned:

- **`manage_schedule_enabled` / `coauthor_enabled`** — these ARE
  `create_session` kwargs (b10 `client.py:1576-1577`) but have no
  `_<kwarg>_default(mode, supplied)` mode-gated helper in `_mode.py:185-258`.
  They flow through `_post_create_options_patch` (b10 `_mode.py:261-298`),
  applied internally by `create_session` via `_apply_post_create_options_patch`
  (b10 `client.py:2099`). The provider passes neither, so both default to
  `None` and neither option reaches the wire. `coauthor_enabled` is
  additionally neutralized by MUST:10 (`enable_host_git_operations=False`).
  Since v1.0.15 the MUST:17 `custom_agents_local_only` pin makes the patch
  non-empty, so the SDK already sends one `session.options.update` per session
  (carrying only `customAgentsLocalOnly`); pinning these two would add fields
  to that RPC, not a new round-trip. They remain unpinned because neither has
  a mode-gated `_<kwarg>_default` helper. At SDK 2.0.6 the same patch also
  carries `instructions.skip_custom_instructions` (pinned by MUST:20 because
  the MUST:19 canary measured a leak) and `skills.included_builtin_skills`
  (empty-mode default `[]`, not pinned: no leak measured, and
  `skills.enabled=False` already keeps skills off).
- **`mcp_oauth_token_storage` on `resume_session`** — `resume_session`
  (b10 `client.py:2117`) carries the same independent emit at
  `client.py:2429-2431`, but the provider creates sessions only via
  `create_session`; the resume path is unused. If the provider ever resumes
  sessions, MUST:15 must be extended to that call site.

---

## Test Anchors

### Membrane

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:Membrane:MUST:1` | All SDK imports in adapter only |
| `sdk-boundary:Membrane:MUST:2` | Only _imports.py has SDK imports |
| `sdk-boundary:Membrane:MUST:5` | Fail at import time if SDK not installed |

### ImportQuarantine

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:ImportQuarantine:MUST:6` | Direct imports for pinned SDK version — no fallback chains (`CopilotClient`, `RuntimeConnection`, `ModelCapabilitiesOverride` from the `copilot` root [keyword-only `CopilotClient.__init__` per `SDKSurface:MUST:8`]; `PermissionRequestResult` from `copilot.session` as a type alias; `PermissionDecisionReject`, `ModelCapabilitiesOverrideLimits`, `ModelsListRequest` from `copilot.rpc`). |
| `sdk-boundary:ImportQuarantine:MUST:7` | No import of `copilot.generated.*` or `copilot._generated` anywhere; guarded by `tests/test_sdk_boundary_quarantine.py::test_private_generated_package_is_never_imported`. |
| `sdk-boundary:ImportQuarantine:MUST:8` | SDK constructor calls encapsulated in _imports.py via factory (make_permission_denied); client.py expresses intent only |

### SDKSurface (SDK 2.0.6 shape pins)

These anchors pin specific shapes of the SDK public surface that the
provider's translation code relies on. A test
under each anchor lives in `tests/test_sdk_assumptions.py::TestSDKImportAssumptions`
and turns red if the live SDK surface drifts.

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:SDKSurface:MUST:1` | `copilot.session.PermissionRequestResult` is the type alias `PermissionDecision \| PermissionNoResult` — NOT a constructor; callers MUST NOT invoke `PermissionRequestResult(kind=...)`. Permission-denial intent is expressed via `copilot.rpc.PermissionDecisionReject()`; `kind` is a codegen `ClassVar` and MUST NOT be passed by callers. Default `feedback=None` is omitted from `to_dict()` — equivalent to the previous silent-reject behavior. |
| `sdk-boundary:SDKSurface:MUST:3` | The override dataclasses the provider constructs keep their shape: `copilot.ModelCapabilitiesOverride` has a `limits` field and `copilot.rpc.ModelCapabilitiesOverrideLimits` has `max_output_tokens`. `CopilotClient.__init__` is keyword-only. |
| `sdk-boundary:SDKSurface:MUST:6` | `copilot.session.CopilotSession.send` accepts exactly the kwargs `{"prompt", "attachments", "source", "mode", "agent_mode", "request_headers", "display_prompt", "response_schema", "client_turn_id", "max_tool_turns"}` (positional `prompt`, nine keyword-only: `attachments`, `source`, `mode`, `agent_mode`, `request_headers`, `display_prompt`, `client_turn_id`, `response_schema`, `max_tool_turns`) per v2.0.6 `session.py`, so the test mock signature in `tests/fixtures/sdk_mocks.py` and the provider call sites in `sdk_adapter/client.py` stay synchronised with the live SDK. `agent_mode` is the `Literal["interactive", "plan", "autopilot", "shell"] | None` UI-mode kwarg added in b9; `display_prompt` is the `str | None` UI-display-only kwarg added in b10 (lets callers send a separate display string from the actual prompt); `source` (message provenance) and `response_schema` (per-run structured-output schema) were added in v1.0.15, `client_turn_id` (opaque per-turn correlation ID) in v1.0.35, and `max_tool_turns` (per-run tool-turn cap) in v2.0. The provider passes `response_schema` when the request asks for a JSON schema (`provider-protocol:complete:MUST:19`) and `attachments` when it has any; the rest default to `None` and are omitted from the wire. |
| `sdk-boundary:SDKSurface:MUST:7` | `copilot.rpc.ModelBilling.from_dict` tolerates the live GitHub server shape — a payload with `tokenPrices` but no `multiplier` (and no `restricted_to`) — without raising. `multiplier` MUST remain optional (`float \| None`, no invented default), so `list_models()` does not abort the whole batch on the first billing-carrying model. |
| `sdk-boundary:SDKSurface:MUST:8` | `copilot.CopilotClient.__init__` is keyword-only and accepts at least the keywords `{mode, runtime, observability, github}` (`mode` has no default, so the provider always passes it). `RuntimeConnection.for_spawned_stdio(env=..., base_directory=...)` builds the spawned runtime. Tests in `tests/test_sdk_assumptions.py::TestSDKImportAssumptions` MUST fail loudly on drift. |

### Types

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:Types:MUST:1` | No SDK types cross boundary |
| `sdk-boundary:Types:MUST:2` | Domain types are dataclasses/primitives |
| `sdk-boundary:Types:MUST:3` | SessionHandle is a domain façade hiding the raw SDK session; raw session must not leak through `client.session()` |
| `sdk-boundary:Types:MUST:4` | `SessionHandle._raw_session` is private; no public attribute or accessor exposes it |
| `sdk-boundary:Types:MUST:5` | `SessionHandle` public surface is exactly `on`, `send`, `abort`, `session_id` |
| `sdk-boundary:Types:MUST:6` | `SessionHandle` does not expose `connect`/`disconnect`/`destroy`/`close`; lifecycle owned by `client.session()` |
| `sdk-boundary:Types:MUST:7` | `SessionHandle.session_id` assigned once in `__init__` from raw SDK session; provider code does not reassign it (read-only enforcement is a code-level follow-up) |

### Translation

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:Translation:MUST:1` | Events translated to DomainEvent |
| `sdk-boundary:Translation:MUST:2` | Errors translated to domain exceptions |

### TypeTranslation (Test Mocks)

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:TypeTranslation:MUST:1` | SDK types translated to domain types at boundary |
| `sdk-boundary:TypeTranslation:MUST:2` | Mock sessions deliver SessionEvent objects to handlers |
| `sdk-boundary:TypeTranslation:MUST:3` | SessionHandle wraps the raw SDK session; raw session must not be directly exposed to callers |
| `sdk-boundary:TypeTranslation:MUST:4` | SessionHandle delegates `on()`, `send()`, and `abort()` to the raw SDK session without leaking SDK types; session lifecycle (connect / disconnect / destroy) is owned by the `client.session()` async context manager and MUST NOT be exposed on SessionHandle |
| `sdk-boundary:TypeTranslation:SHOULD:1` | Mock sessions accept legacy dict events for backward compat |

### Config

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:Config:MUST:1` | tools.available_tools set to Amplifier tool names allowlist (or empty list if no tools) |
| `sdk-boundary:Config:MUST:2` | system_message mode is replace |
| `sdk-boundary:Config:MUST:3` | permissions.on_request always set |
| `sdk-boundary:Config:MUST:4` | events.streaming is true |
| `sdk-boundary:Config:MUST:5` | deny hook passed via hooks.handlers.on_pre_tool_use at creation time |
| `sdk-boundary:Config:MUST:6` | no options outside the SDK's grouped `create_session` surface |
| `sdk-boundary:Config:MUST:7` | every `create_session` option is set by the provider or waived with a named reason (`tests/test_sdk_boundary_contract.py::TestCreateSessionOptionClassification`) |

### Model Discovery

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:ModelDiscovery:MUST:1` | Fetches from SDK typed rpc.models.list() API |
| `sdk-boundary:ModelDiscovery:MUST:2` | Translates SDK → CopilotModelInfo |
| `sdk-boundary:ModelDiscovery:MUST:3` | Translates CopilotModelInfo → amplifier_core.ModelInfo |
| `sdk-boundary:ModelDiscovery:MUST:5` | Unknown catalog limits are `0`, never invented; only SDK-reported flags are advertised |
| `sdk-boundary:ModelDiscovery:MUST:7` | Translates catalog prices to `ModelPricing` / `pricing_details` |
| `sdk-boundary:ModelDiscovery:MUST_NOT:1` | No hardcoded model lists |

### SDK API Assumptions (SDK 2.0.6)

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:Session:MUST:1` | SDK CopilotClient.create_session() accepts grouped options (model=, events=, permissions=, hooks=, tools=, inference=) |
| `sdk-boundary:Lifecycle:MUST:1` | SDK CopilotClient has async start() and stop() lifecycle methods |
| `sdk-boundary:Auth:MUST:1` | SDK CopilotClient accepts the token as `github={"token": ...}` on its keyword-only constructor. |
| `sdk-boundary:Auth:MUST:2` | Token resolution follows SDK priority order; empty string treated as absent |
| `sdk-boundary:Auth:MUST:3` | An explicitly-resolved token MUST be passed as `github={"token": ...}` to CopilotClient (no intermediate config object that could silently drop the token); the only residual fail-closed sentinel is the test-mode case where CopilotClient itself is unavailable (`SKIP_SDK_CHECK` + pytest), which raises ConfigurationError to prevent silent fall-through to ambient auth. |
| `sdk-boundary:Auth:MUST:4` | A `github_token` in provider config is bound to that provider instance's client (including the disposable constructor path) and wins over environment tokens; the provider MUST NOT write it into `os.environ`. |
| `sdk-boundary:Events:MUST:1` | Provider uses session.on() + session.send(prompt, attachments=...) pattern |
| `sdk-boundary:Send:MUST:1` | session.send(prompt: str, attachments=...) replaces send({"prompt":...}) |
| `sdk-boundary:Models:MUST:1` | SDK `CopilotClient.rpc.models.list(ModelsListRequest())` returns typed models with explicit `capabilities.limits.max_output_tokens` |

---

## Model Discovery

### Overview

Model discovery MUST fetch models dynamically from the SDK backend. The provider MUST NOT use hardcoded model lists or fallback dictionaries.

### MUST Constraints

1. **MUST** fetch models from SDK's public typed `rpc.models.list()` API. `CopilotClient.list_models()` returns the same limits since SDK 1.0.29 but memoizes internally, so it cannot serve the `force_refresh` probe. Canonical provider listing MUST use `force_refresh=True`: every call issues a typed RPC under the existing wrapper lock without reading or warming any inventory cache. The wrapper's legacy no-argument cache remains separate.
2. **MUST** translate SDK typed `Model` to domain `CopilotModelInfo` (isolation layer)
3. **MUST** translate `CopilotModelInfo` to `amplifier_core.ModelInfo` (kernel contract)
4. **MUST NOT** use hardcoded model lists in production code
5. **MUST NOT** invent unknown catalog limits or capability flags from inference
   policy defaults; represent unknown integer limits as `0`, and advertise only
   SDK-reported model flags. Provider-level streaming is a separate contract.
   Preserve advertised output limits.
6. **MUST** retain cancellation, initialization readiness, bounded exactly-once
   close of a stalled startup, and external SDK client ownership.
7. **MUST** translate `billing.token_prices` to `ModelPricing` in the adapter:
   USD per million tokens at list price (SDK prices are AI credits per
   `batch_size` tokens; the credit rate is `BillingPolicy`). A `long_context`
   block with identical rates is not a tier. A tier with different rates uses
   the default `max_prompt_tokens` as its threshold. A model with a single
   cache-write price reports it for both cache-write columns. A missing,
   partial or thresholdless price set is `None`; a price is never inferred.
   Promotional discounts are not applied.

### Type Translation Chain

```
SDK typed Model        →  CopilotModelInfo       →  amplifier_core.ModelInfo
(copilot.rpc)             (internal isolation)      (kernel expects this)
```

**Why Three Types?**
- **SDK typed Model**: SDK's public typed RPC model (may change with SDK versions)
- **CopilotModelInfo**: Our isolation layer — insulates us from SDK changes
- **amplifier_core.ModelInfo**: What the kernel expects from `provider.list_models()`

### Type Translation

```python
# SDK typed Model (from copilot.rpc) — INPUT
@dataclass
class Model:
    id: str
    name: str
    capabilities: ModelCapabilities  # limits include max_output_tokens

# Domain CopilotModelInfo (in models.py) — ISOLATION LAYER
@dataclass(frozen=True)
class CopilotModelInfo:
    id: str
    name: str
    context_window: int
    max_output_tokens: int
    supports_vision: bool = False
    supports_reasoning_effort: bool = False
    context_window_default: int = 0   # prompt budget: billing.token_prices.max_prompt_tokens OR limits.max_prompt_tokens OR static; 0 => use context_window
    context_window_long: int = 0      # long-tier prompt budget: billing.token_prices.long_context.max_prompt_tokens OR context_window_default; 0 => no long tier
    pricing: ModelPricing | None = None  # list prices from billing.token_prices (USD per million); None => unknown

# context_window_default / context_window_long are populated from SDK billing.
# Old 1.0 caches are invalidated because they lack reliable output limits.

# amplifier_core.ModelInfo — OUTPUT (what kernel expects)
# Imported from amplifier_core, NOT defined by us
from amplifier_core import ModelInfo as AmplifierModelInfo
```

### Limit Selection

```python
# The explicit Copilot limit wins, even if max_prompt_tokens equals the ceiling.
# When missing/non-positive, derive context_window - max_prompt_tokens;
# if that is also unavailable/non-positive, use the conservative policy fallback.
# A zero/absent context window (e.g. auto) uses the policy fallback window.
max_output_tokens = capabilities.limits.max_output_tokens
```

### Test Anchors

| Anchor | Clause | Test Reference |
|--------|--------|----------------|
| `sdk-boundary:ModelDiscovery:MUST:1` | Fetches from SDK API | `test_models.py::test_fetch_calls_sdk_list_models` |
| `sdk-boundary:ModelDiscovery:MUST:2` | Translates SDK → CopilotModelInfo | `test_models.py::test_copilot_model_to_internal_extracts_limits` |
| `sdk-boundary:ModelDiscovery:MUST:3` | Translates CopilotModelInfo → amplifier_core.ModelInfo | `test_models.py::test_to_amplifier_model_info_maps_all_fields` |
| `sdk-boundary:ModelDiscovery:MUST:5` | Unknown limits are `0` | `test_model_listing.py::test_missing_limits_do_not_become_fabricated_catalog_values` |
| `sdk-boundary:ModelDiscovery:MUST:7` | Translates catalog prices | `test_models.py::TestCatalogPricing` |
| `sdk-boundary:ModelDiscovery:MUST_NOT:1` | No hardcoded lists | `test_models.py::test_no_hardcoded_model_list` |

---

## Image/Attachment Passthrough

**Evidence:** SDK `session.send()` signature

The provider forwards eligible images as detached send attachments. This does
not qualify every model/account or preserve native text/image interleaving.

### Core Principle

```
ImageBlock (amplifier-core) → BlobAttachment (SDK) → upstream model
```

The provider MUST extract direct base64 images from the **final message only,
when its role is user**, and forward the bytes unchanged to the SDK. It must
not search backward for the last user anywhere: that would promote an old image
to the current send when history ends in an assistant or tool message.

Current SDK catalog `capabilities.supports.vision` maps to our advertised
`vision` capability. The existing transport policy delegates final capability,
MIME and size admission to the SDK/upstream, not model-name heuristics or a
possibly stale disk cache. Missing metadata is not proof of vision support.

SDK 1.0.15 source: [send/attachment types](https://github.com/github/copilot-sdk/blob/9b300dce4d348a0ff6077a0413ee4988802de994/python/copilot/session.py),
[catalog metadata](https://github.com/github/copilot-sdk/blob/9b300dce4d348a0ff6077a0413ee4988802de994/python/copilot/generated/rpc.py).
The attachment union has no URL image variant and no original role, message
index or tool-call ID. This provider's flattened history cannot faithfully
transport pixels in earlier user/assistant/system/developer/tool slots:
replace each unsupported image with explicit payload-free **Image unavailable**
text in that same prompt role/slot (system content remains in the existing
session system-message channel). Never relocate it into a new user turn.
This limitation is not a claim that the SDK globally lacks tool-image support:
its separate [native tool-handler binary results](https://github.com/github/copilot-sdk/blob/9b300dce4d348a0ff6077a0413ee4988802de994/python/copilot/tools.py)
are not this provider's history replay boundary.

Canonical role=tool text/image lists retain the enclosing call ID and order.
Known ToolResult output/content envelopes preserve status and text, replacing
only their image slots. Ordinary business mappings/falsey outputs are not
reinterpreted or dropped. Projection is transient; saved history is not mutated,
so unsupported history cannot permanently block a plain-text follow-up.

### Type Mapping

| amplifier-core | SDK | Notes |
|----------------|-----|-------|
| `ImageBlock.source["data"]` | `BlobAttachment["data"]` | Base64 string, no modification |
| `ImageBlock.source["media_type"]` | `BlobAttachment["mimeType"]` | e.g., "image/png" |
| `ImageBlock.source["type"]` | (must be "base64") | URL images not supported |

### BlobAttachment Structure (SDK)

```python
{
    "type": "blob",
    "data": "<base64-encoded-image>",
    "mimeType": "image/png",  # Or image/jpeg, image/webp, image/gif
    "displayName": "image.png"  # Optional
}
```

### MUST Constraints

1. **MUST** extract images only when the FINAL message is user (provider placement policy)
2. **MUST** convert `ImageBlock` source dict to `BlobAttachment` format
3. **MUST** return None for non-base64 images; render explicit unavailable text, never fetch URLs
4. **MUST** return None for empty/missing image data; render explicit unavailable text
5. **MUST NOT** validate model vision capability — pure passthrough
6. **MUST NOT** filter or modify image content
7. **MUST** forward valid attachments to SDK `session.send(prompt, attachments=...)`
8. **MUST** forward those same eligible original attachments on fresh-session
   fake-tool corrections; the new session has not seen the first send's pixels
9. **MUST** omit arbitrary image error echoes before provider hooks/loggers.
   The task-local diagnostic scope retains no pixel/URL registry and does not
   change original transport or account/model choice. Original error
   classification/retry fields are preserved, but private cause/context chains
   are omitted from outward image exceptions as well as their string messages.
   Once image send is invoked, lost acknowledgement or subsequent failure is
   not automatically replayed; pre-submission retry policy is unchanged.
   Raw diagnostics retain counts but omit free-form strings in this scope.
   Pinned SDK create/request timing errors are projected before LogRecord
   construction; this does not assert sanitization of arbitrary CLI/background logs.

### Error Handling

When SDK rejects invalid images (e.g., unsupported MIME type), the SDK returns:
```
CAPIError: 400 invalid request body, failed to validate schema: ...image_url...
```

This MUST be translated to `InvalidRequestError` (non-retryable) per `error-hierarchy.md`.

### Test Anchors

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:ImagePassthrough:MUST:1` | Extract images only from a FINAL user message |
| `sdk-boundary:ImagePassthrough:MUST:2` | Convert ImageBlock to BlobAttachment |
| `sdk-boundary:ImagePassthrough:MUST:3` | Skip non-base64 images |
| `sdk-boundary:ImagePassthrough:MUST:4` | Skip empty image data |
| `sdk-boundary:ImagePassthrough:MUST:5` | No model capability validation |
| `sdk-boundary:ImagePassthrough:MUST:6` | No image content modification |
| `sdk-boundary:ImagePassthrough:MUST:7` | Forward attachments via send() |
| `sdk-boundary:ImagePassthrough:MUST:8` | Identical eligible blobs on distinct correction sessions |
| `sdk-boundary:ImagePassthrough:MUST:9` | Payload-free diagnostics before first hook/logger |

---

### Client Lifecycle

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:client-lifecycle:MUST:1` | Failed start() clears _owned_client to None |
| `sdk-boundary:client-lifecycle:MUST:2` | Retry after failure reinitializes CopilotClient |
| `sdk-boundary:client-lifecycle:MUST:3` | Original exception propagates (not swallowed) |
| `sdk-boundary:client-lifecycle:REGRESSION` | Successful start retains _owned_client for reuse |

**Teardown latency (v1.0.2 graceful shutdown — observed, SDK-owned).** `close()`
calls SDK `stop()`, which (v1.0.2) requests a graceful runtime shutdown before
killing the CLI subprocess. Observed on this exact path: the graceful runtime-shutdown
RPC is acked in **<1s** (`stop()` logs `runtime shutdown complete`, success
branch `client.py:1455` — NOT the `failed` branch `:1462`), but the drained CLI
process does not self-exit, so the bounded post-ack `wait(timeout=_RUNTIME_SHUTDOWN_TIMEOUT_SECONDS=10)`
(`client.py:1491-1496`) elapses and `terminate()` (`:1498`) reaps it. Net: a clean
`close()` takes **~12s, once per lifecycle**, bounded and deterministic, with
**zero orphaned CLI processes** and no `SIGKILL`. The runtime is **reused across
turns**, so this
cost is paid only at lifecycle end, never per turn. This is SDK-internal behavior;
the provider only invokes `stop()`. Consumers wrapping the provider should allow
≥15s for `close()`.

---

## Authentication

### Token Resolution

The provider MUST resolve auth tokens from environment variables in the official SDK priority order
(documented in SDK `docs/auth/index.md`).

### MUST Constraints

1. **MUST** scan environment variables in this exact order: `COPILOT_AGENT_TOKEN`, `COPILOT_GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_TOKEN`
2. **MUST** treat an empty string token as absent — resolution MUST continue to the next candidate
3. **MUST** return `None` when no non-empty token is found in any variable
4. **MUST** pass an explicitly-resolved token as `github={"token": ...}` to `CopilotClient`
5. **MUST NOT** silently ignore an explicit token under any circumstance, including when `SKIP_SDK_CHECK` is set
6. **MUST NOT** fall through to default/ambient SDK authentication when an explicit token is present but cannot be applied
7. **MUST** bind a `github_token` from provider config to the instance's own client, taking precedence over the environment scan, and **MUST NOT** mutate `os.environ` (a second instance with a different token must not inherit it)

### Rationale

- **Priority order**: Agent-mode tokens (`COPILOT_AGENT_TOKEN`) take highest precedence; GitHub Actions tokens (`GITHUB_TOKEN`) are lowest. This matches the SDK's documented auth hierarchy.
- **Empty-string fallthrough**: Prevents treating declared-but-empty env vars as valid tokens.
- **Direct token wiring**: the token is passed directly to `CopilotClient` as `github={"token": ...}`. The security guarantee is structural: there is no intermediate config object that can be absent while token resolution succeeds.

### Test Anchors

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:Auth:MUST:1` | SDK CopilotClient accepts the token as `github={"token": ...}` on its keyword-only constructor. |
| `sdk-boundary:Auth:MUST:2` | Token resolution follows SDK priority order; empty string treated as absent |
| `sdk-boundary:Auth:MUST:3` | An explicitly-resolved token MUST be passed as `github={"token": ...}` to CopilotClient (no intermediate config object that could silently drop the token); the only residual fail-closed sentinel is the test-mode case where CopilotClient itself is unavailable (`SKIP_SDK_CHECK` + pytest), which raises ConfigurationError to prevent silent fall-through to ambient auth. |
| `sdk-boundary:Auth:MUST:4` | A `github_token` in provider config is bound to that provider instance's client (including the disposable constructor path) and wins over environment tokens; the provider MUST NOT write it into `os.environ`. |

---

## Why This Matters

1. **Testability** — Domain code testable without SDK installation
2. **Maintainability** — SDK changes isolated to adapter
3. **Clarity** — Clear boundary between "our code" and "SDK code"
4. **Safety** — SDK bugs can't leak through abstraction

---

---

## Binary Resolution

The Copilot runtime binary is owned by the SDK. The 2.0 wheel is pure Python and
ships no `copilot/bin`; on first client start the SDK downloads, verifies and
marks the runtime executable (cached under `~/.cache/copilot-sdk`). The provider
no longer locates the binary or repairs permissions.

### MUST Constraints

1-9. **Retired in v1.17.** They covered platform detection, SDK-bundled binary
   lookup, PATH fallback and the pre-start execute-permission check, all of
   which acted on a bundled binary that no longer exists. The numbers are not
   reused.
10. **MUST** preserve typed amplifier-core errors (`ConfigurationError`,
    `ProviderUnavailableError`) raised inside the session-creation try block —
    they MUST NOT be re-translated by the catchall `Exception` handler.
    Rationale: the catchall translator is for raw SDK/OS exceptions; typed
    amplifier-core errors carry intentional fail-closed / routing semantics
    (Security P1-6, error-class-based orchestrator retry) that re-translation
    would silently destroy.

### Test Anchors

| Anchor | Clause |
|--------|--------|
| `sdk-boundary:BinaryResolution:MUST:10` | Typed amplifier-core errors not re-translated |

---

## Verification

To verify this contract:

```bash
# Should find SDK imports ONLY in _imports.py
grep -r "from copilot" amplifier_module_provider_github_copilot/
grep -r "import copilot" amplifier_module_provider_github_copilot/
```

Expected: Only `sdk_adapter/_imports.py` matches.
