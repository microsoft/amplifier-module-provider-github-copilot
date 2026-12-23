# Contract: Provider Protocol

## Version
- **Current:** 1.14 (`mount:MUST:9`: every literal config key read is registered, so a valid key never warns)
- **Prior:** 1.13 (`mount:MUST:7`: the shared-client reference is released on every exit)
- **Prior:** 1.12 (`complete:MUST:17`: `extended_thinking=False` skips the operator default effort)
- **Prior:** 1.11 (v2.1 Kernel-Validated; `session.cost` contributor; model metadata loaded at mount)
- **Module Reference:** amplifier_module_provider_github_copilot/provider.py
- **Amplifier Contract:** amplifier-core PROVIDER_CONTRACT.md
- **Status:** Specification
- **Updated:** 2026-12-06 — `mount:MUST:7`: a cancelled `mount()`, a `cleanup()` that fails before releasing, and an `acquire` cancelled while replacing an unhealthy client each leaked one reference, so the shared client never stopped. The reference is now released in a `finally` on every exit.
- **Updated:** 2026-12-05 — `complete:MUST:20` wording: "not retried" now says what the code does. A failure inside `complete()` is not retried; a failed attempt at mount (`mount:MUST:8`) or a cancelled attempt does not use up the one attempt. No behavior change. `complete:MUST:19` now states that the SDK always applies strict schema mode.
- **Updated:** 2026-12-05 — `complete:MUST:10`: the fake-tool correction call forwards the caller's `max_output_tokens` unchanged (it was clamped to 512). The tested runtime rejects a per-session cap below 8192 for claude-haiku-4.5, so a smaller fixed cap failed the whole call.
- **Updated:** 2026-12-04 — Added `mount:MUST:8`: `mount()` loads per-model limits from the SDK model list (bounded, non-fatal), so `get_info()` reports the configured tier's budget on the first turn of a fresh process. The kernel sizes that turn from `get_info()` before `complete()` runs, and a cold process was sized from the static 128k fallback. `complete:MUST:20` stays as the fallback when mount-time loading failed: a failed mount-time attempt does not use up the one attempt, so the first completion tries once more.
- **Updated:** 2026-12-03 — Added `complete:MUST:20` (once per provider, before the first inference, per-model limits load from the SDK's memoized model list so `get_info()` reports them; bounded, non-fatal, not retried; `list_models()` unchanged) and noted under `get_info:MUST:5` that the reported prompt budget makes output-reserving consumers compact early. Prior: 2026-07-17 — `complete:MUST:11`/`complete:MUST:14`: a `reasoning_effort` the resolved model cannot consume (`supports_reasoning_effort=False`, or absent from a non-empty `supported_reasoning_efforts`) is DROPPED to `None` with a log (WARNING for a caller value, INFO for the operator default) and the `reasoningEffort` field omitted on the wire, instead of raising `ConfigurationError` — fixing broken delegation when a parent session's effort is inherited by a sub-agent routed to a non-reasoning model (e.g. a `fast` role — `claude-haiku-4.5`). The resolved model's advertised `supported_reasoning_efforts` is authoritative and WIDENS acceptance beyond the static fallback allowlist `{none,low,medium,high,xhigh,max}` (e.g. `minimal`, advertised for `gemini-3.5-flash`, is forwarded rather than raising). A malformed/unknown token still raises for every model (shared `_check_effort_shape`, before any SDK call); cache-miss forwards and defers to the SDK Layer-2 backstop. The operator default only applies when the caller supplied nothing, so a dropped caller value does not re-trigger it. Caller precedence, dual-call-site forwarding, and `ChatRequest` immutability are unchanged. Prior: 2026-06-30 — Extended the provider reasoning-effort fallback allowlist and the `reasoning_effort` ConfigField choices to admit `"none"` (now `{"none","low","medium","high","xhigh","max"}`), reconciling `complete:MUST:11`, the Layer-1 narrative cache-miss clause, and `get_info:MUST:6` to the 6-value set. Like `"max"`, `"none"` is advertised by live `list_models` for some models but is not enumerated by the v1.0.2 SDK `ReasoningEffort` Literal `{low,medium,high,xhigh}`; it is forwarded verbatim through the SDK truthiness pass-through and gated per-model by `supported_reasoning_efforts` (rejected fail-loud for a model that does not advertise it). No behavioural change for models that do not advertise `"none"`. Prior: 2026-06-29 — Defined `complete:MUST:14` (provider-level `reasoning_effort` default: `__init__` normalises `"model default"` case-insensitively after trimming surrounding whitespace and the empty string to `None`, else stores the value verbatim; `complete()` applies the stored default only when the caller's MUST:11-resolved value is `None`, the caller value wins, the stored default is validated through the same `validate_reasoning_effort` gate before any SDK call, forwarded on both call sites, with no `ChatRequest` mutation) and recorded the already-present `get_info:MUST:6` (choice `reasoning_effort` ConfigField). Reconciled the `complete:MUST:11` row and the Layer-1 narrative cache-miss clause to the 5-value provider fallback allowlist `{"low","medium","high","xhigh","max"}` (a strict superset of the v1.0.2 SDK `ReasoningEffort` Literal that additionally admits `"max"`). Tightened the `get_info:MUST:6` `"model default"` normalisation wording to case-insensitive/trimmed. Prior: 2026-06-24 — Corrected `get_info:MUST:5`/`get_info:MUST:2`: `defaults.max_output_tokens` is the resolved model's single tier-invariant `CopilotModelInfo.max_output_tokens` (derived per `sdk-boundary` §Limit Derivation), NOT tier-selected — the SDK exposes per-tier PROMPT budgets only, with no per-tier `max_output_tokens`, so the same value is reported for both tiers (matches `tests/test_context_tier.py` asserting `64_000` in both tiers). Only `defaults.context_window` is tier-selected. Wording-only; no code/test change. Prior: 2026-06-22 — Added `get_info:MUST:5` (tier-aware budget reporting: when the configured default model's `CopilotModelInfo` is resolvable from cache, `defaults.context_window` and `defaults.max_output_tokens` report the effective tier-selected prompt-budget window — long-tier when `enable_long_context` parses truthy and the model exposes a long tier, else default-tier — read live from SDK billing; cold cache => static fallback, MUST NOT raise/fetch/block the wizard; MUST copy the lru-cached `cfg.defaults` before mutation) and strengthened `get_info:MUST:2` from presence to concrete value-shape. Reporting-only; preserves `complete:MUST:13` "does not unlock capacity". Prior: 2026-06-22 — Added MUST:13 (provider-level `enable_long_context` default: when the flag parses truthy and the caller omits `context_tier`, `complete()` resolves an effective `context_tier` of `"long_context"` and runs it through the MUST:12 gate; a caller-supplied value takes precedence; selects the tier, does not unlock capacity) and `get_info:MUST:4` (boolean `enable_long_context` ConfigField for the init wizard). Prior: 2026-06-22 — Added MUST:12 (context_tier forward-only plumbing with a static SDK-literal membership gate; no per-model capability descriptor exists; verbatim string forwarded, never the SDK enum; emit/visibility deferred to a separate change-set). Prior: 2026-05-12 — Added MUST:11 (reasoning_effort plumbing) and QualityGates section. Cross-referenced `observability:Events:MUST:6` (pre-flight ConfigurationError exempt from llm:request/llm:response emission).
- **Updated:** 2026-09-29 - Added `complete:MUST:15`: a serialized prompt that contains assistant or tool turns starts with a fixed history preamble. The SDK delivers the whole conversation as one user message, and without the preamble gpt-6-sol, gpt-6-luna, and gpt-5.6-terra repeated a completed tool call instead of answering from its result.
- **Updated:** 2026-09-29 - `complete:MUST:11`: SDK v1.0.15 adds `"max"` to the `ReasoningEffort` Literal, so `"none"` is now the only fallback-allowlist value outside the SDK Literal. The allowlist membership is unchanged.
- **Updated:** 2026-12-02 - SDK moved to `microsoft-copilot-sdk` 2.0.6: `create_session` options are grouped, so `max_output_tokens` (`complete:MUST:10`) is forwarded as `inference={"capabilities": ModelCapabilitiesOverride(limits=ModelCapabilitiesOverrideLimits(...))}` (replaces `model_capabilities` / `ModelLimitsOverride`), and `reasoning_effort` / `context_tier` (`complete:MUST:11-13`) are forwarded under `inference`. The `client.session(...)` kwargs the provider passes are unchanged. Per-tier prompt budgets are read from `billing.token_prices.max_prompt_tokens` (was `context_max`). Per-SDK-version "relies on" notes were dropped; the minimum supported SDK is declared once in `__init__.py`. Prior: `complete:MUST:11`: SDK v1.0.35 turns `copilot.session.ReasoningEffort` from a `Literal` into a plain `str` alias, so the SDK no longer enumerates effort levels. The provider allowlist (`none, low, medium, high, xhigh, max`) is unchanged and remains the static shape gate; per-model rejection stays with the Layer-2 backstop.
- **Updated:** 2026-12-03 - Added `mount:MUST:6`: `mount()` registers a `session.cost` contributor and hands the provider a per-mount cost callback, so the kernel session total reports metered usage (see `observability:Cost`).
- **Updated:** 2026-12-03 - Added `get_info:MUST:7`: the model-dependent `enable_long_context` and `reasoning_effort` prompts say they are ignored if the selected model does not support them (label only; no `show_when`, no model names).
- **Updated:** 2026-12-03 - Added `list_models:MUST:3`: a transient (retryable) catalog failure is retried at most twice within about one second; the last typed error is raised, never an empty list.
- **Updated:** 2026-12-03 - Added `complete:MUST:19`: `ChatRequest.response_format` JSON schema is forwarded as the SDK per-send `response_schema`; JSON-object mode is marked as degradation.
- **Updated:** 2026-12-03 - Added `complete:MUST:18`: `ChatRequest.timeout` is the per-call deadline (beats the provider default).
- **Updated:** 2026-12-03 - Added `complete:MUST:17`: public `complete()` kwargs `model`, `reasoning_effort`, `extended_thinking` are honored (typed request field wins).
- **Updated:** 2026-12-03 - Added `complete:MUST:16`: `ChatRequest.tool_choice="none"` offers no tools to the SDK session (text-only finalization turn) while keeping tool history in the prompt.

---

## Overview

This contract defines the **4 methods + 1 property** Provider Protocol that our provider MUST implement to integrate with Amplifier's orchestrator. The provider is a thin orchestrator that delegates to specialized modules.

---

## Module Entry Point

### mount()

```python
from amplifier_core import ModuleCoordinator

async def mount(
    coordinator: ModuleCoordinator,
    config: dict[str, Any] | None = None,
) -> CleanupFn | None: ...
```

**Behavioral Requirements:**
- **MUST** accept `ModuleCoordinator` as first argument (type-safe)
- **MUST** return cleanup callable on success
- **MUST** raise exception on failure (framework must distinguish failure from opt-out)
- **MUST** register provider with coordinator via `coordinator.mount()`
- **MUST** use a process-level SDK client shared per credential (memory efficiency): instances with the same `github_token` share one client, instances with different tokens never share one, and instances without a configured token share the ambient-auth client. The registry key is a hash of the token, never the token itself
- **MUST** register a `session.cost` contributor via `coordinator.register_contributor()` after mounting the provider, with a total owned by that mount (`observability:Cost:MUST:2`)
- **MUST** load per-model limits from the SDK model list before returning, bounded; a failure or timeout keeps the static fallback and MUST NOT fail the mount. The kernel sizes the first turn from `get_info()`, so it must report the configured tier's budget before the first completion

**Failure Semantics:**
- Returning `None` indicates "provider chose not to load" (opt-out)
- Raising an exception indicates "provider failed to load" (error)
- **RATIONALE:** Framework needs to distinguish between a provider that doesn't apply vs one that's broken

**Type Conformance:**
- **MUST** use `ModuleCoordinator` instead of `Any` for type safety
- **RATIONALE:** Ecosystem providers (anthropic, openai, azure-openai) use typed coordinator

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:mount:MUST:1` | Accepts ModuleCoordinator type |
| `provider-protocol:mount:MUST:2` | Returns cleanup callable |
| `provider-protocol:mount:MUST:3` | Registers provider on coordinator |
| `provider-protocol:mount:MUST:5` | Uses process-level singleton for SDK client |
| `provider-protocol:mount:MUST:6` | Registers a per-mount `session.cost` contributor |
| `provider-protocol:mount:MUST:7` | Shared SDK client is keyed by credential hash with a refcount per key; distinct tokens get distinct clients. Each mount holds one reference: a successful mount hands it to `cleanup()`, and every other exit (failure, cancellation, a failing `cleanup()`) releases it exactly once. The last release starts the client's shutdown |
| `provider-protocol:mount:MUST:8` | Per-model limits load at mount (bounded, non-fatal) so the first turn is sized from the configured tier |
| `provider-protocol:mount:MUST:9` | Mount never reports a recognized top-level config key (`timeout`, `model_filters`, ...) as unknown; a test scans the source for literal `config.get(...)` / `self.config.get(...)` reads and requires each in `_KNOWN_CONFIG_KEYS` |

---

## The Protocol (4 Methods + 1 Property)

### 1. name (property)

```python
@property
def name(self) -> str: ...
```

**Behavioral Requirements:**
- **MUST** return `"github-copilot"` (exact string)
- **MUST** be a property, not a method call
- **MUST NOT** vary based on configuration

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:name:MUST:1` | Returns "github-copilot" |
| `provider-protocol:name:MUST:2` | Is a property |

---

### 2. get_info()

```python
def get_info(self) -> ProviderInfo: ...
```

**Behavioral Requirements:**
- **MUST** return `ProviderInfo` with accurate metadata
- **MUST** include `defaults.context_window` for budget calculation
- **MUST** report `defaults.context_window` as the effective
  tier-selected prompt budget of the configured default model when a `CopilotModelInfo` for that
  model is resolvable from the in-memory or on-disk model cache: long-tier when `enable_long_context`
  (see `complete:MUST:13`) parses truthy AND the model exposes a long-context tier, otherwise the
  default-tier window. Per-tier prompt budgets are read live from the SDK billing surface
  (`billing.token_prices.max_prompt_tokens`, `billing.token_prices.long_context.max_prompt_tokens`, falling back
  to `limits.max_prompt_tokens`; `limits.max_context_window_tokens` is the display ceiling, NOT a
  budget) per `sdk-boundary` — never hardcoded. When the model cache is cold (no resolvable
  `CopilotModelInfo`), MUST fall back to the static `defaults.context_window`
  and MUST NOT raise, fetch synchronously, or block the init wizard. MUST copy `cfg.defaults` before
  injecting (the loader is `@lru_cache`). This selects the REPORTED budget window; it does not change
  SDK capacity (see `complete:MUST:13`).
- **MUST** report `defaults.max_output_tokens` as the resolved model's single
  `CopilotModelInfo.max_output_tokens`, selected once at translation per `sdk-boundary` §Limit
  Selection (explicit advertised value, then derivation/fallback). It is **tier-invariant** — **NOT**
  tier-selected: the SDK billing surface exposes per-tier prompt budgets only
  (`billing.token_prices.max_prompt_tokens` / `.long_context.max_prompt_tokens`), with no per-tier
  `max_output_tokens`, so the same value is reported for both tiers (this forwarded value stays a hint,
  never a hard cap — see `complete:MUST:10`). Cold cache => the static `defaults.max_output_tokens`
  fallback; same copy-before-inject and no-raise/no-fetch guarantees.
- **MUST** include `config_fields` for init wizard integration
- **SHOULD** cache model info to avoid repeated API calls
- **MAY** include additional provider-specific metadata

**ConfigField Requirements:**
- **MUST** include ConfigField for GitHub token (`env_var="GITHUB_TOKEN"`)
- **MUST** use `field_type="secret"` for token fields
- **MUST** include a boolean ConfigField `enable_long_context` (`field_type="boolean"`,
  `default="false"`, `required=False`, `requires_model=True`) — the provider-level
  long-context default surfaced in the init wizard (see `complete:MUST:13`). It
  selects the session tier; it does not unlock capacity.
- **MUST** include a choice ConfigField `reasoning_effort` (`field_type="choice"`,
  `choices=["model default","none","low","medium","high","xhigh","max"]`,
  `default="model default"`, `required=False`, `requires_model=True`) — the
  provider-level reasoning-effort default surfaced in the init wizard (see
  `complete:MUST:14`). The value `"model default"` (matched case-insensitively
  after trimming surrounding whitespace) and the empty string both normalise to
  `None` (no injection). Placed immediately after `enable_long_context`
  in the `config_fields` list.
- **RATIONALE:** Init wizard uses config_fields to prompt user for credentials
  and provider-level defaults

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:get_info:MUST:1` | Returns valid ProviderInfo |
| `provider-protocol:get_info:MUST:2` | Returns `defaults.context_window` as a concrete integer equal to the configured default model's tier-selected prompt budget, and `defaults.max_output_tokens` as that model's single tier-invariant value (per `sdk-boundary` §Limit Derivation, identical across tiers), when a `CopilotModelInfo` is resolvable; otherwise the documented static cold-cache fallback. Asserts values, not mere presence. |
| `provider-protocol:get_info:MUST:3` | Includes config_fields with token field |
| `provider-protocol:get_info:MUST:4` | config_fields includes a boolean `enable_long_context` field; the test MUST assert all five properties — `id="enable_long_context"`, `field_type="boolean"`, `default="false"`, `required is False`, `requires_model is True` — not mere existence |
| `provider-protocol:get_info:MUST:5` | `defaults.context_window` is tier-aware for the configured default model (long-tier when `enable_long_context` truthy and the model has a long tier; else default-tier), read live from SDK billing via the model cache; `defaults.max_output_tokens` is the model's single tier-invariant value (per `sdk-boundary` §Limit Derivation), reported from the same cache but identical across tiers; cold cache => static fallback with no raise/fetch; MUST NOT mutate the lru-cached config defaults (copy-before-inject); a model with no long tier => flag is a no-op; `defaults.context_window` is the selected price tier's prompt ceiling (prompts above it are accepted but billed at the long-tier rate), so a consumer that also reserves output space compacts early on models with large outputs |
| `provider-protocol:get_info:MUST:6` | `config_fields` includes a choice `reasoning_effort` field; the test MUST assert all five properties: `id="reasoning_effort"`, `field_type="choice"`, `default="model default"`, `required is False`, `requires_model is True`; MUST assert the choices list equals `["model default","none","low","medium","high","xhigh","max"]`; field MUST appear immediately after `enable_long_context` in the list |
| `provider-protocol:get_info:MUST:7` | The `enable_long_context` and `reasoning_effort` field prompts MUST state that the setting is ignored if the selected model does not support it. Unsupported values are dropped at call time (complete:MUST:11/14); the wizard offers all choices and names no models |

---

### 3. list_models()

```python
async def list_models(self, *, filters=None) -> list[ModelInfo]: ...
```

**Behavioral Requirements:**
- **MUST** fetch fresh current-bound-connection SDK models, then apply local selectors
- **MUST** include `context_window` and `max_output_tokens` per model; `0` means unknown
- **MUST NOT** read or warm disk/provider/wrapper catalogs, or use static fallback
- **MUST** translate SDK model info to `ModelInfo` domain type
- **MUST** use immutable configured defaults for no-arg/None; explicit mappings replace
  all defaults, including `{}` for unfiltered and `include=[]` for none; exclude wins
- **MUST** match case-insensitive OS-independent globs without changing endpoint IDs
- **MUST** advertise all active recommendation policy in fresh `get_model_list_info()`
  version-1 metadata: `source`, `family_tracks`, `filters_keyword`, `filters_schema`,
  `default_filters`, `unfiltered`, `override`. `family_tracks` is strictly live-only,
  owned by `list_models()`, empty before a successful non-empty `list_models()` call,
  and cleared to `[]` whenever `list_models()` fails (including invalid filters) or
  returns an empty result (including an empty filter selection). Latest-per-family
  preserves distinct vendors, tiers and routes, compares natural numeric versions,
  prefers aliases over matching snapshots, and keeps unknown names visible. Exact
  inference selection is never filtered.
- **MUST** retry a transient (retryable) catalog failure at most twice within about one second,
  then raise the last typed error; non-retryable errors raise at once; an error is never an empty list

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:list_models:MUST:1` | Returns model list |
| `provider-protocol:list_models:MUST:2` | Includes context_window |
| `provider-protocol:list_models:MUST:3` | Transient catalog failures retried (bounded); errors never become `[]` |

---

### 4. complete()

```python
async def complete(
    self,
    request: ChatRequest,
    **kwargs,
) -> ChatResponse: ...
```

**Note:** The kernel passes `**kwargs` for extensibility. Internal streaming callbacks are provider-internal, not part of the protocol.

**Behavioral Requirements:**
- **MUST** create ephemeral session per call (per deny-destroy.md)
- **MUST** forward `ChatRequest.tools` to SDK session (per sdk-boundary.md Tool Forwarding Contract)
- **MUST** extract and forward images from `ChatRequest.messages` (per sdk-boundary.md Image Passthrough)
- **MUST** capture tool calls (NOT execute them)
- **MUST** destroy session after first turn completes
- **MUST NOT** maintain state between calls
- **MUST** translate SDK errors to kernel errors (per error-hierarchy.md)
- **MUST** forward `ChatRequest.max_output_tokens` (when not None) to the SDK as a
  per-session output token cap by passing
  `inference={"capabilities": ModelCapabilitiesOverride(limits=ModelCapabilitiesOverrideLimits(max_output_tokens=<value>))}`
  on `create_session()`. Note: the canonical kernel field is
  `max_output_tokens` (not `max_tokens`) — confirmed by amplifier-core proto field 6,
  `message_models.ChatRequest`, and the Anthropic/OpenAI provider implementations.
- **MUST** forward `ChatRequest.reasoning_effort` (when not None and not the
  empty string) to the SDK as the `reasoning_effort` kwarg on `client.session()`,
  which the SDK adapter translates to
  `CopilotClient.create_session(inference={"reasoning_effort": <value>})` and the SDK
  serializes onto the JSON-RPC `session.create` payload as `reasoningEffort`.
  Before the SDK call, the provider MUST resolve the value through the
  capability-aware `validate_reasoning_effort` gate: a malformed, mixed-case,
  overlong, or unknown token that is neither in the shared fallback allowlist nor
  a shape-valid value advertised by the resolved model raises
  `kernel_errors.ConfigurationError`, before any SDK call. When the resolved
  model's `CopilotModelInfo` is cached with `supports_reasoning_effort` True, the
  value is listed in its `supported_reasoning_efforts`, AND the value matches the
  universal safe-token shape (`_REASONING_EFFORT_TOKEN_RE`), the value is accepted
  verbatim even if it lies outside the static fallback allowlist — the model's
  advertised set is authoritative and WIDENS allowlist membership (e.g. `minimal`
  for `gemini-3.5-flash`); widening never relaxes the lexical shape, so a
  malformed or secret-shaped token advertised by a poisoned on-disk cache still
  falls through to the shape gate and is rejected (value redacted). A
  well-formed value the resolved model cannot consume
  (`CopilotModelInfo.supports_reasoning_effort` is False, or the value absent
  from a non-empty `CopilotModelInfo.supported_reasoning_efforts`) is DROPPED to
  `None` with a WARNING log naming the model and the drop reason (the field is omitted and the server falls back to its default), NOT raised; on cache-miss
  (`CopilotModelInfo` unavailable) the value is forwarded with an INFO log,
  deferring final per-model validation to the SDK Layer-2 backstop. The
  empty string `""` is treated as None (no effort requested). Forwarding
  applies to BOTH the normal completion call site and the fake-tool correction
  retry call site in `provider.py`.
- **MUST** forward `ChatRequest.context_tier` (when not None and not the empty
  string) to the SDK as the `context_tier` kwarg on `client.session()`, which the
  SDK adapter passes to `CopilotClient.create_session(inference={"context_tier": <value>})` and the
  SDK serializes onto the JSON-RPC `session.create` payload as `contextTier`. Before
  the SDK call, the provider MUST pre-validate the value against the **static SDK
  literal allowlist** `{"default","long_context"}` (case-sensitive), mirroring the
  public annotation `copilot.session.ContextTier = Literal["default","long_context"]`;
  on any mismatch raise `kernel_errors.ConfigurationError` (with the offending model
  id and the rejected value **redacted**) before any SDK call. Unlike MUST:11 there is
  **no per-model capability gate**: the SDK exposes no context-tier capability
  descriptor (no `supports_context_tier` / `supported_context_tiers` on any model
  type), so a static membership gate is the only validation possible. The value MUST
  be forwarded as the verbatim **string**. The empty string `""` is treated as None (no tier
  requested). Forwarding applies to BOTH the normal completion call site and the
  fake-tool correction retry call site in `provider.py`.
- **MUST** (`MUST:20`) once per provider, after the timeout is validated and before the
  capability gates (`MUST:11`, `MUST:14`, which read this metadata) and the first
  inference, load the per-model limits from the SDK's memoized model list when the
  in-memory metadata is empty, so `get_info()` stops using generic fallbacks and the
  gates do not defer to the SDK on a cold cache. The load
  is bounded by the completion timeout, and a failure or timeout is non-fatal: the
  completion proceeds, the existing disk/fallback lookup applies, and the load is not
  retried. A cancellation during the load raises `AbortError` and allows a later retry.
  `list_models()` is unaffected and stays a fresh, cache-free probe.

**Session Lifecycle:**
```
complete() called
    │
    ├─→ Create ephemeral session (with deny hook + tool definitions)
    │
    ├─→ Extract images only from a final user message (as BlobAttachments)
    │
    ├─→ Send prompt with attachments, capture response
    │
    ├─→ Capture tool calls (not execute)
    │
    └─→ Destroy session, return response
```

**Enforcement Disclaimer for `max_output_tokens` (MUST:10):**

The provider's MUST:10 obligation is **forwarding**, not **enforcement**. The
distinction is rooted in three layers, each verified against the live SDK and
real-world model behavior:

1. **Provider** — serializes
   `inference={"capabilities": ModelCapabilitiesOverride(limits=ModelCapabilitiesOverrideLimits(max_output_tokens=N))}`
   onto `create_session()`. Verified by
   `tests/test_truncation_visibility.py::TestSessionForwardsMaxTokens`.
2. **SDK** — writes the value into the
   JSON-RPC payload as `modelCapabilities.limits.max_output_tokens` and ships
   it to the headless `copilot` binary. The SDK contains **no enforcement
   logic**; the SDK describes the parameter as
   `"Override individual model capabilities resolved by the runtime"`.
3. **Backend / model runtime** — may or may not honor the cap, per model. Live
   evidence (April 2026, SDK 0.3.0): with `max_output_tokens=30`
   and a controlled counting prompt, `claude-sonnet-4.5` and `claude-haiku-4.5`
   both produced **>1000 output tokens** with `finish_reason="stop"`.

**Caller obligations:**

- Callers **MUST NOT** treat `max_output_tokens` as a hard cost cap. Treat it as
  a hint that some model runtimes honor and others ignore.
- When the cap **is** enforced by a backend, the provider surfaces the signal
  via `finish_reason="length"` and a single WARNING log line per
  `streaming-contract:FinishReason:MUST:6`. Callers wanting deterministic
  output budgeting must implement post-response truncation themselves.

**Provider obligations under MUST:10 are unchanged:** forward when not None;
do not raise. The provider is correct as long as the value reaches the SDK
`create_session(inference=...)` call; what the runtime does with it
is out of contract scope.

This pattern matches `amplifier-module-provider-anthropic` (forwards
`request.max_output_tokens` to the Anthropic SDK with no clamp or enforcement)
and the kernel field definition itself
(`amplifier_core.message_models.ChatRequest.max_output_tokens: int | None = None`,
no enforcement docstring).

**Enforcement Disclaimer for `reasoning_effort` (MUST:11):**

The provider's MUST:11 obligation is **forward + best-effort pre-validate**, not enforce
that the model actually reasons. Three layers are in scope:

1. **Provider Layer 1 (proactive gate)** — `validate_reasoning_effort()` in
   `request_adapter.py` is called from `provider.complete()` after
   `convert_chat_request` and after `CopilotModelInfo` lookup. The resolved
   model's advertised capability set is consulted FIRST: when `CopilotModelInfo`
   is cached, `supports_reasoning_effort` is True, the value is listed in
   `supported_reasoning_efforts`, AND the value matches the universal safe-token
   shape (`_REASONING_EFFORT_TOKEN_RE` — lowercase `[a-z][a-z0-9_]{0,15}`), the
   value is accepted verbatim — the advertised set is authoritative and WIDENS
   allowlist acceptance beyond the static fallback set
   (e.g. `minimal` for `gemini-3.5-flash`, advertised by live `list_models` yet
   absent from the static list). Widening relaxes only allowlist membership,
   never the lexical safe-token shape: a malformed or secret-shaped token that a
   poisoned on-disk model cache advertises is NOT early-accepted and instead
   falls through to the shape check below (rejected, value redacted). Otherwise
   the model-independent shape gate
   (`_check_effort_shape`) applies: a value outside the provider fallback allowlist
   `{"none","low","medium","high","xhigh","max"}` (case-sensitive — rejecting
   mixed-case, overlong, or unknown tokens) that the model does not early-accept
   (not cache-confirmed `supports_reasoning_effort=True` and listed in
   `supported_reasoning_efforts`) raises `kernel_errors.ConfigurationError`, before any SDK call. A shape-valid
   value the cached model cannot consume
   (`supports_reasoning_effort=False`, or a non-empty `supported_reasoning_efforts`
   that excludes the value) is DROPPED to `None` with a WARNING log
   (the field is omitted and the server falls back to its default) — NOT raised. On cache-miss
   (`model_info is None`) a shape-valid value is forwarded with an INFO log,
   deferring final per-model validation to the SDK Layer-2 backstop. Verified by
   `tests/test_reasoning_effort.py`.
2. **Provider Layer 2 (SDK-error backstop)** — when a shape-valid value is
   forwarded without a local capability verdict (cache-miss, or a model whose
   capability flipped server-side), the SDK rejects the value. Through SDK
   v1.0.7 the rejection is a `JsonRpcError` from `session.create` with
   `"does not support"` text; SDK v1.0.15 created the session and failed the
   turn with a `session.error` whose message is
   `"Reasoning effort '<value>' is not supported for model '<model>'."`;
   SDK v1.0.35 and later reject at `session.create` again.
   `errors.yaml:P4` substring rules (`"does not support"`,
   `"is not supported for model"`) map both shapes to `ConfigurationError` via
   `error_translation.py`. This backstop raises the same
   class Layer 1 raises for a malformed token — a genuine server rejection stays
   loud rather than being silently masked.
3. **Backend / model runtime** — decides whether to actually allocate
   reasoning tokens. `claude-opus-4.7` family advertises
   `supports_reasoning_effort=True` yet may emit zero `assistant.reasoning*`
   events (filed upstream as F3-B); `claude-haiku-4.5` may emit reasoning
   despite advertising `=False`. The provider does not police runtime
   behavior.

**Caller obligations:**

- Callers MUST treat a successful forward as "the value reached the runtime,"
  NOT as "the model will reason at this depth."
- Callers MUST NOT rely on `assistant.reasoning*` events being emitted for any
  given (model, effort) pair; the runtime decides.
- Empty string `""` is treated as None (no effort requested).
- Mixed-case values (e.g., `"Medium"`) are rejected; SDK contract is strictly
  lowercase; the provider allowlist is the static gate (the SDK `ReasoningEffort`
  is an open `str` alias since v1.0.35).

**Provider obligations under MUST:11:** when not None and not empty, validate
against the target model's capability descriptor: forward the verbatim string to
`client.session(reasoning_effort=...)` when the model can consume it, drop it to
`None` with a WARNING log when the cached descriptor shows it cannot (server
falls back), forward-and-defer on cache-miss, and raise only on a malformed
token. Both the main completion path and the fake-tool correction retry path
MUST forward identically. `_execute_sdk_completion` MUST accept `reasoning_effort`
as an explicit keyword argument (no `**kwargs` smuggle).

**Module References (MUST:11):**
- Layer-1 gate: `request_adapter.validate_reasoning_effort`
- Provider call site: `provider.GitHubCopilotProvider.complete` (pre-SDK
  capability gate) and `provider.GitHubCopilotProvider._execute_sdk_completion`
  (explicit `reasoning_effort` parameter; both main and fake-tool-retry paths)
- Membrane forward: `sdk_adapter.client.CopilotClientWrapper.session`
  (forwards `reasoning_effort` to `CopilotClient.create_session`)
- Carrier field: `sdk_adapter.types.CompletionRequest.reasoning_effort`
- Capability descriptor: `sdk_adapter.CopilotModelInfo.supports_reasoning_effort`
  and `supported_reasoning_efforts`
- Layer-2 backstop: `config/data/errors.yaml` rule P4 → `error_translation.py`

This pattern parallels MUST:10 (forward-not-enforce). The sibling Anthropic
provider's pattern is **forwarding-only** (`getattr(request, "reasoning_effort",
None)` straight into the Anthropic SDK call without a capability gate); this
provider adds the Layer-1 capability gate because the GitHub Copilot SDK
exposes per-model capability metadata (`CopilotModelInfo`) that the Anthropic
provider does not have, and because a server-side rejection here surfaces as a
remote `JsonRpcError` rather than a local TypeError. Layer 1's shape gate keeps
a malformed or unknown token local with a helpful error enumerating the accepted
values; a well-formed effort the resolved model merely cannot consume is instead
dropped to `None` (the field is omitted; the server falls back), not surfaced as
an error, and a cache miss forwards and defers final validation to the Layer-2
backstop.

**Provider obligations under MUST:12 (`context_tier`):** when not None and not
empty, validate against the static SDK literal allowlist `{"default","long_context"}`
(case-sensitive) and forward the verbatim string to `client.session(context_tier=...)`;
both the main completion path and the fake-tool correction retry path MUST forward
identically. `_execute_sdk_completion` MUST accept `context_tier` as an explicit
keyword argument (no `**kwargs` smuggle). The rejected value MUST be redacted in the
error message and any log line. There is **no per-model capability gate** (the SDK
exposes no context-tier descriptor) and **no Layer-2 backstop mapping** specific to
this field beyond the generic SDK-error translation. Mixed-case values (e.g.
`"Long_Context"`) are rejected; the SDK contract is strictly lowercase per
`Literal["default","long_context"]`.

**Interaction with MUST:13:** when provider config `enable_long_context` parses
truthy and `ChatRequest.context_tier` is None/empty, the effective tier entering
this gate is `"long_context"`; the gate's validation and forwarding behaviour are
otherwise unchanged (the default is resolved before this gate and still passes
through it).

**Visibility note (out of scope for MUST:12):** the SDK echoes the effective tier on
the session-start event (`SessionStartData.context_tier`). Emitting it into the
observability/usage payload is deferred to a separate change-set by owner decision;
MUST:12 is forward-only and does not obligate emission.

**Module References (MUST:12):**
- Static gate: `request_adapter.validate_context_tier` (allowlist
  `_CONTEXT_TIER_ALLOWLIST = frozenset({"default","long_context"})`)
- Provider call site: `provider.GitHubCopilotProvider.complete` (pre-SDK static gate)
  and `provider.GitHubCopilotProvider._execute_sdk_completion` (explicit `context_tier`
  parameter; both main and fake-tool-retry paths)
- Membrane forward: `sdk_adapter.client.CopilotClientWrapper.session` (forwards the
  verbatim string to `CopilotClient.create_session(context_tier=...)`)
- Carrier field: `sdk_adapter.types.CompletionRequest.context_tier`

**Provider obligations under MUST:13 (`enable_long_context` default):** the
provider reads a runtime-config boolean `enable_long_context` once at init via
`_parse_raw_flag` (the same parser as the `raw` flag) and stores it on
`self._enable_long_context`. In `complete()`, BEFORE the MUST:12 gate, it
resolves an **effective** context_tier: if the caller's `ChatRequest.context_tier`
is None/empty AND `self._enable_long_context` is True, the effective tier
defaults to `"long_context"`; a caller-supplied non-empty value MUST take
precedence and MUST NOT be overridden. The effective tier is a transient local
value — the provider MUST NOT mutate `ChatRequest`. The effective tier is then
passed through `validate_context_tier` exactly like MUST:12 (so `"long_context"`,
being in the allowlist by construction, forwards on both the main and
fake-tool-retry call sites; an invalid value would still raise
`kernel_errors.ConfigurationError` pre-flight). There is **no per-model window
gate** — the default forwards `"long_context"` even on a small-window model (the
SDK exposes no context-tier capability descriptor); this is deliberate and a test
pins it. The flag selects/reports the tier; it does **not** unlock capacity (the
SDK serves each model's advertised window under any tier). `enable_long_context`
is provider runtime config (mirroring `self._raw` / `use_streaming` /
`default_model`), not packaged `config/_*.py` policy and not YAML.

**Module References (MUST:13):**
- Config knob: `provider.GitHubCopilotProvider.get_info` ConfigField
  `enable_long_context` (`field_type="boolean"`, `default="false"`, `required=False`)
- Parser: `provider._parse_raw_flag` (allowlist-truthy; reused, not renamed)
- Carrier: `provider.GitHubCopilotProvider._enable_long_context` (parsed once in
  `__init__` from `self.config.get("enable_long_context", False)`)
- Default injection: `provider.GitHubCopilotProvider.complete` (single site,
  immediately before the MUST:12 gate; the resolved `validated_context_tier`
  threads into both `_execute_sdk_completion` call sites)

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:complete:MUST:1` | Creates ephemeral session |
| `provider-protocol:complete:MUST:2` | Forwards tools to SDK session |
| `provider-protocol:complete:MUST:3` | Captures tool calls |
| `provider-protocol:complete:MUST:4` | Destroys session after turn |
| `provider-protocol:complete:MUST:5` | No state between calls |
| `provider-protocol:complete:MUST:6` | Detects fake tool calls and retries with correction |
| `provider-protocol:complete:MUST:7` | Extracts images from last user message |
| `provider-protocol:complete:MUST:8` | Forwards images as BlobAttachments to SDK |
| `provider-protocol:complete:MUST:9` | When malformed tool sequences are detected (tool call without matching tool result in current request), MUST insert synthetic tool-result messages before prompt extraction and MUST log one WARNING per repair event; MUST NOT raise |
| `provider-protocol:complete:MUST:10` | When `ChatRequest.max_output_tokens` is not None, MUST forward it to SDK `create_session()` as `inference={"capabilities": ModelCapabilitiesOverride(limits=ModelCapabilitiesOverrideLimits(max_output_tokens=<value>))}` on every session of the call, including the fake-tool correction; MUST NOT raise |
| `provider-protocol:complete:MUST:11` | When `ChatRequest.reasoning_effort` is not None and not empty, MUST resolve the value through the capability-aware `validate_reasoning_effort` gate before any SDK call: when the resolved model's `CopilotModelInfo` is cached, `supports_reasoning_effort` is True, the value is listed in `supported_reasoning_efforts`, AND the value matches the universal safe-token shape (`_REASONING_EFFORT_TOKEN_RE`, lowercase `[a-z][a-z0-9_]{0,15}`), the value MUST be accepted verbatim — the model's advertised set is authoritative and WIDENS allowlist acceptance beyond the static fallback set (e.g. `minimal`, advertised by live `list_models` for `gemini-3.5-flash` yet absent from the static list); widening relaxes only allowlist membership, never the lexical safe-token shape, so a malformed or secret-shaped token that a poisoned on-disk model cache advertises is NOT early-accepted and instead falls through to the shape check (rejected, value redacted). Otherwise the shared fallback-allowlist shape check applies (`_check_effort_shape`, case-sensitive against `{"none","low","medium","high","xhigh","max"}` — the provider's own static set; the SDK `ReasoningEffort` has been an open `str` alias since v1.0.35, so it constrains nothing; a malformed, mixed-case, overlong, or unknown token that the model does not early-accept (not cache-confirmed `supports_reasoning_effort=True` and listed in `supported_reasoning_efforts`) MUST raise `kernel_errors.ConfigurationError`, identically for every such model, before any SDK call). When the model's `CopilotModelInfo` is cached and the model cannot consume a shape-valid value (`supports_reasoning_effort` is False, OR `supported_reasoning_efforts` is non-empty and does not list the value) the caller value MUST be DROPPED to `None` (NOT raised), emitting one WARNING log naming the model and the drop reason so the field is omitted and the server falls back to its default; on cache-miss (`CopilotModelInfo` unavailable) MUST emit an INFO log and forward, deferring final per-model validation to the SDK Layer-2 backstop; otherwise MUST forward verbatim to `client.session(reasoning_effort=<value>)` on BOTH the main and fake-tool-retry call sites. This drop-not-raise leniency for a capability mismatch mirrors `complete:MUST:14` (operator default); only a malformed token stays fail-loud. |
| `provider-protocol:complete:MUST:12` | When the request supplies a `context_tier` attribute (via `getattr(request, "context_tier", None)`) that is not None and not empty, MUST pre-validate the value against the static SDK literal allowlist `{"default","long_context"}` (case-sensitive); the empty string is treated as None; there is NO per-model capability gate (the SDK exposes no context-tier descriptor); on any mismatch MUST raise `kernel_errors.ConfigurationError` (rejected value redacted) before any SDK call; otherwise MUST forward the verbatim string to `client.session(context_tier=<value>)` on BOTH the main and fake-tool-retry call sites (`_execute_sdk_completion` accepts `context_tier` as an explicit keyword argument, no `**kwargs` smuggle); MUST forward the string |
| `provider-protocol:complete:MUST:13` | The provider reads runtime config `enable_long_context` once in `__init__` via `_parse_raw_flag` (the shared boolean-config parser, reused from the `raw` flag: bool True, or string ∈ {`"true"`,`"1"`,`"yes"`} after `.lower()` → True; every other string (e.g. `"maybe"`, whitespace-padded `" true "`, `""`, `"false"`, `"0"`, `"no"`) and `None` → False; a non-bool/non-str value delegates to Python truthiness, consistent with the `raw` flag and pinned by `test_provider_branches`; MUST NOT raise — fail-safe for the bool/str/None values a boolean config field can hold). In `complete()`, BEFORE the MUST:12 gate, when the request's `context_tier` attribute is absent, None, or empty AND the parsed flag is True, MUST resolve an effective `context_tier` of `"long_context"` (a transient local; MUST NOT mutate the request); a caller-supplied non-empty `context_tier` MUST take precedence; the effective tier MUST pass through `validate_context_tier` before any SDK call and MUST forward identically on BOTH the main and fake-tool-retry call sites; there is NO per-model window gate (forwards even on a small-window model); the flag selects the tier and MUST NOT be described as unlocking capacity |
| `provider-protocol:complete:MUST:14` | The provider reads runtime config `reasoning_effort` once in `__init__`; the literal `"model default"` (matched case-insensitively after trimming surrounding whitespace) and the empty string both normalise to `None` (no stored default), and any other string value is stripped of surrounding whitespace (case preserved) and stored, while a non-str config value normalises to `None`. In `complete()`, when the caller supplied no `reasoning_effort` (`ChatRequest.reasoning_effort` is `None` or empty) AND a stored default is configured (not `None`) AND the call is not `extended_thinking=False` (`complete:MUST:17`), MUST resolve the stored default through the capability-aware `resolve_provider_default_effort` gate before any SDK call: when the resolved model's `CopilotModelInfo` is cached, `supports_reasoning_effort` is True, the value is listed in `supported_reasoning_efforts`, AND the value matches the universal safe-token shape (`_REASONING_EFFORT_TOKEN_RE`), the value MUST be accepted verbatim — the model's advertised set is authoritative and WIDENS allowlist acceptance beyond the static fallback set (symmetric with `complete:MUST:11`; e.g. `minimal` for `gemini-3.5-flash`); widening relaxes only allowlist membership, never the lexical safe-token shape, so a malformed or secret-shaped advertised token is NOT early-accepted and instead falls through to the shape check (rejected, value redacted). Otherwise the shared fallback-allowlist shape check applies (`_check_effort_shape`, case-sensitive — a malformed or unknown token that the model does not early-accept (not cache-confirmed `supports_reasoning_effort=True` and listed in `supported_reasoning_efforts`) MUST raise `kernel_errors.ConfigurationError`, identically for every such model, before any SDK call). When the model's `CopilotModelInfo` is cached and the model cannot consume a shape-valid value (`supports_reasoning_effort` is False, OR `supported_reasoning_efforts` is non-empty and does not list the value) the operator default MUST be DROPPED to `None` (NOT raised), emitting one INFO log naming the model and the drop reason so the field is omitted and the server falls back to its default; on cache-miss (`CopilotModelInfo` unavailable) MUST forward the value and emit an INFO log deferring final per-model validation to the SDK Layer-2 backstop; otherwise MUST forward the value. This drop-not-raise leniency for a capability mismatch is symmetric with `complete:MUST:11` (a caller-supplied `reasoning_effort` the resolved model cannot consume is likewise dropped to `None`), differing only in log scope — the caller drop logs at WARNING, the operator-default drop at INFO — and both raise only on a malformed token. The operator default fills in ONLY when the caller supplied no `reasoning_effort`; a caller value dropped for an incapable model does NOT re-trigger the operator default on the same model. A caller-supplied non-empty `reasoning_effort` MUST take precedence (the stored default is not consulted when the caller supplies one); the resolved effective value MUST forward identically on BOTH the main and fake-tool-retry call sites; MUST NOT mutate `ChatRequest`. Note: the stored `reasoning_effort` is the operator-configured provider default (from config); a model's advertised `defaults["reasoning_effort"]` (from the SDK) is informational for display only and is NOT auto-injected — when no provider default is configured, or when the configured default is dropped for an incapable model, the field is omitted and the server falls back to its default. |
| `provider-protocol:complete:MUST:15` | When the serialized prompt contains at least one `assistant` or `tool` block, MUST prefix it with `request_adapter.HISTORY_PREAMBLE`, which states that the blocks are the conversation so far, that Tool Call entries were already made and Tool Result entries are their completed results, and that the model continues as the assistant from the last block. A prompt with only `user`/`developer` blocks MUST NOT carry the preamble. The preamble MUST contain no `[ALL_CAPS]` role-marker sequence |
| `provider-protocol:complete:MUST:16` | When `ChatRequest.tool_choice` is `"none"` (or a dict with `type="none"`), MUST offer no tools to the SDK session, so the session is created with `tools.available_tools=[]` (the SDK sends an empty allowlist, which enables no tool: built-ins stay blocked per `deny-destroy:ToolSuppression:MUST:3`), even when `ChatRequest.tools` is non-empty; tool-call and tool-result messages MUST still be serialized into the prompt. This lets an orchestrator run a text-only finalization turn. Other `tool_choice` values do not change the offered tools |
| `provider-protocol:complete:MUST:17` | `complete()` MUST honor the public kwargs `model`, `reasoning_effort` and `extended_thinking` as the sibling providers do. Precedence: typed `ChatRequest` field (`model`, `reasoning_effort`) > public kwarg > provider config default; then the YAML default for `model`, the model's own default for `reasoning_effort`. `extended_thinking` never sets an effort: orchestrators send it on ordinary calls, so mapping it would override the operator's configured `reasoning_effort`. `extended_thinking=False` skips the provider config default for that call (a typed or kwarg effort still wins); any other value leaves it applied. With no effort from the request or kwarg, the provider config default applies. Non-string or empty `model` kwargs are ignored |
| `provider-protocol:complete:MUST:18` | `ChatRequest.timeout`, when set, MUST be the per-call deadline and take precedence over the provider-level default (config `timeout`, YAML default). Unset means no change. A value that cannot be a deadline (`<= 0`, not finite) MUST raise `ConfigurationError` before any event or SDK work (pre-flight, `observability:Events:MUST:6`). The effective value is the `timeout` of the `llm:request` event |
| `provider-protocol:complete:MUST:19` | `ChatRequest.response_format` of type JSON schema MUST be forwarded as the SDK per-send `response_schema` (the schema itself), on every send of the call including the fake-tool correction turn. JSON-object mode carries no schema and cannot be enforced, so the call MUST run as plain text and the `ChatResponse.degradation` marker MUST be set (`requested="json"`, `actual="text"`). Text or unset changes nothing. The provider does not validate the reply against the schema. The SDK always sends the schema with `strict: true` and has no per-send switch, so a request's `strict=False` is not honored. |
| `provider-protocol:complete:MUST:20` | Once per provider, after the timeout is validated and before the capability gates (`MUST:11`, `MUST:14`) and the first inference, with empty in-memory model metadata, MUST fill it from the wrapper's memoized SDK model list (translated through `fetch_models`), bounded by the completion timeout; a failure or timeout MUST NOT fail the completion and MUST NOT be retried by that call (a failed mount-time attempt, `mount:MUST:8`, or a cancelled attempt does not use up the one attempt); a cancellation MUST raise `AbortError`; `list_models()` MUST NOT be affected |

---

### 5. parse_tool_calls()

```python
def parse_tool_calls(self, response: ChatResponse) -> list[ToolCall]: ...
```

**Note:** Returns `list[ToolCall]`, NOT `list[ToolCallBlock]`. `ToolCall` has `arguments`, not `input`.

**Behavioral Requirements:**
- **MUST** extract tool calls from response
- **MUST** return empty list if no tool calls
- **MUST NOT** execute tools (orchestrator responsibility)
- **MUST** preserve tool call IDs for result correlation
- **MUST** be synchronous — callers MUST NOT await the return value

**Synchronous Contract:**

`parse_tool_calls` is defined as a plain function (not a coroutine) at every
layer of the Amplifier stack. This is not a convention — it is a hard requirement
imposed by the kernel bridges that call this method without `await`:

- **Python Protocol** (`amplifier_core/interfaces.py`, class `Provider(Protocol)`):
  `def parse_tool_calls(self, response: ChatResponse) -> list[ToolCall]`
- **Rust trait** (`amplifier-core/crates/amplifier-core/src/traits.rs:188`):
  `fn parse_tool_calls(&self, response: &ChatResponse) -> Vec<ToolCall>`
- **WASM bridge** (`amplifier-core/crates/amplifier-core/src/bridges/wasm_provider.rs:255`):
  inline comment — *"Call WASM synchronously. parse_tool_calls is not async in the trait"*
- **gRPC bridge** (`amplifier-core/crates/amplifier-core/src/bridges/grpc_provider.rs:174`):
  `fn parse_tool_calls(&self, response: &ChatResponse) -> Vec<ToolCall>`

**Consequence of violation:** An `async def` implementation returns a coroutine
object. Python coroutines are truthy — the kernel's tool-dispatch loop would
interpret every response as having tool calls regardless of actual content. This
failure is silent: no exception is raised, no type error, no warning. The kernel
enters an infinite dispatch loop on ordinary text responses.

**ToolCall Structure:**
```python
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]  # NOT "input"
```

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:parse_tool_calls:MUST:1` | Extracts tool calls |
| `provider-protocol:parse_tool_calls:MUST:2` | Returns empty list when none |
| `provider-protocol:parse_tool_calls:MUST:3` | Preserves tool call IDs |
| `provider-protocol:parse_tool_calls:MUST:4` | Uses arguments, not input |
| `provider-protocol:parse_tool_calls:MUST:5` | Is synchronous — callers must not await |

---

## Observability Hooks

### Hook Emission Requirements

Providers **MUST** emit observability events to `coordinator.hooks.emit()` for integration with Amplifier's monitoring infrastructure.

**Evidence:** All canonical providers (anthropic, openai, azure-openai) emit these hooks.

### Required Events

#### llm:request

**MUST** emit before SDK API call with request metadata.

```python
await self._emit_event("llm:request", {
    "provider": self.name,
    "model": model,
    "message_count": len(messages),
    "tool_count": len(tools) if tools else 0,
    "streaming": use_streaming,
    "timeout": timeout,
    # Optional: "raw": redact_secrets(raw_payload) for debug
})
```

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:hooks:llm_request:MUST:1` | Emits before SDK call |
| `provider-protocol:hooks:llm_request:MUST:2` | Includes provider, model, message_count |

#### llm:response

**MUST** emit after SDK response with status and timing.

```python
# Success
await self._emit_event("llm:response", {
    "provider": self.name,
    "model": resolved_model or model,  # model actually used; `request_id` joins to llm:request
    "status": "ok",
    "duration_ms": elapsed_ms,
    "usage": {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    },
    # Per amplifier-core proto: "stop", "tool_calls", "length", "content_filter"
    # Not "end_turn" which is an SDK-specific input value
    "finish_reason": response.finish_reason or "stop",
    "tool_calls": len(response.tool_calls) if response.tool_calls else 0,
})

# Error
await self._emit_event("llm:response", {
    "provider": self.name,
    "model": model,
    "status": "error",
    "duration_ms": elapsed_ms,
    "error_type": type(error).__name__,
    "error_message": str(error),
})
```

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:hooks:llm_response:MUST:1` | Emits after SDK response |
| `provider-protocol:hooks:llm_response:MUST:2` | Includes duration_ms timing |
| `provider-protocol:hooks:llm_response:MUST:3` | Uses status "ok" or "error" |

#### PROVIDER_RETRY (provider:retry)

**MUST** emit before retry sleep when retrying failed requests.

```python
from amplifier_core.events import PROVIDER_RETRY

await self._emit_event(PROVIDER_RETRY, {
    "provider": self.name,
    "model": model,
    "attempt": attempt,
    "max_retries": max_retries,
    "delay": delay_seconds,
    "retry_after": retry_after,   # float seconds from Retry-After header, or None
    "error_type": type(error).__name__,
    "error_message": str(error),  # sanitized via redact_sensitive_text()
})
```

**Payload field types:**
| Field | Type | Notes |
|-------|------|-------|
| `provider` | `str` | Always `"github-copilot"` |
| `model` | `str` | Model ID passed to complete() |
| `attempt` | `int` | 1-based retry count |
| `max_retries` | `int` | From RetryPolicy.max_attempts |
| `delay` | `float` | Seconds sleep will block |
| `retry_after` | `float \| None` | Server Retry-After value; `None` if not present |
| `error_type` | `str` | Kernel error class name |
| `error_message` | `str` | Sanitized via `redact_sensitive_text()` |

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:hooks:provider_retry:MUST:1` | Emits before retry sleep |
| `provider-protocol:hooks:provider_retry:MUST:2` | Includes attempt, max_retries, delay, error_type |
| `provider-protocol:hooks:provider_retry:MUST:3` | Includes retry_after (float or None) — never absent |

### Event Ordering Contract

- **MUST** emit `llm:request` BEFORE `llm:response`
- **MUST** emit `PROVIDER_RETRY` between `llm:request` and next retry attempt

### Graceful Degradation

- **MUST** handle missing coordinator gracefully (no raise)
- **MUST** catch and log hook emission errors (no raise)

The real hook emission mechanism is the `llm_lifecycle` async context manager in `observability.py`,
not a `_emit_event()` method. The context manager handles request, response, and retry hooks
as a unit, ensuring the response hook always fires even on error paths.

```python
# Real pattern — observability.py llm_lifecycle context manager
from .observability import llm_lifecycle

async with llm_lifecycle(coordinator, model) as ctx:
    await ctx.emit_request(request_payload)
    response = await sdk_call(...)
    await ctx.emit_response(response)
# llm_lifecycle emits llm:response on exit even if exception raised
```

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:hooks:emit:MUST:1` | No raise on missing coordinator |
| `provider-protocol:hooks:emit:MUST:2` | No raise on hook errors |

---

## Cross-References

- **deny-destroy.md** — Session ephemerality and deny hook requirements
- **error-hierarchy.md** — Exception translation requirements (kernel types)
- **amplifier-core PROVIDER_CONTRACT.md** — Kernel interface specification

---

## Quality Gates

**MUST** constraints for release readiness:

| Gate | Command | Requirement |
|------|---------|-------------|
| Main package lint | `ruff check amplifier_module_provider_github_copilot/` | 0 errors |
| Main package types | `pyright amplifier_module_provider_github_copilot/` | 0 errors |
| **Test file types** | `pyright tests/` | **0 errors** |
| Full repo types | `pyright .` | 0 errors |
| All tests pass | `pytest tests/ -v` | 0 failures |

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:QualityGates:MUST:1` | Test files must be type-clean (zero pyright errors) |
| `provider-protocol:QualityGates:MUST:2` | Full-repo `pyright .` must pass before release |

**Rationale:** Running pyright only on the main package allowed test file errors to accumulate undetected. Test files are part of the deliverable and must be type-clean for Microsoft OSS release.

---

## Public API Surface

### __all__ Export List

The module's `__all__` defines the stable public API.

**Behavioral Requirements:**
- **MUST** export only `mount` and the provider class
- **MUST NOT** re-export kernel types (`ModelInfo`, `ProviderInfo`)
- **MUST** match ecosystem convention (anthropic, openai, azure-openai)

**Rationale:** Kernel types belong to `amplifier_core`. Re-exporting them couples the provider's API to kernel internals and creates version skew risks.

**Canonical Pattern:**
```python
__all__ = ["mount", "GitHubCopilotProvider"]
```

**Test Anchors:**
| Anchor | Clause |
|--------|--------|
| `provider-protocol:public_api:MUST:1` | Exports only mount and provider class |
| `provider-protocol:public_api:MUST:2` | Does not re-export kernel types |

---

## Implementation Checklist

- [ ] `mount()` accepts `ModuleCoordinator` type (not `Any`)
- [ ] `mount()` returns cleanup callable
- [ ] `name` property returns "github-copilot"
- [ ] `get_info()` returns valid ProviderInfo
- [ ] `get_info()` includes config_fields with GitHub token field
- [ ] `list_models()` queries uncached SDK RPC and applies explicit recommendation policy
- [ ] `complete()` accepts `**kwargs` (not named callback)
- [ ] `complete()` creates ephemeral session with deny hook
- [ ] `complete()` forwards tools to SDK session (per sdk-boundary.md ToolForwarding:MUST:1)
- [ ] `complete()` captures and returns tool calls
- [ ] `parse_tool_calls()` returns `list[ToolCall]`
- [ ] `parse_tool_calls()` uses `arguments` field
- [ ] All SDK errors translated to kernel types
- [ ] **Test files pass `pyright tests/` with 0 errors**
- [ ] `complete()` emits `llm:request` before SDK call
- [ ] `complete()` emits `llm:response` after completion (success or error)
- [ ] Retry loop emits `PROVIDER_RETRY` before sleep
- [ ] `llm_lifecycle` context manager handles missing coordinator gracefully
