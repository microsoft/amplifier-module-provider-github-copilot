"""Provider-local selectors: policy only, never an inventory or inference gate."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from fnmatch import fnmatchcase
from typing import Any

# Only recognize unambiguous version syntax. Everything else remains visible.
# Keep the whole non-version name: astra/luna/sol/terra, opus/sonnet/haiku,
# pro/flash/flash-lite, mini/codex, preview and picker routes are NOT equivalent.
_VERSION = re.compile(
    r"^(gpt|claude(?:-[a-z]+)?|gemini|grok|mai-[a-z]+)-"
    r"(\d+(?:[.-]\d+)*)(?=-|$)(.*)$"
)
_O_VERSION = re.compile(r"^(o)(\d+)(?=-|$)(.*)$")
_GENERIC_VERSION = re.compile(r"(?:^|-)(\d+(?:[.-]\d+)*)(?=-|$)")
_DATE = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8})$")
_PRERELEASE_SUFFIX = re.compile(r"-(?:preview|alpha|beta|exp)(?:-(?:\d{2}-\d{2}|\d{4}|\d+))?$")
_TOKEN_SPLIT = re.compile(r"[-_/.:]+")
_LITERAL_TOKEN = re.compile(r"[a-z0-9]+")
_GLOB_META = ("*", "?", "[")
_PRERELEASE_TOKENS = frozenset({"preview", "alpha", "beta", "exp"})
_NON_CHAT_TOKENS = frozenset(
    {
        "image",
        "video",
        "audio",
        "tts",
        "embedding",
        "embeddings",
        "realtime",
        "whisper",
        "moderation",
    }
)
_EXCLUDED_VARIANT_TOKENS = frozenset({"fast", "lite"})

# Public multi-vendor family-tracking patterns advertised in get_model_list_info()
# strictly when a matching live model exists in the user's Copilot account.
FAMILY_TRACK_SPECS: tuple[tuple[str, str, str], ...] = (
    ("claude-opus-*", "claude-opus", "Latest Claude Opus"),
    ("claude-sonnet-*", "claude-sonnet", "Latest Claude Sonnet"),
    ("claude-haiku-*", "claude-haiku", "Latest Claude Haiku"),
    ("gpt-*-astra", "gpt-astra", "Latest GPT Astra"),
    ("gpt-*-sol", "gpt-sol", "Latest GPT Sol"),
    ("gpt-*-luna", "gpt-luna", "Latest GPT Luna"),
    ("gemini-*-neon", "gemini-neon", "Latest Gemini Neon"),
    ("gemini-*-hydrogen", "gemini-hydrogen", "Latest Gemini Hydrogen"),
    ("gemini-*-flash", "gemini-flash", "Latest Gemini Flash"),
    ("gemini-*-pro", "gemini-pro", "Latest Gemini Pro"),
)


def is_model_pattern(model_id: str) -> bool:
    """Return True when ``model_id`` contains glob wildcard characters."""
    return isinstance(model_id, str) and any(ch in model_id for ch in _GLOB_META)


def _undated(model_id: str) -> tuple[str, str]:
    match = _DATE.search(model_id)
    return (model_id[: match.start()], match[1].replace("-", "")) if match else (model_id, "")


def _split_snapshot(model_id: str) -> tuple[str, str]:
    """Separate a valid trailing calendar date (-YYYY-MM-DD or -YYYYMMDD)."""
    match = _DATE.search(model_id)
    if match is None:
        return model_id, ""
    digits = match[1].replace("-", "")
    try:
        date(int(digits[:4]), int(digits[4:6]), int(digits[6:8]))
    except ValueError:
        return model_id, ""
    return model_id[: match.start()], digits


def _model_tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_SPLIT.split(text) if tok}


def _pattern_literal_tokens(pattern_lower: str) -> set[str]:
    return set(_LITERAL_TOKEN.findall(pattern_lower))


def _decompose_candidate(model_id_lower: str) -> tuple[str, str, str, bool]:
    """Return (undated_base, canonical_base, snapshot_yyyymmdd, is_prerelease)."""
    undated_base, snapshot = _split_snapshot(model_id_lower)
    is_prerelease = bool(_model_tokens(undated_base) & _PRERELEASE_TOKENS)
    canonical_base = _PRERELEASE_SUFFIX.sub("", undated_base)
    if not snapshot and canonical_base != undated_base:
        canonical_base, snapshot = _split_snapshot(canonical_base)
    return undated_base, canonical_base, snapshot, is_prerelease


def _parse_version_tuple(canonical_base: str) -> tuple[int, ...] | None:
    """Extract a normalized numeric version tuple supporting dotted and dashed formats."""
    match = _VERSION.fullmatch(canonical_base) or _O_VERSION.fullmatch(canonical_base)
    if match is not None:
        prefix = match.group(1)
        version_str = match.group(2)
        # Legacy compact 2-digit Claude shorthands (e.g. claude-opus-41 == 4.1,
        # claude-35-sonnet == 3.5) must not outrank real dotted/dashed versions
        # like claude-opus-4.6.
        if (
            prefix.startswith("claude")
            and len(version_str) == 2
            and version_str.isdigit()
            and int(version_str[0]) >= 3
            and version_str[1] != "0"
        ):
            return (int(version_str[0]), int(version_str[1]))
    else:
        generic = _GENERIC_VERSION.search(canonical_base)
        if generic is None:
            return None
        version_str = generic.group(1)
    parts = [int(part) for part in re.split(r"[.-]", version_str)]
    while len(parts) < 2:
        parts.append(0)
    while len(parts) > 2 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _has_disallowed_variant(canonical_base: str, disallowed_variants: frozenset[str]) -> bool:
    """Return True when a disallowed speed/lite modifier appears as a variant suffix."""
    if not disallowed_variants:
        return False
    tokens = [tok for tok in _TOKEN_SPLIT.split(canonical_base) if tok]
    if not tokens:
        return False
    # Trailing variant suffix on canonical base (e.g. gpt-6.3-astra-fast,
    # gemini-3.8-flash-lite, claude-opus-4.6-fast, grok-4.7-fast).
    if tokens[-1] in disallowed_variants:
        return True
    # Post-version variant token (e.g. gpt-6.3-fast-astra), without dropping
    # pre-version product names such as grok-code-fast-1.
    match = _VERSION.fullmatch(canonical_base) or _O_VERSION.fullmatch(canonical_base)
    if match is not None and (_model_tokens(match.group(3)) & disallowed_variants):
        return True
    return False


def _pattern_match_rank(model_id: str) -> tuple[Any, ...]:
    """Deterministic ranking key for glob pattern matches.

    Priority:
      1. stable over preview/alpha/beta/exp
      2. highest (major, minor, ...) numeric version (versioned over unversioned)
      3. undated base alias over dated snapshot (-YYYY-MM-DD / -YYYYMMDD),
         then newest snapshot date
      4. deterministic tie-breaker (shorter canonical ID, then lexicographic)
    """
    folded = model_id.casefold()
    _undated_base, canonical_base, snapshot, is_prerelease = _decompose_candidate(folded)
    version = _parse_version_tuple(canonical_base)
    return (
        not is_prerelease,
        1 if version is not None else 0,
        version if version is not None else (),
        not snapshot,
        snapshot,
        -len(model_id),
        model_id,
    )


def resolve_model_pattern(pattern: str, available_models: Sequence[str]) -> str | None:
    """Select the highest-ranked concrete model ID matching glob ``pattern``.

    Excludes media/non-chat variants (image, video, audio, tts, embedding,
    realtime, whisper, moderation) and speed/lite sub-tier suffixes (fast, lite)
    unless explicitly named in ``pattern``.
    """
    if not isinstance(pattern, str) or not pattern:
        return None
    pattern_lower = pattern.casefold()
    pattern_literals = _pattern_literal_tokens(pattern_lower)
    disallowed_non_chat = _NON_CHAT_TOKENS - pattern_literals
    disallowed_variants = _EXCLUDED_VARIANT_TOKENS - pattern_literals
    matches: list[str] = []
    for candidate in available_models:
        if not isinstance(candidate, str) or not candidate or is_model_pattern(candidate):
            continue
        candidate_lower = candidate.casefold()
        if _model_tokens(candidate_lower) & disallowed_non_chat:
            continue
        undated_base, canonical_base, _snapshot, _is_prerelease = _decompose_candidate(
            candidate_lower
        )
        if _has_disallowed_variant(canonical_base, disallowed_variants):
            continue
        if (
            fnmatchcase(candidate_lower, pattern_lower)
            or fnmatchcase(undated_base, pattern_lower)
            or fnmatchcase(canonical_base, pattern_lower)
        ):
            matches.append(candidate)
    if not matches:
        return None
    return max(matches, key=_pattern_match_rank)


def build_family_tracks(live_models: Sequence[str]) -> list[dict[str, str]]:
    """Build fresh live-only family track metadata from discovered SDK model IDs.

    Returns ``[]`` when ``live_models`` is empty and omits any track whose
    resolved model is absent or empty. Never fabricates static entries.
    """
    if not live_models:
        return []
    tracks: list[dict[str, str]] = []
    for pattern, family, display_name in FAMILY_TRACK_SPECS:
        resolved = resolve_model_pattern(pattern, live_models)
        if resolved:
            tracks.append(
                {
                    "id": pattern,
                    "family": family,
                    "display_name": display_name,
                    "resolved_model": resolved,
                    "source": "live",
                }
            )
    return tracks


def _family_version(model_id: str) -> tuple[str, tuple[int, ...], str] | None:
    base, date = _undated(model_id.casefold())
    match = _VERSION.fullmatch(base) or _O_VERSION.fullmatch(base)
    if match is None:
        return None
    prefix, version, suffix = match.groups()
    # Both claude-3.5-sonnet and claude-sonnet-4.5 identify the Sonnet family.
    # Preserve all suffixes, including unknown future tiers, rather than guessing.
    family = prefix + suffix
    numbers = tuple(int(part) for part in re.split(r"[.-]", version))
    return family, numbers, date


@dataclass(frozen=True)
class ModelFilters:
    """Immutable copy of common selectors plus explicit recommendation policy."""

    include: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()
    hide_dated: bool = False
    latest_per_family: bool = False

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> ModelFilters:
        if not isinstance(value, Mapping):
            raise TypeError("model filters must be a mapping")
        if set(value) - {"include", "exclude", "hide_dated", "latest_per_family"}:
            raise ValueError("unknown model filter key")

        def patterns(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
            raw = value.get(key, default)
            if not isinstance(raw, (list, tuple)) or any(
                not isinstance(pattern, str) or not pattern.strip() for pattern in raw
            ):
                raise ValueError(f"model filters {key} must be a list of nonblank strings")
            return tuple(raw)

        def flag(key: str) -> bool:
            raw = value.get(key, False)
            if not isinstance(raw, bool):
                raise TypeError(f"model filters {key} must be a boolean")
            return raw

        return cls(
            patterns("include", ("*",)),
            patterns("exclude", ()),
            flag("hide_dated"),
            flag("latest_per_family"),
        )

    def select(self, ids: list[str]) -> list[str]:
        selected = {
            model_id
            for model_id in ids
            if any(fnmatchcase(model_id.casefold(), pattern.casefold()) for pattern in self.include)
            and not any(
                fnmatchcase(model_id.casefold(), pattern.casefold()) for pattern in self.exclude
            )
        }
        if self.hide_dated:
            folded = {model_id.casefold() for model_id in selected}
            selected = {
                model_id
                for model_id in selected
                if not ((parts := _undated(model_id.casefold()))[1] and parts[0] in folded)
            }
        if self.latest_per_family:
            # Version first, alias before its SAME-version snapshot, newest date
            # for snapshot-only ties. No cross-family quality/cost ranking.
            best: dict[str, tuple[tuple[int, ...], bool, str]] = {}
            parsed = {model_id: _family_version(model_id) for model_id in selected}
            for parts in parsed.values():
                if parts is not None:
                    family, version, date = parts
                    rank = (version, not date, date)
                    best[family] = max(best.get(family, rank), rank)
            selected = {
                model_id
                for model_id, parts in parsed.items()
                if parts is None or (parts[1], not parts[2], parts[2]) == best[parts[0]]
            }
        return sorted(selected)

    def as_dict(self) -> dict[str, object]:
        return {
            "include": list(self.include),
            "exclude": list(self.exclude),
            "hide_dated": self.hide_dated,
            "latest_per_family": self.latest_per_family,
        }


def selector_schema() -> dict[str, object]:
    """Fresh metadata, not references to live policy."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "include": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "default": ["*"],
                "description": "Case-insensitive OS-independent globs; [] includes none.",
            },
            "exclude": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "default": [],
                "description": "Case-insensitive OS-independent globs; exclusion wins.",
            },
            "hide_dated": {
                "type": "boolean",
                "default": False,
                "description": "Hide YYYY-MM-DD/YYYYMMDD snapshots if their alias is selected.",
            },
            "latest_per_family": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Latest numeric version per recognized vendor/family/tier/route; alias before "
                    "matching snapshot, newest snapshot otherwise. Unknown names remain visible."
                ),
            },
        },
    }
