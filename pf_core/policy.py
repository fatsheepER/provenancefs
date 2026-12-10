"""Three-tier file classification and `pf.toml` policy engine for ProvenanceFS v2.

Layer precedence (lowest to highest):
    PolicySource.BUILTIN < PolicySource.HOST_TASK < PolicySource.REPO_PF_TOML

Tier conflict resolution:
    [shared] > Tier.SCRATCH (Tier 3 ignore) > Tier.ARTIFACT (Tier 2 include) > Tier.SOURCE (Tier 1 text)

Content safety valve:
    Any regular file not matched by Tier 3 ignore or explicit Tier 2 include is
    checked for size <= `max_text_bytes` (default 2 MiB), absence of NUL bytes,
    and valid UTF-8. Files failing this check are automatically classified as
    Tier.ARTIFACT (Tier 2), never discarded.
"""

from __future__ import annotations

import codecs
import os
import stat
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from functools import _CacheInfo, lru_cache
from pathlib import Path
from typing import BinaryIO

import pathspec

from .contracts import DEFAULT_MAX_TEXT_BYTES, PolicySource, Tier, normalize_relpath

DEFAULT_SAMPLE_BYTES = 8192
CLASSIFY_PATH_CACHE_MAXSIZE = 8192
REPO_POLICY_RELPATH = "pf.toml"

# Built-in Tier 3 (Scratch / Ignored) patterns: ephemeral caches, VCS internals,
# editor swap files, and intermediate compiler object files.
# Intentionally avoids blanket-ignoring `build/` or `target/` so compiled final
# outputs (e.g. `.so`, executables) can remain first-class Tier 2 artifacts.
BUILTIN_TIER3_IGNORE: tuple[str, ...] = (
    # VCS & generic caches
    ".git/",
    ".cache/",
    ".tmp/",
    "coverage/",
    "htmlcov/",
    # Python caches & packaging junk
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    ".pytest_cache/",
    ".pytest_tmp/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".tox/",
    ".nox/",
    ".venv/",
    "venv/",
    ".eggs/",
    "*.egg-info/",
    # JS / TS / Node caches
    "node_modules/",
    ".npm/",
    ".yarn/",
    ".next/",
    ".nuxt/",
    ".vite/",
    ".vitest-cache/",
    ".turbo/",
    ".parcel-cache/",
    ".eslintcache",
    ".jest-cache/",
    "*.tsbuildinfo",
    # Native / Rust / Java / Python packaging intermediate build caches
    "build/**/*.o",
    "build/**/*.obj",
    "build/**/*.d",
    "build/**/*.lo",
    "build/**/*.la",
    "build/lib.*/",
    "build/temp.*/",
    "build/bdist.*/",
    "dist/",
    "CMakeFiles/",
    "target/debug/deps/",
    "target/debug/incremental/",
    "target/release/deps/",
    "target/release/incremental/",
    "target/tmp/",
    ".gradle/",
    # Editor swap / backup noise
    "*.swp",
    "*.swo",
    "*~",
    ".DS_Store",
)

# Built-in Tier 2 (Artifact) CAS storage patterns: binary, archive, media, database, and compiled outputs.
# Serves purely as storage hints (CAS vs Tier 1 SQLite); does NOT automatically make generic binaries derived.
BUILTIN_TIER2_INCLUDE: tuple[str, ...] = (
    # Scientific / ML / tabular artifacts
    "*.npz",
    "*.npy",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.onnx",
    "*.safetensors",
    "*.h5",
    "*.hdf5",
    "*.parquet",
    "*.feather",
    "*.arrow",
    # Compiled libraries / binaries / CAD
    "*.so",
    "*.so.*",
    "*.dylib",
    "*.dll",
    "*.a",
    "*.lib",
    "*.wasm",
    "*.elf",
    "*.bin",
    "*.exe",
    "*.FCStd",
    # Archives / media / databases
    "*.whl",
    "*.jar",
    "*.class",
    "*.zip",
    "*.tar",
    "*.gz",
    "*.tgz",
    "*.bz2",
    "*.xz",
    "*.zst",
    "*.pdf",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.webp",
    "*.sqlite",
    "*.sqlite3",
    "*.db",
)

BUILTIN_TIER1_INCLUDE: tuple[str, ...] = ()

# Built-in unambiguous derived outputs tracked in `STALE ARTIFACTS` (overridable via
# `pf.toml` `[derived]` `!pattern` or `replace = true`).
# Excludes generic binary formats (`*.bin`, `*.zip`, `*.tar`, `*.gz`, `*.sqlite`, `*.png`,
# `*.pdf`, etc.) which remain Tier 2 CAS storage only unless declared in `[derived]` or published.
BUILTIN_DERIVED_INCLUDE: tuple[str, ...] = (
    # Compiled / packaged outputs
    "*.so",
    "*.so.*",
    "*.dylib",
    "*.dll",
    "*.a",
    "*.lib",
    "*.wasm",
    "*.elf",
    "*.exe",
    "*.whl",
    "*.jar",
    "*.class",
    "*.FCStd",
    # ML / scientific outputs
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.onnx",
    "*.safetensors",
    "*.npz",
    "*.npy",
    "*.h5",
    "*.hdf5",
    "*.parquet",
    "*.feather",
    "*.arrow",
)

# Built-in `[tests]` patterns: strictly empty (zero directory/filename heuristics).
# Custom standalone test scripts must be explicitly declared via `pf.toml` `[tests]`
# or executed with `pf run --check -- <cmd>`.
BUILTIN_TESTS_INCLUDE: tuple[str, ...] = ()

# Built-in `[shared]` patterns: strictly empty (zero extension/path heuristics).
# Shared mutable paths must be explicitly declared via operator `--policy` (`HOST_TASK`)
# or published repo `pf.toml` `[shared]`.
BUILTIN_SHARED_PATHS: tuple[str, ...] = ()

_GLOB_METACHARS = frozenset("*?[]")


def validate_shared_pattern(pattern: str) -> str:
    """Validate a single `[shared]` gitignore-style pattern.

    Rejects empty/whitespace patterns, control characters, workspace-root matches,
    bare root negations, whole-workspace wildcards, and any `..` path traversal segment.
    """
    if not isinstance(pattern, str):
        raise ValueError(f"invalid [shared] pattern: expected string, got {type(pattern).__name__}")
    if "\x00" in pattern or "\n" in pattern or "\r" in pattern:
        raise ValueError(f"invalid [shared] pattern {pattern!r}: control characters are not allowed")
    stripped = pattern.strip()
    if not stripped:
        raise ValueError(f"invalid [shared] pattern {pattern!r}: empty or whitespace-only pattern is not allowed")

    body = stripped[1:] if stripped.startswith("!") else stripped
    body_stripped = body.strip()
    if not body_stripped:
        raise ValueError(f"invalid [shared] pattern {pattern!r}: bare negation is not allowed")

    raw_segments = body_stripped.split("/")
    if ".." in raw_segments:
        raise ValueError(f"invalid [shared] pattern {pattern!r}: '..' path traversal segment is not allowed")

    norm_segments = [seg for seg in raw_segments if seg not in ("", ".")]
    if not norm_segments:
        raise ValueError(f"invalid [shared] pattern {pattern!r}: workspace root pattern is not allowed")

    if all(set(seg) == {"*"} for seg in norm_segments):
        raise ValueError(f"invalid [shared] pattern {pattern!r}: whole-workspace wildcard is not allowed")

    return stripped


@dataclass(frozen=True, slots=True)
class PolicyLayer:
    """Parsed policy rules originating from one precedence layer."""

    source: PolicySource
    tier3_ignore: tuple[str, ...] = ()
    tier2_include: tuple[str, ...] = ()
    tier1_include: tuple[str, ...] = ()
    derived_include: tuple[str, ...] = ()
    tests_include: tuple[str, ...] = ()
    shared_paths: tuple[str, ...] = ()
    max_text_bytes: int | None = None
    sample_bytes: int | None = None
    replace_tier3_ignore: bool = False
    replace_tier2_include: bool = False
    replace_derived_include: bool = False
    replace_tests_include: bool = False
    replace_shared_paths: bool = False
    origin_label: str = ""

    def __post_init__(self) -> None:
        if self.max_text_bytes is not None and self.max_text_bytes < 0:
            raise ValueError(f"max_text_bytes must be >= 0: {self.max_text_bytes}")
        if self.sample_bytes is not None and self.sample_bytes <= 0:
            raise ValueError(f"sample_bytes must be > 0: {self.sample_bytes}")
        for pat in self.shared_paths:
            validate_shared_pattern(pat)


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Result of classifying a path (and optionally its content) into a Tier."""

    tier: Tier
    source: PolicySource
    reason: str
    needs_content_check: bool = False
    explicit_tier1: bool = False
    is_derived: bool = False
    derived_source: PolicySource | None = None
    explicit_not_derived: bool = False
    is_test_script: bool = False
    is_shared: bool = False


_WORKSPACE_ROOT_DECISION = PolicyDecision(
    tier=Tier.SOURCE,
    source=PolicySource.BUILTIN,
    reason="workspace_root",
)
_PF_TOML_DECISION = PolicyDecision(
    tier=Tier.SOURCE,
    source=PolicySource.BUILTIN,
    reason="pf_toml_config",
    needs_content_check=False,
)
_NON_REGULAR_METADATA_DECISION = PolicyDecision(
    tier=Tier.SOURCE,
    source=PolicySource.BUILTIN,
    reason="non_regular_metadata",
    needs_content_check=False,
)


def _extract_str_tuple(raw: object, *, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError(f"pf.toml field {field_name!r} must be a list of strings")
    return tuple(item.strip() for item in raw if item.strip())


def _extract_shared_patterns(raw: object, *, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError(f"pf.toml field {field_name!r} must be a list of strings")
    return tuple(validate_shared_pattern(item) for item in raw)


def _extract_optional_int(raw: object, *, field_name: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"pf.toml field {field_name!r} must be an integer")
    return raw


def _extract_bool(raw: object, *, field_name: str) -> bool:
    if raw is None:
        return False
    if not isinstance(raw, bool):
        raise ValueError(f"pf.toml field {field_name!r} must be a boolean")
    return raw


def parse_pf_toml(
    raw: str | bytes,
    *,
    source: PolicySource,
    origin_label: str = "",
) -> PolicyLayer:
    """Parse a `pf.toml` document into a `PolicyLayer`.

    Supported schema (all sections optional):
        [limits]
        max_text_bytes = 2097152
        sample_bytes = 8192

        [tier1]
        include = ["*.py", "Makefile"]

        [tier2]
        include = ["results/*.npz", "*.so"]
        replace = false

        [tier3]
        ignore = ["__pycache__/**", "*.swp"]
        replace = false

        [derived]
        include = ["output/report.sql", "output/summary.json"]
        replace = false

        [tests]
        include = ["tests/*.py", "probe/w3_*.py"]
        replace = false

        [shared]
        paths = ["data/erp.db", "output/audit.log"]
        replace = false

    Also accepts convenient aliases:
      - top-level `max_text_bytes`, `sample_bytes`, `tier1_include`, `tier2_include`, `tier3_ignore`,
        `derived_include`, `tests_include`, `shared_paths`
      - `[artifacts] include = [...]` (alias for `[tier2]`)
      - `[scratch] ignore = [...]` or `[ignore] patterns = [...]` (alias for `[tier3]`)
      - `[shared] include = [...]` (alias for `[shared] paths = [...]`)
    """
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    data = tomllib.loads(text)
    if not isinstance(data, dict):
        raise ValueError("pf.toml root must be a TOML table")

    limits = data.get("limits") or {}
    if not isinstance(limits, dict):
        raise ValueError("pf.toml [limits] must be a table")
    tier1_tbl = data.get("tier1") or {}
    if not isinstance(tier1_tbl, dict):
        raise ValueError("pf.toml [tier1] must be a table")
    tier2_tbl = data.get("tier2") or {}
    if not isinstance(tier2_tbl, dict):
        raise ValueError("pf.toml [tier2] must be a table")
    artifacts_tbl = data.get("artifacts") or {}
    if not isinstance(artifacts_tbl, dict):
        raise ValueError("pf.toml [artifacts] must be a table")
    tier3_tbl = data.get("tier3") or {}
    if not isinstance(tier3_tbl, dict):
        raise ValueError("pf.toml [tier3] must be a table")
    scratch_tbl = data.get("scratch") or {}
    if not isinstance(scratch_tbl, dict):
        raise ValueError("pf.toml [scratch] must be a table")
    ignore_tbl = data.get("ignore") or {}
    if not isinstance(ignore_tbl, dict):
        raise ValueError("pf.toml [ignore] must be a table")
    derived_tbl = data.get("derived") or {}
    if not isinstance(derived_tbl, dict):
        raise ValueError("pf.toml [derived] must be a table")
    tests_tbl = data.get("tests") or {}
    if not isinstance(tests_tbl, dict):
        raise ValueError("pf.toml [tests] must be a table")
    shared_tbl = data.get("shared") or {}
    if not isinstance(shared_tbl, dict):
        raise ValueError("pf.toml [shared] must be a table")

    max_text_bytes = _extract_optional_int(
        limits.get("max_text_bytes", data.get("max_text_bytes")),
        field_name="limits.max_text_bytes",
    )
    sample_bytes = _extract_optional_int(
        limits.get("sample_bytes", data.get("sample_bytes")),
        field_name="limits.sample_bytes",
    )

    tier1_include = (
        *_extract_str_tuple(data.get("tier1_include"), field_name="tier1_include"),
        *_extract_str_tuple(tier1_tbl.get("include"), field_name="tier1.include"),
    )
    tier2_include = (
        *_extract_str_tuple(data.get("tier2_include"), field_name="tier2_include"),
        *_extract_str_tuple(tier2_tbl.get("include"), field_name="tier2.include"),
        *_extract_str_tuple(artifacts_tbl.get("include"), field_name="artifacts.include"),
    )
    tier3_ignore = (
        *_extract_str_tuple(data.get("tier3_ignore"), field_name="tier3_ignore"),
        *_extract_str_tuple(tier3_tbl.get("ignore"), field_name="tier3.ignore"),
        *_extract_str_tuple(tier3_tbl.get("patterns"), field_name="tier3.patterns"),
        *_extract_str_tuple(scratch_tbl.get("ignore"), field_name="scratch.ignore"),
        *_extract_str_tuple(ignore_tbl.get("patterns"), field_name="ignore.patterns"),
    )
    derived_include = (
        *_extract_str_tuple(data.get("derived_include"), field_name="derived_include"),
        *_extract_str_tuple(derived_tbl.get("include"), field_name="derived.include"),
    )
    tests_include = (
        *_extract_str_tuple(data.get("tests_include"), field_name="tests_include"),
        *_extract_str_tuple(tests_tbl.get("include"), field_name="tests.include"),
    )
    shared_paths = (
        *_extract_shared_patterns(data.get("shared_paths"), field_name="shared_paths"),
        *_extract_shared_patterns(shared_tbl.get("paths"), field_name="shared.paths"),
        *_extract_shared_patterns(shared_tbl.get("include"), field_name="shared.include"),
    )

    replace_tier2 = _extract_bool(
        tier2_tbl.get("replace", artifacts_tbl.get("replace")),
        field_name="tier2.replace",
    )
    replace_tier3 = _extract_bool(
        tier3_tbl.get("replace", scratch_tbl.get("replace")),
        field_name="tier3.replace",
    )
    replace_derived = _extract_bool(
        derived_tbl.get("replace"),
        field_name="derived.replace",
    )
    replace_tests = _extract_bool(
        tests_tbl.get("replace"),
        field_name="tests.replace",
    )
    replace_shared = _extract_bool(
        shared_tbl.get("replace"),
        field_name="shared.replace",
    )

    return PolicyLayer(
        source=source,
        tier3_ignore=tier3_ignore,
        tier2_include=tier2_include,
        tier1_include=tier1_include,
        derived_include=derived_include,
        tests_include=tests_include,
        shared_paths=shared_paths,
        max_text_bytes=max_text_bytes,
        sample_bytes=sample_bytes,
        replace_tier3_ignore=replace_tier3,
        replace_tier2_include=replace_tier2,
        replace_derived_include=replace_derived,
        replace_tests_include=replace_tests,
        replace_shared_paths=replace_shared,
        origin_label=origin_label,
    )


def load_pf_toml_file(path: str | Path, *, source: PolicySource) -> PolicyLayer:
    """Load and parse a `pf.toml` file from the host filesystem."""
    file_path = Path(path)
    return parse_pf_toml(file_path.read_bytes(), source=source, origin_label=str(file_path))


def builtin_policy_layer() -> PolicyLayer:
    """Return the built-in default `PolicyLayer` (lowest precedence)."""
    return PolicyLayer(
        source=PolicySource.BUILTIN,
        tier3_ignore=BUILTIN_TIER3_IGNORE,
        tier2_include=BUILTIN_TIER2_INCLUDE,
        tier1_include=BUILTIN_TIER1_INCLUDE,
        derived_include=BUILTIN_DERIVED_INCLUDE,
        tests_include=BUILTIN_TESTS_INCLUDE,
        shared_paths=BUILTIN_SHARED_PATHS,
        max_text_bytes=DEFAULT_MAX_TEXT_BYTES,
        sample_bytes=DEFAULT_SAMPLE_BYTES,
        origin_label="builtin",
    )


def passes_text_safety_valve(
    data_or_stream: bytes | bytearray | memoryview | BinaryIO,
    *,
    size: int | None = None,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    sample_bytes: int = DEFAULT_SAMPLE_BYTES,
) -> bool:
    """Return True iff content is <= `max_text_bytes`, NUL-free, and valid UTF-8.

    Files failing this check are NOT discarded — they are automatically
    classified as Tier 2 Artifact (first-class binary/derived object in CAS).
    """
    if isinstance(data_or_stream, (bytes, bytearray, memoryview)):
        raw = bytes(data_or_stream)
        if len(raw) > max_text_bytes:
            return False
        if b"\x00" in raw[:sample_bytes] or b"\x00" in raw:
            return False
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True

    stream = data_or_stream
    orig_pos = stream.tell()
    try:
        if size is None:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
        if size > max_text_bytes:
            return False
        stream.seek(0)
        first = stream.read(sample_bytes)
        if b"\x00" in first:
            return False
        decoder = codecs.getincrementaldecoder("utf-8")()
        try:
            decoder.decode(first, final=False)
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                if b"\x00" in chunk:
                    return False
                decoder.decode(chunk, final=False)
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            return False
        return True
    finally:
        stream.seek(orig_pos)


def _compile_spec(patterns: tuple[str, ...]) -> pathspec.GitIgnoreSpec | None:
    if not patterns:
        return None
    return pathspec.GitIgnoreSpec.from_lines(patterns)


def _match_path_with_ancestors(
    spec: pathspec.GitIgnoreSpec | None,
    relpath: str,
    *,
    is_dir: bool,
) -> bool:
    if spec is None:
        return False
    parts = relpath.split("/")
    # Check ancestor directories first (if an ancestor dir is matched, descendants inherit it).
    for depth in range(1, len(parts)):
        anc = "/".join(parts[:depth]) + "/"
        res = spec.check_file(anc)
        if res.include is True:
            return True
    target = relpath + ("/" if is_dir else "")
    res = spec.check_file(target)
    return bool(res.include)


def _match_path_direct(
    spec: pathspec.GitIgnoreSpec | None,
    relpath: str,
    *,
    is_dir: bool,
) -> bool:
    if spec is None:
        return False
    target = relpath + ("/" if is_dir else "")
    res = spec.check_file(target)
    return bool(res.include)


def _match_path_with_ancestors_source(
    spec: pathspec.GitIgnoreSpec | None,
    pattern_sources: tuple[PolicySource, ...],
    relpath: str,
    *,
    is_dir: bool,
) -> PolicySource | None:
    if spec is None:
        return None
    parts = relpath.split("/")
    for depth in range(1, len(parts)):
        anc = "/".join(parts[:depth]) + "/"
        res = spec.check_file(anc)
        if res.include is True:
            if res.index is not None and 0 <= res.index < len(pattern_sources):
                return pattern_sources[res.index]
            return PolicySource.BUILTIN
    target = relpath + ("/" if is_dir else "")
    res = spec.check_file(target)
    if res.include is True:
        if res.index is not None and 0 <= res.index < len(pattern_sources):
            return pattern_sources[res.index]
        return PolicySource.BUILTIN
    return None


def _match_path_direct_source(
    spec: pathspec.GitIgnoreSpec | None,
    pattern_sources: tuple[PolicySource, ...],
    relpath: str,
    *,
    is_dir: bool,
) -> PolicySource | None:
    if spec is None:
        return None
    target = relpath + ("/" if is_dir else "")
    res = spec.check_file(target)
    if res.include is True:
        if res.index is not None and 0 <= res.index < len(pattern_sources):
            return pattern_sources[res.index]
        return PolicySource.BUILTIN
    return None


def _match_layered_rule(
    spec: pathspec.GitIgnoreSpec | None,
    relpath: str,
    *,
    is_dir: bool = False,
) -> tuple[bool | None, int]:
    """Resolve layered GitIgnoreSpec match outcome across ancestor directories and `relpath`.

    Returns `(True, index)` for a positive match, `(False, index)` for an explicit
    negation (`!pattern`), or `(None, -1)` when no pattern matched. Highest pattern
    index wins so later layers (`BUILTIN < HOST_TASK < REPO_PF_TOML`) and later rules
    cleanly override earlier directory or file rules.
    """
    if spec is None:
        return None, -1
    best_idx = -1
    best_include: bool | None = None
    parts = relpath.split("/")
    for depth in range(1, len(parts)):
        anc = "/".join(parts[:depth]) + "/"
        res = spec.check_file(anc)
        if res.include is not None and res.index is not None and res.index > best_idx:
            best_idx = res.index
            best_include = res.include
    target = relpath + ("/" if is_dir else "")
    res = spec.check_file(target)
    if res.include is not None and res.index is not None and res.index > best_idx:
        best_idx = res.index
        best_include = res.include
    return best_include, best_idx


def _match_shared_rule(
    spec: pathspec.GitIgnoreSpec | None,
    pattern_sources: tuple[PolicySource, ...],
    relpath: str,
    *,
    is_dir: bool,
) -> PolicySource | None:
    """Resolve `[shared]` match outcome across ancestor directories and `relpath`."""
    best_include, best_idx = _match_layered_rule(spec, relpath, is_dir=is_dir)
    if best_include is not True:
        return None
    if 0 <= best_idx < len(pattern_sources):
        return pattern_sources[best_idx]
    return PolicySource.BUILTIN


def _match_derived_rule(
    spec: pathspec.GitIgnoreSpec | None,
    pattern_sources: tuple[PolicySource, ...],
    relpath: str,
) -> tuple[bool | None, PolicySource | None]:
    """Resolve `[derived]` match outcome across ancestor directories and `relpath`.

    Returns `(True, source)` for a positive match, `(False, source)` for an explicit
    negation (`!pattern`), or `(None, None)` when no `[derived]` pattern matched.
    Highest pattern index wins so later layers (`BUILTIN < HOST_TASK < REPO_PF_TOML`)
    and later rules cleanly override earlier directory or file rules.
    """
    best_include, best_idx = _match_layered_rule(spec, relpath)
    if best_include is None:
        return None, None
    src = (
        pattern_sources[best_idx]
        if 0 <= best_idx < len(pattern_sources)
        else PolicySource.BUILTIN
    )
    return best_include, src


class PolicyEngine:
    """Effective 3-tier classifier merging BUILTIN < HOST_TASK < REPO_PF_TOML layers.

    Resolution order:
      1. Scalar settings (`max_text_bytes`, `sample_bytes`): highest layer wins.
      2. Pattern lists per tier: accumulated in precedence order
         (`BUILTIN` -> `HOST_TASK` -> `REPO_PF_TOML`), so later layers can add
         rules or negate earlier rules with `!pattern` (or set `replace = true`).
      3. Tier conflict resolution:
         `[shared] > Tier 3 ignore > Tier 2 include > Tier 1 default text`.
      4. Content safety valve for regular files provisionally in Tier 1:
         `> max_text_bytes` OR contains NUL OR invalid UTF-8 -> `Tier.ARTIFACT` (Tier 2).
    """

    def __init__(
        self,
        *,
        builtin: PolicyLayer | None = None,
        host_task: PolicyLayer | None = None,
        repo_pf_toml: PolicyLayer | None = None,
        trunk_shared_layer: PolicyLayer | None = None,
    ) -> None:
        self._builtin = builtin if builtin is not None else builtin_policy_layer()
        self._host_task = host_task
        self._repo_pf_toml = repo_pf_toml
        self._trunk_shared_layer = trunk_shared_layer

        self._max_text_bytes = DEFAULT_MAX_TEXT_BYTES
        self._sample_bytes = DEFAULT_SAMPLE_BYTES
        self._tier3_patterns: tuple[str, ...] = ()
        self._tier2_patterns: tuple[str, ...] = ()
        self._tier1_patterns: tuple[str, ...] = ()
        self._derived_patterns: tuple[str, ...] = ()
        self._tests_patterns: tuple[str, ...] = ()
        self._shared_patterns: tuple[str, ...] = ()
        self._shared_dir_prefixes: tuple[str, ...] = ()
        self._tier3_spec: pathspec.GitIgnoreSpec | None = None
        self._tier2_spec: pathspec.GitIgnoreSpec | None = None
        self._tier1_spec: pathspec.GitIgnoreSpec | None = None
        self._derived_spec: pathspec.GitIgnoreSpec | None = None
        self._tests_spec: pathspec.GitIgnoreSpec | None = None
        self._shared_spec: pathspec.GitIgnoreSpec | None = None
        self._tier3_pattern_sources: tuple[PolicySource, ...] = ()
        self._tier2_pattern_sources: tuple[PolicySource, ...] = ()
        self._tier1_pattern_sources: tuple[PolicySource, ...] = ()
        self._derived_pattern_sources: tuple[PolicySource, ...] = ()
        self._shared_pattern_sources: tuple[PolicySource, ...] = ()
        # Keep per-layer specs for attribution of which layer triggered a rule.
        self._layer_specs: list[
            tuple[
                PolicySource,
                pathspec.GitIgnoreSpec | None,
                pathspec.GitIgnoreSpec | None,
                pathspec.GitIgnoreSpec | None,
            ]
        ] = []
        self._classify_path_cached: Callable[[str, bool, bool], PolicyDecision]
        self._rebuild()

    def _active_layers(self) -> tuple[PolicyLayer, ...]:
        layers: list[PolicyLayer] = [self._builtin]
        if self._host_task is not None:
            layers.append(self._host_task)
        if self._repo_pf_toml is not None:
            layers.append(self._repo_pf_toml)
        return tuple(layers)

    def _active_shared_layers(self) -> tuple[PolicyLayer, ...]:
        layers: list[PolicyLayer] = [self._builtin]
        if self._host_task is not None:
            layers.append(self._host_task)
        shared_repo = self._trunk_shared_layer if self._trunk_shared_layer is not None else self._repo_pf_toml
        if shared_repo is not None:
            layers.append(shared_repo)
        return tuple(layers)

    def _rebuild(self) -> None:
        max_text = DEFAULT_MAX_TEXT_BYTES
        sample = DEFAULT_SAMPLE_BYTES
        t3: list[str] = []
        t2: list[str] = []
        t1: list[str] = []
        derived: list[str] = []
        tests: list[str] = []
        t3_compiled: list[pathspec.Pattern] = []
        t3_sources: list[PolicySource] = []
        t2_compiled: list[pathspec.Pattern] = []
        t2_sources: list[PolicySource] = []
        t1_compiled: list[pathspec.Pattern] = []
        t1_sources: list[PolicySource] = []
        derived_compiled: list[pathspec.Pattern] = []
        derived_sources: list[PolicySource] = []
        tests_compiled: list[pathspec.Pattern] = []
        layer_specs: list[
            tuple[
                PolicySource,
                pathspec.GitIgnoreSpec | None,
                pathspec.GitIgnoreSpec | None,
                pathspec.GitIgnoreSpec | None,
            ]
        ] = []

        for layer in self._active_layers():
            if layer.max_text_bytes is not None:
                max_text = layer.max_text_bytes
            if layer.sample_bytes is not None:
                sample = layer.sample_bytes
            if layer.replace_tier3_ignore:
                t3.clear()
                t3_compiled.clear()
                t3_sources.clear()
            if layer.replace_tier2_include:
                t2.clear()
                t2_compiled.clear()
                t2_sources.clear()
            if layer.replace_derived_include:
                derived.clear()
                derived_compiled.clear()
                derived_sources.clear()
            if layer.replace_tests_include:
                tests.clear()
                tests_compiled.clear()
            t3.extend(layer.tier3_ignore)
            t2.extend(layer.tier2_include)
            t1.extend(layer.tier1_include)
            derived.extend(layer.derived_include)
            tests.extend(layer.tests_include)
            layer_t3 = _compile_spec(layer.tier3_ignore)
            layer_t2 = _compile_spec(layer.tier2_include)
            layer_t1 = _compile_spec(layer.tier1_include)
            layer_derived = _compile_spec(layer.derived_include)
            layer_tests = _compile_spec(layer.tests_include)
            if layer_t3 is not None:
                t3_compiled.extend(layer_t3.patterns)
                t3_sources.extend([layer.source] * len(layer_t3.patterns))
            if layer_t2 is not None:
                t2_compiled.extend(layer_t2.patterns)
                t2_sources.extend([layer.source] * len(layer_t2.patterns))
            if layer_t1 is not None:
                t1_compiled.extend(layer_t1.patterns)
                t1_sources.extend([layer.source] * len(layer_t1.patterns))
            if layer_derived is not None:
                derived_compiled.extend(layer_derived.patterns)
                derived_sources.extend([layer.source] * len(layer_derived.patterns))
            if layer_tests is not None:
                tests_compiled.extend(layer_tests.patterns)
            layer_specs.append((layer.source, layer_t3, layer_t2, layer_t1))

        shared: list[str] = []
        shared_compiled: list[pathspec.Pattern] = []
        shared_sources: list[PolicySource] = []
        for layer in self._active_shared_layers():
            if layer.replace_shared_paths:
                shared.clear()
                shared_compiled.clear()
                shared_sources.clear()
            shared.extend(layer.shared_paths)
            layer_shared = _compile_spec(layer.shared_paths)
            if layer_shared is not None:
                shared_compiled.extend(layer_shared.patterns)
                shared_sources.extend([layer.source] * len(layer_shared.patterns))

        self._max_text_bytes = max_text
        self._sample_bytes = sample
        self._tier3_patterns = tuple(t3)
        self._tier2_patterns = tuple(t2)
        self._tier1_patterns = tuple(t1)
        self._derived_patterns = tuple(derived)
        self._tests_patterns = tuple(tests)
        self._shared_patterns = tuple(shared)
        self._tier3_spec = pathspec.GitIgnoreSpec(t3_compiled) if t3_compiled else None
        self._tier2_spec = pathspec.GitIgnoreSpec(t2_compiled) if t2_compiled else None
        self._tier1_spec = pathspec.GitIgnoreSpec(t1_compiled) if t1_compiled else None
        self._derived_spec = pathspec.GitIgnoreSpec(derived_compiled) if derived_compiled else None
        self._tests_spec = pathspec.GitIgnoreSpec(tests_compiled) if tests_compiled else None
        self._shared_spec = pathspec.GitIgnoreSpec(shared_compiled) if shared_compiled else None
        self._tier3_pattern_sources = tuple(t3_sources)
        self._tier2_pattern_sources = tuple(t2_sources)
        self._tier1_pattern_sources = tuple(t1_sources)
        self._derived_pattern_sources = tuple(derived_sources)
        self._shared_pattern_sources = tuple(shared_sources)
        self._layer_specs = layer_specs

        shared_dir_prefixes: list[str] = []
        seen_prefixes: set[str] = set()
        for pat in self._shared_patterns:
            if pat.startswith("!") or not pat.endswith("/"):
                continue
            if any(ch in pat for ch in _GLOB_METACHARS):
                continue
            try:
                norm = normalize_relpath(pat)
            except ValueError:
                continue
            if norm == REPO_POLICY_RELPATH or norm in seen_prefixes:
                continue
            if _match_shared_rule(self._shared_spec, self._shared_pattern_sources, norm, is_dir=True) is not None:
                seen_prefixes.add(norm)
                shared_dir_prefixes.append(norm)
        self._shared_dir_prefixes = tuple(shared_dir_prefixes)

        shared_spec = self._shared_spec
        shared_pattern_sources = self._shared_pattern_sources
        tier3_spec = self._tier3_spec
        tier3_pattern_sources = self._tier3_pattern_sources
        tier2_spec = self._tier2_spec
        tier2_pattern_sources = self._tier2_pattern_sources
        tier1_spec = self._tier1_spec
        tier1_pattern_sources = self._tier1_pattern_sources
        derived_spec = self._derived_spec
        derived_pattern_sources = self._derived_pattern_sources
        tests_spec = self._tests_spec

        @lru_cache(maxsize=CLASSIFY_PATH_CACHE_MAXSIZE)
        def _classify_cached(rel: str, is_dir: bool, is_reg: bool) -> PolicyDecision:
            # Repo-native `pf.toml` itself is hardcoded protected (never `[shared]` or Tier 3 scratch).
            if rel == REPO_POLICY_RELPATH:
                return _PF_TOML_DECISION if is_reg else _NON_REGULAR_METADATA_DECISION

            # Conflict rule #0: `[shared]` beats Tier 3 ignore, Tier 2 include, Tier 1, `[derived]`, and `[tests]`.
            shared_src = _match_shared_rule(shared_spec, shared_pattern_sources, rel, is_dir=is_dir)
            if shared_src is not None:
                return PolicyDecision(
                    tier=Tier.SCRATCH,
                    source=shared_src,
                    reason="shared_path",
                    needs_content_check=False,
                    explicit_tier1=False,
                    is_derived=False,
                    derived_source=None,
                    explicit_not_derived=True,
                    is_test_script=False,
                    is_shared=True,
                )

            # Conflict rule #1: Tier 3 ignore beats Tier 2 include, Tier 1, `[derived]`, and `[tests]`.
            t3_src = _match_path_with_ancestors_source(tier3_spec, tier3_pattern_sources, rel, is_dir=is_dir)
            if t3_src is not None:
                return PolicyDecision(
                    tier=Tier.SCRATCH,
                    source=t3_src,
                    reason="tier3_ignore",
                    needs_content_check=False,
                    explicit_not_derived=True,
                )

            # Directories and symlinks that are not Tier 3 stay Tier 1 tree metadata.
            if not is_reg:
                return _NON_REGULAR_METADATA_DECISION

            # Orthogonal `[derived]`: tracked for staleness regardless of Tier 1 vs Tier 2.
            derived_match, derived_src = _match_derived_rule(derived_spec, derived_pattern_sources, rel)
            is_derived = derived_match is True
            eff_derived_src = derived_src if is_derived else None
            explicit_not_derived = derived_match is False

            # Orthogonal `[tests]`: explicit custom test scripts tracked by standalone script parser.
            tests_match, _ = _match_layered_rule(tests_spec, rel)
            is_test_script = tests_match is True

            # Conflict rule #2: Tier 2 include beats Tier 1 default/include.
            t2_src = _match_path_direct_source(tier2_spec, tier2_pattern_sources, rel, is_dir=False)
            if t2_src is not None:
                return PolicyDecision(
                    tier=Tier.ARTIFACT,
                    source=t2_src,
                    reason="tier2_include",
                    needs_content_check=False,
                    explicit_tier1=False,
                    is_derived=is_derived,
                    derived_source=eff_derived_src,
                    explicit_not_derived=explicit_not_derived,
                    is_test_script=is_test_script,
                )

            # Explicit `[tier1] include`: pins path as explicit Tier 1 while still requiring
            # the content safety valve (`needs_content_check=True`).
            t1_src = _match_path_direct_source(tier1_spec, tier1_pattern_sources, rel, is_dir=False)
            if t1_src is not None:
                return PolicyDecision(
                    tier=Tier.SOURCE,
                    source=t1_src,
                    reason="tier1_include",
                    needs_content_check=True,
                    explicit_tier1=True,
                    is_derived=is_derived,
                    derived_source=eff_derived_src,
                    explicit_not_derived=explicit_not_derived,
                    is_test_script=is_test_script,
                )

            # Otherwise provisionally Tier 1, pending content safety valve.
            return PolicyDecision(
                tier=Tier.SOURCE,
                source=PolicySource.BUILTIN,
                reason="default_text_candidate",
                needs_content_check=True,
                explicit_tier1=False,
                is_derived=is_derived,
                derived_source=eff_derived_src,
                explicit_not_derived=explicit_not_derived,
                is_test_script=is_test_script,
            )

        self._classify_path_cached = _classify_cached

    @property
    def max_text_bytes(self) -> int:
        return self._max_text_bytes

    @property
    def sample_bytes(self) -> int:
        return self._sample_bytes

    @property
    def host_task_layer(self) -> PolicyLayer | None:
        return self._host_task

    @property
    def repo_layer(self) -> PolicyLayer | None:
        return self._repo_pf_toml

    @property
    def derived_patterns(self) -> tuple[str, ...]:
        return self._derived_patterns

    @property
    def tests_patterns(self) -> tuple[str, ...]:
        return self._tests_patterns

    @property
    def shared_patterns(self) -> tuple[str, ...]:
        return self._shared_patterns

    @property
    def shared_dir_prefixes(self) -> tuple[str, ...]:
        return self._shared_dir_prefixes

    @classmethod
    def from_sources(
        cls,
        *,
        host_task_path: str | Path | None = None,
        host_task_toml: str | bytes | None = None,
        repo_toml_bytes: str | bytes | None = None,
        repo_root: str | Path | None = None,
    ) -> PolicyEngine:
        """Build a PolicyEngine from optional host-injected and repo-native `pf.toml` sources."""
        if host_task_path is not None and host_task_toml is not None:
            raise ValueError("specify at most one of host_task_path and host_task_toml")
        host_layer: PolicyLayer | None = None
        if host_task_path is not None:
            host_layer = load_pf_toml_file(host_task_path, source=PolicySource.HOST_TASK)
        elif host_task_toml is not None:
            host_layer = parse_pf_toml(host_task_toml, source=PolicySource.HOST_TASK, origin_label="host_task")

        repo_layer: PolicyLayer | None = None
        if repo_toml_bytes is not None:
            repo_layer = parse_pf_toml(repo_toml_bytes, source=PolicySource.REPO_PF_TOML, origin_label="pf.toml")
        elif repo_root is not None:
            candidate = Path(repo_root) / REPO_POLICY_RELPATH
            if candidate.is_file() and not candidate.is_symlink():
                repo_layer = load_pf_toml_file(candidate, source=PolicySource.REPO_PF_TOML)

        return cls(host_task=host_layer, repo_pf_toml=repo_layer)

    def with_repo_toml(
        self,
        raw: str | bytes | None,
        trunk_shared_layer: PolicyLayer | None = None,
    ) -> PolicyEngine:
        """Return a new PolicyEngine keeping BUILTIN and HOST_TASK layers with updated repo `pf.toml`.

        When `trunk_shared_layer` is supplied, the `[shared]` section is locked to
        `BUILTIN < HOST_TASK < trunk_shared_layer` while `raw` evaluates Tier 1/2/3,
        `[derived]`, `[tests]`, and `[limits]`.
        """
        repo_layer = (
            parse_pf_toml(raw, source=PolicySource.REPO_PF_TOML, origin_label="pf.toml")
            if raw is not None
            else None
        )
        return PolicyEngine(
            builtin=self._builtin,
            host_task=self._host_task,
            repo_pf_toml=repo_layer,
            trunk_shared_layer=trunk_shared_layer,
        )

    def _attribute_source(self, relpath: str, *, tier: Tier, is_dir: bool) -> PolicySource:
        for source, t3_spec, t2_spec, t1_spec in reversed(self._layer_specs):
            if tier == Tier.SCRATCH and _match_path_with_ancestors(t3_spec, relpath, is_dir=is_dir):
                return source
            if tier == Tier.ARTIFACT and _match_path_direct(t2_spec, relpath, is_dir=is_dir):
                return source
            if tier == Tier.SOURCE and _match_path_direct(t1_spec, relpath, is_dir=is_dir):
                return source
        return PolicySource.BUILTIN

    def classify_cache_info(self) -> _CacheInfo:
        """Return cache statistics for this PolicyEngine's bounded `classify_path` cache."""
        return self._classify_path_cached.cache_info()  # type: ignore[attr-defined]

    def classify_path(self, path: str, *, mode: int = stat.S_IFREG | 0o644) -> PolicyDecision:
        """Classify a workspace path before inspecting file content.

        Accepts either relative paths (`"results/walk.npz"`) or leading-slash
        paths (`"/results/walk.npz"`). Workspace root (`""` / `"/"`) is always Tier 1.
        """
        if path in ("", "/"):
            return _WORKSPACE_ROOT_DECISION

        rel = normalize_relpath(path)
        is_dir = stat.S_ISDIR(mode)
        is_reg = stat.S_ISREG(mode)
        return self._classify_path_cached(rel, is_dir, is_reg)

    def classify_content(
        self,
        path: str,
        data_or_stream: bytes | bytearray | memoryview | BinaryIO,
        *,
        mode: int = stat.S_IFREG | 0o644,
        size: int | None = None,
    ) -> PolicyDecision:
        """Classify a path together with its byte payload or binary stream."""
        decision = self.classify_path(path, mode=mode)
        if not decision.needs_content_check:
            return decision
        if passes_text_safety_valve(
            data_or_stream,
            size=size,
            max_text_bytes=self._max_text_bytes,
            sample_bytes=self._sample_bytes,
        ):
            return PolicyDecision(
                tier=Tier.SOURCE,
                source=decision.source,
                reason="tier1_include" if decision.explicit_tier1 else "utf8_text",
                needs_content_check=False,
                explicit_tier1=decision.explicit_tier1,
                is_derived=decision.is_derived,
                derived_source=decision.derived_source,
                explicit_not_derived=decision.explicit_not_derived,
                is_test_script=decision.is_test_script,
            )
        return PolicyDecision(
            tier=Tier.ARTIFACT,
            source=PolicySource.BUILTIN,
            reason="content_safety_valve_demotion",
            needs_content_check=False,
            explicit_tier1=False,
            is_derived=decision.is_derived,
            derived_source=decision.derived_source,
            explicit_not_derived=decision.explicit_not_derived,
            is_test_script=decision.is_test_script,
        )

    def classify_file(
        self,
        path: str,
        host_file: str | Path,
        *,
        mode: int = stat.S_IFREG | 0o644,
    ) -> PolicyDecision:
        """Classify a workspace path backed by a host regular file on disk."""
        decision = self.classify_path(path, mode=mode)
        if not decision.needs_content_check:
            return decision
        file_path = Path(host_file)
        file_size = file_path.stat().st_size
        if file_size > self._max_text_bytes:
            return PolicyDecision(
                tier=Tier.ARTIFACT,
                source=PolicySource.BUILTIN,
                reason="exceeds_max_text_bytes",
                needs_content_check=False,
                explicit_tier1=False,
                is_derived=decision.is_derived,
                derived_source=decision.derived_source,
                explicit_not_derived=decision.explicit_not_derived,
                is_test_script=decision.is_test_script,
            )
        with file_path.open("rb") as fh:
            return self.classify_content(path, fh, mode=mode, size=file_size)

    @staticmethod
    def _effective_mode(mode: int, is_dir: bool | None) -> int:
        if is_dir is None:
            return mode
        return (stat.S_IFDIR | 0o755) if is_dir else (stat.S_IFREG | 0o644)

    def is_shared(
        self,
        path: str,
        mode: int = stat.S_IFREG | 0o644,
        *,
        is_dir: bool | None = None,
    ) -> bool:
        """Convenience predicate returning True iff `path` matches an active `[shared]` rule."""
        if path in ("", "/"):
            return False
        return self.classify_path(path, mode=self._effective_mode(mode, is_dir)).is_shared

    def is_scratch(
        self,
        path: str,
        mode: int = stat.S_IFREG | 0o644,
        *,
        is_dir: bool | None = None,
    ) -> bool:
        """Convenience predicate returning True iff `path` is classified as Tier 3 Scratch (not `[shared]`)."""
        if path in ("", "/"):
            return False
        dec = self.classify_path(path, mode=self._effective_mode(mode, is_dir))
        return dec.tier == Tier.SCRATCH and not dec.is_shared

    def is_untracked(
        self,
        path: str,
        mode: int = stat.S_IFREG | 0o644,
        *,
        is_dir: bool | None = None,
    ) -> bool:
        """Convenience predicate returning True iff `path` is untracked (`is_shared` or `is_scratch`)."""
        return self.is_shared(path, mode=mode, is_dir=is_dir) or self.is_scratch(path, mode=mode, is_dir=is_dir)

    def is_explicit_derived(self, path: str, mode: int = stat.S_IFREG | 0o644) -> bool:
        """Return True iff `path` matches a positive `[derived]` rule from HOST_TASK or REPO_PF_TOML."""
        dec = self.classify_path(path, mode=mode)
        return dec.is_derived and dec.derived_source in (PolicySource.HOST_TASK, PolicySource.REPO_PF_TOML)

    def is_explicit_not_derived(self, path: str, mode: int = stat.S_IFREG | 0o644) -> bool:
        """Return True iff `path` is explicitly negated via `[derived]` `!pattern` or Tier 3 ignore."""
        return self.classify_path(path, mode=mode).explicit_not_derived

    def is_builtin_derived(self, path: str, mode: int = stat.S_IFREG | 0o644) -> bool:
        """Return True iff `path` matches `BUILTIN_DERIVED_INCLUDE` (not overridden by replace, `!pattern`, or Tier 3)."""
        dec = self.classify_path(path, mode=mode)
        return dec.is_derived and dec.derived_source == PolicySource.BUILTIN

    def is_derived(self, path: str, mode: int = stat.S_IFREG | 0o644) -> bool:
        """Return True iff `path` is classified as derived (`is_explicit_derived or is_builtin_derived`)."""
        return self.classify_path(path, mode=mode).is_derived

    def is_test_script(self, path: str, mode: int = stat.S_IFREG | 0o644) -> bool:
        """Return True iff `path` matches an active `[tests]` rule (not Tier 3 ignored or non-regular)."""
        return self.classify_path(path, mode=mode).is_test_script
