"""Deterministic, zero-leak `host_task` policy auto-generator for ProvenanceFS v2.

Generates and freezes `run_dir/effective_policy.toml` before a PF run starts using ONLY:
1. Public Harbor `task.toml` `artifacts` and `WORKDIR` (equally visible to both arms).
2. `seed_dir` path existence (extracted from the agent image).
3. Optional operator-supplied `--policy` file (merged after auto-derived patterns so
   operator `!negation` or `replace = true` rules remain authoritative).

Zero access to verifier tests, oracle solutions, or instruction text.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from pf_core.contracts import PolicySource, normalize_relpath
from pf_core.policy import PolicyLayer, load_pf_toml_file
from pf_plugins.harbor.spec import HarborTaskSpec

EFFECTIVE_POLICY_FILENAME = "effective_policy.toml"

STANDARD_DEPENDENCY_MANIFESTS: frozenset[str] = frozenset(
    {
        "requirements.txt",
        "apt-packages.txt",
    }
)


def _toml_str(value: str) -> str:
    """Render a TOML basic string safely (valid JSON double-quoted string is valid TOML)."""
    return json.dumps(value, ensure_ascii=False)


def _toml_str_list(items: Sequence[str]) -> str:
    """Render a deterministic TOML string array (single-line when empty, multi-line otherwise)."""
    if not items:
        return "[]"
    lines = ["["]
    for item in items:
        lines.append(f"  {_toml_str(item)},")
    lines.append("]")
    return "\n".join(lines)


def generate_auto_derived_patterns(spec: HarborTaskSpec, seed_dir: Path | str) -> tuple[str, ...]:
    """Derive deterministic `[derived] include` patterns from `task.toml` `artifacts` + `seed_dir`.

    Includes any non-directory declared artifact strictly inside `spec.workdir` that:
    - does NOT already exist in `seed_dir` (file, directory, or symlink), and
    - is NOT a standard dependency manifest (`requirements.txt` / `apt-packages.txt`).
    """
    seed_root = Path(seed_dir).resolve()
    workdir = PurePosixPath(spec.workdir)
    derived: set[str] = set()

    for art in spec.artifacts:
        if art.trailing_slash or art.exclude:
            continue
        src = PurePosixPath(art.source)
        if src == workdir or not src.is_relative_to(workdir):
            continue
        rel_raw = src.relative_to(workdir).as_posix()
        try:
            rel = normalize_relpath(rel_raw)
        except ValueError:
            continue

        # Exclude standard dependency manifests that are human/environment inputs, not derived outputs.
        if PurePosixPath(rel).name.lower() in STANDARD_DEPENDENCY_MANIFESTS:
            continue

        # Exclude any path already present in `seed_dir` (existing source/config/dir/symlink).
        seed_candidate = seed_root / rel
        if os.path.lexists(seed_candidate):
            continue

        derived.add(rel)

    return tuple(sorted(derived))


def build_effective_policy_layer(
    spec: HarborTaskSpec,
    seed_dir: Path | str,
    *,
    user_policy_path: Path | str | None = None,
    strip_shared: bool = False,
) -> tuple[PolicyLayer, tuple[str, ...]]:
    """Build the merged `HOST_TASK` `PolicyLayer` and return `(layer, auto_derived_patterns)`."""
    auto_derived = generate_auto_derived_patterns(spec, seed_dir)

    if user_policy_path is None:
        return (
            PolicyLayer(
                source=PolicySource.HOST_TASK,
                derived_include=auto_derived,
                origin_label=EFFECTIVE_POLICY_FILENAME,
            ),
            auto_derived,
        )

    user_layer = load_pf_toml_file(user_policy_path, source=PolicySource.HOST_TASK)
    if user_layer.replace_derived_include:
        merged_derived = user_layer.derived_include
    else:
        seen: set[str] = set()
        merged_list: list[str] = []
        for pat in (*auto_derived, *user_layer.derived_include):
            if pat not in seen:
                seen.add(pat)
                merged_list.append(pat)
        merged_derived = tuple(merged_list)

    return (
        PolicyLayer(
            source=PolicySource.HOST_TASK,
            tier3_ignore=user_layer.tier3_ignore,
            tier2_include=user_layer.tier2_include,
            tier1_include=user_layer.tier1_include,
            derived_include=merged_derived,
            tests_include=user_layer.tests_include,
            shared_paths=() if strip_shared else user_layer.shared_paths,
            max_text_bytes=user_layer.max_text_bytes,
            sample_bytes=user_layer.sample_bytes,
            replace_tier3_ignore=user_layer.replace_tier3_ignore,
            replace_tier2_include=user_layer.replace_tier2_include,
            replace_derived_include=user_layer.replace_derived_include,
            replace_tests_include=user_layer.replace_tests_include,
            replace_shared_paths=False if strip_shared else user_layer.replace_shared_paths,
            origin_label=EFFECTIVE_POLICY_FILENAME,
        ),
        auto_derived,
    )


def render_effective_policy_toml(
    layer: PolicyLayer,
    *,
    task_slug: str,
    workdir: str,
    user_policy_path: Path | str | None = None,
) -> str:
    """Serialize a frozen `HOST_TASK` `PolicyLayer` into deterministic `effective_policy.toml`."""
    blocks: list[str] = []
    header = [
        "# Frozen host_task policy for ProvenanceFS v2 (auto-generated, zero-leak)",
        f"# task: {task_slug}",
        f"# workdir: {workdir}",
        "# source: Harbor task.toml public artifacts + seed_dir existence",
    ]
    if user_policy_path is not None:
        header.append(f"# merged_user_policy: {Path(user_policy_path).resolve()}")
    blocks.append("\n".join(header))

    if layer.max_text_bytes is not None or layer.sample_bytes is not None:
        lines = ["[limits]"]
        if layer.max_text_bytes is not None:
            lines.append(f"max_text_bytes = {layer.max_text_bytes}")
        if layer.sample_bytes is not None:
            lines.append(f"sample_bytes = {layer.sample_bytes}")
        blocks.append("\n".join(lines))

    if layer.tier1_include:
        lines = [
            "[tier1]",
            f"include = {_toml_str_list(layer.tier1_include)}",
        ]
        blocks.append("\n".join(lines))

    if layer.tier2_include or layer.replace_tier2_include:
        lines = ["[tier2]"]
        if layer.replace_tier2_include:
            lines.append("replace = true")
        lines.append(f"include = {_toml_str_list(layer.tier2_include)}")
        blocks.append("\n".join(lines))

    if layer.tier3_ignore or layer.replace_tier3_ignore:
        lines = ["[tier3]"]
        if layer.replace_tier3_ignore:
            lines.append("replace = true")
        lines.append(f"ignore = {_toml_str_list(layer.tier3_ignore)}")
        blocks.append("\n".join(lines))

    derived_lines = ["[derived]"]
    if layer.replace_derived_include:
        derived_lines.append("replace = true")
    derived_lines.append(f"include = {_toml_str_list(layer.derived_include)}")
    blocks.append("\n".join(derived_lines))

    if layer.tests_include or layer.replace_tests_include:
        tests_lines = ["[tests]"]
        if layer.replace_tests_include:
            tests_lines.append("replace = true")
        tests_lines.append(f"include = {_toml_str_list(layer.tests_include)}")
        blocks.append("\n".join(tests_lines))

    if layer.shared_paths or layer.replace_shared_paths:
        shared_lines = ["[shared]"]
        if layer.replace_shared_paths:
            shared_lines.append("replace = true")
        shared_lines.append(f"paths = {_toml_str_list(layer.shared_paths)}")
        blocks.append("\n".join(shared_lines))

    return "\n\n".join(blocks) + "\n"


def write_effective_policy(
    dest_path: Path | str,
    *,
    spec: HarborTaskSpec,
    seed_dir: Path | str,
    user_policy_path: Path | str | None = None,
    strip_shared: bool = False,
) -> Path:
    """Generate, validate, and atomically write `effective_policy.toml` to `dest_path`."""
    target = Path(dest_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    layer, _ = build_effective_policy_layer(
        spec,
        seed_dir,
        user_policy_path=user_policy_path,
        strip_shared=strip_shared,
    )
    rendered = render_effective_policy_toml(
        layer,
        task_slug=spec.slug,
        workdir=spec.workdir,
        user_policy_path=user_policy_path,
    )
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.tmp"
    try:
        tmp_path.write_text(rendered, encoding="utf-8")
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    # Validate round-trip parseability before returning.
    load_pf_toml_file(target, source=PolicySource.HOST_TASK)
    return target
