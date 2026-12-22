"""Unified CLI entrypoint for ProvenanceFS v2 Track A, single-agent, and Track B fork runs.

Supports:
- Track A multi-worker symmetric runs (Git `worktree` vs PF v2):
    `python -m pf_runner.cli --task biped-contact-dynamics --arm pf --workers 3 --model deepseek-v4.1-flash`
- Pure single-agent symmetric runs (Git `worktree` vs PF v2, zero coordination board):
    `python -m pf_runner.cli --mode single --task biped-contact-dynamics --arm pf --model gpt-6.2-sol`
- Non-blocking Operator Sovereignty unified `--resume` across all 4 modes:
    `python -m pf_runner.cli --resume <run_dir> --wall-timeout-sec 7200`
- Track B silent-prefix checkpoint & symmetric fork resume:
    `python -m pf_runner.cli --mode silent-prefix --task <dir> --fork-at-tokens 50000 --checkpoint-dir <dir>`
    `python -m pf_runner.cli --resume-fork <checkpoint_dir> --arm pf --run-dir <dir>`
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pf_plugins.harbor.spec import DEFAULT_NETWORK_POLICY, VALID_NETWORK_POLICIES
from pf_runner.board import detect_board_protocol
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    DEFAULT_COMPACT_TAIL_TOKENS,
    DEFAULT_MAX_ALL_WAITING_NUDGES,
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_WALL_TIMEOUT_SEC,
    RUN_STATE_FILENAME,
    Arm,
    BoardProtocol,
    DuplicateRunnerError,
    RunKind,
    RunMode,
    RunStatus,
    chain_cost,
    chain_progress,
    load_run_config,
)
from pf_runner.fork_protocol import (
    FORK_MANIFEST_FILENAME,
    resume_fork,
    run_fork_arm,
    run_silent_prefix,
)
from pf_runner.host_loop import DEFAULT_HOST_NATIVE_BIN_DIR
from pf_runner.host_provider import (
    DEFAULT_MAX_REQUEST_SECONDS,
    DEFAULT_RESPONSES_REASONING_SUMMARY,
    VALID_REASONING_EFFORTS,
    VALID_REASONING_SUMMARIES,
    Provider,
)
from pf_runner.orchestrator import (
    DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC,
    DEFAULT_TASKS_ROOT,
    RepoMetadata,
    RunConfig,
    collect_repo_metadata,
    default_run_id,
    load_saved_run_metadata,
    resolve_task_dir,
    run_multi_worker,
)
from pf_runner.single_agent import run_single_agent

logger = logging.getLogger(__name__)

_UNSET: Any = object()
_CLI_REASONING_SUMMARY_CHOICES = (*VALID_REASONING_SUMMARIES, "none")
_VALID_RUN_MODES = frozenset(str(m) for m in RunMode)


class _ExplicitModeAction(argparse.Action):
    """Store `--mode` while recording that the operator explicitly supplied it on argv."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        namespace._mode_explicit = True


@dataclass(frozen=True, slots=True)
class _ResolvedCommonArgs:
    """Reconstructed provider and runtime flags shared across fresh and `--resume` paths."""

    provider: Provider
    model_name: str | None
    network_policy: str
    allow_internet: bool | None
    verifier_allow_internet: bool | None
    host_user_fallback: bool | None
    policy_path: Path | None
    wall_timeout_sec: int | None
    max_total_tokens: int | None
    compact_threshold_tokens: int | None
    compact_tail_tokens: int


def _parse_optional_positive_int(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return int(raw)
    return None


def _parse_optional_nonneg_int(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return int(raw)
    return None


def _parse_optional_positive_float(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    return None


def _parse_optional_str(raw: Any) -> str | None:
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned:
            return cleaned
    return None


def _load_json_dict_best_effort(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Failed to parse %s (%s); continuing under operator sovereignty.", path, exc)
        return {}
    if not isinstance(parsed, dict):
        logger.warning(
            "Expected JSON object in %s, got %s; continuing under operator sovereignty.",
            path,
            type(parsed).__name__,
        )
        return {}
    return parsed


def _load_resume_metadata(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Read `run_config.json`, `run_state.json`, and optional `manifest.json` without ever blocking."""
    cfg_via_contract = load_run_config(run_dir)
    meta_cfg, saved_state = load_saved_run_metadata(run_dir)
    saved_cfg = cfg_via_contract if cfg_via_contract is not None else meta_cfg

    state_path = run_dir / RUN_STATE_FILENAME
    if state_path.is_file() and not saved_state:
        logger.warning(
            "Saved %s could not be parsed cleanly; continuing under operator sovereignty.",
            state_path,
        )

    saved_manifest = _load_json_dict_best_effort(run_dir / FORK_MANIFEST_FILENAME)
    if not saved_manifest:
        raw_ckpt = _parse_optional_str(saved_cfg.get("checkpoint_dir"))
        if raw_ckpt:
            ckpt_manifest = Path(raw_ckpt).expanduser() / FORK_MANIFEST_FILENAME
            saved_manifest = _load_json_dict_best_effort(ckpt_manifest)

    return saved_cfg, saved_state, saved_manifest


def _determine_resume_mode(
    args: argparse.Namespace,
    saved_cfg: dict[str, Any],
    saved_state: dict[str, Any],
    run_dir: Path,
) -> RunMode:
    """Resolve the execution mode for `--resume <run_dir>` with legacy `track-a` fallback."""
    raw_saved_mode = _parse_optional_str(saved_cfg.get("mode")) or _parse_optional_str(saved_state.get("mode"))
    saved_mode: RunMode | None = None
    if raw_saved_mode is not None:
        lowered = raw_saved_mode.lower()
        if lowered in _VALID_RUN_MODES:
            saved_mode = RunMode(lowered)
        else:
            logger.warning(
                "Unrecognized saved mode %r in %s; falling back to %s under operator sovereignty.",
                raw_saved_mode,
                run_dir,
                RunMode.TRACK_A,
            )

    if getattr(args, "_mode_explicit", False):
        explicit_mode = RunMode(args.mode)
        if saved_mode is not None and explicit_mode != saved_mode:
            logger.warning(
                "--resume mode override: saved mode=%s differs from explicit --mode=%s; "
                "continuing with %s under operator sovereignty.",
                saved_mode,
                explicit_mode,
                explicit_mode,
            )
        return explicit_mode

    if saved_mode is not None:
        return saved_mode
    detected_proto, proto_src = detect_board_protocol(
        run_dir / BOARD_DB_FILENAME,
        run_config=saved_cfg,
        run_state=saved_state,
        default_protocol=BoardProtocol.CLAIM_BOARD,
    )
    if detected_proto == BoardProtocol.FREE_COLLAB and proto_src != "default":
        return RunMode.FREE_COLLAB
    return RunMode.TRACK_A


def _log_resume_drift_warnings(
    *,
    args: argparse.Namespace,
    repo_meta: RepoMetadata,
    saved_cfg: dict[str, Any],
    saved_state: dict[str, Any],
) -> None:
    """Emit warn-only diagnostics for git/config drift on `--resume` (never raises or blocks)."""
    saved_commit = _parse_optional_str(saved_cfg.get("git_commit_short")) or _parse_optional_str(
        saved_state.get("git_commit_short")
    )
    if saved_commit and repo_meta.git_commit_short and saved_commit != repo_meta.git_commit_short:
        logger.warning(
            "--resume git commit drift: saved=%s current=%s; continuing under operator sovereignty.",
            saved_commit,
            repo_meta.git_commit_short,
        )

    saved_repo_root = _parse_optional_str(saved_cfg.get("repo_root"))
    if saved_repo_root and repo_meta.repo_root and saved_repo_root != repo_meta.repo_root:
        logger.warning(
            "--resume repo_root drift: saved=%s current=%s; continuing under operator sovereignty.",
            saved_repo_root,
            repo_meta.repo_root,
        )

    saved_model = _parse_optional_str(saved_state.get("model")) or _parse_optional_str(saved_cfg.get("model"))
    if args.model is not None and saved_model and args.model.strip() != saved_model:
        logger.warning(
            "--resume config override: model saved=%s override=%s; continuing under operator sovereignty.",
            saved_model,
            args.model.strip(),
        )

    saved_arm = _parse_optional_str(saved_state.get("arm")) or _parse_optional_str(saved_cfg.get("arm"))
    if args.arm is not None and saved_arm and args.arm != saved_arm:
        logger.warning(
            "--resume config override: arm saved=%s override=%s; continuing under operator sovereignty.",
            saved_arm,
            args.arm,
        )

    saved_wall = _parse_optional_positive_int(saved_cfg.get("wall_timeout_sec")) or _parse_optional_positive_int(
        saved_state.get("wall_timeout_sec")
    )
    if args.wall_timeout_sec is not None and saved_wall is not None and args.wall_timeout_sec != saved_wall:
        logger.warning(
            "--resume config override: wall_timeout_sec saved=%s override=%s; continuing under operator sovereignty.",
            saved_wall,
            args.wall_timeout_sec,
        )

    saved_tokens = _parse_optional_nonneg_int(saved_cfg.get("max_total_tokens"))
    if saved_tokens is None:
        saved_tokens = _parse_optional_nonneg_int(saved_state.get("max_total_tokens"))
    if args.max_total_tokens is not None and saved_tokens is not None and args.max_total_tokens != saved_tokens:
        logger.warning(
            "--resume config override: max_total_tokens saved=%s override=%s; continuing under operator sovereignty.",
            saved_tokens,
            args.max_total_tokens,
        )

    saved_threshold = _parse_optional_positive_int(saved_cfg.get("compact_threshold_tokens"))
    if (
        args.compact_threshold_tokens is not None
        and saved_threshold is not None
        and args.compact_threshold_tokens != saved_threshold
    ):
        logger.warning(
            "--resume config override: compact_threshold_tokens saved=%s override=%s; "
            "continuing under operator sovereignty.",
            saved_threshold,
            args.compact_threshold_tokens,
        )

    saved_tail = _parse_optional_nonneg_int(saved_cfg.get("compact_tail_tokens"))
    if args.compact_tail_tokens is not None and saved_tail is not None and args.compact_tail_tokens != saved_tail:
        logger.warning(
            "--resume config override: compact_tail_tokens saved=%s override=%s; "
            "continuing under operator sovereignty.",
            saved_tail,
            args.compact_tail_tokens,
        )

    saved_effort = _parse_optional_str(saved_cfg.get("reasoning_effort"))
    if args.reasoning_effort is not None and saved_effort and args.reasoning_effort != saved_effort:
        logger.warning(
            "--resume config override: reasoning_effort saved=%s override=%s; continuing under operator sovereignty.",
            saved_effort,
            args.reasoning_effort,
        )

    saved_fork_turns = _parse_optional_positive_int(saved_cfg.get("fork_at_turns"))
    if args.fork_at_turns is not None and saved_fork_turns is not None and args.fork_at_turns != saved_fork_turns:
        logger.warning(
            "--resume config override: fork_at_turns saved=%s override=%s; continuing under operator sovereignty.",
            saved_fork_turns,
            args.fork_at_turns,
        )

    saved_fork_tokens = _parse_optional_positive_int(saved_cfg.get("fork_at_tokens"))
    if args.fork_at_tokens is not None and saved_fork_tokens is not None and args.fork_at_tokens != saved_fork_tokens:
        logger.warning(
            "--resume config override: fork_at_tokens saved=%s override=%s; continuing under operator sovereignty.",
            saved_fork_tokens,
            args.fork_at_tokens,
        )

    saved_workers = _parse_optional_positive_int(saved_state.get("workers_count")) or _parse_optional_positive_int(
        saved_cfg.get("workers_count")
    )
    if args.workers is not None and saved_workers is not None and args.workers != saved_workers:
        logger.warning(
            "--resume config override: workers saved=%s override=%s; continuing under operator sovereignty.",
            saved_workers,
            args.workers,
        )

    saved_ckpt = _parse_optional_str(saved_cfg.get("checkpoint_dir"))
    override_ckpt = args.resume_fork or args.checkpoint_dir
    if (
        override_ckpt is not None
        and saved_ckpt
        and str(Path(override_ckpt).expanduser().resolve()) != str(Path(saved_ckpt).expanduser().resolve())
    ):
        logger.warning(
            "--resume config override: checkpoint_dir saved=%s override=%s; continuing under operator sovereignty.",
            saved_ckpt,
            override_ckpt,
        )

    saved_policy = _parse_optional_str(saved_cfg.get("network_policy"))
    if args.network_policy is not None:
        baseline_policy = saved_policy.lower() if saved_policy is not None else ("none" if "allow_internet" in saved_cfg else None)
        if baseline_policy is not None and args.network_policy != baseline_policy:
            logger.warning(
                "--resume config override: network_policy saved=%s override=%s; continuing under operator sovereignty.",
                baseline_policy,
                args.network_policy,
            )

    if args.allow_internet is not None:
        raw_saved_allow = saved_cfg.get("agent_allow_internet")
        if not isinstance(raw_saved_allow, bool):
            raw_saved_allow = saved_cfg.get("allow_internet")
        if isinstance(raw_saved_allow, bool) and bool(args.allow_internet) != raw_saved_allow:
            logger.warning(
                "--resume config override: allow_internet saved=%s override=%s; continuing under operator sovereignty.",
                raw_saved_allow,
                bool(args.allow_internet),
            )

    if args.verifier_allow_internet is not None:
        raw_saved_ver = saved_cfg.get("verifier_allow_internet")
        if isinstance(raw_saved_ver, bool) and bool(args.verifier_allow_internet) != raw_saved_ver:
            logger.warning(
                "--resume config override: verifier_allow_internet saved=%s override=%s; "
                "continuing under operator sovereignty.",
                raw_saved_ver,
                bool(args.verifier_allow_internet),
            )

    saved_max_steps = _parse_optional_positive_int(saved_cfg.get("max_steps"))
    if args.max_steps is not None and saved_max_steps is not None and args.max_steps != saved_max_steps:
        logger.warning(
            "--resume config override: max_steps saved=%s override=%s; continuing under operator sovereignty.",
            saved_max_steps,
            args.max_steps,
        )


def format_startup_repo_line(meta: RepoMetadata) -> str:
    """Format the single-line startup provenance banner."""
    return (
        f"pf-runner startup: repo_root={meta.repo_root} "
        f"git_commit_short={meta.git_commit_short} "
        f"git_dirty={str(bool(meta.git_dirty)).lower()}"
    )


def _emit_startup_repo_metadata(meta: RepoMetadata, *, json_stdout: bool) -> str:
    """Print and log startup repo metadata (warn-only on dirty/unknown; never blocks)."""
    line = format_startup_repo_line(meta)
    print(line, file=sys.stderr if json_stdout else sys.stdout, flush=True)
    if meta.git_dirty:
        logger.warning("%s (working tree has uncommitted changes; continuing under operator sovereignty)", line)
    elif meta.git_commit_short == "unknown":
        logger.warning("%s (git metadata unavailable; continuing under operator sovereignty)", line)
    else:
        logger.info("%s", line)
    return line


def _normalize_cli_reasoning_summary(value: Any) -> Any:
    if value is _UNSET:
        return _UNSET
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.lower() == "none":
            return None
        return cleaned
    return value


def _infer_preset_protocol(model: str | None) -> str:
    raw_model = (model or "deepseek-v4.1-flash").strip().lower()
    if "gpt-6.2-sol" in raw_model or "gpt" in raw_model or "codex" in raw_model:
        return "responses"
    return "chat_completions"


def resolve_provider(
    *,
    config_path: str | Path | None = None,
    model: str | None = None,
    provider_name: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_summary: Any = _UNSET,
    compact_threshold_tokens: int | None = None,
    compact_tail_tokens: int | None = None,
    max_request_seconds: float | None = None,
) -> Provider:
    """Resolve a `Provider` from YAML `--config` or built-in TB4 model presets."""
    if config_path is not None:
        prov = Provider.load(config_path)
    elif _infer_preset_protocol(model) == "responses":
        prov = Provider.openai_gpt_62_sol()
    else:
        prov = Provider.opencode_deepseek_v41_flash()

    updates: dict[str, Any] = {}
    if model is not None:
        updates["model"] = model.strip()
    if provider_name is not None and provider_name.strip():
        updates["provider"] = provider_name.strip()
    if reasoning_effort is not None:
        updates["reasoning_effort"] = reasoning_effort
    if reasoning_summary is not _UNSET:
        updates["reasoning_summary"] = _normalize_cli_reasoning_summary(reasoning_summary)
    if compact_threshold_tokens is not None:
        updates["compact_threshold_tokens"] = int(compact_threshold_tokens)
    if compact_tail_tokens is not None:
        updates["compact_tail_tokens"] = int(compact_tail_tokens)
    if max_request_seconds is not None:
        updates["max_request_seconds"] = float(max_request_seconds)
    if updates:
        prov = replace(prov, **updates)
    return prov


def _resolve_common_args(
    args: argparse.Namespace,
    *,
    is_resume: bool,
    saved_cfg: dict[str, Any],
    saved_state: dict[str, Any],
    saved_manifest: dict[str, Any],
    default_wall_timeout: int | None,
    default_max_tokens: int | None,
) -> _ResolvedCommonArgs:
    """Resolve provider and shared runtime parameters with CLI overrides over saved metadata."""
    if is_resume:
        raw_saved_policy = _parse_optional_str(saved_cfg.get("network_policy"))
        if raw_saved_policy is not None:
            lowered_policy = raw_saved_policy.lower()
            if lowered_policy in VALID_NETWORK_POLICIES:
                saved_policy = lowered_policy
            else:
                logger.warning(
                    "Unrecognized saved network_policy %r; falling back to %r under operator sovereignty.",
                    raw_saved_policy,
                    DEFAULT_NETWORK_POLICY,
                )
                saved_policy = DEFAULT_NETWORK_POLICY
            network_policy = args.network_policy if args.network_policy is not None else saved_policy
            if args.allow_internet is not None:
                allow_internet: bool | None = bool(args.allow_internet)
            elif args.network_policy is not None:
                allow_internet = None
            else:
                raw_agent_ov = saved_cfg.get("allow_internet_override")
                allow_internet = raw_agent_ov if isinstance(raw_agent_ov, bool) else None

            if args.verifier_allow_internet is not None:
                verifier_allow_internet: bool | None = bool(args.verifier_allow_internet)
            elif args.network_policy is not None:
                verifier_allow_internet = None
            else:
                raw_ver_ov = saved_cfg.get("verifier_allow_internet_override")
                verifier_allow_internet = raw_ver_ov if isinstance(raw_ver_ov, bool) else None
        else:
            # Legacy pre-policy run_config.json (only saved boolean `allow_internet` or omitted it).
            if args.network_policy is not None:
                network_policy = args.network_policy
                allow_internet = bool(args.allow_internet) if args.allow_internet is not None else None
                verifier_allow_internet = (
                    bool(args.verifier_allow_internet) if args.verifier_allow_internet is not None else None
                )
            else:
                network_policy = "none"
                allow_internet = (
                    bool(args.allow_internet)
                    if args.allow_internet is not None
                    else bool(saved_cfg.get("allow_internet", False))
                )
                verifier_allow_internet = (
                    bool(args.verifier_allow_internet) if args.verifier_allow_internet is not None else None
                )
        host_user_fallback = (
            args.host_user_fallback
            if args.host_user_fallback is not None
            else saved_cfg.get("host_user_fallback")
        )
        policy_path_raw = args.policy or saved_cfg.get("policy_path")
        policy_path = Path(policy_path_raw).expanduser().resolve() if policy_path_raw else None

        saved_model = _parse_optional_str(saved_state.get("model")) or _parse_optional_str(saved_cfg.get("model"))
        saved_provider = _parse_optional_str(saved_state.get("provider")) or _parse_optional_str(
            saved_cfg.get("provider")
        )
        manifest_ident = _parse_optional_str(saved_manifest.get("provider_identity"))
        if manifest_ident and "/" in manifest_ident:
            m_prov, m_model = manifest_ident.split("/", 1)
            if saved_model is None and m_model.strip():
                saved_model = m_model.strip()
            if saved_provider is None and m_prov.strip():
                saved_provider = m_prov.strip()

        model_name = args.model.strip() if isinstance(args.model, str) and args.model.strip() else saved_model
        # Preserve saved provider name only when --config is absent and model did not switch presets.
        effective_provider_name: str | None = None
        if (
            args.config is None
            and saved_provider is not None
            and (args.model is None or (saved_model is not None and model_name == saved_model))
        ):
            effective_provider_name = saved_provider

        saved_wall = _parse_optional_positive_int(saved_cfg.get("wall_timeout_sec")) or _parse_optional_positive_int(
            saved_state.get("wall_timeout_sec")
        )
        wall_timeout_sec = (
            args.wall_timeout_sec
            if args.wall_timeout_sec is not None
            else (saved_wall if saved_wall is not None else default_wall_timeout)
        )

        saved_max_tokens = _parse_optional_nonneg_int(saved_cfg.get("max_total_tokens"))
        if saved_max_tokens is None:
            saved_max_tokens = _parse_optional_nonneg_int(saved_state.get("max_total_tokens"))
        max_total_tokens = (
            args.max_total_tokens
            if args.max_total_tokens is not None
            else (saved_max_tokens if saved_max_tokens is not None else default_max_tokens)
        )

        saved_threshold = _parse_optional_positive_int(saved_cfg.get("compact_threshold_tokens"))
        compact_threshold = (
            args.compact_threshold_tokens if args.compact_threshold_tokens is not None else saved_threshold
        )

        saved_compact_tail = _parse_optional_nonneg_int(saved_cfg.get("compact_tail_tokens"))
        compact_tail_tokens = (
            args.compact_tail_tokens
            if args.compact_tail_tokens is not None
            else (saved_compact_tail if saved_compact_tail is not None else DEFAULT_COMPACT_TAIL_TOKENS)
        )

        saved_reasoning_effort = _parse_optional_str(saved_cfg.get("reasoning_effort"))
        reasoning_effort = (
            args.reasoning_effort if args.reasoning_effort is not None else saved_reasoning_effort
        )

        if args.reasoning_summary is not None:
            reasoning_summary: Any = _normalize_cli_reasoning_summary(args.reasoning_summary)
        elif args.config is None and "reasoning_summary" in saved_cfg:
            target_protocol = _infer_preset_protocol(model_name)
            raw_saved_proto = _parse_optional_str(saved_cfg.get("protocol"))
            saved_protocol = (
                raw_saved_proto.lower()
                if raw_saved_proto is not None
                else _infer_preset_protocol(saved_cfg.get("model") or saved_state.get("model"))
            )
            if target_protocol == "responses" and saved_protocol == "responses":
                raw_saved_summary = saved_cfg.get("reasoning_summary")
                if raw_saved_summary is None:
                    reasoning_summary = None
                elif isinstance(raw_saved_summary, str) and raw_saved_summary.strip():
                    reasoning_summary = _normalize_cli_reasoning_summary(raw_saved_summary)
                else:
                    reasoning_summary = _UNSET
            else:
                reasoning_summary = _UNSET
        else:
            reasoning_summary = _UNSET

        saved_max_req = _parse_optional_positive_float(saved_cfg.get("max_request_seconds"))
        max_request_seconds = (
            args.max_request_seconds if args.max_request_seconds is not None else saved_max_req
        )
    else:
        network_policy = args.network_policy if args.network_policy is not None else DEFAULT_NETWORK_POLICY
        allow_internet = bool(args.allow_internet) if args.allow_internet is not None else None
        verifier_allow_internet = (
            bool(args.verifier_allow_internet) if args.verifier_allow_internet is not None else None
        )
        host_user_fallback = args.host_user_fallback
        policy_path = Path(args.policy).expanduser().resolve() if args.policy else None
        model_name = args.model
        effective_provider_name = None
        wall_timeout_sec = args.wall_timeout_sec if args.wall_timeout_sec is not None else default_wall_timeout
        max_total_tokens = args.max_total_tokens if args.max_total_tokens is not None else default_max_tokens
        compact_threshold = args.compact_threshold_tokens
        compact_tail_tokens = (
            args.compact_tail_tokens
            if args.compact_tail_tokens is not None
            else DEFAULT_COMPACT_TAIL_TOKENS
        )
        reasoning_effort = args.reasoning_effort
        reasoning_summary = (
            _normalize_cli_reasoning_summary(args.reasoning_summary)
            if args.reasoning_summary is not None
            else _UNSET
        )
        max_request_seconds = args.max_request_seconds

    provider = resolve_provider(
        config_path=args.config,
        model=model_name,
        provider_name=effective_provider_name,
        reasoning_effort=reasoning_effort,
        reasoning_summary=reasoning_summary,
        compact_threshold_tokens=compact_threshold,
        compact_tail_tokens=compact_tail_tokens,
        max_request_seconds=max_request_seconds,
    )
    return _ResolvedCommonArgs(
        provider=provider,
        model_name=model_name,
        network_policy=network_policy,
        allow_internet=allow_internet,
        verifier_allow_internet=verifier_allow_internet,
        host_user_fallback=host_user_fallback,
        policy_path=policy_path,
        wall_timeout_sec=wall_timeout_sec,
        max_total_tokens=max_total_tokens,
        compact_threshold_tokens=compact_threshold,
        compact_tail_tokens=compact_tail_tokens,
    )


def _resolve_optional_task_dir_best_effort(
    raw_task: str | None,
    *,
    tasks_root: Path,
    explicit: bool,
) -> Path | None:
    """Resolve a Harbor task directory; only raises when the operator passed `--task` explicitly."""
    if not raw_task:
        return None
    try:
        return resolve_task_dir(raw_task, tasks_root=tasks_root)
    except FileNotFoundError:
        if explicit:
            raise
        logger.warning(
            "Saved task reference %r could not be resolved under %s; continuing without Harbor task_dir.",
            raw_task,
            tasks_root,
        )
        return None


def _print_json_payload(payload: dict[str, Any], *, compact: bool) -> None:
    if compact:
        print(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pf-runner",
        description=(
            "ProvenanceFS v2 symmetric multi-worker, single-agent, and Track B fork CLI "
            "(Git worktree vs PF)."
        ),
        epilog=(
            "New PF runs enable delivery capture, checkpoint reads, private saves and isolated "
            "delivery execution by default. Override individual settings with PF_CHECKPOINT_CAPTURE, "
            "PF_CHECKPOINT_READ, PF_CHECKPOINT_MANUAL or PF_CHECKPOINT_EXECUTE (0/1). "
            "Execution requires read access. Resume inherits run_config.json workspace_checkpoints "
            "unless explicitly overridden. Missing legacy flags stay off."
        ),
    )
    parser.add_argument(
        "--mode",
        action=_ExplicitModeAction,
        choices=[str(m) for m in RunMode],
        default=str(RunMode.TRACK_A),
        help="Execution mode: track-a (default), free-collab, single, silent-prefix, or resume-fork",
    )
    parser.add_argument("--task", default=None, help="Harbor task slug (e.g. biped-contact-dynamics) or task directory")
    parser.add_argument(
        "--tasks-root",
        default=str(DEFAULT_TASKS_ROOT),
        help=f"Root directory for resolving task slugs (default: {DEFAULT_TASKS_ROOT})",
    )
    parser.add_argument("--arm", choices=[str(a) for a in Arm], default=None, help="Evaluation arm: git or pf")
    parser.add_argument("--workers", type=int, default=None, help="Number of peer workers N (default: 3)")
    parser.add_argument("--model", default=None, help="Model name (e.g. deepseek-v4.1-flash or gpt-6.2-sol)")
    parser.add_argument("--config", default=None, help="Optional YAML provider config file")
    parser.add_argument(
        "--reasoning-effort",
        choices=VALID_REASONING_EFFORTS,
        default=None,
        help="Override reasoning effort (preset default: high for DeepSeek, medium for gpt-6.2-sol)",
    )
    parser.add_argument(
        "--reasoning-summary",
        choices=_CLI_REASONING_SUMMARY_CHOICES,
        default=None,
        help=(
            "Override Responses API reasoning summary (auto, concise, detailed, or none; "
            f"preset default: {DEFAULT_RESPONSES_REASONING_SUMMARY} for gpt-6.2-sol)"
        ),
    )
    parser.add_argument(
        "--max-request-seconds",
        type=float,
        default=None,
        help=(
            "Override maximum total seconds allowed for a single streaming LLM request "
            f"(default: {DEFAULT_MAX_REQUEST_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--wall-timeout-sec",
        type=int,
        default=None,
        help=f"Adjustable wall-clock cap in seconds (default: {DEFAULT_WALL_TIMEOUT_SEC})",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help=f"Team-wide / single-agent token fuse ceiling (0 = unlimited, default: {DEFAULT_MAX_TOTAL_TOKENS})",
    )
    parser.add_argument(
        "--compact-threshold-tokens",
        type=int,
        default=None,
        help="Override Tier 2 compaction input-token threshold",
    )
    parser.add_argument(
        "--compact-tail-tokens",
        type=int,
        default=None,
        help=f"Raw tail token budget preserved after Tier 2 compaction (default: {DEFAULT_COMPACT_TAIL_TOKENS})",
    )
    parser.add_argument("--run-id", default=None, help="Run identifier (e.g. TB4-R1-4.2-PF-001)")
    parser.add_argument("--run-dir", default=None, help="Host run output directory (default: ./runs/<run-id>)")
    parser.add_argument(
        "--resume",
        default=None,
        help="Existing run directory to resume under Operator Sovereignty (warn-only checks, never hard-blocks)",
    )
    parser.add_argument(
        "--network-policy",
        choices=VALID_NETWORK_POLICIES,
        default=None,
        help=(
            f"Role-aware container network policy: task (default={DEFAULT_NETWORK_POLICY}, honor Harbor task.toml), "
            "none (all offline), or public (all online)"
        ),
    )
    parser.add_argument(
        "--allow-internet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Explicit override to enable/disable agent container internet access "
            "(overrides --network-policy for agent role only)"
        ),
    )
    parser.add_argument(
        "--verifier-allow-internet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Explicit override to enable/disable separate verifier container internet access "
            "(overrides --network-policy for verifier role only)"
        ),
    )
    parser.add_argument(
        "--host-user-fallback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run containers as host UID:GID instead of image native USER (default: auto from /etc/fuse.conf)",
    )
    parser.add_argument("--policy", default=None, help="Optional host-side pf.toml task policy file (PF arm only)")
    parser.add_argument(
        "--native-bin-dir",
        default=str(DEFAULT_HOST_NATIVE_BIN_DIR),
        help="Directory containing compiled C11 static binaries (pf, board, pf-fsop, pf-trace)",
    )
    parser.add_argument(
        "--cold-start-barrier-timeout-sec",
        type=float,
        default=DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC,
        help=(
            "Maximum seconds peer workers 2..N wait for Worker 1 to post initial tasks before "
            f"starting with fallback guidance (default: {DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC:g})"
        ),
    )
    parser.add_argument(
        "--max-all-waiting-nudges",
        type=int,
        default=None,
        help=(
            "Maximum consecutive single-member wakeups on all-waiting deadlock before entering HOLD "
            f"(free-collab mode, default: {DEFAULT_MAX_ALL_WAITING_NUDGES})"
        ),
    )
    parser.add_argument("--skip-verifier", action="store_true", help="Skip separate Harbor verifier container")

    # Four-group comparison & pairing provenance metadata flags (TB4-R3-1.1 / 2.6)
    parser.add_argument("--comparison-unit-id", default=None, help="Comparison unit pairing key (e.g. UNIT-A-...)")
    parser.add_argument("--model-batch-id", default=None, help="Model batch identifier (e.g. opencode-ds41flash-high-YYYYMMDD)")
    parser.add_argument("--order-seed", default=None, help="Pre-registered deterministic randomization seed")
    parser.add_argument("--order-slot", type=int, default=None, help="Pre-registered arm slot position (1..4)")
    parser.add_argument(
        "--run-kind",
        choices=[str(k) for k in RunKind],
        default=None,
        help="Run classification: primary, rerun_after_fix, or independent_repeat",
    )
    parser.add_argument("--repeat-idx", type=int, default=None, help="Repeat ordinal within comparison unit (default: 1)")
    parser.add_argument("--parent-unit-id", default=None, help="Optional superseded unit ID for defect reruns")
    parser.add_argument("--step-index", type=int, default=None, help="Optional 1-based step index (Multi-step-SWE)")
    parser.add_argument("--step-name", default=None, help="Optional step name (Multi-step-SWE)")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap on number of Multi-step-SWE steps to run",
    )

    # Track B fork protocol flags
    parser.add_argument("--fork-at-tokens", type=int, default=None, help="Track B silent-prefix token checkpoint")
    parser.add_argument("--fork-at-turns", type=int, default=None, help="Track B silent-prefix turn checkpoint")
    parser.add_argument("--checkpoint-dir", default=None, help="Track B checkpoint output directory")
    parser.add_argument("--resume-fork", default=None, help="Track B checkpoint directory to fork-resume from")
    parser.add_argument("--source-dir", default=None, help="Track B source workspace directory (silent-prefix)")
    parser.add_argument("--task-prompt", default=None, help="Explicit prompt string for Track B silent-prefix")
    parser.add_argument("--docker-image", default=None, help="Optional Docker image for Track B silent-prefix")
    parser.add_argument(
        "--materialize-only",
        action="store_true",
        help="Track B resume-fork: materialize workspace & verify digest without running the post-fork loop",
    )

    parser.add_argument("--json", action="store_true", help="Print compact JSON run summary to stdout")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose host logging")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_total_tokens is not None and args.max_total_tokens < 0:
        parser.error("--max-total-tokens must be >= 0 (0 = unlimited)")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be >= 1")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    is_resume = args.resume is not None
    resume_dir: Path | None = None
    saved_cfg: dict[str, Any] = {}
    saved_state: dict[str, Any] = {}
    saved_manifest: dict[str, Any] = {}

    if is_resume:
        resume_dir = Path(args.resume).expanduser().resolve()
        saved_cfg, saved_state, saved_manifest = _load_resume_metadata(resume_dir)
        effective_mode = _determine_resume_mode(args, saved_cfg, saved_state, resume_dir)
    elif args.resume_fork is not None:
        effective_mode = RunMode.RESUME_FORK
    else:
        effective_mode = RunMode(args.mode)

    is_track_b = effective_mode in (RunMode.RESUME_FORK, RunMode.SILENT_PREFIX)
    repo_meta = collect_repo_metadata()
    _emit_startup_repo_metadata(repo_meta, json_stdout=bool(args.json or is_track_b))

    if is_resume:
        _log_resume_drift_warnings(
            args=args,
            repo_meta=repo_meta,
            saved_cfg=saved_cfg,
            saved_state=saved_state,
        )

    tasks_root = Path(args.tasks_root)
    native_bin_dir = Path(args.native_bin_dir).resolve()

    # ------------------------------------------------------------------
    # Mode 1: Track B `resume-fork` (fresh `--resume-fork` or `--resume`)
    # ------------------------------------------------------------------
    if effective_mode == RunMode.RESUME_FORK:
        if is_resume:
            assert resume_dir is not None
            ckpt_dir = args.resume_fork or args.checkpoint_dir or _parse_optional_str(saved_cfg.get("checkpoint_dir"))
            if not ckpt_dir:
                parser.error(
                    "Cannot infer checkpoint_dir from resumed resume-fork run directory; "
                    "pass --checkpoint-dir or --resume-fork explicitly"
                )
            arm_str = (
                args.arm
                or _parse_optional_str(saved_state.get("arm"))
                or _parse_optional_str(saved_cfg.get("arm"))
            )
            if not arm_str:
                parser.error(
                    "Cannot infer --arm from resumed resume-fork run directory; pass --arm {git,pf} explicitly"
                )
            try:
                arm = Arm(arm_str)
            except ValueError:
                parser.error(f"Unsupported arm {arm_str!r} for resume-fork mode; expected 'git' or 'pf'")
            out_dir = resume_dir
            run_id = (
                args.run_id
                or _parse_optional_str(saved_state.get("run_id"))
                or _parse_optional_str(saved_cfg.get("run_id"))
                or out_dir.name
            )
            raw_task = (
                args.task
                or _parse_optional_str(saved_cfg.get("task_dir"))
                or _parse_optional_str(saved_manifest.get("task_dir"))
            )
            fork_task_dir = _resolve_optional_task_dir_best_effort(
                raw_task,
                tasks_root=tasks_root,
                explicit=(args.task is not None),
            )
            if fork_task_dir is None and args.task is None:
                fallback_slug = (
                    _parse_optional_str(saved_cfg.get("task_slug"))
                    or _parse_optional_str(saved_state.get("task_slug"))
                    or _parse_optional_str(saved_manifest.get("task_slug"))
                )
                if fallback_slug and fallback_slug != "track-b-fork":
                    fork_task_dir = _resolve_optional_task_dir_best_effort(
                        fallback_slug,
                        tasks_root=tasks_root,
                        explicit=False,
                    )
            docker_image = (
                args.docker_image
                or _parse_optional_str(saved_cfg.get("docker_image"))
                or _parse_optional_str(saved_manifest.get("docker_image"))
            )
        else:
            ckpt_dir = args.resume_fork or args.checkpoint_dir
            if not ckpt_dir:
                parser.error("--resume-fork <checkpoint_dir> is required for resume-fork mode")
            if not args.arm:
                parser.error("--arm {git,pf} is required for resume-fork mode")
            arm = Arm(args.arm)
            out_dir = Path(args.run_dir or f"./runs/fork-{args.arm}").expanduser().resolve()
            if args.materialize_only:
                with closing(
                    resume_fork(
                        ckpt_dir,
                        arm=arm,
                        output_dir=out_dir,
                        mount_fuse=False,
                        init_git_worktree=(arm == Arm.GIT),
                    )
                ) as res:
                    payload = {
                        "mode": str(RunMode.RESUME_FORK),
                        "arm": str(res.arm),
                        "workspace_dir": str(res.workspace_dir),
                        "workspace_sha256": res.workspace_digest.tree_sha256,
                        "warnings": [w.to_dict() for w in res.warnings],
                    }
                    _print_json_payload(payload, compact=bool(args.json))
                return 0
            run_id = args.run_id
            fork_task_dir = resolve_task_dir(args.task, tasks_root=tasks_root) if args.task else None
            docker_image = args.docker_image

        common = _resolve_common_args(
            args,
            is_resume=is_resume,
            saved_cfg=saved_cfg,
            saved_state=saved_state,
            saved_manifest=saved_manifest,
            default_wall_timeout=None,
            default_max_tokens=None,
        )
        fork_kwargs: dict[str, Any] = {
            "arm": arm,
            "run_dir": out_dir,
            "provider": common.provider,
            "task_dir": fork_task_dir,
            "tasks_root": tasks_root,
            "native_bin_dir": native_bin_dir,
            "network_policy": common.network_policy,
            "allow_internet": common.allow_internet,
            "verifier_allow_internet": common.verifier_allow_internet,
            "host_user_fallback": common.host_user_fallback,
            "host_task_policy_path": common.policy_path,
            "compact_threshold_tokens": common.compact_threshold_tokens,
            "compact_tail_tokens": common.compact_tail_tokens,
            "wall_timeout_sec": common.wall_timeout_sec,
            "max_total_tokens": common.max_total_tokens,
            "skip_verifier": args.skip_verifier,
            "run_id": run_id,
            "git_commit_short": repo_meta.git_commit_short,
            "docker_image": docker_image,
        }
        if is_resume:
            fork_kwargs["resume"] = True
            fork_kwargs["acknowledge_uncertain"] = True
        fork_res = run_fork_arm(ckpt_dir, **fork_kwargs)
        payload = {
            "mode": str(RunMode.RESUME_FORK),
            "run_id": fork_res.run_id,
            "task_slug": fork_res.task_slug,
            "arm": str(fork_res.arm),
            "status": str(fork_res.run_state.status),
            "run_dir": str(fork_res.run_dir),
            "workspace_sha256": fork_res.starting_workspace_sha256,
            "recovery_tax": fork_res.recovery_tax.to_dict(),
            "recovery_tax_path": str(fork_res.recovery_tax_path),
            "summary_path": str(fork_res.summary_path),
            "warnings": [w.to_dict() for w in fork_res.warnings],
        }
        _print_json_payload(payload, compact=bool(args.json))
        return 0 if fork_res.run_state.status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED) else 2

    # ------------------------------------------------------------------
    # Mode 2: Track B `silent-prefix` (fresh or `--resume`)
    # ------------------------------------------------------------------
    if effective_mode == RunMode.SILENT_PREFIX:
        if is_resume:
            assert resume_dir is not None
            checkpoint_dir: str | Path = resume_dir
            source_dir = args.source_dir or _parse_optional_str(saved_cfg.get("source_dir"))
            raw_task = (
                args.task
                or _parse_optional_str(saved_cfg.get("task_dir"))
                or _parse_optional_str(saved_manifest.get("task_dir"))
            )
            silent_task_dir = _resolve_optional_task_dir_best_effort(
                raw_task,
                tasks_root=tasks_root,
                explicit=(args.task is not None),
            )
            if silent_task_dir is None and args.task is None and not source_dir:
                fallback_slug = (
                    _parse_optional_str(saved_cfg.get("task_slug"))
                    or _parse_optional_str(saved_state.get("task_slug"))
                    or _parse_optional_str(saved_manifest.get("task_slug"))
                )
                if fallback_slug and fallback_slug != "track-b-prefix":
                    silent_task_dir = _resolve_optional_task_dir_best_effort(
                        fallback_slug,
                        tasks_root=tasks_root,
                        explicit=False,
                    )
            fork_at_tokens = (
                args.fork_at_tokens
                if args.fork_at_tokens is not None
                else (
                    _parse_optional_positive_int(saved_cfg.get("fork_at_tokens"))
                    or _parse_optional_positive_int(saved_manifest.get("fork_at_tokens"))
                )
            )
            fork_at_turns = (
                args.fork_at_turns
                if args.fork_at_turns is not None
                else (
                    _parse_optional_positive_int(saved_cfg.get("fork_at_turns"))
                    or _parse_optional_positive_int(saved_manifest.get("fork_at_turns"))
                )
            )
            docker_image = (
                args.docker_image
                or _parse_optional_str(saved_cfg.get("docker_image"))
                or _parse_optional_str(saved_manifest.get("docker_image"))
            )
            task_prompt = (
                args.task_prompt
                or _parse_optional_str(saved_cfg.get("task_prompt"))
                or _parse_optional_str(saved_manifest.get("task_prompt"))
            )
            run_id = (
                args.run_id
                or _parse_optional_str(saved_state.get("run_id"))
                or _parse_optional_str(saved_cfg.get("run_id"))
                or resume_dir.name
            )
        else:
            if not args.checkpoint_dir:
                parser.error("--checkpoint-dir is required for --mode silent-prefix")
            if not args.source_dir and not args.task:
                parser.error("--source-dir or --task is required for --mode silent-prefix")
            checkpoint_dir = args.checkpoint_dir
            source_dir = args.source_dir
            silent_task_dir = resolve_task_dir(args.task, tasks_root=tasks_root) if args.task else None
            fork_at_tokens = args.fork_at_tokens
            fork_at_turns = args.fork_at_turns
            docker_image = args.docker_image
            task_prompt = args.task_prompt or (
                None if silent_task_dir is not None else "Work on the repository task."
            )
            run_id = args.run_id

        common = _resolve_common_args(
            args,
            is_resume=is_resume,
            saved_cfg=saved_cfg,
            saved_state=saved_state,
            saved_manifest=saved_manifest,
            default_wall_timeout=None,
            default_max_tokens=None,
        )
        prefix_kwargs: dict[str, Any] = {
            "source_dir": source_dir,
            "checkpoint_dir": checkpoint_dir,
            "provider": common.provider,
            "task": task_prompt,
            "task_dir": silent_task_dir,
            "tasks_root": tasks_root,
            "fork_at_tokens": fork_at_tokens,
            "fork_at_turns": fork_at_turns,
            "docker_image": docker_image,
            "native_bin_dir": native_bin_dir,
            "compact_threshold_tokens": common.compact_threshold_tokens,
            "compact_tail_tokens": common.compact_tail_tokens,
            "wall_timeout_sec": common.wall_timeout_sec,
            "run_id": run_id,
            "git_commit_short": repo_meta.git_commit_short,
            "network_policy": common.network_policy,
            "allow_internet": common.allow_internet,
            "host_user_fallback": common.host_user_fallback,
            "host_task_policy_path": common.policy_path,
        }
        if args.run_dir is not None and not is_resume:
            prefix_kwargs["run_dir"] = Path(args.run_dir).expanduser().resolve()
        if is_resume:
            prefix_kwargs["resume"] = True
            prefix_kwargs["acknowledge_uncertain"] = True
        res = run_silent_prefix(**prefix_kwargs)
        _print_json_payload(res.manifest.to_dict(), compact=bool(args.json))
        stop_reason = getattr(res.manifest, "stop_reason", "fork_checkpoint")
        return 0 if stop_reason in ("fork_checkpoint", "completed_before_fork") else 2

    # ------------------------------------------------------------------
    # Mode 3: Pure single-agent `--mode single` (fresh or `--resume`)
    # ------------------------------------------------------------------
    if effective_mode == RunMode.SINGLE:
        if args.workers is not None and args.workers != 1:
            logger.warning(
                "--workers=%d ignored in --mode single; single-agent mode always runs 1 worker.",
                args.workers,
            )
        if is_resume:
            assert resume_dir is not None
            run_dir = resume_dir
            arm_str = (
                args.arm
                or _parse_optional_str(saved_state.get("arm"))
                or _parse_optional_str(saved_cfg.get("arm"))
                or "pf"
            )
            try:
                arm = Arm(arm_str)
            except ValueError:
                parser.error(f"Unsupported arm {arm_str!r} for --mode single; expected 'git' or 'pf'")
            run_id = (
                args.run_id
                or _parse_optional_str(saved_state.get("run_id"))
                or _parse_optional_str(saved_cfg.get("run_id"))
                or run_dir.name
            )
            raw_task = (
                args.task
                or _parse_optional_str(saved_cfg.get("task_dir"))
                or _parse_optional_str(saved_state.get("task_slug"))
                or _parse_optional_str(saved_cfg.get("task_slug"))
            )
            if not raw_task:
                parser.error("Cannot infer --task from resumed run directory; pass --task explicitly")
            task_dir = resolve_task_dir(raw_task, tasks_root=tasks_root)
        else:
            if not args.task:
                parser.error("--task is required for --mode single")
            if not args.arm:
                parser.error("--arm {git,pf} is required for --mode single")
            arm = Arm(args.arm)
            task_dir = resolve_task_dir(args.task, tasks_root=tasks_root)
            run_id = args.run_id or default_run_id(arm)
            run_dir = Path(args.run_dir or (Path("runs") / run_id)).expanduser().resolve()

        common = _resolve_common_args(
            args,
            is_resume=is_resume,
            saved_cfg=saved_cfg,
            saved_state=saved_state,
            saved_manifest=saved_manifest,
            default_wall_timeout=DEFAULT_WALL_TIMEOUT_SEC,
            default_max_tokens=DEFAULT_MAX_TOTAL_TOKENS,
        )
        comparison_unit_id = args.comparison_unit_id or (
            _parse_optional_str(saved_cfg.get("comparison_unit_id")) if is_resume else None
        )
        model_batch_id = args.model_batch_id or (
            _parse_optional_str(saved_cfg.get("model_batch_id")) if is_resume else None
        )
        order_seed = args.order_seed or (_parse_optional_str(saved_cfg.get("order_seed")) if is_resume else None)
        order_slot = (
            args.order_slot
            if args.order_slot is not None
            else (_parse_optional_positive_int(saved_cfg.get("order_slot")) if is_resume else None)
        )
        run_kind = (
            args.run_kind
            or (_parse_optional_str(saved_cfg.get("run_kind")) if is_resume else None)
            or str(RunKind.PRIMARY)
        )
        repeat_idx = (
            args.repeat_idx
            if args.repeat_idx is not None
            else ((_parse_optional_positive_int(saved_cfg.get("repeat_idx")) if is_resume else None) or 1)
        )
        parent_unit_id = args.parent_unit_id or (
            _parse_optional_str(saved_cfg.get("parent_unit_id")) if is_resume else None
        )
        is_saved_multi_step_chain = bool(
            is_resume
            and (
                saved_cfg.get("multi_step_chain") is True
                or _parse_optional_positive_int(saved_cfg.get("total_steps")) is not None
                or _parse_optional_positive_int(saved_state.get("total_steps")) is not None
            )
        )
        step_index = (
            args.step_index
            if args.step_index is not None
            else (
                None
                if is_saved_multi_step_chain
                else (_parse_optional_positive_int(saved_cfg.get("step_index")) if is_resume else None)
            )
        )
        step_name = args.step_name or (
            None
            if is_saved_multi_step_chain
            else (_parse_optional_str(saved_cfg.get("step_name")) if is_resume else None)
        )
        max_steps = (
            args.max_steps
            if args.max_steps is not None
            else (_parse_optional_positive_int(saved_cfg.get("max_steps")) if is_resume else None)
        )
        try:
            single_res = run_single_agent(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                model=common.provider.model,
                provider=common.provider,
                reasoning_effort=common.provider.reasoning_effort,
                reasoning_summary=common.provider.reasoning_summary,
                compact_threshold_tokens=common.compact_threshold_tokens,
                compact_tail_tokens=common.compact_tail_tokens,
                wall_timeout_sec=common.wall_timeout_sec,
                max_total_tokens=common.max_total_tokens,
                max_request_seconds=common.provider.max_request_seconds,
                network_policy=common.network_policy,
                allow_internet=common.allow_internet,
                verifier_allow_internet=common.verifier_allow_internet,
                host_user_fallback=common.host_user_fallback,
                host_task_policy_path=common.policy_path,
                native_bin_dir=native_bin_dir,
                skip_verifier=args.skip_verifier,
                resume=is_resume,
                acknowledge_uncertain=is_resume,
                tasks_root=tasks_root,
                repo_root=repo_meta.repo_root,
                git_commit_short=repo_meta.git_commit_short,
                git_dirty=repo_meta.git_dirty,
                comparison_unit_id=comparison_unit_id,
                model_batch_id=model_batch_id,
                order_seed=order_seed,
                order_slot=order_slot,
                run_kind=run_kind,
                repeat_idx=repeat_idx,
                parent_unit_id=parent_unit_id,
                step_index=step_index,
                step_name=step_name,
                max_steps=max_steps,
            )
        except DuplicateRunnerError as exc:
            logger.error("%s", exc)
            print(f"[ERROR] {exc}", file=sys.stderr)
            if args.json:
                _print_json_payload(
                    {
                        "error": "duplicate_runner",
                        "message": str(exc),
                        "run_dir": str(exc.run_dir),
                        "lock_path": str(exc.lock_path),
                        "holder": exc.holder,
                    },
                    compact=True,
                )
            return 3
        out_payload: dict[str, Any] = {
            "mode": str(RunMode.SINGLE),
            "run_id": single_res.run_state.run_id,
            "task_slug": single_res.run_state.task_slug,
            "arm": str(single_res.run_state.arm),
            "status": str(single_res.run_state.status),
            "pause_reason": str(single_res.run_state.pause_reason) if single_res.run_state.pause_reason else None,
            "reward": single_res.summary.outcome.reward,
            "cap_reached": single_res.summary.outcome.cap_reached,
            "repo_root": repo_meta.repo_root,
            "git_commit_short": repo_meta.git_commit_short,
            "git_dirty": repo_meta.git_dirty,
            "run_dir": str(single_res.run_dir),
            "summary_path": str(single_res.summary_path),
            "final_workspace_dir": str(single_res.final_workspace_dir) if single_res.final_workspace_dir else None,
            "turns": single_res.turns,
            "total_tokens": single_res.total_tokens,
            "wall_clock_ms": single_res.wall_clock_ms,
            "warnings_count": len(single_res.warnings),
        }
        single_ms = single_res.multi_step_summary or single_res.summary.multi_step
        if isinstance(single_ms, dict):
            out_payload.update(chain_progress(single_ms))
            out_payload.update(chain_cost(single_res.summary.cost_timing))
            out_payload["reward"] = single_ms.get("chain_mean_reward")
        _print_json_payload(out_payload, compact=bool(args.json))
        return 0 if single_res.run_state.status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED) else 2

    # ------------------------------------------------------------------
    # Mode 4: Track A multi-worker run (fresh or `--resume`)
    # ------------------------------------------------------------------
    if is_resume:
        assert resume_dir is not None
        run_dir = resume_dir
        arm_str = (
            args.arm
            or _parse_optional_str(saved_state.get("arm"))
            or _parse_optional_str(saved_cfg.get("arm"))
            or "pf"
        )
        arm = Arm(arm_str)
        run_id = (
            args.run_id
            or _parse_optional_str(saved_state.get("run_id"))
            or _parse_optional_str(saved_cfg.get("run_id"))
            or run_dir.name
        )
        workers_count = (
            args.workers
            if args.workers is not None
            else int(saved_state.get("workers_count") or saved_cfg.get("workers_count") or 3)
        )
        raw_task = (
            args.task
            or _parse_optional_str(saved_cfg.get("task_dir"))
            or _parse_optional_str(saved_state.get("task_slug"))
            or _parse_optional_str(saved_cfg.get("task_slug"))
        )
        if not raw_task:
            parser.error("Cannot infer --task from resumed run directory; pass --task explicitly")
        task_dir = resolve_task_dir(raw_task, tasks_root=tasks_root)
    else:
        if not args.task:
            parser.error("--task is required unless --resume is specified")
        if not args.arm:
            parser.error("--arm {git,pf} is required unless --resume is specified")
        arm = Arm(args.arm)
        task_dir = resolve_task_dir(args.task, tasks_root=tasks_root)
        run_id = args.run_id or default_run_id(arm)
        run_dir = Path(args.run_dir or (Path("runs") / run_id)).expanduser().resolve()
        workers_count = args.workers if args.workers is not None else 3

    common = _resolve_common_args(
        args,
        is_resume=is_resume,
        saved_cfg=saved_cfg,
        saved_state=saved_state,
        saved_manifest=saved_manifest,
        default_wall_timeout=DEFAULT_WALL_TIMEOUT_SEC,
        default_max_tokens=DEFAULT_MAX_TOTAL_TOKENS,
    )
    assert common.wall_timeout_sec is not None
    assert common.max_total_tokens is not None

    comparison_unit_id = args.comparison_unit_id or (
        _parse_optional_str(saved_cfg.get("comparison_unit_id")) if is_resume else None
    )
    model_batch_id = args.model_batch_id or (
        _parse_optional_str(saved_cfg.get("model_batch_id")) if is_resume else None
    )
    order_seed = args.order_seed or (_parse_optional_str(saved_cfg.get("order_seed")) if is_resume else None)
    order_slot = (
        args.order_slot
        if args.order_slot is not None
        else (_parse_optional_positive_int(saved_cfg.get("order_slot")) if is_resume else None)
    )
    run_kind = (
        args.run_kind
        or (_parse_optional_str(saved_cfg.get("run_kind")) if is_resume else None)
        or str(RunKind.PRIMARY)
    )
    repeat_idx = (
        args.repeat_idx
        if args.repeat_idx is not None
        else ((_parse_optional_positive_int(saved_cfg.get("repeat_idx")) if is_resume else None) or 1)
    )
    parent_unit_id = args.parent_unit_id or (
        _parse_optional_str(saved_cfg.get("parent_unit_id")) if is_resume else None
    )
    is_saved_multi_step_chain = bool(
        is_resume
        and (
            saved_cfg.get("multi_step_chain") is True
            or _parse_optional_positive_int(saved_cfg.get("total_steps")) is not None
            or _parse_optional_positive_int(saved_state.get("total_steps")) is not None
        )
    )
    step_index = (
        args.step_index
        if args.step_index is not None
        else (
            None
            if is_saved_multi_step_chain
            else (_parse_optional_positive_int(saved_cfg.get("step_index")) if is_resume else None)
        )
    )
    step_name = args.step_name or (
        None
        if is_saved_multi_step_chain
        else (_parse_optional_str(saved_cfg.get("step_name")) if is_resume else None)
    )
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else (_parse_optional_positive_int(saved_cfg.get("max_steps")) if is_resume else None)
    )

    saved_nudges = _parse_optional_positive_int(saved_cfg.get("max_all_waiting_nudges"))
    max_all_waiting_nudges = (
        int(args.max_all_waiting_nudges)
        if args.max_all_waiting_nudges is not None
        else (saved_nudges if saved_nudges is not None else DEFAULT_MAX_ALL_WAITING_NUDGES)
    )
    cfg_kwargs: dict[str, Any] = {
        "task_dir": task_dir,
        "arm": arm,
        "run_dir": run_dir,
        "run_id": run_id,
        "provider": common.provider,
        "mode": effective_mode,
        "workers_count": workers_count,
        "wall_timeout_sec": common.wall_timeout_sec,
        "max_total_tokens": common.max_total_tokens,
        "network_policy": common.network_policy,
        "allow_internet": common.allow_internet,
        "verifier_allow_internet": common.verifier_allow_internet,
        "host_user_fallback": common.host_user_fallback,
        "host_task_policy_path": common.policy_path,
        "compact_threshold_tokens": common.compact_threshold_tokens,
        "compact_tail_tokens": common.compact_tail_tokens,
        "native_bin_dir": native_bin_dir,
        "cold_start_barrier_timeout_sec": args.cold_start_barrier_timeout_sec,
        "max_all_waiting_nudges": max_all_waiting_nudges,
        "resume": is_resume,
        "skip_verifier": args.skip_verifier,
        "repo_root": repo_meta.repo_root,
        "git_commit_short": repo_meta.git_commit_short,
        "git_dirty": repo_meta.git_dirty,
        "comparison_unit_id": comparison_unit_id,
        "model_batch_id": model_batch_id,
        "order_seed": order_seed,
        "order_slot": order_slot,
        "run_kind": run_kind,
        "repeat_idx": repeat_idx,
        "parent_unit_id": parent_unit_id,
        "step_index": step_index,
        "step_name": step_name,
    }
    if max_steps is not None or "max_steps" in RunConfig.__dataclass_fields__:
        cfg_kwargs["max_steps"] = max_steps
    cfg = RunConfig(**cfg_kwargs)
    try:
        result = run_multi_worker(cfg)
    except DuplicateRunnerError as exc:
        logger.error("%s", exc)
        print(f"[ERROR] {exc}", file=sys.stderr)
        if args.json:
            _print_json_payload(
                {
                    "error": "duplicate_runner",
                    "message": str(exc),
                    "run_dir": str(exc.run_dir),
                    "lock_path": str(exc.lock_path),
                    "holder": exc.holder,
                },
                compact=True,
            )
        return 3

    out_payload = {
        "run_id": result.run_state.run_id,
        "task_slug": result.run_state.task_slug,
        "arm": str(result.run_state.arm),
        "status": str(result.run_state.status),
        "pause_reason": str(result.run_state.pause_reason) if result.run_state.pause_reason else None,
        "reward": result.summary.outcome.reward,
        "cap_reached": result.summary.outcome.cap_reached,
        "repo_root": repo_meta.repo_root,
        "git_commit_short": repo_meta.git_commit_short,
        "git_dirty": repo_meta.git_dirty,
        "run_dir": str(result.run_dir),
        "summary_path": str(result.summary_path),
        "warnings_count": len(result.warnings),
    }
    team_ms = getattr(result, "multi_step_summary", None) or result.summary.multi_step
    if isinstance(team_ms, dict):
        out_payload.update(chain_progress(team_ms))
        out_payload.update(chain_cost(result.summary.cost_timing))
        out_payload["reward"] = team_ms.get("chain_mean_reward")
    _print_json_payload(out_payload, compact=bool(args.json))

    return 0 if result.run_state.status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED) else 2


if __name__ == "__main__":
    raise SystemExit(main())
