"""Unified CLI entrypoint for ProvenanceFS v2 Track A multi-worker runs and Track B fork protocol.

Supports:
- Track A multi-worker symmetric runs (Git `worktree` vs PF v2):
    `python -m pf_runner.cli --task biped-contact-dynamics --arm pf --workers 3 --model deepseek-v4.1-flash`
- Non-blocking Operator Sovereignty `--resume`:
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
from dataclasses import replace
from pathlib import Path
from typing import Any

from pf_runner.contracts import (
    DEFAULT_COMPACT_TAIL_TOKENS,
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_WALL_TIMEOUT_SEC,
    Arm,
    RunMode,
    RunStatus,
)
from pf_runner.fork_protocol import resume_fork, run_fork_arm, run_silent_prefix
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

logger = logging.getLogger(__name__)

_UNSET: Any = object()
_CLI_REASONING_SUMMARY_CHOICES = (*VALID_REASONING_SUMMARIES, "none")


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pf-runner",
        description="ProvenanceFS v2 symmetric multi-worker runner (Git worktree vs PF) & Track B fork CLI.",
    )
    parser.add_argument(
        "--mode",
        choices=[str(m) for m in RunMode],
        default=str(RunMode.TRACK_A),
        help="Execution mode: track-a (default), silent-prefix, or resume-fork",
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
        help=f"Team-wide token fuse ceiling (default: {DEFAULT_MAX_TOTAL_TOKENS})",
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
        "--allow-internet",
        action="store_true",
        default=None,
        help="Allow container network access (default: offline --network=none)",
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
    parser.add_argument("--skip-verifier", action="store_true", help="Skip separate Harbor verifier container")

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

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    is_track_b = (
        args.resume_fork is not None
        or args.mode in (str(RunMode.RESUME_FORK), str(RunMode.SILENT_PREFIX))
    )
    repo_meta = collect_repo_metadata()
    _emit_startup_repo_metadata(repo_meta, json_stdout=bool(args.json or is_track_b))

    # Track B mode routing (`--mode silent-prefix` or `--resume-fork <dir>`).
    if args.resume_fork is not None or args.mode == str(RunMode.RESUME_FORK):
        ckpt_dir = args.resume_fork or args.checkpoint_dir
        if not ckpt_dir:
            parser.error("--resume-fork <checkpoint_dir> is required for resume-fork mode")
        if not args.arm:
            parser.error("--arm {git,pf} is required for resume-fork mode")
        out_dir = Path(args.run_dir or f"./runs/fork-{args.arm}").resolve()
        if args.materialize_only:
            with closing(
                resume_fork(
                    ckpt_dir,
                    arm=Arm(args.arm),
                    output_dir=out_dir,
                    mount_fuse=False,
                    init_git_worktree=(Arm(args.arm) == Arm.GIT),
                )
            ) as res:
                payload = {
                    "mode": str(RunMode.RESUME_FORK),
                    "arm": str(res.arm),
                    "workspace_dir": str(res.workspace_dir),
                    "workspace_sha256": res.workspace_digest.tree_sha256,
                    "warnings": [w.to_dict() for w in res.warnings],
                }
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        compact_tail_tokens = (
            args.compact_tail_tokens
            if args.compact_tail_tokens is not None
            else DEFAULT_COMPACT_TAIL_TOKENS
        )
        fork_reasoning_summary = (
            _normalize_cli_reasoning_summary(args.reasoning_summary)
            if args.reasoning_summary is not None
            else _UNSET
        )
        provider = resolve_provider(
            config_path=args.config,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            reasoning_summary=fork_reasoning_summary,
            compact_threshold_tokens=args.compact_threshold_tokens,
            compact_tail_tokens=compact_tail_tokens,
            max_request_seconds=args.max_request_seconds,
        )
        fork_task_dir = (
            resolve_task_dir(args.task, tasks_root=Path(args.tasks_root)) if args.task else None
        )
        fork_policy_path = Path(args.policy).expanduser().resolve() if args.policy else None
        fork_res = run_fork_arm(
            ckpt_dir,
            arm=Arm(args.arm),
            run_dir=out_dir,
            provider=provider,
            task_dir=fork_task_dir,
            tasks_root=Path(args.tasks_root),
            native_bin_dir=Path(args.native_bin_dir).resolve(),
            allow_internet=bool(args.allow_internet) if args.allow_internet is not None else False,
            host_user_fallback=args.host_user_fallback,
            host_task_policy_path=fork_policy_path,
            compact_threshold_tokens=args.compact_threshold_tokens,
            compact_tail_tokens=compact_tail_tokens,
            wall_timeout_sec=args.wall_timeout_sec,
            max_total_tokens=args.max_total_tokens,
            skip_verifier=args.skip_verifier,
            run_id=args.run_id,
            git_commit_short=repo_meta.git_commit_short,
            docker_image=args.docker_image,
        )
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
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if fork_res.run_state.status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED) else 2

    if args.mode == str(RunMode.SILENT_PREFIX):
        if not args.checkpoint_dir:
            parser.error("--checkpoint-dir is required for --mode silent-prefix")
        if not args.source_dir and not args.task:
            parser.error("--source-dir or --task is required for --mode silent-prefix")
        compact_tail_tokens = (
            args.compact_tail_tokens
            if args.compact_tail_tokens is not None
            else DEFAULT_COMPACT_TAIL_TOKENS
        )
        silent_reasoning_summary = (
            _normalize_cli_reasoning_summary(args.reasoning_summary)
            if args.reasoning_summary is not None
            else _UNSET
        )
        provider = resolve_provider(
            config_path=args.config,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            reasoning_summary=silent_reasoning_summary,
            compact_threshold_tokens=args.compact_threshold_tokens,
            compact_tail_tokens=compact_tail_tokens,
            max_request_seconds=args.max_request_seconds,
        )
        silent_task_dir = (
            resolve_task_dir(args.task, tasks_root=Path(args.tasks_root)) if args.task else None
        )
        silent_policy_path = Path(args.policy).expanduser().resolve() if args.policy else None
        prefix_kwargs: dict[str, Any] = {
            "source_dir": args.source_dir,
            "checkpoint_dir": args.checkpoint_dir,
            "provider": provider,
            "task": args.task_prompt or (None if silent_task_dir is not None else "Work on the repository task."),
            "fork_at_tokens": args.fork_at_tokens,
            "fork_at_turns": args.fork_at_turns,
            "docker_image": args.docker_image,
            "native_bin_dir": args.native_bin_dir,
            "compact_threshold_tokens": args.compact_threshold_tokens,
            "compact_tail_tokens": compact_tail_tokens,
            "wall_timeout_sec": args.wall_timeout_sec,
            "run_id": args.run_id,
            "git_commit_short": repo_meta.git_commit_short,
        }
        if silent_task_dir is not None:
            prefix_kwargs["task_dir"] = silent_task_dir
            prefix_kwargs["tasks_root"] = Path(args.tasks_root)
            prefix_kwargs["allow_internet"] = bool(args.allow_internet) if args.allow_internet is not None else False
            prefix_kwargs["host_user_fallback"] = args.host_user_fallback
            prefix_kwargs["host_task_policy_path"] = silent_policy_path
        elif silent_policy_path is not None:
            prefix_kwargs["host_task_policy_path"] = silent_policy_path
        res = run_silent_prefix(**prefix_kwargs)
        print(json.dumps(res.manifest.to_dict(), indent=2, ensure_ascii=False))
        return 0

    # Track A multi-worker run (fresh or `--resume`).
    is_resume = args.resume is not None
    saved_cfg: dict[str, Any] = {}
    saved_state: dict[str, Any] = {}
    if is_resume:
        run_dir = Path(args.resume).expanduser().resolve()
        saved_cfg, saved_state = load_saved_run_metadata(run_dir)
        arm_str = args.arm or saved_state.get("arm") or saved_cfg.get("arm") or "pf"
        arm = Arm(arm_str)
        run_id = args.run_id or saved_state.get("run_id") or saved_cfg.get("run_id") or run_dir.name
        workers_count = (
            args.workers
            if args.workers is not None
            else int(saved_state.get("workers_count") or saved_cfg.get("workers_count") or 3)
        )
        raw_task = args.task or saved_cfg.get("task_dir") or saved_state.get("task_slug")
        if not raw_task:
            parser.error("Cannot infer --task from resumed run directory; pass --task explicitly")
        task_dir = resolve_task_dir(raw_task, tasks_root=Path(args.tasks_root))
        allow_internet = (
            bool(args.allow_internet)
            if args.allow_internet is not None
            else bool(saved_cfg.get("allow_internet", False))
        )
        host_user_fallback = (
            args.host_user_fallback
            if args.host_user_fallback is not None
            else saved_cfg.get("host_user_fallback")
        )
        policy_path_raw = args.policy or saved_cfg.get("policy_path")
        policy_path = Path(policy_path_raw).resolve() if policy_path_raw else None
        model_name = args.model or saved_state.get("model") or saved_cfg.get("model")
        wall_timeout_sec = (
            args.wall_timeout_sec
            if args.wall_timeout_sec is not None
            else int(
                saved_cfg.get("wall_timeout_sec")
                or saved_state.get("wall_timeout_sec")
                or DEFAULT_WALL_TIMEOUT_SEC
            )
        )
        max_total_tokens = (
            args.max_total_tokens
            if args.max_total_tokens is not None
            else int(saved_cfg.get("max_total_tokens") or DEFAULT_MAX_TOTAL_TOKENS)
        )
        compact_threshold = (
            args.compact_threshold_tokens
            if args.compact_threshold_tokens is not None
            else saved_cfg.get("compact_threshold_tokens")
        )
        raw_saved_tail = saved_cfg.get("compact_tail_tokens")
        saved_compact_tail = (
            int(raw_saved_tail)
            if isinstance(raw_saved_tail, int)
            and not isinstance(raw_saved_tail, bool)
            and raw_saved_tail >= 0
            else None
        )
        compact_tail_tokens = (
            args.compact_tail_tokens
            if args.compact_tail_tokens is not None
            else (saved_compact_tail if saved_compact_tail is not None else DEFAULT_COMPACT_TAIL_TOKENS)
        )
        raw_saved_effort = saved_cfg.get("reasoning_effort")
        saved_reasoning_effort = (
            raw_saved_effort.strip()
            if isinstance(raw_saved_effort, str) and raw_saved_effort.strip()
            else None
        )
        reasoning_effort = (
            args.reasoning_effort
            if args.reasoning_effort is not None
            else saved_reasoning_effort
        )
        if args.reasoning_summary is not None:
            reasoning_summary: Any = _normalize_cli_reasoning_summary(args.reasoning_summary)
        elif args.config is None and "reasoning_summary" in saved_cfg:
            target_protocol = _infer_preset_protocol(model_name)
            raw_saved_proto = saved_cfg.get("protocol")
            saved_protocol = (
                raw_saved_proto.strip().lower()
                if isinstance(raw_saved_proto, str) and raw_saved_proto.strip()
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
        raw_saved_max_req = saved_cfg.get("max_request_seconds")
        saved_max_req = (
            float(raw_saved_max_req)
            if isinstance(raw_saved_max_req, (int, float))
            and not isinstance(raw_saved_max_req, bool)
            and raw_saved_max_req > 0
            else None
        )
        max_request_seconds = (
            args.max_request_seconds
            if args.max_request_seconds is not None
            else saved_max_req
        )
    else:
        if not args.task:
            parser.error("--task is required unless --resume is specified")
        if not args.arm:
            parser.error("--arm {git,pf} is required unless --resume is specified")
        arm = Arm(args.arm)
        task_dir = resolve_task_dir(args.task, tasks_root=Path(args.tasks_root))
        run_id = args.run_id or default_run_id(arm)
        run_dir = Path(args.run_dir or (Path("runs") / run_id)).expanduser().resolve()
        workers_count = args.workers if args.workers is not None else 3
        allow_internet = bool(args.allow_internet) if args.allow_internet is not None else False
        host_user_fallback = args.host_user_fallback
        policy_path = Path(args.policy).expanduser().resolve() if args.policy else None
        model_name = args.model
        wall_timeout_sec = args.wall_timeout_sec if args.wall_timeout_sec is not None else DEFAULT_WALL_TIMEOUT_SEC
        max_total_tokens = args.max_total_tokens if args.max_total_tokens is not None else DEFAULT_MAX_TOTAL_TOKENS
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
        reasoning_effort=reasoning_effort,
        reasoning_summary=reasoning_summary,
        compact_threshold_tokens=compact_threshold,
        compact_tail_tokens=compact_tail_tokens,
        max_request_seconds=max_request_seconds,
    )

    cfg = RunConfig(
        task_dir=task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=run_id,
        provider=provider,
        workers_count=workers_count,
        wall_timeout_sec=wall_timeout_sec,
        max_total_tokens=max_total_tokens,
        allow_internet=allow_internet,
        host_user_fallback=host_user_fallback,
        host_task_policy_path=policy_path,
        compact_threshold_tokens=compact_threshold,
        compact_tail_tokens=compact_tail_tokens,
        native_bin_dir=Path(args.native_bin_dir).resolve(),
        cold_start_barrier_timeout_sec=args.cold_start_barrier_timeout_sec,
        resume=is_resume,
        skip_verifier=args.skip_verifier,
        repo_root=repo_meta.repo_root,
        git_commit_short=repo_meta.git_commit_short,
        git_dirty=repo_meta.git_dirty,
    )
    result = run_multi_worker(cfg)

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
    if args.json:
        print(json.dumps(out_payload, separators=(",", ":"), ensure_ascii=False))
    else:
        print(json.dumps(out_payload, indent=2, ensure_ascii=False))

    return 0 if result.run_state.status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED) else 2


if __name__ == "__main__":
    raise SystemExit(main())
