"""CLI entrypoint for inspecting Harbor tasks, verifying trunks, and running official Oracle checks."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.spec import DEFAULT_NETWORK_POLICY, VALID_NETWORK_POLICIES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pf_plugins.harbor",
        description="Self-contained Harbor benchmark adapter CLI (TB 4.0 & Multi-step-SWE).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Parse and print task.toml + Dockerfile metadata as JSON.")
    p_inspect.add_argument("task_dir", type=Path, help="Path to Harbor task directory.")

    p_verify = sub.add_parser("verify", help="Verify a single trunk workspace in a clean separate verifier container.")
    p_verify.add_argument("task_dir", type=Path, help="Path to Harbor task directory.")
    p_verify.add_argument("trunk_dir", type=Path, help="Path to host trunk workspace directory.")
    p_verify.add_argument("--log-dir", type=Path, default=None, help="Host directory for verifier outputs.")
    p_verify.add_argument(
        "--step-name",
        "--step",
        dest="step_name",
        default=None,
        help="Optional Multi-step-SWE step name.",
    )
    p_verify.add_argument(
        "--network-policy",
        choices=VALID_NETWORK_POLICIES,
        default=DEFAULT_NETWORK_POLICY,
        help="Container network policy: task (default, honor task.toml), none (offline), or public.",
    )
    p_verify.add_argument(
        "--allow-internet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicit override to enable (--allow-internet) or disable (--no-allow-internet) verifier network.",
    )
    p_verify.add_argument("--rebuild", action="store_true", help="Force rebuild of verifier image.")

    p_oracle = sub.add_parser(
        "oracle",
        help="Run official solution/solve.sh (single-step or cumulative multi-step) + separate verifier.",
    )
    p_oracle.add_argument("task_dir", type=Path, help="Path to Harbor task directory.")
    p_oracle.add_argument(
        "--output-dir",
        "--work-dir",
        dest="output_dir",
        type=Path,
        default=None,
        help="Host directory to store workspace, step snapshots, verifier logs, and oracle_report.json.",
    )
    p_oracle.add_argument("--report-json", type=Path, default=None, help="Optional path to write structured JSON report.")
    p_oracle.add_argument(
        "--network-policy",
        choices=VALID_NETWORK_POLICIES,
        default=DEFAULT_NETWORK_POLICY,
        help="Container network policy: task (default, honor task.toml), none (offline), or public.",
    )
    p_oracle.add_argument(
        "--allow-internet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicit override to enable/disable network for BOTH agent and verifier containers.",
    )
    p_oracle.add_argument(
        "--agent-allow-internet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicit override to enable/disable network for the agent container (wins over --allow-internet).",
    )
    p_oracle.add_argument(
        "--verifier-allow-internet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicit override to enable/disable network for the verifier container (wins over --allow-internet).",
    )
    p_oracle.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap on the number of steps to execute for multi-step tasks.",
    )
    p_oracle.add_argument("--rebuild", action="store_true", help="Force rebuild of agent & verifier images.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    adapter = HarborAdapter()

    if args.command == "inspect":
        spec = adapter.load_task(args.task_dir)
        print(json.dumps(spec.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "verify":
        spec = adapter.load_task(args.task_dir)
        result = adapter.verify_workspace(
            spec,
            args.trunk_dir,
            log_dir=args.log_dir,
            step_name=args.step_name,
            network_policy=args.network_policy,
            allow_internet=args.allow_internet,
            rebuild=args.rebuild,
        )
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0 if result.verified else 1

    if args.command == "oracle":
        spec = adapter.load_task(args.task_dir)
        if spec.is_multi_step:
            multi_res = adapter.run_multi_step_oracle(
                spec,
                output_dir=args.output_dir,
                network_policy=args.network_policy,
                allow_internet=args.allow_internet,
                agent_allow_internet=args.agent_allow_internet,
                verifier_allow_internet=args.verifier_allow_internet,
                max_steps=args.max_steps,
                rebuild=args.rebuild,
            )
            payload = multi_res.to_dict()
            if args.report_json is not None:
                args.report_json.parent.mkdir(parents=True, exist_ok=True)
                args.report_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            if args.max_steps is not None and multi_res.completed_steps < multi_res.total_steps:
                ok = len(multi_res.steps) > 0 and all(
                    step.passed and step.solve_result.exit_code == 0 for step in multi_res.steps
                )
            else:
                ok = bool(
                    multi_res.full_chain_pass is True
                    and all(step.solve_result.exit_code == 0 for step in multi_res.steps)
                )
            return 0 if ok else 1

        oracle_res = adapter.run_oracle(
            spec,
            work_dir=args.output_dir,
            network_policy=args.network_policy,
            allow_internet=args.allow_internet,
            agent_allow_internet=args.agent_allow_internet,
            verifier_allow_internet=args.verifier_allow_internet,
            rebuild=args.rebuild,
        )
        payload = oracle_res.to_dict()
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        ok = oracle_res.solve_result.exit_code == 0 and oracle_res.verification.reward == 1.0
        return 0 if ok else 1

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
