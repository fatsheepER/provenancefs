"""Structured parser for Harbor verifier outputs (`reward.json`, `reward.txt`, `ctrf.json`, `reward-details.json`)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pf_runner.contracts import OutcomeMetrics


@dataclass(frozen=True, slots=True)
class CtrfTestCase:
    """Single test or criterion entry parsed from CTRF JSON."""

    name: str
    status: str
    duration_ms: float | None = None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Unified verifier result compatible with `pf_runner.contracts.OutcomeMetrics`."""

    reward: float | None
    verified: bool
    exit_code: int
    timed_out: bool = False
    ctrf_passed: int = 0
    ctrf_failed: int = 0
    ctrf_skipped: int = 0
    ctrf_pending: int = 0
    ctrf_other: int = 0
    ctrf_total: int = 0
    ctrf_tests: tuple[CtrfTestCase, ...] = ()
    reward_details: dict[str, Any] = field(default_factory=dict)
    reward_source: str | None = None
    verifier_stdout: str = ""
    verifier_stderr: str = ""
    duration_ms: int = 0
    artifacts_extracted: tuple[dict[str, Any], ...] = ()
    log_dir: Path | None = None

    def to_outcome_metrics(self, *, cap_reached: bool = False) -> OutcomeMetrics:
        """Convert to canonical Group 1 `OutcomeMetrics` for `summary.json`."""
        return OutcomeMetrics(
            reward=self.reward,
            verified=self.verified,
            cap_reached=cap_reached,
            ctrf_passed=self.ctrf_passed,
            ctrf_failed=self.ctrf_failed,
            ctrf_skipped=self.ctrf_skipped,
            ctrf_total=self.ctrf_total,
            reward_details=dict(self.reward_details),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "verified": self.verified,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "ctrf_passed": self.ctrf_passed,
            "ctrf_failed": self.ctrf_failed,
            "ctrf_skipped": self.ctrf_skipped,
            "ctrf_pending": self.ctrf_pending,
            "ctrf_other": self.ctrf_other,
            "ctrf_total": self.ctrf_total,
            "ctrf_tests": [t.to_dict() for t in self.ctrf_tests],
            "reward_details": dict(self.reward_details),
            "reward_source": self.reward_source,
            "duration_ms": self.duration_ms,
            "artifacts_extracted": list(self.artifacts_extracted),
            "log_dir": str(self.log_dir) if self.log_dir else None,
        }


def _try_parse_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _parse_reward_json(path: Path) -> tuple[float | None, dict[str, Any]]:
    if not path.is_file():
        return None, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, {}

    if isinstance(data, dict):
        reward = _try_parse_float(data.get("reward"))
        if reward is None and len(data) == 1:
            reward = _try_parse_float(next(iter(data.values())))
        return reward, data
    return _try_parse_float(data), {}


def _parse_reward_txt(path: Path) -> float | None:
    if not path.is_file():
        return None
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            val = _try_parse_float(line)
            if val is not None:
                return val
    except OSError:
        return None
    return None


def _parse_reward_details(path: Path) -> tuple[float | None, dict[str, Any]]:
    if not path.is_file():
        return None, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, {}
    if not isinstance(data, dict):
        return None, {}

    reward_val: float | None = None
    raw_reward = data.get("reward")
    if isinstance(raw_reward, dict):
        for key in ("value", "score", "reward"):
            reward_val = _try_parse_float(raw_reward.get(key))
            if reward_val is not None:
                break
    else:
        reward_val = _try_parse_float(raw_reward)
    return reward_val, data


def _parse_ctrf(log_dir: Path) -> tuple[int, int, int, int, int, int, tuple[CtrfTestCase, ...]]:
    ctrf_path = log_dir / "ctrf.json"
    if not ctrf_path.is_file():
        candidates = sorted(log_dir.glob("ctrf*.json"))
        if not candidates:
            return 0, 0, 0, 0, 0, 0, ()
        ctrf_path = candidates[-1]

    try:
        data = json.loads(ctrf_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0, 0, 0, 0, 0, 0, ()

    if not isinstance(data, dict):
        return 0, 0, 0, 0, 0, 0, ()

    results = data.get("results") if isinstance(data.get("results"), dict) else data
    raw_tests = results.get("tests") if isinstance(results.get("tests"), list) else []

    tests: list[CtrfTestCase] = []
    for item in raw_tests:
        if not isinstance(item, dict):
            continue
        dur = _try_parse_float(item.get("duration"))
        tests.append(
            CtrfTestCase(
                name=str(item.get("name", "")),
                status=str(item.get("status", "other")).lower(),
                duration_ms=dur,
                message=str(item.get("message") or item.get("trace") or ""),
            )
        )

    summary = results.get("summary") if isinstance(results.get("summary"), dict) else {}
    if summary and int(summary.get("tests", 0)) > 0:
        total = int(summary.get("tests", len(tests)))
        passed = int(summary.get("passed", 0))
        failed = int(summary.get("failed", 0))
        skipped = int(summary.get("skipped", 0))
        pending = int(summary.get("pending", 0))
        other = int(summary.get("other", 0))
    else:
        passed = sum(1 for t in tests if t.status == "passed")
        failed = sum(1 for t in tests if t.status == "failed")
        skipped = sum(1 for t in tests if t.status == "skipped")
        pending = sum(1 for t in tests if t.status == "pending")
        other = sum(1 for t in tests if t.status not in ("passed", "failed", "skipped", "pending"))
        total = len(tests)

    return passed, failed, skipped, pending, other, total, tuple(tests)


def parse_verifier_logs(
    log_dir: Path,
    *,
    exit_code: int = 0,
    timed_out: bool = False,
    stdout: str = "",
    stderr: str = "",
    duration_ms: int = 0,
    artifacts_extracted: Sequence[dict[str, Any]] = (),
) -> VerificationResult:
    """Parse `/logs/verifier/{reward.json,reward.txt,ctrf.json,reward-details.json}`."""
    reward_json_val, reward_json_dict = _parse_reward_json(log_dir / "reward.json")
    reward_txt_val = _parse_reward_txt(log_dir / "reward.txt")
    details_val, details_dict = _parse_reward_details(log_dir / "reward-details.json")

    reward: float | None = None
    reward_source: str | None = None
    if reward_json_val is not None:
        reward = reward_json_val
        reward_source = "reward.json"
    elif reward_txt_val is not None:
        reward = reward_txt_val
        reward_source = "reward.txt"
    elif details_val is not None:
        reward = details_val
        reward_source = "reward-details.json"

    reward_details: dict[str, Any] = {}
    if details_dict:
        reward_details = details_dict
    elif reward_json_dict:
        reward_details = reward_json_dict

    passed, failed, skipped, pending, other, total, tests = _parse_ctrf(log_dir)

    verified = (reward is not None) and (not timed_out)
    return VerificationResult(
        reward=reward,
        verified=verified,
        exit_code=exit_code,
        timed_out=timed_out,
        ctrf_passed=passed,
        ctrf_failed=failed,
        ctrf_skipped=skipped,
        ctrf_pending=pending,
        ctrf_other=other,
        ctrf_total=total,
        ctrf_tests=tests,
        reward_details=reward_details,
        reward_source=reward_source,
        verifier_stdout=stdout,
        verifier_stderr=stderr,
        duration_ms=duration_ms,
        artifacts_extracted=tuple(dict(a) for a in artifacts_extracted),
        log_dir=log_dir,
    )
