"""Real Docker integration tests: rs-archive-clone anti-cheat & TB4 Oracle 1.0 scoring."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from pf_plugins.harbor import HarborAdapter
from pf_runner.contracts import (
    DOCKER_LABEL_ARM,
    DOCKER_LABEL_RUN_ID,
    DOCKER_LABEL_SESSION_ID,
    DOCKER_LABEL_WORKER_ID,
    Arm,
)

TB4_TASKS_ROOT = Path("/home/feiyang/codes/terminal-bench/tasks")


def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(["docker", "info"], capture_output=True, check=False)
    return proc.returncode == 0


pytestmark = [
    pytest.mark.real_stack,
    pytest.mark.skipif(not _docker_available(), reason="Docker daemon not available"),
    pytest.mark.skipif(not TB4_TASKS_ROOT.is_dir(), reason="terminal-bench repo not present"),
]


def test_rs_archive_clone_native_user_and_anti_cheat(tmp_path: Path) -> None:
    """Verify native USER agent (10001), execute-only anti-cheat binary, network=none, labels, and host fallback."""
    adapter = HarborAdapter()
    spec = adapter.load_task(TB4_TASKS_ROOT / "rs-archive-clone")
    trunk = tmp_path / "trunk"

    seed = adapter.extract_seed_workspace(spec, trunk)
    assert seed.runtime_info.uid == 10001
    assert seed.runtime_info.username == "agent"
    assert any(p.path == "/app/artifacts/archive-tool" for p in seed.runtime_info.protected_paths)
    assert any(m.target == "/app/artifacts" and m.read_only for m in seed.anti_cheat_mounts)
    # Seed workspace on host must NOT contain the unreadable execute-only binary itself.
    assert not (trunk / "artifacts" / "archive-tool").exists()

    with adapter.start_agent_container(
        spec,
        trunk,
        allow_internet=False,
        run_id="TB4-R1-1.4-PF-001",
        arm=Arm.PF,
        worker_id="w1",
        session_id="s1",
        image=seed.image,
        runtime_info=seed.runtime_info,
    ) as ctr:
        # 1. Native USER agent (uid 10001) honored by default.
        assert ctr.exec("id -u").stdout.strip() == "10001"
        assert ctr.exec("whoami").stdout.strip() == "agent"

        # 2. Anti-cheat execute-only binary: reading fails with Permission denied, executing succeeds.
        cat_res = ctr.exec("cat /app/artifacts/archive-tool")
        assert cat_res.exit_code != 0
        assert "permission denied" in cat_res.stderr.lower()

        help_res = ctr.exec("/app/artifacts/archive-tool --help")
        assert help_res.exit_code == 0
        assert help_res.stdout.strip() != ""

        # 3. Protected directory is mounted read-only.
        tamper_res = ctr.exec("touch /app/artifacts/tamper")
        assert tamper_res.exit_code != 0

        # 4. Agent can write deliverables inside /app and they persist in host trunk.
        write_res = ctr.exec("printf '#!/bin/sh\\necho ok\\n' > /app/archive-clone && chmod +x /app/archive-clone")
        assert write_res.exit_code == 0
        assert (trunk / "archive-clone").is_file()

        # 5. Standard ProvenanceFS Docker labels and --network=none verified via docker inspect.
        inspect_proc = subprocess.run(
            ["docker", "inspect", ctr.name],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(inspect_proc.stdout)[0]
        labels = info["Config"]["Labels"]
        assert labels[DOCKER_LABEL_RUN_ID] == "TB4-R1-1.4-PF-001"
        assert labels[DOCKER_LABEL_ARM] == "pf"
        assert labels[DOCKER_LABEL_WORKER_ID] == "w1"
        assert labels[DOCKER_LABEL_SESSION_ID] == "s1"
        assert info["HostConfig"]["NetworkMode"] == "none"

    # 6. Explicit `--user <host_uid>` fallback mode also works cleanly.
    with adapter.start_agent_container(
        spec,
        trunk,
        host_user_fallback=True,
        image=seed.image,
        runtime_info=seed.runtime_info,
    ) as fallback_ctr:
        assert fallback_ctr.exec("id -u").stdout.strip() == str(os.getuid())


@pytest.mark.skipif(
    os.environ.get("PF_RUN_SLOW_ORACLE") != "1",
    reason="slow 10x determinism oracle (~6 min); set PF_RUN_SLOW_ORACLE=1 to run",
)
def test_wal_recovery_ordering_oracle_reward_1(tmp_path: Path) -> None:
    """Run official Oracle solve.sh + separate clean verifier on wal-recovery-ordering (reward == 1.0)."""
    adapter = HarborAdapter()
    spec = adapter.load_task(TB4_TASKS_ROOT / "wal-recovery-ordering")

    oracle_res = adapter.run_oracle(spec, work_dir=tmp_path / "wal_oracle", allow_internet=False)
    assert oracle_res.solve_result.exit_code == 0, oracle_res.solve_result.stderr
    assert oracle_res.verification.verified is True
    assert oracle_res.verification.reward == 1.0
    assert oracle_res.verification.ctrf_total >= 25
    assert oracle_res.verification.ctrf_passed == oracle_res.verification.ctrf_total
    assert oracle_res.verification.ctrf_failed == 0

    outcome = oracle_res.verification.to_outcome_metrics()
    assert outcome.reward == 1.0
    assert outcome.verified is True
    assert outcome.ctrf_passed >= 25


def test_biped_contact_dynamics_nop_scores_zero(tmp_path: Path) -> None:
    """Verify unmodified seed workspace scores 0.0 (proves separate verifier is not a no-op)."""
    adapter = HarborAdapter()
    spec = adapter.load_task(TB4_TASKS_ROOT / "biped-contact-dynamics")
    trunk = tmp_path / "nop_trunk"
    adapter.extract_seed_workspace(spec, trunk)

    ver = adapter.verify_workspace(spec, trunk, log_dir=tmp_path / "nop_logs", allow_internet=False)
    assert ver.verified is True
    assert ver.reward == 0.0
    assert ver.ctrf_failed > 0


def test_biped_contact_dynamics_oracle_reward_1(tmp_path: Path) -> None:
    """Run official Oracle solve.sh + separate clean verifier on biped-contact-dynamics (reward == 1.0)."""
    adapter = HarborAdapter()
    spec = adapter.load_task(TB4_TASKS_ROOT / "biped-contact-dynamics")

    oracle_res = adapter.run_oracle(spec, work_dir=tmp_path / "biped_oracle", allow_internet=False)
    assert oracle_res.solve_result.exit_code == 0, oracle_res.solve_result.stderr
    assert oracle_res.verification.verified is True
    assert oracle_res.verification.reward == 1.0
    assert oracle_res.verification.ctrf_total > 0
    assert oracle_res.verification.ctrf_passed == oracle_res.verification.ctrf_total
    assert oracle_res.verification.ctrf_failed == 0
    assert "reward" in oracle_res.verification.reward_details

    outcome = oracle_res.verification.to_outcome_metrics()
    assert outcome.reward == 1.0
    assert outcome.verified is True
    assert outcome.ctrf_passed == oracle_res.verification.ctrf_total
