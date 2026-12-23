"""BusyBox, static PF, FUSE and actual outbound requests with no model traffic."""

import json
import tempfile
from pathlib import Path

import pytest

from pf_runner.board import FreeCollabBoardService
from pf_runner.contracts import BOARD_DB_FILENAME
from pf_runner.host_loop import run_session
from pf_runner.pf_runtime import PFRuntime
from tests.test_tb4_r3_2_7_stage2_acceptance import (
    NATIVE_BUILD_DIR,
    PYTHONLESS_IMAGE,
    _assert_zero_orphan_containers_and_mounts,
    _dummy_provider,
    _final_text_msg,
    _make_dummy_spec,
    _seed_source_tree,
    _tool_call_msg,
    _ValidatingHarborAdapter,
)

pytestmark = pytest.mark.real_stack


def test_published_twins_and_filtered_stdout():
    with tempfile.TemporaryDirectory(prefix="r454-") as temp:
        root = Path(temp)
        run = root / "run"
        rpc = run / "runtime/board-rpc"
        rpc.mkdir(parents=True)
        rid = "TB4-R4-5.4-receipts-n3-PF-001"
        workers = ["w1", "w2", "w3"]
        seed = _seed_source_tree(root / "seed", {"rate": "1\n", "tax": "1\n", "note": "start\n"})
        spec = _make_dummy_spec(root, "receipts")
        board = FreeCollabBoardService(run / BOARD_DB_FILENAME, worker_ids=workers, run_id=rid)
        runtime = PFRuntime(
            run_dir=run,
            run_id=rid,
            spec=spec,
            adapter=_ValidatingHarborAdapter(spec, seed, {}),
            board=board,
            board_rpc_dir=rpc,
            allow_internet=False,
            native_bin_dir=NATIVE_BUILD_DIR,
            agent_image=PYTHONLESS_IMAGE,
            enable_shared_dir=False,
        )
        try:
            runtime.prepare(workers)
            worker = runtime.start_worker("w1")
            commands = [
                "mkdir red blue",
                "cat rate rate > red/checksum.elf",
                "cat tax tax > blue/checksum.elf",
                "pf publish -m build red/checksum.elf blue/checksum.elf",
                "echo 2 > rate; echo one > note; pf publish note -m one > /tmp/saved",
                "cat /tmp/saved /tmp/saved",
                "echo two > note; pf publish note -m two | head -1",
                "echo three > note; pf publish note -m three | cat; "
                "echo 2 > tax; echo four > note; pf publish note -m four",
                "echo five > note; pf publish note -m five",
                "pf status --all",
            ]
            results = []
            states = []

            def transport(provider, session, body, obs):
                messages = json.loads(body)["messages"]
                if messages[-1]["role"] == "tool":
                    results.append(json.loads(messages[-1]["content"]))
                    states.append(
                        [
                            tuple(row)
                            for row in worker.tool_store.db.execute(
                                "SELECT event_id, delivery_state FROM pf_stale_notice_events WHERE cmd='publish' ORDER BY id"
                            )
                        ]
                    )
                more = len(results) < len(commands)
                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls" if more else "stop",
                    usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                )
                return _tool_call_msg(f"cmd{len(results)}", commands[len(results)]) if more else _final_text_msg("done")

            run_session(
                root / "session",
                _dummy_provider(),
                worker.workspace,
                "check inputs",
                transport=transport,
                wait=lambda _: None,
            )
            assert all(r["exit_code"] == 0 and not r["truncated"] for r in results)
            out = [r["output"] for r in results]
            assert out[4] == "" and len(out[6].splitlines()) == 1 and "STALE" not in out[6]
            assert len(out[5].encode()) == results[5]["bytes"]
            assert out[5].count("from rate@") == 2 and out[5].count("published:") == 2
            eid = states[4][0][0]
            assert states[4] == states[5] == states[6] == [(eid, "generated")]
            assert out[7].count("red/checksum.elf") == out[7].count("blue/checksum.elf") == 1
            assert "from rate@" in out[7] and "from tax@" in out[7]
            assert states[7][0][0] == eid != states[7][1][0]
            assert [state for _, state in states[7]] == ["selected_for_request"] * 2
            assert [state for _, state in states[8]] == ["delivered", "delivered", "suppressed_dedup"]
            assert "STALE" not in out[8] and "from rate@" in out[9] and "from tax@" in out[9]
        finally:
            runtime.close()
            board.close()
        _assert_zero_orphan_containers_and_mounts(rid, run)
