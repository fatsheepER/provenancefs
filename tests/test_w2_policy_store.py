"""Wave 2 Stage A tests: W2-1 ([shared] contracts, PolicyEngine, policy_gen) & W2-2 (Store.shared_dir, Trunk-Global policy, seed)."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from contextlib import suppress
from pathlib import Path

import pytest

from pf_core.contracts import (
    PF_SHARED_DIR,
    PF_SHARED_DIR_ENV,
    SHARED_DIRNAME,
    STORE_REQUIRED_TABLES,
    STORE_SCHEMA_VERSION,
    PolicySource,
    Tier,
)
from pf_core.policy import (
    BUILTIN_SHARED_PATHS,
    PolicyEngine,
    PolicyLayer,
    builtin_policy_layer,
    load_pf_toml_file,
    parse_pf_toml,
    validate_shared_pattern,
)
from pf_core.publication import publish
from pf_core.store import Store
from pf_core.view import View
from pf_plugins.harbor.spec import load_task_spec
from pf_runner.policy_gen import (
    build_effective_policy_layer,
    render_effective_policy_toml,
    write_effective_policy,
)


def _make_harbor_task_and_seed(tmp_path: Path) -> tuple[Path, Path]:
    task_dir = tmp_path / "harbor-erp-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")
    (task_dir / "instruction.md").write_text(
        "Update data/erp.db, data/mes.db, and output/audit.log concurrently across workers.\n",
        encoding="utf-8",
    )
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "tests" / "test_outputs.py").write_text(
        "def test_db():\n    assert open('/app/data/erp.db', 'rb').read()\n",
        encoding="utf-8",
    )
    (task_dir / "task.toml").write_text(
        """
schema_version = "2.0"
artifacts = [
  "/app/data/erp.db",
  "/app/output/report.sql",
  "/app/output/audit.log",
]
[task]
name = "demo/shared-erp"
""",
        encoding="utf-8",
    )
    seed_dir = tmp_path / "seed"
    (seed_dir / "data").mkdir(parents=True)
    (seed_dir / "data" / "erp.db").write_bytes(b"SQLite format 3\x00seed")
    (seed_dir / "output").mkdir(parents=True)
    return task_dir, seed_dir


# ---------------------------------------------------------------------------
# 1. W2-1 Contracts & Zero Built-in Heuristics
# ---------------------------------------------------------------------------


def test_w2_1_contracts_constants_and_schema_unchanged() -> None:
    assert PF_SHARED_DIR == "/e2e_workspace/pf-shared"
    assert PF_SHARED_DIR_ENV == "PF_SHARED_DIR"
    assert SHARED_DIRNAME == "shared"

    # Zero SQLite schema or Tier enum DB value changes.
    assert STORE_SCHEMA_VERSION == "pf.store.v2"
    assert set(STORE_REQUIRED_TABLES.keys()) == {"events", "versions", "activities", "pf_dead_ends"}
    assert STORE_REQUIRED_TABLES["versions"] == frozenset({"path", "version", "tier", "sha256"})
    assert int(Tier.SOURCE) == 1
    assert int(Tier.ARTIFACT) == 2
    assert int(Tier.SCRATCH) == 3
    assert len(Tier) == 3


def test_w2_1_builtin_shared_paths_strictly_empty() -> None:
    assert BUILTIN_SHARED_PATHS == ()
    builtin = builtin_policy_layer()
    assert builtin.shared_paths == ()
    assert builtin.replace_shared_paths is False

    engine = PolicyEngine()
    assert engine.shared_patterns == ()
    assert engine.shared_dir_prefixes == ()

    # Common mutable/db/log files MUST NOT be auto-matched as [shared].
    for candidate in (
        "data/erp.db",
        "data/mes.sqlite3",
        "state.sqlite",
        "output/audit.log",
        "shared/state.json",
        "src/app.py",
    ):
        assert engine.is_shared(candidate) is False, candidate
        assert engine.classify_path(candidate).is_shared is False, candidate


# ---------------------------------------------------------------------------
# 2. W2-1 [shared] Parsing, Dangerous Pattern Rejection, Precedence & Immunity
# ---------------------------------------------------------------------------


def test_parse_pf_toml_shared_paths_include_alias_replace_and_top_level() -> None:
    layer = parse_pf_toml(
        """
shared_paths = ["top/state.db"]

[shared]
paths = ["data/erp.db", "data/mes.db"]
include = ["output/audit.log", "runtime/logs/"]
replace = true
""",
        source=PolicySource.REPO_PF_TOML,
    )
    assert layer.shared_paths == (
        "top/state.db",
        "data/erp.db",
        "data/mes.db",
        "output/audit.log",
        "runtime/logs/",
    )
    assert layer.replace_shared_paths is True

    # Single-form aliases work cleanly on their own.
    only_paths = parse_pf_toml('[shared]\npaths = ["data/erp.db"]\n', source=PolicySource.HOST_TASK)
    assert only_paths.shared_paths == ("data/erp.db",)
    assert only_paths.replace_shared_paths is False

    only_include = parse_pf_toml('[shared]\ninclude = ["data/mes.db"]\n', source=PolicySource.HOST_TASK)
    assert only_include.shared_paths == ("data/mes.db",)

    only_top = parse_pf_toml('shared_paths = ["output/audit.log"]\n', source=PolicySource.HOST_TASK)
    assert only_top.shared_paths == ("output/audit.log",)

    # Empty list with replace = true is valid (clears inherited [shared] rules).
    cleared = parse_pf_toml("[shared]\nreplace = true\npaths = []\n", source=PolicySource.REPO_PF_TOML)
    assert cleared.shared_paths == ()
    assert cleared.replace_shared_paths is True

    # Schema type errors.
    with pytest.raises(ValueError, match=r"\[shared\] must be a table"):
        parse_pf_toml('shared = "data/erp.db"\n', source=PolicySource.REPO_PF_TOML)
    with pytest.raises(ValueError, match="shared.paths"):
        parse_pf_toml('[shared]\npaths = "data/erp.db"\n', source=PolicySource.REPO_PF_TOML)
    with pytest.raises(ValueError, match="shared.include"):
        parse_pf_toml("[shared]\ninclude = 42\n", source=PolicySource.REPO_PF_TOML)
    with pytest.raises(ValueError, match="shared.replace"):
        parse_pf_toml('[shared]\nreplace = "true"\n', source=PolicySource.REPO_PF_TOML)
    with pytest.raises(ValueError, match="shared_paths"):
        parse_pf_toml('shared_paths = "data/erp.db"\n', source=PolicySource.REPO_PF_TOML)


@pytest.mark.parametrize(
    "bad_pattern",
    [
        "",
        "   ",
        "\t",
        "/",
        "//",
        ".",
        "./",
        "./.",
        "/.",
        "!",
        "!  ",
        "!/",
        "!.",
        "!./",
        "!*",
        "!**",
        "!**/*",
        "!/*",
        "!/**",
        "!./*",
        "*",
        "**",
        "**/*",
        "./*",
        "/*",
        "/**",
        "/**/*",
        "./**/*",
        "**/**",
        "..",
        "../x",
        "a/../b",
        "a/..",
        "/../etc/passwd",
        "!../x",
        "!a/../b",
        "data/\x00.db",
        "data/a\nb",
    ],
)
def test_dangerous_shared_patterns_rejected_by_parser_layer_and_validate_repo_policy(
    tmp_path: Path,
    bad_pattern: str,
) -> None:
    with pytest.raises(ValueError):
        validate_shared_pattern(bad_pattern)

    with pytest.raises(ValueError):
        PolicyLayer(source=PolicySource.REPO_PF_TOML, shared_paths=(bad_pattern,))

    # TOML basic-string escaping via json.dumps keeps all bad patterns valid TOML strings.
    toml_text = f"[shared]\npaths = [{json.dumps(bad_pattern)}]\n"
    with pytest.raises(ValueError):
        parse_pf_toml(toml_text, source=PolicySource.REPO_PF_TOML)

    # Also verify Store.validate_repo_policy surfaces a clear error message.
    if "\x00" not in bad_pattern and "\n" not in bad_pattern:
        seed_dir = tmp_path / "seed"
        seed_dir.mkdir(exist_ok=True)
        (seed_dir / "pf.toml").write_text(toml_text, encoding="utf-8")
        db_path = tmp_path / f"st_{abs(hash(bad_pattern))}" / "store.sqlite3"
        with Store.initialize(db_path, seed_dir, origin="bad-shared") as store:
            err = store.validate_repo_policy(session=None)
            assert err is not None
            assert err.startswith("invalid pf.toml:")


def test_shared_precedence_and_root_and_pf_toml_immunity(tmp_path: Path) -> None:
    toml_text = """
[tier1]
include = ["data/erp.db", "data/scratch_only.txt", "src/app.py"]

[tier2]
include = ["data/erp.db", "data/artifact_only.dat"]

[tier3]
ignore = ["data/erp.db", "data/scratch_only.txt", "cache/", "*.toml"]

[derived]
include = ["data/erp.db", "data/artifact_only.dat"]

[tests]
include = ["data/erp.db", "tests/check.py"]

[shared]
paths = ["data/erp.db", "cache/shared.db", "shared_dir/", "logs/*/", "*.toml", "pf.toml"]
"""
    engine = PolicyEngine(host_task=parse_pf_toml(toml_text, source=PolicySource.HOST_TASK))

    # [shared] beats Tier 3 [scratch], Tier 2, Tier 1, [derived], and [tests].
    dec_erp = engine.classify_path("data/erp.db")
    assert dec_erp.is_shared is True
    assert dec_erp.source == PolicySource.HOST_TASK
    assert dec_erp.reason == "shared_path"
    assert dec_erp.needs_content_check is False
    assert dec_erp.is_derived is False
    assert dec_erp.explicit_not_derived is True
    assert dec_erp.is_test_script is False

    assert engine.is_shared("data/erp.db") is True
    assert engine.is_shared("/data/erp.db") is True
    assert engine.is_scratch("data/erp.db") is False
    assert engine.is_untracked("data/erp.db") is True

    # classify_content & classify_file preserve [shared] (never demote to Tier 2 or Tier 1).
    assert engine.classify_content("data/erp.db", b"plain utf8 text").is_shared is True
    assert engine.classify_content("data/erp.db", b"\x00\xffbinary").is_shared is True
    dummy = tmp_path / "erp.db"
    dummy.write_bytes(b"hello")
    assert engine.classify_file("data/erp.db", dummy).is_shared is True

    # [shared] inside a Tier 3 directory still wins for the shared file, while sibling stays scratch.
    assert engine.is_shared("cache/shared.db") is True
    assert engine.is_scratch("cache/shared.db") is False
    assert engine.is_untracked("cache/shared.db") is True
    assert engine.is_shared("cache/ephemeral.tmp") is False
    assert engine.is_scratch("cache/ephemeral.tmp") is True
    assert engine.is_untracked("cache/ephemeral.tmp") is True

    # Remaining precedence: Tier 3 [scratch] > Tier 2 > Tier 1.
    assert engine.is_shared("data/scratch_only.txt") is False
    assert engine.is_scratch("data/scratch_only.txt") is True
    assert engine.is_untracked("data/scratch_only.txt") is True
    assert engine.classify_path("data/artifact_only.dat").tier == Tier.ARTIFACT
    assert engine.is_untracked("data/artifact_only.dat") is False
    assert engine.classify_path("src/app.py").tier == Tier.SOURCE
    assert engine.is_untracked("src/app.py") is False

    # Directory matching with both `mode=` and `is_dir=`.
    assert engine.is_shared("shared_dir", mode=stat.S_IFDIR | 0o755) is True
    assert engine.is_shared("shared_dir", stat.S_IFDIR | 0o755) is True
    assert engine.is_shared("shared_dir", is_dir=True) is True
    assert engine.is_shared("shared_dir", is_dir=False) is False
    assert engine.is_shared("shared_dir/nested/file.db") is True
    assert engine.is_scratch("shared_dir", is_dir=True) is False
    assert engine.is_untracked("shared_dir", is_dir=True) is True

    # `shared_dir_prefixes` includes literal trailing-slash dirs only (not globs or files).
    assert engine.shared_dir_prefixes == ("shared_dir",)
    assert engine.shared_patterns == (
        "data/erp.db",
        "cache/shared.db",
        "shared_dir/",
        "logs/*/",
        "*.toml",
        "pf.toml",
    )

    # Hardcoded protection: workspace root (`""` / `"/"`) and `"pf.toml"` NEVER match is_shared or is_scratch.
    for protected in ("", "/", "pf.toml", "/pf.toml"):
        assert engine.is_shared(protected) is False, protected
        assert engine.is_shared(protected, is_dir=True) is False, protected
        assert engine.is_scratch(protected) is False, protected
        assert engine.is_scratch(protected, is_dir=True) is False, protected
        assert engine.is_untracked(protected) is False, protected
        assert engine.is_untracked(protected, is_dir=True) is False, protected
    # Non-`pf.toml` `.toml` files still obey `*.toml`.
    assert engine.is_shared("other.toml") is True
    assert engine.is_scratch("other.toml") is False


def test_shared_dir_prefixes_negation_and_replace() -> None:
    host = parse_pf_toml(
        """
[shared]
paths = ["/data/shared/", "runtime/logs/", "temp_shared/", "glob/*/dir/", "data/file.db"]
""",
        source=PolicySource.HOST_TASK,
    )
    repo = parse_pf_toml(
        """
[shared]
paths = ["!temp_shared/", "runtime/logs/", "extra/out/"]
""",
        source=PolicySource.REPO_PF_TOML,
    )
    merged = PolicyEngine(host_task=host, repo_pf_toml=repo)
    assert merged.shared_dir_prefixes == ("data/shared", "runtime/logs", "extra/out")
    assert merged.is_shared("temp_shared", is_dir=True) is False
    assert merged.is_shared("temp_shared/a.txt") is False

    replaced = merged.with_repo_toml('[shared]\nreplace = true\npaths = ["only_new/"]\n')
    assert replaced.shared_patterns == ("only_new/",)
    assert replaced.shared_dir_prefixes == ("only_new",)
    assert replaced.is_shared("data/shared/x.db") is False
    assert replaced.is_shared("only_new/x.db") is True


def test_with_repo_toml_trunk_shared_layer_locks_shared_while_applying_draft_other_sections() -> None:
    host = parse_pf_toml(
        """
[shared]
paths = ["host/shared.db"]
""",
        source=PolicySource.HOST_TASK,
    )
    trunk = parse_pf_toml(
        """
[shared]
paths = ["trunk/erp.db", "trunk_dir/"]

[tier3]
ignore = ["trunk_junk/"]
""",
        source=PolicySource.REPO_PF_TOML,
    )
    draft_toml = """
[shared]
replace = true
paths = ["draft/evil.db", "draft_dir/"]

[tier3]
ignore = ["draft_scratch/"]

[tests]
include = ["probe/custom_check.py"]

[derived]
include = ["output/report.sql"]
"""
    base_engine = PolicyEngine(host_task=host)
    locked = base_engine.with_repo_toml(draft_toml, trunk_shared_layer=trunk)

    # `[shared]` stays strictly locked to HOST_TASK + trunk!
    assert locked.is_shared("host/shared.db") is True
    assert locked.is_shared("trunk/erp.db") is True
    assert locked.is_shared("trunk_dir/a.log") is True
    assert locked.shared_dir_prefixes == ("trunk_dir",)
    assert locked.is_shared("draft/evil.db") is False
    assert locked.is_shared("draft_dir/a.log") is False

    # Draft non-shared rules DO take effect!
    assert locked.is_scratch("draft_scratch/tmp.o") is True
    assert locked.is_scratch("trunk_junk/tmp.o") is False
    assert locked.is_test_script("probe/custom_check.py") is True
    assert locked.is_explicit_derived("output/report.sql") is True

    # Locking with an empty trunk layer (simulating trunk having no `pf.toml`) STILL blocks draft `[shared]`.
    empty_trunk = PolicyLayer(source=PolicySource.REPO_PF_TOML)
    locked_no_trunk = base_engine.with_repo_toml(draft_toml, trunk_shared_layer=empty_trunk)
    assert locked_no_trunk.is_shared("host/shared.db") is True
    assert locked_no_trunk.is_shared("draft/evil.db") is False
    assert locked_no_trunk.is_scratch("draft_scratch/tmp.o") is True


# ---------------------------------------------------------------------------
# 3. W2-1 Host Policy Pass-through (`pf_runner/policy_gen.py`)
# ---------------------------------------------------------------------------


def test_policy_gen_zero_shared_auto_inference_and_lossless_passthrough(tmp_path: Path) -> None:
    task_dir, seed_dir = _make_harbor_task_and_seed(tmp_path)
    spec = load_task_spec(task_dir)

    # Without operator --policy: ZERO [shared] inference despite .db/.log artifacts, seed_dir, instructions, tests!
    auto_layer, auto_derived = build_effective_policy_layer(spec, seed_dir)
    assert auto_layer.shared_paths == ()
    assert auto_layer.replace_shared_paths is False
    assert "output/report.sql" in auto_derived
    rendered_auto = render_effective_policy_toml(auto_layer, task_slug=spec.slug, workdir=spec.workdir)
    assert "[shared]" not in rendered_auto

    # With explicit operator --policy `[shared]` (`paths`, `include`, `replace = true`): lossless round-trip!
    user_policy = tmp_path / "operator_policy.toml"
    user_policy.write_text(
        """
[shared]
replace = true
paths = ["data/erp.db", "data/mes.db"]
include = ["output/audit.log", "runtime/state/"]

[tests]
include = ["tests/check.py"]
""",
        encoding="utf-8",
    )
    eff_path = write_effective_policy(
        tmp_path / "run_dir" / "effective_policy.toml",
        spec=spec,
        seed_dir=seed_dir,
        user_policy_path=user_policy,
    )
    rendered = eff_path.read_text(encoding="utf-8")
    assert "[shared]" in rendered
    assert "replace = true" in rendered

    reloaded = load_pf_toml_file(eff_path, source=PolicySource.HOST_TASK)
    assert reloaded.shared_paths == (
        "data/erp.db",
        "data/mes.db",
        "output/audit.log",
        "runtime/state/",
    )
    assert reloaded.replace_shared_paths is True
    assert reloaded.tests_include == ("tests/check.py",)

    # Operator --policy with `replace = false` (default) omits `replace = true` and preserves `paths`.
    user_policy_no_replace = tmp_path / "operator_no_replace.toml"
    user_policy_no_replace.write_text('[shared]\npaths = ["data/erp.db"]\n', encoding="utf-8")
    layer2, _ = build_effective_policy_layer(spec, seed_dir, user_policy_path=user_policy_no_replace)
    assert layer2.shared_paths == ("data/erp.db",)
    assert layer2.replace_shared_paths is False
    eff_path2 = write_effective_policy(
        tmp_path / "run_dir2" / "effective_policy.toml",
        spec=spec,
        seed_dir=seed_dir,
        user_policy_path=user_policy_no_replace,
    )
    reloaded2 = load_pf_toml_file(eff_path2, source=PolicySource.HOST_TASK)
    assert reloaded2.shared_paths == ("data/erp.db",)
    assert reloaded2.replace_shared_paths is False

    # Operator --policy with dangerous [shared] pattern fails fast.
    bad_policy = tmp_path / "bad_operator_policy.toml"
    bad_policy.write_text('[shared]\npaths = ["*"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="whole-workspace wildcard"):
        write_effective_policy(
            tmp_path / "run_dir3" / "effective_policy.toml",
            spec=spec,
            seed_dir=seed_dir,
            user_policy_path=bad_policy,
        )


# ---------------------------------------------------------------------------
# 4. W2-2 Store.shared_dir, Trunk-Global resolve_policy, resolve_policy_for_draft_toml
# ---------------------------------------------------------------------------


def _write_session_pf_toml(store: Store, session: str, content: bytes) -> None:
    """Create/update `pf.toml` in a session's unpublished draft via `View`."""
    view = View(store, session)
    try:
        with suppress(OSError):
            view.unlink("pf.toml", pid=101)
        fh = view.create("pf.toml", stat.S_IFREG | 0o644, pid=101)
        view.write(fh, content, 0, pid=101)
        view.flush(fh, pid=101)
        view.release(fh, pid=101)
    finally:
        view.destroy()


def test_store_shared_dir_and_trunk_global_policy_resolution(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed"
    (seed_dir / "src").mkdir(parents=True)
    (seed_dir / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (seed_dir / "pf.toml").write_text(
        """
[shared]
paths = ["data/trunk.db"]

[tier3]
ignore = ["trunk_tmp/"]
""",
        encoding="utf-8",
    )
    host_policy = tmp_path / "host_policy.toml"
    host_policy.write_text('[shared]\npaths = ["data/host.db"]\n', encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed_dir, origin="trunk-global", host_task_policy=host_policy) as store:
        assert store.shared_dir == store.state_dir / SHARED_DIRNAME
        assert store.shared_dir.is_dir()

        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")

        # Initial trunk policy applies to both sessions and trunk.
        for sess in (None, "w1", "w2"):
            pol = store.resolve_policy(sess)
            assert pol.is_shared("data/host.db") is True
            assert pol.is_shared("data/trunk.db") is True
            assert pol.is_shared("data/draft.db") is False
            assert pol.is_scratch("trunk_tmp/a.o") is True

        # Worker w1 edits pf.toml in an UNPUBLISHED draft trying to activate `data/draft.db` and clear trunk.
        draft_bytes = b"""
[shared]
replace = true
paths = ["data/draft.db"]

[tier3]
ignore = ["w1_draft_tmp/"]

[tests]
include = ["tests/w1_check.py"]
"""
        _write_session_pf_toml(store, "w1", draft_bytes)

        # resolve_policy("w1") applies draft [tier3]/[tests], but LOCKS [shared] to HOST_TASK + trunk!
        w1_pol = store.resolve_policy("w1")
        assert w1_pol.is_shared("data/host.db") is True
        assert w1_pol.is_shared("data/trunk.db") is True
        assert w1_pol.is_shared("data/draft.db") is False
        assert w1_pol.is_scratch("w1_draft_tmp/a.o") is True
        assert w1_pol.is_test_script("tests/w1_check.py") is True

        # resolve_policy_for_draft_toml(draft_bytes) behaves identically!
        draft_pol = store.resolve_policy_for_draft_toml(draft_bytes)
        assert draft_pol.is_shared("data/host.db") is True
        assert draft_pol.is_shared("data/trunk.db") is True
        assert draft_pol.is_shared("data/draft.db") is False
        assert draft_pol.is_scratch("w1_draft_tmp/a.o") is True
        assert draft_pol.is_test_script("tests/w1_check.py") is True

        # Deleting pf.toml in draft (`draft_bytes=None`) STILL keeps trunk's [shared] active!
        deleted_pol = store.resolve_policy_for_draft_toml(None)
        assert deleted_pol.is_shared("data/host.db") is True
        assert deleted_pol.is_shared("data/trunk.db") is True
        assert deleted_pol.is_scratch("trunk_tmp/a.o") is False

        # Invalid draft pf.toml (e.g. dangerous [shared] pattern) falls back cleanly while keeping trunk [shared].
        bad_draft = b'[shared]\npaths = ["*"]\n'
        bad_pol = store.resolve_policy_for_draft_toml(bad_draft)
        assert bad_pol.is_shared("data/host.db") is True
        assert bad_pol.is_shared("data/trunk.db") is True

        # Once w1 PUBLISHES its valid draft pf.toml to trunk, [shared] updates globally for ALL sessions!
        pub_res = publish(store, "w1", reason="publish shared policy update")
        assert pub_res.state == "published"

        for sess in (None, "w1", "w2"):
            pol_after = store.resolve_policy(sess)
            assert pol_after.is_shared("data/draft.db") is True
            assert pol_after.is_shared("data/trunk.db") is False
            assert pol_after.is_shared("data/host.db") is False  # replaced by published `replace = true`


def test_store_trunk_global_blocks_draft_shared_when_trunk_has_no_pf_toml(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed_no_toml"
    (seed_dir / "src").mkdir(parents=True)
    (seed_dir / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")

    db_path = tmp_path / "state_no_toml" / "store.sqlite3"
    with Store.initialize(db_path, seed_dir, origin="no-trunk-toml") as store:
        store.dispatch("w1", worker_id="w1")
        draft_bytes = b'[shared]\npaths = ["data/sneaky.db"]\n[tier3]\nignore = ["draft_cache/"]\n'
        _write_session_pf_toml(store, "w1", draft_bytes)

        # Trunk has NO pf.toml -> unpublished draft MUST NOT locally activate [shared]!
        pol_session = store.resolve_policy("w1")
        assert pol_session.is_shared("data/sneaky.db") is False
        assert pol_session.is_scratch("draft_cache/x") is True

        pol_draft = store.resolve_policy_for_draft_toml(draft_bytes)
        assert pol_draft.is_shared("data/sneaky.db") is False
        assert pol_draft.is_scratch("draft_cache/x") is True


# ---------------------------------------------------------------------------
# 5. W2-2 Store.initialize (seed) Materialization into Store.shared_dir
# ---------------------------------------------------------------------------


def _sqlite_paths(db_path: Path) -> tuple[set[str], set[str], set[str]]:
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        version_paths = {r[0] for r in conn.execute("SELECT path FROM versions").fetchall()}
        history_paths = {r[0] for r in conn.execute("SELECT path FROM history").fetchall()}
        node_paths = {r[0] for r in conn.execute("SELECT path FROM nodes").fetchall()}
        return version_paths, history_paths, node_paths
    finally:
        conn.close()


def _cas_files(state_dir: Path) -> list[Path]:
    cas_root = state_dir / "cas" / "sha256"
    if not cas_root.exists():
        return []
    return [p for p in cas_root.rglob("*") if p.is_file()]


def test_store_seed_materializes_shared_files_and_dirs_without_sqlite_or_cas_pollution(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed_workspace"
    (seed_dir / "data").mkdir(parents=True)
    (seed_dir / "output").mkdir(parents=True)
    (seed_dir / "shared_tree" / "nested").mkdir(parents=True)
    (seed_dir / "src").mkdir(parents=True)

    erp_bytes = b"SQLite format 3\x00\x01\x02erp-seed-payload"
    mes_bytes = b"SQLite format 3\x00\x03\x04mes-seed-payload"
    audit_bytes = b"2026-01-01 init\n"
    nested_bytes = b"\x00\x01nested-shared-blob"
    tier2_bytes = b"\x00\x02tracked-binary-artifact"

    erp_file = seed_dir / "data" / "erp.db"
    erp_file.write_bytes(erp_bytes)
    os.chmod(erp_file, 0o640)

    mes_file = seed_dir / "data" / "mes.db"
    mes_file.write_bytes(mes_bytes)
    os.chmod(mes_file, 0o600)

    (seed_dir / "data" / "schema.sql").write_text("CREATE TABLE t(id INT);\n", encoding="utf-8")

    audit_file = seed_dir / "output" / "audit.log"
    audit_file.write_bytes(audit_bytes)
    os.chmod(audit_file, 0o644)

    nested_file = seed_dir / "shared_tree" / "nested" / "state.bin"
    nested_file.write_bytes(nested_bytes)
    os.chmod(nested_file, 0o750)

    (seed_dir / "src" / "app.py").write_text("print('tracked')\n", encoding="utf-8")
    (seed_dir / "src" / "model.bin").write_bytes(tier2_bytes)

    # Repo pf.toml declares file paths, an existing shared dir, and missing trailing-slash dirs (nested + top-level).
    (seed_dir / "pf.toml").write_text(
        """
[shared]
paths = [
  "data/erp.db",
  "output/audit.log",
  "shared_tree/",
  "runtime/logs/",
  "top_shared_dir/",
]
""",
        encoding="utf-8",
    )
    # Host task policy also declares `data/mes.db`.
    host_policy = tmp_path / "host.toml"
    host_policy.write_text('[shared]\npaths = ["data/mes.db"]\n', encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed_dir, origin="seed-shared", host_task_policy=host_policy) as store:
        store.dispatch("w1", worker_id="w1")

        # 1. All matching [shared] files materialized in store.shared_dir with exact bytes & modes.
        sh_erp = store.shared_dir / "data" / "erp.db"
        assert sh_erp.is_file()
        assert sh_erp.read_bytes() == erp_bytes
        assert stat.S_IMODE(sh_erp.stat().st_mode) == 0o640

        sh_mes = store.shared_dir / "data" / "mes.db"
        assert sh_mes.is_file()
        assert sh_mes.read_bytes() == mes_bytes
        assert stat.S_IMODE(sh_mes.stat().st_mode) == 0o600

        sh_audit = store.shared_dir / "output" / "audit.log"
        assert sh_audit.is_file()
        assert sh_audit.read_bytes() == audit_bytes
        assert stat.S_IMODE(sh_audit.stat().st_mode) == 0o644

        sh_nested = store.shared_dir / "shared_tree" / "nested" / "state.bin"
        assert sh_nested.is_file()
        assert sh_nested.read_bytes() == nested_bytes
        assert stat.S_IMODE(sh_nested.stat().st_mode) == 0o750

        # 2. Trailing-slash `shared_dir_prefixes` pre-created as empty dirs inside store.shared_dir.
        assert (store.shared_dir / "runtime" / "logs").is_dir()
        assert (store.shared_dir / "top_shared_dir").is_dir()

        # 3. [shared] files and shared dirs are EXCLUDED from versions / history / nodes.
        version_paths, history_paths, node_paths = _sqlite_paths(db_path)
        for excluded in (
            "data/erp.db",
            "data/mes.db",
            "output/audit.log",
            "shared_tree",
            "shared_tree/nested",
            "shared_tree/nested/state.bin",
            "runtime/logs",
            "top_shared_dir",
        ):
            assert excluded not in version_paths, f"{excluded} leaked into versions"
            assert excluded not in history_paths, f"{excluded} leaked into history"
            assert excluded not in node_paths, f"{excluded} leaked into nodes"

        # 4. Non-shared parent directories (`data`, `output`, `runtime`) and tracked files ARE in nodes so FUSE can traverse!
        for required in ("/", "pf.toml", "data", "data/schema.sql", "output", "runtime", "src", "src/app.py", "src/model.bin"):
            assert required in version_paths, f"missing {required} in versions"
            assert required in node_paths, f"missing {required} in nodes"

        # 5. CAS contains ONLY tracked Tier 2 `src/model.bin` (1 object), ZERO [shared] binaries!
        cas_objs = _cas_files(store.state_dir)
        assert len(cas_objs) == 1
        assert cas_objs[0].read_bytes() == tier2_bytes


def test_store_seed_shared_dir_with_negated_isolated_child(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed_neg"
    (seed_dir / "data").mkdir(parents=True)
    (seed_dir / "data" / "erp.db").write_bytes(b"\x00shared-db")
    (seed_dir / "data" / "keep.py").write_text("KEEP = True\n", encoding="utf-8")
    (seed_dir / "pf.toml").write_text(
        """
[shared]
paths = ["data/", "!data/keep.py"]
""",
        encoding="utf-8",
    )

    db_path = tmp_path / "state_neg" / "store.sqlite3"
    with Store.initialize(db_path, seed_dir, origin="seed-shared-neg") as store:
        store.dispatch("w1", worker_id="w1")

        # `data/erp.db` is materialized into shared_dir; `data/keep.py` is NOT in shared_dir.
        assert (store.shared_dir / "data" / "erp.db").read_bytes() == b"\x00shared-db"
        assert not (store.shared_dir / "data" / "keep.py").exists()

        # `data/keep.py` AND its traversable parent `data` are in versions/nodes; `data/erp.db` is NOT.
        version_paths, _, node_paths = _sqlite_paths(db_path)
        assert "data" in node_paths
        assert "data/keep.py" in node_paths
        assert "data/erp.db" not in version_paths
        assert "data/erp.db" not in node_paths
        assert _cas_files(store.state_dir) == []
