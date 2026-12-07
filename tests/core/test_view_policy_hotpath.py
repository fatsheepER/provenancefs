"""Unit tests for WP-3B FUSE View and PolicyEngine hot-path optimizations."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from pf_core import policy as policy_mod
from pf_core import view as view_mod
from pf_core.contracts import PolicySource, Tier
from pf_core.mount import Workspace
from pf_core.policy import CLASSIFY_PATH_CACHE_MAXSIZE, PolicyEngine, parse_pf_toml
from pf_core.publication import publish, sync
from pf_core.store import Store
from pf_core.view import View


def _make_store_and_view(tmp_path: Path, seed_files: dict[str, str] | None = None) -> tuple[Store, View]:
    seed = tmp_path / "seed"
    seed.mkdir()
    for rel, content in (seed_files or {"pkg/a.py": "x = 1\n", "pkg/sub1/b.py": "y = 2\n"}).items():
        p = seed / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    db = tmp_path / "state" / "store.sqlite3"
    store = Store.initialize(db, seed, origin="test-hotpath")
    store.dispatch("s1", worker_id="w1")
    return store, View(store, "s1")


def test_scratch_directory_links_is_o1_without_scandir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, view = _make_store_and_view(tmp_path)
    try:
        assert not hasattr(view, "_scratch_subdir_count")

        view.create("node_modules", stat.S_IFDIR | 0o755, pid=100)
        view.create("node_modules/pkg", stat.S_IFDIR | 0o755, pid=100)
        for sub in ("a", "b", "c"):
            view.create(f"node_modules/pkg/{sub}", stat.S_IFDIR | 0o755, pid=100)
        fh = view.create("node_modules/pkg/index.js", stat.S_IFREG | 0o644, pid=100, data=b"module.exports = 1;\n")
        view.release(fh, pid=100)

        host_pkg = store.scratch_file_path("s1", "node_modules/pkg")
        host_nm = store.scratch_file_path("s1", "node_modules")
        expected_pkg_nlink = os.lstat(host_pkg).st_nlink
        expected_nm_nlink = os.lstat(host_nm).st_nlink

        def _forbid_scandir(*args: object, **kwargs: object) -> object:
            raise AssertionError("os.scandir must not be called for scratch directory_links")

        monkeypatch.setattr(view_mod.os, "scandir", _forbid_scandir)

        row_pkg = view.node("node_modules/pkg")
        assert row_pkg["is_scratch"] is True
        assert row_pkg["st_nlink"] == expected_pkg_nlink
        assert view.directory_links("node_modules/pkg") == expected_pkg_nlink
        assert view.directory_links("node_modules") == expected_nm_nlink
        assert view.directory_links("node_modules/pkg/index.js") == 1

        # Open scratch directory handle also reports st_nlink consistently.
        dfh = view.opendir("node_modules/pkg", pid=100)
        try:
            fh_row = view.node(fh=dfh)
            assert fh_row["st_nlink"] == expected_pkg_nlink
        finally:
            view.releasedir(dfh)
    finally:
        view.destroy()
        store.close()


def test_tier12_directory_links_cache_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, view = _make_store_and_view(tmp_path)
    try:
        compute_calls = 0
        orig_compute = view._compute_tier12_dir_links

        def _counted_compute(key: str) -> int:
            nonlocal compute_calls
            compute_calls += 1
            return orig_compute(key)

        monkeypatch.setattr(view, "_compute_tier12_dir_links", _counted_compute)

        # Cold miss populates per-view cache; repeated call hits cache.
        assert view.directory_links("pkg") == 3  # '.', '..', 'sub1'
        assert compute_calls == 1
        assert view._dir_links_by_path.get("pkg") == 3

        assert view.directory_links("pkg") == 3
        assert compute_calls == 1

        # Tier 1 mkdir invalidates cache via _clear_cache().
        view.create("pkg/sub2", stat.S_IFDIR | 0o755, pid=101)
        assert "pkg" not in view._dir_links_by_path
        assert view.directory_links("pkg") == 4
        assert compute_calls == 2
        assert view.directory_links("pkg") == 4
        assert compute_calls == 2

        # Tier 1 rmdir invalidates cache via _clear_cache().
        view.unlink("pkg/sub2", pid=101, directory=True)
        assert "pkg" not in view._dir_links_by_path
        assert view.directory_links("pkg") == 3
        assert compute_calls == 3

        # Tier 3 scratch subdir inside a Tier 1 dir invalidates parent cache.
        view.create("pkg/__pycache__", stat.S_IFDIR | 0o755, pid=101)
        assert "pkg" not in view._dir_links_by_path
        assert view.directory_links("pkg") == 4
        assert compute_calls == 4
        view.unlink("pkg/__pycache__", pid=101, directory=True)
        assert "pkg" not in view._dir_links_by_path
        assert view.directory_links("pkg") == 3
        assert compute_calls == 5

        # CPR command window: read-only command hits cache; mutations inside command stay accurate.
        cid = view.begin_command("cmd-dir-links")
        assert view.directory_links("pkg") == 3
        assert compute_calls == 5
        view.create("pkg/cmd_sub", stat.S_IFDIR | 0o755, pid=101)
        assert view.directory_links("pkg") == 4
        view.unlink("pkg/cmd_sub", pid=101, directory=True)
        assert view.directory_links("pkg") == 3
        view.end_command(cid)
        assert view._dir_links_by_path == {}
        assert view.directory_links("pkg") == 3

        # Cross-session external mutation invalidates cache on next lookup via _sync_cache().
        store.dispatch("s2", worker_id="w2")
        v2 = View(store, "s2")
        try:
            v2.create("pkg/from_s2", stat.S_IFDIR | 0o755, pid=202)
            v2.freeze_all()
            pub_res = publish(store, "s2", "add pkg/from_s2")
            assert pub_res.state == "published"
            sync_res = sync(store, "s1")
            assert sync_res.state == "synced"
            assert view.directory_links("pkg") == 4
        finally:
            v2.destroy()
    finally:
        view.destroy()
        store.close()


def test_lookup_node_or_none_single_lstat_all_entry_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, view = _make_store_and_view(tmp_path)
    try:
        view.create("node_modules", stat.S_IFDIR | 0o755, pid=100)
        view.create("node_modules/sub", stat.S_IFDIR | 0o755, pid=100)
        fh = view.create("node_modules/reg.js", stat.S_IFREG | 0o644, pid=100, data=b"const a = 1;\n")
        view.release(fh, pid=100)
        view.create("node_modules/link_ok", stat.S_IFLNK | 0o777, pid=100, data=b"reg.js")
        view.create("node_modules/link_broken", stat.S_IFLNK | 0o777, pid=100, data=b"nonexistent.js")

        real_lstat = os.lstat
        real_stat = os.stat
        counts = {"lstat": 0, "stat": 0}

        def _counting_lstat(path: object, *args: object, **kwargs: object) -> os.stat_result:
            counts["lstat"] += 1
            return real_lstat(path, *args, **kwargs)  # type: ignore[arg-type]

        def _counting_stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
            counts["stat"] += 1
            return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(view_mod.os, "lstat", _counting_lstat)
        monkeypatch.setattr(os, "stat", _counting_stat)

        # Regular file
        counts["lstat"] = counts["stat"] = 0
        reg_row = view._lookup_node_or_none("node_modules/reg.js")
        assert reg_row is not None and stat.S_ISREG(reg_row["mode"]) and reg_row["is_scratch"] is True
        assert counts == {"lstat": 1, "stat": 0}

        # Directory
        counts["lstat"] = counts["stat"] = 0
        dir_row = view._lookup_node_or_none("node_modules/sub")
        assert dir_row is not None and stat.S_ISDIR(dir_row["mode"]) and dir_row["is_scratch"] is True
        assert dir_row["st_nlink"] == real_lstat(store.scratch_file_path("s1", "node_modules/sub")).st_nlink
        assert counts == {"lstat": 1, "stat": 0}

        # Valid symlink
        counts["lstat"] = counts["stat"] = 0
        lnk_row = view._lookup_node_or_none("node_modules/link_ok")
        assert lnk_row is not None and stat.S_ISLNK(lnk_row["mode"]) and lnk_row["is_scratch"] is True
        assert counts == {"lstat": 1, "stat": 0}

        # Broken symlink (must still resolve via lstat, never ENOENT)
        counts["lstat"] = counts["stat"] = 0
        broken_row = view._lookup_node_or_none("node_modules/link_broken")
        assert broken_row is not None and stat.S_ISLNK(broken_row["mode"]) and broken_row["is_scratch"] is True
        assert counts == {"lstat": 1, "stat": 0}

        # ENOENT missing path
        counts["lstat"] = counts["stat"] = 0
        missing_row = view._lookup_node_or_none("node_modules/does_not_exist.js")
        assert missing_row is None
        assert counts == {"lstat": 1, "stat": 0}

        # Tombstoned Tier 1 path inside CPR command window also uses single lstat
        cid = view.begin_command("cmd-tombstone-lstat")
        view.unlink("pkg/a.py", pid=100)
        counts["lstat"] = counts["stat"] = 0
        assert view._lookup_node_or_none("pkg/a.py") is None
        assert counts == {"lstat": 1, "stat": 0}
        view.end_command(cid)
    finally:
        view.destroy()
        store.close()


def test_policy_engine_classify_path_cache_provenance_and_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    host_layer = parse_pf_toml(
        """
[tier1]
include = ["pinned/*.txt"]

[tier2]
include = ["outputs/*.dat"]

[tier3]
ignore = ["host_junk/**", "!build/keep.o"]

[derived]
include = ["outputs/*.dat", "reports/summary.md"]
""",
        source=PolicySource.HOST_TASK,
    )
    repo_layer = parse_pf_toml(
        """
[tier2]
include = ["repo_bin/*.binout"]

[tier3]
ignore = ["repo_junk/**"]
""",
        source=PolicySource.REPO_PF_TOML,
    )
    engine = PolicyEngine(host_task=host_layer, repo_pf_toml=repo_layer)

    # Ensure single-pass pattern source attribution avoids double _layer_specs regex scans.
    def _forbid_attribute_source(*args: object, **kwargs: object) -> object:
        raise AssertionError("_attribute_source should not be re-scanned on classify_path")

    monkeypatch.setattr(engine, "_attribute_source", _forbid_attribute_source)

    # Verify provenance across BUILTIN, HOST_TASK, and REPO_PF_TOML for all tiers.
    d_builtin_t3 = engine.classify_path("node_modules/pkg/index.js")
    assert d_builtin_t3.tier == Tier.SCRATCH and d_builtin_t3.source == PolicySource.BUILTIN

    d_host_t3 = engine.classify_path("host_junk/a/b.tmp")
    assert d_host_t3.tier == Tier.SCRATCH and d_host_t3.source == PolicySource.HOST_TASK

    d_repo_t3 = engine.classify_path("repo_junk/cache.log")
    assert d_repo_t3.tier == Tier.SCRATCH and d_repo_t3.source == PolicySource.REPO_PF_TOML

    # Negation un-ignores builtin build/**/*.o
    d_neg = engine.classify_path("build/keep.o")
    assert d_neg.tier == Tier.SOURCE and d_neg.needs_content_check is True

    d_builtin_t2 = engine.classify_path("results/walk.npz")
    assert d_builtin_t2.tier == Tier.ARTIFACT and d_builtin_t2.source == PolicySource.BUILTIN

    d_host_t2 = engine.classify_path("outputs/sim.dat")
    assert d_host_t2.tier == Tier.ARTIFACT and d_host_t2.source == PolicySource.HOST_TASK and d_host_t2.is_derived is True

    d_repo_t2 = engine.classify_path("repo_bin/a.binout")
    assert d_repo_t2.tier == Tier.ARTIFACT and d_repo_t2.source == PolicySource.REPO_PF_TOML

    d_host_t1 = engine.classify_path("pinned/notes.txt")
    assert (
        d_host_t1.tier == Tier.SOURCE
        and d_host_t1.source == PolicySource.HOST_TASK
        and d_host_t1.explicit_tier1 is True
        and d_host_t1.needs_content_check is True
    )

    d_derived_t1 = engine.classify_path("reports/summary.md")
    assert d_derived_t1.tier == Tier.SOURCE and d_derived_t1.is_derived is True

    # Cache hit on equivalent normalized path and permission bits (same rel, is_dir, is_reg).
    before = engine.classify_cache_info()
    d_hit = engine.classify_path("/host_junk/a/b.tmp", mode=stat.S_IFREG | 0o755)
    after = engine.classify_cache_info()
    assert d_hit == d_host_t3
    assert after.hits == before.hits + 1
    assert after.misses == before.misses

    # Distinct file type (dir vs symlink vs regular) uses distinct cache key.
    d_dir = engine.classify_path("outputs/sim.dat", mode=stat.S_IFDIR | 0o755)
    assert d_dir.tier == Tier.SOURCE and d_dir.reason == "non_regular_metadata"
    d_lnk = engine.classify_path("outputs/sim.dat", mode=stat.S_IFLNK | 0o777)
    assert d_lnk.tier == Tier.SOURCE and d_lnk.reason == "non_regular_metadata"
    after_types = engine.classify_cache_info()
    assert after_types.misses == after.misses + 2

    # Per-instance isolation & immutability: with_repo_toml creates a fresh independent engine.
    engine2 = engine.with_repo_toml("[tier3]\nignore = ['extra_junk/**']\n")
    assert engine == engine
    assert engine != engine2
    assert hash(engine) != hash(engine2) or engine is not engine2
    assert engine2.classify_cache_info().currsize == 0
    assert engine.classify_path("extra_junk/x.txt").tier == Tier.SOURCE
    assert engine2.classify_path("extra_junk/x.txt").tier == Tier.SCRATCH
    assert engine2.classify_path("extra_junk/x.txt").source == PolicySource.REPO_PF_TOML

    # Bounded 8,192-entry LRU cap.
    cap_engine = PolicyEngine()
    assert cap_engine.classify_cache_info().maxsize == CLASSIFY_PATH_CACHE_MAXSIZE == 8192
    total = CLASSIFY_PATH_CACHE_MAXSIZE + 500
    for idx in range(total):
        dec = cap_engine.classify_path(f"src/mod_{idx:05d}.py")
        assert dec.tier == Tier.SOURCE
    info = cap_engine.classify_cache_info()
    assert info.currsize == 8192
    assert info.misses == total
    assert info.hits == 0

    # Most recent entry is a cache hit; oldest evicted entry is a miss but stays accurate.
    assert cap_engine.classify_path(f"src/mod_{total - 1:05d}.py").tier == Tier.SOURCE
    info_hit = cap_engine.classify_cache_info()
    assert info_hit.hits == 1
    assert info_hit.misses == total
    assert info_hit.currsize == 8192

    assert cap_engine.classify_path("src/mod_00000.py").tier == Tier.SOURCE
    info_evicted = cap_engine.classify_cache_info()
    assert info_evicted.hits == 1
    assert info_evicted.misses == total + 1
    assert info_evicted.currsize == 8192

    # Verify policy module-level helper still works with replace=true rules.
    replace_layer = parse_pf_toml(
        "[tier3]\nreplace = true\nignore = ['only_this/**']\n",
        source=PolicySource.HOST_TASK,
    )
    replace_engine = PolicyEngine(host_task=replace_layer)
    assert replace_engine.classify_path("node_modules/a.js").tier == Tier.SOURCE
    d_only = replace_engine.classify_path("only_this/a.js")
    assert d_only.tier == Tier.SCRATCH and d_only.source == PolicySource.HOST_TASK
    assert policy_mod.CLASSIFY_PATH_CACHE_MAXSIZE == 8192


def test_mount_fuse_timeouts_remain_zero(tmp_path: Path) -> None:
    store, view = _make_store_and_view(tmp_path)
    try:
        ws = Workspace(view, os.getuid(), os.getgid())
        cfg = SimpleNamespace(
            nullpath_ok=False,
            hard_remove=False,
            use_ino=False,
            kernel_cache=True,
            auto_cache=True,
            attr_timeout=99,
            entry_timeout=99,
            negative_timeout=99,
        )
        ws.init_with_config(None, cfg)
        assert cfg.attr_timeout == 0
        assert cfg.entry_timeout == 0
        assert cfg.negative_timeout == 0
    finally:
        view.destroy()
        store.close()
