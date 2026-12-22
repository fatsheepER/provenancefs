import json
import stat
from types import SimpleNamespace

import pytest

from pf_core.checkpoints import Access, Checkpoints, Features, Projection
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import RpcRequestFrame
from pf_core.history import HistoryError
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


@pytest.fixture
def project(tmp_path):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "main.py").write_text("print(1)\n")
    (seed / "go.mod").write_text("module demo")
    (seed / "empty").touch()
    (seed / "link").symlink_to("main.py")
    (seed / "dir").mkdir()
    (seed / "pf.toml").write_text('[derived]\ninclude = ["*.bin"]\n')
    with Store.initialize(tmp_path / "store.sqlite3", seed) as store:
        for m in ("w1", "w2", "w3"):
            store.dispatch(m)
        view = View(store, "w1")

        def cli(session="w1", access=None, features=None):
            access = access or Access(first=True)
            return PFCliDispatcher(
                ValidationRunner(store, session, tmp_path, boundary=view if session == "w1" else None),
                checkpoints=features,
                checkpoint_context=lambda: access,
            )

        yield SimpleNamespace(store=store, view=view, cli=cli, cp=Checkpoints(store), root=tmp_path)
        view.destroy()


def test_checkpoint_diff_relative_scopes(project):
    from tests.test_w1_cli_axi import _write_via_view

    cli = project.cli()
    assert not cli.dispatch(["checkpoint"]).exit_code
    _write_via_view(project.view, "dir/new", "inside")
    _write_via_view(project.view, "other", "outside")
    args = ["--cwd", "dir", "diff", "--from", "cp:1", "--to", "current", "--name-only"]
    for scope in (".", "./", "../dir"):
        assert cli.dispatch([*args, scope]).stdout == "dir/new\n"
    for scope in ("..", "/", "../."):
        assert cli.dispatch([*args, scope]).stdout == "dir/new\nother\n"
    for scope in ("../link/..", "../../", "missing"):
        assert cli.dispatch([*args, "/", scope]).exit_code
    digest = project.cp.prepare("delivery", session="w1", transform=Projection("exact.v1"))
    project.cp.bind("delivery", digest=digest, policy="exact.v1")
    cli = project.cli(access=project.cp.expose(("w1",), ["delivery"]))
    args = ["diff", "--from", "cp:prev", "--to", "current", "--name-only"]
    unchanged = cli.dispatch(args)
    assert unchanged.exit_code == 0 and unchanged.stdout == "" and "tracked intersection" in unchanged.stderr
    _write_via_view(project.view, "dir/new", "later")
    assert cli.dispatch(args).stdout == "dir/new\n"
    machine = cli.dispatch([*args, "--json"])
    assert json.loads(machine.stdout)["paths"] == ["dir/new"] and not machine.stderr


def test_checkpoint_manual(project):
    p = project
    c = p.cli()
    p.view.rename("main.py", "new.py", 1)
    p.view.unlink("go.mod", 1)
    p.view.metadata("new.py", 1, permissions=0o755)
    fh = p.view.create("draft.py", stat.S_IFREG | 0o644, 1)
    req = RpcRequestFrame(("checkpoint", "-m", "before"), ".", request_id="r1")
    assert c.dispatch_request(req).stdout.startswith('ref: "cp:1"')
    p.view.write(fh, b"changed", 0, 1)
    p.view.release(fh)
    assert c.dispatch_request(req).stdout.startswith('ref: "cp:1"')
    assert c.dispatch(["cat", "--at", "cp:1", "draft.py"]).stdout == ""
    assert c.dispatch(["cat", "--at", "cp:1", "new.py"]).stdout == "print(1)\n"
    assert c.dispatch(["cat", "--at", "cp:1", "go.mod"]).exit_code == 1
    result = json.loads(c.dispatch(["diff", "--from", "1", "--to", "cp:1", "--json"]).stdout)
    assert {x["path"] for x in result["items"]} == {"main.py", "go.mod", "new.py", "draft.py"}
    assert c.dispatch(["diff", "--from", "cp:1", "--to", "current", "--name-only"]).stdout == "draft.py\n"
    assert c.dispatch(["checkpoint", "-m", "before"]).exit_code == 0
    assert "total: 2" in c.dispatch(["checkpoints", "--limit", "1"]).stdout
    assert "cp:1" in c.dispatch(["checkpoints", "--limit", "1", "--cursor", "1"]).stdout
    assert p.cli("w2").dispatch(["checkpoints"]).stdout == "total: 0\n"
    assert p.cli("w2").dispatch(["cat", "--at", "cp:1", "new.py"]) == p.cli("w2").dispatch(
        ["cat", "--at", "cp:9", "new.py"]
    )
    assert c.dispatch(["checkpoints", "--event", "delivery"]).stdout == "total: 0\n"
    assert p.cli(features=Features(manual=False)).dispatch(["checkpoint"]).exit_code == 2
    assert "no_previous_delivery" in c.dispatch(["cat", "--at", "cp:prev", "new.py"]).stderr


def test_checkpoint_cpr_and_cas(project):
    p = project
    p.view.begin_command("shell")
    fh = p.view.create("out.bin", stat.S_IFREG | 0o644, 1)
    p.view.write(fh, b"\x00abc", 0, 1)
    c = p.cli()
    assert c.dispatch(["checkpoint"]).exit_code == 0
    p.view.truncate("out.bin", 0, 1, fh=fh)
    p.view.write(fh, b"new!", 0, 1)
    p.view.release(fh)
    p.view.end_command("shell")
    p.view.unlink("out.bin", 1)
    p.store.gc_cas()
    key = p.store.db.execute("SELECT event_key FROM checkpoints").fetchone()[0]
    obj = p.cp.prepared(key).entries["out.bin"]
    assert obj.tier == 2
    assert obj.data(p.store) == b"\x00abc"
    p.cp.revoke(key)
    p.store.gc_cas()
    assert not p.store.cas.contains(obj.sha256)
    assert "cp:2" in c.dispatch(["checkpoint"]).stdout


def test_checkpoint_auth_and_recovery(project):
    p = project
    members = ("w1", "w2", "w3")
    policy = Projection("export.v1")
    digest = p.cp.prepare("a", publication=1, transform=policy)
    assert p.cp.prepare("a", publication=1, transform=policy) == digest
    with pytest.raises(HistoryError):
        p.cp.bind("a", digest="bad", policy=policy.policy)
    with pytest.raises(HistoryError):
        p.cp.expose(members, ["a"])
    p.cp.bind("a", digest=digest, policy=policy.policy)
    assert "total: 0" in p.cli().dispatch(["checkpoints"]).stdout
    for _ in range(2):
        access = p.cp.expose(members, ["a"])
        for m in members:
            c = p.cli(m, access)
            assert "cp:t1" in c.dispatch(["checkpoints"]).stdout
            assert c.dispatch(["cat", "--at", "cp:prev", "main.py"]).stdout == "print(1)\n"
    p.cli().dispatch(["checkpoint"])
    gap = p.cp.expose(members, ["a", None])
    for a in (gap, access):
        assert "checkpoint_unavailable" in p.cli(access=a).dispatch(["cat", "--at", "cp:prev", "main.py"]).stderr
    assert p.cli(access=gap).dispatch(["cat", "--at", "cp:t1", "main.py"]).exit_code == 0

    with pytest.raises(HistoryError, match="event_conflict"):
        p.cp.prepare("a", session="w1", transform=policy)
    assert p.cli(access=gap).dispatch(["cat", "--at", "cp:t1", "main.py"]).exit_code == 1
    with pytest.raises(HistoryError):
        p.cp.expose(members, ["a"])
    p.cp.prepare("new", publication=1, transform=policy)
    p.cp.bind("new", digest=digest, policy=policy.policy)
    new = p.cp.expose(members, ["new"])
    assert "cp:t2" in p.cli(access=new).dispatch(["checkpoints"]).stdout


def test_checkpoint_faults(project):
    p = project
    c = p.cli()
    with pytest.raises(HistoryError):
        p.cp.prepare("q", session="w1", manual=True, max_count=0)
    p.store.db.execute(
        "CREATE TRIGGER full BEFORE INSERT ON checkpoint_entries BEGIN SELECT RAISE(ABORT,'disk full'); END"
    )
    assert c.dispatch(["checkpoint"]).exit_code == 1
    assert p.store.db.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 0
    p.store.db.execute("DROP TRIGGER full")
    assert c.dispatch(["checkpoint"]).exit_code == 0
    for path, code in [
        ("dir", "is_directory"),
        ("link", "is_symlink"),
        ("link/file", "intermediate_symlink"),
        ("missing", "path_missing"),
        ("../main.py", "outside"),
        ("main.py@v1", "tree"),
    ]:
        r = c.dispatch(["cat", "--at", "cp:1", path])
        assert r.exit_code and not r.stdout and code in r.stderr, (path, r)
    for args in (
        ["checkpoint", "--event", "delivery"],
        ["checkpoints", "--limit", "0"],
        ["checkpoints", "--fields", "owner"],
        ["diff", "--from", "cp:1", "--to", "cp:0"],
    ):
        assert c.dispatch(args).exit_code == 2
    p.store.db.execute("DELETE FROM chunks")
    r = c.dispatch(["cat", "--at", "cp:1", "main.py"])
    assert r.exit_code == 1 and not r.stdout and "integrity_error" in r.stderr
    r = c.dispatch(["diff", "--from", "cp:1", "--to", "cp:1", "main.py"])
    assert r.exit_code == 1 and "integrity_error" in r.stdout


@pytest.mark.parametrize("team", [False, True])
@pytest.mark.parametrize("extra", [False, True, "fallback"])
def test_checkpoint_real_generation(project, team, extra):
    from pf_plugins.harbor.results import VerificationResult
    from pf_runner.contracts import VERIFIER_DIRNAME, SubmissionType
    from pf_runner.delivery_checkpoints import DeliveryCheckpoints
    from pf_runner.pf_runtime import materialize_pf_session, materialize_pf_trunk
    from pf_runner.step_verification import VerifierIdentity, resolve_or_verify_step_submission
    from pf_runner.submission_audit import previous_submission

    p = project
    st = SimpleNamespace(index=1, name="01-init")
    members = ("w1", "w2", "w3") if team else ("w1",)
    root = p.root / "steps" / st.name
    bridge = DeliveryCheckpoints(
        p.store.path, "run", "task", session="" if team else "w1", features=Features(True, True)
    )
    bridge.mount = p.view
    p.view.metadata("main.py", 1, permissions=0o100)
    fh = p.view.create("unpublished", stat.S_IFREG | 0o644, 1)
    p.view.write(fh, b"before", 0, 1)

    def export(dst):
        if team:
            materialize_pf_trunk(p.store.path, dst, publication=1)
        else:
            assert bridge.frozen
            p.view.write(fh, b"after!", 0, 1)
            p.view.freeze_all()
            materialize_pf_session(p.store.path, "w1", dst, frozen=bridge.frozen)
        if extra == "fallback":
            # Even a byte-identical fallback cannot attest to a different source.
            bridge.invalidate_export(dst, OSError("fallback"))
        elif extra:
            (dst / "scratch").write_bytes(b"outside")

    out = resolve_or_verify_step_submission(
        step_root=root,
        verifier_root=root / VERIFIER_DIRNAME,
        compat_workspace_path=root / "workspace",
        run_id="run",
        task_slug="task",
        step_index=1,
        step_name=st.name,
        submission_type=SubmissionType.OFFICIAL_FINALIZED,
        verifier_identity=VerifierIdentity("image", {}, "digest"),
        export_fn=export,
        verify_fn=lambda *_: VerificationResult(verified=True, reward=0.0, exit_code=1),
        require_trunk_binding=team,
        bound_trunk_version="pub:1" if team else None,
        acceptance_epoch=1 if team else None,
        exclude_top_level_git=not team,
        delivery_checkpoint=bridge.begin,
    )
    p.view.release(fh)
    assert out.verification.reward == 0
    assert p.cli().dispatch(["checkpoints"]).stdout == "total: 0\n"
    for _ in range(2):
        bridge.activate(root.parent, [st], members)
    c = p.cli(access=bridge.context())
    if extra:
        assert c.dispatch(["cat", "--at", "cp:prev", "main.py"]).exit_code == 1
        gap = json.loads((root / "pf-checkpoints/gap.json").read_text())
        if extra == "fallback":
            assert gap["reason"] == "missing_intent"
            assert "checkpoint_event" not in json.loads((root / "submissions/001/submission.json").read_text())
        else:
            assert gap["gaps"] == {"untracked": 1}
        return
    audit = previous_submission(p.root, run_id="run", current_step=2, previous_name=st.name)
    ref = "cp:t1" if team else "cp:1"
    for m in members:
        c = p.cli(m, bridge.context())
        assert ref in c.dispatch(["checkpoints"]).stdout
        assert c.dispatch(["cat", "--at", "cp:prev", "main.py"]).stdout.encode() == audit.read("main.py")[0]
        r = c.dispatch(["cat", "--at", "cp:prev", "unpublished"])
        if team:
            assert r.exit_code == 1
        else:
            assert r.stdout == "before"
            assert audit.read("main.py")[1] == 0o500
        assert c.dispatch(["checkpoint"]).exit_code == 0
    sealed = root / "submissions/001/workspace"
    sealed.rename(root / "unmounted")
    assert c.dispatch(["cat", "--at", "cp:prev", "go.mod"]).stdout == "module demo"
    (root / "unmounted").rename(sealed)
    ptr = root / VERIFIER_DIRNAME / "current.json"
    ptr.write_text(json.dumps({**json.loads(ptr.read_text()), "active_attempt_id": 8}))
    bridge.activate(root.parent, [st], members)
    assert p.cli(access=bridge.context()).dispatch(["cat", "--at", ref, "main.py"]).exit_code == 1


def test_checkpoint_scope_change_cannot_invent_deletions(project):
    import os

    p = project
    c = p.cli()
    assert c.dispatch(["checkpoint"]).exit_code == 0
    p.view.unlink("go.mod", 1)
    fh = p.view.open("pf.toml", os.O_RDWR | os.O_TRUNC, 1)
    p.view.write(fh, b'[scratch]\nignore=["go.mod"]\n', 0, 1)
    p.view.release(fh)
    p.view.reload_policy()
    fh = p.view.create("go.mod", stat.S_IFREG | 0o644, 1)
    p.view.write(fh, b"scratch", 0, 1)
    p.view.release(fh)
    assert p.view.node("go.mod")["size"] == 7
    assert c.dispatch(["checkpoint"]).exit_code == 0
    for left, right in (("cp:1", "current"), ("cp:1", "cp:2"), ("cp:2", "cp:1")):
        res = c.dispatch(["diff", "--from", left, "--to", right, "--json"])
        assert res.exit_code == 1 and json.loads(res.stdout)["error_code"] == "incomparable_scope"


def test_checkpoint_unsafe_link_and_scope(project):
    p = project
    c = p.cli()
    assert c.dispatch(["checkpoint"]).exit_code == 0
    c.runner.at_base_runner = lambda **_: pytest.fail("unexpected command")
    assert "exact_delivery_required" in c.dispatch(["run", "--at", "cp:1", "--", "true"]).stdout
    assert c.dispatch(["run", "--check", "--at", "cp:1", "--", "true"]).exit_code == 2
    p.view.create("external", stat.S_IFLNK | 0o777, 1, b"/outside")
    digest = p.cp.prepare("delivery", session="w1", transform=Projection("exact.v1"))
    p.cp.bind("delivery", digest=digest, policy="exact.v1")
    c = p.cli(access=p.cp.expose(("w1",), ["delivery"]))
    c.runner.at_base_runner = lambda **_: pytest.fail("unexpected command")
    assert "unsafe_link" in c.dispatch(["run", "--at", "cp:prev", "--", "true"]).stdout
    assert not list(p.root.glob(".pf-replay-*"))


@pytest.mark.parametrize("boundary", ["intent", "prepared", "sealed", "receipt", "bound", "exposed"])
def test_checkpoint_restart_at_each_boundary(project, monkeypatch, boundary):
    from pf_plugins.harbor.results import VerificationResult
    from pf_runner import delivery_checkpoints as dc
    from pf_runner.contracts import VERIFIER_DIRNAME, SubmissionType
    from pf_runner.pf_runtime import materialize_pf_session
    from pf_runner.step_verification import VerifierIdentity, resolve_or_verify_step_submission

    class PowerLoss(BaseException):
        pass

    p = project
    st = SimpleNamespace(index=1, name="01-init")
    root = p.root / "steps" / st.name

    def start():
        host = dc.DeliveryCheckpoints(p.store.path, "run", "task", session="w1", features=Features(True, True))
        host.mount = p.view
        return host

    def submit(host, resume=False):
        def export(dst):
            assert host.frozen
            materialize_pf_session(p.store.path, "w1", dst, frozen=host.frozen)

        def verify(*_):
            if boundary == "sealed" and not resume:
                raise PowerLoss
            return VerificationResult(verified=True, reward=1.0, exit_code=0)

        return resolve_or_verify_step_submission(
            step_root=root,
            verifier_root=root / VERIFIER_DIRNAME,
            compat_workspace_path=root / "workspace",
            run_id="run",
            task_slug="task",
            step_index=1,
            step_name=st.name,
            submission_type=SubmissionType.OFFICIAL_FINALIZED,
            verifier_identity=VerifierIdentity("fixture", {}, "config"),
            export_fn=export,
            verify_fn=verify,
            allow_saved_reuse=resume,
            exclude_top_level_git=True,
            delivery_checkpoint=host.begin,
        )

    host = start()

    def interrupt(*args, **kwargs):
        raise PowerLoss

    with monkeypatch.context() as patch, pytest.raises(PowerLoss):
        if boundary == "intent":
            patch.setattr(dc, "capture", interrupt)
        if boundary == "prepared":
            patch.setattr(Checkpoints, "prepared", interrupt)
        submit(host)
        if boundary == "receipt":
            raise PowerLoss
        if boundary == "bound":
            patch.setattr(dc, "_atomic_write_json_fsync", interrupt)
        host.confirm(root, 1, st.name)
        host.activate(root.parent, [st], ("w1",))
        raise PowerLoss
    if boundary != "exposed":
        assert p.cli(access=host.context()).dispatch(["checkpoints"]).stdout == "total: 0\n"
    for _ in range(2):
        host = start()
        assert submit(host, True).verification is not None
        host.activate(root.parent, [st], ("w1",))
        c = p.cli(access=host.context())
        assert "cp:1" in c.dispatch(["checkpoints"]).stdout
        assert c.dispatch(["cat", "--at", "cp:prev", "main.py"]).stdout == "print(1)\n"
        assert p.store.db.execute("SELECT count(*) FROM checkpoints WHERE state!='revoked'").fetchone()[0] == 1


def test_checkpoint_team_with_diverging_drafts(project):
    from pf_core.publication import publish

    p = project
    members = ("w1", "w2", "w3")
    assert p.cli().dispatch(["checkpoints"]).stdout == "total: 0\n"
    assert not p.store.db.execute("SELECT 1 FROM sqlite_master WHERE name='checkpoints'").fetchone()
    for m in members:
        view = View(p.store, m)
        try:
            fh = view.create("shared-name.py", stat.S_IFREG | 0o600, 1)
            view.write(fh, m.encode(), 0, 1)
            view.release(fh)
            view.freeze_all()
            assert p.cli(m).dispatch(["checkpoint", "-m", f"label-{m}"]).exit_code == 0
        finally:
            view.destroy()
    policy = Projection("team.v1")
    digest = p.cp.prepare("confirmed", publication=1, transform=policy)
    publish(p.store, "w1", "advance trunk")
    assert p.store.publication_snapshot(2)
    p.cp.bind("confirmed", digest=digest, policy=policy.policy)
    access = p.cp.expose(members, ["confirmed"])
    for m in members:
        c = p.cli(m, access)
        result = json.loads(c.dispatch(["checkpoints", "--json", "--fields", "ref,label,paths"]).stdout)
        assert result["total"] == 2
        team, private = result["checkpoints"]
        assert team["ref"] == "cp:t1" and "shared-name.py" not in team["paths"]
        assert private["ref"] == "cp:1" and private["label"] == f"label-{m}"
        assert c.dispatch(["cat", "--at", "cp:1", "shared-name.py"]).stdout == m
        assert c.dispatch(["cat", "--at", "cp:prev", "shared-name.py"]).exit_code == 1


@pytest.mark.parametrize("n", [1, 3])
def test_checkpoint_feature_prompts(monkeypatch, n):
    from pf_runner.contracts import Arm
    from pf_runner.level1_prompts import build_level1_workspace_reference

    def prompt(arm=Arm.PF):
        return build_level1_workspace_reference(arm, workers_count=n)

    for key in ("CAPTURE", "READ", "MANUAL", "EXECUTE"):
        monkeypatch.delenv("PF_CHECKPOINT_" + key, raising=False)
    git, default = prompt(Arm.GIT), prompt()
    assert "git archive <ref>" in git and "(cd <tmp_dir> && <cmd>)" in git
    assert "cp:prev" not in git and "pf checkpoint" not in git
    assert "cp:prev" in default and "pf checkpoint [" in default and "pf run --at cp:prev" in default
    assert "confirmed deliveries only" in default
    assert "pf run --at PUB" in default and "--to REF|current" in default
    monkeypatch.setenv("PF_CHECKPOINT_EXECUTE", "0")
    assert "pf run --at cp:prev" not in prompt() and "cp:prev" in prompt()
    monkeypatch.setenv("PF_CHECKPOINT_MANUAL", "0")
    assert "pf checkpoint [" not in prompt() and "pf checkpoints" in prompt()
    monkeypatch.setenv("PF_CHECKPOINT_READ", "0")
    assert "cp:prev" not in prompt() and "pf checkpoints" not in prompt()
    assert "pf run --at PUB" in prompt()
    assert prompt(Arm.GIT) == git
    assert build_level1_workspace_reference(Arm.PF, workers_count=n, checkpoint_features=Features()) == default


def test_default_checkpoint_cli_help_and_overrides(project, monkeypatch):
    for key in ("CAPTURE", "READ", "MANUAL", "EXECUTE"):
        monkeypatch.delenv("PF_CHECKPOINT_" + key, raising=False)
    cli = project.cli()
    assert "pf checkpoint [" in cli.dispatch(["--help"]).stdout
    assert "pf run --at cp:prev" in cli.dispatch(["run", "--help"]).stdout
    monkeypatch.setenv("PF_CHECKPOINT_READ", "0")
    private = project.cli()
    assert "cp:prev" not in private.dispatch(["--help"]).stdout
    assert private.dispatch(["checkpoint"]).exit_code == 0
    monkeypatch.setenv("PF_CHECKPOINT_MANUAL", "0")
    assert "pf checkpoint" not in project.cli().dispatch(["--help"]).stdout


def test_resume_checkpoint_invalid_and_legacy_settings(monkeypatch, caplog):
    from pf_runner.delivery_checkpoints import resolve_checkpoint_features

    for key in ("CAPTURE", "READ", "MANUAL", "EXECUTE"):
        monkeypatch.delenv("PF_CHECKPOINT_" + key, raising=False)
    warnings = []
    off = Features(False, False, False, False)
    assert resolve_checkpoint_features(None, warnings) == Features(True, True, True, True)
    assert resolve_checkpoint_features({}, warnings) == off and not warnings
    monkeypatch.setenv("PF_CHECKPOINT_READ", "invalid-value")
    config = {"workspace_checkpoints": {"capture": "0", "read": True, "execute": 1}}
    assert resolve_checkpoint_features(config, warnings) == Features(False, True, False, False)
    assert [w.code for w in warnings] == ["workspace_checkpoints_invalid"] * 2
    assert "PF_CHECKPOINT_READ" in caplog.text and "invalid-value" not in caplog.text
    assert resolve_checkpoint_features({"workspace_checkpoints": []}, warnings) == off
