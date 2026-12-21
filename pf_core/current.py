"""Snapshot the owning view before opening a reader transaction on the host."""

import base64
import hashlib
import stat
from contextlib import contextmanager

from .contracts import Tier
from .history import HistoryError
from .policy import REPO_POLICY_RELPATH


def view_request(view, session, *, paths=(), raw=False, note=None):
    if session != view.session:
        raise HistoryError("invalid_session", "Wrong workspace owner")
    with view._lock:
        entries = view._cmd.entries if view._cmd else {}
        dirty = {d.live_path: d for d in view._dirty.values() if d.live_path}
        if note:
            from .queries import FileQueries

            path, message = note
            result = {}

            def bind():
                result.update(FileQueries(view.store, session)._bind_note(path, message))

            if path in entries:
                if not entries[path].mode:
                    raise HistoryError("deleted", "Target has been deleted")
                view._materialize_for_note(path, bind)
                return result
            if path in dirty:
                view._freeze_inode(dirty[path].inode, bind=bind)
                return result
            return FileQueries(view.store, session).note("literal:" + path, message)
        rows = {}
        if not entries and not dirty:
            return {}
        policy = view.store.resolve_policy(session)
        if REPO_POLICY_RELPATH in entries:
            e = entries[REPO_POLICY_RELPATH]
            policy = view.store.resolve_policy_for_draft_toml(
                view._cmd_entry_bytes(e) if stat.S_ISREG(e.mode) else None
            )
        for path in sorted(entries.keys() | dirty.keys()):
            if paths and not any(k == "/" or path == k or path.startswith(k + "/") for k in paths):
                continue
            entry = entries.get(path)
            obj = entry or dirty[path]
            mode = entry.mode if entry else obj.base_mode
            size = obj.size if mode and not stat.S_ISDIR(mode) else 0
            tier = Tier.SOURCE
            data = None
            sha = None
            if stat.S_ISREG(mode) or stat.S_ISLNK(mode):
                if stat.S_ISLNK(mode):
                    data = entry.symlink_target
                    if data is None:
                        data = view.store.read_version_bytes(entry.clean_source["id"])
                    size = len(data)
                elif (
                    entry
                    and entry.clean_source
                    and not entry.content_dirty
                    and not raw
                    and entry.clean_source["tier"] == Tier.ARTIFACT
                ):
                    tier = Tier.ARTIFACT
                    sha = entry.clean_source["sha256"]
                elif obj.staging_fp is not None and not raw:
                    obj.staging_fp.flush()
                    tier = policy.classify_file(path, obj.staging_path, mode=mode).tier
                    if tier == Tier.ARTIFACT:
                        with obj.staging_path.open("rb") as source:
                            sha = hashlib.file_digest(source, "sha256").hexdigest()
                            if source.tell() != size:
                                raise HistoryError("incomplete", "Pending staging size mismatch")
                if sha is None:
                    if data is None:
                        data = view._cmd_entry_bytes(entry) if entry else view._dirty_read(obj, 0, size)
                        tier = policy.classify_content(path, data, mode=mode).tier
                    if len(data) != size:
                        raise HistoryError("incomplete", "Pending content changed")
                    sha = hashlib.sha256(data).hexdigest()
            if tier == Tier.SCRATCH:
                tier = Tier.ARTIFACT
            rows[path] = dict(
                path=path,
                mode=mode,
                tier=int(tier),
                size=size,
                sha256=sha,
                pending=True,
                command_id=view._cmd.command_id if entry else None,
                first_write=(entry.first_write_ns or entry.write_ts_ns) if entry else obj.mtime_ns,
                last_write=entry.write_ts_ns if entry else obj.mtime_ns,
                pruned=not mode and not view._path_exists_at_basis(path),
                data=base64.b64encode(data).decode() if data is not None else None,
            )
        return rows


def request(boundary, session, **params):
    view = getattr(boundary, "_view", boundary)
    if hasattr(view, "_cmd"):
        return view_request(view, session, **params)
    mounted = getattr(boundary, "_mounted", boundary)
    if hasattr(mounted, "current_workspace"):
        try:
            return mounted.current_workspace(session, **params)
        except (OSError, RuntimeError, KeyError) as exc:
            raise HistoryError("incomplete", f"Current workspace unavailable: {exc}") from exc
    sock = getattr(mounted, "control_sock", getattr(boundary, "_sock_path", None))
    if not sock:
        return None
    from .mount import send_control_request

    resp = send_control_request(sock, dict(op="current", session=session, params=params))
    if not resp.get("ok"):
        raise HistoryError("incomplete", resp.get("error", "Workspace unavailable"))
    return resp["result"]


@contextmanager
def current(store, session, boundary, paths=(), *, raw=False):
    # A commit between sampling the mount and pinning SQLite invalidates the pair.
    # Never wait on the daemon while holding a database transaction.
    db = store.db
    before = db.execute("PRAGMA data_version").fetchone()[0], store._write_epoch
    rows = request(boundary, session, paths=list(paths), raw=raw) or {}
    for row in rows.values():
        if row["data"] is not None:
            row["data"] = base64.b64decode(row["data"], validate=True)
    with store.read_transaction():
        store.session(session)
        if before != (db.execute("PRAGMA data_version").fetchone()[0], store._write_epoch):
            raise HistoryError("incomplete", "Workspace changed during capture. Retry.")
        yield rows
