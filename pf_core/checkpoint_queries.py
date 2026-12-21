"""Authorized tree operations shared by local and socket dispatchers."""

from __future__ import annotations

import difflib
import json
import logging
import os
import stat
from collections.abc import Callable, Sequence
from typing import Any

from .checkpoints import TRACKED, Access, Checkpoints, Entry, Features, Tree, _ref, capture, error, snapshot
from .current import current
from .history import HistoryError
from .policy import REPO_POLICY_RELPATH
from .queries import parse_file_ref
from .store import Store

DEFAULT_FIELDS = ("ref", "scope", "event", "coverage", "alias")
FIELDS = (*DEFAULT_FIELDS, "label", "digest", "created_ns", "paths")
logger = logging.getLogger(__name__)


def escaped(path: str) -> str:
    if not path.isprintable() or '"' in path or "\\" in path:
        return json.dumps(path, ensure_ascii=False)
    return path


def _path(raw: str, cwd: str, *trees: Tree, allow_root: bool = False) -> str:
    try:
        path, version, _ = parse_file_ref(raw, cwd=cwd, allow_root=allow_root)
    except (ValueError, OSError) as exc:
        raise error("outside_workspace") from exc
    if version is not None:
        raise error("conflicting_reference")
    # Check traversed components before normalization can erase a link/.. pair.
    literal = raw.removeprefix("literal:")
    parts = [] if literal.startswith("/") or cwd in (None, ".", "") else cwd.strip("/").split("/")
    segments = literal.split("/")
    for segment in segments[:-1]:
        if segment in ("", "."):
            continue
        if segment == "..":
            if parts:
                parts.pop()
            continue
        parts.append(segment)
        for tree in trees:
            ancestor = tree.entries.get("/".join(parts))
            if ancestor and stat.S_ISLNK(ancestor.mode):
                raise error("intermediate_symlink")
    return path


def _change(store: Store, path: str, a: Entry | None, b: Entry | None, stat_only: bool) -> dict | None:
    # Even an unchanged or mode-only comparison must fail on a corrupt object.
    # A shared content address in the same tier only needs one verified read.
    old = a.data(store) if a and stat.S_ISREG(a.mode) else b""
    new = b""
    if b and stat.S_ISREG(b.mode):
        same = a and stat.S_ISREG(a.mode) and (a.tier, a.size, a.sha256) == (b.tier, b.size, b.sha256)
        new = old if same else None if b.pending_digest_only else b.data(store)
    if a and b and (a.mode, a.size, a.sha256, a.target) == (b.mode, b.size, b.sha256, b.target):
        return None
    changes = []
    result = {"path": path, "changes": changes}
    if not a or not b:
        changes.append("added" if b else "deleted")
    elif stat.S_IFMT(a.mode) != stat.S_IFMT(b.mode):
        changes.append("type")
    if a and b and stat.S_IMODE(a.mode) != stat.S_IMODE(b.mode):
        changes.append("mode")
    for key, e in (("before", a), ("after", b)):
        if e:
            result[key] = oct(e.mode)
            if e.target is not None:
                result[key + "_target"] = os.fsdecode(e.target)
    if a and b and a.target != b.target:
        changes.append("link")
    if ((a and stat.S_ISREG(a.mode)) or (b and stat.S_ISREG(b.mode))) and (not a or not b or a.sha256 != b.sha256):
        try:
            if new is None or b"\0" in old or b"\0" in new:
                raise ValueError
            left, right = old.decode(), new.decode()
        except ValueError:
            changes.append("binary")
        else:
            changes.append("text")
            if not stat_only:
                lines = difflib.unified_diff(left.splitlines(True), right.splitlines(True), "before", "after")
                result["diff"] = "".join(
                    line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines
                )
    return result


class CheckpointQueries:
    def __init__(self, store: Store, session: str, boundary: Any, features: Features, context: Callable[[], Access]):
        self.store = store
        self.session = session
        self.boundary = boundary
        self.features = features
        self.context = context
        self.repo = Checkpoints(store)

    def save(self, key: str, label: str | None) -> dict:
        if not self.features.manual:
            raise error()
        ref = capture(self.store, self.session, self.boundary, key=key, manual=True, label=label)
        return {"ref": ref, "scope": "private", "coverage": "tracked"}

    def listing(self, event: str | None, limit: int, cursor: int, fields: Sequence[str]) -> dict:
        with self.store.read_transaction():
            rows = self.repo.visible(self.session, self.context(), self.features.manual, self.features.read, event)
            result = {"total": len(rows)}
            items = []
            for r in rows[cursor : cursor + limit]:
                row = dict(
                    ref=_ref(r),
                    scope="private" if r["owner"] else "team",
                    event=r["event"],
                    coverage="tracked" if r["event"] == "manual" else "exact",
                    alias="cp:prev" if r["prev"] else None,
                    label=r["label"],
                    digest=r["digest"],
                    created_ns=r["created_ns"],
                )
                if "paths" in fields:
                    row["paths"] = list(self.repo.prepared(r["event_key"]).entries)
                items.append({k: row[k] for k in fields})
            if items:
                result["checkpoints"] = items
            if cursor + limit < len(rows):
                result.update(truncated=True, next_cursor=cursor + limit)
            return result

    def resolve(self, ref: int | str, access: Access) -> Tree:
        tree = self.repo.resolve(ref, self.session, access, self.features)
        logger.info("PF tree read session=%s requested=%s resolved=%s", self.session, ref, tree.ref)
        return tree

    def cat(self, ref: str, raw: str, cwd: str) -> tuple[str, bytes]:
        with self.store.cas_ingest_guard(), self.store.read_transaction():
            tree = self.resolve(ref, self.context())
            path = _path(raw, cwd, tree)
            entry = tree.entries.get(path)
            if not entry:
                raise error("path_missing")
            if stat.S_ISLNK(entry.mode):
                raise error("is_symlink")
            return tree.ref, entry.data(self.store)

    def diff(self, left: int | str, right: int | str, paths: list[str], cwd: str, stat_only: bool) -> dict:
        access = self.context()
        with self.store.cas_ingest_guard():  # noqa: SIM117
            # Lease protects even a now-unlinked current object until its bytes are copied.
            with current(self.store, self.session, self.boundary if right == "current" else None) as pending:
                a = self.resolve(left, access)
                if right == "current":
                    rows = {r["path"]: r for r in self.store.snapshot(self.session)}
                    rows.update(pending)
                    b = snapshot(self.store, [r for r in rows.values() if r["mode"]], "current")
                else:
                    b = self.resolve(right, access)
                if (a.policy != b.policy and TRACKED not in (a.policy, b.policy)) or (
                    a.policy == b.policy and a.excluded != b.excluded
                ):
                    raise error("incomparable_scope")
                exclude = a.excluded or b.excluded
                scopes = {_path(p, cwd, a, b, allow_root=True) for p in paths}
                selected = scopes - {"/"}
                whole_tree = not scopes or "/" in scopes
                if exclude and any(p.split("/", 1)[0] == exclude for p in selected):
                    raise error("incomparable_scope")
                # The side where a path is absent must actually cover it. Reconstruct
                # scratch rules from the pinned policy bytes, never from today's draft.
                policies = {}

                def check_absence(tree: Tree, other: Entry) -> None:
                    if tree.policy != TRACKED:
                        return
                    if tree.ref not in policies:
                        config = tree.entries.get(REPO_POLICY_RELPATH)
                        raw = config.data(self.store) if config and stat.S_ISREG(config.mode) else None
                        policies[tree.ref] = self.store.resolve_policy_for_draft_toml(raw)
                    if policies[tree.ref].is_untracked(other.path, mode=other.mode):
                        raise error("incomparable_scope")

                items = []
                for path in sorted(a.entries.keys() | b.entries.keys()):
                    if exclude and path.split("/", 1)[0] == exclude:
                        continue
                    if not whole_tree and not any(path == p or path.startswith(p + "/") for p in selected):
                        continue
                    if path not in a.entries:
                        check_absence(a, b.entries[path])
                    elif path not in b.entries:
                        check_absence(b, a.entries[path])
                    item = _change(self.store, path, a.entries.get(path), b.entries.get(path), stat_only)
                    if item:
                        item.update(
                            action="add" if path not in a.entries else "delete" if path not in b.entries else "modify",
                            kind=next((c for c in ("text", "binary", "link") if c in item["changes"]), "metadata"),
                            complete=True,
                        )
                        for key, tree in (("left", a), ("right", b)):
                            e = tree.entries.get(path)
                            item[key] = dict(
                                ref=tree.ref,
                                state="absent" if not e else "pending" if tree is b and path in pending else "readable",
                                mode=e.mode if e else None,
                            )
                        items.append(item)
                if selected and any(
                    not any(k == p or k.startswith(p + "/") for k in a.entries.keys() | b.entries.keys())
                    for p in selected
                ):
                    raise HistoryError("path_missing", "Path absent in both trees.")
                return {
                    "from": a.ref,
                    "to": b.ref,
                    "scope": [a.policy, b.policy],
                    "excluded": [exclude] if exclude else [],
                    "items": items,
                    "complete": True,
                }


def render_diff_scope(result: dict) -> str:
    if result["scope"][0] == result["scope"][1]:
        return ""
    return f"scope: tracked intersection ({' / '.join(result['scope'])}); excluded: {', '.join(result['excluded']) or 'none'}\n"


def render_diff(result: dict, names: bool) -> str:
    if names:
        return "".join(escaped(change["path"]) + "\n" for change in result["items"])
    lines = []
    for change in result["items"]:
        path = escaped(change["path"])
        lines.append(
            f"{path} ({', '.join(change['changes'])}) {change.get('before', '-')} -> {change.get('after', '-')}"
        )
        if "before_target" in change or "after_target" in change:
            lines.append(
                f"link: {escaped(change.get('before_target', '-'))} -> {escaped(change.get('after_target', '-'))}"
            )
        if change.get("diff"):
            lines.append(change["diff"].rstrip("\n"))
    if not result["items"]:
        lines.append("diff: 0 changes")
    return render_diff_scope(result) + "\n".join(lines) + "\n"
