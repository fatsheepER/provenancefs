"""Host-only wire evidence. No prompts, response ids or headers in the watch projection."""

import hashlib
import json
import logging
import os
import time

from pf_runner.contracts import CACHE_OBSERVATION_VERSION

log = logging.getLogger(__name__)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def diagnostic(raw):
    if not isinstance(raw, dict):
        return {}
    return {
        k: v
        for k, v in raw.items()
        if (k in ("type", "reason", "status") and isinstance(v, str) and len(v) <= 80 and v.replace("_", "").isalnum())
        or (k.endswith("_tokens") and type(v) is int and v >= 0)
    }


def detach(payload, refs, review_input):
    """Verify the complete dispatch suffix before restoring the board carrier."""
    field = "input" if "input" in payload else "messages"
    items = list(payload[field])
    meta = refs.pop("render", {})
    clock = refs.pop("step_clock", None)
    if meta and meta.get("version") != 1:
        raise ValueError("unknown dispatch metadata")
    if meta and meta.get("timed", False) and not clock:
        raise ValueError("missing clock evidence")
    if meta.get("carrier") == "instructions" and clock:
        base = meta.get("instructions")
        if payload.get("instructions") != join_clock(base, clock):
            raise ValueError("instruction mismatch")
        if base is None:
            del payload["instructions"]
        else:
            payload["instructions"] = base
        clock = None
    if meta.get("comparison"):
        opts = payload.get("prompt_cache_options", {})
        opts.pop("comparison_response_id", None)
        if not opts:
            payload.pop("prompt_cache_options", None)
    suffix = list(refs.pop("notice_inputs", []) or [])
    if review := refs.pop("review", None):
        suffix.append(review_input(review))
    if clock:
        suffix.append(clock)
    if suffix:
        if items[-len(suffix) :] != suffix:
            raise ValueError("dispatch suffix mismatch")
        del items[-len(suffix) :]
    if not items or meta and digest(items) != meta["persistent"]:
        raise ValueError("missing persistent context")
    payload[field] = items


def join_clock(base, clock):
    return "\n\n".join([base, clock["content"]]) if base else clock["content"]


def eligible(items):
    """Responses implicit lookup positions (one-based)."""
    initial = True
    result = []
    for i, item in enumerate(items):
        developer = item.get("role") == "developer"
        initial = initial and developer
        following = items[i + 1] if i + 1 < len(items) else {}
        if (
            item.get("role") == "user"
            or initial
            and following.get("role") != "developer"
            or item.get("type") == "function_call_output"
            and following.get("type") != "function_call_output"
        ):
            result.append(i + 1)
    return result


def describe(payload, refs, identity, session):
    meta = refs["render"]
    field = "input" if "input" in payload else "messages"
    items = payload[field]
    config = {k: v for k, v in payload.items() if k != field}
    if meta["carrier"] == "instructions":
        config.pop("instructions", None)
    source = "history"
    if refs.get("notice_inputs"):
        source = "notice"
    if refs.get("review"):
        source = "review"
    if refs.get("step_clock") and items and items[-1] == refs["step_clock"] and len(items) > meta["size"]:
        source = "clock"
    implicit = (
        meta["carrier"] == "instructions"
        and config.get("prompt_cache_options", {}).get("mode", "implicit") == "implicit"
    )
    positions = eligible(items) if implicit else [len(items)]
    position = positions[-1] if positions else 0
    return dict(
        config=digest([CACHE_OBSERVATION_VERSION, identity, config, meta["carrier"]]),
        session=digest(session),
        protocol=identity.get("protocol", "chat_completions"),
        cache_mode=config.get("prompt_cache_options", {}).get("mode", "implicit" if implicit else "unknown"),
        render_version=meta.get("version", 0),
        carrier=meta["carrier"],
        boundary=source,
        position=position,
        prefix=digest(items[:position]),
        durable=meta["persistent"],
        size=meta["size"],
        template_bytes=len(json.dumps({**payload, field: []}, separators=(",", ":")).encode()),
        implicit=implicit,
        reason="cold",
        preserved=None,
    )


def compare(fact, items, prev):
    if (prev["session"], prev["config"]) != (fact["session"], fact["config"]):
        fact["reason"] = "configuration"
        return
    fact["comparable_config"] = True
    fact["previous_boundary"] = prev["boundary"]
    if fact["implicit"]:
        positions = eligible(items)
        if prev["boundary"] != "clock" and (
            not prev["position"] or prev["position"] not in positions[-21:] + positions[:1]
        ):
            fact["preserved"] = False
            if digest(items[: prev["size"]]) != prev["durable"]:
                fact["reason"] = "history_changed"
            elif prev["boundary"] in {"notice", "review"}:
                fact["reason"] = prev["boundary"]
            else:
                fact["reason"] = "ineligible"
            return
    fact["preserved"] = digest(items[: prev["position"]]) == prev["prefix"]
    if fact["preserved"]:
        fact["reason"] = "retained"
    elif digest(items[: prev["size"]]) != prev["durable"]:
        fact["reason"] = "history_changed"
    elif (
        prev["boundary"] == "clock"
        and prev["size"] == prev["position"] - 1
        and prev["implicit"]
        and prev["size"] in eligible(items)[-21:]
    ):
        fact["reason"] = "host_clock"
    else:
        fact["reason"] = prev["boundary"]


def prepare(db, payload, refs, identity, session, step):
    try:
        fact = describe(payload, refs, identity, session)
        row = db.execute(
            """SELECT a.id,a.step_index,c.fact,a.observed FROM attempts a
            LEFT JOIN cache_observations c ON c.attempt_id=a.id AND c.schema_version=?
            WHERE a.purpose='turn' AND a.status='ok' ORDER BY a.id DESC LIMIT 1""",
            (CACHE_OBSERVATION_VERSION,),
        ).fetchone()
        if row:
            if row[1] != step:
                fact["reason"] = "step"
            elif not row[2]:
                fact["reason"] = "missing"
            else:
                prev = json.loads(row[2])
                compare(fact, payload.get("input", payload.get("messages")), prev)
                if fact.get("comparable_config"):
                    fact["previous"] = row[0]
                    rid = json.loads(row[3] or "{}").get("id")
                    if (
                        fact["implicit"]
                        and isinstance(rid, str)
                        and rid
                        and os.environ.get("PF_CACHE_DIAGNOSTICS", "1") != "0"
                    ):
                        payload.setdefault("prompt_cache_options", {})["comparison_response_id"] = rid
                        refs["render"]["comparison"] = True
                        field = "input" if "input" in payload else "messages"
                        fact["template_bytes"] = len(json.dumps({**payload, field: []}, separators=(",", ":")).encode())
        return fact
    except Exception:
        log.warning("Cache observation unavailable at dispatch", exc_info=True)
        return None


def record(db, number, fact):
    if fact is None:
        return
    try:
        db.execute(
            "INSERT INTO cache_observations(attempt_id,schema_version,fact) VALUES(?,?,?)",
            (number, CACHE_OBSERVATION_VERSION, json.dumps(fact)),
        )
    except Exception:
        log.warning("Cache observation unavailable for attempt %s", number, exc_info=True)


def finish(db, number, observed):
    try:
        db.execute(
            """UPDATE cache_observations SET completed=?, model=?, tier=?,diagnostic=?
                    WHERE attempt_id=?""",
            (
                time.time(),
                observed.get("model"),
                observed.get("service_tier"),
                json.dumps(diagnostic(observed.get("prompt_cache_diagnostics"))),
                number,
            ),
        )
    except Exception:
        log.warning("Cache outcome unavailable for attempt %s", number, exc_info=True)
