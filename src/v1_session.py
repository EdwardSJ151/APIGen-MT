"""A session: one or two env clones behind one tool menu, with per-turn state checkpoints and the checks that compare a model's run with the reference.

Stdlib only. Used both to build blueprints (reference execution) and to accept rollouts (the model's execution).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import datetime, timezone

if __package__:
    from .v1_envs import load_env, snapshot_rows
else:
    from v1_envs import load_env, snapshot_rows

ISO_TIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
REMOVED = "<removed>"
GENERIC_FACTS = {"ok", "true", "false", "none", "null", "success", "error", "yes", "no", "active", "enabled", "disabled"}
ABSENT = object()
FACT_FIELDS = ("id", "key", "name", "title", "status", "email", "total", "amount", "count", "code", "number", "state", "type")


TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$")


def same_instant(node):
    """A stored value with every timestamp written the same way (UTC, no zone suffix): `...T10:00:00.000Z` and `...T10:00:00.000+0000` are one
    instant, and a user who says "10 AM" cannot choose between them."""
    if isinstance(node, dict):
        return {k: same_instant(v) for k, v in node.items()}
    if isinstance(node, list):
        return [same_instant(v) for v in node]
    if isinstance(node, str) and TIMESTAMP.match(node):
        try:
            when = datetime.fromisoformat(node.replace("Z", "+00:00"))
        except ValueError:
            return node
        return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")
    return node


def product_of(env_id):
    return re.sub(r"^[a-z]\d{3}_|^[a-z]\d{2,3}_", "", env_id)


TIMESTAMP_IN_TEXT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?")


def without_closing_punctuation(node):
    """A stored value with the sentence punctuation and spaces at the end of its free-text strings (those with a space in them) removed: a period the
    user's sentence put after a description is not another state. A single word (a name, an id, a code) is left as it is."""
    if isinstance(node, dict):
        return {k: without_closing_punctuation(v) for k, v in node.items()}
    if isinstance(node, list):
        return [without_closing_punctuation(v) for v in node]
    if isinstance(node, str) and " " in node.strip():
        return node.strip().rstrip(".!?;,").rstrip()
    return node


def row_hash(row):
    """A stored row (JSON text) as a short hash, with every timestamp in it written the same way (see `same_instant`) and the closing punctuation of
    its free-text strings left out."""
    try:
        row = json.dumps(without_closing_punctuation(json.loads(row)), sort_keys=True, ensure_ascii=False)
    except json.JSONDecodeError:
        pass
    return hashlib.sha1(TIMESTAMP_IN_TEXT.sub(lambda m: same_instant(m.group(0)), row).encode()).hexdigest()[:16]


def build_menu(parts, specs_by_env):
    """parts: [(env_id, [tool names])]; the shown name is the bare tool name unless two envs share it, then `<product>_<tool>`."""
    counts = {}
    for env_id, names in parts:
        for name in names:
            counts[name] = counts.get(name, 0) + 1
    menu = []
    for env_id, names in parts:
        for name in names:
            shown = name if counts[name] == 1 else f"{product_of(env_id)}_{name}"
            spec = specs_by_env[env_id][name]
            menu.append({"name": shown, "env_id": env_id, "tool": name, "class": spec["class"],
                         "description": spec.get("description", ""), "parameters": spec.get("parameters", {"type": "object", "properties": {}})})
    return menu


def openai_tools(menu, names=None):
    wanted = set(names) if names is not None else None
    return [{"type": "function", "function": {"name": m["name"], "description": m["description"], "parameters": m["parameters"]}}
            for m in menu if wanted is None or m["name"] in wanted]


class Session:
    def __init__(self, root, entries, menu):
        """entries: [{"env_id", "fixture", "seed"}]; menu: build_menu output (the full set that can ever be shown)."""
        self.envs = {}
        for entry in entries:
            env = load_env(root, entry["env_id"], entry.get("fixture", "normal"), entry.get("seed", 0))
            if env is None:
                raise ValueError(f"{entry['env_id']} has no fixture {entry.get('fixture')}")
            self.envs[entry["env_id"]] = env
        self.menu = {m["name"]: m for m in menu}
        self.visible = set(self.menu)
        self.initial = {env_id: snapshot_rows(env.state_snapshot()) for env_id, env in self.envs.items()}
        self.calls = []

    def show(self, names):
        self.visible = set(names)

    def execute(self, name, args, turn=0):
        entry = self.menu.get(name)
        if entry is None or name not in self.visible:
            result = {"ok": False, "error": {"type": "unknown_tool", "message": f"Unknown tool {name!r}"}}
            self.calls.append({"turn": turn, "tool": name, "env_id": None, "class": None, "arguments": args, "result": result, "unknown": True})
            return result
        try:
            result = copy.deepcopy(self.envs[entry["env_id"]].execute(entry["tool"], copy.deepcopy(args)))
        except Exception as error:  # an env bug must not end the run; the call counts as failed
            result = {"ok": False, "error": {"type": "internal_error", "message": f"{type(error).__name__}: {error}"}}
        self.calls.append({"turn": turn, "tool": name, "env_id": entry["env_id"], "class": entry["class"], "arguments": args, "result": result})
        return result

    def rows(self):
        """{env_id: {"table|key": hash or None}} for every row that differs from the start (the meta block is left out)."""
        out = {}
        for env_id, env in self.envs.items():
            now = snapshot_rows(env.state_snapshot())
            before = self.initial[env_id]
            changed = {}
            for key in set(before) | set(now):
                if key[0] == "meta":
                    continue
                if before.get(key) != now.get(key):
                    changed[f"{key[0]}|{key[1]}"] = row_hash(now[key]) if key in now else REMOVED
            out[env_id] = dict(sorted(changed.items()))
        return out

    def kinds(self, volatile):
        """{env_id: {"added": {kind: n}, "removed": {kind: n}}} for rows added or removed since the start, leaving out the kinds that
        appear on their own in a drifting env (see the probe). Ids and contents are not compared: they depend on how many calls were made."""
        out = {}
        for env_id, env in self.envs.items():
            now = snapshot_rows(env.state_snapshot())
            before = self.initial[env_id]
            added, removed = {}, {}
            for key in set(now) - set(before):
                kind = (key[0] if key[0] != "docs" or "/" not in key[1] else key[1].split("/")[0])
                if key[0] != "meta" and kind not in volatile.get(env_id, ()):
                    added[kind] = added.get(kind, 0) + 1
            for key in set(before) - set(now):
                kind = (key[0] if key[0] != "docs" or "/" not in key[1] else key[1].split("/")[0])
                if key[0] != "meta" and kind not in volatile.get(env_id, ()):
                    removed[kind] = removed.get(kind, 0) + 1
            out[env_id] = {"added": dict(sorted(added.items())), "removed": dict(sorted(removed.items()))}
        return out

    def memory_text(self):
        """Everything stored in the envs (meta left out), as one lower-case text for 'was this fact stored' checks."""
        parts = []
        for env in self.envs.values():
            for table, rows in env.state_snapshot().items():
                if table != "meta":
                    parts.append(json.dumps(rows, default=str, ensure_ascii=False))
        return " ".join(parts).lower()

    def policy_report(self):
        report = {}
        for env_id, env in self.envs.items():
            trace = [{"tool": c["tool"] if c["env_id"] == env_id and c["tool"] in self.menu else c["tool"], "arguments": c["arguments"], "result": c["result"]}
                     for c in self.calls if c["env_id"] == env_id]
            for call in trace:
                call["tool"] = self.menu[call["tool"]]["tool"] if call["tool"] in self.menu else call["tool"]
            if hasattr(env, "check_policy"):
                report[env_id] = env.check_policy(trace)
        return report


def facts_of(result, limit=10):
    """Stable scalar facts of a result (ids, names, statuses, amounts), left out when they are times."""
    found = []

    def walk(node, depth=0):
        if len(found) >= limit or depth > 6:
            return
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, (dict, list)):
                    walk(value, depth + 1)
                elif isinstance(value, (str, int)) and not isinstance(value, bool) and key.lower() in FACT_FIELDS:
                    text = str(value)
                    if 3 <= len(text) <= 60 and not ISO_TIME.search(text) and text.lower() not in GENERIC_FACTS and text not in found:
                        found.append(text)
        elif isinstance(node, list):
            for item in node[:4]:
                walk(item, depth + 1)

    walk(result)
    return found[:limit]


def compare_rows(model_rows, reference_rows, mode, model_calls, reference_write_tools):
    """Reasons the model's state differs from the reference at one checkpoint ([] means it matches). `full` compares every changed row;
    `touched` (drifting envs) compares the kinds of rows added and removed, and refuses write calls the reference did not make."""
    reasons = []
    for env_id, wanted in reference_rows.items():
        got = model_rows.get(env_id, {})
        if mode == "full":
            for key in sorted(set(wanted) | set(got)):
                if wanted.get(key, ABSENT) != got.get(key, ABSENT):
                    reasons.append(f"{env_id}:{key} {'missing' if key not in got else 'unexpected' if key not in wanted else 'differs'}")
        else:
            for side in ("added", "removed"):
                for kind in sorted(set(wanted.get(side, {})) | set(got.get(side, {}))):
                    if wanted.get(side, {}).get(kind, 0) != got.get(side, {}).get(kind, 0):
                        reasons.append(f"{env_id}: {kind} rows {side}: wanted {wanted.get(side, {}).get(kind, 0)}, got {got.get(side, {}).get(kind, 0)}")
    if mode != "full":
        for call in model_calls:
            if call.get("class") == "write" and call["result"].get("ok") and call["tool"] not in reference_write_tools:
                reasons.append(f"extra write call {call['tool']}")
    return reasons[:12]


def facts_missing(model_calls, expected_calls):
    """Reference calls whose facts the model never retrieved: none of a call's facts appears in any result of the model's calls of the turn. The model may
    read the same thing with other arguments or with another tool that does the same job, so one fact found anywhere is enough."""
    blob = " ".join(json.dumps(c["result"], default=str, ensure_ascii=False) for c in model_calls if c["result"].get("ok"))
    missing = []
    for call in expected_calls:
        if call.get("facts") and not any(fact in blob for fact in call["facts"]):
            missing.append(f"{call['tool']}:{call['facts'][0]}")
    return missing[:12]
