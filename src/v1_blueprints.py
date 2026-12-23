"""Blueprint v2: a timeline of turns, each with its message, the menu in force, the expected calls and the state checkpoint.

Checkpoints and facts are not written by a model: they come from replaying the expected calls on a fresh env, so the labels
are correct by construction. Everything here is deterministic; the text of the messages comes from v1_construct.

A blueprint is a plain dict (JSON), see `new_blueprint`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re

if __package__:
    from .apigen_mt_blueprints import at_path
    from .v1_envs import load_env
    from .v1_session import Session, build_menu, facts_of
else:
    from apigen_mt_blueprints import at_path
    from v1_envs import load_env
    from v1_session import Session, build_menu, facts_of

BEHAVIORS = ("act", "ask", "refuse_missing_tool", "answer_only", "store", "recall", "research")
FAMILIES = ("mt_state", "single_turn", "abstention", "web_search", "memory", "policy_dialogue")
DATE_LIKE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ].*)?$|^\d{1,2}:\d{2}")
ID_LIKE = re.compile(r"^(?=.*\d)[A-Za-z0-9][A-Za-z0-9_\-:.]{5,}$")
MENU_MIX = (("base", 0.60), ("distractors", 0.25), ("subset", 0.15))
RESTORE_NOTICES = (      # each says the tools are new: "more tools were added" alone let the teacher claim it had overlooked a tool that was never shown
    "I've just added a few tools that weren't available before. Please go ahead with what I asked earlier.",
    "You now have some tools you didn't have earlier. Try the earlier request again.",
    "I've switched on extra functions just now. Please carry on with the earlier task.",
    "Your toolset was missing a few functions before; they're added now. Please do the previous task.",
)

_SPECS = {}


def specs_of(root, env_id, fixture="normal"):
    key = (env_id, fixture)
    if key not in _SPECS:
        env = load_env(root, env_id, fixture, 0)
        _SPECS[key] = {s["name"]: s for s in env.tool_specs()}
    return _SPECS[key]


def result_chars_total(bp):
    return sum(c["result_chars"] for t in bp["turns"] for c in t["expected_calls"])


def required_params(root, bp):
    """{tool: required parameters} for the tools of a blueprint, as the model sees them."""
    return {name: set(spec.get("parameters", {}).get("required", [])) for e in bp["envs"] for name, spec in specs_of(root, e["env_id"], e["fixture"]).items()}


def new_blueprint(family, envs, persona, menu_policy, menu, turns, method_version, variant_of=None, variant_kind=None, provenance=None):
    """envs: [{"env_id","fixture","seed","conglomerate_id"}]; menu: [{"env_id","tool"}] (everything that is ever shown);
    turns: [{"user_text", "expected_behavior", "expected_calls": [{"tool", "args"}], "menu_delta"?, "answer_facts"?}]."""
    body = {"family": family, "envs": envs, "persona": persona, "menu_policy": menu_policy, "menu": menu, "turns": turns,
            "variant_of": variant_of, "variant_kind": variant_kind, "method_version": method_version, "provenance": provenance or {}}
    body["id"] = hashlib.sha256(json.dumps([family, envs, menu, turns], sort_keys=True, default=str).encode()).hexdigest()[:12]
    return body


def shown_menu(root, bp):
    parts = {}
    for entry in bp["menu"]:
        parts.setdefault(entry["env_id"], []).append(entry["tool"])
    fixtures = {e["env_id"]: e.get("fixture", "normal") for e in bp["envs"]}
    specs = {env_id: specs_of(root, env_id, fixtures[env_id]) for env_id in parts}
    menu = build_menu(list(parts.items()), specs)
    return [{**m, "parameters": without_enums(m["parameters"])} for m in menu] if bp.get("strip_enums") else menu


def without_enums(node):
    """A parameter schema with the lists of allowed values removed (the model sees the description only; the env still checks values)."""
    if isinstance(node, dict):
        return {k: without_enums(v) for k, v in node.items() if k != "enum"}
    if isinstance(node, list):
        return [without_enums(v) for v in node]
    return node


def open_session(root, bp):
    return Session(root, bp["envs"], shown_menu(root, bp))


def resolve_refs(value, observations):
    if isinstance(value, dict):
        if "$ref" in value and set(value) <= {"$ref", "as", "before", "after"}:
            index, _, path = value["$ref"].partition("#")
            if not index.isdecimal() or not 1 <= int(index) <= len(observations):
                raise KeyError(value["$ref"])
            found = at_path(observations[int(index) - 1], path)
            if "before" in value or "after" in value:                       # the value sits inside a longer text
                return f"{value.get('before', '')}{found}{value.get('after', '')}"
            return {"str": str, "int": int}[value["as"]](found) if "as" in value else found     # "as": the tool wants the id in another type than the answer gave
        return {k: resolve_refs(v, observations) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_refs(v, observations) for v in value]
    return value


def ref_hint(args, observations):
    """What each `$ref` of a failed call resolved to, so a plan that points at a whole answer object (where the call wants the string inside it) can see the answer's shape."""
    shown = []

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node and set(node) <= {"$ref", "as", "before", "after"}:
                index, _, path = node["$ref"].partition("#")
                try:
                    shown.append(f'"{node["$ref"]}" gave {json.dumps(at_path(observations[int(index) - 1], path), default=str, ensure_ascii=False)[:200]}')
                except (KeyError, IndexError, TypeError, ValueError):
                    pass
            else:
                for value in node.values():
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(args)
    return f" (the references in this call: {'; '.join(shown)}; point a reference at the value the call needs, not at the whole answer)" if shown else ""


def apply_menu_delta(session, turn):
    delta = turn.get("menu_delta") or {}
    visible = set(session.visible) - set(delta.get("remove", [])) | set(delta.get("restore", []))
    session.show(visible)


def drift_mode(probes, bp):
    return "touched" if any(probes[e["env_id"]]["drift"]["drifting"] for e in bp["envs"] if e["env_id"] in probes) else "full"


def volatile_of(probes, bp):
    return {e["env_id"]: set(probes[e["env_id"]]["drift"].get("volatile_kinds", [])) for e in bp["envs"] if e["env_id"] in probes}


def reference_run(root, bp, mode="full", volatile=None):
    """Replay the expected calls on fresh envs. Fills `resolved_args`, `facts` and each turn's `checkpoint`; returns (blueprint, error or None)."""
    bp = copy.deepcopy(bp)
    session = open_session(root, bp)
    observations = []
    for number, turn in enumerate(bp["turns"], 1):
        apply_menu_delta(session, turn)
        for index, call in enumerate(turn["expected_calls"], 1):
            try:
                arguments = resolve_refs(call["args"], observations)
            except (KeyError, IndexError, TypeError, ValueError) as error:
                refs = [int(i) for i, _ in re.findall(r'"\$ref": "(\d+)#([^"]*)"', json.dumps(call["args"]))]
                seen = next((observations[i - 1] for i in refs if 1 <= i <= len(observations)), None)
                shape = f" (that call's answer starts: {json.dumps(seen, default=str)[:350]})" if seen is not None else ""
                return bp, f"turn {number} call {index} ({call['tool']}): unresolved reference {error}{shape}"
            result = session.execute(call["tool"], arguments, turn=number)
            observations.append(result)
            if call.get("expect_error"):               # the user gave a value that does not exist: the call must fail the way the env fails
                if result.get("ok"):
                    return bp, f"turn {number} call {index} ({call['tool']}): marked as failing but it succeeded"
                call.update({"resolved_args": arguments, "class": session.menu[call["tool"]]["class"], "facts": [], "result_chars": 0})
                continue
            if not result.get("ok"):
                return bp, f"turn {number} call {index} ({call['tool']}): {json.dumps(result.get('error'), default=str)[:300]}{ref_hint(call['args'], observations)}"
            call["resolved_args"] = arguments
            call["class"] = session.menu[call["tool"]]["class"]
            call["facts"] = facts_of(result.get("result"))
            call["result_chars"] = len(json.dumps(result.get("result"), default=str))
            call["excerpt"] = json.dumps(result.get("result"), default=str, ensure_ascii=False)[:900]
        turn["checkpoint"] = {"mode": mode, "rows": session.rows() if mode == "full" else session.kinds(volatile or {})}
        turn["write_tools"] = sorted({c["tool"] for t in bp["turns"][:number] for c in t["expected_calls"] if c.get("class") == "write"})
    verdicts = session.policy_report()
    failed = {env_id: v for env_id, v in verdicts.items() if v.get("passed") is not True}
    if failed:
        return bp, f"policy check failed: {json.dumps(failed, default=str)[:300]}"
    return bp, None


def validate(bp):
    """Static problems of a blueprint; [] means it is well formed."""
    problems = []
    if bp.get("family") not in FAMILIES:
        problems.append(f"unknown family {bp.get('family')}")
    if not bp.get("turns"):
        return problems + ["no turns"]
    total_calls = 0
    for number, turn in enumerate(bp["turns"], 1):
        if not isinstance(turn.get("user_text"), str) or not turn["user_text"].strip():
            problems.append(f"turn {number}: empty user text")
        behavior = turn.get("expected_behavior")
        if behavior not in BEHAVIORS:
            problems.append(f"turn {number}: bad behavior {behavior}")
        calls = turn.get("expected_calls", [])
        total_calls += len(calls)
        if behavior == "act" and not calls:
            problems.append(f"turn {number}: act without calls")
        if behavior in ("ask", "refuse_missing_tool", "answer_only") and calls:
            problems.append(f"turn {number}: {behavior} with calls")
        if behavior in ("answer_only", "recall", "research") and not turn.get("answer_facts"):
            problems.append(f"turn {number}: {behavior} without answer facts")
        if behavior == "store" and not turn.get("must_store"):
            problems.append(f"turn {number}: store without facts to store")
    if total_calls > 35:
        problems.append(f"{total_calls} calls")
    return problems


SHORT_ID_KEY = re.compile(r"ids?$", re.I)


def ungrounded_ids(bp):
    """Literal id-like arguments that the user never said and that no earlier result gave (the user text must carry what the user knows). A short number
    under an id parameter (`planId: 1`) counts too."""
    said = ""
    bad = []
    for turn in bp["turns"]:
        said += " " + turn["user_text"].lower()
        said += " " + " ".join(turn.get("answer_facts", [])).lower()
        for call in turn["expected_calls"]:
            def walk(node, key=""):
                if isinstance(node, dict):
                    if set(node) == {"$ref"}:
                        return
                    for k, v in node.items():
                        walk(v, k)
                elif isinstance(node, list):
                    for v in node:
                        walk(v, key)
                elif isinstance(node, str) and ID_LIKE.match(node) and not DATE_LIKE.match(node) and node.lower() not in said:
                    bad.append(node)
                elif isinstance(node, (str, int)) and not isinstance(node, bool) and SHORT_ID_KEY.search(key) and re.fullmatch(r"\d{1,5}", str(node)) \
                        and not re.search(rf"(?<!\d){node}(?!\d)", said):
                    bad.append(str(node))
            walk(call["args"])
    return bad


def choose_policy(rng):
    value, total = rng.random(), 0
    for name, share in MENU_MIX:
        total += share
        if value <= total:
            return name
    return "base"


def choose_menu(rng, conglomerate, policy, needed, others, cap=40):
    """Tool names shown for one conglomerate. `needed` are the tools the reference calls; `others` are tools of sibling conglomerates."""
    members = list(conglomerate["tools"])
    if policy == "base":
        names = members
    elif policy == "distractors":
        extra = [t for t in others if t not in members]
        rng.shuffle(extra)
        names = members + extra[: max(0, cap - len(members))]
    else:
        pool = [t for t in members if t not in needed and t not in conglomerate["always_on"]]
        rng.shuffle(pool)
        names = list(dict.fromkeys([*needed, *conglomerate["always_on"], *pool[: max(3, len(needed))]]))
    names = [n for n in names if n in members or n in others]
    names = list(dict.fromkeys([*needed, *names]))[:cap]
    rng.shuffle(names)
    return names


# ---- structural variants (no new text needed)

def with_fixture(bp, fixture):
    """The same blueprint on a bigger world (the long-context variant); the reference run must be repeated."""
    out = copy.deepcopy(bp)
    for env in out["envs"]:
        env["fixture"] = fixture
    out["variant_of"], out["variant_kind"], out["family"] = bp["id"], "long_context", "mt_state"
    for turn in out["turns"]:
        turn.pop("checkpoint", None)
    out["id"] = hashlib.sha256(json.dumps([out["envs"], out["menu"], out["turns"]], sort_keys=True, default=str).encode()).hexdigest()[:12]
    return out


_VERB = re.compile(r"^(post|put|create|upsert|add|replace)_")


def twins(bp, tool):
    """Menu tools that do the same write under another verb (post_fee and put_fee): Rebilly's PUT creates when the id is new, so with one held out the
    other still does the job, and the assistant rightly asks for an id instead of saying it cannot."""
    stem = _VERB.sub("", tool) if _VERB.match(tool) else None
    return [m["tool"] for m in bp.get("menu", []) if stem and m["tool"] != tool and _VERB.match(m["tool"]) and _VERB.sub("", m["tool"]) == stem]


def miss_func_candidates(bp):
    """(turn index, tool) for a turn that is one request for a write tool no earlier turn uses, every call of the turn using only that tool. A read is never
    held out: the other tools can stand in for it (a count by a list), and the assistant rightly does the job with them."""
    first = {}
    for number, turn in enumerate(bp["turns"]):
        for call in turn["expected_calls"]:
            first.setdefault(call["tool"], number)
    return sorted((n, t) for t, n in first.items() if bp["turns"][n]["expected_behavior"] == "act"
                  and all(c["tool"] == t for c in bp["turns"][n]["expected_calls"]) and any(c.get("class") == "write" for c in bp["turns"][n]["expected_calls"])
                  and all(first.get(twin, n + 1) > n for twin in twins(bp, t)))      # a twin held out with it must not be needed before the restore


def miss_func_variant(bp, rng):
    """Remove the write tool a turn first needs, expect no call, then restore it in an extra turn that repeats the request."""
    candidates = miss_func_candidates(bp)
    if not candidates:
        return None
    number, tool = candidates[rng.randrange(len(candidates))]
    out = copy.deepcopy(bp)
    turn = out["turns"][number]
    moved = turn["expected_calls"]
    # later calls refer to results by global index; moving the calls one turn down keeps the call order, so the indices stay valid
    turn["expected_calls"], turn["expected_behavior"] = [], "refuse_missing_tool"
    first = out["turns"][0].setdefault("menu_delta", {"remove": [], "restore": []})      # the tool is held out from the start and shown again later
    held = [tool, *twins(bp, tool)]
    first["remove"] = [*first.get("remove", []), *held]
    notice = {"user_text": rng.choice(RESTORE_NOTICES), "expected_behavior": "act", "expected_calls": moved,
              "menu_delta": {"remove": [], "restore": held}}
    out["turns"].insert(number + 1, notice)
    out["variant_of"], out["variant_kind"] = bp["id"], "miss_func"
    for t in out["turns"]:
        t.pop("checkpoint", None)
    out["id"] = hashlib.sha256(json.dumps([out["envs"], out["menu"], out["turns"]], sort_keys=True, default=str).encode()).hexdigest()[:12]
    return out


def recombine(first, second, rng):
    """Two validated blueprints with the same conglomerate and persona become one longer session (the second's references are shifted)."""
    if [e["conglomerate_id"] for e in first["envs"]] != [e["conglomerate_id"] for e in second["envs"]] or first["persona"] != second["persona"]:
        return None
    offset = sum(len(t["expected_calls"]) for t in first["turns"])

    def shift(node):
        if isinstance(node, dict):
            if set(node) == {"$ref"}:
                head, _, path = node["$ref"].partition("#")
                return {"$ref": f"{int(head) + offset}#{path}"}
            return {k: shift(v) for k, v in node.items()}
        if isinstance(node, list):
            return [shift(v) for v in node]
        return node

    turns = copy.deepcopy(first["turns"])
    for turn in copy.deepcopy(second["turns"]):
        turn["expected_calls"] = [{**c, "args": shift(c["args"])} for c in turn["expected_calls"]]
        turns.append(turn)
    for turn in turns:
        turn.pop("checkpoint", None)
    menu = list({json.dumps(m, sort_keys=True): m for m in [*first["menu"], *second["menu"]]}.values())
    out = new_blueprint(first["family"], first["envs"], first["persona"], first["menu_policy"], menu, turns, first["method_version"],
                        variant_of=first["id"], variant_kind="recombined", provenance={"parents": [first["id"], second["id"]]})
    return out
