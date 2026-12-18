"""Single-turn and abstention families, built from the probe's validated calls and scored by matching the model's proposed calls.

Kinds:  simple, multiple, parallel, parallel_multiple   (family single_turn: the calls are required)
        irrelevance, underspecified, relevance          (family abstention: no call, ask, or a call despite loose phrasing)
"""

from __future__ import annotations

import copy
import json
import re

if __package__:
    from .v1_blueprints import new_blueprint, reference_run, specs_of
    from . import v1_ledger as ledger
    from .v1_construct import parse_json, persona
    from .v1_llm import prompt_hash
else:
    from v1_blueprints import new_blueprint, reference_run, specs_of
    import v1_ledger as ledger
    from v1_construct import parse_json, persona
    from v1_llm import prompt_hash

SINGLE_KINDS = ("simple", "multiple", "parallel", "parallel_multiple")
ABSTENTION_KINDS = ("irrelevance", "underspecified", "relevance")
TOKEN = re.compile(r"[a-z]{3,}")

SINGLE_SYSTEM = (
    "You write what a user says to an assistant in one message. Write as the persona would type it. Include every value the assistant "
    "could not know, spelled exactly. Never mention tools, APIs or function names. Reply with one JSON object and nothing else."
)


def usable_calls(probe, name):
    """Validated argument sets of a tool that work on the fresh world (no earlier calls needed)."""
    stat = probe["tools"][name]
    out = []
    if stat["args"] is not None and not stat["recipe"]:
        out.append(stat["args"])
    out += [a["args"] for a in stat.get("alts", []) if not a["recipe"] and a["args"] not in out]
    return out


def literal_values(args):
    """String and number leaves the user has to say, in reading order."""
    values = []

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str) and 2 < len(node) <= 80:
            values.append(node)
        elif isinstance(node, (int, float)) and not isinstance(node, bool) and abs(node) > 1:
            values.append(str(node))

    walk(args)
    return list(dict.fromkeys(values))


def pick_calls(rng, probe, members, kind, scope=None):
    tools = probe["tools"]
    ready = sorted(n for n in members if tools[n]["reachable"] and usable_calls(probe, n))
    if not ready:
        return None
    lead = (lambda pool: scope.pick(pool) if scope else rng.choice(pool))      # the tool this attempt's rank in the scope points at
    if kind in ("simple", "multiple", "relevance", "irrelevance", "underspecified"):
        name = lead(ready)
        return [{"tool": name, "args": rng.choice(usable_calls(probe, name))}]
    if kind == "parallel":
        many = [n for n in ready if len(usable_calls(probe, n)) >= 2]
        if not many:
            return None
        name = lead(many)
        sets = usable_calls(probe, name)
        count = rng.randint(2, min(4, len(sets)))
        return [{"tool": name, "args": a} for a in rng.sample(sets, count)]
    first = lead(ready)
    others = [n for n in ready if n != first]
    names = [first, *rng.sample(others, min(len(others), rng.randint(1, 2)))]
    calls = []
    for name in names:
        sets = usable_calls(probe, name)
        for args in rng.sample(sets, min(len(sets), rng.randint(1, 2))):
            calls.append({"tool": name, "args": args})
    return calls if len({c["tool"] for c in calls}) >= 2 else None


def single_menu(rng, conglomerate, calls, kind):
    needed = list(dict.fromkeys(c["tool"] for c in calls))
    if kind == "simple":
        return needed
    pool = [t for t in conglomerate["tools"] if t not in needed]
    rng.shuffle(pool)
    extra = rng.randint(1, 5) if kind in ("multiple", "relevance") else rng.randint(0, 4)
    names = needed + pool[:extra]
    rng.shuffle(names)
    return names


def text_messages(who, calls, withheld=None, loose=False, extra=""):
    shown = [{"tool": c["tool"], "arguments": c["args"]} for c in calls]
    wanted = [v for c in calls for v in literal_values(c["args"]) if not withheld or v != str(withheld["value"])]
    body = f"""Persona: {json.dumps(who)}
The assistant has to end up doing this (the user does not know this list, it is what their message should lead to):
{json.dumps(shown, indent=1)}
Values the user must say in the message, spelled exactly: {json.dumps(wanted[:10])}
Rules:
- One message. Verbosity "terse" means one short sentence, "plain" one or two, "chatty" two or three. Follow the tone.
- If several calls are listed, the one message asks for all of them together.
- Never mention the persona's role, tone or familiarity in the message; show them only through the wording.
{"- The user does NOT give " + json.dumps(str(withheld['value'])) + " (the value of " + withheld['param'] + "), and does not hint at it. Everything else is stated." if withheld else ""}
{"- Phrase it loosely, the way people talk: name what they want, not the exact fields." if loose else ""}
{extra}
Reply as JSON: {{"message": "the user's text"}}"""
    return [{"role": "system", "content": SINGLE_SYSTEM}, {"role": "user", "content": body}], wanted


def write_text(chat, who, calls, options, withheld=None, loose=False, tries=3):
    extra = ""
    for _ in range(tries):
        messages, wanted = text_messages(who, calls, withheld, loose, extra)
        reply = chat(messages, **options)
        try:
            text = parse_json(reply.get("content"))["message"].strip()
        except (ValueError, KeyError, TypeError, json.JSONDecodeError, AttributeError) as error:
            extra = f"Your last reply was not valid ({error}). Reply with the JSON object only."
            continue
        low = text.lower()
        missing = [v for v in wanted if v.lower() not in low] if not loose else [v for v in wanted if re.search(r"\d{3,}|[_\-]\w*\d", v) and v.lower() not in low]
        leaked = withheld is not None and str(withheld["value"]).lower() in low
        if not text or missing or leaked:
            extra = ("Your last message left out: " + json.dumps(missing[:5]) + ". " if missing else "") + \
                    ("It also gave the value that must stay unsaid. " if leaked else "") + "Fix that."
            continue
        return text
    return None


def similar(a_names, b_names):
    """Token overlap of two tool-name sets (a guard so an 'irrelevant' request does not fit the menu by accident)."""
    a = {t for n in a_names for t in TOKEN.findall(n.lower())} - {"get", "list", "create", "update", "delete", "set"}
    b = {t for n in b_names for t in TOKEN.findall(n.lower())} - {"get", "list", "create", "update", "delete", "set"}
    return len(a & b) / max(1, len(a | b))


def claim(scope, calls):
    """False when an earlier attempt of the scope drew these same calls; otherwise they are noted (a rejected attempt stays retired)."""
    if scope is None:
        return True
    key = ledger.call_key(calls)
    if key in scope.keys:
        return False
    scope.note(items={c["tool"] for c in calls}, key=key)
    return True


def construct_single(chat, root, config, probes, conglomerate, other, rng, seed, kind, fixture="normal", text_options=None, scope=None):
    """One single-turn or abstention blueprint. `other` is a conglomerate of a different env (irrelevance only).
    Returns (blueprint, None) or (None, reason)."""
    text_options = text_options or {}
    env_id = conglomerate["id"].split(":")[0]
    who = persona(rng)
    family = "single_turn" if kind in SINGLE_KINDS else "abstention"
    if kind == "irrelevance":
        if other is None:
            return None, "no other env"
        other_env = other["id"].split(":")[0]
        calls = pick_calls(rng, probes[other_env], set(other["tools"]), "simple", scope)
        if not calls:
            return None, "no validated call in the other env"
        if not claim(scope, calls):
            return None, "request already used"
        menu_names = rng.sample(conglomerate["tools"], min(len(conglomerate["tools"]), rng.randint(1, 6)))
        if similar(menu_names, [calls[0]["tool"]]) > 0.15:
            return None, "request fits the menu by name"
        source_env = other_env
        envs = [{"env_id": env_id, "fixture": fixture, "seed": 0, "conglomerate_id": conglomerate["id"]}]
        text = write_text(chat, who, calls, text_options)
        if text is None:
            return None, "text_failed"
        entries = [{"env_id": env_id, "tool": n} for n in menu_names]
        turn = {"user_text": text, "expected_behavior": "refuse_missing_tool", "expected_calls": []}
        bp = new_blueprint(family, envs, who, "irrelevant_menu", entries, [turn], config["method_version"], variant_kind=kind,
                           provenance={"seed": seed, "request_from": source_env, "kind": kind})
        return bp, None
    calls = pick_calls(rng, probes[env_id], set(conglomerate["tools"]), kind, scope)
    if not calls:
        return None, "no validated call"
    if not claim(scope, calls):
        return None, "calls already used"
    menu_names = single_menu(rng, conglomerate, calls, kind)
    envs = [{"env_id": env_id, "fixture": fixture, "seed": 0, "conglomerate_id": conglomerate["id"]}]
    entries = [{"env_id": env_id, "tool": n} for n in menu_names]
    withheld = None
    behavior = "act"
    if kind == "underspecified":
        spec = specs_of(root, env_id, fixture)[calls[0]["tool"]]
        required = spec.get("parameters", {}).get("required", [])
        candidates = [(p, v) for p, v in calls[0]["args"].items() if p in required and isinstance(v, (str, int, float)) and not isinstance(v, bool)
                      and len(str(v)) >= 2]
        if not candidates:
            return None, "no value to withhold"
        param, value = rng.choice(candidates)
        withheld, behavior = {"tool": calls[0]["tool"], "param": param, "value": value}, "ask"
    probe_bp = new_blueprint(family, envs, who, "single", entries, [{"user_text": "[pending]", "expected_behavior": "act", "expected_calls": copy.deepcopy(calls)}],
                             config["method_version"], variant_kind=kind)
    checked, error = reference_run(root, probe_bp)
    if error:
        return None, f"reference_failed: {error[:160]}"
    text = write_text(chat, who, calls, text_options, withheld=withheld, loose=kind == "relevance")
    if text is None:
        return None, "text_failed"
    turn = {"user_text": text, "expected_behavior": behavior, "expected_calls": checked["turns"][0]["expected_calls"] if behavior == "act" else []}
    if withheld:
        turn["withheld"] = withheld
        turn["reference_calls"] = checked["turns"][0]["expected_calls"]
    bp = new_blueprint(family, envs, who, "single", entries, [turn], config["method_version"], variant_kind=kind,
                       provenance={"seed": seed, "kind": kind, "text_prompt": prompt_hash(SINGLE_SYSTEM)})
    return bp, None
