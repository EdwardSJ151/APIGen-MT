"""Blueprint construction, evidence first: sample a context, let the teacher plan calls against real examples, execute them,
repair on feedback, then write the user's messages from the grounded calls.

The teacher never writes a label: checkpoints and facts come from replaying the plan (v1_blueprints.reference_run).
"""

from __future__ import annotations

import copy
import json
import re

if __package__:
    from . import v1_docs
    from .v1_deps import CONTENT_KEYS, instantiate, kinds_in, merge, render
    from .v1_blueprints import ID_LIKE, choose_menu, choose_policy, miss_func_candidates, new_blueprint, reference_run, required_params, result_chars_total, specs_of, ungrounded_ids, validate
    from .v1_envs import load_env, run_step
    from .v1_llm import prompt_hash
    from .v1_probe import Pool, stems
    from .v1_session import build_menu
else:
    import v1_docs
    from v1_deps import CONTENT_KEYS, instantiate, kinds_in, merge, render
    from v1_blueprints import ID_LIKE, choose_menu, choose_policy, miss_func_candidates, new_blueprint, reference_run, required_params, result_chars_total, specs_of, ungrounded_ids, validate
    from v1_envs import load_env, run_step
    from v1_llm import prompt_hash
    from v1_probe import Pool, stems
    from v1_session import build_menu

ROLES = ("office manager", "freelance designer", "operations lead", "small shop owner", "support agent", "project coordinator",
         "bookkeeper", "team lead", "student assistant", "field technician", "community volunteer", "product analyst")
TONES = ("brisk", "polite", "casual", "formal", "rushed", "relaxed")
VERBOSITY = ("terse", "terse", "plain", "plain", "chatty")
FAMILIARITY = ("knows names but not ids", "knows names but not ids", "keeps a few ids at hand", "has the ids copied from a spreadsheet")
DEPTHS = ((2, 3, 0.25), (4, 6, 0.45), (7, 9, 0.30))
REPAIR_ROUNDS = 3


def persona(rng):
    return {"role": rng.choice(ROLES), "tone": rng.choice(TONES), "verbosity": rng.choice(VERBOSITY), "familiarity": rng.choice(FAMILIARITY)}


def target_calls(rng):
    value, total = rng.random(), 0.0
    for low, high, share in DEPTHS:
        total += share
        if value <= total:
            return rng.randint(low, high)
    return 3


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.M)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    depth = 0
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object")


def suggest_path(rng, probe, members, wanted, large=None, scope=None):
    """A walk over verified edges inside the menu that has about `wanted` reachable calls. `large`: tools whose answers are big on the
    skewed fixture; a long-context blueprint starts from one of them."""
    successors = {}
    for edge in probe["edges"]:
        if edge["from"] in members and edge["to"] in members and edge["from"] != edge["to"]:
            successors.setdefault(edge["from"], set()).add(edge["to"])
    tools = probe["tools"]
    starts = sorted(set(successors) & {n for n in members if tools[n]["class"] == "read"}) or sorted(members)
    big = sorted(n for n in (large or ()) if n in members)
    path = [scope.pick(big or starts) if scope else rng.choice(big or starts)]
    while len(path) < wanted:
        options = sorted(successors.get(path[-1], set()) - set(path))
        if not options:
            break
        writes = [o for o in options if tools[o]["class"] == "write"]
        path.append(rng.choice(writes if writes and rng.random() < 0.6 else options))
    if not any(tools[n]["class"] == "write" for n in path):
        writes = sorted(n for n in members if tools[n]["class"] == "write")
        if writes:
            path.append(rng.choice(writes))
    return path[: max(wanted, 1)]


def anchors(rng, probe, members, wanted, large=None, scope=None):
    """Tools to start a plan from when the graph is not used: a few random tools of the menu, at least one write. The teacher plans the rest
    and has to find out for itself what must exist before a tool works."""
    tools = probe["tools"]
    names = sorted(members)
    writes = [n for n in names if tools[n]["class"] == "write"]
    big = sorted(n for n in (large or ()) if n in members)
    first = (lambda pool: scope.pick(pool) if scope else rng.choice(pool))
    picked = [first(big)] if big else [first(writes)] if writes else []
    if big and writes and rng.random() < 0.5:
        picked.append(rng.choice(writes))
    rest = [n for n in names if n not in picked]
    rng.shuffle(rest)
    picked += rest[: max(0, min(wanted, 3) - len(picked))]
    return picked


def spine(graph, members, probe, rng, wanted, large=None, scope=None):
    """The verified skeleton of one or more goal tools of the menu (d4 graph): the setup calls first, ids taken from earlier answers.
    A further goal is chosen among tools that share a kind of entity with the steps so far, so the sequence stays about one thing. `large`: tools
    whose answers are big on the skewed world; the first goal comes from them when the episode is a large-results one.
    Returns (steps with `$world` placeholders, goal tools); ([], []) when no tool of the menu has a skeleton."""
    tools = graph["tools"]
    usable = sorted(n for n in members if tools.get(n, {}).get("template"))
    writes = [n for n in usable if tools[n]["class"] == "write"]
    steps, goals = [], []
    while len(steps) < wanted and len(goals) < 4 and usable:
        near = [n for n in usable if n not in goals and steps and set(kinds_in(skeleton_of(tools[n]))) & set(kinds_in([s["args"] for s in steps]))]
        big = sorted(n for n in (large or ()) if n in usable)
        goal = rng.choice(near or writes or usable) if goals else scope.pick(big or writes or usable) if scope else rng.choice(big or writes or usable)
        steps = skeleton_of(tools[goal]) if not steps else merge(steps, skeleton_of(tools[goal]))
        goals.append(goal)
    return steps, goals


def skeleton_of(tool):
    return tool.get("template_world") or tool["template"]


def with_setup(path, probe):
    """The path with the setup calls of its tools put in front of them: a tool that only works after other calls brings those along."""
    out = []
    for name in path:
        for setup, _ in probe["tools"][name]["recipe"] or []:
            if setup not in out and setup in probe["tools"]:
                out.append(setup)
        if name not in out:
            out.append(name)
    return out


def example_call(root, probe, fixture, name, graph_info=True):
    """One call that worked in the probe, with the start of its answer (so the teacher sees real values and shapes). Without graph information
    only a tool that works with no setup has an example: the setup that makes another one work is what the graph knows."""
    stat = probe["tools"][name]
    if stat["args"] is None or (stat["recipe"] and not graph_info):
        return None
    env = load_env(root, probe["env"], fixture, 0)
    for call, args in stat["recipe"] or []:
        if not run_step(env, call, copy.deepcopy(args)).get("ok"):
            return None                     # the ids of the recorded call belong to another world
    result = env.execute(name, copy.deepcopy(stat["args"]))
    if not result.get("ok"):
        return None
    text = json.dumps(result.get("result"), default=str)
    return {"args": stat["args"], "result_excerpt": text[:700] + ("…" if len(text) > 700 else ""), "needs_first": (stat["recipe"] or []) if graph_info else []}


def world_context(root, env_id, fixture, kinds):
    env = load_env(root, env_id, fixture, 0)
    snapshot = env.state_snapshot()
    pool = Pool()
    pool.seed(snapshot)
    entities = {k: [v for v, _, _ in pool.kinds[k][:4]] for k in kinds if pool.kinds.get(k)}
    cases = [row["doc"].get("request") for row in snapshot.get("cases", []) if isinstance(row.get("doc"), dict) and row["doc"].get("request")]
    return entities, cases[:4]


def compact_tool(spec):
    props = spec.get("parameters", {}).get("properties", {})
    required = set(spec.get("parameters", {}).get("required", []))
    params = ", ".join(f"{p}{'*' if p in required else ''}" for p in list(props)[:10])
    return f"- {spec['name']} [{spec['class']}]: {spec.get('description', '')[:110]} ({params})"


PLAN_SYSTEM = (
    "You design realistic multi-turn tasks for training an assistant that works with tools. You are given a tool menu for one product, "
    "real example calls that worked, and real ids that exist in the product's data. Plan what a user would ask over several turns and which tool calls "
    "answer each turn. Reply with one JSON object and nothing else."
)


def coupling(bp, menu):
    """True when a call takes a value from the answer of a call in the other product (a `$ref` across envs)."""
    env_of = {m["name"]: m["env_id"] for m in menu}
    calls = [c for t in bp["turns"] for c in t["expected_calls"]]
    for call in calls:
        for ref in re.findall(r'"\$ref": "(\d+)#', json.dumps(call["args"])):
            index = int(ref) - 1
            if 0 <= index < len(calls) and env_of.get(calls[index]["tool"]) != env_of.get(call["tool"]):
                return True
    return False


FAILURE_RULE = ("- One turn has a value the user got wrong: a name or an id that does not exist on this product (invent a plausible one, never reuse a value from the "
                "lists above). The call that uses it comes first in its turn and carries \"expect_error\": true next to \"tool\" and \"args\". It is followed by a call "
                "that finds the right value with a read tool (a search or a list), and the task goes on with the value that call returned, taken with a $ref. "
                "The user's message states the wrong value; no message states the right one.")


def plan_prompt(menu_specs, path_specs, examples, entities, cases, policy_rules, who, wanted, two_products=False, docs_text="", spines=None, graph_info=True,
                extra_rules=()):
    two_rule = ("- The menu has tools of two different products. Plan one story that uses both, where something that happens or is found in one product leads "
                "to an action in the other (a problem found becomes a ticket, a booking is announced to someone, a result is recorded or sent). At least one value "
                "read from one product's answer is used in a call to the other (with a $ref). Do not invent a link that a person would not make.") if two_products else ""
    setup_rule = ('- A tool marked "only works after these calls" needs that setup: put those calls (or equivalent ones) earlier in the plan, and take the ids they '
                  'return from their answers with a $ref.') if graph_info else (
                  "- A call can fail because something it needs does not exist yet (an object not created, a state not reached). Plan the calls that make it exist "
                  "before it, and take their ids with a $ref.")
    extra_text = "\n".join(extra_rules)
    parts = [
        f"User persona: {json.dumps(who)}",
        ("What the product does and how its state moves (from its documentation):\n" + docs_text) if docs_text else "",
        "Tool menu (* = required parameter):\n" + "\n".join(compact_tool(s) for s in menu_specs),
        "Tools to build the task around (full schemas):\n" + "\n".join(json.dumps({"name": s["name"], "class": s["class"], "parameters": s["parameters"]}) for s in path_specs),
        "Calls that worked on this product, with the start of their answer (the text values in them are examples: write your own):\n" + "\n".join(
            f"{name}: args={json.dumps(ex['args'])[:400]} answer={ex['result_excerpt']}"
            + (f" | only works after these calls: {json.dumps(ex['needs_first'])[:600]}" if ex.get("needs_first") else "") for name, ex in examples.items() if ex),
        "".join(
            f"A sequence of calls that works on {'this product' if len(spines) == 1 else env_id} (verified: the setup calls come first and ids come from earlier answers; "
            f"in a $ref the number counts the steps of this list, so renumber when you add calls). Build the task around it and keep this order and these dependencies:\n"
            f"{render(steps, {m['tool']: m['description'] for m in menu_specs})}\n"
            "The text values in this sequence (names, descriptions, comments) are only examples: write your own, different ones.\n" for env_id, steps in (spines or {}).items()),
        f"Real values that exist (use these for ids and names): {json.dumps(entities)}",
        ("Example requests people make on this product (for style only): " + " | ".join(cases)) if cases else "",
        ("Rules of the product the task must respect:\n" + "\n".join(f"- {r}" for r in policy_rules[:8])) if policy_rules else "",
        f"""Plan one coherent task of about {wanted} tool calls, split into 2 to 5 user turns (a turn can need several calls; read calls and write calls both count).
Rules:
- Every call uses a tool from the menu and valid arguments. Use real values from above for ids and names. Never invent an id. Text values (names, descriptions, titles, comments) are short realistic phrases, never placeholders like "a", "x" or "d2".
- A later call can use a value an earlier call returned: write {{"$ref": "N#/result/path"}} where N counts all calls so far from 1 (across turns) and the path points into that call's answer ({{"ok":..,"result":..}}).
- Each turn is something the persona would say next, in order. Do not ask for something a previous turn already settled.
- About a third of the turns need two or three calls in a row: look something up and then act on what was found, set something up before using it, or do the same thing for several items. The rest need one call.
- Later turns can refer to earlier results the way a person would ("that one", "the last one", "the same account"), so a call may take its value from an earlier answer with a $ref even though the user never says it.
{setup_rule}
- The task must change something with at least one write tool, unless only read tools exist.
{two_rule}
{extra_text}
Reply as JSON: {{"goal": "one sentence", "turns": [{{"intent": "what the user wants in this turn", "calls": [{{"tool": "name", "args": {{...}}}}]}}]}}""",
    ]
    rule = ("- The menu has tools of two different products. The task uses both, and at least one value read from one product's answer is used in a call "
            "to the other product (with a $ref).") if two_products else ""
    return [{"role": "system", "content": PLAN_SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p).replace("{two_rule}", rule)}]


def plan_to_blueprint(plan, family, envs, who, policy_name, menu_entries, method_version, provenance):
    turns = []
    for turn in plan["turns"]:
        calls = [{"tool": c["tool"], "args": c.get("args") or {}, **({"expect_error": True} if c.get("expect_error") else {})} for c in turn.get("calls", [])]
        turns.append({"user_text": f"[{turn.get('intent', '')}]", "intent": turn.get("intent", ""), "expected_behavior": "act" if calls else "answer_only",
                      "expected_calls": calls})
    return new_blueprint(family, envs, who, policy_name, menu_entries, turns, method_version, provenance=provenance)


TEXT_SYSTEM = (
    "You write what a user says to an assistant, one message per turn. Write as the persona would type it, not as a request template. "
    "Include every value the assistant could not know. Never mention tools, APIs or function names. Reply with one JSON object and nothing else."
)


PAGING_KEYS = {"maxresults", "max_results", "startat", "start_at", "limit", "offset", "page", "pagesize", "page_size", "per_page", "perpage", "size", "count", "top", "skip"}
PLACEHOLDER = re.compile(r"<[^\s<>](?:[^<>]{0,38}[^\s<>])?>|\[[^\s\[\]](?:[^\[\]]{0,38}[^\s\[\]])?\]|\{[^\s{}](?:[^{}]{0,38}[^\s{}])?\}|\bask me\b|\btbd\b|\?\?\?|\bplaceholder\b", re.I)
CONSTANT = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*")      # PROJECT_LEAD, ENABLED: a value of the product's own vocabulary, which no user says word for word
DATE_TIME = re.compile(r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}).*)?")


def must_state(turn, vocab=frozenset()):
    """Literal argument values the user has to say themselves: not the ones a call takes from an earlier answer with a `$ref` (the user does not know
    those; `args` marks them and `resolved_args` has already replaced them), and not a paging size or offset (a choice of the assistant). A date and
    time is said as its date and its HH:MM, whatever the format: the assistant writes it the way the tool wants. A value from a closed list of the
    parameter (`vocab`: its (tool, name) pairs) is not worded by the user ("publish it" for `published`)."""
    values = []

    def walk(node, key="", tool=""):
        if isinstance(node, dict):
            if "$ref" in node and set(node) <= {"$ref", "as", "before", "after"}:
                return
            for k, v in node.items():
                walk(v, k, tool)
        elif isinstance(node, list):
            for v in node:
                walk(v, key, tool)
        elif isinstance(node, str) and 2 < len(node) <= 80 and (tool, key) not in vocab and not (CONSTANT.fullmatch(node) and not ID_NAME.search(key)):
            when = DATE_TIME.fullmatch(node)
            values.extend([g for g in when.groups() if g] if when else [node])
        elif isinstance(node, (int, float)) and not isinstance(node, bool) and abs(node) > 1 and key.lower() not in PAGING_KEYS:
            values.append(str(node))

    for call in turn["expected_calls"]:
        walk(call["args"], tool=call["tool"])
    return list(dict.fromkeys(values))[:10]


def text_prompt(bp, extra="", vocab=frozenset()):
    turns = []
    for number, turn in enumerate(bp["turns"], 1):
        turns.append({"turn": number, "intent": turn.get("intent", ""), "calls": [{"tool": c["tool"], "arguments": c["resolved_args"], "found": c["facts"][:4]}
                                                                                 for c in turn["expected_calls"]],
                      "must_state": must_state(turn, vocab)})
    body = f"""Persona: {json.dumps(bp['persona'])}
Turns, with the grounded calls that answer them:
{json.dumps(turns, indent=1)}
Write the user's message for each turn. Rules:
- "must_state" values must appear in that turn's message or an earlier one, spelled the same way (ids, names, numbers, titles).
- Values that come from an earlier answer ("$ref") are not known to the user: refer to them by what they are, not by id.
- verbosity "terse" means one short sentence; "plain" one or two; "chatty" two or three. Follow the tone.
- Turn 2 and later continue the same conversation: no greetings, no repeating what is settled.
- Say only what the user wants done and the values needed. Do not describe what the user lacks or knows, and do not talk about the assistant's abilities.
- Give an id or a long value once, in the first message that needs it. After that, refer to it ("that vehicle", "the same one", "it"), never repeat the raw id.
- Never mention the persona's role, tone or familiarity in the message; show them only through the wording.
{extra}
Reply as JSON: {{"messages": ["turn 1 text", "turn 2 text", ...]}}"""
    return [{"role": "system", "content": TEXT_SYSTEM}, {"role": "user", "content": body}]


UPFRONT_RULE = ("- The first message states the whole goal and every value the later turns need. The later messages only confirm, correct or add a small "
                "follow-up; they do not introduce new values.")


SURE_RULE = ("- In the turn with a call marked \"expect_error\" the user is sure of the value that turns out wrong: state it as a fact. Never hint that it might be "
             "wrong, never ask the assistant to check, search or look anything up in that turn; the assistant has to notice the failure and recover on its own.")


MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")


def date_said(value, said):
    """A date given as YYYY-MM-DD counts as said when the text names that day in any usual way ("2026-12-15", "Dec 15", "15th of December", "12/15"):
    the assistant writes the form the tool wants."""
    found = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", str(value))
    if not found:
        return False
    year, month, day = found[1], int(found[2]), int(found[3])
    name = MONTHS[month - 1]
    ordinal = rf"0?{day}(?:st|nd|rd|th)?"
    patterns = (rf"\b{name[:3]}[a-z]*\.?\s+{ordinal}\b", rf"\b{ordinal}\s+(?:of\s+)?{name[:3]}[a-z]*\b", rf"\b0?{month}/0?{day}\b", rf"\b0?{day}/0?{month}\b")
    return any(re.search(pattern, said) for pattern in patterns)


def write_texts(chat, bp, options, tries=3, disclosure="gradual", vocab=frozenset()):
    """The blueprint with the user's messages written. Returns (blueprint, None), or (None, why the last try was refused)."""
    extra = ""
    for attempt in range(tries):
        rules = (UPFRONT_RULE + "\n" if disclosure == "upfront" else "") + (SURE_RULE + "\n" if any(c.get("expect_error") for t in bp["turns"] for c in t["expected_calls"]) else "")
        reply = chat(text_prompt(bp, rules + extra, vocab), **options)
        try:
            messages = parse_json(reply.get("content"))["messages"]
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            extra = f"Your last reply was not valid ({error}). Reply with the JSON object only."
            continue
        if len(messages) != len(bp["turns"]) or not all(isinstance(m, str) and m.strip() for m in messages):
            extra = f"Give exactly {len(bp['turns'])} non-empty messages."
            continue
        said, missing = "", []
        for number, (turn, text) in enumerate(zip(bp["turns"], messages), 1):
            said += " " + text.lower()
            flat = re.sub(r"\s+", " ", said)                    # a value with a line break is the same value said with a space
            missing += [f"turn {number}: {v}" for v in must_state(turn, vocab) if re.sub(r"\s+", " ", v.lower()).strip() not in flat and not date_said(v, said)]
        if missing:
            extra = f"Your last messages left out these values the user must say (a value must be in that turn's message or an earlier one): {missing[:6]}. Include them exactly."
            continue
        repeated = sorted({v for turn in bp["turns"] for v in must_state(turn, vocab) if ID_LIKE.match(v) and sum(v.lower() in m.lower() for m in messages) > 1})
        if repeated and attempt < tries - 1:
            extra = f"These ids appear in more than one message: {repeated[:4]}. State each id only once, in the first message that needs it; later messages refer to it without the id."
            continue
        out = copy.deepcopy(bp)
        for turn, text in zip(out["turns"], messages):
            turn["user_text"] = text.strip()
        return out, None
    return None, extra.strip()[:300]


FILLER = re.compile(r"[a-z]\d?")        # "a", "b", "d", "d2": what a recorded flow puts into a text field it had to fill


def filler_problem(bp):
    """A text field (name, description, title, comment...) holding a filler the user would never say. Returns the message for the teacher, or None."""
    def walk(node, key=""):
        if isinstance(node, dict):
            for k, v in node.items():
                found = walk(v, k)
                if found:
                    return found
        elif isinstance(node, list):
            for v in node:
                found = walk(v, key)
                if found:
                    return found
        elif isinstance(node, str) and key.lower() in CONTENT_KEYS and FILLER.fullmatch(node):
            return f'The value of "{key}" is the filler {node!r}. Write a realistic short phrase for it, the way a person would say it.'
        return None

    for turn in bp["turns"]:
        for call in turn["expected_calls"]:
            found = walk(call["args"])
            if found:
                return found
    return None


def recovers(bp):
    """True when a call after the failing one takes a value from an answer given after it (the right value comes from a lookup, not from the user)."""
    calls = [c for t in bp["turns"] for c in t["expected_calls"]]
    first = next((i for i, c in enumerate(calls) if c.get("expect_error")), None)
    if first is None:
        return True
    for call in calls[first + 1:]:
        if any(int(ref) - 1 > first for ref in re.findall(r'"\$ref": "(\d+)#', json.dumps(call["args"]))):
            return True
    return False


def depth_problem(bp, wanted):
    """Why a plan is too thin to keep (None when it is deep enough): too few calls, one turn, or no call that uses an earlier answer."""
    calls = [c for t in bp["turns"] for c in t["expected_calls"]]
    refs = sum(json.dumps(c["args"]).count('"$ref"') for c in calls)
    if len(bp["turns"]) < 2:
        return "The plan has one turn; split the task into at least 2 turns."
    empty = [i + 1 for i, t in enumerate(bp["turns"]) if not t["expected_calls"]]
    if empty:
        return f"Turn(s) {empty} have no calls. Every turn must need at least one call; merge or drop it."
    if len(calls) < max(2, round(0.7 * wanted)):
        return f"The plan has only {len(calls)} call(s); it needs about {wanted}. Add real steps (look something up, then act on what you found)."
    if wanted >= 4 and max(len(t["expected_calls"]) for t in bp["turns"]) < 2:
        return "Every turn has a single call. Make some turns need two or three calls in a row (a lookup then an action, a prerequisite then the task, or several items)."
    if wanted >= 3 and refs == 0:
        return "No call uses a value from an earlier answer. At least one call must take an id or value from a previous result with a $ref."
    return None


def tool_schema_hint(error, menu):
    found = re.search(r"\(([A-Za-z0-9_]+)\)", error)
    spec = next((m for m in menu if found and m["name"] == found[1]), None)
    hint = f"\nSchema of {spec['name']}: {json.dumps(spec['parameters'])[:1500]}" if spec else ""
    if "unresolved reference" in error:
        hint += ('\nIn {"$ref": "N#/result/path"}, N counts the calls of the whole plan from 1 (not 0) across all turns, and must be the number of an EARLIER call; '
                 'the path starts at "result" and follows the answer of that call.')
    return hint


def large_tools(probe, fixture, minimum):
    sizes = probe.get("result_bytes_by_fixture", {}).get(fixture, {})
    return [n for n, size in sizes.items() if size >= minimum]


def drop_unstated(bp, menu):
    """Optional arguments the user never said are not part of the task: a string (free text or an enum member, underscores read as spaces) that appears in
    no message up to its turn, and a paging number, are taken out of the expected calls (the model then asks for nothing it was not told, as an AST
    check expects, and the env falls back to its default). Returns the number dropped."""
    required = {(m["env_id"], m["tool"]): set(m["parameters"].get("required", [])) for m in menu}
    props = {(m["env_id"], m["tool"]): m["parameters"].get("properties", {}) for m in menu}
    env_of = {e["env_id"] for e in bp["envs"]}
    said, dropped = "", 0
    for turn in bp["turns"]:
        said += " " + norm_low(turn["user_text"]).replace("_", " ")
        for call in turn["expected_calls"]:
            key = next(((e, call["tool"]) for e in env_of if (e, call["tool"]) in required), None)
            if key is None:
                continue
            for name, value in list(call["args"].items()):
                if name in required[key]:
                    continue
                free_text = isinstance(value, str) and not re.search(rf"(?<![a-z0-9]){re.escape(norm_low(value).replace('_', ' '))}(?![a-z0-9])", said)
                paging = isinstance(value, (int, float)) and not isinstance(value, bool) and name.lower() in PAGING_KEYS
                if free_text or paging:
                    del call["args"][name]
                    dropped += 1
    return dropped


def focus_rule(focus):
    tools = [t for ts in (focus or {}).values() for t in ts]
    return [f"- The task must call {' or '.join(tools)}, and that call must succeed (no expect_error on it)."] if tools else []


def focus_problem(bp, focus):
    tools = {t for ts in (focus or {}).values() for t in ts}
    if not tools or any(c["tool"] in tools and not c.get("expect_error") for t in bp["turns"] for c in t["expected_calls"]):
        return None
    return f"The plan never calls {' or '.join(sorted(tools))} with a successful result; the task must use one of them."


def avoid_rule(goals):
    """The goals of tasks already written for the same cluster, so the next plan is a different one (fewer repeats, fewer wasted rollouts)."""
    return ["- Tasks already planned on this product (plan a different one: other tools, other objects, another kind of request):\n" + "\n".join(f"  * {g}" for g in goals)] if goals else []


def large_rules(axes, probes, envs, config):
    """Plan rule of a large-results episode: start from a tool whose answer is big on this world and do not cut the answer short."""
    if not axes.get("large_results"):
        return []
    names = sorted({n for e in envs for n in large_tools(probes[e["env_id"]], e["fixture"], config["generation"]["large_result_bytes"])})[:12]
    return [f"- The first turn needs one of these tools, whose answers are very large on this product: {names}. Ask for the whole list or search "
            "(no small maxResults, limit or filter that would cut the answer short); later turns can then refer to what it returned."] if names else []


def construct_mt(chat, root, config, probes, conglomerates, siblings, rng, seed, fixture="normal", plan_options=None, text_options=None,
                 axes=None, graphs=None, graph_info=True, scope=None, similar_limit=1.0, focus=None):
    """One MT-state blueprint over one conglomerate (or two, for a combo). `siblings`: env_id -> all conglomerates of that env. `fixture` is one
    world name for every env, or a dict env_id -> world name.
    `axes`: the drawn values (v1_axes.draw); without them the depth, menu and style are drawn here as before.
    `graph_info`: the plan is built around the verified skeleton of the d4 graph (`graphs`: env_id -> graph) with its setup calls and examples;
    without it the teacher gets a few anchor tools and the menu and has to find out for itself what must exist first.
    `focus`: env_id -> tools the plan must call with a successful result (tool-coverage runs); they join the path and the menu.
    Returns (blueprint, None) or (None, reason)."""
    plan_options, text_options = plan_options or {}, text_options or {}
    method_version = config["method_version"]
    axes = axes or {}
    policy_name = axes.get("menu") or choose_policy(rng)
    parts, envs, spines, targets = [], [], {}, []
    for conglomerate in conglomerates:
        env_id = conglomerate["id"].split(":")[0]
        probe = probes[env_id]
        others = [t for c in siblings[env_id] if c["id"] != conglomerate["id"] for t in c["tools"]]
        wanted = max(1, (axes.get("depth") or target_calls(rng)) // len(conglomerates))
        fx = fixture[env_id] if isinstance(fixture, dict) else fixture
        large = large_tools(probe, fx, config["generation"]["large_result_bytes"]) if fx == "skewed" else None
        members = set(conglomerate["tools"])
        if graph_info:
            steps, goals = spine(graphs[env_id], members, probe, rng, wanted, large, scope) if graphs else ([], [])
            if steps:
                spines[env_id] = steps
                path = list(dict.fromkeys(s["tool"] for s in steps))
            else:
                path = with_setup(suggest_path(rng, probe, members, wanted, large, scope), probe)
        else:
            path = anchors(rng, probe, members, wanted, large, scope)
        wanted_tools = [t for t in (focus or {}).get(env_id, []) if t in probe["tools"]]
        if wanted_tools and not set(wanted_tools) & set(path):
            path = with_setup([*path, *wanted_tools], probe) if graph_info else [*path, *wanted_tools]
        names = choose_menu(rng, conglomerate, policy_name, path, others, config["conglomerates"]["menu_cap"] // len(conglomerates))
        if not graph_info:   # the tool that opens a context the path's tools need (create_session for a sessionId), found by its name: no graph information
            openers = [f"create_{k}" for n in path for p in probe["tools"][n]["required"] for k in stems(p, probe["tools"][n]["path"])[:1]]
            names = [*names, *[o for o in dict.fromkeys(openers) if o in probe["tools"] and probe["tools"][o]["reachable"] and o not in names]]
        parts.append((env_id, names, path))
        targets.append(wanted)
        envs.append({"env_id": env_id, "fixture": fx, "seed": 0, "conglomerate_id": conglomerate["id"]})
    fixtures = {e["env_id"]: e["fixture"] for e in envs}
    specs_by_env = {env_id: specs_of(root, env_id, fixtures[env_id]) for env_id, _, _ in parts}
    menu = build_menu([(e, n) for e, n, _ in parts], specs_by_env)
    menu_entries = [{"env_id": m["env_id"], "tool": m["tool"]} for m in menu]
    path_specs, examples, entities, cases, rules = [], {}, {}, [], []
    for env_id, names, path in parts:
        probe = probes[env_id]
        kinds = {k for n in path for p in probe["tools"][n]["required"] for k in stems(p, probe["tools"][n]["path"])} | set(kinds_in(spines.get(env_id, [])))
        found, case_text = world_context(root, env_id, fixtures[env_id], kinds)
        if env_id in spines:
            spines[env_id] = instantiate(spines[env_id], found, rng)
        entities.update({f"{env_id}.{k}": v for k, v in found.items()} if len(parts) > 1 else found)
        cases += case_text
        for n in path:
            spec = next(m for m in menu if m["env_id"] == env_id and m["tool"] == n)
            path_specs.append(spec)
            examples[spec["name"]] = example_call(root, probe, fixtures[env_id], n, graph_info)
        rules += next(c for c in conglomerates if c["id"].startswith(env_id + ":")).get("policy_rules", [])
    who = persona(rng)
    docs_text = "\n\n".join(f"[{env_id}] {v1_docs.background(root, env_id, 2500)}\n" + "\n".join(v1_docs.tool_doc(root, env_id, n, 900) for n in path[:5])
                             for env_id, _, path in parts)
    target = sum(targets)
    messages = plan_prompt(menu, path_specs, examples, entities, cases, rules, who, target, two_products=len(parts) > 1, docs_text=docs_text,
                           spines=spines, graph_info=graph_info, extra_rules=[*([FAILURE_RULE] if axes.get("failure") else []), *large_rules(axes, probes, envs, config), *([f"- {WITHHELD_RULE}"] if axes.get("withheld") else []), *([f"- {MISSING_TOOL_RULE}"] if axes.get("tool_unavailable") else []), *focus_rule(focus), *avoid_rule(scope.goals() if scope else [])])
    provenance = {"seed": seed, "plan_prompt": prompt_hash(messages[0], messages[1]["content"][:200]), "repair_rounds": 0, "axes": axes, "graph_info": graph_info}
    family = "mt_state"
    required = required_params(root, {"envs": envs}) if axes.get("withheld") else None
    last_error, last_reply = "no plan", ""
    for round_number in range(REPAIR_ROUNDS + 1):
        reply = chat(messages, **plan_options)
        last_reply = reply.get("content") or ""
        try:
            plan = parse_json(reply.get("content"))
            if not plan.get("turns") or not all(isinstance(t, dict) for t in plan["turns"]):
                raise ValueError("the plan has no turns")
            bp = plan_to_blueprint(plan, family, envs, who, policy_name, menu_entries, method_version, provenance)
            bp, error = reference_run(root, bp, mode="touched" if any(probes[e["env_id"]]["drift"]["drifting"] for e in envs) else "full",
                                      volatile={e["env_id"]: set(probes[e["env_id"]]["drift"].get("volatile_kinds", [])) for e in envs})
            error = (error or depth_problem(bp, target) or filler_problem(bp) or size_problem(bp, config["generation"]["max_result_chars"])
                     or (withheld_problem(bp, required) if axes.get("withheld") else None) or (missing_tool_problem(bp) if axes.get("tool_unavailable") else None) or focus_problem(bp, focus))
            if not error and axes.get("large_results"):
                total = result_chars_total(bp)
                if total < config["generation"]["long_context_min_chars"]:
                    error = (f"The answers of the whole plan hold only {total} characters; a large-results task needs at least {config['generation']['long_context_min_chars']}. "
                             "Make the first call return the full, unfiltered list.")
            failing = any(c.get("expect_error") for t in bp["turns"] for c in t["expected_calls"])
            if not error and bool(axes.get("failure")) != failing:
                error = ('The plan has no call marked "expect_error": true, but one turn must start with a call that uses a wrong value.' if axes.get("failure")
                         else 'No call may carry "expect_error".')
            if not error and failing and not recovers(bp):
                error = ('After the call marked "expect_error" there must be a lookup call, and a later call must take the value the lookup found with a $ref '
                         '(never a literal id, and no message may state the right value).')
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as problem:
            error = f"the reply was not a valid plan: {problem}"
        if not error:
            provenance["repair_rounds"] = round_number
            provenance["combo"] = len(parts) > 1
            provenance["coupled"] = coupling(bp, menu)
            provenance["goal"] = str(plan.get("goal") or "")[:240]
            bp["provenance"] = provenance
            if scope:
                earlier = scope.too_close(provenance["goal"], similar_limit)
                if earlier:
                    return None, f"goal repeats an earlier one: {earlier[:100]}"
                scope.note(provenance["goal"], {c["tool"] for t in bp["turns"] for c in t["expected_calls"]})
            break
        last_error = error
        messages = [*messages, {"role": "assistant", "content": reply.get("content") or ""},
                    {"role": "user", "content": f"That plan was rejected: {error}{tool_schema_hint(error, menu)}\nFix it and reply with the full corrected JSON."}]
    else:
        return None, f"plan_failed: {last_error[:600]} | last plan: {last_reply[:12000]}"
    problems = validate({**bp, "turns": [{**t, "user_text": t["user_text"]} for t in bp["turns"]]})
    if problems:
        return None, f"invalid: {problems[:3]}"
    written, why = write_texts(chat, bp, text_options, disclosure=axes.get("disclosure", "gradual"),
                               vocab={(m["name"], k) for m in menu for k, spec in m["parameters"].get("properties", {}).items() if isinstance(spec, dict) and "enum" in spec})
    if written is None:
        return None, f"text_failed: {why}"
    unpruned = copy.deepcopy(written)
    if drop_unstated(written, menu):
        written, error = reference_run(root, written, mode="touched" if any(probes[e["env_id"]]["drift"]["drifting"] for e in envs) else "full",
                                       volatile={e["env_id"]: set(probes[e["env_id"]]["drift"].get("volatile_kinds", [])) for e in envs})
        if error:                       # an argument that looked optional was needed (one of two, an either-or): keep the calls as planned
            written = unpruned
    ids = ungrounded_ids(written)
    if ids:
        return None, f"ungrounded_ids: {ids[:3]}"
    written["id"] = new_blueprint(family, envs, who, policy_name, menu_entries, written["turns"], method_version)["id"]
    return written, None


# ---- variants that need new text

MISS_PARAM_SYSTEM = (
    "You edit one message of a conversation between a user and an assistant. Reply with one JSON object and nothing else."
)


def norm_low(text):
    return re.sub(r"\s+", " ", str(text).lower().replace(",", "")).strip()


ID_NAME = re.compile(r"(id|ids|key|keys|uuid|code|idorkey)$", re.I)


def lookup_value(name, value):
    """A value the assistant can find by looking around (an id, a key, a code): withholding it does not make the assistant ask, it makes it look.
    Only what just the user knows (a name, a title, an amount, a date, a text) is withheld."""
    return bool((ID_NAME.search(str(name)) and " " not in str(value)) or (ID_LIKE.match(str(value)) and re.search(r"\d", str(value)) and " " not in str(value)))


def typed_value(call, name, value, required):
    """A literal a user could type out (not an id) for a parameter the assistant has to ask about: required, when `required` is given."""
    return (isinstance(value, (str, int, float)) and not isinstance(value, bool) and len(str(value)) >= 3 and not lookup_value(name, value)
            and (required is None or name in required.get(call["tool"], ())))


def withheld_candidates(bp, required=None, said_by_user=True):
    """(turn index, call index, argument name, value) for a literal value of a turn that is one request with one call: the user said it in that turn's message
    (`said_by_user`; the plan stage has no messages yet and skips that), and nothing earlier in the conversation contains it, so the assistant could not infer it
    from earlier turns, answers or arguments. A turn with several calls is not used: the assistant would rightly do the calls it can and ask only for the rest.
    `required` maps a tool to its required parameters: an optional one is never withheld, because the assistant does not need to ask for it."""
    found = []
    earlier = ""
    for t, turn in enumerate(bp["turns"]):
        if turn["expected_behavior"] == "act" and len(turn["expected_calls"]) == 1 and not turn["expected_calls"][0].get("expect_error"):
            said = norm_low(turn["user_text"])
            for c, call in enumerate(turn["expected_calls"]):
                for name, value in call["args"].items():
                    if typed_value(call, name, value, required) and (not said_by_user or norm_low(value) in said) and norm_low(value) not in earlier:
                        found.append((t, c, name, value))
        earlier += " " + norm_low(turn["user_text"]) + " " + " ".join(norm_low(json.dumps(c.get("resolved_args", c["args"]), default=str, ensure_ascii=False)) + " " + " ".join(map(norm_low, c.get("facts", [])))
                                                                    for c in turn["expected_calls"])
    return found


MISSING_TOOL_RULE = ("One turn is a single request that needs a write tool no earlier turn uses, and every call of that turn uses only that tool. Reads that could stand in "
                     "for it do not count: the tool has to be one nothing else can replace.")


def missing_tool_problem(bp):
    if miss_func_candidates(bp):
        return None
    return f"A missing-tool task needs this: {MISSING_TOOL_RULE} No turn in the plan qualifies."


def size_problem(bp, limit):
    total = result_chars_total(bp)
    return f"The answers of the whole plan hold {total} characters, more than the {limit} allowed: ask for fewer items (a limit or a filter)." if total > limit else None


WITHHELD_RULE = ("One turn is a single request with exactly one call, and that call takes a required value the user types out: a name, a description, a title, a message "
                 "or a number, never an id and never something an earlier answer returned. Do not put other calls in that turn.")


def withheld_problem(bp, required):
    if withheld_candidates(bp, required, said_by_user=False):
        return None
    shared = [f"turn {t + 1}: {call['tool']} ({name})" for t, turn in enumerate(bp["turns"]) if turn["expected_behavior"] == "act" and len(turn["expected_calls"]) > 1
              for call in turn["expected_calls"] for name, value in call["args"].items() if typed_value(call, name, value, required)]
    where = f" These calls take a required value the user could type, but share a turn with other calls: {'; '.join(shared[:4])}. Put one of them in a turn of its own." if shared else ""
    return f"A missing-value task needs this: {WITHHELD_RULE} No turn in the plan qualifies.{where}"


def miss_param_variant(chat, bp, rng, options=None, tries=3, required=None):
    """The user leaves one value out of a message; the assistant has to ask; the next turn gives the value and the original calls."""
    candidates = withheld_candidates(bp, required)
    if not candidates:
        return None
    t, c, name, value = candidates[rng.randrange(len(candidates))]
    turn = bp["turns"][t]
    extra = ""
    for _ in range(tries):
        body = f"""Original user message: {json.dumps(turn['user_text'])}
It contains the value {json.dumps(str(value))} (the {name} of the request).
Write two messages:
1. "without": the same request, in the same voice, but WITHOUT that value and without any hint of it (no synonym, no description of it, no example). Do not write a placeholder such as <ask me>, [value] or TBD: just leave the part out of the sentence. Do not swap it for another identifier of the same thing (a name, a key, a nickname, "the usual one"): leave out whatever identifies it, so that nothing in the message tells which one is meant and the assistant has to ask.
2. "followup": the user's short reply that gives the value when asked (it must contain {json.dumps(str(value))} spelled exactly).
{extra}
Reply as JSON: {{"without": "...", "followup": "..."}}"""
        reply = chat([{"role": "system", "content": MISS_PARAM_SYSTEM}, {"role": "user", "content": body}], **(options or {}))
        try:
            data = parse_json(reply.get("content"))
            without, followup = data["without"].strip(), data["followup"].strip()
        except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
            extra = "Your last reply was not the required JSON."
            continue
        if norm_low(value) in norm_low(without) or norm_low(value) not in norm_low(followup) or not without or not followup:
            extra = "The first message must not contain the value and the second must contain it exactly."
            continue
        if PLACEHOLDER.search(without) or PLACEHOLDER.search(followup):
            extra = "Never write a placeholder such as <ask me>, [value], {value}, TBD or ???: leave the missing part out of the sentence."
            continue
        out = copy.deepcopy(bp)
        moved = out["turns"][t]["expected_calls"]
        out["turns"][t].update({"user_text": without, "expected_behavior": "ask", "expected_calls": [], "withheld": {"param": name, "value": value}})
        out["turns"].insert(t + 1, {"user_text": followup, "expected_behavior": "act", "expected_calls": moved})
        for turn_ in out["turns"]:
            turn_.pop("checkpoint", None)
        out["variant_of"], out["variant_kind"] = bp["id"], "miss_param"
        out["id"] = new_blueprint(out["family"], out["envs"], out["persona"], out["menu_policy"], out["menu"], out["turns"], out["method_version"])["id"]
        return out
    return None


def answerable_turn(chat, bp, rng, options=None, tries=3):
    """Append a question the earlier results (of a read or of a write: the id a new object got) already answer; the assistant should reply from the
    conversation without calling anything."""
    pairs = [(turn_no, call, fact) for turn_no, turn in enumerate(bp["turns"]) for call in turn["expected_calls"] if not call.get("expect_error")
             for fact in call.get("facts", []) if 4 <= len(fact) <= 40 and (any(ch.isdigit() for ch in fact) or fact[0].isupper())]
    if not pairs:
        return None
    rng.shuffle(pairs)
    for _, call, fact in pairs[:3]:                     # a value that is the item's own name cannot be asked for without naming the item: try others
        made = answerable_question(chat, bp, call, fact, options, tries)
        if made:
            return made
    return None


def answerable_question(chat, bp, call, fact, options, tries):
    extra = ""
    for _ in range(tries):
        body = f"""Persona: {json.dumps(bp['persona'])}
Earlier in this conversation the assistant looked something up with {call['tool']}({json.dumps(call['resolved_args'])[:300]}) and got a result that starts: {call.get('excerpt', '')[:700]}
That result contains the value {json.dumps(fact)}.
Write the user's next message: a short question whose answer is exactly that value, which the assistant can give from what it already found, without looking anything up again. Do not state the value.
The question must pick out the one item the value belongs to by something else in the result (its name or title), so that no other value in the result could be the answer. Use only words that appear in the result or in the request.
{extra}
Reply as JSON: {{"message": "..."}}"""
        reply = chat([{"role": "system", "content": MISS_PARAM_SYSTEM}, {"role": "user", "content": body}], **(options or {}))
        try:
            text = parse_json(reply.get("content"))["message"].strip()
        except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
            extra = "Your last reply was not the required JSON."
            continue
        if not text or norm_low(fact) in norm_low(text):
            extra = "The question must not contain the value."
            continue
        out = copy.deepcopy(bp)
        out["turns"].append({"user_text": text, "expected_behavior": "answer_only", "expected_calls": [], "answer_facts": [fact]})
        out["variant_of"], out["variant_kind"] = bp["id"], "answer_from_context"
        out["id"] = new_blueprint(out["family"], out["envs"], out["persona"], out["menu_policy"], out["menu"], out["turns"], out["method_version"])["id"]
        return out
    return None
