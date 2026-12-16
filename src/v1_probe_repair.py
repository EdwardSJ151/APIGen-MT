"""Probe repair: make the tools that need an entity created first reachable.

The rule-based probe cannot build every chain (an order, then a change request on it, then the change). For a tool it left unreachable
because something it needs does not exist, the teacher acts as an agent on a scratch copy of the env: it calls the tools that create or
look up what is missing, sees the real results, and goes on until a call to the target tool succeeds. The sequence of successful calls
is the tool's recipe, and it only counts when it replays cleanly from a fresh env. Tools unlocked in one wave serve as setup in the next.

    python src/v1_probe_repair.py --env a018_medusa --waves 3 --workers 3
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __package__:
    from . import v1_docs
    from .v1_envs import changed_rows, load_config, run_step, load_env, multistep_root, unique_keys
    from .v1_llm import Chat
    from .v1_probe import Pool, stems
    from .v1_session import openai_tools
else:
    import v1_docs
    from v1_envs import changed_rows, load_config, run_step, load_env, multistep_root, unique_keys
    from v1_llm import Chat
    from v1_probe import Pool, stems
    from v1_session import openai_tools

CHAIN = re.compile(r"does not exist|doesn.?t exist|requires the key to exist|not found|no such|unknown|expired|no longer|NOGROUP|NOSCRIPT|key does not", re.I)
ROUTE_GAP = re.compile(r"^Cannot (GET|POST|PUT|PATCH|DELETE) /", re.I)     # the env has no such route: an env gap, not a missing entity
ID = re.compile(r"\b[A-Za-z]+_[0-9A-Za-z]{10,}\b")
NUDGES = 3
MAX_STEPS = 14
GIVE_UP_AFTER = 6
DEEP_STEPS, DEEP_GIVE_UP = 24, 10     # the second pass over what the first could not do
ATTEMPTS = 2
HELPERS = 26
SYSTEM = (
    "You are exercising a simulated product to make one tool work. Your goal: get a call to the target tool to succeed (a result that is not an error). "
    "The target tool needs something that does not exist yet, or an id you do not have. First look up what already exists with the list and get tools "
    "(regions, customers, products, accounts, whatever the target depends on) and copy real ids from their results; create what is still missing; then call "
    "the target. Read every result you get back. As soon as the target call succeeds, stop and reply DONE. "
    "When a call fails because a value is not valid (a shipping option, a variant, a plan), look up the valid ones with the list tools for that "
    "resource instead of guessing again. Ids you make up do not exist: take every id from the results of earlier calls (or from the real values you are given). Some tools may fail until their "
    "own prerequisites exist, so create those first. Do not give up early, and do not repeat a call that failed in the same way."
)


def words(name):
    """The words of a tool name; two-letter module prefixes count (cf_, ts_, bf_ are Redis modules)."""
    return set(re.findall(r"[a-z]{2,}", name)) - {"get", "list", "create", "update", "delete", "set", "post", "put", "patch", "all", "the", "id", "ids"}


def helpers(target, probe, limit=HELPERS):
    """Tools the agent can use: those sharing words with the target (creators first, working ones first), then entry reads. Tools the probe could
    not reach are included on purpose: the agent may find how to call them, and every success along the way proves that tool reachable too."""
    mine = words(target)
    scored = []
    for name, tool in probe["tools"].items():
        if tool["plumbing"] or tool["deprecated"] or tool.get("gated") or name == target:
            continue
        overlap = len(mine & words(name))
        entry = tool["reachable"] and tool["class"] == "read" and not tool["required"]
        if overlap or entry:
            scored.append((-overlap, tool["class"] != "write", not tool["reachable"], not entry, name))
    return [n for *_, n in sorted(scored)[:limit]]


def sibling_chains(target, probe, limit=3):
    """Verified call sequences that end at the reachable tools most like the target, writes first: starting from one of them puts the world in a
    state the target is likely to need (a return with items, an exchange with a shipping method), and the agent only has to finish the last steps."""
    mine = words(target)
    scored = []
    for name, tool in probe["tools"].items():
        overlap = len(mine & words(name))
        same_module = name.split("_")[0] == target.split("_")[0] and len(name.split("_")[0]) <= 3     # ts_range and ts_add: Redis module commands share only their prefix
        if (overlap >= 2 or (overlap >= 1 and same_module)) and tool["reachable"] and tool.get("args") is not None and not tool["plumbing"] and name != target:
            scored.append((-overlap, tool["class"] != "write", len(tool["recipe"] or []), name))
    return [[*(probe["tools"][n]["recipe"] or []), [n, probe["tools"][n]["args"]]] for *_, n in sorted(scored)[:limit]]


ARGUMENT_ERROR = re.compile(r"invalid|required|must |mandatory|missing|absent|unprocess|schema|expected|cannot be blank|can't be blank|too few", re.I)


def targets(probe, chain_only=True, arguments_only=False):
    out = []
    for name, tool in probe["tools"].items():
        if tool["reachable"] or tool["plumbing"] or tool["deprecated"] or tool.get("gated"):
            continue
        if ROUTE_GAP.search(tool["error_sample"] or ""):
            continue
        if chain_only and not CHAIN.search(tool["error_sample"] or ""):
            continue
        if arguments_only and not ARGUMENT_ERROR.search(tool["error_sample"] or ""):
            continue
        out.append(name)
    return sorted(out, key=lambda n: (probe["tools"][n]["class"] != "write", n))


def short(value, limit=2500):
    text = json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"


def start_from(env, prefix):
    """Run a verified sequence on the scratch env; returns the transcript of it as chat messages, or None if it does not run."""
    messages = []
    for i, (name, args) in enumerate(prefix):
        result = env.execute(name, copy.deepcopy(args))
        if not result.get("ok"):
            return None
        call_id = f"seed{i}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": short(result)})
    return messages


def agent_attempt(chat, root, config, env_id, probe, specs, entities, target, options, trace=None, max_steps=MAX_STEPS, give_up=GIVE_UP_AFTER, prefix=None):
    """One try: the teacher calls tools on a scratch env until the target succeeds. Returns (recipe, args) or None.
    With a prefix, those calls have already run (their answers are in the conversation) and the recipe includes them."""
    env = load_env(root, env_id, "normal", config["probe"]["seed"])
    names = [target, *helpers(target, probe)]
    for name, _ in prefix or []:
        if name not in names:
            names.append(name)
    menu = [{"name": n, "class": specs[n]["class"], "description": specs[n].get("description", ""), "parameters": specs[n].get("parameters", {})} for n in names]
    error = ID.sub("<id>", probe["tools"][target]["error_sample"] or "")
    shapes = "\n".join(d for d in (v1_docs.object_doc(root, env_id, n, 600) for n in names[:7]) if d)
    helper_docs = "\n\n".join(d for d in (v1_docs.tool_doc(root, env_id, n, 1500) for n in names[1:4]) if d)
    first = (f"Product notes (from its documentation):\n{v1_docs.background(root, env_id, 4500)}\n\n"
             f"Documentation of the target tool:\n{v1_docs.tool_doc(root, env_id, target)}\n\n"
             f"Documentation of the closest helper tools (their parameters, exactly as the product wants them):\n{helper_docs}\n\n"
             f"What the target and some of the other tools return (member names and types):\n{shapes}\n\n"
             f"Target tool: {target}\nIt failed before with: {error}\nReal values that exist in the world: {short(entities, 1200)}\n"
             f"Tools you can use: {', '.join(names)}.")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": first}]
    done = []
    if prefix:
        seeded = start_from(env, prefix)
        if seeded is None:
            return None, "the starting sequence did not run"
        messages += seeded + [{"role": "user", "content": f"The calls above already ran in this world, so what they created exists now. Use their real ids and answers. Finish with {target}."}]
        done = [[n, a] for n, a in prefix]
    if trace is not None:
        trace.extend(messages)
        messages = trace
    nudges, failures, last_error = 0, 0, ""
    for _ in range(max_steps):
        message = chat(messages, tools=openai_tools(menu), **options)
        calls = message.get("tool_calls") or []
        entry = {"role": "assistant", "content": message.get("content") or ""}
        if calls:
            entry["tool_calls"] = [{"id": c.get("id") or f"c{i}", "type": "function",
                                    "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]
                                                 if isinstance(c["function"]["arguments"], str) else json.dumps(c["function"]["arguments"])}}
                                   for i, c in enumerate(calls)]
        messages.append(entry)
        if not calls:
            if nudges >= NUDGES:
                return None, last_error
            nudges += 1
            messages.append({"role": "user", "content": f"The target tool {target} has not succeeded yet. Keep going with tool calls: look at the state, create what is missing, then call it."})
            continue
        for call in entry["tool_calls"]:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = None
            if name not in names or not isinstance(args, dict):
                result = {"ok": False, "error": {"type": "unknown_tool", "message": "not a tool you can use, or the arguments are not a JSON object"}}
            else:
                result = env.execute(name, copy.deepcopy(args))
                if result.get("ok"):
                    done.append([name, args])
                    failures = 0
                    if name == target:
                        return (done[:-1], args), ""
            if not result.get("ok"):
                failures += 1
                last_error = f"{name}: {short(result.get('error'), 200)}"
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": short(result)})
        if failures >= give_up:
            return None, last_error
    return None, last_error


def replays(root, config, env_id, recipe, target, args):
    """The recipe and the target call succeed in order on a fresh env: the proof a recipe is deterministic.
    Returns (result, rows the target call changed) or None."""
    env = load_env(root, env_id, "normal", config["probe"]["seed"])
    for i, (name, a) in enumerate(recipe):
        if not run_step(env, name, unique_keys(copy.deepcopy(a), f"r{i}")).get("ok"):
            return None
    before = env.state_snapshot()
    result = env.execute(target, unique_keys(copy.deepcopy(args), "t"))
    if not result.get("ok"):
        return None
    return result, len([c for c in changed_rows(before, env.state_snapshot()) if c[0] != "meta"])


def minimize(root, config, env_id, recipe, target, args, wrote):
    """Drop every setup step the target call does not need (it still succeeds, and still changes state if it did)."""
    recipe = list(recipe)
    for i in reversed(range(len(recipe))):
        trial = recipe[:i] + recipe[i + 1:]
        outcome = replays(root, config, env_id, trial, target, args)
        if outcome is not None and (outcome[1] > 0) == (wrote > 0):
            recipe = trial
    return recipe


LOG_LOCK = threading.Lock()


def log_outcome(config, env_id, target, fixed, errors):
    path = Path(__file__).resolve().parents[1] / config["runs_dir"] / "probe" / "repair_log.jsonl"
    with LOG_LOCK, path.open("a") as handle:
        handle.write(json.dumps({"env": env_id, "tool": target, "fixed": fixed, "last_errors": errors}, ensure_ascii=False) + "\n")


def repair_one(chat, root, config, env_id, probe, specs, entities, target, deep=False, seeded=False):
    errors = []
    prefixes = sibling_chains(target, probe, 3) if seeded else []
    if seeded and not prefixes:
        log_outcome(config, env_id, target, False, ["no similar reachable tool to start from"])
        return None
    for attempt in range(len(prefixes) if seeded else ATTEMPTS):
        options = {**config["teacher"].get("options", {}), "max_tokens": 6000, "temperature": 0.6 + 0.2 * attempt,
                   **({"chat_template_kwargs": {"enable_thinking": False}} if attempt == 0 else {})}
        found, last_error = agent_attempt(chat, root, config, env_id, probe, specs, entities, target, options,
                                          max_steps=DEEP_STEPS if deep else MAX_STEPS, give_up=DEEP_GIVE_UP if deep else GIVE_UP_AFTER,
                                          prefix=prefixes[attempt] if seeded else None)
        if found is None:
            errors.append(last_error)
            continue
        recipe, args = found
        outcome = replays(root, config, env_id, recipe, target, args)
        if outcome is not None:
            result, wrote = outcome
            recipe = minimize(root, config, env_id, recipe, target, args, wrote)
            log_outcome(config, env_id, target, True, [])
            return {"recipe": recipe, "args": args, "via": "teacher_repair", "result_bytes": len(json.dumps(result.get("result"), default=str)),
                    "wrote": wrote, "chain": [*recipe, [target, args]]}
        errors.append("the sequence did not replay from a fresh env")
    log_outcome(config, env_id, target, False, errors)
    return None


def apply(probe, name, result):
    """The target is reachable with its recipe; so is every other unreachable tool the successful chain called, with the calls before it."""
    entry = probe["tools"][name]
    entry.update(reachable=True, via=result["via"], recipe=result["recipe"], args=result["args"], result_bytes=result["result_bytes"], wrote=result["wrote"])
    for i, (tool, args) in enumerate(result["chain"][:-1]):
        other = probe["tools"].get(tool)
        if other and not other["reachable"]:
            other.update(reachable=True, via="teacher_repair", recipe=result["chain"][:i], args=args, result_bytes=0)
            probe.setdefault("repaired_by_teacher", []).append(tool)
    for setup_tool in sorted({t for t, _ in result["recipe"]}):
        probe["edges"].append({"from": setup_tool, "to": name, "param": "(setup)", "kinds": ["setup"]})
    probe.setdefault("repaired_by_teacher", []).append(name)


def refresh(probe):
    eligible = [n for n, t in probe["tools"].items() if not t["plumbing"] and not t["deprecated"] and not t.get("gated")]
    reach = [n for n in eligible if probe["tools"][n]["reachable"]]
    probe["reachable_eligible"], probe["reachability"] = len(reach), round(len(reach) / max(1, len(eligible)), 3)
    probe["writes_reachable"] = len([n for n in eligible if probe["tools"][n]["class"] == "write" and probe["tools"][n]["reachable"]])


def minimize_all(root, config, env_id, path):
    """Shorten the recipe of every reachable tool to the steps it needs (flow-derived recipes are whole test flows) and record what its call changes."""
    probe = json.loads(path.read_text())
    before = after = demoted = 0
    for name, tool in probe["tools"].items():
        if not tool["reachable"] or tool["args"] is None or tool["plumbing"]:
            continue
        recipe = tool["recipe"] or []
        outcome = replays(root, config, env_id, recipe, name, tool["args"])
        if outcome is None:
            # the recorded recipe no longer replays: it works without setup, or it is not reachable after all (and goes back to the repair)
            outcome = replays(root, config, env_id, [], name, tool["args"])
            if outcome is None:
                tool.update(reachable=False, via=None, recipe=None, error_sample="the recorded recipe no longer replays: the entity it needs does not exist")
                demoted += 1
                continue
            recipe = []
        before += len(recipe)
        recipe = minimize(root, config, env_id, recipe, name, tool["args"], outcome[1]) if recipe else recipe
        after += len(recipe)
        tool["recipe"], tool["wrote"] = recipe, outcome[1]
    path.write_text(json.dumps(probe, indent=1, sort_keys=True, default=str))
    refresh(probe)
    path.write_text(json.dumps(probe, indent=1, sort_keys=True, default=str))
    print(f"{env_id}: recipe steps {before} -> {after}; demoted (recipe no longer replays): {demoted}", flush=True)


def apply_manual(root, config, env_id, probe, path):
    """Recipes written by hand (configs/v1_recipes.json): each is replayed from a fresh env before it counts, and replaces any earlier recipe of that tool."""
    entries = json.loads(path.read_text()).get(env_id, {}) if path.exists() else {}
    done = []
    for name, entry in sorted(entries.items()):
        if name not in probe["tools"]:
            continue
        outcome = replays(root, config, env_id, entry["recipe"], name, entry["args"])
        if outcome is None:
            print(f"{env_id}: manual recipe for {name} does not replay; not applied", flush=True)
            continue
        result, wrote = outcome
        apply(probe, name, {"recipe": entry["recipe"], "args": entry["args"], "via": "manual", "wrote": wrote,
                            "result_bytes": len(json.dumps(result.get("result"), default=str)), "chain": [*entry["recipe"], [name, entry["args"]]]})
        done.append(name)
    return done


def main(argv=None):
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", action="append", required=True)
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, help="most tools per wave (a trial)")
    parser.add_argument("--minimize", action="store_true", help="only shorten every recorded recipe to the steps its tool needs (no teacher calls)")
    parser.add_argument("--deep", action="store_true", help="a second pass with a larger budget (24 steps, 10 failures) over what is still stuck")
    parser.add_argument("--seeded", action="store_true", help="start each attempt from the verified sequence of a similar reachable tool")
    parser.add_argument("--manual", action="store_true", help="apply the hand-written recipes of configs/v1_recipes.json (each replayed before it counts)")
    parser.add_argument("--arguments", action="store_true", help="also try tools whose error says an argument was wrong (not the always-failing ones)")
    parser.add_argument("--all-causes", action="store_true", help="also try tools that failed for another reason than a missing entity")
    parser.add_argument("--config")
    options = parser.parse_args(argv)
    config = load_config(options.config)
    root = multistep_root(config)
    teacher = config["teacher"]
    runs = Path(__file__).resolve().parents[1] / config["runs_dir"] / "probe"
    if options.minimize:
        for env_id in options.env:
            minimize_all(root, config, env_id, runs / f"{env_id}.json")
        return
    if options.manual:
        for env_id in options.env:
            probe = json.loads((runs / f"{env_id}.json").read_text())
            done = apply_manual(root, config, env_id, probe, Path(__file__).resolve().parents[1] / "configs" / "v1_recipes.json")
            refresh(probe)
            (runs / f"{env_id}.json").write_text(json.dumps(probe, indent=1, sort_keys=True, default=str))
            print(f"{env_id}: manual recipes applied for {done}; reachable {probe['reachable_eligible']} ({probe['reachability']:.0%})", flush=True)
        return
    chat = Chat(teacher["base_url"], teacher.get("model"))
    for env_id in options.env:
        path = runs / f"{env_id}.json"
        probe = json.loads(path.read_text())
        env = load_env(root, env_id, "normal", config["probe"]["seed"])
        specs = {s["name"]: s for s in env.tool_specs()}
        pool = Pool()
        pool.seed(env.state_snapshot())
        wanted = {k for t in probe["tools"].values() for p in t["required"] for k in stems(p)}
        entities = {k: [v for v, _, _ in pool.kinds[k][:3]] for k in sorted(pool.kinds) if pool.kinds[k] and k in wanted}
        before = probe["reachable_eligible"]
        for wave in range(1, options.waves + 1):
            todo = targets(probe, chain_only=not (options.all_causes or options.arguments), arguments_only=options.arguments)[: options.limit]
            if not todo:
                break
            fixed = []
            with ThreadPoolExecutor(max_workers=options.workers) as executor:
                futures = {executor.submit(repair_one, chat, root, config, env_id, probe, specs, entities, n, options.deep, options.seeded): n for n in todo}
                for done_count, future in enumerate(as_completed(futures), 1):
                    result = future.result()
                    if result:
                        # a tool unlocked now is a helper for the attempts still running
                        apply(probe, futures[future], result)
                        fixed.append(futures[future])
                    if done_count % 5 == 0 or result:
                        refresh(probe)
                        path.write_text(json.dumps(probe, indent=1, sort_keys=True, default=str))
            refresh(probe)
            path.write_text(json.dumps(probe, indent=1, sort_keys=True, default=str))
            print(f"{env_id} wave {wave}: tried {len(todo)}, fixed {len(fixed)}; reachable {probe['reachable_eligible']} ({probe['reachability']:.0%})", flush=True)
            if not fixed:
                break
        print(f"{env_id}: reachable {before} -> {probe['reachable_eligible']}", flush=True)


if __name__ == "__main__":
    main()
