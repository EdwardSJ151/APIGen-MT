"""Driver of the v1 generation system.

    python src/v1_cli.py probe --all
    python src/v1_cli.py conglomerates --all
    python src/v1_cli.py generate --family mt_state --arm A --env a015_zulip --count 20 --out runs/v1/gen/A
    python src/v1_cli.py generate --family single_turn --kind parallel --env a023_jira --count 20 --out runs/v1/smoke
    python src/v1_cli.py generate --family mt_state --combo a023_jira+a016_duffel --count 10 --out runs/v1/smoke
"""

from __future__ import annotations

import argparse
import os
import hashlib
import json
import random
import re
import sys
import traceback
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from . import v1_acceptance as acceptance
    from . import v1_arms as arms
    from . import v1_axes as axes_module
    from . import v1_blueprints as blueprints
    from . import v1_construct as construct
    from . import v1_families as families
    from . import v1_ledger as ledger_module
    from . import v1_memory as memory
    from . import v1_coverage as coverage_module
    from . import v1_quota as quota_module
    from . import v1_web as web
    from .v1_envs import load_config, multistep_root, worlds_of
    from .v1_llm import Chat, TeacherUnavailable
else:
    import v1_acceptance as acceptance
    import v1_arms as arms
    import v1_axes as axes_module
    import v1_blueprints as blueprints
    import v1_construct as construct
    import v1_families as families
    import v1_ledger as ledger_module
    import v1_memory as memory
    import v1_coverage as coverage_module
    import v1_quota as quota_module
    import v1_web as web
    from v1_envs import load_config, multistep_root, worlds_of
    from v1_llm import Chat, TeacherUnavailable

RUNS = Path(__file__).resolve().parents[1]
ATTEMPTS = 3


DEPS_FILES = {"probe": "probe.json", "conglomerates": "conglomerates.json", "conglomerates_free": "conglomerates_free.json", "deps": "deps.json"}


def load_stage(config, name):
    """The probe records, the conglomerates (graph-aware or graph-free) or the dependency graphs of every env. In order: artifacts/v1 (a local export),
    the working folder runs/v1, and the committed `envs/<env>/deps/` of the env repo, which is what a fresh clone has."""
    artifacts = RUNS / "artifacts" / "v1"
    files = {"probe": "probe.json", "conglomerates": "conglomerates.json", "deps": "deps.json"}.get(name)
    folder = RUNS / config["runs_dir"] / name
    working = {p.stem: p for p in sorted(folder.glob("*.json"))} if folder.is_dir() else {}
    if files and (artifacts / "MANIFEST.json").exists():
        found = {e: artifacts / e / files for e in config["envs"] if (artifacts / e / files).exists()}
    else:
        found = dict(working)
    # An env added after the export or the working folder were made (e085) falls back to the next source, env by env: without its probe record,
    # its clocks and logs would count as state changes.
    deps = multistep_root(config) / "envs"
    found |= {e: working[e] for e in config["envs"] if e not in found and e in working}
    found |= {e: deps / e / "deps" / DEPS_FILES[name] for e in config["envs"] if e not in found and (deps / e / "deps" / DEPS_FILES[name]).exists()}
    return {e: json.loads(p.read_text()) for e, p in found.items()}


def seed_of(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def text_key(bp):
    return hashlib.sha1(re.sub(r"[^a-z0-9]+", " ", " ".join(t["user_text"] for t in bp["turns"]).lower()).encode()).hexdigest()


class Output:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.seen = set()
        self.ledger = ledger_module.Ledger(self.folder)
        for line in (self.folder / "episodes.jsonl").read_text().splitlines() if (self.folder / "episodes.jsonl").exists() else []:
            self.seen.add(json.loads(line)["text_key"])
        self.stats = Counter()

    def write(self, name, record):
        with self.lock:
            with (self.folder / name).open("a") as handle:
                handle.write(json.dumps(record, default=str) + "\n")

    def duplicate(self, key):
        with self.lock:
            if key in self.seen:
                return True
            self.seen.add(key)
            return False

    def count(self, key):
        with self.lock:
            self.stats[key] += 1


def teacher_options(config, name):
    teacher = config["teacher"]
    return {**teacher.get("options", {}), **teacher.get(name, {})}


def shorten(node, strings=300, items=30):
    """The same structure with long strings and lists cut, so it stays valid JSON."""
    if isinstance(node, str):
        return node if len(node) <= strings else node[:strings] + "…"
    if isinstance(node, (list, tuple)):
        return [shorten(n, strings, items) for n in node[:items]]
    if isinstance(node, dict):
        return {str(k): shorten(v, strings, items) for k, v in node.items()}
    return node


def debug_of(bp, episode):
    """What the teacher did next to what was expected, short enough to read in a rejection record."""
    if episode is None:
        return None
    expected = [[t["user_text"][:600], t["expected_behavior"], [[c["tool"], c.get("resolved_args", c["args"])] for c in t["expected_calls"]]] for t in bp["turns"]]
    if "proposed" in episode:
        did = [[c["tool"], c["arguments"]] for c in episode["proposed"]]
    else:
        did = [[c["turn"], c["tool"], c["arguments"], c["result"].get("ok")] for c in episode.get("calls", [])]
    text = [t["final_text"][:500] for t in episode.get("turns", [])]
    return shorten({"expected": expected, "did": did, "replies": text}, strings=600)


def solve(chat, root, config, bp, out, tags, probes=None, accept=None):
    """Teacher attempts on a blueprint; returns True when one passes every check. `accept(episode)`: a further check on a passing episode
    (tool-coverage runs: it must call a tool not called before); it returns None or the reason the episode is not kept."""
    last, episode = None, None
    for attempt in range(1, ATTEMPTS + 1):
        options = {**teacher_options(config, "rollout"), "temperature": 0.6 + 0.15 * (attempt - 1)}
        try:
            if bp["family"] in ("single_turn", "abstention"):
                episode = acceptance.rollout_calls(chat, root, bp, options)
                verdict = acceptance.score_calls(bp, episode)
            else:
                episode = acceptance.rollout(chat, root, bp, options, volatile_kinds=blueprints.volatile_of(probes, bp) if probes else None,
                                             max_context_chars=config["generation"]["max_context_chars"])
                verdict = acceptance.score(bp, episode)
        except TeacherUnavailable:
            raise
        except Exception as error:  # a crash in one rollout must not stop the run; it is a rejection with its cause
            last = {"error": f"{type(error).__name__}: {error}"}
            continue
        last = verdict
        if verdict["ok"] and accept and (why := accept(episode)):
            out.write("rejections.jsonl", {"stage": "coverage", "tags": tags, "blueprint_id": bp["id"], "reason": why})
            out.count(f"rejected_coverage/{tags['family']}")
            return False
        if verdict["ok"]:
            tags = {**tags, "failed_calls": failed_calls(episode)}
            out.write("episodes.jsonl", {"id": bp["id"], "text_key": text_key(bp), "tags": tags, "attempt": attempt, "teacher": chat.model,
                                         "blueprint": bp, "episode": episode, "verdict": verdict})
            out.count(f"accepted/{tags['family']}/{tags['variant']}")
            return True
    out.write("rejections.jsonl", {"stage": "rollout", "tags": tags, "blueprint_id": bp["id"], "verdict": last, "debug": debug_of(bp, episode)})
    out.count(f"rejected_rollout/{tags['family']}/{tags['variant']}")
    return False


def failed_calls(episode):
    return sum(1 for c in episode.get("calls", []) if not c["result"].get("ok"))


def tags_of(bp, kind=None):
    return {"family": bp["family"], "variant": bp.get("variant_kind") or kind or "base", "envs": [e["env_id"] for e in bp["envs"]],
            "conglomerates": [e["conglomerate_id"] for e in bp["envs"]], "menu_policy": bp["menu_policy"], "persona": bp["persona"],
            "turns": len(bp["turns"]), "calls": sum(len(t["expected_calls"]) for t in bp["turns"]),
            "worlds": {e["env_id"]: e["fixture"] for e in bp["envs"]}, "combo": bp.get("provenance", {}).get("combo", False), "coupled": bp.get("provenance", {}).get("coupled", False)}


TRANSFORM_ORDER = ("withheld", "tool_unavailable", "no_call_turn")


def apply_transforms(chat, root, config, probes, bp, axes, rng, out):
    """The drawn transforms applied to a validated base, in a fixed order, then one reference run. Returns the one blueprint to keep, or None when a
    drawn transform cannot apply or the result does not replay (counted and written to rejections.jsonl). The base is never kept next to it."""
    options = teacher_options(config, "text")
    builders = {"withheld": lambda b: construct.miss_param_variant(chat, b, rng, options, required=blueprints.required_params(root, b)),
                "tool_unavailable": lambda b: blueprints.miss_func_variant(b, rng),
                "no_call_turn": lambda b: construct.answerable_turn(chat, b, rng, options)}
    current = bp
    for name in TRANSFORM_ORDER:
        if not axes.get(name):
            continue
        made = builders[name](current)
        if made is None:
            out.write("rejections.jsonl", {"stage": "transform", "transform": name, "blueprint_id": bp["id"], "reason": "no candidate"})
            out.count(f"rejected_transform/{name}")
            return None
        current = made
    if axes.get("strip_enums"):
        current = {**current, "strip_enums": True}
    if current is bp:
        return bp
    checked, error = blueprints.reference_run(root, current, blueprints.drift_mode(probes, current), blueprints.volatile_of(probes, current))
    if error:
        out.write("rejections.jsonl", {"stage": "transform_reference", "blueprint_id": current["id"], "reason": error[:300]})
        out.count("rejected_transform/reference")
        return None
    checked["variant_of"] = None
    checked["variant_kind"] = "+".join(axes_module.perturbed(axes)) or None
    checked["provenance"] = {**bp.get("provenance", {})}
    return checked


def arm_context(config, probes, name, runs=RUNS):
    """What an arm uses: its clusters (graph-aware or graph-free; for B only callable tools, topped up to the old sizes), whether the skeletons
    of the graph go into the plan, and the d4 graphs."""
    setting = config["arms"][name]
    congs = load_stage(config, setting["clusters"])
    if setting["tools"] == "callable":
        for env_id, record in congs.items():
            allowed = arms.load_callable(runs / config["runs_dir"], env_id, multistep_root(config))
            record["conglomerates"] = arms.restrict(record["conglomerates"], allowed, probes[env_id], config["conglomerates"]["min_size"])
    graphs = load_stage(config, "deps") if setting["graph_info"] else None
    return {"name": name, "graph_info": setting["graph_info"], "congs": congs, "graphs": graphs}


CORPUS = []


def corpus_of(root):
    if not CORPUS:
        CORPUS.append(web.Corpus(root))
    return CORPUS[0]


def run_item(chat, root, config, probes, congs, args, item, out):
    family, kind, envs, index, slot = item
    novelty = config["generation"]["novelty"]
    rng = random.Random(seed_of(args.seed, family, kind, "+".join(envs), index))
    if family == "memory":
        build = memory.construct_scenario if kind == "scenario" else memory.construct_memory
        bp, reason = build(chat, root, config, probes, congs, envs[0], rng, index, text_options=teacher_options(config, "text"),
                           scope=out.ledger.scope(f"memory:{kind or 'plain'}:{envs[0]}", slot, index), overlap=novelty["memory_anchor_overlap"])
        if bp is None:
            out.write("rejections.jsonl", {"stage": "construct", "family": family, "env": envs[0], "index": index, "reason": reason})
            out.count("rejected_construct/memory")
            return False
        return not out.duplicate(text_key(bp)) and solve(chat, root, config, bp, out, tags_of(bp, kind))
    if family == "web_search":
        bp, reason = web.construct_web(chat, root, config, corpus_of(root), rng, index, text_options=teacher_options(config, "text"),
                                       scope=out.ledger.scope("web_search", slot, index))
        if bp is None:
            out.write("rejections.jsonl", {"stage": "construct", "family": family, "index": index, "reason": reason})
            out.count("rejected_construct/web_search")
            return False
        return not out.duplicate(text_key(bp)) and solve(chat, root, config, bp, out, tags_of(bp, kind))
    if family == "mt_state":
        return run_mt_state(chat, root, config, probes, args, envs, index, slot, rng, out)
    siblings = {e: congs[e]["conglomerates"] for e in envs}
    chosen = []
    for env_id in envs:
        pool = [c for c in siblings[env_id] if "single_turn" in c["families"]]
        if not pool:
            out.count(f"no_conglomerate/{env_id}")
            return False
        chosen.append(rng.choices(pool, weights=[c["weight"] for c in pool])[0])
    try:
        others = [c for e, cs in congs.items() if e != envs[0] for c in cs["conglomerates"] if "single_turn" in c["families"]]
        other = rng.choice(others) if others else None
        bp, reason = families.construct_single(chat, root, config, probes, chosen[0], other, rng, index, kind, text_options=teacher_options(config, "text"),
                                               scope=out.ledger.scope(f"{chosen[0]['id']}:{kind}", slot, index))
    except TeacherUnavailable:
        raise
    except Exception as error:
        traceback.print_exc()
        bp, reason = None, f"crash {type(error).__name__}: {error}"
    if bp is None:
        out.write("rejections.jsonl", {"stage": "construct", "family": family, "kind": kind, "envs": envs, "index": index, "reason": reason})
        out.count(f"rejected_construct/{family}/{kind}")
        return False
    if blueprints.validate(bp):
        out.write("rejections.jsonl", {"stage": "validate", "blueprint_id": bp["id"], "reason": blueprints.validate(bp)})
        out.count(f"rejected_validate/{family}/{kind}")
        return False
    if out.duplicate(text_key(bp)):
        out.count("duplicate")
        return False
    return solve(chat, root, config, bp, out, tags_of(bp, kind), probes)


def run_mt_state(chat, root, config, probes, args, envs, index, slot, rng, out):
    """One multi-turn episode: draw the axes, build the base for the axes that change the plan, apply the drawn transforms, keep that one."""
    arm = args.arm
    siblings = {e: arm["congs"][e]["conglomerates"] for e in envs}
    chosen = []
    for env_id in envs:
        pool = [c for c in siblings[env_id] if "mt_state" in c["families"] and (not getattr(args, "cluster", None) or c["id"] == args.cluster)]
        for name, value in (args.force or {}).items():              # a forced axis (smoke test) is drawn only on clusters that can do it
            if value is True and name in axes_module.BOOLEAN_AXES:
                pool = [c for c in pool if axes_module.capabilities([c], probes)[name]]
        if not pool:
            out.count(f"no_conglomerate/{env_id}")
            return False
        chosen.append(rng.choices(pool, weights=[c["weight"] for c in pool])[0])
    axes_rng = random.Random(seed_of(args.seed, "axes", "+".join(envs), index))      # the same draws in every arm
    axes = axes_module.draw(axes_rng, config, axes_module.capabilities(chosen, probes), force=args.force, only_perturbed=args.perturbed_only)
    for name in axes["blocked"]:
        out.count(f"axis_blocked/{name}")
    if args.perturbed_only and not axes_module.perturbed(axes):
        out.count("no_perturbation_possible")
        return False
    if axes["large_results"]:
        worlds = "skewed"
    else:
        worlds = {e: (rng.choice(worlds_of(root, e)) if args.worlds == "mix" else "normal") for e in envs}
    try:
        bp, reason = construct.construct_mt(chat, root, config, probes, chosen, siblings, rng, index, fixture=worlds, plan_options=teacher_options(config, "plan"),
                                            text_options=teacher_options(config, "text"), axes=axes, graphs=arm["graphs"], graph_info=arm["graph_info"],
                                            scope=out.ledger.scope("+".join(c["id"] for c in chosen), slot, index),
                                            similar_limit=config["generation"]["novelty"]["goal_similarity"], focus=getattr(args, "focus", None))
        if bp is not None and axes["large_results"]:
            total = blueprints.result_chars_total(bp)
            if total < config["generation"]["long_context_min_chars"]:
                bp, reason = None, f"large results too small ({total} chars)"
        if bp is not None:
            problems = blueprints.validate(bp)
            if problems:
                bp, reason = None, f"validate: {problems[:3]}"
        if bp is not None:
            bp = apply_transforms(chat, root, config, probes, bp, axes, rng, out)
            reason = "transform"
    except TeacherUnavailable:
        raise
    except Exception as error:
        traceback.print_exc()
        bp, reason = None, f"crash {type(error).__name__}: {error}"
    if bp is None:
        if reason != "transform":
            out.write("rejections.jsonl", {"stage": "construct", "family": "mt_state", "arm": arm["name"], "envs": envs, "index": index, "axes": axes, "reason": reason})
            out.count("rejected_construct/mt_state")
        return False
    problems = blueprints.validate(bp)
    if problems:
        out.write("rejections.jsonl", {"stage": "validate", "blueprint_id": bp["id"], "reason": problems})
        out.count("rejected_validate/mt_state")
        return False
    if out.duplicate(text_key(bp)):
        out.count("duplicate")
        return False
    tags = {**tags_of(bp), "arm": arm["name"], "axes": axes, "perturbed": axes_module.perturbed(axes), **({"focus": args.focus} if getattr(args, "focus", None) else {})}
    return solve(chat, root, config, bp, out, tags, probes, accept=getattr(args, "accept", None))


def drive_quota(chat, root, config, probes, congs, options, env_id, out):
    """Attempts on one env (for web search, one corpus) until it holds `options.target` accepted episodes. v1_quota decides which kind of episode each
    attempt tries: the plain episode and the perturbations for multi-turn, the call shapes for single-turn, the abstention kinds, one kind otherwise."""
    summary_path = Path(out.folder) / "quota_summary.json"
    family, settings = options.family, config["generation"]["quota"]
    shares, forced = {"plain": 1}, {}
    if family in ("mt_state", "single_turn", "abstention"):
        clusters = [c for c in congs[env_id]["conglomerates"] if family == "mt_state" and "mt_state" in c["families"] or family != "mt_state" and "single_turn" in c["families"]]
        if not clusters:
            summary_path.write_text(json.dumps({"target": 0, "accepted": 0, "attempts": 0, "by_kind": {}, "note": f"no {family} cluster in this arm's set"}))
            print(f"{env_id}: no {family} cluster", flush=True)
            return
    if family == "mt_state":
        caps = [axes_module.capabilities([c], probes) for c in clusters]
        shares = {k: v for k, v in settings["shares"].items() if k == "plain" or any(cap[k] for cap in caps)}
        forced = {k: argparse.Namespace(**{**vars(options), "force": {p: p == k for p in axes_module.PERTURBATIONS}}) for k in shares}
        writes = sum(1 for t in probes[env_id]["tools"].values() if t.get("class") == "write")
        target = quota_module.target_of(settings, writes) if options.target == "auto" else int(options.target)
    else:
        kinds = {"single_turn": families.SINGLE_KINDS, "abstention": families.ABSTENTION_KINDS}.get(family)
        shares = {k: 1 for k in kinds} if kinds else shares
        target = int(options.target)
    quota = quota_module.Quota(out.folder, target, set(shares), {**settings, "shares": shares})

    def attempt(pick, slot):
        kind, index = pick
        accepted = False
        try:
            item = (family, kind if family in ("single_turn", "abstention") else options.kind if family == "memory" else None, [env_id], index, slot)
            accepted = bool(run_item(chat, root, config, probes, congs, forced.get(kind, options), item, out))
        finally:
            quota.report(kind, accepted)

    round_size = options.workers * config["generation"]["novelty"]["round_per_worker"]
    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        while True:                       # a round never has more attempts than accepted episodes still missing, so the target is never overshot
            picks = []
            while len(picks) < min(round_size, quota.remaining()) and (pick := quota.next()) is not None:
                picks.append(pick)
            if not picks:
                break
            for future in [pool.submit(attempt, pick, slot) for slot, pick in enumerate(picks)]:
                future.result()
            out.ledger.merge()
    summary_path.write_text(json.dumps(quota.summary(), indent=1))
    print(env_id, json.dumps(quota.summary()), flush=True)


def main(argv=None):
    # the Mem0 env's worker imports a module named `main`: run from a directory that has none (not the repo root)
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("probe", "conglomerates"):
        step = sub.add_parser(name)
        step.add_argument("--env", action="append")
        step.add_argument("--all", action="store_true")
    gen = sub.add_parser("generate")
    gen.add_argument("--family", required=True, choices=["mt_state", "single_turn", "abstention", "web_search", "memory"])
    gen.add_argument("--kind", default=None)
    gen.add_argument("--env", action="append")
    gen.add_argument("--combo", action="append", help="two envs joined with +")
    gen.add_argument("--count", type=int, default=10)
    gen.add_argument("--workers", type=int, default=4)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--out", required=True)
    gen.add_argument("--arm", choices=["A", "B", "C"], default="A", help="mt_state only: A graph, B only tools callable on the seeded world, C all tools without the graph")
    gen.add_argument("--perturbed-only", action="store_true", help="mt_state only: every episode gets exactly one of the benchmark-grounded perturbations (missing value, missing tool, large results)")
    gen.add_argument("--force", help="mt_state only, JSON of axis values to force (a smoke test of every code path), e.g. '{\"failure\": true}'")
    gen.add_argument("--worlds", choices=["mix", "normal"], default="mix", help="mix: each multi-turn blueprint picks one of the env's worlds; normal: always the default world")
    gen.add_argument("--target", help="accepted episodes wanted per env (for web search, in total): a number, or `auto` for the multi-turn quota formula of the config; attempts continue until it is met, and a rerun continues from the saved state")
    gen.add_argument("--config")
    gen.add_argument("--coverage", type=float, help="mt_state only: generate on each --env until this share of its tools is called (arms rotate; see v1_coverage)")
    gen.add_argument("--used", help="with --coverage: JSON of the tools and clusters the existing data already uses (scripts/coverage_used.py)")
    options = parser.parse_args(argv)
    if options.command == "probe":
        import v1_probe  # noqa: PLC0415
        v1_probe.main((["--all"] if options.all else []) + [x for e in options.env or [] for x in ("--env", e)])
        return
    if options.command == "conglomerates":
        import v1_conglomerates  # noqa: PLC0415
        v1_conglomerates.main((["--all"] if options.all else []) + [x for e in options.env or [] for x in ("--env", e)])
        return
    config = load_config(options.config)
    root = multistep_root(config)
    probes, congs = load_stage(config, "probe"), load_stage(config, "conglomerates")
    options.force = json.loads(options.force) if options.force else None
    if options.family == "mt_state":
        options.arm = arm_context(config, probes, options.arm)
        congs = options.arm["congs"]
    teacher = config["teacher"]
    chat = Chat(teacher["base_url"], teacher.get("model"), timeout=teacher.get("timeout", 900))
    print(f"teacher {chat.model}", flush=True)
    if options.family == "mt_state" and options.coverage:
        arms_used = [options.arm if options.arm["name"] == n else arm_context(config, probes, n) for n in ("A", "C", "B")]
        for env_id in options.env:
            folder = Path(options.out) / env_id
            outputs = {a["name"]: Output(folder / a["name"]) for a in arms_used}
            coverage_module.drive_coverage(run_item, chat, root, config, probes, argparse.Namespace(**{**vars(options), "out": str(folder)}), env_id, arms_used, outputs)
        return
    out = Output(options.out)
    if options.target:
        for env_id in options.env or (["a005_tavily"] if options.family == "web_search" else []):
            drive_quota(chat, root, config, probes, congs, options, env_id, out)
        return
    groups = [[e] for e in options.env or []] + [c.split("+") for c in options.combo or []]
    if options.family == "web_search":
        groups = [["a005_tavily"]]
    kinds = [options.kind] if options.kind else (list(families.SINGLE_KINDS) if options.family == "single_turn" else list(families.ABSTENTION_KINDS) if options.family == "abstention" else [None])
    items = [(options.family, kinds[i % len(kinds)], envs, i, i) for envs in groups for i in range(options.count)]
    started = time.time()

    def guarded(item):
        try:
            run_item(chat, root, config, probes, congs, options, item, out)
        except TeacherUnavailable as error:
            print(f"teacher lost: {error}", file=sys.stderr, flush=True)
            raise

    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        list(pool.map(guarded, items))
    out.ledger.merge()
    summary = {"seconds": round(time.time() - started, 1), "teacher": chat.model, "calls": chat.calls, "prompt_tokens": chat.prompt_tokens, "completion_tokens": chat.completion_tokens,
               "stats": dict(sorted(out.stats.items())), "method_version": config["method_version"]}
    label = "-".join(filter(None, [options.family, options.kind, "+".join("+".join(g) for g in groups)]))[:80]
    (Path(options.out) / f"summary-{label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
