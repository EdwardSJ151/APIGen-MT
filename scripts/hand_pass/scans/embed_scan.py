"""embed_scan.py ENV...: skeleton arguments that hold, inside a longer text, a value an earlier answer produced (the builder links these since graph d4)."""
import os, sys, json, copy
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO + "/src")
from v1_envs import load_config, multistep_root
import v1_deps as deps, v1_blueprints as bp
from v1_envs import run_step
cfg = load_config(); root = multistep_root(cfg)
def strings(node, acc):
    if isinstance(node, dict):
        if "$ref" in node or set(node) == {"$world", "default"}: return
        for v in node.values(): strings(v, acc)
    elif isinstance(node, list):
        for v in node: strings(v, acc)
    elif isinstance(node, str): acc.append(node)
for e in sys.argv[1:]:
    g = json.load(open(f"{REPO}/runs/v1/deps/{e}.json"))["tools"]; base = deps.fresh_world(root, cfg, e); hits = {}
    for name, t in g.items():
        tp = t["template"] or []
        if len(tp) < 2: continue
        env = base.clone(); observed = []; prev_args = []; ok = True
        for i, st in enumerate(tp):
            try: a = bp.resolve_refs(deps.use_defaults(copy.deepcopy(st["args"])), observed)
            except Exception: ok = False; break
            if i:
                lits = []; strings(st["args"], lits)
                earlier = set(); [earlier.update(s) for s in (set(x for x in [] ),)]
                answers = set()
                for r in observed:
                    for ptr, value, field in deps.leaves(r.get("result")): answers.add(str(value))
                given = set(); deps_given = []
                for pa in prev_args: strings(pa, deps_given)
                given = set(deps_given)
                for text in lits:
                    inside = [v for v in answers if len(v) >= 16 and v != text and v in text and v not in given and deps.distinctive(v)]
                    if inside: hits.setdefault(name, []).append((st["tool"], text[:60]))
            r = run_step(env, st["tool"], a)
            if not r.get("ok"): ok = False; break
            observed.append(r); prev_args.append(st["args"])
    print(f"## {e}: {len(hits)} skeletons hold an earlier answer inside a longer text", flush=True)
    for n, h in list(hits.items())[:3]: print("    ", n, h[0])
