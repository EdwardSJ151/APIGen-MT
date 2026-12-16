"""fit_scan.py ENV...: a skeleton reference whose answer holds the same value in another field that fits the argument better (graph builder picked the first holder)."""
import os, sys, json, copy
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO + "/src")
from v1_envs import load_config, multistep_root, run_step
import v1_deps as deps, v1_blueprints as bp
cfg = load_config(); root = multistep_root(cfg)
def refs(node, path, acc):
    if isinstance(node, dict):
        if deps.is_ref(node): acc.append((path, node)); return
        if set(node) == {"$world", "default"}: return
        for k, v in node.items(): refs(v, path + (k,), acc)
    elif isinstance(node, list):
        for v in node: refs(v, path, acc)
for e in sys.argv[1:]:
    g = json.load(open(f"{REPO}/runs/v1/deps/{e}.json"))["tools"]; base = deps.fresh_world(root, cfg, e); bad = {}
    for name, t in g.items():
        tp = t["template"] or []
        if not any(len(s["args"]) for s in tp[1:]): continue
        env = base.clone(); observed = []; ok = True
        for i, st in enumerate(tp):
            acc = []; refs(st["args"], (), acc)
            for path, ref in acc:
                head, _, ptr = ref["$ref"].partition("#"); j = int(head)
                if j > len(observed): continue
                answer = observed[j - 1].get("result")
                value = deps.at_path(observed[j - 1], ptr) if hasattr(deps, "at_path") else None
                if value is None: continue
                holders = [(p, f) for p, v, f in deps.leaves(answer, "/result") if str(v) == str(value)]
                chosen = deps.fit(path, st["tool"], ptr, tp[j - 1]["tool"])
                best = max((deps.fit(path, st["tool"], p, tp[j - 1]["tool"]), p) for p, f in holders) if holders else (0, ptr)
                if best[0] > chosen: bad.setdefault(name, []).append((st["tool"], path[-1] if path else "", ptr, best[1]))
            try: a = bp.resolve_refs(deps.use_defaults(copy.deepcopy(st["args"])), observed)
            except Exception: ok = False; break
            r = run_step(env, st["tool"], a)
            if not r.get("ok"): ok = False; break
            observed.append(r)
    print(f"## {e}: {len(bad)} skeletons link a field that fits worse than another holder of the same value", flush=True)
    for n, h in list(bad.items())[:int(os.environ.get("SHOW", "4"))]: print("    ", n, h[0])
