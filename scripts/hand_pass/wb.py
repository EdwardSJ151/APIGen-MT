"""Workbench: load an env, try call sequences, save the ones that replay as hand recipes (configs/v1_recipes.json)."""
import json, os, sys, copy
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "src")
sys.path.insert(0, SRC); os.chdir(SRC)
import warnings; warnings.filterwarnings("ignore")
from v1_envs import load_config, multistep_root, load_env
CFG = load_config(); ROOT = multistep_root(CFG)
RECIPES = os.path.join(REPO, "configs", "v1_recipes.json")
_cache = {}

def env(env_id, fixture="normal"):
    if (env_id, fixture) not in _cache:
        _cache[(env_id, fixture)] = load_env(ROOT, env_id, fixture, 0)
    return _cache[(env_id, fixture)].clone()

def spec(env_id, name):
    e = _cache.get((env_id, "normal")) or env(env_id)
    for s in e.tool_specs():
        if s["name"] == name:
            return s

def show(r, n=380):
    return json.dumps(r, default=str, ensure_ascii=False)[:n]

def chain(env_id, steps, n=380, fixture="normal"):
    """steps: [(tool, args)]; args may use "@k.path" strings for answers: {"id": "@1.result.data.id"} (1-based step, dotted path)."""
    e = env(env_id, fixture); out = []
    def res(v):
        if isinstance(v, dict): return {k: res(x) for k, x in v.items()}
        if isinstance(v, list): return [res(x) for x in v]
        if isinstance(v, str) and v.startswith("@"):
            k, _, path = v[1:].partition("."); cur = out[int(k) - 1]
            for part in path.split(".") if path else []:
                cur = cur[int(part)] if isinstance(cur, list) else cur[part]
            return cur
        return v
    ok = True
    for i, (tool, args) in enumerate(steps, 1):
        a = res(args); r = e.execute(tool, copy.deepcopy(a)); out.append(r)
        print(f"{i}. {tool} {show(a, 150)}\n   -> {'OK ' if r.get('ok') else 'ERR'} {show(r.get('result') if r.get('ok') else r.get('error'), n)}")
        if not r.get("ok"): ok = False; break
    return ok, out

from v1_envs import unique_keys

def save(env_id, tool, recipe, args, why):
    """recipe/args are concrete (ids literal). Verified on a fresh env before it is written."""
    from v1_envs import run_step, unique_keys
    recipe = [[t, copy.deepcopy(a)] for t, a in recipe]                  # what is stored: the original arguments (apply renames idempotency keys itself)
    args = copy.deepcopy(args)
    e = env(env_id)
    for i, (t, a) in enumerate(recipe):                                  # verified the way apply replays it: every call with unique idempotency keys
        assert run_step(e, t, unique_keys(copy.deepcopy(a), f"r{i}")).get("ok"), f"recipe step {t} fails"
    r = e.execute(tool, unique_keys(copy.deepcopy(args), "t")); assert r.get("ok"), f"{tool} fails: {show(r.get('error'))}"
    import fcntl
    with open(RECIPES + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)                    # several hand-pass scripts save at once: read, change and write under one lock
        d = json.load(open(RECIPES)) if os.path.exists(RECIPES) else {}
        d.setdefault(env_id, {})[tool] = {"recipe": [[t, a] for t, a in recipe], "args": args, "why": why}
        tmp = RECIPES + ".tmp"
        json.dump(d, open(tmp, "w"), indent=1); os.replace(tmp, RECIPES)
    print("saved", env_id, tool)

def base(env_id, tool):
    """The verified steps (recipe + call) of a reachable tool from the probe, as chain() steps."""
    p = json.load(open(os.path.join(REPO, f"runs/v1/probe/{env_id}.json")))["tools"][tool]
    return [(t, a) for t, a in (p["recipe"] or [])] + [(tool, p["args"])]


def probe_tool(env_id, tool):
    return json.load(open(os.path.join(REPO, f"runs/v1/probe/{env_id}.json")))["tools"][tool]

def try_save(env_id, tool, args, why, recipes=None):
    """Try the call with no setup, then with each given recipe, then with the probe's own recipe; save the first that works."""
    from v1_envs import unique_keys
    cands = [[]] + ([r for r in (recipes or [])]) + [[tuple(x) for x in (probe_tool(env_id, tool)["recipe"] or [])]]
    for rec in cands:
        e = env(env_id); good = True
        for i, (t, a) in enumerate(rec):
            if not e.execute(t, unique_keys(copy.deepcopy(a), f"r{i}")).get("ok"): good = False; break
        if not good: continue
        r = e.execute(tool, unique_keys(copy.deepcopy(args), "t"))
        if r.get("ok"):
            save(env_id, tool, rec, args, why); return True
        last = r
    print("  FAIL", tool, show(last.get("error") if 'last' in dir() else "", 200)); return False

def save_chain(env_id, steps, why, fixture="normal"):
    """steps use "@k.path" references; run once, resolve them to literal ids, save [all but last] as the recipe and the last call as the tool."""
    from v1_envs import run_step, unique_keys
    e = env(env_id, fixture); out = []; concrete = []
    def res(v):
        if isinstance(v, dict): return {k: res(x) for k, x in v.items()}
        if isinstance(v, list): return [res(x) for x in v]
        if isinstance(v, str) and v.startswith("@"):
            k, _, path = v[1:].partition("."); cur = out[int(k) - 1]
            for part in path.split(".") if path else []:
                cur = cur[int(part)] if isinstance(cur, list) else cur[part]
            return cur
        return v
    for i, (tool, args) in enumerate(steps):
        a = unique_keys(res(args), f"c{i}"); r = run_step(e, tool, copy.deepcopy(a)); assert r.get("ok"), f"{tool} fails: {show(r.get('error'), 200)}"
        out.append(r); concrete.append((tool, a))
    tool, args = concrete[-1]
    # concrete args already carry unique keys; save() adds a suffix again, which keeps them unique
    save(env_id, tool, concrete[:-1], args, why)

def run_template(env_id, steps, n=100, fixture="normal", quiet=False):
    """Run skeleton steps ({"tool","args"} with {"$ref": "N#/result/..."}) on a fresh env; returns (ok, observed)."""
    import v1_deps as deps, v1_blueprints as bp
    e = env(env_id, fixture); observed = []
    for i, s in enumerate(steps, 1):
        a = bp.resolve_refs(deps.use_defaults(s["args"]), observed)
        r = e.execute(s["tool"], copy.deepcopy(a)); observed.append(r)
        if not quiet: print(f"{i}. {s['tool']} -> {'OK ' if r.get('ok') else 'ERR'} {show(r.get('result') if r.get('ok') else r.get('error'), n)}")
        if not r.get("ok"): return False, observed
    return True, observed

def bump_refs(node, start, by):
    """+by to every reference that points at a step numbered >= start."""
    if isinstance(node, dict):
        if "$ref" in node and set(node) <= {"$ref", "as"}:
            head, _, ptr = node["$ref"].partition("#"); h = int(head)
            return {**node, "$ref": f"{h + by if h >= start else h}#{ptr}"}
        return {k: bump_refs(v, start, by) for k, v in node.items()}
    if isinstance(node, list): return [bump_refs(v, start, by) for v in node]
    return node

def save_template(env_id, steps, why, fixture="normal"):
    """Run skeleton steps once, resolve every reference to the literal value it had, save the last step's tool with the others as its recipe."""
    import v1_deps as deps, v1_blueprints as bp
    from v1_envs import unique_keys
    e = env(env_id, fixture); observed = []; concrete = []
    for i, s in enumerate(steps):
        a = unique_keys(bp.resolve_refs(deps.use_defaults(s["args"]), observed), f"c{i}")
        r = e.execute(s["tool"], copy.deepcopy(a)); assert r.get("ok"), f"{s['tool']} fails: {show(r.get('error'), 200)}"
        observed.append(r); concrete.append((s["tool"], a))
    tool, args = concrete[-1]
    save(env_id, tool, concrete[:-1], args, why)
