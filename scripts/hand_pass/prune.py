"""prune.py ENV [ENV ...]: shorten the recipe of every reachable tool to the setup steps its call needs. A step is dropped when the final call, without it,
answers the byte-identical result and no later call uses a value its answer produced (an env that does not check an id exists answers the same for a delete of a
missing object) (so a read that only needed a world entity, or an unrelated read left over from a trial, goes; a step that creates what the
call consumes, or that moves the env's clock, stays). The shorter recipe is saved through the workbench (replayed on a fresh env before it counts)."""
import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys,json,copy,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from wb import *
from v1_envs import run_step, unique_keys
P_DIR=(REPO+"/runs/v1/probe/")
def leaves(node, acc):
    if isinstance(node, dict):
        for v in node.values(): leaves(v, acc)
    elif isinstance(node, list):
        for v in node: leaves(v, acc)
    elif isinstance(node, (str, int)) and not isinstance(node, bool) and len(str(node)) >= 4:
        acc.add(str(node))

def run(E, steps, tool, args):
    """(answer of the final call or None, the values each setup step's answer produced)"""
    e = env(E); produced = {}
    for oi, (t, a) in steps:
        r = run_step(e, t, unique_keys(copy.deepcopy(a), f"r{oi}"))
        if not r.get("ok") and not t.endswith("?"): return None, None
        acc = set(); leaves(r.get("result"), acc); produced[oi] = acc
    r = run_step(e, tool, unique_keys(copy.deepcopy(args), "t"))
    return (json.dumps(r, sort_keys=True, default=str) if r.get("ok") else None), produced

def final(E, steps, tool, args):
    return run(E, steps, tool, args)[0]

def consumed(E, steps, k, args, produced, world):
    """Whether a later call uses a value that the answer of step k produced and the fresh world does not hold (a step that creates what the call consumes stays,
    even where the env answers the same for an id that does not exist)."""
    used = set()
    for oi, (t, a) in steps:
        if oi > k: leaves(a, used)
    leaves(args, used)
    return any(v in used and v not in world for v in produced.get(k, ()))

for E in sys.argv[1:]:
    P=json.load(open(P_DIR+E+".json"))["tools"]; done=0; tried=0
    for T,p in sorted(P.items()):
        if not p.get("reachable") or not p.get("recipe") or p.get("args") is None: continue
        steps=[(i,(t,copy.deepcopy(a))) for i,(t,a) in enumerate(p["recipe"])]
        base,produced=run(E,steps,T,p["args"]); tried+=1
        if base is None: continue
        world=json.dumps(env(E).state_snapshot(),default=str)
        keep=list(range(len(steps)))
        for k in reversed(range(len(steps))):
            if steps[k][1][0].endswith("?"): continue
            trial=[steps[j] for j in keep if j!=k]
            if consumed(E,steps,k,p["args"],produced,world): continue
            if final(E,trial,T,p["args"])==base: keep=[j for j in keep if j!=k]
        if len(keep)<len(steps):
            new=[steps[j][1] for j in keep]
            try:
                save(E,T,new,p["args"],f"{T}: setup steps whose removal leaves the final answer byte-identical were dropped ({len(steps)-len(new)} unneeded calls)"); done+=1
            except AssertionError as ex: print("  save failed",E,T,str(ex)[:90])
    print(f"## {E}: tried {tried} recipes, shortened {done}",flush=True)
