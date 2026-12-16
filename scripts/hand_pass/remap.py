"""remap.py ENV [TOOL ...]: for every tool named (default: every tool whose recipe holds an id nothing created), replay its recipe step by step and swap each id
that neither the world nor an earlier answer holds (an id recorded from a live run) for the id of the same kind the earlier steps produced (same prefix before the
first underscore, the most recent one), then save the result through the workbench (replayed from a fresh env before it counts)."""
import os, sys, json, copy, re, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wb import *
from v1_envs import run_step, unique_keys
ID = re.compile(r"^([a-z][a-z0-9]{1,9})_[A-Za-z0-9]{10,}$")

def leaves(node, acc):
    if isinstance(node, dict):
        for v in node.values(): leaves(v, acc)
    elif isinstance(node, list):
        for v in node: leaves(v, acc)
    elif isinstance(node, str): acc.append(node)

def swap(node, table):
    if isinstance(node, dict): return {k: swap(v, table) for k, v in node.items()}
    if isinstance(node, list): return [swap(v, table) for v in node]
    if isinstance(node, str): return table.get(node, node)
    return node

def remap(E, steps, world):
    e = env(E); answers = []; table = {}; out = []; unresolved = set()
    for i, (tool, args) in enumerate(steps):
        lits = []; leaves(args, lits)
        pool = []
        for r in answers: leaves(r.get("result"), pool)
        choices = {}
        for L in dict.fromkeys(lits):
            m = ID.match(L)
            if not m or L in world or L in pool or L in table: continue
            prefix = m.group(1)
            cands = [v for v in reversed(pool) if ID.match(v) and ID.match(v).group(1) == prefix and v != L]
            if cands: choices[L] = list(dict.fromkeys(cands))[:6]
            else: unresolved.add(L)
        names = list(choices); r = None
        for combo in (itertools.product(*[choices[n] for n in names]) if names else [()]):
            trial = dict(table); trial.update(dict(zip(names, combo)))
            a = swap(copy.deepcopy(args), trial)
            r = run_step(e.clone(), tool, unique_keys(copy.deepcopy(a), f"r{i}" if i < len(steps) - 1 else "t"))
            if r.get("ok"): table = trial; break
        else:
            return None, ["step %s fails: %s" % (tool, str((r or {}).get("error"))[:80])]
        a = swap(copy.deepcopy(args), table)
        r = run_step(e, tool, unique_keys(copy.deepcopy(a), f"r{i}" if i < len(steps) - 1 else "t"))
        answers.append(r); out.append((tool, a))
    return out, sorted(unresolved)

if __name__ == "__main__":
    E = sys.argv[1]; P = json.load(open(os.path.join(REPO, "runs/v1/probe", E + ".json")))["tools"]
    tools = sys.argv[2:] or sorted(P)
    world = json.dumps(env(E).state_snapshot(), default=str); done = []; left = []
    for T in tools:
        p = P.get(T)
        if not p or not p.get("reachable") or p.get("args") is None: continue
        steps = [(c, copy.deepcopy(a)) for c, a in (p["recipe"] or [])] + [(T, copy.deepcopy(p["args"]))]
        out, un = remap(E, steps, world)
        if out is None: left.append((T, un[0])); continue
        if un or out == [(c, a) for c, a in steps]: 
            if un: left.append((T, "unresolved " + ", ".join(un)[:80]))
            continue
        try: save(E, T, out[:-1], out[-1][1], f"{T}: the ids recorded from a live run (which the world does not hold) are replaced by the ids the earlier steps created"); done.append(T)
        except AssertionError as ex: left.append((T, "save " + str(ex)[:60]))
    print(f"## {E}: remapped {len(done)}", done[:40]); print("   not remapped:", left[:40])
