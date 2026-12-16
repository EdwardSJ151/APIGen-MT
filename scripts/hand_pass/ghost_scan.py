"""ghost_scan.py ENV...: for every reachable tool, replace each world id among its arguments by an id that does not exist (same shape) and run it; a call that still succeeds
with data accepted an entity that is not there (the real products answer 404)."""
import sys,json,copy,re,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from wb import *
from v1_envs import run_step, unique_keys, load_env
import v1_deps as deps
def ghost(s):
    s=str(s); out=[]
    for ch in s[::-1]:
        pass
    # change the last two alphanumerics, keep the shape
    chars=list(s); n=0
    for i in range(len(chars)-1,-1,-1):
        c=chars[i]
        if c.isalnum():
            chars[i]="z" if c!="z" else "y"; n+=1
            if n==3: break
    return "".join(chars)
def swap(node,old,new):
    if isinstance(node,dict): return {k:swap(v,old,new) for k,v in node.items()}
    if isinstance(node,list): return [swap(v,old,new) for v in node]
    if isinstance(node,str): return new if node==old else node
    if isinstance(node,int) and not isinstance(node,bool) and str(node)==old: return int(new) if str(new).isdigit() else new
    return node
def leaves(node,acc):
    if isinstance(node,dict):
        for v in node.values(): leaves(v,acc)
    elif isinstance(node,list):
        for v in node: leaves(v,acc)
    elif isinstance(node,(str,int)) and not isinstance(node,bool): acc.append(node)
for E in sys.argv[1:]:
    P=json.load(open(f"{REPO}/runs/v1/probe/{E}.json"))["tools"]
    ents=deps.entities_of(load_env(ROOT,E,"normal",CFG["probe"]["seed"]),CFG["envs"][E].get("entity_ids"))
    pool={str(i) for ids in ents.values() for i in ids if len(str(i))>=6}
    bad={}; tried=0
    for T,p in sorted(P.items()):
        if not p.get("reachable") or p.get("args") is None or p.get("plumbing"): continue
        acc=[]; leaves(p["args"],acc)
        ids=[str(v) for v in acc if str(v) in pool]
        for old in dict.fromkeys(ids):
            new=ghost(old); args=swap(copy.deepcopy(p["args"]),old,new)
            e=env(E); ok=True
            for i,(c,a) in enumerate(p["recipe"] or []):
                r=run_step(e,c,unique_keys(copy.deepcopy(a),f"r{i}"))
                if not r.get("ok") and not c.endswith("?"): ok=False;break
            if not ok: continue
            tried+=1
            r=run_step(e,T,unique_keys(args,"t"))
            if r.get("ok") and r.get("result") not in (None,{},[],""): bad.setdefault(T,[]).append((old[:24],str(r.get("result"))[:50]))
    print(f"## {E}: {tried} ghost calls, {len(bad)} tools answered with data for an id that does not exist",flush=True)
    for T,h in list(bad.items())[:int(os.environ.get("SHOW","12"))]: print("   ",T,h[0])
    json.dump(bad,open(os.path.join(REPO,"runs/v1",f"ghost_{E}.json"),"w"))
