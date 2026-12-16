import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, os, copy
sys.path.insert(0,(REPO+"/src"))
from v1_envs import load_config, multistep_root, load_env, run_step
from v1_blueprints import resolve_refs
from v1_deps import use_defaults
cfg=load_config(); root=multistep_root(cfg)
D=(REPO+"/runs/v1/deps/")
META={"object","has_more","next_page","total_count","count","total","next_cursor","cursor","page","limit","status","success","ok","message","code","version","request_id","kind","offset","per_page","page_size","pages","size"}
def empty(r):
    """The answer holds nothing: null, an empty list or object, or an envelope (status, count, page) around empty data."""
    if r is None or r=="" or r==[] or r=={}: return True
    if isinstance(r,dict):
        vals=[v for k,v in r.items() if k not in META]
        return all(empty(v) for v in vals) if vals else True
    if isinstance(r,list): return all(empty(v) for v in r)
    return False
for env_id in sys.argv[1:]:
    g=json.load(open(D+env_id+".json"))["tools"]; base=load_env(root,env_id,"normal",cfg["probe"]["seed"]); bad=[]; n=0
    for name,t in g.items():
        steps=t["template"]
        if not steps or t["class"]!="read": continue
        env=base.clone(); observed=[]; ok=True
        for st in steps:
            try: args=resolve_refs(use_defaults(st["args"]),observed)
            except Exception: ok=False; break
            r=run_step(env,st["tool"],copy.deepcopy(args))
            if not r.get("ok"): ok=False; break
            observed.append(r)
        if not ok: continue
        n+=1
        if empty(observed[-1].get("result")): bad.append((name,json.dumps(steps[-1]["args"])[:90]))
    os.makedirs("emptyjson",exist_ok=True); json.dump(sorted(b[0] for b in bad),open("emptyjson/"+env_id+".json","w"))
    print(f"## {env_id}: {len(bad)} of {n} read skeletons answer with nothing")
    for b in bad[:int(os.environ.get("SHOW","6"))]: print("    ",*b)
