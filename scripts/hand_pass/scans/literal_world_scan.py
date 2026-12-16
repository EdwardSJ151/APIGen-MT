import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys,json,os,re,collections
sys.path.insert(0,(REPO+"/src"))
from v1_envs import load_config, multistep_root, load_env
import v1_deps as deps
cfg=load_config(); root=multistep_root(cfg)
D=(REPO+"/runs/v1/deps/")
def lits(n,key,acc):
    if isinstance(n,dict):
        if "$ref" in n or set(n)=={"$world","default"}: return
        for k,v in n.items(): lits(v,k,acc)
    elif isinstance(n,list):
        for v in n: lits(v,key,acc)
    elif isinstance(n,(str,int)) and not isinstance(n,bool): acc.append((key,n))
for e in sys.argv[1:]:
    g=json.load(open(D+e+".json"))["tools"]
    ents=deps.entities_of(load_env(root,e,"normal",cfg["probe"]["seed"]),cfg["envs"][e].get("entity_ids"))
    pool={}
    for kind,ids in ents.items():
        for i in ids: pool.setdefault(str(i),kind)
    hits=collections.defaultdict(set)
    for name,t in g.items():
        for st in (t["template"] or []):
            acc=[]; lits(st["args"],"",acc)
            for k,v in acc:
                s=str(v)
                if len(s)>=8 and s in pool: hits[name].add((st["tool"],k,s[:40],pool[s]))
    print(f"## {e}: {len(hits)} skeletons keep a world id as a plain literal",flush=True)
    for n,h in list(hits.items())[:int(os.environ.get("SHOW","4"))]: print("    ",n,sorted(h)[:2])
