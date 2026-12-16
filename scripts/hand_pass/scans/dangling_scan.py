import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, os, copy
sys.path.insert(0,(REPO+"/src"))
from v1_envs import load_config, multistep_root, load_env
from v1_deps import idlike, given_values
cfg=load_config(); root=multistep_root(cfg)
D=(REPO+"/runs/v1/deps/")
def leaves(node,key):
    if isinstance(node,dict):
        if "$ref" in node or set(node)=={"$world","default"}: return
        for k,v in node.items(): yield from leaves(v,k)
    elif isinstance(node,list):
        for v in node: yield from leaves(v,key)
    elif isinstance(node,(str,int)) and not isinstance(node,bool): yield key,node
for env_id in sys.argv[1:]:
    g=json.load(open(D+env_id+".json"))["tools"]
    text=json.dumps(load_env(root,env_id,"normal",cfg["probe"]["seed"]).state_snapshot(),default=str)
    bad={}
    for name,t in g.items():
        given=set()
        for st in (t["template"] or []):
            for key,v in leaves(st["args"],""):
                s=str(v)
                if idlike(key) and len(s)>=4 and "$run" not in s and s not in text and s not in given and not s.startswith("idem"):
                    bad.setdefault(name,[]).append((st["tool"],key,s[:40]))
            given|={str(v) for _,v in leaves(st["args"],"")}
    os.makedirs("dangjson",exist_ok=True); json.dump({n:h for n,h in bad.items()},open("dangjson/"+env_id+".json","w"))
    print(f"## {env_id}: {len(bad)} of {len(g)} skeletons name an id that exists nowhere in the world")
    for n,h in list(bad.items())[:int(os.environ.get("SHOW","5"))]: print("    ",n,h[:2])
