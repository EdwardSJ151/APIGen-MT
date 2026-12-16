import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys,json,os
sys.path.insert(0,(REPO+"/src"))
from v1_envs import load_config, multistep_root, load_env
from v1_deps import entities_of
cfg=load_config(); root=multistep_root(cfg)
D=(REPO+"/runs/v1/deps/")
def vals(node):
    if isinstance(node,dict):
        if set(node)=={"$world","default"}: yield str(node["default"]); return
        if "$ref" in node: return
        for v in node.values(): yield from vals(v)
    elif isinstance(node,list):
        for v in node: yield from vals(v)
    elif isinstance(node,(str,int)): yield str(node)
for e in sys.argv[1:]:
    if not os.path.exists(D+e+".json"): continue
    ents=entities_of(load_env(root,e,"normal",cfg["probe"]["seed"]))
    comp={i:k for k,v in ents.items() for i in v if "/" in str(i) or ":/" in str(i)}
    if not comp: continue
    g=json.load(open(D+e+".json"))["tools"]; hits={}
    for n,t in g.items():
        for s in (t["template"] or []):
            for v in vals(s["args"]):
                if v in comp: hits.setdefault(n,(comp[v],v[:60]))
    if hits: print(f"## {e}: {len(hits)} skeletons use a composite world row name as an argument:",list(hits.items())[:4])
