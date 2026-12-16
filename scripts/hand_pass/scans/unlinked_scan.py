import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, os, copy, re
sys.path.insert(0,(REPO+"/src"))
from v1_envs import load_config, multistep_root, load_env, run_step
import v1_deps as deps, v1_blueprints as bp
cfg=load_config(); root=multistep_root(cfg)
D=(REPO+"/runs/v1/deps/")
def leaves(node,key,path=""):
    if isinstance(node,dict):
        if "$ref" in node or set(node)=={"$world","default"}: return
        for k,v in node.items(): yield from leaves(v,k,path+"/"+k)
    elif isinstance(node,list):
        for i,v in enumerate(node): yield from leaves(v,key,path+f"/{i}")
    elif isinstance(node,(str,int)) and not isinstance(node,bool): yield key,node,path
def haystack(obs):
    out=[]
    def rec(n,p):
        if isinstance(n,dict):
            for k,v in n.items(): rec(v,p+"/"+k)
        elif isinstance(n,list):
            for i,v in enumerate(n[:50]): rec(v,p+f"/{i}")
        elif isinstance(n,(str,int)) and not isinstance(n,bool): out.append((n,p))
    rec(obs,""); return out
SKIPK=re.compile(r"(limit|page|size|count|offset|amount|enabled|status|type|role|level|name|title|description|email|text|content|query|q|key|value|code|date|time|timestamp)$",re.I)
for env_id in sys.argv[1:]:
    g=json.load(open(D+env_id+".json"))["tools"]; hits=[]
    base=deps.fresh_world(root,cfg,env_id)
    for name,t in g.items():
        tp=t["template"] or []
        if len(tp)<2: continue
        env=base.clone(); observed=[]; ok=True
        for i,st in enumerate(tp):
            try: args=bp.resolve_refs(deps.use_defaults(st["args"]),observed)
            except Exception: ok=False;break
            if i>0:
                for key,v,path in leaves(st["args"],""):
                    if SKIPK.search(key or ""): continue
                    s=str(v)
                    if (isinstance(v,int) and v>=3 and v<10**9) or (isinstance(v,str) and len(s)>=6 and not s.startswith("idem")):
                        for j,ob in enumerate(observed):
                            for hv,hp in haystack(ob.get("result")):
                                if str(hv)==s: hits.append((name,i+1,st["tool"],key,s[:30],f"step{j+1}{hp}")); break
                            else: continue
                            break
            r=run_step(env,st["tool"],args)
            if not r.get("ok"): ok=False;break
            observed.append(r)
    os.makedirs("unlinkjson",exist_ok=True); json.dump(hits,open("unlinkjson/"+env_id+".json","w"))
    print(f"## {env_id}: {len(hits)} literal values equal an earlier answer but are not linked")
    for h in hits[:int(os.environ.get("SHOW","12"))]: print("   ",h)
