import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, os, glob, re, collections
sys.path.insert(0,(REPO+"/src"))
from v1_deps import words_of, same_thing
D=(REPO+"/runs/v1/deps/")
envs=sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(D+"*.json"))
tot=0
for env in envs:
    g=json.load(open(D+env+".json"))["tools"]; hits={}
    for name,t in g.items():
        for i,s in enumerate(t["template"] or [],1):
            by=collections.defaultdict(list)
            for k,v in s["args"].items():
                if isinstance(v,dict) and "$ref" in v: by[v["$ref"]].append(k)
                elif isinstance(v,dict) and set(v)=={"$world","default"}: by["W:"+str(v["default"])].append(k)
            for ref,ks in by.items():
                if len(ks)>=2:
                    ws=[words_of(k)|set() for k in ks]
                    if not all(same_thing(ws[0],w) for w in ws[1:]):          # arguments naming different things
                        hits.setdefault((s["tool"],tuple(sorted(ks)),ref[:28]),name)
    tot+=len(hits)
    if hits:
        print(f"## {env}: {len(hits)} steps give two differently named arguments the same source")
        for (tool,ks,ref),n in list(hits.items())[:int(os.environ.get("SHOW","5"))]: print("    ",tool,ks,"<-",ref)
print("TOTAL",tot)
