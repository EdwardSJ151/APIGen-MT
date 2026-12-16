import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, os, glob
D=(REPO+"/runs/v1/deps/")
M=(MULTI+"/envs/")
envs=sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(D+"*.json"))
n=0
for e in envs:
    try: spec=json.load(open(M+e+"/spec/domain.json")); g=json.load(open(D+e+".json"))["tools"]
    except Exception: continue
    sch={t["name"]:(t.get("parameters") or {}).get("properties",{}) for t in spec["tools"]}
    seen=set()
    def check(val,ps,tool,key):
        global n
        if isinstance(val,dict):
            if "$ref" in val: return
            if set(val)=={"$world","default"}: return
        if not isinstance(ps,dict): return
        en=ps.get("enum")
        if en and not isinstance(val,(dict,list)) and val not in en and (tool,key) not in seen:
            seen.add((tool,key)); n+=1; print(f"{e}: {tool}.{key} = {str(val)[:40]!r} not in enum {en[:6]}")
        if isinstance(val,list) and isinstance(ps.get("items"),dict):
            for v in val: check(v,ps["items"],tool,key)
        if isinstance(val,dict) and isinstance(ps.get("properties"),dict):
            for k,v in val.items(): check(v,ps["properties"].get(k),tool,f"{key}.{k}")
    for t in g.values():
        for s in (t["template"] or []):
            props=sch.get(s["tool"],{})
            for k,v in s["args"].items(): check(v,props.get(k),s["tool"],k)
print("TOTAL",n)
