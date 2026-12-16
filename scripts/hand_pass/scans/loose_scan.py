import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, os, glob, re
D=(REPO+"/runs/v1/deps/")
M=(MULTI+"/envs/")
envs=sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(D+"*.json"))
n=0
for e in envs:
    try: spec=json.load(open(M+e+"/spec/domain.json")); g=json.load(open(D+e+".json"))["tools"]
    except Exception: continue
    sch={t["name"]:(t.get("parameters") or {}).get("properties",{}) for t in spec["tools"]}
    seen=set()
    for t in g.values():
        for s in (t["template"] or []):
            for k,v in s["args"].items():
                if isinstance(v,dict): continue
                if not isinstance(v,(int,float)) or (s["tool"],k) in seen: continue
                ps=sch.get(s["tool"],{}).get(k) or {}
                kinds=ps.get("type"); kinds=set(kinds) if isinstance(kinds,list) else {kinds}
                d=ps.get("description","")
                quoted=len(re.findall(r"['`\"][A-Za-z_][A-Za-z_ \-]{2,}['`\"]",d))
                if "string" in kinds and (quoted>=2 or re.search(r"separated|comma|semicolon|one of|can be",d,re.I)) and not re.search(r"\b(number|integer|count|seconds|minutes|days|amount|limit|offset|size|page)\b",d,re.I):
                    seen.add((s["tool"],k)); n+=1; print(f"{e}: {s['tool']}.{k} = {v!r} | {sorted(x for x in kinds if x)} | {d[:110]}")
print("TOTAL",n)
