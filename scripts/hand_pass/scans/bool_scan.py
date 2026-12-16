import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, os, re
D=(REPO+"/runs/v1/deps/")
M=(MULTI+"/envs/")
envs=sys.argv[1:] or [l.strip() for l in open("new50.txt")]
n=0
for e in envs:
    p=D+e+".json"
    try: spec=json.load(open(M+e+"/spec/domain.json")); g=json.load(open(p))["tools"]
    except Exception: continue
    sch={t["name"]:(t.get("parameters") or {}).get("properties",{}) for t in spec["tools"]}
    seen=set()
    for name,t in g.items():
        for s in (t["template"] or []):
            for k,v in s["args"].items():
                d=(sch.get(s["tool"],{}).get(k) or {}).get("description","")
                if not d or (s["tool"],k) in seen: continue
                if re.search(r"\b(true|false)\b",d,re.I) and not re.search(r"\b(string|id)\b",d,re.I):
                    val=v["default"] if isinstance(v,dict) and "default" in v else v
                    if isinstance(v,dict) and "$ref" in v: val="<ref>"
                    if not (isinstance(val,bool) or str(val).lower() in ("true","false","0","1")):
                        seen.add((s["tool"],k)); n+=1
                        print(f"{e}: {s['tool']}.{k} = {str(val)[:40]!r} | {d[:90]}")
print("TOTAL",n)
