import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, os, re, collections
D=(REPO+"/runs/v1/deps/")
M=(MULTI+"/envs/")
def kinds(schema):
    t=schema.get("type") if isinstance(schema,dict) else None
    return set(t) if isinstance(t,list) else ({t} if t else set())
def value_kind(v):
    if isinstance(v,dict):
        if "$ref" in v: return "ref"
        if set(v)=={"$world","default"}: return value_kind(v["default"]) if True else None
        return "object"
    if isinstance(v,bool): return "boolean"
    if isinstance(v,int): return "integer"
    if isinstance(v,float): return "number"
    if isinstance(v,str): return "string"
    if isinstance(v,list): return "array"
    return "null"
envs=sys.argv[1:] or [l.strip() for l in open("new50.txt")]
tot=collections.Counter()
for e in envs:
    p=D+e+".json"
    if not os.path.exists(p): continue
    try: spec=json.load(open(M+e+"/spec/domain.json"))
    except Exception: continue
    sch={t["name"]:(t.get("parameters") or {}).get("properties",{}) for t in spec["tools"]}
    g=json.load(open(p))["tools"]; bad=[]
    for name,t in g.items():
        for s in (t["template"] or []):
            props=sch.get(s["tool"],{})
            for k,v in s["args"].items():
                ps=props.get(k)
                if not ps: continue
                want=kinds(ps); got=value_kind(v)
                if got=="ref" or not want: continue
                ok = got in want or (got=="integer" and "number" in want) or (got=="null" and "null" in want)
                if not ok: bad.append((name,s["tool"],k,sorted(want),got,str(v)[:40]))
    seen=set((b[1],b[2]) for b in bad)
    tot[e]=len(seen)
    if seen:
        print(f"{e}: {len(seen)} (tool,argument) pairs with a value of another type than declared")
        shown=set()
        for b in bad:
            if (b[1],b[2]) in shown: continue
            shown.add((b[1],b[2]))
            if len(shown)<=4: print("    ",b[1],b[2],"declared",b[3],"got",b[4],b[5])
print("TOTAL",sum(tot.values()))
