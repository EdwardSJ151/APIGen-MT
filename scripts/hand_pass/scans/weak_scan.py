import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, re, os, collections
sys.path.insert(0,(REPO+"/src"))
from v1_deps import idlike
D=(REPO+"/runs/v1/deps/")
envs=[l.strip() for l in open("new50.txt")] if len(sys.argv)<2 else sys.argv[1:]
mark=0
tot=0
for e in envs:
    p=D+e+".json"
    if not os.path.exists(p) or os.path.getmtime(p)<mark: continue
    g=json.load(open(p))["tools"]; weak={}
    def walk(node,key,out):
        if isinstance(node,dict):
            if "$ref" in node or set(node)=={"$world","default"}: return
            for k,v in node.items(): walk(v,k,out)
        elif isinstance(node,list):
            for v in node: walk(v,key,out)
        elif key and idlike(key) and isinstance(node,(str,int)) and not isinstance(node,bool) and str(node)!="":
            out.append((key,node))
    for name,t in g.items():
        hits=[]
        for i,s in enumerate((t["template"] or []),1):
            o=[]; walk(s["args"],"",o)
            for k,v in o: hits.append((i,s["tool"],k,v))
        if hits: weak[name]=hits
    tot+=len(weak)
    print(f"{e}: {len(weak)} of {len(g)} skeletons carry fixed id-like values")
    for n,h in list(weak.items())[:int(os.environ.get('SHOW','3'))]: print("    ",n,[(a,b,c,str(d)[:24]) for a,b,c,d in h][:3])
print("TOTAL",tot)
