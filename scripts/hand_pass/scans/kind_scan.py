"""kind_scan.py: a `$world` placeholder whose kind disagrees with the name of the argument (`creditAccountId` <- a dispute)."""
import sys,json,glob,os,re,collections
REPO=os.path.abspath(os.path.join(os.path.dirname(__file__),"..","..",".."))
sys.path.insert(0,REPO+"/src")
import v1_deps as d
D=REPO+"/runs/v1/deps/"
tot=0
for p in sorted(glob.glob(D+"*.json")):
    e=os.path.basename(p)[:-5]; hits=[]
    def walk(n,key,tool,name):
        if isinstance(n,dict):
            if set(n)=={"$world","default"}:
                k=n["$world"]
                if d.key_stem(key) and not d.agrees(key,k,tool): hits.append((name,tool,key,k))
                return
            if "$ref" in n: return
            for kk,v in n.items(): walk(v,kk,tool,name)
        elif isinstance(n,list):
            for v in n: walk(v,key,tool,name)
    for name,t in json.load(open(p))["tools"].items():
        for st in (t["template"] or []): walk(st["args"],"",st["tool"],name)
    if hits:
        tot+=len(hits); print("##",e,len(hits),sorted(set((h[2],h[3]) for h in hits))[:6])
print("TOTAL",tot)
