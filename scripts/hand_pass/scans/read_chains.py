import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys,json
sys.path.insert(0,(REPO+"/src"))
import v1_deps
D=(REPO+"/runs/v1/deps/")
env=sys.argv[1]; lim=int(sys.argv[2]) if len(sys.argv)>2 else 400; minlen=int(sys.argv[3]) if len(sys.argv)>3 else 2
skip=int(sys.argv[4]) if len(sys.argv)>4 else 0; take=int(sys.argv[5]) if len(sys.argv)>5 else 10**6
g=json.load(open(D+env+".json"))["tools"]
rows=[(n,t) for n,t in g.items() if len(t["template"] or [])>=minlen]
print("##",env,len(g),"skeletons;",len(rows),"with",minlen,"or more steps; showing",skip,"to",min(skip+take,len(rows)))
for n,t in rows[skip:skip+take]:
    txt=v1_deps.render(t["template"],None,t.get("free_literals")).replace("\n"," ; ")
    print(f"{n}: {txt[:lim]}")
