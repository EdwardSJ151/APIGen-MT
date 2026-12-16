import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys,json
sys.path.insert(0,(REPO+"/src"))
import v1_deps
D=(REPO+"/runs/v1/deps/")
env=sys.argv[1]; lim=int(sys.argv[2]) if len(sys.argv)>2 else 400
g=json.load(open(D+env+".json"))["tools"]
print("##",env,len(g),"skeletons")
for n,t in g.items():
    steps=t["template"] or []
    txt=v1_deps.render(steps,None,t.get("free_literals")).replace("\n"," ; ")
    print(f"{n}: {txt[:lim]}")
