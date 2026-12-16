from wb import *
import sys
ENV=sys.argv[1]
e=env(ENV); sn=e.state_snapshot()
print("##",ENV,{k:(len(v) if hasattr(v,'__len__') else v) for k,v in sn.items()},flush=True)
for k,v in sn.items():
    if isinstance(v,list) and v and isinstance(v[0],dict): print("T",k,json.dumps(v[0],default=str)[:260],flush=True)
p=json.load(open(os.path.join(REPO, f"runs/v1/probe/{ENV}.json")))["tools"]
for n,t in sorted(p.items()):
    if not t["reachable"] and not t["plumbing"]:
        pr=spec(ENV,n)["parameters"]; print("S",n,pr.get("required"),flush=True)
