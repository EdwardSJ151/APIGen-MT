"""audit.py ENV: replay each hand recipe of write-class tools and report calls that changed no state (vacuous writes)."""
import sys,copy
from wb import *
ENV=sys.argv[1]
d=json.load(open(RECIPES)).get(ENV,{})
spec_by={s["name"]:s for s in env(ENV).tool_specs()}
vac=[]; n=0
for tool,r in sorted(d.items()):
    if spec_by.get(tool,{}).get("class")!="write": continue
    e=env(ENV)
    try:
        for t,a in r["recipe"]: e.execute(t,copy.deepcopy(a))
        before=json.dumps({k:v for k,v in e.state_snapshot().items() if k!='meta'},sort_keys=True,default=str)
        res=e.execute(tool,copy.deepcopy(r["args"]))
        after=json.dumps({k:v for k,v in e.state_snapshot().items() if k!='meta'},sort_keys=True,default=str)
    except Exception as ex:
        print("ERR",tool,str(ex)[:80],flush=True); continue
    n+=1
    if not res["ok"]: print("FAILS",tool,flush=True); continue
    if before==after: vac.append(tool)
print("ENV",ENV,"write recipes",n,"vacuous",len(vac),vac,flush=True)
