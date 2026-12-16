"""sibling-create chains for one env: python sib.py ENV  (hand-run helper: for every stuck tool that names a resource, build [creator + tool(id=@creator.id)] and keep the ones that run and replay)"""
import sys,re,copy
from wb import *
ENV=sys.argv[1]
why="the object a call needs is created first by the env's own create call for that resource (creator recipe + creator call), and the call takes the new id"
VERBS={"create","post","add","new","register","get","delete","patch","update","retrieve","list","put","replace","remove","cancel","read","show","modify","set","enable","disable","verify","activate","deactivate","approve","reject","revoke","close","reopen","archive","clone","copy","download","send","execute","run","test","retry","sync","check"}
p=json.load(open(os.path.join(REPO, f"runs/v1/probe/{ENV}.json")))["tools"]
reach={n:t for n,t in p.items() if t["reachable"]}
def resource(name):
    toks=name.split("_"); pre=[]
    if re.fullmatch(r"tmf\d+|v\d+",toks[0]): pre=[toks[0]]; toks=toks[1:]
    while toks and toks[0] in VERBS: toks=toks[1:]
    while toks and toks[-1] in VERBS and len(toks)>1: toks=toks[:-1]          # tmf621_hub_get names the resource first and the verb last
    return "_".join(pre+toks)
def sing(x): return re.sub(r"(ies)$","y",re.sub(r"(?<![s])s$","",x)) if x else x
def key(name): return "_".join(sing(t) for t in resource(name).split("_"))
def creator_for(name):
    mine=key(name)
    exact=[c for c in reach if re.search(r"(^|_)(create|post|add|new|register)(_|$)",c) and key(c)==mine and c!=name]
    if exact: return sorted(exact,key=lambda c:(len(c),c))[:3]
    res=resource(name); r=res.split("_",1)[-1] if re.match(r"tmf\d+",res) else res
    pre=name.split("_")[0] if re.match(r"tmf\d+",name) else ""
    cands=[c for c in reach if (not pre or c.startswith(pre+"_")) and re.search(r"(^|_)(create|post|add|new|register)(_|$)",c) and r and (c.endswith("_"+r) or ("_"+r+"_") in c or c.endswith(r))]
    cands=[c for c in cands if r in c]
    return sorted(cands,key=lambda c:(len(c),c))[:3]
def idpath(res):
    for path in (["id"],["data","id"],["result","id"]):
        cur=res
        try:
            for k in path: cur=cur[k]
            if isinstance(cur,(str,int)): return ".".join(path)
        except Exception: pass
    return None
done=0; bad=0; skipped=0
stuck=[n for n,t in sorted(p.items()) if not t["reachable"] and not t["plumbing"] and not t.get("deprecated")]
e=env(ENV)
for n in stuck:
    req=spec(ENV,n)["parameters"].get("required",[])
    idp=[q for q in req if q=="id" or q.endswith("Id") or q.endswith("_id")]
    if not idp: skipped+=1; continue
    ok=False
    for c in creator_for(n):
        ct=reach[c]; steps=[(t,a) for t,a in (ct["recipe"] or [])]+[(c,ct["args"])]
        ee=env(ENV); out=None
        try:
            for t,a in steps: out=ee.execute(t,copy.deepcopy(a))
        except Exception: continue
        if not out or not out.get("ok"): continue
        pth=idpath(out["result"]); 
        if not pth: continue
        k=len(steps); a=dict(p[n].get("args") or {})
        for q in idp: a[q]=f"@{k}.result.{pth}"
        # concrete replay on a clone of the created state
        concrete=dict(a)
        cur=out["result"]
        for part in pth.split("."): cur=cur[part]
        for q in idp: concrete[q]=cur
        r=ee.clone().execute(n,copy.deepcopy(concrete)) if hasattr(ee,"clone") else ee.execute(n,copy.deepcopy(concrete))
        if r.get("ok"):
            try:
                save(ENV,n,steps,concrete,why); ok=True; break
            except AssertionError: pass
    done+=ok; bad+=(not ok)
print("DONE",done,"BAD",bad,"SKIPPED(no id param)",skipped,flush=True)
