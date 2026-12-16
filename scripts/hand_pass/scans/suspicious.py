import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys, json, os, glob, collections
sys.path.insert(0,(REPO+"/src"))
import v1_docs
from v1_deps import words_of as _w, same_thing
import re
def stem(w):
    w=w.lower()
    if w.endswith('ies') and len(w)>4: return w[:-3]+'y'
    if w.endswith('s') and len(w)>3 and not w.endswith('ss'): return w[:-1]
    return w
def words_of(t): return {stem(x) for x in _w(t)}
from v1_envs import load_config, multistep_root
root=multistep_root(load_config())
D=(REPO+"/runs/v1/deps/")
envs=sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(D+"*.json"))
tot=0
for env in envs:
    p=D+env+".json"
    if not os.path.exists(p): continue
    g=json.load(open(p))["tools"]; links=collections.OrderedDict()
    def walk(node,key,tpl,tool):
        if isinstance(node,dict):
            if "$ref" in node and set(node)<={"$ref","as"}:
                head,_,ptr=node["$ref"].partition("#"); links[(tool,key,tpl[int(head)-1]["tool"],ptr)]=1
            else:
                for k,v in node.items(): walk(v,k,tpl,tool)
        elif isinstance(node,list):
            for v in node: walk(v,key,tpl,tool)
    for t in g.values():
        for s in (t["template"] or []): walk(s["args"],"",(t["template"] or []),s["tool"])
    cache={}; bad=[]
    for (tool,arg,prod,ptr) in links:
        if tool not in cache: cache[tool]=v1_docs.param_docs(v1_docs.tool_doc(root,env,tool,2500))
        d=cache[tool].get(arg,"")
        mine=words_of(arg)|words_of(d)|words_of(tool)
        theirs=words_of(ptr.replace("/"," "))|words_of(prod)
        own=words_of(arg)
        fieldw=words_of(next((x for x in reversed(ptr.split("/")) if x and not x.isdigit()),""))
        base=(own or words_of(tool))|words_of(d)
        if not same_thing(base,theirs|fieldw):
            bad.append((tool,arg,prod,ptr,d[:70]))
    tot+=len(bad)
    print(f"## {env}: {len(links)} links, {len(bad)} suspicious")
    for b in bad[:25]: print("   ",f"{b[0]}.{b[1]} <- {b[2]}#{b[3]} | {b[4]}")
print("TOTAL",tot)
