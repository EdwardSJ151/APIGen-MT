import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import subprocess, sys, glob, os, re, json
D=(REPO+"/runs/v1/deps/")
PY=os.path.expanduser("~/miniconda3/envs/apigen-v1/bin/python")
envs=sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(D+"*.json"))
def run(script,e):
    r=subprocess.run([PY if script in("suspicious.py","weak_scan.py") else "python3",script,e],capture_output=True,text=True)
    return r.stdout
print(f"{'env':36} {'skel':>5} {'unb':>4} {'links':>5} {'susp':>4} {'weak%':>5} {'type':>4} {'bool':>4} {'loose':>5} {'enum':>4}")
for e in envs:
    g=json.load(open(D+e+".json")); n=len(g["tools"]); unb=len(g.get("unbuilt",[]))
    s=run("suspicious.py",e); m=re.search(r"(\d+) links, (\d+) suspicious",s); links,susp=(m.group(1),m.group(2)) if m else ("?","?")
    w=run("weak_scan.py",e); m=re.search(r": (\d+) of (\d+) skeletons carry",w); weak=round(100*int(m.group(1))/max(1,int(m.group(2)))) if m else 0
    t=run("type_scan.py",e); m=re.search(r"TOTAL (\d+)",t); ty=m.group(1) if m else "?"
    b=run("bool_scan.py",e); bo=re.search(r"TOTAL (\d+)",b).group(1)
    l=run("loose_scan.py",e); lo=re.search(r"TOTAL (\d+)",l).group(1)
    en=run("enum_scan.py",e); ee=re.search(r"TOTAL (\d+)",en).group(1)
    print(f"{e:36} {n:5} {unb:4} {links:>5} {susp:>4} {weak:>5} {ty:>4} {bo:>4} {lo:>5} {ee:>4}",flush=True)
