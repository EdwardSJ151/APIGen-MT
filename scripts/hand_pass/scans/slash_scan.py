import os as _os
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..","..",".."))
MULTI = _os.path.join(_os.path.dirname(REPO), "multistep-tool")
import sys,json
sys.path.insert(0,(REPO+"/src"))
from v1_envs import load_config, multistep_root, load_env
from v1_deps import entities_of
cfg=load_config(); root=multistep_root(cfg)
for e in sys.argv[1:]:
    ents=entities_of(load_env(root,e,"normal",cfg["probe"]["seed"]))
    bad={k:(len([i for i in v if "/" in str(i)]),[i for i in v if "/" in str(i)][:2]) for k,v in ents.items() if any("/" in str(i) for i in v)}
    if bad: print(e,bad)
