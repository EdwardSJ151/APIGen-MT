"""claude_review.py ENV [TOOL ...]: print, for each skeleton with two or more steps, every argument taken from an earlier answer or from a world entity next to what
the docs say that parameter takes, so a person reads the same evidence the checker used. Tools default to the ones listed in need_review.json."""
import os, sys, json
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO + "/src")
import v1_docs, v1_deps as deps
from v1_envs import load_config, multistep_root
cfg = load_config(); root = multistep_root(cfg)
E = sys.argv[1]; tools = sys.argv[2:]
g = json.load(open(f"{REPO}/runs/v1/deps/{E}.json"))["tools"]
def links(node, key, acc):
    if isinstance(node, dict):
        if deps.is_ref(node): acc.append((key, "answer of step %s field %s" % (node["$ref"].partition("#")[0], node["$ref"].partition("#")[2].replace("/result/", "").rsplit("/", 1)[-1] + (" (inside text)" if "before" in node or "after" in node else "")))); return
        if set(node) == {"$world", "default"}: acc.append((key, "world " + node["$world"])); return
        for k, v in node.items(): links(v, k, acc)
    elif isinstance(node, list):
        for v in node: links(v, key, acc)
for name in tools:
    t = g[name]; tp = t["template"]
    print(f"### {name}")
    for i, st in enumerate(tp, 1):
        pd = v1_docs.param_docs(v1_docs.tool_doc(root, E, st["tool"], 1800))
        acc = []; links(st["args"], "", acc)
        head = f"  {i}. {st['tool']}"
        if i < len(tp): print(head)
        else: print(head + "   <- goal")
        seen = set()
        for k, src in acc:
            if (k, src) in seen: continue
            seen.add((k, src))
            print(f"       {k} <- {src} | docs: {str(pd.get(k, '(not documented)'))[:140]}")
