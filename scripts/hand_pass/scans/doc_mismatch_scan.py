"""doc_mismatch_scan.py ENV...: every linked argument (answer reference or world placeholder) whose source shares no word with the parameter's name or its documented
description. These are the only links a reader has to judge against the docs; the rest agree by name. Prints env, tool, step, argument, source, the docs sentence."""
import os, sys, json
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO + "/src")
import v1_docs, v1_deps as deps
import v1_deps_review as rv
from v1_envs import load_config, multistep_root
cfg = load_config(); root = multistep_root(cfg)
out = []
for E in sys.argv[1:]:
    g = json.load(open(f"{REPO}/runs/v1/deps/{E}.json"))["tools"]; cache = {}
    def pdoc(tool):
        if tool not in cache: cache[tool] = v1_docs.param_docs(v1_docs.tool_doc(root, E, tool, 1800))
        return cache[tool]
    n = 0
    for name, t in g.items():
        tp = t["template"] or []
        if len(tp) < 2: continue
        for i, st in enumerate(tp, 1):
            acc = []
            def walk(node, key):
                if isinstance(node, dict):
                    if deps.is_ref(node): acc.append((key, "ref", node["$ref"].partition("#")[2])); return
                    if set(node) == {"$world", "default"}: acc.append((key, "world", node["$world"])); return
                    for k, v in node.items(): walk(v, k)
                elif isinstance(node, list):
                    for v in node: walk(v, key)
            walk(st["args"], "")
            for key, kind, src in acc:
                if not key: continue
                words = rv.stems_of((src if kind == "world" else src.replace("/", " ")).replace("_", " "))
                mine = rv.stems_of(f"{key} {pdoc(st['tool']).get(key, '')}") | rv.stems_of(st["tool"].replace("_", " "))
                if words & mine: continue
                if kind == "ref" and src.rsplit("/", 1)[-1] in ("id", "uuid", "name", "key") and deps.idlike(key): continue   # a bare id field for an id argument
                out.append((E, name, i, st["tool"], key, kind, src[:60], str(pdoc(st["tool"]).get(key, ""))[:90])); n += 1
    print(f"## {E}: {n} links the docs do not confirm by wording", flush=True)
json.dump(out, open(os.path.join(REPO, "runs/v1", "doc_mismatch.json"), "w"))
