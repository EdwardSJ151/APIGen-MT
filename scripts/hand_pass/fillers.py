"""fillers.py ENV [ENV ...]: replace the filler string `probe` that a recipe still passes (an argument the probe could not fill) with a realistic value.
The teacher proposes the value from the tool's own description and the parameter's description; the recipe is replayed on a fresh env and the value is kept only
when every call still succeeds. The result is saved through the workbench."""
import os, sys, json, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from wb import *
from v1_envs import run_step, unique_keys, load_config
from v1_llm import Chat
from v1_construct import parse_json
FILLER = "probe"
cfg = load_config()
chat = Chat(cfg["teacher"]["base_url"], cfg["teacher"].get("model"))
SYSTEM = "You fill placeholder arguments of API calls with realistic values. Reply with one JSON object and nothing else."

def spots(node, path, acc):
    if isinstance(node, dict):
        for k, v in node.items(): spots(v, path + [k], acc)
    elif isinstance(node, list):
        for i, v in enumerate(node): spots(v, path + [i], acc)
    elif node == FILLER: acc.append(path)

def put(node, path, value):
    for p in path[:-1]: node = node[p]
    node[path[-1]] = value

def describe(E, tool, path):
    try: sp = spec(E, tool)
    except Exception: return ""
    props = (sp.get("parameters") or {}).get("properties") or {}
    top = props.get(path[0]) or {}
    return f"{path[0]}: {top.get('type')} {str(top.get('description') or '')[:200]}"

def propose(E, tool, args, found):
    sp = spec(E, tool) or {}
    lines = "\n".join(f"- {'.'.join(str(p) for p in path)}: {describe(E, tool, path)}" for path in found)
    prompt = (f"Tool `{tool}`: {str(sp.get('description') or '')[:300]}\nCurrent arguments (JSON): {json.dumps(args, default=str)[:900]}\n"
              f"These arguments hold the placeholder \"{FILLER}\":\n{lines}\n"
              "Give a realistic value for each, consistent with its description and with the other arguments (a real-looking code, name, currency, query text or URL). "
              "Reply as {\"<dotted path>\": value}.")
    out = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], max_tokens=600, temperature=0.2, chat_template_kwargs={"enable_thinking": False})
    return parse_json(out.get("content"))

if __name__ == "__main__":
    for E in sys.argv[1:]:
        P = json.load(open(os.path.join(REPO, "runs/v1/probe", E + ".json")))["tools"]; done = 0; kept = 0
        for T, p in sorted(P.items()):
            if not p.get("reachable") or p.get("args") is None: continue
            steps = [[c, copy.deepcopy(a)] for c, a in (p["recipe"] or [])] + [[T, copy.deepcopy(p["args"])]]
            todo = []
            for i, (c, a) in enumerate(steps):
                acc = []; spots(a, [], acc)
                if acc: todo.append((i, acc))
            if not todo: continue
            new = copy.deepcopy(steps)
            try:
                for i, acc in todo:
                    got = propose(E, new[i][0], new[i][1], acc)
                    for path in acc:
                        key = ".".join(str(x) for x in path)
                        if key in got and got[key] not in (None, "", FILLER): put(new[i][1], path, got[key])
            except Exception as ex:
                print("  teacher failed", E, T, type(ex).__name__, str(ex)[:60]); kept += 1; continue
            e = env(E); ok = True
            for i, (c, a) in enumerate(new):
                r = run_step(e, c, unique_keys(copy.deepcopy(a), f"r{i}" if i < len(new) - 1 else "t"))
                if not r.get("ok"): ok = False; break
            if not ok: kept += 1; continue
            try: save(E, T, [(c, a) for c, a in new[:-1]], new[-1][1], f"{T}: the filler 'probe' in the arguments is replaced by a realistic value for its parameter; the call still succeeds"); done += 1
            except AssertionError: kept += 1
        print(f"## {E}: {done} recipes now carry real values, {kept} kept (the replacement made a call fail)", flush=True)
