"""regress.py snapshot|diff ENV [ENV ...] [--tag NAME]

snapshot: replay every reachable tool of the env from runs/v1/probe/<env>.json on a fresh world and store, per tool, whether the call succeeded and a hash of its answer
          (runs/v1/regression/<tag>/<env>.json). Idempotency keys and ids that depend on call order are the same on every run, so identical code gives identical hashes.
diff:     run the same replay now and compare it with the stored baseline: a tool that stopped working, or whose answer changed, is listed."""
import hashlib, json, os, sys, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wb import *
from v1_envs import run_step, unique_keys

def replay_all(env_id):
    probe = json.load(open(os.path.join(REPO, "runs/v1/probe", env_id + ".json")))["tools"]
    base = env(env_id)
    out = {}
    for name, t in sorted(probe.items()):
        if not t.get("reachable") or t.get("args") is None:
            continue
        e = base.clone(); ok = True
        try:
            for i, (c, a) in enumerate(t["recipe"] or []):
                if not run_step(e, c, unique_keys(copy.deepcopy(a), f"r{i}")).get("ok"):
                    ok = False; break
            r = e.execute(name, unique_keys(copy.deepcopy(t["args"]), "t")) if ok else {"ok": False, "error": "setup failed"}
        except Exception as ex:
            r = {"ok": False, "error": f"EXC {type(ex).__name__}: {ex}"}
        body = json.dumps(r.get("result") if r.get("ok") else r.get("error"), sort_keys=True, default=str)
        out[name] = {"ok": bool(r.get("ok")), "sha": hashlib.sha1(body.encode()).hexdigest()[:12]}
    return out

if __name__ == "__main__":
    mode = sys.argv[1]; args = sys.argv[2:]
    tag = "baseline"
    if "--tag" in args:
        i = args.index("--tag"); tag = args[i + 1]; del args[i:i + 2]
    for env_id in args:
        path = os.path.join(REPO, "runs/v1/regression", tag, env_id + ".json"); os.makedirs(os.path.dirname(path), exist_ok=True)
        now = replay_all(env_id)
        if mode == "snapshot":
            json.dump(now, open(path, "w"), indent=0); print(f"SNAPSHOT {env_id}: {len(now)} tools, {sum(v['ok'] for v in now.values())} succeed", flush=True)
        else:
            before = json.load(open(path))
            broke = [n for n in before if before[n]["ok"] and not now.get(n, {}).get("ok")]
            fixed = [n for n in now if now[n]["ok"] and not before.get(n, {}).get("ok")]
            changed = [n for n in before if before[n]["ok"] and now.get(n, {}).get("ok") and before[n]["sha"] != now[n]["sha"]]
            print(f"DIFF {env_id}: tools {len(before)}->{len(now)}; STOPPED WORKING {broke}; NEWLY WORKING {fixed}; ANSWER CHANGED {changed}", flush=True)
