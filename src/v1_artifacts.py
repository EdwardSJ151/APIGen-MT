"""The reproducible starting point of the generator: what the probe and the repair found, kept as plain files.

`export` writes artifacts/v1/<env>/ (recipes, edges, conglomerates) and a manifest that pins what they were made against: the env spec hash,
the env repo revision, the world, the seed and the method version. `verify` replays every recorded recipe and call on a fresh env and reports
what no longer works, so anyone can rebuild the same state from these files and the env repo alone.

    python src/v1_artifacts.py export --all
    python src/v1_artifacts.py verify --all
    python src/v1_artifacts.py publish --env <env>      # writes envs/<env>/deps/ of the env repo, which a fresh clone reads
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

if __package__:
    from .v1_arms import callable_tools
    from .v1_envs import load_config, resolve_tools, run_step, load_env, multistep_root, unique_keys
else:
    from v1_arms import callable_tools
    from v1_envs import load_config, resolve_tools, run_step, load_env, multistep_root, unique_keys

REPO = Path(__file__).resolve().parents[1]


def env_revision(root):
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes_under_envs": bool(git("status", "--porcelain", "--", "envs"))}


def export_env(config, root, env_id, out_dir):
    probe = json.loads((REPO / config["runs_dir"] / "probe" / f"{env_id}.json").read_text())
    cong_path = REPO / config["runs_dir"] / "conglomerates" / f"{env_id}.json"
    folder = Path(out_dir) / env_id
    folder.mkdir(parents=True, exist_ok=True)
    tools = {}
    for name, t in sorted(probe["tools"].items()):
        entry = {"class": t["class"], "method": t["method"], "path": t["path"], "tag": t["tag"], "plumbing": t["plumbing"], "deprecated": t["deprecated"],
                 "gated": bool(t.get("gated")), "reachable": t["reachable"], "via": t["via"]}
        if t["reachable"]:
            entry.update(recipe=t["recipe"] or [], args=t["args"], alternative_args=t.get("alts", []))
        else:
            entry.update(last_error=t["error_sample"], error_types=t["errors"])
        tools[name] = entry
    data = {"env": env_id, "world": probe["fixture"], "seed": config["probe"]["seed"], "method_version": config["method_version"], "domain_hash": probe["domain_hash"],
            "summary": {k: probe[k] for k in ("tools_total", "eligible_candidates", "reachable_eligible", "reachability", "writes_eligible", "writes_reachable")},
            "drift": probe["drift"], "pool_kinds": probe["pool_kinds"], "repaired_by_teacher": sorted(set(probe.get("repaired_by_teacher", []))),
            "edges": probe["edges"], "tools": tools}
    (folder / "recipes.json").write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False))
    (folder / "probe.json").write_text(json.dumps(probe, indent=1, sort_keys=True, ensure_ascii=False, default=str))   # the full record generation reads
    if cong_path.exists():
        (folder / "conglomerates.json").write_text(cong_path.read_text())
    for source, target in ((REPO / config["runs_dir"] / "deps" / f"{env_id}.json", "deps.json"), (REPO / config["runs_dir"] / "deps_review" / f"{env_id}.jsonl", "deps_review.jsonl")):
        if source.exists():
            (folder / target).write_text(source.read_text())
    return data["summary"]


def export(config, root, envs, out_dir):
    manifest = {"method_version": config["method_version"], "env_repo": env_revision(root), "envs": {}}
    for env_id in envs:
        manifest["envs"][env_id] = export_env(config, root, env_id, out_dir)
    manifest["config_hash"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    (Path(out_dir) / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def verify_env(config, root, env_id, out_dir):
    """Replay every reachable tool's recipe and call on a fresh env; returns (checked, failures)."""
    data = json.loads((Path(out_dir) / env_id / "recipes.json").read_text())
    spec = hashlib.sha256((Path(root) / "envs" / env_id / "spec" / "domain.json").read_bytes()).hexdigest()[:16]
    failures = [] if spec == data["domain_hash"] else [("(env spec)", f"the env spec changed: {data['domain_hash']} -> {spec}")]
    base = load_env(root, env_id, data["world"], data["seed"])
    checked = 0
    for name, t in data["tools"].items():
        if not t["reachable"]:
            continue
        checked += 1
        env = base.clone()
        ok = all(run_step(env, c, unique_keys(copy.deepcopy(a), f"r{i}")).get("ok") for i, (c, a) in enumerate(t["recipe"]))
        result = env.execute(name, unique_keys(copy.deepcopy(t["args"]), "t")) if ok else {"ok": False, "error": "a setup call failed"}
        if not result.get("ok"):
            failures.append((name, json.dumps(result.get("error"), default=str)[:160]))
    return checked, failures


def rebase(config, root, env_id, out_dir):
    """The env spec changed on purpose (a schema gained parameters or its required lists): when every recipe still replays, pin the new spec hash in the probe
    and the artifact, and take each tool's required parameters from the new spec. Returns (replayed, other failures); nothing is changed when there are failures."""
    checked, failures = verify_env(config, root, env_id, out_dir)
    other = [f for f in failures if f[0] != "(env spec)"]
    if other:
        return checked, other
    spec = hashlib.sha256((Path(root) / "envs" / env_id / "spec" / "domain.json").read_bytes()).hexdigest()[:16]
    required = {name: tool.required for name, tool in resolve_tools(root, env_id, config["envs"].get(env_id, {}).get("omit", ())).items()}
    for path in (REPO / config["runs_dir"] / "probe" / f"{env_id}.json", Path(out_dir) / env_id / "recipes.json"):
        data = json.loads(path.read_text())
        data["domain_hash"] = spec
        for name, tool in data["tools"].items():
            if "required" in tool and name in required:
                tool["required"] = required[name]
        path.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    return checked, []


def publish(config, root, env_id, out_dir):
    """`envs/<env>/deps/` of the env repo, the inputs generation reads in a fresh clone, from the exported artifacts (`export` first) and the working folder:
    the four exported files, the graph-free menus, the tools callable on the seeded world, and a manifest pinning them to the env spec."""
    runs, folder = REPO / config["runs_dir"], Path(root) / "envs" / env_id / "deps"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("probe.json", "recipes.json", "deps.json", "conglomerates.json"):
        (folder / name).write_text((Path(out_dir) / env_id / name).read_text())
    (folder / "conglomerates_free.json").write_text((runs / "conglomerates_free" / f"{env_id}.json").read_text())
    graph = json.loads((folder / "deps.json").read_text())
    (folder / "callable.json").write_text(json.dumps({"env": env_id, "deps_version": graph["deps_version"], "tools": sorted(callable_tools(graph))}, indent=1))
    probe = json.loads((folder / "probe.json").read_text())
    spec = hashlib.sha256((Path(root) / "envs" / env_id / "spec" / "domain.json").read_bytes()).hexdigest()[:16]
    if spec != probe["domain_hash"] or spec != graph["domain_hash"]:
        raise SystemExit(f"{env_id}: the probe ({probe['domain_hash']}) or the graph ({graph['domain_hash']}) was made for another env spec than {spec}")
    manifest = {"env": env_id, "deps_version": graph["deps_version"], "method_version": config["method_version"], "domain_hash": spec, "spec_sha256_16": spec, "world": probe["fixture"],
                "seed": config["probe"]["seed"], "tools": len(graph["tools"]),
                "summary": {k: probe[k] for k in ("tools_total", "eligible_candidates", "reachable_eligible", "reachability", "writes_eligible", "writes_reachable")},
                "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(folder.glob("*.json")) if p.name != "manifest.json"}}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def main(argv=None):
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["export", "verify", "rebase", "publish"])
    parser.add_argument("--env", action="append")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out", default=str(REPO / "artifacts" / "v1"))
    parser.add_argument("--config")
    options = parser.parse_args(argv)
    config = load_config(options.config)
    root = multistep_root(config)
    envs = list(config["envs"]) if options.all else options.env or []
    if options.command == "export":
        manifest = export(config, root, envs, options.out)
        for env_id, s in manifest["envs"].items():
            print(f"{env_id}: {s['reachable_eligible']}/{s['eligible_candidates']} tools reachable ({s['reachability']:.0%}), {s['writes_reachable']}/{s['writes_eligible']} writes")
        return 0
    if options.command == "publish":
        for env_id in envs:
            manifest = publish(config, root, env_id, options.out)
            print(f"{env_id}: {manifest['tools']} tools, spec {manifest['domain_hash']}")
        return 0
    if options.command == "rebase":
        for env_id in envs:
            checked, other = rebase(config, root, env_id, options.out)
            print(f"{env_id}: replayed {checked}, " + ("spec hash pinned" if not other else f"NOT pinned, {len(other)} recipes fail"))
        return 0
    bad = 0
    for env_id in envs:
        checked, failures = verify_env(config, root, env_id, options.out)
        bad += len(failures)
        print(f"{env_id}: replayed {checked}, failed {len(failures)}" + ("" if not failures else "  " + "; ".join(f"{n}: {m}" for n, m in failures[:3])))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
