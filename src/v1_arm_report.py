"""Side-by-side report of generation folders (one per arm or smoke run): what was accepted and rejected, the realised axis mix, depth,
and the manipulation check (the share of accepted episodes that call a tool which needs setup, i.e. one arm B cannot show).

    python src/v1_arm_report.py runs/v1/gen/A runs/v1/gen/B runs/v1/gen/C
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .v1_arms import load_callable
    from .v1_envs import load_config, multistep_root
else:
    from v1_arms import load_callable
    from v1_envs import load_config, multistep_root

RUNS = Path(__file__).resolve().parents[1] / "runs" / "v1"


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def report(folder, callable_cache):
    folder = Path(folder)
    episodes, rejections = read_lines(folder / "episodes.jsonl"), read_lines(folder / "rejections.jsonl")
    perturbed, depth, dependent, repair = Counter(), Counter(), 0, []
    for record in episodes:
        axes = record["tags"].get("axes") or {}
        perturbed.update(record["tags"].get("perturbed") or [])
        perturbed["menu:" + str(axes.get("menu"))] += 1
        calls = [c for t in record["blueprint"]["turns"] for c in t["expected_calls"]]
        depth[min(len(calls) // 3 * 3, 12)] += 1
        for env_id in record["tags"]["envs"]:
            callable_cache.setdefault(env_id, load_callable(RUNS, env_id, multistep_root(load_config())))
        if any(c["tool"] not in callable_cache[record["tags"]["envs"][0]] for c in calls):
            dependent += 1
        repair.append(record["blueprint"]["provenance"].get("repair_rounds", 0))
    stages = Counter(r["stage"] + (":" + str(r.get("transform")) if r.get("transform") else "") for r in rejections)
    total = len(episodes)
    return {"folder": folder.name, "accepted": total, "rejected_by_stage": dict(stages),
            "plain_share": round(sum(1 for r in episodes if not r["tags"].get("perturbed")) / max(1, total), 2),
            "axes": dict(sorted(perturbed.items())), "calls_per_episode_histogram": dict(sorted(depth.items())),
            "share_calling_a_dependent_tool": round(dependent / max(1, total), 2), "mean_repair_rounds": round(sum(repair) / max(1, len(repair)), 2),
            "mean_turns": round(sum(len(r["blueprint"]["turns"]) for r in episodes) / max(1, total), 2)}


def main(argv=None):
    load_config()
    cache = {}
    for folder in argv or sys.argv[1:]:
        print(json.dumps(report(folder, cache), indent=1))


if __name__ == "__main__":
    main()
