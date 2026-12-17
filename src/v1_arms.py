"""The three arms of the dependency-graph ablation.

A: every tool, graph-aware clusters, the skeleton of the graph as the plan's spine, hints and verified setup examples.
B: only the tools that are callable on the seeded world, graph-free clusters, no graph information.
C: every tool, graph-free clusters, no graph information (a tool that needs setup is shown by schema and description only).

The graph-free clusters come from `v1_conglomerates.py --graph-free`. A tool is callable on the seeded world when its skeleton
needs no other call first (`depth_world == 1` in the d4 graph).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

if __package__:
    from .v1_envs import is_read_only
else:
    from v1_envs import is_read_only


def callable_tools(graph):
    """Tools of one env that one call can reach on the seeded world."""
    out = set()
    for name, tool in graph["tools"].items():
        depth = tool.get("depth_world")
        if (tool["depth"] if depth is None else depth) == 1:
            out.add(name)
    return out


def freeze_callable(config, runs, out_dir):
    """`runs/v1/arms/callable/<env>.json`: the tools arm B may show, per env, written once and then read."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for env_id in config["envs"]:
        graph = json.loads((Path(runs) / "deps" / f"{env_id}.json").read_text())
        names = sorted(callable_tools(graph))
        (Path(out_dir) / f"{env_id}.json").write_text(json.dumps({"env": env_id, "deps_version": graph["deps_version"], "tools": names}, indent=1))


def load_callable(runs, env_id, root):
    """The frozen callable tools of an env: the working folder's, else the one committed in the env repo (`envs/<env>/deps/callable.json`)."""
    path = Path(runs) / "arms" / "callable" / f"{env_id}.json"
    return set(json.loads((path if path.exists() else Path(root) / "envs" / env_id / "deps" / "callable.json").read_text())["tools"])


def restrict(conglomerates, allowed, probe, minimum):
    """The clusters of arm B: each keeps only callable tools, then is topped up to its old size from the callable tools of its env's other
    clusters (a fixed shuffle per cluster), so the menu sizes match the other arms. A cluster left with no write tool loses the multi-turn
    family (unless the whole product is read-only); one under `minimum` tools is dropped."""
    pool = sorted(allowed & {t for c in conglomerates for t in c["tools"]})
    read_only = is_read_only(probe["tools"])
    out = []
    for cluster in conglomerates:
        kept = [t for t in cluster["tools"] if t in allowed]
        spare = [t for t in pool if t not in kept]
        random.Random(hashlib.sha256(cluster["id"].encode()).hexdigest()).shuffle(spare)
        tools = kept + spare[: max(0, cluster["n_tools"] - len(kept))]
        if len(tools) < minimum:
            continue
        classes = [probe["tools"][t]["class"] for t in tools]
        families = [f for f in cluster["families"] if f != "mt_state" or "write" in classes or read_only]
        out.append({**cluster, "tools": tools, "n_tools": len(tools), "n_reads": classes.count("read"), "n_writes": classes.count("write"),
                    "always_on": [t for t in cluster["always_on"] if t in allowed],
                    "miss_param_tools": [t for t in cluster["miss_param_tools"] if t in allowed], "families": families})
    return out
