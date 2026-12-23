"""The starting point of a tool-coverage run: per env, the tools the cleaned data calls with a successful result and the number of accepted
multi-turn episodes per cluster and per arm.

    python scripts/coverage_used.py --clean runs/v1/clean --out configs/house_used.json   (committed: the cluster job has no runs/)
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", required=True, help="runs/v1/clean: c*/<arm>/<env>/episodes.jsonl and shared/<family>/<env>/episodes.jsonl")
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    tools, clusters, arms = defaultdict(set), defaultdict(Counter), defaultdict(Counter)
    paths = sorted(Path(options.clean).glob("c*/[ABC]/*/episodes.jsonl")) + sorted(Path(options.clean).glob("shared/*/*/episodes.jsonl"))
    for path in paths:
        multi_turn = path.parts[-4] != "shared"
        for line in path.read_text().splitlines():
            record = json.loads(line)
            for call in record["episode"].get("calls", []):
                if call["result"].get("ok"):
                    tools[call.get("env_id") or path.parent.name].add(call["tool"])
            for session in record["episode"]["sessions"]:          # single-turn episodes keep their calls in the messages only
                for message in session["messages"]:
                    if message["role"] == "assistant" and not record["episode"].get("calls"):
                        for call in message.get("tool_calls") or []:
                            tools[path.parent.name].add(call["function"]["name"])
            if multi_turn:
                arms[path.parent.name][path.parts[-3]] += 1
                for env in record["blueprint"]["envs"]:
                    clusters[env["env_id"]][env["conglomerate_id"]] += 1
    out = {env: {"tools": sorted(tools[env]), "clusters": dict(clusters[env]), "arms": dict(arms[env])} for env in sorted(set(tools) | set(clusters))}
    Path(options.out).parent.mkdir(parents=True, exist_ok=True)
    Path(options.out).write_text(json.dumps(out, indent=1))
    print(f"{len(out)} envs, {sum(len(v['tools']) for v in out.values())} tools used")


if __name__ == "__main__":
    main()
