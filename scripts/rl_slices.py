"""Slices for slice-level GRPO: every supervised assistant message of the accepted episodes whose blueprint is in the given split becomes one prompt (the
conversation before it, the tools visible at that turn) with the message as reference. Slices whose prompt is longer than --max-chars are left out.

    python scripts/rl_slices.py --episodes runs/v1/cluster2/gen/*/*/episodes.jsonl --split runs/v1/rl_split/train.jsonl --out runs/v1/rl_slices_train.jsonl
"""

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import v1_rl  # noqa: E402
from v1_envs import load_config, multistep_root  # noqa: E402
from v1_export import rows_of  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--split", required=True, help="the blueprints whose episodes are sliced (rl_split output)")
    parser.add_argument("--max-chars", type=int, default=36000)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    root = multistep_root(load_config())
    wanted = set(v1_rl.blueprints_of([options.split]))
    kept, too_long, kinds = 0, 0, collections.Counter()
    with open(options.out, "w") as out:
        for path in options.episodes:
            for line in Path(path).read_text().splitlines():
                record = json.loads(line)
                if record["blueprint"]["id"] not in wanted:
                    continue
                for piece in v1_rl.slices_of(rows_of(root, record)):
                    if len(json.dumps(piece["messages"])) + len(json.dumps(piece["tools"])) > options.max_chars:
                        too_long += 1
                        continue
                    kinds["call" if piece["reference"]["tool_calls"] else "text"] += 1
                    out.write(json.dumps(piece, default=str) + "\n")
                    kept += 1
    print(json.dumps({"slices": kept, "too_long": too_long, "references": dict(kinds)}))


if __name__ == "__main__":
    main()
