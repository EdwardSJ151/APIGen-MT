"""SFT rows from slices selected by their pass rate (scripts/slice_frontier.py): the conversation of each slice plus its reference message, with only
that message supervised. Used for the cold start on slices the model never solves, so GRPO afterwards has a move to reinforce.

    python scripts/slices_to_sft.py --slices runs/v1/rl_slices_train.jsonl --rates runs/v1/rl_slices_frontier_base/pass_rates.jsonl --max-solved 0 --out rows_cold.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slices", required=True)
    parser.add_argument("--rates", required=True)
    parser.add_argument("--max-solved", type=int, default=0, help="keep slices solved at most this many times out of K")
    parser.add_argument("--episodes", nargs="*", help="with these, each row supervises the selected message and the rest of its turn (down to the "
                        "reply), so the model also learns what follows the tool result; without them only the selected message is supervised")
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    rates = {r["id"]: r for r in map(json.loads, Path(options.rates).read_text().splitlines()) if "solved" in r}
    rows = {}
    if options.episodes:
        from v1_envs import load_config, multistep_root
        from v1_export import rows_of
        root = multistep_root(load_config())
        wanted = {r.rsplit(":m", 1)[0] for r in rates if rates[r]["solved"] <= options.max_solved}
        for path in options.episodes:
            for line in Path(path).read_text().splitlines():
                for row in rows_of(root, json.loads(line)):
                    if row["id"] in wanted:
                        rows[row["id"]] = row
    kept = 0
    with open(options.out, "w") as out:
        for line in Path(options.slices).read_text().splitlines():
            piece = json.loads(line)
            rate = rates.get(piece["id"])
            if rate is None or rate["solved"] > options.max_solved:
                continue
            if options.episodes:
                row_id, index = piece["id"].rsplit(":m", 1)
                row, index = rows[row_id], int(index)
                end = next((k for k in range(index + 1, len(row["messages"])) if row["messages"][k]["role"] == "user"), len(row["messages"]))
                supervise = [k for k in row["supervise"] if index <= k < end]
                messages = row["messages"][: supervise[-1] + 1]
            else:
                messages = piece["messages"] + [{"role": "assistant", **piece["reference"]}]
                supervise = [len(messages) - 1]
            out.write(json.dumps({"id": piece["id"], "messages": messages, "tools": piece["tools"], "supervise": supervise}, default=str) + "\n")
            kept += 1
    print(json.dumps({"rows": kept, "rated": len(rates)}))


if __name__ == "__main__":
    main()
