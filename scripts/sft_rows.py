"""SFT rows (every assistant message supervised) of a cleaned episode set.

Multi-turn conversations: every one except the GRPO val and heldout blueprints and the held-out envs. The ones the GRPO pool left out (StackExchange,
the one-turn Nextcloud out-of-office cuts, ...) are SFT data too: the reasons they are not GRPO prompts (no final state to check, one turn) do not
apply to SFT. Shared families (single-turn, abstention, memory, web search): every one except the held-out envs, so the held-out scores stay
unseen. Mem0 (SFT only) with --mem0.

    python scripts/sft_rows.py --episodes runs/v1/clean --split runs/v1/rl_split_v2 --out runs/v1/train_fix/sft_rows.jsonl --mem0
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HELDOUT_ENVS = ("n122_sms77", "a016_duffel", "a003_smartcar")


def blueprint_ids(path):
    with open(path) as f:
        return {json.loads(line)["blueprint"]["id"] for line in f}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", required=True, help="the cleaned set: c*/<arm>/<env>/episodes.jsonl and shared/<family>/<env>/episodes.jsonl")
    parser.add_argument("--split", required=True, help="folder with the GRPO val.jsonl and heldout.jsonl")
    parser.add_argument("--heldout-envs", nargs="+", default=list(HELDOUT_ENVS))
    parser.add_argument("--mem0", action="store_true", help="include the Mem0 env (SFT only)")
    parser.add_argument("--skip-families", nargs="*", default=[], help="shared families to leave out, e.g. memory web_search (for a comparison set)")
    parser.add_argument("--drop-new-envs", nargs="*", default=[], help="envs whose house-cleaning (c5) conversations are left out, keeping only what v1 had")
    parser.add_argument("--out", required=True)
    options = parser.parse_args()

    episodes, split, out_path = Path(options.episodes).resolve(), Path(options.split).resolve(), Path(options.out).resolve()
    os.chdir(ROOT / "src")      # the env loaders read the config relative to src/
    from v1_envs import load_config, multistep_root
    from v1_export import rows_of

    root = multistep_root(load_config())
    kept_out = blueprint_ids(split / "val.jsonl") | blueprint_ids(split / "heldout.jsonl")
    heldout = set(options.heldout_envs)
    counts = collections.Counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as out:
        for path in sorted(episodes.glob("c*/*/*/episodes.jsonl")) + sorted(episodes.glob("shared/*/*/episodes.jsonl")):
            env = path.parent.name
            family = path.parts[-3] if path.parts[-4] == "shared" else "multi-turn"
            if family == "multi-turn" and path.parts[-4] == "c5" and env in options.drop_new_envs:
                counts[f"left out: c5 {env} (v1 only)"] += sum(1 for _ in open(path))
                continue
            if family in options.skip_families:
                counts[f"left out: {family} (skipped)"] += sum(1 for _ in open(path))
                continue
            if env == "a013_mem0" and not options.mem0:
                counts["left out: mem0"] += sum(1 for _ in open(path))
                continue
            for line in open(path):
                d = json.loads(line)
                if env in heldout:
                    counts[f"left out: held-out env ({family})"] += 1
                    continue
                if family == "multi-turn" and d["blueprint"]["id"] in kept_out:
                    counts["left out: GRPO val/heldout blueprint"] += 1
                    continue
                counts[f"{family} conversations"] += 1
                for row in rows_of(root, d):
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[f"{family} rows"] += 1
    print(json.dumps(dict(sorted(counts.items())), indent=1))


if __name__ == "__main__":
    main()
