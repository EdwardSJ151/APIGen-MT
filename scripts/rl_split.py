"""Splits an RL pool into train / validation (seen envs) / held-out envs, deterministically (hash of the blueprint id). Checkpoints and settings are
chosen on the validation files, never on BFCL or tau2; the held-out envs measure transfer to envs never trained on.

    python scripts/rl_split.py --pool runs/v1/rl_pool_c2.jsonl --heldout-envs n122_sms77 a016_duffel a003_smartcar --val-share 0.05 --out runs/v1/rl_split
"""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", required=True)
    parser.add_argument("--heldout-envs", nargs="+", required=True)
    parser.add_argument("--val-share", type=float, default=0.05)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {name: open(out / f"{name}.jsonl", "w") for name in ("train", "val", "heldout")}
    counts = {name: 0 for name in files}
    for line in Path(options.pool).read_text().splitlines():
        bp = json.loads(line)["blueprint"]
        if bp["envs"][0]["env_id"] in options.heldout_envs:
            name = "heldout"
        else:
            bucket = int(hashlib.sha256(bp["id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            name = "val" if bucket < options.val_share else "train"
        files[name].write(line + "\n")
        counts[name] += 1
    print(json.dumps({**counts, "heldout_envs": options.heldout_envs}))


if __name__ == "__main__":
    main()
