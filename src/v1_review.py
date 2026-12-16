"""Print accepted episodes as readable transcripts for the manual quality review.

    python src/v1_review.py --in runs/v1/smoke --family mt_state --variant miss_func --n 3 [--ppl runs/v1/smoke/ppl.jsonl] [--tails 2]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def short(value, limit=220):
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit] + "…"


def show(record, ppl=None):
    bp, ep, tags = record["blueprint"], record["episode"], record["tags"]
    head = f"=== {tags['family']}/{tags['variant']}  envs={tags['envs']}  menu={tags['menu_policy']}({len(bp['menu'])})  turns={tags['turns']} calls={tags['calls']} " \
           f"failed={tags.get('failed_calls')} attempt={record['attempt']}"
    if ppl:
        head += "  nll=" + ", ".join(f"{p['nll']:.2f}" for p in ppl if p.get("nll") is not None)
    print(head)
    print("persona:", bp["persona"], "| system:", short(bp.get("system_prompt", ""), 140))
    for session in ep["sessions"]:
        print("  -- session")
        for message in session["messages"]:
            role = message["role"]
            if role == "system":
                continue
            if role == "user":
                print(f"  USER: {short(message['content'], 400)}")
            elif role == "assistant":
                for call in message.get("tool_calls", []):
                    print(f"    CALL {call['function']['name']}({short(call['function']['arguments'], 200)})")
                if message.get("content"):
                    print(f"  ASSISTANT: {short(message['content'], 400)}")
            elif role == "tool":
                print(f"    RESULT {short(message['content'], 160)}")
    for turn in bp["turns"]:
        if turn["expected_behavior"] != "act" or turn.get("withheld"):
            print(f"  [expected {turn['expected_behavior']}] {short(turn['user_text'], 100)}")
    print()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="folder", required=True)
    parser.add_argument("--family")
    parser.add_argument("--variant")
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ppl")
    parser.add_argument("--tails", type=int, default=0, help="show the n lowest and n highest perplexity episodes of the selection instead of random ones")
    options = parser.parse_args(argv)
    records = [json.loads(line) for line in (Path(options.folder) / "episodes.jsonl").read_text().splitlines()]
    records = [r for r in records if (not options.family or r["tags"]["family"] == options.family) and (not options.variant or r["tags"]["variant"] == options.variant)]
    scores = {}
    if options.ppl:
        for line in Path(options.ppl).read_text().splitlines():
            row = json.loads(line)
            scores.setdefault(row["id"].split(":")[0], []).append(row)
    if options.tails and scores:
        ranked = sorted((r for r in records if r["id"] in scores), key=lambda r: sum(p["nll"] for p in scores[r["id"]] if p.get("nll") is not None) / max(1, len(scores[r["id"]])))
        chosen = ranked[: options.tails] + ranked[-options.tails:]
    else:
        chosen = random.Random(options.seed).sample(records, min(options.n, len(records)))
    for record in chosen:
        show(record, scores.get(record["id"]))


if __name__ == "__main__":
    main()
