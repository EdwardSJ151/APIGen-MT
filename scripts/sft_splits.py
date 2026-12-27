"""SFT / GRPO splits of the train conversations, disjoint by conversation, as EnvFactory, DIVE and Agent-World keep their SFT and RL tasks apart
(docs/sft-full-job-plan.md). Every SFT side also gets the conversations GRPO never uses (memory, web search, single-turn, abstention, Mem0).

- unsolvable: per env, the half of the conversations with the largest share of single-reply steps the base model never solves (0 of K under the
  strict reward, from slice_frontier.py's pass_rates.jsonl) goes to SFT; the half GRPO can get a reward from goes to GRPO;
- random: half of each env and arm, by a seeded hash (the control for unsolvable);
- families: SFT only on the conversations GRPO never uses; GRPO keeps every train conversation.
Without --rates only random and families are built (the 48 h GRPO job and SFT job 2 need no pass rates). The random split depends only on the
conversations and the seed, so every job that builds it gets the same one.

Rows are whole turns (sft/rows.jsonl), and a conversation is in or out with all its turns. By default an SFT side is its whole half plus every
other conversation. --train-budget / --other-budget (estimated tokens, 3.28 characters per token) cap it for a quick test: train conversations in
seeded order, whole; other families smallest first, the last one sampled to fill. The families split always takes every other conversation.

    python scripts/sft_splits.py --rows sft/rows.jsonl --slices slices/train.jsonl --rates filters/base-all/pass_rates.jsonl --out splits_sft
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CHARS_PER_TOKEN = 3.28      # measured on 300 random rows with the Qwen3.5 tokenizer and v1_sft rendering (2026-12-24)
SPLITS = ("unsolvable", "random", "families")
HELDOUT_ENVS = ("n122_sms77", "a016_duffel", "a003_smartcar")      # never trained on: their rows are left out even if the bundle has them


def conversation(row_id):
    return row_id.split(":", 1)[0]


def order(key, seed):
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def never_solved_share(slices_path, rates_path, k):
    """Per train conversation: (steps never solved, steps scored), the strict reward over the stored replies."""
    import v1_rl

    replies = {}
    with open(rates_path) as f:
        for line in f:
            record = json.loads(line)
            if "replies" in record:
                replies[record["id"]] = record["replies"]
    counts = collections.defaultdict(lambda: [0, 0])
    with open(slices_path) as f:
        for line in f:
            piece = json.loads(line)
            answers = replies.get(piece["id"])
            if answers is None:
                continue
            solved = sum(v1_rl.slice_reward(piece["reference"], answer, "strict") == 1.0 for answer in answers[:k])
            counts[conversation(piece["id"])][0] += solved == 0
            counts[conversation(piece["id"])][1] += 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", required=True, help="sft/rows.jsonl of the training bundle")
    parser.add_argument("--slices", required=True, help="slices/train.jsonl: the single-reply GRPO prompts of the train conversations")
    parser.add_argument("--rates", help="pass_rates.jsonl of the base model over every slice (slice_frontier.py --limit 0); without it no unsolvable split")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--train-budget", type=float, default=float("inf"), help="estimated tokens of train conversations per SFT side (tests)")
    parser.add_argument("--other-budget", type=float, default=float("inf"), help="estimated tokens of the other conversations per SFT side (tests)")
    parser.add_argument("--min-scored", type=float, default=0.95, help="share of slices that must have pass rates")
    parser.add_argument("--seed", default="sft-splits-v1")
    parser.add_argument("--heldout-envs", nargs="+", default=list(HELDOUT_ENVS))
    parser.add_argument("--out", required=True)
    options = parser.parse_args()

    meta, chars, heldout_rows = {}, collections.Counter(), 0
    slice_ids = collections.defaultdict(list)
    with open(options.rows) as f:
        for line in f:
            row = json.loads(line)
            c = conversation(row["id"])
            tags = row["tags"]
            if tags["envs"][0] in options.heldout_envs:
                heldout_rows += 1
                continue
            meta.setdefault(c, {"family": tags["family"], "env": tags["envs"][0], "arm": tags.get("arm", "-")})
            chars[c] += sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "")) for m in row["messages"]) + len(json.dumps(row["tools"]))
    with open(options.slices) as f:
        for line in f:
            sid = line[8:line.index('"', 8)]      # {"id": "<id>", ... : the id without parsing the whole prompt
            slice_ids[conversation(sid)].append(sid)
    train = set(slice_ids)
    if heldout_rows:
        print(f"{heldout_rows} rows of the held-out envs {options.heldout_envs} left out", file=sys.stderr)
    extra = sorted(c for c in meta if c not in train)      # memory, web search, single-turn, abstention, Mem0: SFT on every side
    missing = train - set(meta)
    if missing:
        sys.exit(f"{len(missing)} train conversations have no SFT rows, e.g. {sorted(missing)[:3]}")

    counts = never_solved_share(options.slices, options.rates, options.k) if options.rates else collections.defaultdict(lambda: [0, 0])
    scored = sum(n for _, n in counts.values())
    total = sum(len(v) for v in slice_ids.values())
    if options.rates and scored < options.min_scored * total:
        sys.exit(f"pass rates cover {scored} of {total} slices (< {options.min_scored:.0%}): rerun the filter")

    by_env, by_env_arm = collections.defaultdict(list), collections.defaultdict(list)
    for c in sorted(train):
        by_env[meta[c]["env"]].append(c)
        by_env_arm[(meta[c]["env"], meta[c]["arm"])].append(c)
    sft_side = {"families": set()}
    if options.rates:
        hard = set()
        for env, cs in by_env.items():       # hardest half first; ties (and conversations without scores) in seeded order
            ranked = sorted(cs, key=lambda c: (-(counts[c][0] / counts[c][1]) if counts[c][1] else 0.0, order(c, options.seed)))
            hard.update(ranked[: (len(ranked) + 1) // 2])
        sft_side["unsolvable"] = hard
    sft_side["random"] = {c for cs in by_env_arm.values() for c in sorted(cs, key=lambda c: order(c, options.seed))[: (len(cs) + 1) // 2]}

    out = Path(options.out)
    summary = {"train_conversations": len(train), "other_conversations": len(extra), "slices": total, "slices_scored": scored,
               "never_solved_slices": sum(n for n, _ in counts.values()), "train_budget": None if options.train_budget == float("inf") else options.train_budget,
               "other_budget": None if options.other_budget == float("inf") else options.other_budget,
               "splits": {}}
    by_family = collections.defaultdict(list)
    for c in extra:
        by_family[meta[c]["family"]].append(c)
    others, budget = set(), options.other_budget * CHARS_PER_TOKEN
    for family, cs in sorted(by_family.items(), key=lambda item: sum(chars[c] for c in item[1])):
        for c in sorted(cs, key=lambda c: order(c, options.seed + family)):
            if chars[c] <= budget:
                others.add(c)
                budget -= chars[c]
    for name in [n for n in SPLITS if n in sft_side]:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        sft, grpo = sft_side[name], train - sft_side[name]
        chosen = set(extra) if name == "families" else set(others)
        budget = options.train_budget * CHARS_PER_TOKEN
        for c in sorted(sft, key=lambda c: order(c, options.seed + name)):
            if chars[c] > budget:
                continue
            chosen.add(c)
            budget -= chars[c]
        rows = 0
        with open(options.rows) as source, open(folder / "sft_rows.jsonl", "w") as target:
            for line in source:
                if conversation(line[8:line.index('"', 8)]) in chosen:      # held-out envs never reach `chosen`: their rows were skipped above
                    target.write(line)
                    rows += 1
        (folder / "grpo_conversations.txt").write_text("".join(c + "\n" for c in sorted(grpo)))
        (folder / "grpo_slice_ids.txt").write_text("".join(s + "\n" for c in sorted(grpo) for s in slice_ids[c]))
        (folder / "sft_conversations.txt").write_text("".join(c + "\n" for c in sorted(chosen)))
        never = lambda cs: sum(counts[c][0] for c in cs) / max(1, sum(counts[c][1] for c in cs))
        summary["splits"][name] = {
            "sft_conversations": len(chosen), "sft_train_conversations": len(chosen & train), "sft_train_conversations_available": len(sft),
            "sft_rows": rows, "sft_tokens_estimate": round(sum(chars[c] for c in chosen) / CHARS_PER_TOKEN),
            "sft_other_by_family": dict(collections.Counter(meta[c]["family"] for c in chosen - train)),
            "grpo_conversations": len(grpo), "grpo_slices": sum(len(slice_ids[c]) for c in grpo),
            "never_solved_share_sft": round(never(chosen & train), 4), "never_solved_share_grpo": round(never(grpo), 4),
            "overlap": len(chosen & grpo)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
