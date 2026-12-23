"""Rejection-sampled fine-tuning data: the served model plays blueprints, and each episode that earns the full reward becomes SFT rows (the same rows
v1_export writes). The data is the model's own behaviour, so training on it cannot teach habits the model does not already have (the loops that SFT on the
teacher's episodes produced).

    python scripts/rft_collect.py --pool runs/v1/rl_pool_c2.jsonl --server http://localhost:8000/v1 --tries 4 --out runs/v1/rft/sft.jsonl
"""

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openai import OpenAI  # noqa: E402

import v1_cli  # noqa: E402
import v1_rl  # noqa: E402
from v1_envs import load_config, multistep_root  # noqa: E402
from v1_export import rows_of  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", nargs="+", required=True, help="episodes.jsonl or rl_pool files (one blueprint per line)")
    parser.add_argument("--server", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--tries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=10**9)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-context-chars", type=int, default=40000)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()

    config = load_config()
    root, probes = multistep_root(config), v1_cli.load_stage(config, "probe")
    blueprints = list(v1_rl.blueprints_of(options.pool).values())
    random.Random(options.seed).shuffle(blueprints)
    blueprints = [b for b in blueprints if b["family"] == "mt_state" and not any(t.get("new_session") for t in b["turns"])][: options.limit]
    client = OpenAI(base_url=options.server, api_key="EMPTY", timeout=600)

    def chat(messages, tools=None, **_):
        reply = client.chat.completions.create(model=options.model, messages=messages, tools=tools or None, max_tokens=4096,
                                               temperature=options.temperature, top_p=0.95).choices[0].message.model_dump()
        return {"content": reply.get("content") or "", "tool_calls": reply.get("tool_calls") or []}

    def attempt(job):
        bp, k = job
        try:
            episode, verdict, reward = v1_rl.play(chat, root, probes, bp, options.max_context_chars)
        except Exception as error:
            return bp["id"], None, f"error:{type(error).__name__}"
        if reward < 1.0:
            return bp["id"], None, "failed"
        record = {"id": f"{bp['id']}-rft{k}", "blueprint": bp, "episode": episode, "tags": {"family": "mt_state", "source": "rft"}}
        return bp["id"], rows_of(root, record), "solved"

    jobs = [(bp, k) for bp in blueprints for k in range(options.tries)]
    counts, solved_by_bp = {}, {}
    Path(options.out).parent.mkdir(parents=True, exist_ok=True)
    with open(options.out, "w") as out, ThreadPoolExecutor(options.workers) as pool:
        for bp_id, rows, outcome in pool.map(attempt, jobs):
            counts[outcome] = counts.get(outcome, 0) + 1
            solved_by_bp.setdefault(bp_id, []).append(outcome == "solved")
            for row in rows or []:
                out.write(json.dumps(row, default=str) + "\n")
    rates = [sum(v) / len(v) for v in solved_by_bp.values()]
    print(json.dumps({"attempts": len(jobs), "outcomes": counts, "blueprints": len(rates),
                      "never_solved": sum(r == 0 for r in rates), "always_solved": sum(r == 1 for r in rates),
                      "sometimes_solved": sum(0 < r < 1 for r in rates)}))
    with open(Path(options.out).with_suffix(".pass_rates.json"), "w") as out:
        json.dump({k: sum(v) / len(v) for k, v in solved_by_bp.items()}, out)


if __name__ == "__main__":
    main()
