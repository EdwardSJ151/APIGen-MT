"""Validation for RL checkpoints: the served model plays blueprints once each (fixed order, temperature 0.7) and is scored with the same verdict as the
RL reward. Reports mean reward, blueprints solved, and loops (turns stopped as stalled or at the step limit).

    python scripts/play_eval.py --pool runs/v1/rl_split/val.jsonl --server http://localhost:8000/v1 --limit 80 --out val_step50.json
"""

import argparse
import json
import random
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openai import OpenAI  # noqa: E402

import v1_cli  # noqa: E402
import v1_rl  # noqa: E402
from v1_envs import load_config, multistep_root  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", nargs="+", required=True)
    parser.add_argument("--server", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-context-chars", type=int, default=40000)
    parser.add_argument("--out", required=True)
    parser.add_argument("--episodes", help="also write each played conversation (messages, verdict) to this JSON-lines file")
    options = parser.parse_args()
    config = load_config()
    root, probes = multistep_root(config), v1_cli.load_stage(config, "probe")
    blueprints = sorted(v1_rl.blueprints_of(options.pool).values(), key=lambda b: b["id"])
    random.Random(0).shuffle(blueprints)
    blueprints = blueprints[: options.limit]
    client = OpenAI(base_url=options.server, api_key="EMPTY", timeout=600)

    def chat(messages, tools=None, **_):
        reply = client.chat.completions.create(model=options.model, messages=messages, tools=tools or None, max_tokens=4096, temperature=0.7,
                                               top_p=0.8, extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}
                                               ).choices[0].message.model_dump()      # thinking off, as in training and BFCL scoring
        return {"content": reply.get("content") or "", "tool_calls": reply.get("tool_calls") or []}

    lock = threading.Lock()
    if options.episodes:
        Path(options.episodes).write_text("")

    def one(bp):
        try:
            episode, verdict, reward = v1_rl.play(chat, root, probes, bp, options.max_context_chars)
        except Exception as error:
            return {"id": bp["id"], "env": bp["envs"][0]["env_id"], "error": type(error).__name__}
        errors = Counter(t["error"] for t in episode["turns"] if t["error"])
        if options.episodes:
            with lock, open(options.episodes, "a") as out:
                out.write(json.dumps({"id": bp["id"], "env": bp["envs"][0]["env_id"], "reward": reward, "verdict": verdict, "episode": episode}, default=str) + "\n")
        return {"id": bp["id"], "env": bp["envs"][0]["env_id"], "reward": reward, "solved": verdict["ok"], "turn_errors": dict(errors)}

    with ThreadPoolExecutor(options.workers) as pool:
        results = list(pool.map(one, blueprints))
    scored = [r for r in results if "reward" in r]
    errors = Counter()
    for r in scored:
        errors.update(r["turn_errors"])
    summary = {"blueprints": len(results), "scored": len(scored), "mean_reward": round(sum(r["reward"] for r in scored) / max(len(scored), 1), 4),
               "solved": sum(r["solved"] for r in scored), "turn_errors": dict(errors)}
    Path(options.out).write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
