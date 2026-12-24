"""Two uses of the served model playing training blueprints (the same play and verdict as the GRPO reward, v1_rl.play), for the 48 h training job:

- `frontier`: each blueprint K times; keeps the blueprints solved in some plays but not all (0 < solved < K), the whole-conversation filter. Writes
  the kept pool lines (rl_split format) and `<out>.rates.jsonl` with every blueprint's pass count.
- `rft`: each blueprint once; the solved plays become SFT rows (v1_export.rows_of), the RFT warm-up data on the model's own successes.
- `errors`: each blueprint once; every play with at least one failed call (an env error, not an env crash) is written whole, as
  {"blueprint", "episode"}, for the recovery slices of scripts/fission_slices.py (Fission-GRPO, offline).

    python scripts/play_pool.py frontier --pool train.jsonl --server http://localhost:8000/v1 http://localhost:8001/v1 --k 4 --out episodes.jsonl
    python scripts/play_pool.py rft --pool train.jsonl --server http://localhost:8000/v1 --limit 3000 --out rft_rows.jsonl
"""

import argparse
import json
import queue
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openai import BadRequestError, OpenAI  # noqa: E402

import v1_cli  # noqa: E402
import v1_rl  # noqa: E402
from v1_envs import load_config, multistep_root  # noqa: E402
from v1_export import rows_of  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["frontier", "rft", "errors"])
    parser.add_argument("--pool", required=True, help="rl_split file: one {'blueprint': ...} per line")
    parser.add_argument("--server", nargs="+", default=["http://localhost:8000/v1"])
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="blueprints to play (random, seed 0); 0 = all")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--max-context-chars", type=int, default=240000)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    config = load_config()
    root, probes = multistep_root(config), v1_cli.load_stage(config, "probe")
    lines = Path(options.pool).read_text().splitlines()
    random.Random(0).shuffle(lines)
    if options.limit:
        lines = lines[: options.limit]
    clients = [OpenAI(base_url=url, api_key="EMPTY", timeout=900) for url in options.server]
    slots = queue.Queue()
    for _ in range(max(1, options.workers // len(clients))):
        for client in clients:
            slots.put(client)

    def chat_with(client):
        def chat(messages, tools=None, **_):
            try:
                reply = client.chat.completions.create(model=options.model, messages=messages, tools=tools or None, max_tokens=4096, temperature=1.0,
                                                       extra_body={"chat_template_kwargs": {"enable_thinking": False}}).choices[0].message.model_dump()
            except BadRequestError as error:
                if "context length" not in str(error) and "maximum model length" not in str(error):      # vLLM 0.31's two refusals of a too long prompt
                    raise
                return {"content": "", "tool_calls": []}      # no room left for a reply (the tool schemas count): the turn ends unanswered, as in GRPO
            return {"content": reply.get("content") or "", "tool_calls": reply.get("tool_calls") or []}
        return chat

    def one(numbered):
        number, line = numbered
        bp = json.loads(line)["blueprint"]
        client = slots.get()      # the server with a free slot: a faster GPU plays more blueprints
        try:
            chat = chat_with(client)
            plays = []
            for _ in range(options.k if options.mode == "frontier" else 1):
                try:
                    episode, verdict, reward = v1_rl.play(chat, root, probes, bp, options.max_context_chars)
                except Exception as error:
                    return {"line": line, "error": f"{type(error).__name__}: {error}"[:300], "solved": 0}
                plays.append((episode, verdict["ok"]))
        finally:
            slots.put(client)
        if options.mode == "errors":
            episode = plays[0][0]
            failed = [c for c in episode["calls"] if not c["result"].get("ok")]
            crashed = any(isinstance(c["result"].get("error"), dict) and c["result"]["error"].get("type") == "internal_error" for c in failed)
            return {"line": line, "solved": int(plays[0][1]), "plays": 1, "episode": episode if failed and not crashed else None}
        return {"line": line, "solved": sum(ok for _, ok in plays), "plays": len(plays),
                "episode": next((e for e, ok in plays if ok), None) if options.mode == "rft" else None}

    with ThreadPoolExecutor(options.workers) as pool:
        results = list(pool.map(one, enumerate(lines)))
    failed = [r for r in results if r.get("error")]
    if len(failed) > 0.1 * len(results):      # a server set up wrong refuses every request: fail instead of writing an empty pool
        sys.exit(f"{len(failed)} of {len(results)} blueprints failed to play, e.g. {failed[0]['error']}")
    kept = 0
    with open(options.out, "w") as out, open(options.out + ".rates.jsonl", "w") as rates:
        for r in results:
            bp = json.loads(r["line"])["blueprint"]
            rates.write(json.dumps({"id": bp["id"], "solved": r["solved"], "plays": r.get("plays", 0), "error": r.get("error")}) + "\n")
            if options.mode == "frontier" and 0 < r["solved"] < options.k:
                out.write(r["line"] + "\n")
                kept += 1
            if options.mode == "errors" and r.get("episode"):
                out.write(json.dumps({"blueprint": bp, "episode": r["episode"]}, default=str) + "\n")
                kept += 1
            if options.mode == "rft" and r.get("episode"):
                for row in rows_of(root, {"id": bp["id"], "blueprint": bp, "episode": r["episode"], "tags": {"source": "rft", "family": bp["family"]}}):
                    out.write(json.dumps(row, default=str) + "\n")
                kept += 1
    print(json.dumps({"mode": options.mode, "blueprints": len(results), "kept": kept, "errors": sum(1 for r in results if r.get("error"))}))


if __name__ == "__main__":
    main()
