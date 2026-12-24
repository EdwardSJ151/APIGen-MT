"""Difficulty filter for slice-level GRPO (Fathoming, FireFly, LoopTool): the served model answers each slice K times at temperature 1.0; slices it
always solves or never solves give GRPO no signal (every reward in the group is equal) and are left out. Kept: 0 < solved < K, plus a share of the
never-solved slices whose replies were at least well formed calls (Fathoming keeps 10% of those). The K answers of every slice are stored
(`pass_rates.jsonl`), so the filter can be redone, under either text reward, without sampling again; the kept slices go to `slices_<text reward>.jsonl`.

    python scripts/slice_frontier.py --slices runs/v1/rl_slices_train.jsonl --server http://localhost:8000/v1 --k 8 --out runs/v1/rl_slices_frontier
"""

import argparse
import json
import queue
import threading
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openai import OpenAI  # noqa: E402

import v1_rl  # noqa: E402
from v1_sft import prepared  # noqa: E402
from openai import BadRequestError  # noqa: E402


def api_messages(messages):
    """prepared() turns tool-call arguments into dicts for the chat template; the OpenAI API takes them as JSON strings."""
    out = []
    for message in prepared(messages):
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = dict(call["function"])
                if not isinstance(function.get("arguments"), str):
                    function["arguments"] = json.dumps(function.get("arguments") or {})
                calls.append({"id": call.get("id") or f"call_{len(calls)}", "type": "function", "function": function})
            message = {**message, "tool_calls": calls}
        out.append(message)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slices", required=True)
    parser.add_argument("--server", nargs="+", default=["http://localhost:8000/v1"], help="one or more servers; slices are spread over them")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="score only this many slices (random, seed 0); 0 = all")
    parser.add_argument("--keep-unsolved", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--text-reward", choices=["strict", "original"], default="strict", help="the reward the GRPO run will use (v1_rl.slice_reward)")
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = Path(options.slices).read_text().splitlines()
    if options.limit:
        lines = random.Random(0).sample(lines, min(options.limit, len(lines)))
    done = {}
    rates_path = out / "pass_rates.jsonl"
    if rates_path.exists():
        done = {r["id"]: r for r in map(json.loads, rates_path.read_text().splitlines())}
    clients = [OpenAI(base_url=url, api_key="EMPTY", timeout=900) for url in options.server]
    slots, write_lock = queue.Queue(), threading.Lock()
    for _ in range(max(1, options.workers // len(clients))):
        for client in clients:
            slots.put(client)

    def score(numbered):
        number, line = numbered
        piece = json.loads(line)
        if piece["id"] in done:
            return done[piece["id"]]
        client = slots.get()      # the server with a free slot: a faster GPU takes more slices
        try:
            replies = client.chat.completions.create(model=options.model, messages=api_messages(piece["messages"]), tools=piece["tools"] or None, n=options.k,
                                                     temperature=1.0, max_tokens=1024, extra_body={"chat_template_kwargs": {"enable_thinking": False}, "top_p": 1.0, "top_k": -1})
        except BadRequestError as error:
            return {"id": piece["id"], "rejected": str(error)[:300]}
        finally:
            slots.put(client)
        answers = [{"content": m.get("content") or "", "tool_calls": m.get("tool_calls") or []} for m in (c.message.model_dump() for c in replies.choices)]
        record = {"id": piece["id"], "replies": answers}       # the answers themselves, so any reward can be computed from one sampling pass
        with write_lock, open(rates_path, "a") as f:      # one record at a time: a record of several KB written by two threads at once interleaves
            f.write(json.dumps(record) + "\n")
        return record

    with ThreadPoolExecutor(options.workers) as pool:
        records = {r["id"]: r for r in pool.map(score, enumerate(lines))}
    rejected = [r for r in records.values() if "rejected" in r]
    if len(rejected) > 0.1 * len(records):      # a server set up wrong (no tool parser, a short window) refuses everything: fail, do not write an empty filter
        sys.exit(f"{len(rejected)} of {len(records)} slices refused by the server, e.g. {rejected[0]['rejected']}")
    rng = random.Random(0)
    kept, histogram = 0, [0] * (options.k + 1)
    with open(out / f"slices_{options.text_reward}.jsonl", "w") as f:
        for line in lines:
            piece = json.loads(line)
            record = records[piece["id"]]
            if "rejected" in record:
                continue
            rewards = ([v1_rl.slice_reward(piece["reference"], answer, options.text_reward) for answer in record["replies"]] if "replies" in record
                       else record["rewards"])        # pass-rate files written before the answers were stored
            solved = sum(r == 1.0 for r in rewards)
            histogram[solved] += 1
            frontier = 0 < solved < options.k
            unsolved_but_close = solved == 0 and max(rewards) > 0 and rng.random() < options.keep_unsolved
            if frontier or unsolved_but_close:
                f.write(line + "\n")
                kept += 1
    print(json.dumps({"text_reward": options.text_reward, "scored": len(records) - len(rejected), "rejected_by_server": len(rejected), "kept": kept,
                      "solved_histogram": histogram}))


if __name__ == "__main__":
    main()
