"""Scores tokenized SFT rows (v1_sft output) under a served model: the mean loss of the supervised tokens with their context (conditional), and of the
same tokens alone (unconditional). Perplexity = exp(conditional loss); IFD (instruction-following difficulty, Superfiltering, ACL 2024) = conditional /
unconditional: near 1 means the context barely helps predict the reply, very low means the reply is trivially implied by the context.

    python scripts/score_rows.py --data data/sft_16k --server http://localhost:8000/v1 --out scores.jsonl
"""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor

import requests


def prompt_loss(server, model, ids, positions):
    """Mean negative log-probability of ids[p] for p in positions, from vLLM prompt_logprobs."""
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}
    logprobs = requests.post(f"{server}/completions", json=body, timeout=600).json()["choices"][0]["prompt_logprobs"]
    values = [-logprobs[p][str(ids[p])]["logprob"] for p in positions if logprobs[p] is not None]
    return sum(values) / max(len(values), 1)


def score(server, model, row):
    ids, labels = row["input_ids"], row["labels"]
    supervised = [i for i, label in enumerate(labels) if label != -100]
    conditional = prompt_loss(server, model, ids, supervised)
    alone = [ids[i] for i in supervised]
    unconditional = prompt_loss(server, model, alone, list(range(1, len(alone))))
    return {"id": row["id"], "tokens": len(ids), "supervised": len(supervised), "loss": conditional, "ppl": math.exp(conditional),
            "loss_alone": unconditional, "ifd": conditional / unconditional if unconditional else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--server", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    from datasets import load_from_disk

    rows = load_from_disk(options.data)
    with open(options.out, "w") as out, ThreadPoolExecutor(options.workers) as pool:
        for result in pool.map(lambda r: score(options.server, options.model, r), rows):
            out.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
