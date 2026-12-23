"""Keeps the slices whose prompt, rendered with the model's own chat template and tools, leaves room for the answer within a token limit: prompt
tokens + completion tokens <= limit. Character caps do not bound tokens (dense ids run near 1.5 characters per token), so the GRPO limit is applied
here with the real tokenizer. Writes the kept slices, a counts file (`<out>.counts.json`: limit, kept, dropped, token quantiles) and every slice's
prompt length (`<out>.tokens.jsonl`).

    python scripts/slices_by_tokens.py --slices runs/v1/rl_slices_v2_raw.jsonl --limit 32768 --completion 1024 --out runs/v1/rl_slices_v2.jsonl
"""

import argparse
import json
import sys
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TOKENIZER = []


def init(model):
    from transformers import AutoTokenizer
    TOKENIZER.append(AutoTokenizer.from_pretrained(model))


def count(line):
    from v1_sft import prepared
    piece = json.loads(line)
    text = TOKENIZER[0].apply_chat_template(prepared(piece["messages"]), tools=piece["tools"] or None, add_generation_prompt=True, tokenize=False,
                                            enable_thinking=False)
    return len(TOKENIZER[0](text)["input_ids"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slices", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--completion", type=int, default=1024)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    tokens, kept = [], 0
    with open(options.slices) as source, open(options.out, "w") as out, open(options.out + ".tokens.jsonl", "w") as sizes, Pool(options.workers, initializer=init, initargs=(options.model,)) as pool:
        while chunk := [line.rstrip("\n") for line in islice(source, 2000)]:      # in chunks: the file can be larger than memory
            for line, n in zip(chunk, pool.map(count, chunk, chunksize=16)):
                tokens.append(n)
                sizes.write(json.dumps({"id": json.loads(line)["id"], "tokens": n}) + "\n")
                if n + options.completion <= options.limit:
                    out.write(line + "\n")
                    kept += 1
    ordered = sorted(tokens)
    quantile = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    counts = {"limit": options.limit, "completion": options.completion, "slices": len(tokens), "kept": kept, "dropped": len(tokens) - kept,
              "prompt_tokens": {"median": quantile(0.5), "p90": quantile(0.9), "p99": quantile(0.99), "max": ordered[-1]}}
    Path(options.out + ".counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
