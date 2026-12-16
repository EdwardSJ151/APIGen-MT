"""Perplexity of SFT rows under the student model (Qwen3.5-4B), over the tokens the student would be trained on.

Each row is rendered with the student's own chat template and tools, exactly as SFT would see it; only the supervised assistant
messages count. Reported per row as mean NLL for the tool-call tokens and for the prose tokens. Meant for GPU 1 (the 4060 Ti):

    CUDA_VISIBLE_DEVICES=1 python src/v1_perplexity.py --in runs/v1/shake2/sft.jsonl --out runs/v1/shake2/ppl.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

TOOL_OPEN = "<tool_call>"


def template_arguments(messages):
    """The chat template wants tool-call arguments as objects, the rows keep them as JSON text."""
    out = []
    for message in messages:
        message = dict(message)
        if message.get("tool_calls"):
            message["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])
                                                         if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]}}
                                     for c in message["tool_calls"]]
        out.append(message)
    return out


def spans_of(tokenizer, row):
    """(text, [(start_char, end_char, kind)]) of the supervised assistant messages; kind is 'tool' or 'text'."""
    messages = template_arguments(row["messages"])
    tools = [t for t in row["tools"]]
    full = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=False)
    spans = []
    for index in row["supervise"]:
        before = tokenizer.apply_chat_template(messages[:index], tools=tools, tokenize=False, add_generation_prompt=True)
        through = tokenizer.apply_chat_template(messages[: index + 1], tools=tools, tokenize=False, add_generation_prompt=False)
        if not (full.startswith(before) and full.startswith(through)):
            raise ValueError("the template is not prefix-stable for this row")
        piece = full[len(before): len(through)]
        cut = piece.find(TOOL_OPEN)
        if cut < 0:
            spans.append((len(before), len(through), "text"))
        else:
            spans += [(len(before), len(before) + cut, "text"), (len(before) + cut, len(through), "tool")] if cut else [(len(before), len(through), "tool")]
    return full, spans


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--max-tokens", type=int, default=131072, help="rows longer than this are skipped (the data cap is 128k tokens)")
    parser.add_argument("--limit", type=int)
    options = parser.parse_args(argv)
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(options.model)
    model = AutoModelForCausalLM.from_pretrained(options.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
    rows = [json.loads(line) for line in Path(options.source).read_text().splitlines()][: options.limit]
    results = []
    with Path(options.out).open("w") as handle:
        for row in rows:
            record = {"id": row["id"], "tags": row["tags"]}
            try:
                text, spans = spans_of(tokenizer, row)
                encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
                ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
                if len(ids) > options.max_tokens:
                    record["skipped"] = f"{len(ids)} tokens"
                else:
                    kind = {}
                    for position, (start, end) in enumerate(offsets):
                        for a, b, k in spans:
                            if start >= a and end <= b and end > start:
                                kind[position] = k
                    positions = sorted(p for p in kind if p > 0)
                    with torch.no_grad():
                        tensor = torch.tensor([ids], device="cuda")
                        keep = torch.tensor([p - 1 for p in positions], device="cuda")
                        logits = model(tensor, logits_to_keep=keep).logits[0].float()
                        logprobs = torch.log_softmax(logits, dim=-1)
                        targets = tensor[0, torch.tensor(positions, device="cuda")]
                        nll = (-logprobs.gather(1, targets[:, None])[:, 0]).cpu().tolist()
                    by_kind = defaultdict(list)
                    for p, value in zip(positions, nll):
                        by_kind[kind[p]].append(value)
                    record.update({"tokens": len(ids), "supervised": len(positions), "nll": statistics.mean(nll) if nll else None,
                                   "nll_tool": statistics.mean(by_kind["tool"]) if by_kind["tool"] else None, "n_tool": len(by_kind["tool"]),
                                   "nll_text": statistics.mean(by_kind["text"]) if by_kind["text"] else None, "n_text": len(by_kind["text"])})
            except Exception as error:  # a row the template cannot render is a finding, not a crash
                record["error"] = f"{type(error).__name__}: {error}"[:300]
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            results.append(record)
            torch.cuda.empty_cache()
    scored = [r for r in results if r.get("nll") is not None]
    by_group = defaultdict(list)
    for r in scored:
        by_group[f"{r['tags']['family']}/{r['tags']['variant']}"].append(r["nll"])
    summary = {"rows": len(results), "scored": len(scored), "errors": sum(1 for r in results if r.get("error")), "skipped": sum(1 for r in results if r.get("skipped")),
               "mean_nll": round(statistics.mean(r["nll"] for r in scored), 4) if scored else None,
               "ppl_by_group": {k: round(math.exp(statistics.mean(v)), 3) for k, v in sorted(by_group.items())}}
    Path(options.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
