"""Decision probe for SFT runs: on validation slices whose last message is a tool result, the probability that the reply starts with `<tool_call>`,
split by what the reference does (answers in text, or calls). A healthy model keeps the two apart; the failure we saw (SFT bias) pushes both up.

    python scripts/decision_probe.py --slices runs/v1/rl_slices_val.jsonl --adapter path/to/adapter [--limit 200]
"""

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slices", required=True)
    parser.add_argument("--adapter", help="LoRA adapter on the base; omit for the base model")
    parser.add_argument("--model", help="a merged model directory instead of the base")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--out")
    options = parser.parse_args()
    import torch
    from transformers import AutoTokenizer

    from v1_sft import prepared
    from v1_train import load_model

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    call_token = tokenizer.convert_tokens_to_ids("<tool_call>")
    pieces = [json.loads(line) for line in Path(options.slices).read_text().splitlines()]
    pieces = [p for p in pieces if p["messages"] and p["messages"][-1]["role"] == "tool"]
    random.Random(0).shuffle(pieces)
    if options.model:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(options.model, dtype=torch.bfloat16)
    else:
        model = load_model("4B", "bfloat16")
    model = model.cuda().eval()
    if options.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, options.adapter).eval()
    by_kind, kept = {"text": [], "call": []}, 0
    for piece in pieces:
        text = tokenizer.apply_chat_template(prepared(piece["messages"]), tools=piece["tools"] or None, add_generation_prompt=True, tokenize=False,
                                             enable_thinking=False)
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
        if ids.shape[1] > 12000:
            continue
        with torch.no_grad():
            probability = float(model(input_ids=ids.cuda()).logits[0, -1].float().softmax(-1)[call_token])
        by_kind["call" if piece["reference"]["tool_calls"] else "text"].append(probability)
        kept += 1
        if kept >= options.limit:
            break
    summary = {kind: {"n": len(v), "mean_p_call": round(statistics.mean(v), 3) if v else None,
                      "decided_right": round(sum((p > 0.5) == (kind == "call") for p in v) / len(v), 3) if v else None} for kind, v in by_kind.items()}
    print(json.dumps(summary))
    if options.out:
        Path(options.out).write_text(json.dumps({"summary": summary, "probabilities": by_kind}))


if __name__ == "__main__":
    main()
