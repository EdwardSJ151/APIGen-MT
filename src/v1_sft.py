"""SFT rows of v1_export in Qwen3.5 instruct mode: token ids plus labels that cover exactly what the model generates.

Each row is rendered with the checkpoint's own chat template, the one vLLM applies at serving. Every supervised assistant message is
labelled from the end of the generation prompt (thinking off: it already ends with an empty think block) to its <|im_end|>, so the model
is trained on the tokens it produces at inference and on nothing else. A row is dropped, not repaired, when the prompt and the full text
do not tokenize to the same prefix.

    python src/v1_sft.py build --rows runs/v1/x/sft.jsonl --out data/sft_16k --max-tokens 16384
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MODEL = "Qwen/Qwen3.5-4B"


def tool_body(content):
    """What the product returned. The env sessions wrap a result as {"ok": true, "result": ...} or {"ok": false, "error": ...}; a real API, and BFCL, gives the
    body alone, so a model that learns to read success from the "ok" flag has no signal at test time (it looped, repeating calls). Anything else is left as it is."""
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return content
    if isinstance(value, dict) and len(value) == 2 and ((value.get("ok") is True and "result" in value) or (value.get("ok") is False and "error" in value)):
        return json.dumps(value["result"] if value["ok"] else {"error": value["error"]}, default=str)
    return content


def prepared(messages):
    """Messages as the template wants them: tool-call arguments as objects, tool results without the envelope, no reasoning (instruct mode), no null content."""
    out = []
    for message in messages:
        message = {k: v for k, v in message.items() if k != "reasoning_content"}
        if message["role"] == "tool":
            message["content"] = tool_body(message["content"])
        if message.get("content") is None:
            message["content"] = ""
        calls = []
        for call in message.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments or "{}")
            calls.append({**call, "function": {**call["function"], "arguments": arguments}})
        if calls:
            message["tool_calls"] = calls
        out.append(message)
    return out


def tokenized_row(tokenizer, row, max_tokens):
    """(input_ids, labels, None) for one export row, or (None, None, why) when it cannot be trained on exactly."""
    messages, tools = prepared(row["messages"]), row.get("tools") or None
    supervised = sorted(row["supervise"])
    if not supervised or any(messages[i]["role"] != "assistant" for i in supervised):
        return None, None, "no_assistant_target"
    messages = messages[: supervised[-1] + 1]

    def ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    def render(upto, prompt):
        return tokenizer.apply_chat_template(messages[:upto], tools=tools, tokenize=False, add_generation_prompt=prompt, enable_thinking=False)

    newline = ids("\n")

    def without_newline(tokens):
        return tokens[: -len(newline)] if tokens[-len(newline):] == newline else tokens

    try:
        full = ids(render(len(messages), False))
        spans = []
        for i in supervised:
            before, through = ids(render(i, True)), ids(render(i + 1, False))
            if through[: len(before)] != before or full[: len(through)] != through:
                return None, None, "prefix_mismatch"
            spans.append((len(before), len(without_newline(through))))
    except Exception as error:
        return None, None, f"render_error:{type(error).__name__}"
    full = without_newline(full)
    if len(full) > max_tokens:
        return None, None, "too_long"
    labels = [-100] * len(full)
    for start, end in spans:
        labels[start:end] = full[start:end]
    return full, labels, None


def build(rows, tokenizer, max_tokens):
    """Tokenized rows (id, input_ids, labels) and a Counter of why rows were dropped."""
    kept, dropped = [], Counter()
    for row in rows:
        input_ids, labels, why = tokenized_row(tokenizer, row, max_tokens)
        if why:
            dropped[why] += 1
        else:
            kept.append({"id": row["id"], "input_ids": input_ids, "labels": labels})
    return kept, dropped


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", nargs="+", required=True, help="sft.jsonl files written by v1_export")
    b.add_argument("--out", required=True)
    b.add_argument("--max-tokens", type=int, default=16384)
    b.add_argument("--model", default=MODEL)
    options = parser.parse_args(argv)
    from datasets import Dataset
    from transformers import AutoTokenizer

    rows = [json.loads(line) for path in options.rows for line in Path(path).read_text().splitlines()]
    kept, dropped = build(rows, AutoTokenizer.from_pretrained(options.model), options.max_tokens)
    Dataset.from_list(kept).save_to_disk(options.out)
    trained = sum(sum(1 for t in r["labels"] if t != -100) for r in kept)
    total = sum(len(r["input_ids"]) for r in kept)
    print(json.dumps({"rows_in": len(rows), "rows_kept": len(kept), "dropped": dict(dropped), "tokens": total, "trained_tokens": trained,
                      "trained_share": round(trained / max(total, 1), 4)}, indent=1))


if __name__ == "__main__":
    main()
