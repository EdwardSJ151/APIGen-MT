"""Export accepted episodes as SFT rows and report what the data looks like.

One row per supervised turn: the messages up to the end of that turn, the tools that were visible at that turn, and the indices of
the assistant messages to train on. The teacher's system prompt is left out unless asked for, and so is its reasoning.

    python src/v1_export.py --in runs/v1/shake2 [--keep-reasoning] [--system] [--clean-only]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .v1_blueprints import shown_menu
    from .v1_decontam import Decontaminator, NearDuplicates
    from .v1_envs import load_config, multistep_root
    from .v1_session import openai_tools
else:
    from v1_blueprints import shown_menu
    from v1_decontam import Decontaminator, NearDuplicates
    from v1_envs import load_config, multistep_root
    from v1_session import openai_tools

BFCL_BASE = {"user_turns": 3.67, "calls": 5.7}


def split_turns(messages):
    """Indices of the messages of each turn of a session: a turn starts at a user message."""
    starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
    return [(a, b) for a, b in zip(starts, [*starts[1:], len(messages)])]


def clean(message, keep_reasoning):
    out = {k: v for k, v in message.items() if k != "reasoning_content" or keep_reasoning}
    if out["role"] == "assistant" and out.get("tool_calls") and not out.get("content"):
        out["content"] = ""
    return out


def rows_of(root, record, keep_reasoning=False, include_system=False):
    bp, episode = record["blueprint"], record["episode"]
    include_system = include_system or bool(bp.get("system_prompt"))
    menu = shown_menu(root, bp)
    rows = []
    for index, session in enumerate(episode["sessions"]):
        messages = session["messages"]
        turns = split_turns(messages)
        for position, (start, end) in enumerate(turns):
            number = session["turns"][position]
            visible = None
            if episode.get("turns"):
                visible = episode["turns"][number - 1].get("tools_visible")
            tools = openai_tools(menu, visible if visible is not None else episode.get("tools"))
            prefix = messages[: end]
            if not include_system:
                prefix = [m for m in prefix if m["role"] != "system"]
            offset = len(messages[:end]) - len(prefix)
            supervise = [i - offset for i in range(start, end) if messages[i]["role"] == "assistant"]
            body = []
            for i, message in enumerate(prefix):
                current = i >= start - offset
                body.append(clean(message, keep_reasoning and current))
            rows.append({"id": f"{record['id']}:s{index}:t{number}", "messages": body, "tools": tools, "supervise": supervise, "tags": record["tags"]})
    return rows


def report(records):
    by = defaultdict(list)
    for r in records:
        by[(r["tags"]["family"], r["tags"]["variant"])].append(r)
    lines = {}
    for key, group in sorted(by.items()):
        turns = [r["tags"]["turns"] for r in group]
        calls = [r["tags"]["calls"] for r in group]
        menus = [len(r["blueprint"]["menu"]) for r in group]
        no_call = sum(1 for r in group for t in r["blueprint"]["turns"] if not t["expected_calls"])
        total_turns = sum(turns)
        lines[f"{key[0]}/{key[1]}"] = {
            "episodes": len(group), "mean_turns": round(statistics.mean(turns), 2), "mean_calls": round(statistics.mean(calls), 2),
            "max_calls": max(calls), "mean_menu": round(statistics.mean(menus), 1), "no_call_turn_share": round(no_call / max(1, total_turns), 3),
            "with_failed_calls": sum(1 for r in group if r["tags"].get("failed_calls")), "envs": dict(Counter(e for r in group for e in r["tags"]["envs"])),
        }
    return {"bfcl_base_for_reference": BFCL_BASE, "groups": lines}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="folder", required=True)
    parser.add_argument("--keep-reasoning", action="store_true")
    parser.add_argument("--system", action="store_true")
    parser.add_argument("--clean-only", action="store_true", help="drop episodes in which the teacher made a failed call")
    parser.add_argument("--max-chars", type=int, default=520000, help="drop rows longer than this many characters (about 120k tokens at the 4.3 characters per token measured on our rows; the data cap is 128k tokens)")
    parser.add_argument("--decontam", action="store_true", help="drop episodes whose user text matches benchmark test text, and near duplicates")
    parser.add_argument("--config")
    options = parser.parse_args(argv)
    config = load_config(options.config)
    root = multistep_root(config)
    folder = Path(options.folder)
    records = [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()]
    if options.clean_only:
        records = [r for r in records if not r["tags"].get("failed_calls")]
    removed = {"benchmark": [], "near_duplicate": []}
    if options.decontam:
        detector, near, kept = Decontaminator(root), NearDuplicates(), []
        for r in records:
            texts = [t["user_text"] for t in r["blueprint"]["turns"]]
            hit = next((h for h in map(detector.hit, texts) if h), None)
            if hit:
                removed["benchmark"].append({"id": r["id"], "criterion": hit[0]})
            elif near.add(" ".join(texts), r["blueprint"].get("variant_of") or r["blueprint"]["id"]):
                removed["near_duplicate"].append({"id": r["id"]})
            else:
                kept.append(r)
        records = kept
    rows = [row for r in records for row in rows_of(root, r, options.keep_reasoning, options.system)]
    too_long = [r["id"] for r in rows if len(json.dumps(r, default=str)) > options.max_chars]
    rows = [r for r in rows if r["id"] not in set(too_long)]
    with (folder / "sft.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")
    summary = report(records)
    summary["rows"] = len(rows)
    summary["dropped_too_long"] = len(too_long)
    if options.decontam:
        summary["decontamination"] = {"benchmark_hits": len(removed["benchmark"]), "near_duplicates": len(removed["near_duplicate"]), "details": removed,
                                      "benchmark_texts_checked_against": len(detector.texts), "sources": detector.sources}
    (folder / "report.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
