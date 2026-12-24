"""Recovery slices from the model's own errors (Fission-GRPO, offline): a play that hit an env error becomes a prompt "here is what went
wrong, now go on", scored by the existing single-reply GRPO reward.

Input: `play_pool.py errors` output, {"blueprint", "episode"} per play with at least one failed call. For each failed call of an `act` turn:
- the prompt is the conversation up to and including the error result, with the tools visible at that turn (v1_export.rows_of and
  v1_rl.slices_of, the training format of every other slice);
- the reference is the turn's expected calls that the play has not yet made successfully (same tool, every expected argument equal), keeping
  only those whose argument values all appear in what the model has seen (the user's words, earlier results). The play's world can differ
  from the reference run's (another id was created, a step failed), and a label with a value the model never saw would teach guessing;
- a point with nothing left to call, or with no grounded call, is skipped; at most `--per-blueprint` points per play.
The tool messages of an episode hold the product's body alone, so errors are taken from the episode's call list (one entry per tool
message, in order); a play where the two counts differ is skipped.

    python scripts/fission_slices.py --plays errors.jsonl --out recovery.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from v1_envs import load_config, multistep_root  # noqa: E402
from v1_export import rows_of  # noqa: E402
from v1_rl import slices_of  # noqa: E402


def leaves(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from leaves(v)
    elif isinstance(value, list):
        for v in value:
            yield from leaves(v)
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, (int, float)):
        yield str(value)
    elif isinstance(value, str) and len(value) >= 2:
        yield value


def grounded(arguments, seen):
    """Every argument value is in the text the model has seen (the prefix of the slice)."""
    return all(leaf in seen for leaf in leaves(arguments))


def made(expected, calls):
    """The play made this expected call successfully: same tool, every expected argument equal (the model may add optional ones)."""
    want = expected.get("resolved_args") or {}
    return any(c["tool"] == expected["tool"] and c["result"].get("ok") and all(c["arguments"].get(k) == v for k, v in want.items()) for c in calls)


def prefix_text(messages):
    parts = []
    for m in messages:
        parts.append(m.get("content") or "")
        for call in m.get("tool_calls") or []:
            arguments = call.get("function", {}).get("arguments")
            parts.append(arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False))
    return "\n".join(parts)


def recovery_slices(root, play, per_blueprint=2, counts=None):
    counts = counts if counts is not None else Counter()
    bp, episode = play["blueprint"], play["episode"]
    calls = episode["calls"]
    tool_messages = sum(1 for s in episode["sessions"] for m in s["messages"] if m["role"] == "tool")
    if tool_messages != len(calls):
        counts["skipped: tool messages and calls differ"] += 1
        return []
    record = {"id": f"{bp['id']}~fission", "blueprint": bp, "episode": episode, "tags": {"source": "fission"}}
    out = []
    for piece in slices_of(rows_of(root, record)):
        if len(out) >= per_blueprint:
            break
        messages = piece["messages"]
        if not messages or messages[-1]["role"] != "tool":
            continue
        k = sum(1 for m in messages if m["role"] == "tool") - 1
        failed = calls[k]
        if failed["result"].get("ok"):
            continue
        turn_number = failed["turn"]
        turn = bp["turns"][turn_number - 1]
        if turn["expected_behavior"] != "act":
            counts["skipped: not an act turn"] += 1
            continue
        before = [c for c in calls[:k] if c["turn"] == turn_number]
        remaining = [e for e in turn["expected_calls"] if not e.get("expect_error") and not made(e, before)]
        if not remaining:
            counts["skipped: nothing left to call"] += 1
            continue
        seen = prefix_text(messages)
        keep = [e for e in remaining if grounded(e.get("resolved_args") or {}, seen)]
        if not keep:
            counts["skipped: no grounded call"] += 1
            continue
        reference = {"content": "", "tool_calls": [{"id": f"call_{i}", "type": "function",
                                                     "function": {"name": e["tool"], "arguments": json.dumps(e.get("resolved_args") or {})}}
                                                    for i, e in enumerate(keep)]}
        if [(e["tool"], e.get("resolved_args") or {}) for e in keep] == [(failed["tool"], failed["arguments"])]:
            counts["skipped: reference repeats the failed call"] += 1
            continue
        out.append({"id": piece["id"], "messages": messages, "tools": piece["tools"], "reference": reference,
                    "fission": {"failed_tool": failed["tool"], "error": json.dumps(failed["result"].get("error"), default=str)[:300], "turn": turn_number}})
        counts["kept"] += 1
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plays", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-blueprint", type=int, default=2)
    options = parser.parse_args()
    root = multistep_root(load_config())
    counts, written = Counter(), 0
    with open(options.plays) as source, open(options.out, "w") as out:
        for line in source:
            play = json.loads(line)
            counts["plays"] += 1
            for piece in recovery_slices(root, play, options.per_blueprint, counts):
                out.write(json.dumps(piece, default=str) + "\n")
                written += 1
    print(json.dumps({"written": written, **counts}))


if __name__ == "__main__":
    main()
