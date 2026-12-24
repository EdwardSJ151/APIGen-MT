"""Resume-turn weighting for slice-level GRPO: repeat the slices where the model must act again after a no-call turn, thin out plain summaries.

A slice id is `<blueprint>:s<session>:t<turn>:m<message>`, `t` 1-based over the blueprint's turns (v1_export.rows_of). Roles:
- resume: the first assistant reply of a turn whose menu_delta restores a tool, and of the turn right after an `ask` turn (the value is given);
- decision: the first reply of an `ask` turn (a value is withheld) or a `refuse_missing_tool` turn (a tool is missing);
- plain_text: any other slice whose reference reply has no call (a summary, an answer);
- other: the rest (calls in ordinary turns, later replies of a turn).
Resume slices are written `--resume-weight` times (an integer), decision slices `--decision-weight` times (default 1, unchanged), plain_text
slices kept with probability `--text-weight` (seed 0), others once.
Why: Critical-State RL (arXiv 2609.24985, Gemma-4-26B-A4B on BFCL v4) raised miss_func from 0.14 to 0.28 by training the recovery turn (the call
after the function appears), while training the refusal turn itself lowered it to 0.095; their scenarios are sampled from BFCL items, so this is
in-distribution evidence. BFCL never scores the text of a reply at a no-call turn, while a text reply where a call is due fails the turn
(bfcl_eval multi_turn_checker), so plain summaries carry the least BFCL signal. The weights are a first guess.

    python scripts/slice_roles.py --slices filtered.jsonl --pool splits/train.jsonl --out weighted.jsonl
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

SLICE_ID = re.compile(r"^(?P<blueprint>.*):s(?P<session>\d+):t(?P<turn>\d+):m(?P<message>\d+)$")
DECISION_BEHAVIOURS = {"ask", "refuse_missing_tool"}


def parse(slice_id):
    m = SLICE_ID.match(slice_id)
    if not m:
        raise ValueError(f"not a slice id: {slice_id}")
    return m["blueprint"].split("~")[0], int(m["session"]), int(m["turn"]), int(m["message"])      # "<bp>~fission": a recovery slice of that blueprint


def turn_roles(blueprint):
    """0-based turn index -> 'resume' or 'decision', for the turns whose first reply has one of those roles."""
    turns, out = blueprint["turns"], {}
    for i, turn in enumerate(turns):
        if turn.get("expected_behavior") in DECISION_BEHAVIOURS:
            out[i] = "decision"
        elif (i > 0 and turns[i - 1].get("expected_behavior") == "ask") or (turn.get("menu_delta") or {}).get("restore"):
            out[i] = "resume"
    return out


def roles(slices, blueprints):
    """slice id -> role, for a list of slice records. A reply is the first of its turn when the message before it is the user's (later replies
    follow a tool result); this holds for a filtered subset too, where the lowest message number present need not be the first reply."""
    out = {}
    for piece in slices:
        blueprint, session, turn, message = parse(piece["id"])
        bp = blueprints.get(blueprint)
        is_first = bool(piece["messages"]) and piece["messages"][-1]["role"] == "user"
        role = turn_roles(bp).get(turn - 1) if bp is not None and is_first else None
        if role:
            out[piece["id"]] = role
        elif not (piece["reference"].get("tool_calls")):
            out[piece["id"]] = "plain_text"
        else:
            out[piece["id"]] = "other"
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slices", required=True)
    parser.add_argument("--pool", required=True, help="the split the slices came from (rl_split format: one blueprint per line)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume-weight", type=int, default=2)
    parser.add_argument("--decision-weight", type=int, default=1)
    parser.add_argument("--text-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    blueprints = {}
    with open(options.pool) as f:
        for line in f:
            bp = json.loads(line)["blueprint"]
            blueprints[bp["id"]] = bp
    lines = Path(options.slices).read_text().splitlines()
    slices = [json.loads(line) for line in lines]
    found = roles(slices, blueprints)
    missing = sum(1 for piece in slices if parse(piece["id"])[0] not in blueprints)
    if missing > 0.01 * len(slices):
        raise SystemExit(f"{missing} of {len(slices)} slices have no blueprint in {options.pool}: wrong pool?")
    rng, written, counts = random.Random(options.seed), 0, Counter(found.values())
    with open(options.out, "w") as out:
        for line, piece in zip(lines, slices):
            role = found[piece["id"]]
            if role == "resume":
                copies = options.resume_weight
            elif role == "decision":
                copies = options.decision_weight
            else:
                copies = 1 if role == "other" or rng.random() < options.text_weight else 0
            out.write((line + "\n") * copies)
            written += copies
    print(json.dumps({"slices": len(slices), "roles": dict(counts), "written": written, "no_blueprint": missing,
                      "resume_weight": options.resume_weight, "decision_weight": options.decision_weight, "text_weight": options.text_weight}))


if __name__ == "__main__":
    main()
