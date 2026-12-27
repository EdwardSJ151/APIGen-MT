"""Reward and rows for GRPO on accepted blueprints; no torch, so it runs wherever the generator runs.

An episode is played the way it was generated and accepted: the user turns of the blueprint are scripted, the model answers each one with
tool calls on a fresh env, and v1_acceptance.score checks every turn against the blueprint (state after the turn, the calls that had to
happen, replies to asks and refusals). The reward is that same verdict, so RL optimises what the data was filtered for.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

if __package__:
    from .v1_acceptance import rollout, score
    from .v1_blueprints import volatile_of
else:
    from v1_acceptance import rollout, score
    from v1_blueprints import volatile_of


def reward_of(verdict):
    """Half the share of turns that pass, half for passing every turn: a sample counts as solved only when all turns are right (as in BFCL
    multi-turn), and the share keeps a gradient on a rollout that gets the early turns right."""
    turns = [t["ok"] for t in verdict["turns"]]
    return 0.5 * sum(turns) / len(turns) + 0.5 * float(verdict["ok"])


def call_penalty(bp, episode, extra=0.05, repeat=0.3, cap=0.5):
    """Cost of wasted calls, in reward units: `extra` per call beyond the blueprint's expected calls in a turn, `repeat` per call identical (tool and
    arguments) to the call just before it in the same turn; at most `cap`. PROVE's efficiency term and the per-step and repeat penalties of agentic-RL
    practice; without them a rollout that loops but ends right scores the same as a direct one."""
    total = 0.0
    for number, turn in enumerate(bp["turns"], 1):
        calls = [(c["tool"], json.dumps(c["arguments"], sort_keys=True, default=str)) for c in episode["calls"] if c["turn"] == number]
        total += extra * max(0, len(calls) - len(turn["expected_calls"]))
        total += repeat * sum(1 for a, b in zip(calls, calls[1:]) if a == b)
    return min(cap, total)


def blueprints_of(episode_files):
    """Blueprint id -> blueprint, from the episodes.jsonl files of accepted runs."""
    found = {}
    for path in episode_files:
        for line in Path(path).read_text().splitlines():
            blueprint = json.loads(line)["blueprint"]
            found[blueprint["id"]] = blueprint
    return found


def prompt_rows(blueprints, families=("mt_state",)):
    """One dataset row per playable blueprint of `families` (only memory blueprints play over several sessions). The prompt is the blueprint id: the
    rollout loop looks the blueprint up and writes the real conversation itself, since each blueprint has its own tool menu and scripted user turns."""
    return [{"prompt": [{"role": "user", "content": bp["id"]}], "bp_id": bp["id"], "env": bp["envs"][0]["env_id"]}
            for bp in blueprints.values() if bp["family"] in families and (bp["family"] == "memory" or not any(t.get("new_session") for t in bp["turns"]))]


def mixed_rows(slice_rows, played_rows, share):
    """The prompts of a mixed run: every slice once, and the played tasks repeated whole until they make up about `share` of the rows."""
    copies = max(1, round(share / (1 - share) * len(slice_rows) / len(played_rows)))
    return slice_rows + played_rows * copies


def play(chat, root, probes, bp, max_context_chars, penalise=False):
    """Play one blueprint with `chat(messages, tools)` as the model; the state check skips the kinds the env's probe found to drift on their own
    (clocks, counters), as it did at generation. `penalise` subtracts `call_penalty`. Returns (episode, verdict, reward)."""
    episode = rollout(chat, root, bp, system_prompt=None, volatile_kinds=volatile_of(probes, bp), max_context_chars=max_context_chars)
    verdict = score(bp, episode)
    reward = reward_of(verdict) - (call_penalty(bp, episode) if penalise else 0.0)
    return episode, verdict, reward


# ---- slice-level GRPO (one decision per prompt; Grafting/Fathoming, Fission-GRPO): the reference is the next assistant message of an accepted episode

def slices_of(rows):
    """One slice per supervised assistant message of v1_export rows: the conversation before it, the tools visible at that turn, and the message."""
    out = []
    for row in rows:
        for i in row["supervise"]:
            message = row["messages"][i]
            out.append({"id": f"{row['id']}:m{i}", "messages": row["messages"][:i], "tools": row["tools"],
                        "reference": {"content": message.get("content") or "", "tool_calls": message.get("tool_calls") or []}})
    return out


def _calls(message):
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function", call)
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                arguments = {"__unparsed__": arguments}
        calls.append((function.get("name"), arguments if isinstance(arguments, dict) else {"__value__": arguments}))
    return calls


def _value_score(got, want):
    if got == want:
        return 1.0
    if isinstance(got, str) and isinstance(want, str):
        a, b = set(got.lower().split()), set(want.lower().split())
        return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0
    return 0.0


CONFIRMATION = re.compile(r"would you like me to|shall i |do you want me to|should i (proceed|go ahead)|please confirm|can you confirm|"
                          r"confirm (that|if|whether|before)|before i proceed|let me know if you('d| would) like me to", re.I)


def text_reward(reference, reply):
    """A reply without calls where the reference has none: it must do what the reference does. When the reference asks the user something (a
    missing value), the reply must ask too; when it does not, the reply must not stop to ask permission or confirmation, which the reference did not
    need. Empty replies score 0."""
    if not reply.strip():
        return 0.0
    if "?" in reference and not CONFIRMATION.search(reference):
        return 1.0 if "?" in reply else 0.2
    return 0.0 if CONFIRMATION.search(reply) and not CONFIRMATION.search(reference) else 1.0


def slice_reward(reference, reply, text="strict"):
    """1.0 when the reply makes the same calls as the reference (same names and arguments, any order), or, when the reference makes no call, when the
    reply makes none either. Otherwise partial credit for close calls, capped at 0.5 (Fathoming caps non-exact answers the same way): 0.4 x name F1 +
    0.6 x the mean argument agreement of name-matched calls (exact values, or word overlap for strings), minus 0.1 per call beyond the reference's."""
    want, got = _calls(reference), _calls(reply)
    if not want:
        if got:
            return 0.0
        # "original": S-GRPO 1's reward (2026-12-18), full credit for any reply without a call; "strict": text_reward (since 2026-12-18 22:22)
        return 1.0 if text == "original" else text_reward(reference.get("content") or "", reply.get("content") or "")
    if not got:
        return 0.0
    canon = lambda calls: sorted((n, json.dumps(a, sort_keys=True, default=str)) for n, a in calls)
    if canon(got) == canon(want):
        return 1.0
    remaining, matched = list(want), []
    for name, arguments in got:
        for k, (wname, wargs) in enumerate(remaining):
            if wname == name:
                matched.append((arguments, wargs))
                del remaining[k]
                break
    name_f1 = 2 * len(matched) / (len(got) + len(want))
    agreement = 0.0
    if matched:
        scores = []
        for arguments, wargs in matched:
            keys = set(arguments) | set(wargs)
            scores.append(sum(_value_score(arguments.get(k), wargs.get(k)) for k in keys) / len(keys) if keys else 1.0)
        agreement = sum(scores) / len(scores)
    extra = max(0, len(got) - len(want))
    return max(0.0, min(0.5, 0.5 * (0.4 * name_f1 + 0.6 * agreement) - 0.1 * extra))
