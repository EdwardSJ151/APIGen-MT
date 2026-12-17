"""Quota of one env and one arm: how many accepted episodes it needs, and which kind of episode each next attempt tries.

An attempt is one blueprint plus up to three teacher rollouts. The kinds are those of the family: `plain` and the three perturbations of v1_axes for
multi-turn episodes (`withheld`, `tool_unavailable`, `large_results`), the call shapes for single-turn, the abstention kinds, or one kind for memory and web search. The quota is a number of accepted episodes, not of attempts: attempts continue until it is met. The next kind is the one
furthest below its own share, counting the attempts still running at their observed yield. A kind that keeps failing (`give_up_after` attempts with under
`give_up_yield` accepted) is dropped and its share goes to the others, so one broken path cannot stall an env. State is saved after every attempt, so
a resubmitted job continues with new attempt numbers (an attempt number is its seed: nothing is regenerated).
"""
from __future__ import annotations

import json
import math
import threading
from collections import Counter
from pathlib import Path



def target_of(settings, write_tools):
    """Accepted episodes an env needs per arm: grows with the square root of its write tools, within [min, max]."""
    return int(min(settings["max"], max(settings["min"], round(settings["scale"] * math.sqrt(max(1, write_tools))))))


class Quota:
    def __init__(self, folder, target, available, settings):
        self.path = Path(folder) / "quota_state.json"
        self.target = target
        self.give_up_after, self.give_up_yield = settings["give_up_after"], settings["give_up_yield"]
        self.cap = settings["attempt_cap_factor"] * target
        shares = {k: settings["shares"][k] for k in settings["shares"] if k in available}
        self.shares = {k: v / sum(shares.values()) for k, v in shares.items()}
        self.lock = threading.Lock()
        self.pending = Counter()
        saved = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.attempts = Counter(saved.get("attempts", {}))
        self.accepted = Counter(saved.get("accepted", {}))
        self.next_index = saved.get("next_index", 0)

    def dropped(self, kind):
        return self.attempts[kind] >= self.give_up_after and self.accepted[kind] < self.give_up_yield * self.attempts[kind]

    def remaining(self):
        return self.target - sum(self.accepted.values())

    def next(self):
        """(kind, attempt number) for the next attempt, or None when the target is met or the attempts are used up."""
        with self.lock:
            live = [k for k in self.shares if not self.dropped(k)]
            if self.remaining() <= 0 or not live or sum(self.attempts.values()) >= self.cap:
                return None
            weight = sum(self.shares[k] for k in live)
            left_to_live = self.target - sum(self.accepted[k] for k in self.shares if k not in live)      # what the dropped kinds did not cover

            def deficit(kind):
                expected = (self.accepted[kind] + 1) / (self.attempts[kind] + 2)       # smoothed yield of this kind so far
                return left_to_live * self.shares[kind] / weight - self.accepted[kind] - self.pending[kind] * expected

            kind = max(live, key=lambda k: (deficit(k), -list(self.shares).index(k)))
            self.pending[kind] += 1
            self.next_index += 1
            return kind, self.next_index - 1

    def report(self, kind, accepted):
        with self.lock:
            self.pending[kind] -= 1
            self.attempts[kind] += 1
            self.accepted[kind] += int(accepted)
            self.path.write_text(json.dumps({"attempts": dict(self.attempts), "accepted": dict(self.accepted), "next_index": self.next_index}))

    def summary(self):
        return {"target": self.target, "accepted": sum(self.accepted.values()), "attempts": sum(self.attempts.values()),
                "by_kind": {k: {"share": round(self.shares[k], 3), "accepted": self.accepted[k], "attempts": self.attempts[k], "dropped": self.dropped(k)} for k in self.shares}}
