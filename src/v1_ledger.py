"""What was already planned, per scope, so the next attempt is a different one.

A scope is the set of attempts that could repeat each other: a cluster for multi-turn episodes, a cluster and kind for single-turn and abstention,
a backend for memory, the corpus for web search. Every attempt whose plan or draw passed the first checks is noted, whether or not the episode is
accepted later: a rejected slot is retired, never planned again.

Attempts run in rounds. Inside a round every attempt sees the ledger as it was when the round started (`committed`), and `merge` adds the round's notes
in attempt order, so the result does not depend on which worker finishes first. Each attempt of a round has its own `slot`, and the first tool or item
it picks is the one of that rank in the least-used-first order, so attempts of one round start from different places.
"""
from __future__ import annotations

import json
import random
import re
import threading
from collections import Counter, defaultdict
from pathlib import Path

STOP = frozenset("a an the of to for and in on with by from that this is are be as at or it its their his her then also into".split())


def tokens(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOP}


def similarity(a, b):
    """Overlap of the words of two goals (0 to 1)."""
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def call_key(calls):
    """The identity of a set of calls: tools and arguments, in any order."""
    return json.dumps(sorted(json.dumps(c, sort_keys=True, default=str) for c in calls))


class Ledger:
    def __init__(self, folder):
        self.path = Path(folder) / "ledger.jsonl"
        self.lock = threading.Lock()
        self.committed = defaultdict(list)
        self.pending = []
        self.round = 0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                record = json.loads(line)
                self.committed[record["scope"]].append(record)
                self.round = max(self.round, record["round"] + 1)

    def note(self, scope, index, goal="", items=(), key=""):
        with self.lock:
            self.pending.append({"scope": scope, "index": index, "goal": goal, "items": sorted(items), "key": key})

    def merge(self):
        with self.lock:
            new = sorted(self.pending, key=lambda r: r["index"])
            self.pending = []
            with self.path.open("a") as handle:
                for record in new:
                    record["round"] = self.round
                    handle.write(json.dumps(record) + "\n")
                    self.committed[record["scope"]].append(record)
            self.round += 1

    def scope(self, name, slot=0, index=0):
        return Scope(self, name, slot, index)


class Scope:
    """One attempt's view of one scope: the ledger as it was at the start of the round, and where to note this attempt."""

    def __init__(self, ledger, name, slot, index):
        self.ledger, self.name, self.slot, self.index = ledger, name, slot, index
        self.records = list(ledger.committed[name])
        self.usage = Counter(i for r in self.records for i in r["items"])
        self.keys = {r["key"] for r in self.records if r["key"]}

    def goals(self):
        return [r["goal"] for r in self.records if r["goal"]]

    def covered(self):
        return set(self.usage)

    def pick(self, pool):
        """The member of `pool` at this attempt's rank in the least-used-first order (ties broken by a shuffle fixed by the round)."""
        names = sorted(pool)
        random.Random(f"{self.name}:{self.ledger.round}").shuffle(names)
        names.sort(key=lambda n: self.usage[n])
        return names[self.slot % len(names)]

    def too_close(self, goal, limit):
        """The earlier goal this one repeats (word overlap at or above `limit`), or None."""
        return next((g for g in self.goals() if similarity(goal, g) >= limit), None)

    def note(self, goal="", items=(), key=""):
        self.ledger.note(self.name, self.index, goal, items, key)
