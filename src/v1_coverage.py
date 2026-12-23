"""Tool-coverage runs: multi-turn episodes on one env until a share of its tools has been called.

The starting point is the tools the cleaned data already calls (`configs/house_used.json`: env -> {"tools": [...], "clusters": {cluster_id: episodes}, "arms": {...}},
written by scripts/coverage_used.py). Each attempt picks a cluster that still holds unused tools (weighted by how many it holds and
inversely by how many accepted episodes the cluster has, so thin clusters come first) and one or two of those tools as its focus; the plan
must call one of them. An episode is kept only if it passes every usual check and calls, with a successful result, a tool not called
before. Attempts rotate over the arms; arm B targets only the tools its menus may hold. A tool that fails `unreachable_after` focused
attempts is set aside. The state (`coverage_state.json`) is rewritten after every round, so a resubmitted job continues.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class Coverage:
    def __init__(self, env_id, probe, used, folder, arms, settings):
        self.env_id, self.folder, self.settings = env_id, Path(folder), settings
        self.tools = set(probe["tools"])
        start = used.get(env_id, {})
        self.used = set(start.get("tools", [])) & self.tools
        self.clusters = Counter(start.get("clusters", {}))
        self.allowed = {a["name"]: {t for c in a["congs"][env_id]["conglomerates"] if "mt_state" in c["families"] for t in c["tools"]} for a in arms}
        self.fails, self.unreachable, self.attempts, self.accepted = Counter(), set(), 0, Counter()
        self.lock = threading.Lock()
        missing = max(0, int(settings["target"] * len(self.tools) + 0.999) - len(self.used))
        self.budget = max(settings["min_attempts"], int(settings["attempts_per_missing_tool"] * missing))   # fixed by the starting gap, so a resubmit keeps it
        state = self.folder / "coverage_state.json"
        if state.exists():
            data = json.loads(state.read_text())
            self.used |= set(data["used"])
            self.clusters.update({k: v - start.get("clusters", {}).get(k, 0) for k, v in data["clusters"].items()})
            self.fails, self.unreachable = Counter(data["fails"]), set(data["unreachable"])
            self.attempts, self.accepted = data["attempts"], Counter(data["accepted"])

    def share(self):
        return len(self.used) / len(self.tools)

    def open_tools(self, arm=None):
        left = self.tools - self.used - self.unreachable
        return left & self.allowed[arm] if arm else left

    def done(self):
        return self.share() >= self.settings["target"] or not self.open_tools() or self.attempts >= self.budget

    def pick(self, arm, rng):
        """(cluster, focus tools) for one attempt in `arm`, or None when the arm can reach no unused tool."""
        with self.lock:
            left = self.open_tools(arm["name"])
            options = [(c, sorted(set(c["tools"]) & left)) for c in arm["congs"][self.env_id]["conglomerates"] if "mt_state" in c["families"]]
            options = [(c, tools) for c, tools in options if tools]
            if not options:
                return None
            cluster, tools = rng.choices(options, weights=[len(t) / (1 + self.clusters[c["id"]]) for c, t in options])[0]
            return cluster, rng.sample(tools, min(len(tools), self.settings["focus_tools"]))

    def new_tools(self, episode):
        return {c["tool"] for c in episode.get("calls", []) if c["result"].get("ok") and c.get("env_id", self.env_id) == self.env_id} - self.used

    def accept(self, episode):
        """The acceptance rule of a coverage run: None (keep) when the episode calls a tool not called before; the tools count from now on."""
        with self.lock:
            fresh = self.new_tools(episode)
            if not fresh:
                return "calls no tool that was not called before"
            self.used |= fresh
            return None

    def report(self, arm, cluster, focus, kept):
        with self.lock:
            self.attempts += 1
            if kept:
                self.clusters[cluster["id"]] += 1
                self.accepted[arm["name"]] += 1
            for tool in focus:
                if tool in self.used:
                    continue
                self.fails[tool] += 1
                if self.fails[tool] >= self.settings["unreachable_after"]:
                    self.unreachable.add(tool)

    def save(self):
        with self.lock:
            data = {"env": self.env_id, "tools": len(self.tools), "used": sorted(self.used), "share": round(self.share(), 4), "clusters": dict(self.clusters),
                    "fails": dict(self.fails), "unreachable": sorted(self.unreachable), "attempts": self.attempts, "budget": self.budget, "accepted": dict(self.accepted)}
        (self.folder / "coverage_state.json").write_text(json.dumps(data, indent=1))
        return data


def drive_coverage(run_item, chat, root, config, probes, options, env_id, arms, outputs):
    """Rounds of `options.workers` attempts on `env_id` until the coverage target is met, no unused tool is left in reach, or the budget is spent.
    `arms`: the arm contexts to rotate over; `outputs`: arm name -> Output (each arm writes its own folder)."""
    settings = {**config["generation"]["coverage"], **({"target": options.coverage} if options.coverage else {})}
    used = json.loads(Path(options.used).read_text())
    cov = Coverage(env_id, probes[env_id], used, options.out, arms, settings)
    rng = random.Random(f"{options.seed}:coverage:{env_id}")
    index = cov.attempts

    def attempt(arm, cluster, focus, slot, number):
        args = argparse.Namespace(**{**vars(options), "arm": arm, "cluster": cluster["id"], "focus": {env_id: focus}, "accept": cov.accept, "force": None})
        kept = False
        try:
            kept = bool(run_item(chat, root, config, probes, arm["congs"], args, ("mt_state", None, [env_id], number, slot), outputs[arm["name"]]))
        finally:
            cov.report(arm, cluster, focus, kept)

    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        while not cov.done():
            jobs = []
            for slot in range(options.workers):
                arm = arms[(index + slot) % len(arms)]
                pick = cov.pick(arm, rng)
                if pick:
                    jobs.append(pool.submit(attempt, arm, *pick, slot, index + slot))
            if not jobs:
                break
            index += options.workers
            for job in jobs:
                job.result()
            for out in outputs.values():
                out.ledger.merge()
            state = cov.save()
            print(f"{env_id}: coverage {state['share']:.1%} ({len(state['used'])}/{state['tools']}), attempts {state['attempts']}, kept {state['accepted']}, set aside {len(state['unreachable'])}", flush=True)
    return cov.save()
