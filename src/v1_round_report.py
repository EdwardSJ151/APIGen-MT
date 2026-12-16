"""One Markdown report for a generation folder: yields, why samples were rejected, what accepted ones look like, perplexity, decontamination.

    python src/v1_round_report.py --in runs/v1/smoke1 [--ppl runs/v1/smoke1/ppl.jsonl]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BFCL = {"user_turns": 3.67, "calls": 5.7, "max_calls": 10}


def load(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def reason_key(record):
    if record["stage"] == "construct":
        text = str(record.get("reason", ""))
        return "construct: " + re.sub(r"\d+|['\"][^'\"]*['\"]", "#", text.split("|")[0])[:70]
    if record["stage"] in ("variant_reference", "validate"):
        return f"{record['stage']}: " + re.sub(r"\d+|['\"][^'\"]*['\"]", "#", str(record.get("reason", "")))[:70]
    verdict = record.get("verdict") or {}
    reasons = [r for t in verdict.get("turns", []) for r in t.get("reasons", [])]
    first = reasons[0] if reasons else str(verdict.get("error", "no reason"))
    return "rollout: " + re.sub(r"\d+|['\"][^'\"]*['\"]", "#", first)[:70]


def family_of(record):
    return (record.get("tags") or {}).get("family") or record.get("family") or "?"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="folder", required=True)
    parser.add_argument("--ppl")
    options = parser.parse_args(argv)
    folder = Path(options.folder)
    episodes, rejections = load(folder / "episodes.jsonl"), load(folder / "rejections.jsonl")
    out = [f"# Generation report: {folder.name}", ""]

    by = defaultdict(list)
    for e in episodes:
        by[(e["tags"]["family"], e["tags"]["variant"])].append(e)
    rejected = Counter()
    for r in rejections:
        rejected[(family_of(r), (r.get("tags") or {}).get("variant") or r.get("kind") or r.get("variant") or "base")] += 1
    out += ["## Yield", "", "| family | variant | accepted | rejected | yield |", "|---|---|---|---|---|"]
    for key in sorted(set(by) | set(rejected)):
        a, r = len(by.get(key, [])), rejected.get(key, 0)
        out.append(f"| {key[0]} | {key[1]} | {a} | {r} | {a / max(1, a + r):.0%} |")

    out += ["", "## Why samples were rejected", ""]
    for family in sorted({family_of(r) for r in rejections}):
        counts = Counter(reason_key(r) for r in rejections if family_of(r) == family)
        out.append(f"**{family}**")
        out += [f"- {n} x {k}" for k, n in counts.most_common(6)]
        out.append("")

    out += ["## Shape of accepted episodes", "", f"BFCL base multi-turn for reference: {BFCL['user_turns']} user turns, {BFCL['calls']} calls (max {BFCL['max_calls']}).", "",
            "| family/variant | n | mean turns | mean calls | max calls | no-call turns | with a failed call | mean menu |", "|---|---|---|---|---|---|---|---|"]
    for key, group in sorted(by.items()):
        turns = [g["tags"]["turns"] for g in group]
        calls = [g["tags"]["calls"] for g in group]
        total = sum(turns)
        no_call = sum(1 for g in group for t in g["blueprint"]["turns"] if not t["expected_calls"])
        out.append(f"| {key[0]}/{key[1]} | {len(group)} | {statistics.mean(turns):.2f} | {statistics.mean(calls):.2f} | {max(calls)} | {no_call / max(1, total):.0%} | "
                   f"{sum(1 for g in group if g['tags'].get('failed_calls'))} | {statistics.mean(len(g['blueprint']['menu']) for g in group):.0f} |")

    out += ["", "## Coverage of envs and conglomerates", ""]
    envs = Counter(e for g in episodes for e in g["tags"]["envs"])
    out.append("- envs: " + ", ".join(f"{k} {v}" for k, v in sorted(envs.items())))
    congs = {c for g in episodes for c in g["tags"]["conglomerates"]}
    out.append(f"- distinct conglomerates used: {len(congs)}")
    combos = [g for g in episodes if g["tags"].get("combo")]
    out.append(f"- combos accepted: {len(combos)} (coupled across products: {sum(1 for g in combos if g['tags'].get('coupled'))})")
    menus = Counter(g["tags"]["menu_policy"] for g in episodes)
    out.append("- menu policies: " + ", ".join(f"{k} {v}" for k, v in menus.items()))

    if options.ppl and Path(options.ppl).exists():
        rows = load(options.ppl)
        scored = [r for r in rows if r.get("nll") is not None]
        groups = defaultdict(list)
        for r in scored:
            groups[f"{r['tags']['family']}/{r['tags']['variant']}"].append(r)
        out += ["", "## Perplexity under the student (assistant tokens only)", "", f"rows scored {len(scored)} of {len(rows)}", "",
                "| group | rows | mean NLL | ppl | tool-call NLL | prose NLL |", "|---|---|---|---|---|---|"]
        for key, group in sorted(groups.items()):
            nll = statistics.mean(r["nll"] for r in group)
            tool = [r["nll_tool"] for r in group if r.get("nll_tool") is not None]
            text = [r["nll_text"] for r in group if r.get("nll_text") is not None]
            out.append(f"| {key} | {len(group)} | {nll:.3f} | {2.718281828 ** nll:.2f} | {statistics.mean(tool):.3f} | {statistics.mean(text):.3f} |" if tool and text else
                       f"| {key} | {len(group)} | {nll:.3f} | {2.718281828 ** nll:.2f} | - | - |")
    report = folder / "report.json"
    if report.exists():
        data = json.loads(report.read_text())
        if "decontamination" in data:
            d = data["decontamination"]
            out += ["", "## Decontamination", "", f"checked against {d['benchmark_texts_checked_against']} benchmark strings: {d['benchmark_hits']} benchmark hits, {d['near_duplicates']} near duplicates removed."]
    text = "\n".join(out) + "\n"
    (folder / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
