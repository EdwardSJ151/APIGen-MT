"""Cross-env report of the probe and conglomerate stages (gate G1 and G2)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs" / "v1"


def cause(tool):
    text = (tool["error_sample"] or "")
    if tool.get("gated"):
        return "feature gated by the product"
    if re.search(r"does not exist|not found|no such|unknown", text, re.I):
        return "needs an entity the probe could not create"
    if re.search(r"expected|invalid|must|required|blank|absent|format", text, re.I):
        return "argument the probe could not build"
    return "other: " + (text[:50] or "no message")


def main():
    config = json.loads((RUNS.parents[1] / "configs" / "v1.json").read_text())
    lines = ["| env | tools | eligible | reachable | writes | edges | drift | conglomerates | tool cov | write cov |", "|---|---|---|---|---|---|---|---|---|---|"]
    causes = {}
    for env_id in config["envs"]:
        probe = json.loads((RUNS / "probe" / f"{env_id}.json").read_text())
        cong = json.loads((RUNS / "conglomerates" / f"{env_id}.json").read_text()) if (RUNS / "conglomerates" / f"{env_id}.json").exists() else None
        lines.append(f"| {env_id} | {probe['tools_total']} | {probe['eligible_candidates']} | {probe['reachable_eligible']} ({probe['reachability']:.0%}) | "
                     f"{probe['writes_reachable']}/{probe['writes_eligible']} | {len(probe['edges'])} | {probe['drift']['drifting']} | "
                     f"{len(cong['conglomerates']) if cong else '-'} | {cong['coverage']['tools'] if cong else '-'} | {cong['coverage']['writes'] if cong else '-'} |")
        causes[env_id] = Counter(cause(t) for t in probe["tools"].values() if not t["reachable"] and not t["plumbing"] and not t["deprecated"])
        if probe["drift"]["read_tools_that_wrote"]:
            causes[env_id]["(read tools that write rows: %d)" % len(probe["drift"]["read_tools_that_wrote"])] = 0
    out = ["# v1 probe and conglomerate report", "", *lines, "", "## Why tools are unreachable (per env)", ""]
    for env_id, counter in causes.items():
        out.append(f"- **{env_id}**: " + "; ".join(f"{k} ({v})" if v else k for k, v in counter.most_common(6)))
    (RUNS / "REPORT.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
