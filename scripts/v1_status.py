"""One line per env of the v1 config: where it stands, read from the files (probe, clusters, graph, export).
    python scripts/v1_status.py"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
config = json.loads((REPO / "configs/v1.json").read_text())
rows = []
for env_id, entry in config["envs"].items():
    probe = REPO / "runs/v1/probe" / f"{env_id}.json"
    row = {"env": env_id, "group": entry.get("group", "?")}
    if probe.exists():
        p = json.loads(probe.read_text())
        eligible = [t for t in p["tools"].values() if not t["plumbing"] and not t.get("deprecated") and not t.get("gated")]
        row["tools"] = len(eligible)
        row["reach"] = sum(1 for t in eligible if t["reachable"])
    cong = REPO / "runs/v1/conglomerates" / f"{env_id}.json"
    row["clusters"] = len(json.loads(cong.read_text())["conglomerates"]) if cong.exists() else None
    deps = REPO / "runs/v1/deps" / f"{env_id}.json"
    row["skeletons"] = sum(1 for t in json.loads(deps.read_text())["tools"].values() if t["template"]) if deps.exists() else None
    row["exported"] = (REPO / "artifacts/v1" / env_id / "recipes.json").exists()
    rows.append(row)
print(f"{'env':<36}{'group':<9}{'reach':>12}{'clusters':>9}{'graph':>7}{'exported':>9}")
for r in rows:
    reach = f"{r['reach']}/{r['tools']} {r['reach'] * 100 // max(1, r['tools'])}%" if "reach" in r else "-"
    print(f"{r['env']:<36}{r['group']:<9}{reach:>12}{str(r['clusters'] or '-'):>9}{str(r['skeletons'] or '-'):>7}{'yes' if r['exported'] else '-':>9}")
