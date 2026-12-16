"""Per env, the tools that still cannot be called, with the cause read from the last error: the list for whoever fixes the envs.
    python scripts/v1_unreachable.py   ->  runs/v1/UNREACHABLE.json (+ a short table on stdout)"""
import collections
import glob
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CAUSES = [
    ("gated: the product refuses (plan/feature/subscription)", lambda t, e: t.get("gated")),
    ("route not implemented in the env", lambda t, e: re.search(r"Cannot (GET|POST|PUT|DELETE|PATCH)|Route .* not found", e, re.I)),
    ("needs an installed app: no tool can create one (world change)", lambda t, e: re.search(r"App with key", e, re.I)),
    ("the env does not answer the tool itself ('Not Found <tool>')", lambda t, e: re.search(r"not found [a-z_]+: \{", e, re.I)),
    ("needs an entity/state the agent could not create", lambda t, e: re.search(r"not.?found|does not exist|no such|404", e, re.I)),
    ("permission/auth context", lambda t, e: re.search(r"unauthor|forbidden|permission|401|403", e, re.I)),
    ("arguments the agent could not build", lambda t, e: re.search(r"invalid|required|must |mandatory|missing|absent|unprocess|schema|expected|blank|too few", e, re.I)),
    ("error without a message", lambda t, e: not e.strip()),
]
last = {}
for line in (REPO / "runs/v1/probe/repair_log.jsonl").read_text().splitlines():
    row = json.loads(line)
    last[(row["env"], row["tool"])] = row
summary = {}
for path in sorted(glob.glob(str(REPO / "runs/v1/probe/*.json"))):
    env = Path(path).stem
    probe = json.load(open(path))
    count, examples = collections.Counter(), collections.defaultdict(list)
    for name, tool in probe["tools"].items():
        if tool["reachable"] or tool["plumbing"] or tool.get("deprecated"):
            continue
        errors = (tool.get("error_sample") or "") + " " + " ".join((last.get((env, name)) or {}).get("last_errors", []))
        cause = next((c for c, test in CAUSES if test(tool, errors)), "other error")
        count[cause] += 1
        examples[cause].append(name)
    summary[env] = {"unreachable": sum(count.values()), "by_cause": dict(count), "examples": {c: sorted(v)[:5] for c, v in examples.items()}}
    print(f"{env:<16} {sum(count.values()):>4}  " + ", ".join(f"{n} {c.split(':')[0][:28]}" for c, n in count.most_common(4)))
(REPO / "runs/v1/UNREACHABLE.json").write_text(json.dumps(summary, indent=1))
