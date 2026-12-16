#!/usr/bin/env bash
# The whole preparation after the first repair queue: deeper repair pass, shorter recipes, dependency graphs, the documentation check, conglomerates,
# artifacts and their replay check. Waits for the repair queue (pid in $1) to end. Everything is logged; each step can be rerun alone.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
ENVS="a015_zulip a023_jira a003_smartcar a014_nextcloud alpaca a016_duffel a018_medusa a013_mem0 a012_letta a031_redis a005_tavily a026_column"
while [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; do sleep 30; done
echo "== $(date +%H:%M) deeper repair pass"
for e in $ENVS; do "$PY" v1_probe_repair.py --env "$e" --deep --waves 1 --workers 3 2>&1 | grep -v Warning; done
echo "== $(date +%H:%M) minimize recipes"
echo $ENVS | tr ' ' '\n' | xargs -P 4 -I{} sh -c '"$0" v1_probe_repair.py --minimize --env {} 2>&1 | grep -v Warning' "$PY"
echo "== $(date +%H:%M) conglomerates"
"$PY" v1_conglomerates.py --all 2>&1 | grep -v Warning
echo "== $(date +%H:%M) dependency graphs"
echo $ENVS | tr ' ' '\n' | xargs -P 4 -I{} sh -c '"$0" v1_deps.py build --env {} 2>&1 | grep -v Warning' "$PY"
echo "== $(date +%H:%M) documentation check (teacher)"
for e in $ENVS; do "$PY" v1_deps_review.py --env "$e" --workers 3 2>&1 | grep -v Warning; done
echo "== $(date +%H:%M) export and verify"
"$PY" v1_artifacts.py export --all 2>&1 | grep -v Warning
"$PY" v1_artifacts.py verify --all 2>&1 | grep -v Warning
echo "== $(date +%H:%M) done"
