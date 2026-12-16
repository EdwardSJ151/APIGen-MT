#!/usr/bin/env bash
# Rebuild every dependency graph from the probe results, run the documentation check on them, and refresh the saved artifacts.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
ENVS="${ENVS:-a015_zulip a023_jira a003_smartcar a014_nextcloud alpaca a016_duffel a018_medusa a013_mem0 a012_letta a031_redis a005_tavily a026_column}"
echo "== $(date +%H:%M) graphs"
echo $ENVS | tr ' ' '\n' | xargs -P 4 -I{} sh -c '"$0" v1_deps.py build --env {} 2>&1 | grep -v Warning' "$PY"
echo "== $(date +%H:%M) documentation check"
for e in $ENVS; do "$PY" v1_deps_review.py --env "$e" --workers 3 2>&1 | grep -v Warning; done
echo "== $(date +%H:%M) export and verify"
"$PY" v1_artifacts.py export --all 2>&1 | grep -v Warning
"$PY" v1_artifacts.py verify --all 2>&1 | grep -v Warning
echo "== $(date +%H:%M) done"
