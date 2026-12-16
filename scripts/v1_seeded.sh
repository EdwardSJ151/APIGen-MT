#!/usr/bin/env bash
# Second repair over what is still stuck: each attempt starts from the verified sequence of a similar reachable tool, so the agent only finishes the
# last steps with real ids. Then the usual follow-up (shorter recipes, conglomerates, graphs, docs check, export, replay check).
# Waits for the process id in $1 (the running graphs job) if given.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
ENVS="${ENVS:-a018_medusa a016_duffel a031_redis a026_column a012_letta a015_zulip a014_nextcloud a023_jira alpaca a005_tavily a003_smartcar}"
while [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; do sleep 30; done
echo "== $(date +%H:%M) seeded repair: missing entity"
for e in $ENVS; do "$PY" v1_probe_repair.py --env "$e" --seeded --waves 2 --workers 3 2>&1 | grep -v Warning; done
echo "== $(date +%H:%M) seeded repair: other causes"
for e in $ENVS; do "$PY" v1_probe_repair.py --env "$e" --seeded --all-causes --waves 1 --workers 3 2>&1 | grep -v Warning; done
echo "== $(date +%H:%M) minimize recipes"
echo $ENVS | tr ' ' '\n' | xargs -P 4 -I{} sh -c '"$0" v1_probe_repair.py --minimize --env {} 2>&1 | grep -v Warning' "$PY"
echo "== $(date +%H:%M) conglomerates"
"$PY" v1_conglomerates.py --all 2>&1 | grep -v Warning
echo "== $(date +%H:%M) graphs, docs check, export"
"$REPO/scripts/v1_graphs.sh"
echo "== $(date +%H:%M) done"
