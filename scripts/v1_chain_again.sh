#!/usr/bin/env bash
# Chain tools the first passes missed (error wording the detector did not know; module commands with a single shared word), then the usual follow-up.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
echo "== $(date +%H:%M) hand-written recipes"
for e in a005_tavily a003_smartcar; do "$PY" v1_probe_repair.py --manual --env "$e" 2>&1 | grep -v Warning; done
echo "== $(date +%H:%M) chain tools, seeded"
for e in a031_redis a023_jira a026_column a012_letta a015_zulip a014_nextcloud; do "$PY" v1_probe_repair.py --env "$e" --seeded --waves 2 --workers 3 2>&1 | grep -v Warning; done
echo "== $(date +%H:%M) minimize recipes"
ENVS="a015_zulip a023_jira a003_smartcar a014_nextcloud alpaca a016_duffel a018_medusa a013_mem0 a012_letta a031_redis a005_tavily a026_column"
echo $ENVS | tr ' ' '\n' | xargs -P 4 -I{} sh -c '"$0" v1_probe_repair.py --minimize --env {} 2>&1 | grep -v Warning' "$PY"
echo "== $(date +%H:%M) conglomerates"
"$PY" v1_conglomerates.py --all 2>&1 | grep -v Warning
"$REPO/scripts/v1_graphs.sh"
echo "== $(date +%H:%M) done"
