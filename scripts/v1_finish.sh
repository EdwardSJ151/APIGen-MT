#!/usr/bin/env bash
# Last repair round and the follow-up: chain tools again with the helper docs in context (Medusa, Duffel), then the tools whose error says an
# argument was wrong, then shorter recipes, conglomerates, graphs, the documentation check, export and the replay check.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
echo "== $(date +%H:%M) chain tools again (helper docs in context)"
for e in a016_duffel a018_medusa; do "$PY" v1_probe_repair.py --env "$e" --seeded --waves 1 --workers 3 2>&1 | grep -v Warning; done
echo "== $(date +%H:%M) tools whose error says an argument was wrong"
for e in a026_column a023_jira a012_letta a014_nextcloud a015_zulip a018_medusa a016_duffel a003_smartcar; do
  "$PY" v1_probe_repair.py --env "$e" --arguments --waves 1 --workers 3 2>&1 | grep -v Warning
done
echo "== $(date +%H:%M) minimize recipes"
ENVS="a015_zulip a023_jira a003_smartcar a014_nextcloud alpaca a016_duffel a018_medusa a013_mem0 a012_letta a031_redis a005_tavily a026_column"
echo $ENVS | tr ' ' '\n' | xargs -P 4 -I{} sh -c '"$0" v1_probe_repair.py --minimize --env {} 2>&1 | grep -v Warning' "$PY"
echo "== $(date +%H:%M) conglomerates"
"$PY" v1_conglomerates.py --all 2>&1 | grep -v Warning
"$REPO/scripts/v1_graphs.sh"
echo "== $(date +%H:%M) done"
