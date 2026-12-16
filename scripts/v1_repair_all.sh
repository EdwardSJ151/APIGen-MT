#!/usr/bin/env bash
# Chain repair over the envs, the ones with the most missing-entity tools first. Saves after every unlocked tool; safe to stop and rerun.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
# the nine v1 envs first (a018_medusa and a023_jira are done), then the extras
for env in ${ENVS:-a018_medusa a023_jira a016_duffel alpaca a014_nextcloud a015_zulip a003_smartcar a005_tavily a013_mem0 a031_redis a026_column a012_letta}; do
  "$PY" v1_probe_repair.py --env "$env" --waves "${WAVES:-2}" --workers 3
done
