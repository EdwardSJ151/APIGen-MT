#!/usr/bin/env bash
# Runs the v1 families one after the other into one folder (one job at a time: the teacher server has three slots).
#   scripts/v1_smoke.sh <out folder> <scale> [stage ...]   scale 1 = quick check, 3 = the review batch
#   stages: single abstention web memory mt combos long (default: all, in that order)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(realpath -m "${1:?out folder}")"; SCALE="${2:-1}"; shift 2 || true
STAGES=("$@"); [ ${#STAGES[@]} -eq 0 ] && STAGES=(single abstention web memory mt combos long)
want() { for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
ENVS=(a015_zulip a023_jira a003_smartcar a014_nextcloud alpaca a016_duffel a018_medusa a013_mem0 a012_letta a031_redis a026_column)
ARGS=(); for e in "${ENVS[@]}"; do ARGS+=(--env "$e"); done
run() { echo "== $*"; "$PY" v1_cli.py generate "$@" --workers 3 --out "$OUT"; }
want single && run --family single_turn "${ARGS[@]}" --count $((4 * SCALE))
want abstention && run --family abstention "${ARGS[@]}" --count $((3 * SCALE))
want web && run --family web_search --count $((10 * SCALE))
want memory && run --family memory --env a013_mem0 --env a012_letta --env a031_redis --count $((3 * SCALE))
want mt && run --family mt_state "${ARGS[@]}" --count $((2 * SCALE))
# two thirds of multi-turn scenarios span two products: the combo batch is twice the size of the single-product one
want combos && run --family mt_state --combo a023_jira+a016_duffel --combo a015_zulip+a014_nextcloud --combo alpaca+a023_jira --combo a003_smartcar+a016_duffel --combo a013_mem0+a015_zulip --combo a018_medusa+a016_duffel --combo a012_letta+a015_zulip --combo a014_nextcloud+a023_jira --count $((3 * SCALE))
want long && run --family mt_state --kind long_context "${ARGS[@]}" --count $((2 * SCALE))
true
