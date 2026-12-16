#!/usr/bin/env bash
# The automated part of onboarding an env, bounded: at most LIMIT tools per repair stage (default 40), because the hand pass is faster than the teacher on a long tail
# (Box: 102 tools tried in 46 minutes, 20 fixed). Probe (skipped with PROBE=0), chain repair, seeded repair, argument repair, shorter recipes.
# usage: ENVS="a009_box a020_seafile" LIMIT=40 scripts/v1_newenv2.sh
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
LIMIT="${LIMIT:-40}"
cd "$REPO/src"
for e in $ENVS; do
  if [ "${PROBE:-1}" != "0" ]; then
    echo "== $(date +%H:%M) $e probe"
    "$PY" v1_probe.py --env "$e" 2>&1 | grep -v Warning | tail -3
  fi
  echo "== $(date +%H:%M) $e repair"
  "$PY" v1_probe_repair.py --env "$e" --waves 1 --workers 3 --limit "$LIMIT" 2>&1 | grep -v Warning
  "$PY" v1_probe_repair.py --env "$e" --seeded --waves 1 --workers 3 --limit "$LIMIT" 2>&1 | grep -v Warning
  "$PY" v1_probe_repair.py --env "$e" --arguments --waves 1 --workers 3 --limit "$LIMIT" 2>&1 | grep -v Warning
  "$PY" v1_probe_repair.py --env "$e" --minimize 2>&1 | grep -v Warning
  echo "== $(date +%H:%M) $e done"
done
echo "== $(date +%H:%M) ALL DONE"
