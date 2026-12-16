#!/usr/bin/env bash
# The automated part of onboarding an env, one env after the other (the teacher serves one big job at a time):
# probe, chain repair, seeded chain repair, argument-error repair, shorter recipes. The hand pass and the defect scan come after, by hand.
# usage: ENVS="a008_exa a027_firecrawl" scripts/v1_newenv.sh
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
for e in $ENVS; do
  echo "== $(date +%H:%M) $e probe"
  "$PY" v1_probe.py --env "$e" 2>&1 | grep -v Warning | tail -3
  echo "== $(date +%H:%M) $e repair"
  "$PY" v1_probe_repair.py --env "$e" --waves 2 --workers 3 2>&1 | grep -v Warning
  "$PY" v1_probe_repair.py --env "$e" --seeded --waves 1 --workers 3 2>&1 | grep -v Warning
  "$PY" v1_probe_repair.py --env "$e" --arguments --waves 1 --workers 3 2>&1 | grep -v Warning
  "$PY" v1_probe_repair.py --env "$e" --minimize 2>&1 | grep -v Warning
  echo "== $(date +%H:%M) $e done"
done
echo "== $(date +%H:%M) ALL DONE"
