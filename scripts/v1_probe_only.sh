#!/usr/bin/env bash
# Probe envs one at a time under a memory limit (no teacher needed): usage ENVS="a025_shippo ..." scripts/v1_probe_only.sh
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
for e in $ENVS; do
  echo "== $(date +%H:%M) $e probe"
  ( ulimit -v "${MEMKB:-9000000}"; timeout 3000 "$PY" v1_probe.py --env "$e" 2>&1 | grep -v Warning | tail -3 )
done
echo "== $(date +%H:%M) ALL DONE"
