#!/usr/bin/env bash
# The closing stages after the recipes are final: conglomerates, graphs, documentation check, export and replay check.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/miniconda3/envs/apigen-v1/bin/python}"
cd "$REPO/src"
echo "== $(date +%H:%M) conglomerates"
"$PY" v1_conglomerates.py --all 2>&1 | grep -v Warning
"$REPO/scripts/v1_graphs.sh"
echo "== $(date +%H:%M) done"
