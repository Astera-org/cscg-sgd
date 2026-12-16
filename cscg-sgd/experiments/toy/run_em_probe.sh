#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/../../env.sh"
P=$PAPER/experiments/toy/em_memory_probe.py
O=$OUT/toy/em_probe
T=$OUT/toy/datasets
export CUDA_VISIBLE_DEVICES=${1:-0} XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$O"
{
  "$PY" "$P" --data "$T/empty_room" --clones 216 --segment 500 --mode dense_update --out "$O/empty_dense.json"
  "$PY" "$P" --data "$T/empty_room" --clones 216 --segment 500 --mode global_scan --out "$O/empty_global.json"
} > "$O/probe.log" 2>&1
