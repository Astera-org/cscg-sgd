#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/../../env.sh"
D=$OUT/toy/datasets
for task in four_color empty_room; do
  [ -e "$D/$task/dataset.json" ] || "$PY" "$PAPER/experiments/toy/dataset.py" --task $task --output "$D/$task"
  for k in $(seq 1 10); do
    [ -e "$D/$task-d$k/dataset.json" ] ||
      "$PY" "$PAPER/experiments/toy/dataset.py" --task $task --output "$D/$task-d$k" --train-seed $((42 + 1000 * k))
  done
done
worker_args=(--workers "${WORKERS:-4}")
if [[ "${JAX_PLATFORMS:-}" == cpu ]]; then worker_args+=(--cpu); fi
for q in "$@"; do
  "$PY" "$PAPER/experiments/toy/worker.py" --queue "$PAPER/experiments/toy/queues/$q.json" --root "$OUT/toy" "${worker_args[@]}"
done
