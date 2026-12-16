"""Run a queue on this machine's GPUs (or CPU cores), one run per device at a time."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

from common import read_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--timeout", type=int, help="optional time limit, in seconds, for each fit")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be at least 1")
    if args.timeout is not None and args.timeout < 1:
        p.error("--timeout must be at least 1 second")
    if not args.cpu:
        import jax
        try:
            available = len(jax.devices("gpu"))
        except RuntimeError:
            available = 0
        if available < args.workers:
            p.error(f"Requested {args.workers} GPU workers but found {available} visible GPUs. "
                    "Use --cpu --workers 1, reduce --workers, or install the CUDA extra on a supported GPU machine.")
    runs = read_json(args.queue)["runs"]
    (args.root / "logs").mkdir(parents=True, exist_ok=True)
    pending = Queue()
    for index, config in enumerate(runs):
        if not (args.root / "runs" / config["run_id"] / "run.json").exists():
            pending.put(index)
    cores = sorted(os.sched_getaffinity(0)) if args.cpu and hasattr(os, "sched_getaffinity") else []

    def lane(device):
        failures = []
        while True:
            try:
                index = pending.get_nowait()
            except Empty:
                return failures
            run_id = runs[index]["run_id"]
            env = os.environ | {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "OMP_NUM_THREADS": "1",
                                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            env |= {"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""} if args.cpu else \
                   {"JAX_PLATFORMS": "cuda", "CUDA_VISIBLE_DEVICES": str(device)}
            command = [sys.executable, "-u", str(Path(__file__).with_name("run.py")),
                       "--queue", str(args.queue), "--index", str(index), "--root", str(args.root)]
            if args.cpu and cores and shutil.which("taskset"):
                command = ["taskset", "--cpu-list", str(cores[device % len(cores)])] + command
            with (args.root / "logs" / f"{run_id}.log").open("w") as log:
                try:
                    code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                          timeout=args.timeout).returncode
                except subprocess.TimeoutExpired:
                    code = "timeout"
            print(run_id, "ok" if code == 0 else f"failed ({code})", flush=True)
            if code != 0:
                failures.append(run_id)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failures = sum(pool.map(lane, range(args.workers)), [])
    if failures:
        raise SystemExit(f"{len(failures)} runs failed: {failures}. See {args.root / 'logs'} for each run log.")


if __name__ == "__main__":
    main()
