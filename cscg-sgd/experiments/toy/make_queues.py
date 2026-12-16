"""Write the queues of the room experiments (queues/*.json); worker.py runs a queue."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CLONES = {"four_color": 192, "empty_room": 216}
SGD_P1 = dict(method="cscg_sgd", init_tau=2.5, learning_rate=0.5, n_steps=2000, schedule="cosine",
              batch_size=256, chunk_len=160, shrink_steps=0)
SGD_P2 = dict(method="cscg_sgd", init_tau=2.5, learning_rate=0.05, n_steps=1000, schedule="cosine",
              batch_size=256, chunk_len=160, shrink_steps=0, usage_reg=0.1)
EM_BASE = dict(method="cscg_tau", em_iterations=800, viterbi_iterations=10, em_segment_length=500)
EM_SELECTED = {"empty_room": EM_BASE | dict(init_tau=2.5, tau_train=1e-6, em_iterations=4000),
               "four_color": EM_BASE | dict(init_tau=3.0, tau_train=0.0)}
SOFTMAX_BASE = dict(method="gradcscg_adapted", n_steps=6000, schedule="constant",
                    batch_size=256, chunk_len=160, shrink_steps=0)
SOFTMAX_RETUNED = SOFTMAX_BASE | dict(init_tau=100.0, learning_rate=0.1, n_steps=20000)
SOFTMAX_OURS = dict(method="gradcscg_adapted", init_tau=2.5, n_steps=2000, schedule="cosine",
                    batch_size=256, chunk_len=160, shrink_steps=0)
RECIPE = dict(method="gradcscg_recipe")
WALKS = range(1, 11)   # independent training walks k = 1..10 (train seed 42 + 1000 k), init seed k on walk k


def run(stage, task, seed, settings, tag):
    config = dict(stage=stage, task=task, seed=seed, clones_per_observation=CLONES[task]) | settings
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    return config | {"run_id": f"{stage}-{task}-{tag}-s{seed}-{digest}"}


def selection_empty_room():
    runs = []
    for seed in (100, 101):
        for init_tau in (2.5, 20.0, 100.0):
            for tau_train in (0.0, 1e-6):
                runs.append(run("pilot", "empty_room", seed, EM_BASE | dict(init_tau=init_tau, tau_train=tau_train),
                                f"tau-i{init_tau:g}-p{tau_train:g}"))
        for init_tau in (100.0, 50000.0):
            for lr in (0.01, 0.03, 0.1, 0.3):
                runs.append(run("pilot", "empty_room", seed, SOFTMAX_BASE | dict(init_tau=init_tau, learning_rate=lr),
                                f"softmax-i{init_tau:g}-lr{lr:g}"))
    return runs


def selection_softmax_rate():
    return [run("pilot", task, seed, SOFTMAX_OURS | dict(learning_rate=lr), f"softmax-ours-lr{lr:g}")
            for task in CLONES for seed in (100, 101) for lr in (0.03, 0.1, 0.25, 1.0, 3.0)]


def selection_retuned_rate():
    return [run("final", "empty_room", seed, SOFTMAX_BASE | dict(init_tau=100.0, learning_rate=lr, n_steps=20000),
                f"softmax-lr{lr:g}") for lr in (0.003, 0.01, 0.03, 0.1, 0.3) for seed in range(10)]


def selection_four_color():
    softmax = [(2.5, lr, schedule, 6000) for lr in (0.03, 0.3, 1.0) for schedule in ("constant", "cosine")]
    softmax += [(100.0, lr, schedule, 6000) for lr in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
                for schedule in ("constant", "cosine")]
    softmax += [(100.0, lr, "constant", 20000) for lr in (0.03, 0.1)]
    softmax += [(50000.0, 0.03, schedule, n) for schedule in ("constant", "cosine") for n in (6000, 20000)]
    softmax += [(50000.0, lr, "cosine", 2000) for lr in (0.03, 0.3, 1.0)]
    em = [(tau, prior, n) for tau in (0.3, 3.0, 30.0) for prior in (0.0, 1e-8) for n in (400, 800)]
    em += [(3.0, prior, n) for prior in (0.0, 1e-8) for n in (2000, 4000)]
    runs = []
    for seed in (100, 101):
        runs += [run("pilot", "four_color", seed, EM_BASE | dict(init_tau=tau, tau_train=prior, em_iterations=n),
                     f"tau-i{tau:g}-p{prior:g}-n{n}") for tau, prior, n in em]
        runs += [run("pilot", "four_color", seed, SOFTMAX_BASE | dict(init_tau=tau, learning_rate=lr, schedule=schedule,
                                                                  n_steps=n), f"softmax-i{tau:g}-lr{lr:g}-{schedule}-n{n}")
                 for tau, lr, schedule, n in softmax]
    runs.sort(key=lambda r: -(r.get("em_iterations", 0) * 5 if r["method"] == "cscg_tau" else r["n_steps"]))
    return runs


def consolidation_parents():
    return [run("final", "empty_room", seed, SGD_P1, "sgd-p1") for seed in range(10)]


def continuations(usage_reg, tag):
    return [run("final", p["task"], p["seed"], SGD_P2 | dict(usage_reg=usage_reg, parent_run_id=p["run_id"]), tag)
            for p in consolidation_parents()]


def independent_walks():
    fits, consolidation = [], []
    for task in CLONES:
        for k in WALKS:
            data = dict(dataset_id=f"{task}-d{k}")
            methods = [(SGD_P1, "rep-sgd-p1"), (SOFTMAX_OURS | dict(learning_rate=0.25), "rep-softmax-ours-p1"),
                       (SOFTMAX_RETUNED, "rep-softmax-retuned"), (EM_SELECTED[task], "rep-tau"),
                       (RECIPE, "rep-recipe"), (RECIPE | dict(coordinates="square", anchor_lr_scale=1.0), "rep-recipe-square-x1")]
            for settings, tag in methods:
                r = run("final", task, k, settings | data, f"{tag}-d{k}")
                fits.append(r)
                if tag == "rep-sgd-p1":
                    consolidation.append(run("final", task, k, SGD_P2 | data | dict(parent_run_id=r["run_id"]),
                                             f"rep-sgd-p2-d{k}"))
    fits.sort(key=lambda r: 0 if r["method"] == "cscg_tau" or r.get("n_steps") == 20000 else 1)
    return fits, consolidation


def initialization_control():
    runs = []
    for k in WALKS:
        data = dict(dataset_id=f"empty_room-d{k}")
        for tau in (20.0, 100.0):
            runs.append(run("final", "empty_room", k, SGD_P1 | dict(init_tau=tau) | data, f"rep-sgd-p1-init{tau:g}-d{k}"))
            runs.append(run("final", "empty_room", k, SOFTMAX_OURS | dict(learning_rate=0.25, init_tau=tau) | data,
                            f"rep-softmax-ours-p1-init{tau:g}-d{k}"))
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fits, consolidation = independent_walks()
    queues = {"selection_empty_room": selection_empty_room(), "selection_softmax_rate": selection_softmax_rate(),
              "selection_retuned_rate": selection_retuned_rate(),
              "selection_four_color": selection_four_color(), "independent_fits": fits,
              "independent_consolidation": consolidation, "initialization_control": initialization_control(),
              "consolidation_parents": consolidation_parents(), "consolidation": continuations(0.1, "sgd-p2"),
              "extra_fitting_control": continuations(0.0, "sgd-p2-nopenalty")}
    for name, runs in queues.items():
        (args.out / f"{name}.json").write_text(json.dumps({"runs": runs}, indent=1) + "\n")
        print(name, len(runs))


if __name__ == "__main__":
    main()
