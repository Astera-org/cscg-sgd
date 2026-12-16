# Gradient Descent on the Sphere Learns Cognitive Maps under Strong Aliasing

Train clone-structured cognitive graphs (CSCGs), evaluate the learned maps, and redraw the paper's figures and tables. The package includes the room generators, experiment settings, model implementations and reference results.

## Install and check on a CPU

Enter the directory containing this README, and run the following in a terminal on macOS or Linux. Use a new environment so that the included `algorithms` package is the one Python imports.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install .
python smoke_test.py
```

With uv, the equivalent installation is `uv venv --python 3.13 .venv`, `source .venv/bin/activate`, then `uv pip install .`. The experiment scripts run directly from the extracted archive. Commands below start in its top directory unless indicated otherwise.

The smoke test fits the main CSCG-SGD learner on hard symbols and soft evidence, then builds temporary seeded datasets and calls the actual trainers, evaluators and collectors. It exercises both large-room layouts, four training methods, checkpoint continuation, the two EM kernels and the small-room mechanism studies. It uses short budgets, including one or two updates per training phase. The exponentiated-gradient diagnostic replays its original 45 updates and verifies the expected numerical breakdown. Test outputs are temporary. To run just one group, use `python smoke_test.py small` or `python smoke_test.py toy`.

## Use the CSCG-SGD learner directly

The implementation is in `src/algorithms/cscg/cscg_sgd.py`. Its public function accepts observations, actions and a training configuration. This small CPU example fits four clones per observation symbol.

```python
import numpy as np
from algorithms.cscg.cscg_sgd import CscgSgdConfig, cscg_sgd

observations = np.tile([0, 1, 2, 1], 32).astype(np.int32)
actions = np.tile([0, 1, 1, 0], 32).astype(np.int32)
config = CscgSgdConfig(n_clones=4, n_steps=3, batch_size=4, chunk_len=8)
fit = cscg_sgd(observations, actions, config, n_observations=3, n_actions=2)
print(fit.T.shape)  # (2 actions, 12 source clones, 12 destination clones)
```

For multiple walks concatenated into the same arrays, pass their lengths in `sequence_lengths`. The last action of each walk has no observed destination. For soft evidence, pass one row of nonnegative symbol weights per observation. The model learns transition probabilities on the allowed successors of each row.

## Which experiments can be run?

**All 15 workflows** use the included code and publicly installable packages. A workflow here is a separately runnable study or diagnostic. The two WarpCraft environments are one workflow. Seeds, settings, baselines and plotting scripts are counted within their parent study. These counts describe software and input availability. Full-scale timing and GPU memory values depend on the machine.

| Workflow | Entry point | What the short CPU check covers |
|---|---|---|
| 1. Mixture-weight geometry | `simplex.py` | Gradient steps in all four coordinate schemes |
| 2. Retraction error order | `retraction_order.py` | Full numerical diagnostic |
| 3. Small-room optimizer sweep | `small_room.py` | Two training updates and held-out evaluation |
| 4. Adam epsilon | `adam_eps.py` | An epsilon setting, gradient statistics and scoring |
| 5. Latent versus observed credit | `latent_credit.py` | Partially labeled training and held-out scoring |
| 6. Commitment curves | `commitment.py` | Initial and final checkpoints, scores and row overlaps |
| 7. Batch size and epsilon control | `batch_size.py` | A reduced batch and the small-epsilon setting |
| 8. Posterior credit scaling | `credit_scaling.py` | Short exact E-steps and binning at two checkpoints |
| 9. Exponentiated-gradient divergence | `eg_diagnostic.py` | Full 45-update replay with numerical assertions |
| 10. Large empty-room epsilon | `empty_room_eps.py`, worker and collector | One reduced queue entry, evaluation and collection |
| 11. CPU timing | `cpu_time.py` | Paired fit and consolidation with their timing records |
| 12. Large 2D room benchmark | `toy/launch.sh`, `toy/worker.py` | Square-root SGD, softmax, EM/Viterbi, gradCSCG, navigation and checkpoint handling |
| 13. Exact-model navigation | `toy/exact_model_navigation.py` | Two goal trials in each room using the exact model |
| 14. EM memory and timing | `toy/em_memory_probe.py` | Both kernels; GPU hardware is needed to measure peak GPU memory |
| 15. 3D square room and T-maze | `experiments.warpcraft.run_study` | Archived T-maze replay in `smoke_test.py warpcraft` |

Full 3D runs require the WarpCraft extra and four visible NVIDIA GPUs. The archive contains the transition learners, experiment settings, trial results, graph, trajectory and example images. See the WarpCraft section below for the available stages.

## Redraw the paper from the reference results

The following command group writes the paper's figure PDFs, tables and statistical tests to `study/paper/figures/` using a CPU. It reads saved records under the two `data/` directories. No simulator, training checkpoints or LaTeX installation are required.

```bash
for script in study/paper/*.py; do
  MPLBACKEND=Agg python "$script" || break
done
```

If you collect new full-scale 2D results, regenerate the two intermediate summaries before redrawing the paper with `python cscg-sgd/paper/make_toy.py` and `python cscg-sgd/paper/make_factorial.py`. Both summary files are included.

## Full experiment commands

Full runs can take hours. The following commands reproduce the study configurations. Use a separate extraction for new full runs if you want to retain the shipped result files. Several scripts write their normal outputs into `data/`.

**Mixtures, small room and diagnostics.** From `study/experiments/`, run:

```bash
python simplex.py
python retraction_order.py
for study in small_room adam_eps latent_credit commitment batch_size credit_scaling; do
  JAX_PLATFORMS=cpu python "$study.py" --workers 1 || break
done
JAX_PLATFORMS=cpu python batch_size.py --workers 1 --eps 1e-300 --output ../data/batch_size_eps0.json
python eg_diagnostic.py --output ../results/eg_diagnostic.json
python cpu_time.py
```

For the paper's four-GPU small-room setting, install the optional CUDA dependencies on a compatible Linux/NVIDIA system with `python -m pip install '.[cuda]'` from the archive root. Set `JAX_PLATFORMS=cuda`, `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_FLAGS=--xla_gpu_autotune_level=0`, then use `--workers 8 --gpus 4` on the sweep scripts. CPU/GPU floating-point differences can affect high-rate fits. The bundled small-room reference data provide the selected rates used by dependent studies.

**Large 2D rooms.** In a fresh shell with the environment active, begin at the archive root. `launch.sh` generates missing walks locally. Queues run in dependency order. In the four-GPU configuration the default is one worker per GPU. For a CPU set `JAX_PLATFORMS=cpu` and `WORKERS=1` before launching. Full-size fits require substantially more memory than the smoke test.

```bash
source cscg-sgd/env.sh
cd "$PAPER/experiments/toy"
bash launch.sh selection_empty_room selection_softmax_rate selection_retuned_rate selection_four_color
bash launch.sh independent_fits independent_consolidation initialization_control
bash launch.sh consolidation_parents consolidation extra_fitting_control
python exact_model_navigation.py "$OUT/toy/datasets" "$OUT/toy/exact_model_navigation.json"
bash run_em_probe.sh 0
cd "$PAPER"
python paper/collect_data.py toy --results "$OUT"
```

Each completed fit writes `run.json`. Workers report failed run IDs, keep a per-run log and skip finished runs on restart. The four-color selection records contain one failed EM pilot (initial concentration 0.3). The selection procedure excludes a setting with an incomplete pair. The run logs distinguish such failures from a missing installation. Set `OUT` to an absolute path before sourcing `env.sh` to choose a different results directory. On a CPU the memory probe records elapsed time and a null GPU memory value.

**Large empty-room epsilon.** From the archive root, after generating the large-room datasets above:

```bash
source cscg-sgd/env.sh
python study/experiments/empty_room_eps.py
python cscg-sgd/experiments/toy/worker.py --queue study/experiments/queues/empty_room_eps.json --root "$OUT/toy" --cpu --workers 1
python study/experiments/collect_empty_room_eps.py "$OUT/toy"
```

For this worker, replace `--cpu --workers 1` with `--workers 4` on four visible GPUs.

## WarpCraft

To redraw Section 7 from saved data, run `python study/paper/make_3d.py` from the repository root. This needs no engine or GPU.

For fresh runs, [uv](https://docs.astral.sh/uv/) installs the [pinned public engine](https://github.com/Astera-org/warpcraft-engine/commit/daeb78ba3399fa6b349a868d9ae6f5daf2762f20). The study uses two layouts from Astera sandbox revision `7dea724ed52e5aafbcba2df5e5e3bf3e8856fe28`. The runtime in `cscg-sgd/experiments/warpcraft/` contains the sandbox code for the square room and T-maze. It supports the paper's uniform random walks, lit images, discrete movement and noisy odometry. The adapter in `cscg-sgd/experiments/warpcraft/adapter.py` connects the original perception and planning functions to this runtime. The training revision and exact equivalence to the historical engine across all trials remain unconfirmed.

The optional CPU replay compares both images and every pose against the archived T-maze trajectory. It uses recorded actions, so it does not test action selection or training.

```bash
JAX_PLATFORMS=cpu uv run --locked --extra warpcraft python smoke_test.py warpcraft
```

The original walk collector requires CUDA. To check both rooms, the three small fits per room and one navigation trial per fit on a Linux GPU, run `uv run --locked --extra warpcraft --extra cuda python smoke_test.py warpcraft-gpu`.

For the full study, use a fresh checkout on Linux with four NVIDIA GPUs. Choose a temporary disk large enough for the frame and evidence arrays. Collecting the results replaces the five bundled files under `cscg-sgd/data/warpcraft/` in that checkout.

```bash
uv sync --locked --extra warpcraft --extra cuda
source .venv/bin/activate
cd cscg-sgd
python -m experiments.warpcraft.run_study --root results/warpcraft
python paper/collect_data.py warpcraft --results results
cd ..
python study/paper/make_3d.py
```

The study runs seeds 0, 1 and 2 in `hard_square_10x10` and `t_maze`. Each fit is evaluated after both phases on 50 trials. See `results/warpcraft/results.json` for the 36 evaluations and `study/paper/figures/` for the figure and tables.

To run individual stages from `cscg-sgd/`, use `python -m experiments.warpcraft.stage --help`. The optional `WARPCRAFT_VISUAL_ADAPTER` override accepts a module implementing `perceive(dataset, output)` and `build_planner(matrix, clones, dataset, perception, folder, method)`.
