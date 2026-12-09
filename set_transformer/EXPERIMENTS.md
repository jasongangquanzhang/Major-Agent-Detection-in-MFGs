# set_transformer: finding the major agent with a learned transition model

Run everything from this folder with `~/miniconda3/envs/ml/bin/python <file>`.

## Files

| file | role |
|---|---|
| `mfg.py` | the true model: Riccati ODEs + SDE simulator |
| `data.py` | `simulate` one path, `build` data/ once, `load(split)`, `load_train_major()` |
| `model.py` | PoolNet f; `pi_pool=True` adds the g_pi channel |
| `estimator.py` | **the method**: `f_step` / `pi_step`, and the procedures built from them: `fit_unsupervised` (the paper's method), `identify` (new paths), `fit_supervised` (diagnostic) |
| `eval.py` | the **only** reader of test labels: accuracy, NLL, entropy, `env_fit` |
| `oracle.py` | true-likelihood enumeration: accuracy upper bound |
| `experiment.py` | shared settings + `get_model`, `identify_and_score` |
| `e1`–`e5_*.py` | one experiment each (below) |

Imports go one way: `e*.py → experiment.py → estimator / eval / data → model / mfg`.

## Data (`data/`, built once by `python data.py`)

G = 0.5, a = 5, N = 256 minors (n = 257 agents), T = 1, 512 steps.
train 100 paths (seeds 1000–1099), val 10 (2000–2009), test 50 (0–49). All scores are on test.
Train labels may be used to train f (supervised runs only); test labels only through `eval.py`.

## Experiments (test split, identify from uniform pi, lam = 0 / 10)

e1–e4 train f **supervised** (true train one-hot through calibrated beliefs): diagnostics of what
f can learn and identify. e5 is the method itself (no labels).

| # | script | question | result | output |
|---|---|---|---|---|
| 0 | `oracle.py` | upper bound with the true likelihood | acc 1.00, NLL −1.700118 | printed |
| 1 | `e1_baseline.py` | original PoolNet, supervised | acc 0.46 / 0.50 | `results/main.csv` `baseline_*` |
| 2 | `e2_gpi.py` | + g_pi, supervised | acc 1.00 / 1.00 | `results/main.csv` `gpi_*` |
| 3 | `e3_seeds.py` | 3 train × 3 identify seeds | g_pi 18/18 at 1.00; original mean 0.39 | `results/seeds.csv` |
| 4 | `e4_noisy.py` | wrong training beliefs, eps 0–0.5 | acc 1.00 / 1.00 / 0.98 / 0.86 | `results/noisy.csv` |
| 5 | `e5_unsup.py` | no labels at all (alternating) | acc 0.98, 1 seed | `results/main.csv` `unsup_*` |

`results/main.csv` also holds older rows (`A*`, `B*`, `baseline_rerun`): initialization tries
from 2026-12-07 whose code was removed (superseded by g_pi; see git history before 8a5b44c).

## Checkpoints (`runs/`, not in git; delete one to retrain it)

`{baseline|gpi}_eps{e}_seed{s}.pt`: supervised f, training beliefs with noise e, training seed s.
`unsup_gpi_seed0.pt` (+ `_history.csv`, `_theta.npz` = train beliefs): output of e5.
