# set_transformer: finding the major agent with a learned transition model

Run everything from this folder with `~/miniconda3/envs/ml/bin/python <file>`.

## Files

| file | role |
|---|---|
| `mfg.py` | the true model: Riccati ODEs + SDE simulator; `NonlinearMFG` subclass (nonlinear dynamics) |
| `data.py` | `simulate` one path, `build` data/ once, `load(split)`, `load_train_major()`; `$MFG_DATA` picks the benchmark |
| `model.py` | PoolNet f; `pi_pool=True` adds the g_pi channel, `linear=True` drops every GELU; `LinearNet` (linear in the states) |
| `estimator.py` | **the method**: `f_step` / `pi_step`, and the procedures built from them: `fit_unsupervised` (the paper's method), `identify` (new paths), `fit_supervised` (diagnostic) |
| `eval.py` | the **only** reader of test labels: accuracy, NLL, entropy, `env_fit` |
| `oracle.py` | true-likelihood enumeration: accuracy upper bound |
| `experiment.py` | shared settings + `get_model`, `identify_and_score` |
| `e1`–`e6_*.py` | one experiment each (below) |
| `inspect_pma.py` | what the PMA seeds of saved models attend to |

Imports go one way: `e*.py → experiment.py → estimator / eval / data → model / mfg`.

## Data (`data/`, built once by `python data.py`)

G = 0.5, a = 5, N = 256 minors (n = 257 agents), T = 1, 512 steps.
`MFG_DATA=data_nl python data.py` builds `data_nl/` from `NonlinearMFG` (same sizes and seeds):
tanh-saturated pull to the market (s = 0.2) + double well x(1 − x²/w²) for minors (beta = 2, w = 0.5).
Setting `MFG_DATA=data_nl` on any script makes every module (eval.py included) use `data_nl/`.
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
| 5 | `e5_unsup.py` | no labels at all (alternating) | acc 0.98 / 1.00 / 0.98 (3 seeds) | `results/main.csv` `unsup_gpi_seed*` |
| 6 | `e6_supervised_checks.py` | supervised f for the variants below | see below | `results/main.csv` `*_sup_*` |

### 2026-12-09 variants (λ = 0 / 10; unsupervised = e5 with flags, seed 0 unless noted)

| question | run | test acc | gain 1e-3 |
|---|---|---|---|
| unsupervised **without g_pi** | `e5 --no_gpi --tag unsup_nogpi` | 0.00 / 0.00 (true major median rank 172 / 168) | −0.03 |
| 1 PMA seed instead of 2 | `e5 --n_seeds 1`, seeds 0/1/2 | 0.98 · 1.00 · 0.98 | 0.39 / 0.41 / 0.39 |
| PoolNet without any GELU (A) | `e5 --linear` | 0.98 / 0.98 | 0.36 |
| LinearNet, input pi (B) | `e5 --arch lin` (ckpt cfg lin_pi_n=False) | 0.00 / 0.00 | −0.06 |
|  | supervised: `e6 lin_rawpi` | 1.00 / 1.00 | 0.38 |
| LinearNet, input n·pi | `e5 --arch lin` | 0.10 / 0.10 | 0.14 |
|  | supervised: `e6 lin` | 0.96 / 0.98 | 0.44 |
| nonlinear data: oracle | `MFG_DATA=data_nl oracle.py` | 0.98 | – |
| nonlinear, PoolNet + g_pi | `e5`, seeds 0/1/2 | 0.84 · 0.78 · 0.58 (λ=0) | 0.12 / 0.12 / 0.10 |
|  | `e5 --K 150` | 0.78 / 0.78 | 0.10 |
|  | supervised: `e6 gpi` | 0.90 / 0.92 | 0.14 |
|  | supervised, identify on all time steps, 300 steps | 0.86 / 0.86 | 0.14 |
|  | supervised, 2x wider (d 64, hidden 128): `e6 gpi_big` | 0.94 / 0.98 | 0.12 |
|  | unsupervised, 2x wider: `e5 --d 64 --hidden 128` | 0.84 / 0.88 | 0.12 |

Findings: with g_pi the PMA attention is uniform (= mean pooling; `inspect_pma.py`), so 1 seed suffices.
LinearNet can represent the LQG environment (supervised) but the unsupervised alternation does not
break the symmetry with it (it settles on wrong agents; with input pi: the agent closest to the crowd
mean). On nonlinear data the default f is capacity-limited (supervised 0.90 vs oracle 0.98; a 2x
wider f reaches 0.94 / 0.98 supervised) and the unsupervised runs stay below supervised (0.58–0.88).

### Proposed, not run yet

- **log-pi attention** (2026-12-09): with g_pi both PMA seeds go uniform, so attention never learns the
  major role. Alternative without the g_pi channel: `alpha_{s,j} = softmax_j(<q_s,k_j> + beta_s log pi_j)`,
  one learnable `beta_s` per seed (beta 0: belief-blind / mean field; beta 1 with flat scores: alpha = pi, = g_pi).
  The log cancels the alpha_j ~ 1/n factor in d g / d pi_j. Plan: 1 supervised + 1 unsupervised seed on LQG;
  report acc, gain, learned beta_1 / beta_2, per-seed attention.

`results/main.csv` also holds older rows (`A*`, `B*`, `baseline_rerun`): initialization tries
from 2026-12-07 whose code was removed (superseded by g_pi; see git history before 8a5b44c).

## Checkpoints (`runs/`, not in git; delete one to retrain it)

`{baseline|gpi}_eps{e}_seed{s}.pt`: supervised f, training beliefs with noise e, training seed s.
`<tag>_seed<s>.pt` (+ `_history.csv`, `_theta.npz` = train beliefs, `_pma_seeds.npy`, `.log`): output of e5.
`nl_` prefix: trained on `data_nl/`.
