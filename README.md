# Long-Horizon Rollouts of Deep Dynamics

UCI 221 course project. We reproduce **Deep Dynamics** (Chrosniak et al., RA-L 2024), a physics-constrained
network that estimates the coefficients of a dynamic single-track model, and study its **long-horizon rollouts**
(1000 steps, 40 s), where the model is fed its own predictions. We compare three training methods that target the
mismatch between true training histories and self-fed rollout histories:

1. **Noise injection**: random-walk noise on the input history (Sanchez-Gonzalez et al., 2020)
2. **Pushforward training**: train on the model's own rollout without gradient through it (Brandstetter et al., 2022)
3. **Rollout training**: train on the model's own rollout with gradient through every step

The code builds on the [official Deep Dynamics repository](https://github.com/linklab-uva/deep-dynamics); its
original documentation (data format, configs, MPC, hyperparameter tuning) is in [`README_upstream.md`](README_upstream.md).

---

## 1. Setup

```
conda create --name deep_dynamics python=3.10
conda activate deep_dynamics
pip install -e .
pip install scipy
```

Versions used for the results: Python 3.10.22, torch 2.14.1, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2,
matplotlib 3.10.9, wandb 0.31.0, ray 2.60.0. All experiments ran on a laptop CPU (Apple silicon, no GPU).

Training logs to [Weights & Biases](https://wandb.ai) with `--log_wandb`. The logs are optional for training, but `report_cost_table.py` reads the training times from the local `wandb/` folder.

**All commands below are run from `deep_dynamics/model/`**: the scripts use paths relative to it
(`../data`, `../cfgs`, `../output`, `../report`).


---

## 2. Data

The raw recordings are in `deep_dynamics/data/` (from the upstream repository):

| setting | train | test | history τ (DDM / DPM) |
|---|---|---|---|
| simulation (Bayesrace) | `DYN-PP-ETHZ` (Track 1) | `DYN-PP-ETHZMobil` (Track 2) | 5 / 10 |
| real car (Indy Autonomous Challenge) | Putnam Park run2_1 + run4_2 | LVMS 2023-01-04 run B | 15 / 16 |

The windowed `.npz` files are already included. To rebuild them:

```
cd ../tools
python3 bayesrace_parser.py ../data/DYN-PP-ETHZ.npz 5        # and 10, and the same for DYN-PP-ETHZMobil
python3 csv_parser.py ../data/Putnam_park2023_run2_1.csv 15  # and 16; same for run4_2 and LVMS_23_01_04_B
# real training set = the two Putnam recordings concatenated (13,907 windows; the paper reports 13,418)
python3 merge_npz.py ../data/Putnam_train_15.npz ../data/Putnam_park2023_run2_1_15.npz ../data/Putnam_park2023_run4_2_15.npz
python3 merge_npz.py ../data/Putnam_train_16.npz ../data/Putnam_park2023_run2_1_16.npz ../data/Putnam_park2023_run4_2_16.npz
cd ../model
```

The paper does not specify its real training subset; we use the two Putnam recordings whose size is closest to
the reported one. 20% of the training windows are held out for validation (random split).

---

## 3. Experiments

Run names follow `{model}_{data}_{variant}_s{seed}`: `dd` = Deep Dynamics, `dp` = Deep Pacejka;
`carry` / `reset` = GRU hidden state carried between batches (original code) / reset to zero (`--reset_hidden`).
Checkpoints go to `../output/{config}/{run}/epoch_N.pth`, one file per improvement of the validation loss; the
highest `N` is the selected model. Training logs go to `logs_seeds/{run}.log`.

### 3.1 Reproduction and hidden-state initialization (`tab:reproduction`, `tab:carry_reset`)

DDM and DPM, carry and reset, 3 seeds, with the published configs (`../cfgs/model/*.yaml`) and `train.py`:

```
./run_seeds.sh     # simulation (dd_ethz_*, dp_ethz_*) and LVMS-A-trained runs (dd_lvms_*, dp_lvms_*, not in the paper); 24 runs
./run_putnam.sh    # real car, trained on Putnam (dd_putnam_*, dp_putnam_*); 12 runs, ~6 min each for DDM
./eval_seeds.sh    # one-step and 15-step rollout RMSE of every run on its test file (evaluate_rollout.py)
./eval_putnam.sh
python3 summarize_seeds.py   # mean ± std over seeds -> seeds_summary.csv
```

`evaluate_rollout.py` reports the one-step RMSE and the RMSE after a 15-step rollout (0.30 s in simulation,
0.60 s on real data), the short horizon of the paper.

### 3.2 Coefficient estimation (`tab:coefficients`, simulation)

```
python3 coeffs_seeds.py      # coefficients of every seeded sim run vs the simulator ground truth -> coeffs_*.csv
python3 make_coeff_table.py  # -> results_coeffs.tex
```

### 3.3 Long-horizon training methods

Deep Dynamics trained on Putnam with `train_pushforward.py` (all with `--reset_hidden`, the config learning rate,
and the checkpoint selected on a self-fed validation loss after r = 0, 1, 3, 7, … self-fed steps):

| method | runs | flags |
|---|---|---|
| noise injection 1×, 3×, 10× | `dd_putnam_rwnoise_d{1,3,10}_s*` | `--unrolling 0 --noise_frac F --val_unrolling 31` |
| pushforward K = 2, 4, 32, 64 | `dd_putnam_pfauthor_u{1,3,31,63}_pfsel_s*` | `--unrolling K-1` |
| rollout training K = 2, 4, 32, 64 | `dd_putnam_rollpf_u{1,3,31,63}_s*` | `--unrolling K-1 --rollout_loss` |

The standard-training baseline is `dd_putnam_reset_s*` from 3.1.

```
./run_putnam_methods.sh   # 33 runs (11 settings x 3 seeds), 4 at a time; skips runs that already exist
```
**Pretrained models.** To skip training, download `checkpoints.zip` from the
[v1.0 release](https://github.com/katherinejin12/deep-dynamics-long-horizon/releases/tag/v1.0)
and unzip it inside `deep_dynamics/`. It contains the selected checkpoint and scaler of every
model in the report, so you can go directly to the evaluation and figure scripts.

### 3.4 Long-horizon evaluation, figures and table

All long-horizon results use the same rollouts: 90 start points every 100 steps (4 s) along LVMS run B from
t = 5 s, each started from the true history and rolled out for 1000 steps (40 s) on the model's own predictions
of v_x, v_y and yaw rate, with the recorded throttle and steering. They are computed once and cached in
`../output/analysis_physics/cache_putnam_lvmsB/`:

```
python3 putnam_rollout_cache.py                 # all runs, seeds 0, 1, 2 (each figure script also fills it on demand)
python3 report_data_distribution.py             # Fig.: training vs test distribution  -> putnam_lvms_distribution
python3 report_putnam_figure.py                 # Fig.: standard training               -> putnam_rollout_standard_v2
python3 report_putnam_variants_figure.py        # Figs.: noise / pushforward / rollout  -> putnam_rollout_{noise,pushforward,rolltrain}_stdrange
python3 report_putnam_spectra_figure.py         # Fig.: power spectra                    -> putnam_spectra_comparison (and per method)
python3 report_cost_table.py                    # tab:cost, cost vs rollout stability 
```

Figures are written to `deep_dynamics/report/figures/` (PDF and PNG). 


## 5. Changes to the upstream code

- `train.py`: `--seed` (seeds initialization and batch order; the train/validation split always uses seed 0) and
  `--reset_hidden` (zero GRU state for every training batch, matching validation, evaluation and MPC).
  Without these flags it behaves as the original.
- `models.py`, `build_network.py`: optional `GUARD_ACTIVATION` in the config (default: the original sigmoid).
- `evaluate.py`, `mpc/`, `visualize/`: run on CPU (`map_location`, `.to(device)` instead of `.cuda()`).


## References

- J. Chrosniak, J. Ning, M. Behl, *Deep Dynamics: Vehicle Dynamics Modeling with a Physics-Constrained Neural Network for Autonomous Racing*, IEEE RA-L, 2024.
- A. Sanchez-Gonzalez et al., *Learning to Simulate Complex Physics with Graph Networks*, ICML 2020.
- J. Brandstetter, D. Worrall, M. Welling, *Message Passing Neural PDE Solvers*, ICLR 2022.
