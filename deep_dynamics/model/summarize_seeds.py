#!/usr/bin/env python3
"""Compare GRU hidden-state modes (carry vs reset) across seeds.

Reads, for every run {model}_{data}_{mode}_s{seed}:
  - best validation loss from logs_seeds/{run}.log
  - one-step and K-step rollout RMSE from ../output/{cfg}/{run}/eval_*_{K}steps/results.npz (K = ROLLOUT_STEPS)
Prints mean ± std and median over seeds (median matters when a seed diverges),
and writes seeds_summary.csv with one row per run.
Usage (from deep_dynamics/model):  python3 summarize_seeds.py
"""
import csv
import glob
import os
import re

import numpy as np

CFG = {"dd_ethz": "deep_dynamics", "dp_ethz": "deep_pacejka",
       "dd_lvms": "deep_dynamics_iac", "dp_lvms": "deep_pacejka_iac",
       # paper-matching split: train Putnam (run2_1 + run4_2), test LVMS run B
       "dd_putnam": "deep_dynamics_iac", "dp_putnam": "deep_pacejka_iac"}
STATES = ["vx", "vy", "yaw"]
ROLLOUT_STEPS = 15  # paper's multi-step horizon: 0.30 s sim (Ts 0.02), 0.60 s real (Ts 0.04)


def rmse(err, axis=0):
    return np.sqrt(np.nanmean(err ** 2, axis=axis))


rows = []
for prefix, cfg in CFG.items():
    for run_dir in sorted(glob.glob("../output/{}/{}_*_s[0-9]".format(cfg, prefix))):
        run = os.path.basename(run_dir)
        mode, seed = re.match(r".*_(carry|reset)_s(\d+)$", run).groups()
        vals = [float(v) for v in re.findall(r"Val Loss: ([0-9.eE+-]+|nan)", open("logs_seeds/{}.log".format(run)).read())]
        evals = glob.glob(os.path.join(run_dir, "eval_*_{}steps".format(ROLLOUT_STEPS), "results.npz"))
        if not evals:
            print("missing {}-step eval for".format(ROLLOUT_STEPS), run)
            continue
        r = np.load(evals[0])
        one = rmse(r["one_step_err"])
        roll = rmse(r["rollout_err"][:, -1])  # error at the last rollout step
        row = {"model": prefix, "mode": mode, "seed": int(seed), "best_val": np.nanmin(vals),
               "K": r["rollout_err"].shape[1]}
        row.update({"one_" + s: v for s, v in zip(STATES, one)})
        row.update({"roll_" + s: v for s, v in zip(STATES, roll)})
        rows.append(row)

with open("seeds_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

metrics = ["best_val"] + ["one_" + s for s in STATES] + ["roll_" + s for s in STATES]
for prefix in CFG:
    sub = [r for r in rows if r["model"] == prefix]
    if not sub:
        continue
    print("\n=== {}  ({}-step rollout)".format(prefix, sub[0]["K"]))
    print("{:<10}{:>32}{:>32}{:>10}".format("metric", "carry  mean±std [median]", "reset  mean±std [median]", "reset/carry"))
    for m in metrics:
        out = []
        meds = []
        for mode in ["carry", "reset"]:
            v = np.array([r[m] for r in sub if r["mode"] == mode])
            out.append("{:.3g}±{:.2g} [{:.3g}] n={}".format(v.mean(), v.std(), np.median(v), len(v)))
            meds.append(np.median(v))
        print("{:<10}{:>32}{:>32}{:>10.2f}".format(m, out[0], out[1], meds[1] / meds[0]))
print("\nPer-run values saved to seeds_summary.csv")
