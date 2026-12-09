#!/usr/bin/env python3
"""Numbers of the paper's training cost vs rollout stability table (Putnam-trained, tested on LVMS run B).

For every method (standard training, noise injection 1x/3x/10x, pushforward K = 2/4/32/64, rollout training
K = 2/4/32/64), seeds 0, 1, 2, same rollouts as the report figures (putnam_rollout_cache.py: 90 starts every 100 steps
from t = 5 s, 1000 steps = 40 s):
  * one-step RMSE (vx, vy, yaw rate): every window from t = 5 s predicted from its true history
  * 40 s RMSE: RMSE over all 90 starts at rollout step 1000 (no filter)
  * % in range: share of the 90 rollouts still inside the physical range at 40 s
  * training time: wall-clock run time logged by wandb (_runtime in wandb-summary.json), in minutes
Every number is the median over the 3 seeds; a non-finite seed counts as the worst (so the median can be inf).
Training times depend on the machine and on how many runs share it (we ran at most 4 at a time on a laptop CPU).

Usage (from deep_dynamics/model):  python3 report_cost_table.py
"""
import glob
import json

import numpy as np

import putnam_rollout_cache as C
from physical_range import inside, physical_range

SEEDS = [0, 1, 2]
METHODS = [("standard training", "dd_putnam_reset_s{}")]
METHODS += [("noise {}x".format(f), "dd_putnam_rwnoise_d{}_s{{}}".format(f)) for f in (1, 3, 10)]
METHODS += [("pushforward K = {}".format(u + 1), "dd_putnam_pfauthor_u{}_pfsel_s{{}}".format(u)) for u in (1, 3, 31, 63)]
METHODS += [("rollout training K = {}".format(u + 1), "dd_putnam_rollpf_u{}_s{{}}".format(u)) for u in (1, 3, 31, 63)]
D = C.data()
T, Y = D["target"], D["y"]
LO, HI = physical_range("real")


def runtime_min(run):
    """wandb run time of the LAST wandb run with this experiment name, in minutes (nan if not found)."""
    for f in sorted(glob.glob("wandb/run-*/files/wandb-metadata.json"), reverse=True):
        if run in json.load(open(f)).get("args", []):
            try:
                return json.load(open(f.replace("wandb-metadata.json", "wandb-summary.json")))["_runtime"] / 60
            except (OSError, KeyError):
                return np.nan
    return np.nan


def med(rows):
    a = np.array(rows, float)
    m = np.median(np.where(np.isfinite(a), a, np.inf), 0)
    return m


def fmt(v):
    return "inf" if not np.isfinite(v) else "{:.3g}".format(v)


print("{:<26}{:>8}  {:^26}  {:^26}{:>8}".format("method", "min/run", "one-step RMSE vx/vy/r", "40 s RMSE vx/vy/r", "% in"))
for lab, pat in METHODS:
    one, last, inr, tm = [], [], [], []
    for s in SEEDS:
        g = C.get(pat.format(s))
        with np.errstate(all="ignore"):
            one.append(np.sqrt(np.mean((g["one"] - Y) ** 2, 0)))
            last.append(np.sqrt(np.mean((g["pred"][:, -1] - T[:, -1]) ** 2, 0)))
        inr.append(100 * inside(g["pred"], LO, HI)[:, -1].mean())
        tm.append(runtime_min(pat.format(s)))
    print("{:<26}{:>8}  {:^26}  {:^26}{:>8}".format(
        lab, fmt(np.nanmedian(tm)), " / ".join(map(fmt, med(one))), " / ".join(map(fmt, med(last))),
        "{:.0f}".format(np.median(inr))))
