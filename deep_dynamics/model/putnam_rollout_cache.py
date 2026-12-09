#!/usr/bin/env python3
"""Rollouts of the Putnam-trained models on LVMS run B, computed once and cached (shared by multistart_rollout.py and
putnam_physics_metrics.py). Setting: starts every STRIDE = 100 steps from t = 5 s, horizon H = 1000 steps.

get(run) -> dict(pred (S, H, 3) rollouts, one (N, 3) one-step predictions of every window from the true history)
data()   -> dict(x windows, y labels, starts, target (S, H, 3), hold (S, H, 3))

Usage (from deep_dynamics/model):  python3 putnam_rollout_cache.py --seeds 0   (fills the cache for that seed)
Cache: ../output/analysis_physics/cache_putnam_lvmsB/{run}.npz
"""
import argparse
import os

import numpy as np

H, STRIDE, T_SKIP, Ts, FILE = 1000, 100, 5.0, 0.04, "LVMS_23_01_04_B_15"
CACHE = "../output/analysis_physics/cache_putnam_lvmsB"
STD = "dd_putnam_reset_s{}"
K_RUNS = ["dd_putnam_pfauthor_u{}_pfsel_s{{}}".format(u) for u in (1, 3, 31, 63)]
N_RUNS = ["dd_putnam_rwnoise_d{}_s{{}}".format(f) for f in (1, 3, 10)]
R_RUNS = ["dd_putnam_rollpf_u{}_s{{}}".format(u) for u in (1, 3, 31, 63)]
ALL = [STD] + K_RUNS + N_RUNS + R_RUNS
_D = None


def data():
    global _D
    if _D is None:
        d = np.load("../data/{}.npz".format(FILE))
        x, y = d["features"], d["labels"]
        k = x.any(axis=(1, 2))
        x, y = x[k], y[k]
        s0 = int(round(T_SKIP / Ts)) - x.shape[1]
        x, y = x[s0:], y[s0:]
        st = np.arange(0, len(y) - H + 1, STRIDE)
        idx = st[:, None] + np.arange(H)
        _D = dict(x=x, y=y, starts=st, idx=idx, target=y[idx], hold=np.repeat(x[st, -1, :3][:, None], H, 1))
    return _D


def get(run):
    f = "{}/{}.npz".format(CACHE, run)
    if os.path.exists(f):
        z = np.load(f)
        return dict(pred=z["pred"], one=z["one"])
    import lvms_free_run_common as R
    from deep_dynamics.model.models import string_to_dataset
    from evaluate_rollout import rollout
    D = data()
    m, sc, _ = R.load(run)
    X = string_to_dataset["DeepDynamicsIAC"](D["x"], D["y"], sc).X_data.numpy()
    pred = rollout(m, R.SafeScaler(sc), X, H, D["starts"])
    one = rollout(m, sc, X, 1, np.arange(len(X)))[:, 0]
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(f, pred=pred, one=one)
    return dict(pred=pred, one=one)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    for s in ap.parse_args().seeds:
        for pat in ALL:
            get(pat.format(s))
            print("cached", pat.format(s), flush=True)
