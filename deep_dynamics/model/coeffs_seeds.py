#!/usr/bin/env python3
"""Coefficient estimation on Bayesrace (simulated) data, across seeds.

For every seeded sim run ({dd|dp}_ethz_{carry|reset}_s{seed}), the best checkpoint is run on the
test set (Track 2) and the coefficients estimated for each window are collected. Like
evaluate.py --eval_coeffs, a run's estimate is the mean over test windows.

Ground truth = Bayesrace simulator values listed in cfgs/model/deep_dynamics.yaml.
(deep_pacejka.yaml lists different reference values for Bf, Br, Ef; it is not used.)

Outputs (deep_dynamics/model):
  coeffs_runs.csv     one row per run x coefficient: estimate, within-run std, % error, at_bound
  coeffs_summary.csv  per model x mode x coefficient: truth, mean/std over seeds, % error, CV
Usage:  python3 coeffs_seeds.py
"""
import csv
import glob
import os
import pickle
import re

import numpy as np
import torch
import yaml

from deep_dynamics.model.models import string_to_model, string_to_dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUNS = {"dd_ethz": ("deep_dynamics", "DYN-PP-ETHZMobil_5"),
        "dp_ethz": ("deep_pacejka", "DYN-PP-ETHZMobil_10")}

with open("../cfgs/model/deep_dynamics.yaml") as f:
    dd_cfg = yaml.safe_load(f)
TRUTH = {list(p)[0]: p[list(p)[0]] for p in dd_cfg["PARAMETERS"]}
BOUNDS = {list(p)[0]: (p["Min"], p["Max"]) for p in dd_cfg["PARAMETERS"]}


@torch.no_grad()
def estimate(cfg_name, data_name, weights):
    with open("../cfgs/model/{}.yaml".format(cfg_name)) as f:
        param_dict = yaml.safe_load(f)
    name = param_dict["MODEL"]["NAME"]
    model = string_to_model[name](param_dict, eval=True)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device).eval()
    with open(os.path.join(os.path.dirname(weights), "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    data = np.load("../data/{}.npz".format(data_name))
    feats, labels = data["features"], data["labels"]
    keep = feats.any(axis=(1, 2))  # drop all-zero padding windows (as evaluate_rollout.py)
    ds = string_to_dataset[name](feats[keep], labels[keep], scaler)
    x, x_norm = ds.X_data.to(device), ds.X_norm.to(device)
    h = model.init_hidden(len(x)) if model.is_rnn else None
    _, _, coeffs = model(x, x_norm, h)
    return model.sys_params, coeffs.cpu().numpy()  # (n_windows, n_coeffs)


run_rows = []
for prefix, (cfg_name, data_name) in RUNS.items():
    for run_dir in sorted(glob.glob("../output/{}/{}_*_s[0-9]".format(cfg_name, prefix))):
        run = os.path.basename(run_dir)
        mode, seed = re.match(r".*_(carry|reset)_s(\d+)$", run).groups()
        best = max(int(re.search(r"epoch_(\d+)\.pth", p).group(1)) for p in glob.glob(run_dir + "/epoch_*.pth"))
        names, c = estimate(cfg_name, data_name, "{}/epoch_{}.pth".format(run_dir, best))
        for i, n in enumerate(names):
            if n not in TRUTH:  # DPM's lumped Frx has no ground truth
                continue
            est = float(c[:, i].mean())
            lo, hi = BOUNDS[n]
            run_rows.append({"model": prefix[:2].upper() + "M", "mode": mode, "seed": int(seed), "coeff": n,
                             "truth": TRUTH[n], "estimate": est, "within_run_std": float(c[:, i].std()),
                             "pct_error": 100 * (est - TRUTH[n]) / abs(TRUTH[n]),
                             "at_bound": prefix == "dd_ethz" and min(est - lo, hi - est) < 0.01 * (hi - lo)})
        print("done", run, "epoch", best)

with open("coeffs_runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(run_rows[0]))
    w.writeheader()
    w.writerows(run_rows)

summary = []
for model in ["DDM", "DPM"]:
    for mode in ["carry", "reset"]:
        for n in TRUTH:
            v = np.array([r["estimate"] for r in run_rows if r["model"] == model and r["mode"] == mode and r["coeff"] == n])
            if len(v) == 0:
                continue
            m, s = v.mean(), v.std(ddof=1)
            summary.append({"model": model, "mode": mode, "coeff": n, "truth": TRUTH[n], "mean": m, "std_seeds": s,
                            "pct_error_of_mean": 100 * (m - TRUTH[n]) / abs(TRUTH[n]),
                            "mean_abs_pct_error": float(np.mean(np.abs(100 * (v - TRUTH[n]) / abs(TRUTH[n])))),
                            "cv_pct": 100 * s / abs(m) if m != 0 else float("nan"),
                            "n_at_bound": sum(r["at_bound"] for r in run_rows if r["model"] == model and r["mode"] == mode and r["coeff"] == n)})
with open("coeffs_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)

for model in ["DDM", "DPM"]:
    for mode in ["carry", "reset"]:
        print("\n=== {} {}  (estimate = mean over test windows; mean ± std over 3 seeds)".format(model, mode))
        print("{:<5}{:>11}{:>24}{:>11}{:>11}{:>8}{:>7}".format("coef", "truth", "estimate", "%err", "|%err|", "CV%", "bound"))
        for s in summary:
            if s["model"] == model and s["mode"] == mode:
                print("{:<5}{:>11.4g}{:>15.4g} ±{:<8.2g}{:>10.1f}{:>11.1f}{:>8.1f}{:>7}".format(
                    s["coeff"], s["truth"], s["mean"], s["std_seeds"], s["pct_error_of_mean"],
                    s["mean_abs_pct_error"], s["cv_pct"], s["n_at_bound"]))
