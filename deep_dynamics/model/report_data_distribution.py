#!/usr/bin/env python3
"""Report figure: distribution of the training data (Putnam Park) and the test data (LVMS run B).

One sample per time step: the newest row of every (non-padding) window, i.e. the state and inputs at that time.
Training: Putnam_train_15.npz (13,897 windows). Test: LVMS_23_01_04_B_15.npz from t = 5 s (the windows used for the
rollouts, 10,025 windows). Panels: vx, vy, yaw rate, throttle (brake as negative throttle) and steering angle;
normalized histograms (density) on a log y-axis, with the same bins for both datasets.

Usage (from deep_dynamics/model):  python3 report_data_distribution.py
Output: ../report/figures/putnam_lvms_distribution.{pdf,png}; percentiles printed.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import putnam_rollout_cache as C

OUT = "../report/figures/putnam_lvms_distribution"
COLS = [(0, r"$v_x$ (m/s)"), (1, r"$v_y$ (m/s)"), (2, r"yaw rate $r$ (rad/s)"),
        (3, "throttle (brake < 0)"), (4, r"steering angle $\delta$ (rad)")]


def newest_rows(f):
    x = np.load("../data/{}.npz".format(f))["features"]
    return x[x.any(axis=(1, 2))][:, -1]


train = newest_rows("Putnam_train_15")
test = C.data()["x"][:, -1]                # LVMS run B from t = 5 s, as in the rollouts
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(1, 5, figsize=(20, 4.9))
for a, (j, name) in zip(ax, COLS):
    lo, hi = min(train[:, j].min(), test[:, j].min()), max(train[:, j].max(), test[:, j].max())
    bins = np.linspace(lo, hi, 61)
    for v, lab, c in ((train[:, j], "training: Putnam Park (road course)", "tab:blue"),
                      (test[:, j], "test: LVMS run B (oval)", "tab:orange")):
        a.hist(v, bins=bins, density=True, histtype="step", lw=1.8, color=c, label=lab)
    a.set_yscale("log")
    a.set_box_aspect(1)
    a.set_title(name)
    a.set_xlabel(name)
    a.set_ylabel("density")
    a.grid(alpha=0.3, which="both")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.22, wspace=0.35)
plt.savefig(OUT + ".pdf")
plt.savefig(OUT + ".png", dpi=150)
print("saved", OUT + ".pdf/.png")
print("{} training samples, {} test samples".format(len(train), len(test)))
print("percentiles 1 / 50 / 99 (min, max)")
for j, name in COLS:
    for v, lab in ((train[:, j], "train"), (test[:, j], "test")):
        p = np.percentile(v, [1, 50, 99])
        print("{:<28}{:<6}{:>9.3f} {:>9.3f} {:>9.3f}   ({:.3f}, {:.3f})".format(name, lab, *p, v.min(), v.max()))
