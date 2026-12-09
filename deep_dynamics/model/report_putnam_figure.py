#!/usr/bin/env python3
"""Report figure: rollout error of the ORIGINAL Deep Dynamics model (standard one-step training, --reset_hidden),
trained on Putnam Park, tested on LVMS run B, compared with its one-step error and with holding the last true state.

Same protocol as multistart_rollout.py (rollouts from putnam_rollout_cache.py): 90 starts, one every 100 steps (4 s)
from t = 5 s, each rolled out 1000 steps (40 s). Per seed: RMSE over ALL starts at rollout step n (no filter; an
infinite rollout makes the value infinite). Across seeds 0, 1, 2: median (a non-finite seed counts as the worst).
Right panel: % of starts whose rollout is still inside the physical range at step n (median over seeds).

Usage (from deep_dynamics/model):  python3 report_putnam_figure.py
Output: ../report/figures/putnam_rollout_standard_v2.{pdf,png}
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

import putnam_rollout_cache as C
from physical_range import inside, physical_range

OUT = "../report/figures/putnam_rollout_standard_v2"
SEEDS = [0, 1, 2]
STATES = [r"$v_x$ (m/s)", r"$v_y$ (m/s)", r"yaw rate $r$ (rad/s)"]
D = C.data()
T, H = D["target"], C.H
LO, HI = physical_range("real")
n = np.arange(1, H + 1)


def rmse(p):
    with np.errstate(all="ignore"):
        return np.sqrt(np.mean((p - T) ** 2, 0))


def seed_median(c):
    a = np.stack(c)
    m = np.median(np.where(np.isfinite(a), a, np.inf), 0)
    return np.where(np.isfinite(m), m, np.nan)


roll, one, inr = [], [], []
for s in SEEDS:
    g = C.get("dd_putnam_reset_s{}".format(s))
    roll.append(rmse(g["pred"]))
    one.append(rmse(g["one"][D["idx"]]))
    inr.append(100 * inside(g["pred"], LO, HI).mean(0))
roll, one, inr = seed_median(roll), seed_median(one), np.median(inr, 0)
hold = rmse(D["hold"])

BLUE = "tab:blue"
light = tuple(0.45 * np.array(mcolors.to_rgb(BLUE)) + 0.55)
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(1, 4, figsize=(17, 5.0))
for j in range(3):
    a = ax[j]
    a.plot(n, one[:, j], ".", color=light, ms=2.4, label="one-step prediction")
    a.plot(n, roll[:, j], ".", color=BLUE, ms=2.0, label="rollout")
    a.plot(n, hold[:, j], ".", color="0.45", ms=2.0, label="hold start state")
    a.set_yscale("log")
    a.set_title(STATES[j])
    a.set_ylabel("RMSE at rollout step $n$")
a3 = ax[3]
a3.plot(n, inr, ".", color=BLUE, ms=2.0)
a3.set_ylim(-3, 103)
a3.set_title("rollouts inside the physical range")
a3.set_ylabel("% of starts")
for a in ax:
    a.set_xscale("log")
    a.set_xlim(0.8, H)
    a.set_box_aspect(1)
    a.set_xlabel(r"rollout step $n$  ($\Delta t$ = 0.04 s)")
    a.grid(alpha=0.3, which="both")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, markerscale=5, frameon=False)
plt.tight_layout(rect=(0, 0.08, 1, 1))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
plt.savefig(OUT + ".pdf")
plt.savefig(OUT + ".png", dpi=150)
print("saved", OUT + ".pdf/.png")
